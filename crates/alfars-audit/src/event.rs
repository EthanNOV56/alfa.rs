//! Signed audit event chain and sink surface (audit-surface §1.1; algo A-01/A-02).

use std::collections::BTreeSet;

use alfars_contracts::domain_ids::distributed::{
    DistributedResearchErrorCode, MiningWaveId, ResearchTaskId, ResearchWorkerId,
    ResearchWorkerSessionId,
};
use alfars_core::ids::DatasetHandle;
use alfars_core::time::Timestamp;
use alfars_persistence::legacy::research_transfer::ResearchCoordinatorAuthorityId;

use super::error::AuditError;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct EventId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct SignatureId(pub u64);

/// Signer handle: opaque signature source (signature structure finalized in
/// the implementation phase; `enabled` models the unsigned-rejection path).
#[derive(Debug, Clone)]
pub struct SignerHandle {
    enabled: bool,
}

impl SignerHandle {
    pub fn new() -> Self {
        Self { enabled: true }
    }

    pub fn disabled() -> Self {
        Self { enabled: false }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DataChangeDecl {
    pub dataset: DatasetHandle,
    pub old_version: String,
    pub new_version: String,
    pub at: Timestamp,
    pub actor: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AuditEventKind {
    OrderSubmitted,
    OrderUpdated,
    Fill,
    Reject,
    AccountChanged,
    RiskDecision,
    Intervention,
    ParamChange,
    DiagReport,
    DataConfigChange,
    ManualOverride,
    Reconcile,
    IncidentReview,
    SecurityEvent,
    ResearchCoordination,
    ArtifactPromotion,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum ResearchCoordinationAuditKind {
    AuthorityOpened,
    AuthorityRejected,
    WaveTransition,
    WorkerRegistered,
    WorkerDraining,
    WorkerOffline,
    LeaseGranted,
    LeaseRenewed,
    LeaseExpired,
    LeaseReassigned,
    CheckpointCommitted,
    ResultCommitted,
    ResultReplay,
    ResultNondeterministic,
    ResultInvalid,
    AdmissionCommitted,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ResearchCoordinationAudit {
    pub format_version: u16,
    pub kind: ResearchCoordinationAuditKind,
    pub authority_id: ResearchCoordinatorAuthorityId,
    pub coordinator_generation: u64,
    pub wave_id: Option<MiningWaveId>,
    pub worker_id: Option<ResearchWorkerId>,
    pub session_id: Option<ResearchWorkerSessionId>,
    pub task_id: Option<ResearchTaskId>,
    pub fencing_epoch: Option<u64>,
    pub owner_ids: Vec<String>,
    pub error: Option<DistributedResearchErrorCode>,
}

// DEBT-081: audit<->domain cycle — ids/emit trait sink (facade); domain payloads float up to the composition root.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum AuditPayload {
    Exec(alfars_contracts::governance::risk_exec_facts::ExecFact),
    Risk(alfars_contracts::governance::risk_exec_facts::InterventionRecord),
    DecisionFact(alfars_contracts::governance::decision_facts::DecisionFact),
    Diag(alfars_contracts::domain_ids::diag::DiagReportId),
    Data(DataChangeDecl),
    Human(super::decisions::DecisionStatement),
    Recon(super::recon::ReconLedgerEntry),
    Security(super::security::SecurityEvent),
    Research(ResearchCoordinationAudit),
    ArtifactPromotion(alfars_contracts::governance::artifact_closure::PromotionBinding),
    Other(String),
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SignedAuditEvent {
    pub event_id: EventId,
    pub kind: AuditEventKind,
    pub at: Timestamp,
    pub actor: String,
    pub payload: AuditPayload,
    pub signature: SignatureId,
    pub prev: Option<EventId>,
}

/// Minimal fact-writing surface shared by module consumers (audit-surface
/// §1.1; CR-030b amendment 4).
pub trait AuditSink {
    fn append(
        &mut self,
        kind: &AuditEventKind,
        actor: &str,
        payload: &AuditPayload,
    ) -> Result<SignedAuditEvent, AuditError>;

    /// Persist a strongly-typed L2 `DecisionFact` as a signed `RiskDecision` audit event.
    fn record_decision_fact(
        &mut self,
        fact: &alfars_contracts::governance::decision_facts::DecisionFact,
    ) -> Result<SignedAuditEvent, AuditError> {
        self.append(
            &AuditEventKind::RiskDecision,
            fact.actor(),
            &AuditPayload::DecisionFact(fact.clone()),
        )
    }

    /// Persist a strongly-typed L0 `PromotionBinding` as a signed `ArtifactPromotion` audit event.
    fn record_artifact_promotion(
        &mut self,
        actor: &str,
        binding: &alfars_contracts::governance::artifact_closure::PromotionBinding,
    ) -> Result<SignedAuditEvent, AuditError> {
        self.append(
            &AuditEventKind::ArtifactPromotion,
            actor,
            &AuditPayload::ArtifactPromotion(binding.clone()),
        )
    }
}

pub fn replay_research_coordination(
    events: &[SignedAuditEvent],
) -> Result<Vec<ResearchCoordinationAudit>, AuditError> {
    let mut prior_event = None;
    let mut event_ids = BTreeSet::new();
    let mut transition_ids = BTreeSet::new();
    let mut authority = None;
    let mut generation = 0u64;
    let mut replay = Vec::new();
    replay
        .try_reserve_exact(events.len())
        .map_err(|_| AuditError::Internal("research audit replay reservation failed".into()))?;
    for event in events {
        if event.prev != prior_event || !event_ids.insert(event.event_id) {
            return Err(AuditError::ValidationFailed);
        }
        prior_event = Some(event.event_id);
        match (&event.kind, &event.payload) {
            (AuditEventKind::ResearchCoordination, AuditPayload::Research(payload)) => {
                if payload.format_version != 1
                    || payload.owner_ids.windows(2).any(|pair| pair[0] >= pair[1])
                    || authority
                        .as_ref()
                        .is_some_and(|expected| expected != &payload.authority_id)
                    || payload.coordinator_generation < generation
                {
                    return Err(AuditError::ValidationFailed);
                }
                authority.get_or_insert_with(|| payload.authority_id.clone());
                generation = payload.coordinator_generation;
                let exact_shape = match payload.kind {
                    ResearchCoordinationAuditKind::AuthorityOpened
                    | ResearchCoordinationAuditKind::AuthorityRejected => {
                        payload.wave_id.is_none()
                            && payload.worker_id.is_none()
                            && payload.session_id.is_none()
                            && payload.task_id.is_none()
                            && payload.fencing_epoch.is_none()
                    }
                    ResearchCoordinationAuditKind::WaveTransition
                    | ResearchCoordinationAuditKind::AdmissionCommitted => {
                        payload.wave_id.is_some()
                    }
                    ResearchCoordinationAuditKind::WorkerRegistered
                    | ResearchCoordinationAuditKind::WorkerDraining
                    | ResearchCoordinationAuditKind::WorkerOffline => {
                        payload.worker_id.is_some() && payload.session_id.is_some()
                    }
                    ResearchCoordinationAuditKind::LeaseGranted
                    | ResearchCoordinationAuditKind::LeaseRenewed
                    | ResearchCoordinationAuditKind::LeaseExpired
                    | ResearchCoordinationAuditKind::LeaseReassigned
                    | ResearchCoordinationAuditKind::CheckpointCommitted
                    | ResearchCoordinationAuditKind::ResultCommitted
                    | ResearchCoordinationAuditKind::ResultReplay
                    | ResearchCoordinationAuditKind::ResultNondeterministic
                    | ResearchCoordinationAuditKind::ResultInvalid => {
                        payload.session_id.is_some()
                            && payload.task_id.is_some()
                            && payload.fencing_epoch.is_some()
                    }
                };
                let unique_transition = matches!(
                    payload.kind,
                    ResearchCoordinationAuditKind::AuthorityOpened
                        | ResearchCoordinationAuditKind::AuthorityRejected
                        | ResearchCoordinationAuditKind::WorkerRegistered
                        | ResearchCoordinationAuditKind::LeaseGranted
                        | ResearchCoordinationAuditKind::LeaseExpired
                        | ResearchCoordinationAuditKind::LeaseReassigned
                        | ResearchCoordinationAuditKind::ResultCommitted
                        | ResearchCoordinationAuditKind::ResultNondeterministic
                        | ResearchCoordinationAuditKind::ResultInvalid
                        | ResearchCoordinationAuditKind::AdmissionCommitted
                );
                let identity = unique_transition.then(|| {
                    format!(
                        "{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}",
                        payload.kind,
                        payload.coordinator_generation,
                        payload.wave_id,
                        payload.worker_id,
                        payload.session_id,
                        payload.task_id,
                        payload.fencing_epoch
                    )
                });
                if !exact_shape || identity.is_some_and(|identity| !transition_ids.insert(identity))
                {
                    return Err(AuditError::ValidationFailed);
                }
                replay.push(payload.clone());
            }
            (AuditEventKind::ResearchCoordination, _) | (_, AuditPayload::Research(_)) => {
                return Err(AuditError::ValidationFailed);
            }
            _ => {}
        }
    }
    Ok(replay)
}

impl Default for SignerHandle {
    fn default() -> Self {
        Self::new()
    }
}
