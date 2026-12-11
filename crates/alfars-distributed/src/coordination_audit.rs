//! Distributed research coordination audit schema and deterministic replay (ADR-017).
//!
//! Relocated from `alfars-audit` to its owning distributed coordination crate so
//! `alfars-audit` stays decoupled from distributed domain IDs and
//! `alfars_persistence::legacy::research_transfer`.

use std::collections::BTreeSet;

use alfars_audit::{AuditError, AuditEventKind, AuditPayload, SignedAuditEvent};
use alfars_contracts::domain_ids::distributed::{
    DistributedResearchErrorCode, MiningWaveId, ResearchTaskId, ResearchWorkerId,
    ResearchWorkerSessionId,
};
use alfars_core::codec::canonical_json::canonical_json_to_vec_bounded;
use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_persistence::legacy::research_transfer::ResearchCoordinatorAuthorityId;

/// Versioned schema identifier stored in `AuditPayload::Structured::schema`.
pub const RESEARCH_COORDINATION_AUDIT_SCHEMA: &str = "alfars.distributed.research_coordination.v1";

/// Maximum encoded byte length for a serialized [`ResearchCoordinationAudit`] payload (1 MiB).
pub(crate) const MAX_RESEARCH_AUDIT_BYTES: usize = 1024 * 1024;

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
#[serde(deny_unknown_fields)]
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

/// Deterministically replay and validate distributed research coordination events
/// recorded in an [`alfars_audit::AuditEngine`] via [`AuditPayload::Structured`].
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
    let limits = JsonLimits::new(MAX_RESEARCH_AUDIT_BYTES, JsonLimits::DEFAULT_MAX_DEPTH);

    for event in events {
        if event.prev != prior_event || !event_ids.insert(event.event_id) {
            return Err(AuditError::ValidationFailed);
        }
        prior_event = Some(event.event_id);
        match (&event.kind, &event.payload) {
            (
                AuditEventKind::ResearchCoordination,
                AuditPayload::Structured {
                    schema,
                    payload_json,
                },
            ) if schema == RESEARCH_COORDINATION_AUDIT_SCHEMA => {
                let payload: ResearchCoordinationAudit =
                    deserialize_json_bounded(payload_json.as_bytes(), limits)
                        .map_err(|_| AuditError::ValidationFailed)?;
                let canonical = canonical_json_to_vec_bounded(&payload, MAX_RESEARCH_AUDIT_BYTES)
                    .map_err(|_| AuditError::ValidationFailed)?;
                if canonical.as_slice() != payload_json.as_bytes() {
                    return Err(AuditError::ValidationFailed);
                }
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
                replay.push(payload);
            }
            (AuditEventKind::ResearchCoordination, _) => {
                return Err(AuditError::ValidationFailed);
            }
            (_, AuditPayload::Structured { schema, .. })
                if schema == RESEARCH_COORDINATION_AUDIT_SCHEMA =>
            {
                return Err(AuditError::ValidationFailed);
            }
            _ => {}
        }
    }
    Ok(replay)
}
