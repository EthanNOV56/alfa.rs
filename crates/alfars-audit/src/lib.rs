//! Append-only signed audit engine: decision logs, compliance events,
//! reconciliation ledgers, release rituals, and queryable audit reports.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod archive;
pub mod compliance;
pub mod decisions;
pub mod error;
pub mod event;
pub mod exchange;
pub mod overrides;
pub mod query;
pub mod recon;
pub mod report;
pub mod rituals;
pub mod sched;
pub mod security;
pub mod wal_log;

pub use alfars_contracts::domain_ids::audit::DecisionEventId;
pub use archive::{ArchiveId, ArchiveResult, IntegrityReport, RetentionKind, RetentionPolicy};
pub use compliance::{
    ComplianceRegister, DataAuthorization, DisclosureBinding, ObligationStatus,
    RegulatoryObligation,
};
pub use decisions::{DecisionStatement, DecisionType};
pub use error::AuditError;
pub use event::{
    AuditEventKind, AuditPayload, AuditSink, DataChangeDecl, EventId, ResearchCoordinationAudit,
    ResearchCoordinationAuditKind, SignatureId, SignedAuditEvent, SignerHandle,
    replay_research_coordination,
};
pub use overrides::{ManualOverride, MetricsSnapshot, OverrideType};
pub use query::{AuditQuery, AuditResult, ConsumerProgress};
pub use recon::{ReconLedgerEntry, ReconLedgerState, ReconSeverity, ReconStatus};
pub use report::{AuditReport, AuditSummary, FactorAudit};
pub use rituals::{IncidentEvent, IncidentReview, RitualKind, RitualStatus, RitualTicket};
pub use sched::{AuditSchedule, ScheduledTask};
pub use security::{SecurityEvent, SecurityEventKind};
pub use wal_log::{
    AUDIT_WAL_FORMAT_VERSION, AuditWalConfig, AuditWalError, AuditWalLog, AuditWalRecord,
    DEFAULT_AUDIT_MAX_FILE_BYTES, DEFAULT_AUDIT_MAX_FRAME_BYTES, DEFAULT_AUDIT_MAX_JSON_DEPTH,
};

use alfars_core::ids::StorageHandle;
use alfars_core::time::{DateRange, Timestamp};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub use alfars_contracts::domain_ids::audit::ApprovalId;

pub struct AuditSinkHandle {
    state: Arc<Mutex<AuditState>>,
}

impl AuditSinkHandle {
    pub fn from_engine(engine: &AuditEngine) -> Self {
        Self {
            state: Arc::clone(&engine.state),
        }
    }
}

pub(crate) fn lock_state(
    state: &Mutex<AuditState>,
) -> Result<std::sync::MutexGuard<'_, AuditState>, AuditError> {
    state
        .lock()
        .map_err(|_| AuditError::Internal("audit state lock poisoned".into()))
}

pub(crate) fn lock_state_recover(
    state: &Mutex<AuditState>,
) -> (std::sync::MutexGuard<'_, AuditState>, bool) {
    match state.lock() {
        Ok(guard) => (guard, false),
        Err(poisoned) => (poisoned.into_inner(), true),
    }
}

impl AuditSink for AuditSinkHandle {
    fn append(
        &mut self,
        kind: &AuditEventKind,
        actor: &str,
        payload: &AuditPayload,
    ) -> Result<SignedAuditEvent, AuditError> {
        lock_state(&self.state)?.append_inner(kind, actor, payload)
    }
}

#[allow(dead_code)] // DEBT-040: audit contract surface pending wiring (B5)
pub struct AuditState {
    pub events: Vec<SignedAuditEvent>,
    pub next_event: u64,
    pub next_archive: u64,
    pub next_approval: u64,
    pub now: u64,
    pub signer_enabled: bool,
    pub index_degraded: bool,
    pub archives: HashMap<u64, (DateRange, RetentionPolicy, Vec<SignedAuditEvent>)>,
    pub decisions: Vec<DecisionStatement>,
    pub overrides: Vec<ManualOverride>,
    pub compliance: Vec<DataAuthorization>,
    pub obligations: Vec<RegulatoryObligation>,
    pub recon: HashMap<String, ReconLedgerEntry>,
    pub consumers: HashMap<String, EventId>,
    pub rituals: HashMap<String, Vec<RitualStatus>>,
}

impl AuditState {
    fn new(signer_enabled: bool, seed: u64) -> Self {
        Self {
            events: Vec::new(),
            next_event: 0,
            next_archive: 0,
            next_approval: 0,
            now: seed,
            signer_enabled,
            index_degraded: false,
            archives: HashMap::new(),
            decisions: Vec::new(),
            overrides: Vec::new(),
            compliance: Vec::new(),
            obligations: Vec::new(),
            recon: HashMap::new(),
            consumers: HashMap::new(),
            rituals: HashMap::new(),
        }
    }

    fn next_ts(&mut self) -> Timestamp {
        self.now += 1;
        Timestamp(self.now)
    }

    fn sign(&mut self) -> Result<SignatureId, AuditError> {
        if !self.signer_enabled {
            return Err(AuditError::UnsignedEvent);
        }
        Ok(SignatureId(self.next_event))
    }

    pub fn append_inner(
        &mut self,
        kind: &AuditEventKind,
        actor: &str,
        payload: &AuditPayload,
    ) -> Result<SignedAuditEvent, AuditError> {
        let signature = self.sign()?;
        let event_id = EventId(self.next_event);
        self.next_event += 1;
        let prev = self.events.last().map(|e| e.event_id);
        let at = self.next_ts();
        let event = SignedAuditEvent {
            event_id,
            kind: kind.clone(),
            at,
            actor: actor.to_string(),
            payload: payload.clone(),
            signature,
            prev,
        };
        self.events.push(event.clone());
        Ok(event)
    }
}

pub struct AuditEngine {
    pub state: Arc<Mutex<AuditState>>,
}

impl AuditEngine {
    pub fn new(
        clock: &dyn alfars_core::time::Clock,
        signer: SignerHandle,
        _storage: StorageHandle,
    ) -> Self {
        let seed = clock.now().0;
        Self {
            state: Arc::new(Mutex::new(AuditState::new(signer.enabled(), seed))),
        }
    }

    pub fn append(
        &mut self,
        kind: &AuditEventKind,
        actor: &str,
        payload: &AuditPayload,
    ) -> Result<SignedAuditEvent, AuditError> {
        lock_state(&self.state)?.append_inner(kind, actor, payload)
    }

    /// Persist a strongly-typed L2 `DecisionFact` as a signed `RiskDecision` audit event.
    pub fn record_decision_fact(
        &mut self,
        fact: &alfars_contracts::governance::decision_facts::DecisionFact,
    ) -> Result<SignedAuditEvent, AuditError> {
        lock_state(&self.state)?.append_inner(
            &AuditEventKind::RiskDecision,
            fact.actor(),
            &AuditPayload::DecisionFact(fact.clone()),
        )
    }

    /// Sign and persist an L0 `PromotionBinding` as an immutable `ArtifactPromotion` audit event.
    ///
    /// Fails closed with [`AuditError::UnsignedEvent`] when the signer is disabled.
    pub fn record_artifact_promotion(
        &mut self,
        actor: &str,
        binding: &alfars_contracts::governance::artifact_closure::PromotionBinding,
    ) -> Result<SignedAuditEvent, AuditError> {
        binding
            .validate()
            .map_err(|_| AuditError::ValidationFailed)?;
        lock_state(&self.state)?.append_inner(
            &AuditEventKind::ArtifactPromotion,
            actor,
            &AuditPayload::ArtifactPromotion(binding.clone()),
        )
    }

    pub fn query(&self, query: &query::AuditQuery) -> query::AuditResult {
        self::query::run_query(&self.state, query)
    }

    pub fn archive(
        &mut self,
        period: &DateRange,
        policy: &RetentionPolicy,
    ) -> Result<ArchiveId, AuditError> {
        let mut st = lock_state(&self.state)?;
        let id = st.next_archive;
        st.next_archive += 1;
        let archived: Vec<SignedAuditEvent> = st
            .events
            .iter()
            .filter(|e| covers(period, e.at))
            .cloned()
            .collect();
        st.archives.insert(id, (*period, policy.clone(), archived));
        Ok(ArchiveId(id))
    }

    pub fn register_decision(
        &mut self,
        statement: &DecisionStatement,
    ) -> Result<EventId, AuditError> {
        if statement.rationale.trim().chars().count() < 20 {
            return Err(AuditError::ValidationFailed);
        }
        let mut st = lock_state(&self.state)?;
        st.decisions.push(statement.clone());
        let ev = st.append_inner(
            &AuditEventKind::ParamChange,
            &statement.user,
            &AuditPayload::Human(statement.clone()),
        )?;
        Ok(ev.event_id)
    }

    pub fn register_override(
        &mut self,
        override_rec: &ManualOverride,
    ) -> Result<EventId, AuditError> {
        let mut st = lock_state(&self.state)?;
        st.overrides.push(override_rec.clone());
        let ev = st.append_inner(
            &AuditEventKind::ManualOverride,
            &override_rec.user,
            &AuditPayload::Other(override_rec.override_id.clone()),
        )?;
        Ok(ev.event_id)
    }

    pub fn register_compliance(&mut self, auth: &DataAuthorization) -> Result<EventId, AuditError> {
        let mut st = lock_state(&self.state)?;
        st.compliance.push(auth.clone());
        let ev = st.append_inner(
            &AuditEventKind::DataConfigChange,
            &auth.purpose,
            &AuditPayload::Other(auth.dataset.0.to_string()),
        )?;
        Ok(ev.event_id)
    }

    pub fn open_recon(&mut self, entry: &ReconLedgerEntry) -> Result<EventId, AuditError> {
        let mut st = lock_state(&self.state)?;
        let mut e = entry.clone();
        e.status = ReconStatus::Open;
        st.recon.insert(e.entry_id.clone(), e.clone());
        let ev = st.append_inner(&AuditEventKind::Reconcile, "recon", &AuditPayload::Recon(e))?;
        Ok(ev.event_id)
    }

    pub fn close_recon(&mut self, entry_id: &str, resolution: &str) -> Result<EventId, AuditError> {
        let mut st = lock_state(&self.state)?;
        let mut entry = st
            .recon
            .get(entry_id)
            .cloned()
            .ok_or(AuditError::Internal("unknown recon entry".into()))?;
        if !matches!(
            entry.status,
            ReconStatus::AutoSettled | ReconStatus::Escalated
        ) {
            return Err(AuditError::ValidationFailed);
        }
        entry.status = ReconStatus::Closed;
        st.recon.insert(entry_id.to_string(), entry.clone());
        let ev = st.append_inner(
            &AuditEventKind::Reconcile,
            "recon",
            &AuditPayload::Other(format!("close {entry_id}: {resolution}")),
        )?;
        Ok(ev.event_id)
    }

    pub fn record_ritual(&mut self, ticket: &RitualTicket) -> Result<EventId, AuditError> {
        let mut st = lock_state(&self.state)?;
        st.rituals
            .entry(ticket.ticket_id.clone())
            .or_default()
            .push(ticket.status);
        let ev = st.append_inner(
            &AuditEventKind::IncidentReview,
            &ticket.owner,
            &AuditPayload::Other(ticket.ticket_id.clone()),
        )?;
        Ok(ev.event_id)
    }

    pub fn generate_report(&self, period: &DateRange) -> report::AuditReport {
        report::generate(&self.state, period)
    }
}

// DEBT-044: period filtering uses an explicit day-ordinal convention
// (Timestamp.0 and Date.0 share the same ordinal scale) until temporal S1
// lands the authoritative unit conversion.
pub fn covers(period: &DateRange, at: Timestamp) -> bool {
    at.0 >= u64::from(period.start().days()) && at.0 <= u64::from(period.end().days())
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::FrozenClock;
    use alfars_core::time::Timestamp;

    fn engine() -> AuditEngine {
        AuditEngine::new(
            &FrozenClock::new(Timestamp(1)),
            SignerHandle::new(),
            StorageHandle(1),
        )
    }

    fn decision(rationale: &str) -> DecisionStatement {
        DecisionStatement {
            decision_id: "d1".into(),
            subject: "factor-x".into(),
            at: Timestamp(1),
            user: "operator_a".into(),
            decision_type: DecisionType::DeployToProduction,
            rationale: rationale.into(),
            risk_acknowledgment: "ack".into(),
            mitigation_plan: None,
        }
    }

    #[test]
    fn audit_events_append_only() {
        let mut e = engine();
        let ev1 = e
            .append(
                &AuditEventKind::OrderSubmitted,
                "algo",
                &AuditPayload::Other("o1".into()),
            )
            .unwrap();
        let ev2 = e
            .append(
                &AuditEventKind::Fill,
                "algo",
                &AuditPayload::Other("f1".into()),
            )
            .unwrap();
        assert!(ev1.prev.is_none());
        assert_eq!(ev2.prev, Some(ev1.event_id));
        // No update/delete surface exists: mutating a returned copy cannot
        // affect the store (values are cloned on read).
        let st = e.state.lock().unwrap();
        assert_eq!(st.events.len(), 2);
        assert_eq!(st.events[0], ev1);
        assert_eq!(st.events[1], ev2);
    }

    #[test]
    fn audit_unsigned_event_rejected() {
        let mut e = AuditEngine::new(
            &FrozenClock::new(Timestamp(1)),
            SignerHandle::disabled(),
            StorageHandle(1),
        );
        let res = e.append(
            &AuditEventKind::OrderSubmitted,
            "algo",
            &AuditPayload::Other("x".into()),
        );
        assert_eq!(res, Err(AuditError::UnsignedEvent));
        assert!(e.state.lock().unwrap().events.is_empty());
    }

    #[test]
    fn audit_written_always_queryable() {
        let mut e = engine();
        e.append(
            &AuditEventKind::OrderSubmitted,
            "algo",
            &AuditPayload::Other("o1".into()),
        )
        .unwrap();
        let q = AuditQuery {
            period: None,
            kinds: vec![AuditEventKind::OrderSubmitted],
            actor: None,
            subject: None,
            consumer: None,
            archive_id: None,
            limit: None,
        };
        let res = e.query(&q);
        assert_eq!(res.total, 1);
        assert_eq!(res.events.len(), 1);
        assert!(res.degraded.is_none());
    }

    #[test]
    fn audit_never_decides() {
        // audit records decisions made by humans; it never executes or mutates
        // business state. Registering a decision only appends a signed event.
        let mut e = engine();
        let id = e
            .register_decision(&decision("this is a sufficiently long rationale text"))
            .unwrap();
        let st = e.state.lock().unwrap();
        assert_eq!(st.events.len(), 1);
        assert_eq!(st.decisions.len(), 1);
        let _ = id;
    }

    #[test]
    fn audit_timestamps_temporal_authority() {
        // Every event carries a temporal Timestamp; no bare integer encoding.
        let mut e = engine();
        e.append(
            &AuditEventKind::OrderSubmitted,
            "algo",
            &AuditPayload::Other("o1".into()),
        )
        .unwrap();
        let st = e.state.lock().unwrap();
        assert_eq!(st.events.len(), 1);
        assert!(st.events[0].at.0 > 0);
    }

    #[test]
    fn audit_interruption_idempotent() {
        // A rejected append leaves no partial event behind.
        let mut e = AuditEngine::new(
            &FrozenClock::new(Timestamp(1)),
            SignerHandle::disabled(),
            StorageHandle(1),
        );
        let _ = e.append(
            &AuditEventKind::OrderSubmitted,
            "algo",
            &AuditPayload::Other("x".into()),
        );
        assert!(e.state.lock().unwrap().events.is_empty());
        let q = AuditQuery {
            period: None,
            kinds: vec![],
            actor: None,
            subject: None,
            consumer: None,
            archive_id: None,
            limit: None,
        };
        assert_eq!(e.query(&q).total, 0);
    }

    #[test]
    fn audit_records_structured_decision_facts() {
        use alfars_contracts::domain_ids::strat_risk::RelaxEventId;
        use alfars_contracts::governance::decision_facts::{
            BreakerVerdictFact, DecisionFact, RelaxCategory, RelaxDecisionFact,
            RiskInterventionFact,
        };
        use alfars_contracts::governance::risk_exec_facts::{InterventionMode, RiskDecision};

        let mut e = engine();
        let mut sink = AuditSinkHandle::from_engine(&e);

        let f1 = DecisionFact::RiskIntervention(RiskInterventionFact {
            actor: "risk".into(),
            at: Timestamp(10),
            mode: InterventionMode::PostClose,
            action: RiskDecision::Stop,
            approval: None,
        });
        let f2 = DecisionFact::RelaxDecision(RelaxDecisionFact {
            actor: "opt".into(),
            event_id: Some(RelaxEventId(3)),
            at: Timestamp(11),
            level: 1,
            category: RelaxCategory::PositionCap,
            upper_limit: 0.9,
            requires_approval: true,
            reason: "infeasible".into(),
            approval: Some(ApprovalId::new(7)),
        });
        let f3 = DecisionFact::BreakerVerdict(BreakerVerdictFact {
            actor: "risk".into(),
            at: Timestamp(12),
            from_state: "normal".into(),
            to_state: "circuit_breaker".into(),
            transitioned: true,
            instruction: RiskDecision::Stop,
            approval: None,
        });

        let ev1 = e.record_decision_fact(&f1).unwrap();
        let ev2 = sink.record_decision_fact(&f2).unwrap();
        let ev3 = sink.record_decision_fact(&f3).unwrap();

        assert_eq!(ev1.kind, AuditEventKind::RiskDecision);
        assert_eq!(ev1.actor, "risk");
        assert_eq!(ev1.payload, AuditPayload::DecisionFact(f1));
        assert_eq!(ev2.kind, AuditEventKind::RiskDecision);
        assert_eq!(ev2.actor, "opt");
        assert_eq!(ev2.payload, AuditPayload::DecisionFact(f2));
        assert_eq!(ev3.kind, AuditEventKind::RiskDecision);
        assert_eq!(ev3.payload, AuditPayload::DecisionFact(f3));

        let q = AuditQuery {
            period: None,
            kinds: vec![AuditEventKind::RiskDecision],
            actor: None,
            subject: Some("infeasible".into()),
            consumer: None,
            archive_id: None,
            limit: None,
        };
        let res = e.query(&q);
        assert_eq!(res.total, 1);
        assert_eq!(res.events[0].event_id, ev2.event_id);
    }

    #[test]
    fn audit_records_and_queries_artifact_promotion_and_rejects_unsigned() {
        use alfars_contracts::governance::artifact_closure::{
            ArtifactClosureId, ArtifactKind, PromotionBinding,
        };

        let binding = PromotionBinding {
            closure_id: ArtifactClosureId::parse("a".repeat(64)).unwrap(),
            kind: ArtifactKind::Factor,
            payload_sha256: "b".repeat(64),
            source_namespace: "research-ns".into(),
            target_namespace: "prod-ns".into(),
            approval: Some(ApprovalId::new(11)),
        };

        let mut unsigned = AuditEngine::new(
            &FrozenClock::new(Timestamp(1)),
            SignerHandle::disabled(),
            StorageHandle(1),
        );
        assert_eq!(
            unsigned.record_artifact_promotion("release-bot", &binding),
            Err(AuditError::UnsignedEvent)
        );
        assert!(unsigned.state.lock().unwrap().events.is_empty());

        let mut e = engine();
        let ev = e
            .record_artifact_promotion("release-bot", &binding)
            .unwrap();
        assert_eq!(ev.kind, AuditEventKind::ArtifactPromotion);
        assert_eq!(ev.actor, "release-bot");
        assert_eq!(ev.payload, AuditPayload::ArtifactPromotion(binding.clone()));

        let res = e.query(&AuditQuery {
            period: None,
            kinds: vec![AuditEventKind::ArtifactPromotion],
            actor: Some("release-bot".into()),
            subject: Some(binding.closure_id.as_str().to_string()),
            consumer: None,
            archive_id: None,
            limit: None,
        });
        assert_eq!(res.total, 1);
        assert_eq!(res.events[0].event_id, ev.event_id);
    }
}
