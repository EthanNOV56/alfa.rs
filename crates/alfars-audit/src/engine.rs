//! Unified signed audit engine and cloneable sink handle (ADR-017).

use std::sync::{Arc, Mutex};

use alfars_contracts::domain_ids::audit::ArchiveId;
use alfars_contracts::governance::artifact_closure::PromotionBinding;
use alfars_core::ids::StorageHandle;
use alfars_core::time::{Clock, DateRange};

use crate::error::AuditError;
use crate::event::{AuditEventKind, AuditPayload, AuditSink, SignedAuditEvent, SignerHandle};
use crate::query::{AuditQuery, AuditResult, run_query};
use crate::state::{AuditState, RetentionPolicy, covers, lock_state};

/// Cloneable append-only sink handle sharing an [`AuditEngine`]'s encapsulated state.
pub struct AuditSinkHandle {
    state: Arc<Mutex<AuditState>>,
}

impl AuditSinkHandle {
    #[must_use]
    pub fn from_engine(engine: &AuditEngine) -> Self {
        Self {
            state: Arc::clone(&engine.state),
        }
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

/// Authoritative L3 append-only signed audit engine.
pub struct AuditEngine {
    pub(crate) state: Arc<Mutex<AuditState>>,
}

impl AuditEngine {
    /// Creates an in-memory audit engine seeded from `clock.now()`.
    pub fn new(clock: &dyn Clock, signer: SignerHandle, _storage: StorageHandle) -> Self {
        let seed = clock.now().0;
        Self {
            state: Arc::new(Mutex::new(AuditState::new(signer.enabled(), seed))),
        }
    }

    /// Sign and append an immutable audit event (fail-closed on disabled signer,
    /// invalid actor/payload, or poisoned state lock).
    pub fn append(
        &mut self,
        kind: &AuditEventKind,
        actor: &str,
        payload: &AuditPayload,
    ) -> Result<SignedAuditEvent, AuditError> {
        lock_state(&self.state)?.append_inner(kind, actor, payload)
    }

    /// Validate `binding`, sign, and append an [`AuditEventKind::ArtifactPromotion`] event.
    /// Fails closed with [`AuditError::ValidationFailed`] on invalid binding and
    /// [`AuditError::UnsignedEvent`] when the signer is disabled.
    pub fn record_artifact_promotion(
        &mut self,
        actor: &str,
        binding: &PromotionBinding,
    ) -> Result<SignedAuditEvent, AuditError> {
        lock_state(&self.state)?.append_inner(
            &AuditEventKind::ArtifactPromotion,
            actor,
            &AuditPayload::ArtifactPromotion(binding.clone()),
        )
    }

    /// Execute a read-only filtered query over live or archived events.
    #[must_use]
    pub fn query(&self, query: &AuditQuery) -> AuditResult {
        run_query(&self.state, query)
    }

    /// Snapshot all live events whose UTC civil date falls inside `period`
    /// under `policy` and return a monotonic L0b [`ArchiveId`].
    pub fn archive(
        &mut self,
        period: &DateRange,
        policy: &RetentionPolicy,
    ) -> Result<ArchiveId, AuditError> {
        if period.start() > period.end() {
            return Err(AuditError::ValidationFailed);
        }
        let mut st = lock_state(&self.state)?;
        let id = st.next_archive;
        let next_archive = id
            .checked_add(1)
            .ok_or_else(|| AuditError::Internal("audit archive_id overflow".into()))?;
        let archived: Vec<SignedAuditEvent> = st
            .events
            .iter()
            .filter(|e| covers(period, e.at))
            .cloned()
            .collect();
        st.next_archive = next_archive;
        st.archives.insert(id, (*period, policy.clone(), archived));
        Ok(ArchiveId(id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_contracts::domain_ids::audit::ApprovalId;
    use alfars_contracts::governance::artifact_closure::{
        ArtifactClosureId, ArtifactKind, PromotionBinding,
    };
    use alfars_core::time::{FrozenClock, Timestamp};

    fn engine() -> AuditEngine {
        AuditEngine::new(
            &FrozenClock::new(Timestamp(1)),
            SignerHandle::new(),
            StorageHandle(1),
        )
    }

    #[test]
    fn audit_events_append_only() {
        let mut e = engine();
        let ev1 = e
            .append(
                &AuditEventKind::ParamChange,
                "algo",
                &AuditPayload::Other("o1".into()),
            )
            .unwrap();
        let ev2 = e
            .append(
                &AuditEventKind::IncidentReview,
                "algo",
                &AuditPayload::Other("f1".into()),
            )
            .unwrap();
        assert!(ev1.prev.is_none());
        assert_eq!(ev2.prev, Some(ev1.event_id));
        let all = e.query(&AuditQuery::default());
        assert_eq!(all.events.len(), 2);
        assert_eq!(all.events[0], ev1);
        assert_eq!(all.events[1], ev2);
    }

    #[test]
    fn audit_unsigned_event_rejected() {
        let mut e = AuditEngine::new(
            &FrozenClock::new(Timestamp(1)),
            SignerHandle::disabled(),
            StorageHandle(1),
        );
        let res = e.append(
            &AuditEventKind::ParamChange,
            "algo",
            &AuditPayload::Other("x".into()),
        );
        assert_eq!(res, Err(AuditError::UnsignedEvent));
        assert_eq!(e.query(&AuditQuery::default()).total, 0);
    }

    #[test]
    fn audit_written_always_queryable() {
        let mut e = engine();
        e.append(
            &AuditEventKind::DataConfigChange,
            "algo",
            &AuditPayload::Other("o1".into()),
        )
        .unwrap();
        let res = e.query(&AuditQuery {
            kinds: vec![AuditEventKind::DataConfigChange],
            ..AuditQuery::default()
        });
        assert_eq!(res.total, 1);
        assert_eq!(res.events.len(), 1);
        assert!(res.degraded.is_none());
    }

    #[test]
    fn audit_timestamps_temporal_authority() {
        let mut e = engine();
        let ev = e
            .append(
                &AuditEventKind::ParamChange,
                "algo",
                &AuditPayload::Other("o1".into()),
            )
            .unwrap();
        assert!(ev.at.0 > 0);
    }

    #[test]
    fn audit_sink_handle_shares_engine_state() {
        let e = engine();
        let mut sink = AuditSinkHandle::from_engine(&e);
        let ev = sink
            .append(
                &AuditEventKind::ParamChange,
                "paper",
                &AuditPayload::Other("paper:run:1".into()),
            )
            .unwrap();
        let res = e.query(&AuditQuery {
            actor: Some("paper".into()),
            ..AuditQuery::default()
        });
        assert_eq!(res.total, 1);
        assert_eq!(res.events[0], ev);
    }

    #[test]
    fn audit_records_and_queries_artifact_promotion_and_rejects_unsigned() {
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
        assert_eq!(unsigned.query(&AuditQuery::default()).total, 0);

        let mut e = engine();
        let ev = e
            .record_artifact_promotion("release-bot", &binding)
            .unwrap();
        assert_eq!(ev.kind, AuditEventKind::ArtifactPromotion);
        assert_eq!(ev.actor, "release-bot");
        assert_eq!(ev.payload, AuditPayload::ArtifactPromotion(binding.clone()));

        let res = e.query(&AuditQuery {
            kinds: vec![AuditEventKind::ArtifactPromotion],
            actor: Some("release-bot".into()),
            subject: Some(binding.closure_id.as_str().to_string()),
            ..AuditQuery::default()
        });
        assert_eq!(res.total, 1);
        assert_eq!(res.events[0].event_id, ev.event_id);
    }
}
