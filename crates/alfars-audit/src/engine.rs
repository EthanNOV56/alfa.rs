//! Unified signed audit engine and cloneable sink handle (ADR-017).

use std::sync::{Arc, Mutex};

use alfars_contracts::domain_ids::audit::ArchiveId;
use alfars_contracts::governance::artifact_closure::{
    ArtifactClosure, ClosureError, PromotionBinding, PromotionReceipt,
};
use alfars_core::ids::StorageHandle;
use alfars_core::time::{Clock, DateRange};
use alfars_persistence::wal::{WalRecoveryReport, WalStats};

use crate::error::AuditError;
use crate::event::{
    AuditEventKind, AuditPayload, AuditSink, EventId, SignatureId, SignedAuditEvent, SignerHandle,
};
use crate::query::{AuditQuery, AuditResult, run_query};
use crate::state::{AuditState, RetentionPolicy, covers, lock_state, map_wal_error};
use crate::wal_log::{AuditWalConfig, AuditWalLog};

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

    /// Opens a WAL-backed durable audit engine over L1 `WalStore` (closing the ADR-009
    /// Stage 3b handoff gap).
    ///
    /// Replays all committed WAL records in a single linear pass, advances the monotonic
    /// logical clock seed to `max(clock.now().0, max_replayed_at)`, and attaches the open
    /// [`AuditWalLog`] so every subsequent mutating append persists durably BEFORE
    /// mutating in-memory state.
    pub fn with_wal(
        clock: &dyn Clock,
        signer: SignerHandle,
        wal_config: AuditWalConfig,
    ) -> Result<(Self, WalRecoveryReport), AuditError> {
        let (wal, report, replayed) =
            AuditWalLog::open_and_replay(wal_config).map_err(map_wal_error)?;
        let max_replayed_at = replayed.iter().map(|rec| rec.event.at.0).max().unwrap_or(0);
        let seed = clock.now().0.max(max_replayed_at);
        let next_event = wal.next_event_id().0;
        let events = replayed.into_iter().map(|rec| rec.event).collect();
        let state = AuditState::from_wal(signer.enabled(), seed, events, next_event, wal);
        Ok((
            Self {
                state: Arc::new(Mutex::new(state)),
            },
            report,
        ))
    }

    /// Re-verify the attached WAL's physical SHA-256 hash chain and logical audit chain.
    ///
    /// Returns `Ok(None)` for pure in-memory engines created via [`Self::new`],
    /// `Ok(Some(report))` for intact WAL-backed engines, or `Err(AuditError)` fail-closed
    /// on corruption, tamper, torn tail, or poisoned state lock.
    pub fn verify_wal_chain(&self) -> Result<Option<WalRecoveryReport>, AuditError> {
        let st = lock_state(&self.state)?;
        match st.wal.as_ref() {
            Some(wal) => wal.verify_chain().map(Some).map_err(map_wal_error),
            None => Ok(None),
        }
    }

    /// Return live physical WAL telemetry (`Ok(None)` for in-memory engines,
    /// `Ok(Some(stats))` for WAL-backed engines, `Err(AuditError::Internal)` on lock poison).
    pub fn wal_stats(&self) -> Result<Option<WalStats>, AuditError> {
        let st = lock_state(&self.state)?;
        Ok(st.wal.as_ref().map(AuditWalLog::stats))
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

    /// Verify that `self` contains a signed [`AuditEventKind::ArtifactPromotion`] event
    /// whose event ID, signature, timestamp, actor, and full [`PromotionBinding`] match
    /// `(receipt, closure)` exactly.
    ///
    /// Fails closed on poisoned audit state locks or any binding mismatch.
    pub fn verify_artifact_promotion(
        &self,
        receipt: &PromotionReceipt,
        closure: &ArtifactClosure,
    ) -> Result<(), ClosureError> {
        let st =
            lock_state(&self.state).map_err(|err| ClosureError::AuditError(err.to_string()))?;
        let expected_event_id = EventId(receipt.audit_event_id);
        let expected_signature = SignatureId(receipt.audit_signature_id);
        let event = usize::try_from(receipt.audit_event_id)
            .ok()
            .and_then(|idx| st.events.get(idx))
            .filter(|ev| {
                ev.event_id == expected_event_id && ev.kind == AuditEventKind::ArtifactPromotion
            })
            .ok_or_else(|| {
                ClosureError::AuditBindingMismatch(format!(
                    "signed audit event {} for closure {} not found",
                    receipt.audit_event_id, closure.id
                ))
            })?;
        if event.signature != expected_signature {
            return Err(ClosureError::AuditBindingMismatch(format!(
                "audit signature mismatch for event {}: expected {}, found {}",
                receipt.audit_event_id, expected_signature.0, event.signature.0
            )));
        }
        if event.at.0 != receipt.audit_timestamp || event.actor != receipt.actor {
            return Err(ClosureError::AuditBindingMismatch(
                "audit event actor or timestamp does not match promotion receipt".to_string(),
            ));
        }
        let AuditPayload::ArtifactPromotion(binding) = &event.payload else {
            return Err(ClosureError::AuditBindingMismatch(
                "audit event payload is not ArtifactPromotion".to_string(),
            ));
        };
        if binding.closure_id != closure.id
            || binding.kind != closure.kind
            || binding.payload_sha256 != closure.payload_sha256
            || binding.source_namespace != closure.source_namespace
            || binding.target_namespace != receipt.target_namespace
            || binding.approval != receipt.approval
        {
            return Err(ClosureError::AuditBindingMismatch(
                "audit promotion binding does not match closure and receipt".to_string(),
            ));
        }
        Ok(())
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
        ArtifactClosureId, ArtifactClosureInput, ArtifactKind, PromotionBinding,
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

    #[test]
    fn audit_verify_artifact_promotion_checks_all_binding_invariants() {
        let closure = ArtifactClosure::seal(ArtifactClosureInput {
            kind: ArtifactKind::Model,
            source_namespace: "research-ns".into(),
            source_artifact_id: "ridge-v1".into(),
            source_batch_id: None,
            dependency_ids: vec![],
            recipe_canonical_json: r#"{"model":"ridge"}"#.into(),
            preprocessing_params_json: r#"{"zscore":true}"#.into(),
            code_git_hash: "deadbeef".into(),
            created_at_micros: 1_700_000_000_000_000,
            payload: b"weights".to_vec(),
        })
        .expect("seal closure");
        let binding = PromotionBinding {
            closure_id: closure.id.clone(),
            kind: closure.kind,
            payload_sha256: closure.payload_sha256.clone(),
            source_namespace: closure.source_namespace.clone(),
            target_namespace: "prod-ns".into(),
            approval: Some(ApprovalId::new(19)),
        };

        let mut e = engine();
        // Append a non-promotion event at index 0 first so the promotion sits at index 1.
        e.append(
            &AuditEventKind::ParamChange,
            "ops",
            &AuditPayload::Other("warmup".into()),
        )
        .expect("warmup");
        let ev = e
            .record_artifact_promotion("release-bot", &binding)
            .expect("record promotion");
        let receipt = PromotionReceipt::derive(
            &binding,
            "release-bot",
            ev.event_id.0,
            ev.signature.0,
            ev.at.0,
            format!("artifact-closure/v1/{}", closure.id),
        )
        .expect("derive receipt");

        assert!(e.verify_artifact_promotion(&receipt, &closure).is_ok());

        // Missing event ID fails closed.
        let mut missing = receipt.clone();
        missing.audit_event_id = 99;
        assert!(matches!(
            e.verify_artifact_promotion(&missing, &closure),
            Err(ClosureError::AuditBindingMismatch(_))
        ));

        // Non-promotion event at referenced index fails closed.
        let mut wrong_kind = receipt.clone();
        wrong_kind.audit_event_id = 0;
        assert!(matches!(
            e.verify_artifact_promotion(&wrong_kind, &closure),
            Err(ClosureError::AuditBindingMismatch(_))
        ));

        // Signature mismatch fails closed.
        let mut wrong_sig = receipt.clone();
        wrong_sig.audit_signature_id = ev.signature.0 + 1;
        assert!(matches!(
            e.verify_artifact_promotion(&wrong_sig, &closure),
            Err(ClosureError::AuditBindingMismatch(_))
        ));

        // Actor / timestamp mismatch fails closed.
        let mut wrong_actor = receipt.clone();
        wrong_actor.actor = "impostor".into();
        assert!(matches!(
            e.verify_artifact_promotion(&wrong_actor, &closure),
            Err(ClosureError::AuditBindingMismatch(_))
        ));
        let mut wrong_ts = receipt.clone();
        wrong_ts.audit_timestamp = ev.at.0 + 1;
        assert!(matches!(
            e.verify_artifact_promotion(&wrong_ts, &closure),
            Err(ClosureError::AuditBindingMismatch(_))
        ));

        // Binding target_namespace mismatch fails closed.
        let mut wrong_target = receipt.clone();
        wrong_target.target_namespace = "prod-alt".into();
        assert!(matches!(
            e.verify_artifact_promotion(&wrong_target, &closure),
            Err(ClosureError::AuditBindingMismatch(_))
        ));

        // Closure payload_sha256 mismatch fails closed.
        let mut wrong_closure = closure.clone();
        wrong_closure.payload_sha256 = "f".repeat(64);
        assert!(matches!(
            e.verify_artifact_promotion(&receipt, &wrong_closure),
            Err(ClosureError::AuditBindingMismatch(_))
        ));
    }
}
