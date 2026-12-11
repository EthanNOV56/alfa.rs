//! Encapsulated append-only audit state, retention policy, and UTC date coverage (ADR-017).

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use alfars_core::time::{DateRange, Duration, MarketTz, Timestamp};

use crate::error::AuditError;
use crate::event::{
    AuditEventKind, AuditPayload, EventId, SignatureId, SignedAuditEvent, validate_actor,
    validate_payload,
};
use crate::wal_log::{AuditWalError, AuditWalLog};

/// Retention disposition attached to an archived audit slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetentionPolicy {
    pub kind: RetentionKind,
    pub duration: Duration,
    pub backup_required: bool,
}

/// Retention mode for archived audit slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetentionKind {
    Permanent,
}

/// Crate-internal encapsulated append-only audit state.
pub(crate) struct AuditState {
    pub(crate) events: Vec<SignedAuditEvent>,
    pub(crate) next_event: u64,
    pub(crate) next_archive: u64,
    pub(crate) now: u64,
    pub(crate) signer_enabled: bool,
    pub(crate) index_degraded: bool,
    pub(crate) archives: HashMap<u64, (DateRange, RetentionPolicy, Vec<SignedAuditEvent>)>,
    pub(crate) wal: Option<AuditWalLog>,
}

impl AuditState {
    pub(crate) fn new(signer_enabled: bool, seed: u64) -> Self {
        Self {
            events: Vec::new(),
            next_event: 0,
            next_archive: 0,
            now: seed,
            signer_enabled,
            index_degraded: false,
            archives: HashMap::new(),
            wal: None,
        }
    }

    pub(crate) fn from_wal(
        signer_enabled: bool,
        seed: u64,
        events: Vec<SignedAuditEvent>,
        next_event: u64,
        wal: AuditWalLog,
    ) -> Self {
        Self {
            events,
            next_event,
            next_archive: 0,
            now: seed,
            signer_enabled,
            index_degraded: false,
            archives: HashMap::new(),
            wal: Some(wal),
        }
    }

    pub(crate) fn append_inner(
        &mut self,
        kind: &AuditEventKind,
        actor: &str,
        payload: &AuditPayload,
    ) -> Result<SignedAuditEvent, AuditError> {
        if !self.signer_enabled {
            return Err(AuditError::UnsignedEvent);
        }
        validate_actor(actor)?;
        validate_payload(payload)?;

        let event_id = EventId(self.next_event);
        let signature = SignatureId(self.next_event);
        let next_event = self
            .next_event
            .checked_add(1)
            .ok_or_else(|| AuditError::Internal("audit event_id overflow".into()))?;
        let next_now = self
            .now
            .checked_add(1)
            .ok_or_else(|| AuditError::Internal("audit timestamp overflow".into()))?;
        let prev = self.events.last().map(|e| e.event_id);

        let event = SignedAuditEvent {
            event_id,
            kind: kind.clone(),
            at: Timestamp(next_now),
            actor: actor.to_string(),
            payload: payload.clone(),
            signature,
            prev,
        };

        // Fail-closed write-ahead durability: persist to L1 WAL BEFORE mutating in-memory state.
        if let Some(wal) = self.wal.as_mut() {
            let _ = wal.append_signed(&event).map_err(map_wal_error)?;
        }

        self.next_event = next_event;
        self.now = next_now;
        self.events.push(event.clone());
        Ok(event)
    }
}

/// Translate [`AuditWalError`] into [`AuditError`], preserving physical L1 diagnostics.
pub(crate) fn map_wal_error(err: AuditWalError) -> AuditError {
    match err {
        AuditWalError::Persistence(persistence_err) => {
            AuditError::StorageUnavailable(persistence_err.to_string())
        }
        AuditWalError::Codec(msg) => AuditError::Internal(format!("audit WAL codec error: {msg}")),
        AuditWalError::AuditInvariant(_) => AuditError::ValidationFailed,
    }
}

/// Fail-closed mutex lock for mutating & strict-verification paths.
pub(crate) fn lock_state(
    state: &Mutex<AuditState>,
) -> Result<MutexGuard<'_, AuditState>, AuditError> {
    state
        .lock()
        .map_err(|_| AuditError::Internal("audit state lock poisoned".into()))
}

/// Poison-recovering lock strictly for read-only audit queries; caller MUST surface
/// `lock_poisoned == true` via `AuditResult::degraded`.
pub(crate) fn lock_state_recover(state: &Mutex<AuditState>) -> (MutexGuard<'_, AuditState>, bool) {
    match state.lock() {
        Ok(guard) => (guard, false),
        Err(poisoned) => (poisoned.into_inner(), true),
    }
}

/// Authoritative UTC civil-date range membership predicate (resolves `DEBT-044`).
#[must_use]
pub(crate) fn covers(period: &DateRange, at: Timestamp) -> bool {
    let Ok(day) = at.date_in(MarketTz::Utc) else {
        return false;
    };
    day >= period.start() && day <= period.end()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::AuditEngine;
    use crate::event::SignerHandle;
    use crate::query::AuditQuery;
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::{Date, FrozenClock};

    const MICROS_PER_DAY: u64 = 86_400_000_000;

    #[test]
    fn covers_enforces_exact_utc_day_boundaries() {
        // 2024-02-29 (leap day): Date(19_782)
        let leap = Date::from_civil(2024, 2, 29).unwrap();
        let range = DateRange::new(leap, leap).unwrap();
        let start_micros = u64::from(leap.days()) * MICROS_PER_DAY;
        let end_micros = (u64::from(leap.days()) + 1) * MICROS_PER_DAY - 1;

        assert!(!covers(&range, Timestamp(start_micros - 1)));
        assert!(covers(&range, Timestamp(start_micros)));
        assert!(covers(&range, Timestamp(end_micros)));
        assert!(!covers(&range, Timestamp(end_micros + 1)));

        // Epoch day 1970-01-01
        let epoch_day = DateRange::new(Date(0), Date(0)).unwrap();
        assert!(covers(&epoch_day, Timestamp(0)));
        assert!(covers(&epoch_day, Timestamp(MICROS_PER_DAY - 1)));
        assert!(!covers(&epoch_day, Timestamp(MICROS_PER_DAY)));

        // Out-of-range overflow timestamp fails closed
        assert!(!covers(&range, Timestamp(u64::MAX)));
    }

    #[test]
    fn audit_archive_replay_bitwise_over_real_utc_day() {
        let day = Date::from_civil(2025, 1, 15).unwrap();
        let seed_micros = u64::from(day.days()) * MICROS_PER_DAY + 3_600_000_000;
        let mut e = AuditEngine::new(
            &FrozenClock::new(Timestamp(seed_micros)),
            SignerHandle::new(),
            StorageHandle(1),
        );
        e.append(
            &AuditEventKind::ParamChange,
            "lab",
            &AuditPayload::Other("o1".into()),
        )
        .unwrap();
        e.append(
            &AuditEventKind::IncidentReview,
            "lab",
            &AuditPayload::Other("f1".into()),
        )
        .unwrap();

        let period = DateRange::new(day, day).unwrap();
        let policy = RetentionPolicy {
            kind: RetentionKind::Permanent,
            duration: Duration::from_micros(0),
            backup_required: true,
        };
        let id = e.archive(&period, &policy).unwrap();

        let res = e.query(&AuditQuery {
            archive_id: Some(id),
            ..AuditQuery::default()
        });
        let original = e.query(&AuditQuery::default()).events;
        assert_eq!(
            res.events, original,
            "archive replay must equal original bitwise"
        );
        assert_eq!(res.total, 2);

        let st = e.state.lock().unwrap();
        let (_, stored_policy, events) = st.archives.get(&id.0).expect("archive retained");
        assert_eq!(stored_policy.kind, RetentionKind::Permanent);
        assert_eq!(events.len(), 2);
    }
}
