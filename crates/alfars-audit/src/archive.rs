//! Archive, retention and integrity (audit-surface §1.2; algo A-04).

use alfars_core::temporal::{Duration, Timestamp};

pub use alfars_core::contracts::audit_ids::ArchiveId;

#[derive(Debug, Clone, PartialEq)]
pub struct RetentionPolicy {
    pub kind: RetentionKind,
    pub duration: Duration,
    pub backup_required: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetentionKind {
    Permanent,
    Ttl,
    Regulatory,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ArchiveResult {
    pub refs: Vec<ArchiveId>,
    pub retention: Vec<RetentionPolicy>,
    pub integrity: Option<IntegrityReport>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IntegrityReport {
    pub archive_id: ArchiveId,
    pub checked_at: Timestamp,
    pub ok: bool,
    pub details: Vec<String>,
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::query::AuditQuery;
    use crate::{AuditEngine, AuditEventKind, AuditPayload, SignerHandle};
    use alfars_core::ids::StorageHandle;
    use alfars_core::temporal::{Date, DateRange, FrozenClock, Timestamp};

    fn engine() -> AuditEngine {
        AuditEngine::new(
            &FrozenClock::new(Timestamp(1)),
            SignerHandle::new(),
            StorageHandle(1),
        )
    }

    #[test]
    fn audit_archive_replay_bitwise() {
        let mut e = engine();
        e.append(
            &AuditEventKind::OrderSubmitted,
            "algo",
            &AuditPayload::Other("o1".into()),
        )
        .unwrap();
        e.append(
            &AuditEventKind::Fill,
            "algo",
            &AuditPayload::Other("f1".into()),
        )
        .unwrap();
        let period = DateRange {
            start: Date(2),
            end: Date(3),
        };
        let policy = RetentionPolicy {
            kind: RetentionKind::Permanent,
            duration: Duration::from_micros(0),
            backup_required: true,
        };
        let id = e.archive(&period, &policy).unwrap();
        let q = AuditQuery {
            period: None,
            kinds: vec![],
            actor: None,
            subject: None,
            consumer: None,
            archive_id: Some(id),
            limit: None,
        };
        let res = e.query(&q);
        let original = e.state.lock().unwrap().events.clone();
        assert_eq!(
            res.events, original,
            "archive replay must equal original bitwise"
        );
    }

    #[test]
    fn retention_policy_explicit_disposition() {
        let mut e = engine();
        e.append(
            &AuditEventKind::OrderSubmitted,
            "algo",
            &AuditPayload::Other("o1".into()),
        )
        .unwrap();
        let period = DateRange {
            start: Date(1),
            end: Date(2),
        };
        let policy = RetentionPolicy {
            kind: RetentionKind::Ttl,
            duration: Duration::from_micros(1),
            backup_required: false,
        };
        let id = e.archive(&period, &policy).unwrap();
        // No silent deletion: the archive and its events remain queryable.
        let st = e.state.lock().unwrap();
        let (_, stored_policy, events) = st.archives.get(&id.0).expect("archive retained");
        assert_eq!(stored_policy.kind, RetentionKind::Ttl);
        assert_eq!(events.len(), 1);
    }
}
