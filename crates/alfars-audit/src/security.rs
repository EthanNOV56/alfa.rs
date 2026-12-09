//! Security event recording (audit-surface §1.1; algo A-08).

use alfars_core::time::Timestamp;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SecurityEventKind {
    KeyOperation,
    NetworkBoundaryChange,
    RedactionRuleVersion,
    AccessDenied,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SecurityEvent {
    pub kind: SecurityEventKind,
    pub at: Timestamp,
    pub actor: String,
    pub detail: String,
    pub version: Option<String>,
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::query::AuditQuery;
    use crate::{AuditEngine, AuditEventKind, AuditPayload, SignerHandle};
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::FrozenClock;

    #[test]
    fn security_events_always_recorded() {
        let mut e = AuditEngine::new(
            &FrozenClock::new(Timestamp(1)),
            SignerHandle::new(),
            StorageHandle(1),
        );
        let sec = SecurityEvent {
            kind: SecurityEventKind::KeyOperation,
            at: Timestamp(1),
            actor: "kms".into(),
            detail: "rotate".into(),
            version: None,
        };
        e.append(
            &AuditEventKind::SecurityEvent,
            "kms",
            &AuditPayload::Security(sec),
        )
        .unwrap();
        let q = AuditQuery {
            period: None,
            kinds: vec![AuditEventKind::SecurityEvent],
            actor: None,
            subject: None,
            consumer: None,
            archive_id: None,
            limit: None,
        };
        assert_eq!(e.query(&q).total, 1);
    }
}
