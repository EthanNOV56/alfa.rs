//! Dual-control package exchange audit entries (ADR-017).
//!
//! Pure leaf module over clean core L1 [`CheckpointStore`] and L0a bounded JSON codecs.

use alfars_core::codec::canonical_json::canonical_json_to_vec_bounded;
use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_persistence::{Checkpoint, CheckpointStore, PersistenceError, PersistenceStore};
use serde::{Deserialize, Serialize};

/// Shared cross-instance persistence checkpoint key prefix for exchange audit records.
const EXCHANGE_AUDIT_PREFIX: &str = "lab.exchange.audit.";

/// Internal JSON byte cap for exchange audit entries and approval evidence (1 MiB).
const MAX_EXCHANGE_AUDIT_BYTES: usize = 1024 * 1024;

/// Dual-control package exchange audit event kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExchangeKind {
    Publish,
    Pull,
    Approval,
}

/// Shared exchange audit record persisted under `"lab.exchange.audit.{package_id}"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExchangeAuditEntry {
    pub kind: ExchangeKind,
    pub artifact_ref: String,
    pub writer_role: String,
    pub actor: Option<String>,
    pub evidence: Option<String>,
    pub at: u64,
}

#[derive(Debug, Deserialize)]
struct ApprovalEvidence {
    fingerprint_ref: String,
    release_diff_summary: String,
    gate_conclusion_ref: String,
    approver: String,
    at: u64,
}

impl ExchangeAuditEntry {
    /// Validates F-14 dual-control approval evidence JSON using bounded L0a deserialization
    /// (`deserialize_json_bounded`, rejecting duplicate keys, oversized inputs, and deep nesting).
    #[must_use]
    pub fn approval_evidence_ok(&self) -> bool {
        if self.kind != ExchangeKind::Approval {
            return true;
        }
        let Some(actor) = self.actor.as_deref() else {
            return false;
        };
        if actor.is_empty() || actor.trim() != actor {
            return false;
        }
        let Some(evidence) = self.evidence.as_deref() else {
            return false;
        };
        let limits = JsonLimits::new(MAX_EXCHANGE_AUDIT_BYTES, JsonLimits::DEFAULT_MAX_DEPTH);
        let Ok(ev) = deserialize_json_bounded::<ApprovalEvidence>(evidence.as_bytes(), limits)
        else {
            return false;
        };
        ev.approver == actor
            && ev.at == self.at
            && !ev.fingerprint_ref.trim().is_empty()
            && !ev.release_diff_summary.trim().is_empty()
            && !ev.gate_conclusion_ref.trim().is_empty()
    }

    /// Persists `self` as bounded canonical JSON into clean core L1 [`CheckpointStore`]
    /// at key `"lab.exchange.audit.{package_id}"`.
    pub fn record(
        &self,
        store: &PersistenceStore,
        package_id: &str,
    ) -> Result<(), PersistenceError> {
        let json = canonical_json_to_vec_bounded(self, MAX_EXCHANGE_AUDIT_BYTES)
            .map_err(|e| PersistenceError::Internal(format!("exchange entry serialize: {e}")))?;
        let key = format!("{EXCHANGE_AUDIT_PREFIX}{package_id}");
        CheckpointStore::new(store).save(&Checkpoint::new(key), &json)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::ids::StorageHandle;

    fn approval_entry(actor: Option<&str>, evidence: Option<&str>, at: u64) -> ExchangeAuditEntry {
        ExchangeAuditEntry {
            kind: ExchangeKind::Approval,
            artifact_ref: "pkg.1".into(),
            writer_role: "refresh".into(),
            actor: actor.map(str::to_string),
            evidence: evidence.map(str::to_string),
            at,
        }
    }

    #[test]
    fn approval_evidence_validates_strictly_and_rejects_duplicate_keys() {
        let good = r#"{"fingerprint_ref":"fp-1","release_diff_summary":"diff","gate_conclusion_ref":"gate-ok","approver":"alice","at":42}"#;
        assert!(approval_entry(Some("alice"), Some(good), 42).approval_evidence_ok());

        // Non-approval kinds always pass
        let publish = ExchangeAuditEntry {
            kind: ExchangeKind::Publish,
            artifact_ref: "pkg.1".into(),
            writer_role: "research".into(),
            actor: None,
            evidence: None,
            at: 42,
        };
        assert!(publish.approval_evidence_ok());

        // Rejections: missing/blank actor, forged approver, mismatched at, missing/empty/non-string fields, duplicate keys
        let cases = [
            approval_entry(None, Some(good), 42),
            approval_entry(Some(" "), Some(good), 42),
            approval_entry(Some("bob"), Some(good), 42),
            approval_entry(Some("alice"), Some(good), 43),
            approval_entry(Some("alice"), None, 42),
            approval_entry(Some("alice"), Some("{bad-json"), 42),
            approval_entry(
                Some("alice"),
                Some(
                    r#"{"fingerprint_ref":"","release_diff_summary":"diff","gate_conclusion_ref":"g","approver":"alice","at":42}"#,
                ),
                42,
            ),
            approval_entry(
                Some("alice"),
                Some(
                    r#"{"fingerprint_ref":123,"release_diff_summary":"diff","gate_conclusion_ref":"g","approver":"alice","at":42}"#,
                ),
                42,
            ),
            approval_entry(
                Some("alice"),
                Some(
                    r#"{"fingerprint_ref":"fp-1","release_diff_summary":"diff","gate_conclusion_ref":"g","approver":"mallory","approver":"alice","at":42}"#,
                ),
                42,
            ),
        ];
        for bad in cases {
            assert!(!bad.approval_evidence_ok(), "expected reject for {bad:?}");
        }
    }

    #[test]
    fn record_persists_canonical_json_under_exchange_audit_prefix() {
        let store = PersistenceStore::new(StorageHandle(1), "v1".into());
        let entry = ExchangeAuditEntry {
            kind: ExchangeKind::Pull,
            artifact_ref: "pkg-42.1".into(),
            writer_role: "refresh".into(),
            actor: None,
            evidence: None,
            at: 100,
        };
        entry.record(&store, "pkg-42").unwrap();
        let raw = CheckpointStore::new(&store)
            .load(&Checkpoint::new("lab.exchange.audit.pkg-42"))
            .unwrap();
        let decoded: ExchangeAuditEntry = deserialize_json_bounded(
            &raw,
            JsonLimits::new(MAX_EXCHANGE_AUDIT_BYTES, JsonLimits::DEFAULT_MAX_DEPTH),
        )
        .unwrap();
        assert_eq!(decoded, entry);
    }
}
