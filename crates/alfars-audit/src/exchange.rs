//! Shared exchange audit entries (audit-surface §9/9-bis, cr-046).
//! Exchange events write to the shared audit key space (cross-instance
//! reconcilable by package_id), not only the local audit store.

use alfars_persistence::{Checkpoint, CheckpointStore, PersistenceError, PersistenceStore};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ExchangeKind {
    Publish,
    Pull,
    Approval,
    Finalize,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExchangeAuditEntry {
    pub kind: ExchangeKind,
    pub artifact_ref: String,
    pub writer_role: String,
    pub actor: Option<String>,
    pub evidence: Option<String>,
    pub at: u64,
}

impl ExchangeAuditEntry {
    /// Finalized approval evidence (F-14): JSON {fingerprint_ref, release_diff_summary,
    /// gate_conclusion_ref, approver, at}, with approver/at consistency checked against the entry.
    pub fn approval_evidence_ok(&self) -> bool {
        if self.kind != ExchangeKind::Approval {
            return true;
        }
        let Some(actor) = &self.actor else {
            return false;
        };
        let Some(evidence) = &self.evidence else {
            return false;
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(evidence) else {
            return false;
        };
        let approver = v["approver"].as_str().unwrap_or("");
        let at = v["at"].as_u64();
        approver == actor.as_str()
            && at == Some(self.at)
            && v["fingerprint_ref"].is_string()
            && v["release_diff_summary"].is_string()
            && v["gate_conclusion_ref"].is_string()
    }

    pub fn record(
        &self,
        store: &PersistenceStore,
        package_id: &str,
    ) -> Result<(), PersistenceError> {
        let json = serde_json::to_vec(self)
            .map_err(|e| PersistenceError::Internal(format!("exchange entry serialize: {e}")))?;
        let key = format!(
            "{}{}",
            alfars_persistence::legacy::lab_compat::exchange::AUDIT_PREFIX,
            package_id
        );
        CheckpointStore::new(store).save(&Checkpoint::new(key), &json)
    }
}
