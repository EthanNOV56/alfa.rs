//! Reconciliation ledger (audit-surface §1.6; algo A-06).

use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ReconSeverity {
    Info,
    Warning,
    Critical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ReconStatus {
    Open,
    AutoSettled,
    Escalated,
    Closed,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReconLedgerEntry {
    pub entry_id: String,
    pub source: String,
    pub instrument: Option<InstrumentId>,
    pub expected: f64,
    pub actual: f64,
    pub delta: f64,
    pub severity: ReconSeverity,
    pub status: ReconStatus,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReconLedgerState {
    pub entries: Vec<ReconLedgerEntry>,
    pub open_count: usize,
    pub version: String,
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::{AuditEngine, AuditError, SignerHandle};
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::FrozenClock;

    fn entry() -> ReconLedgerEntry {
        ReconLedgerEntry {
            entry_id: "r1".into(),
            source: "broker".into(),
            instrument: None,
            expected: 100.0,
            actual: 99.0,
            delta: 1.0,
            severity: ReconSeverity::Warning,
            status: ReconStatus::Open,
            at: Timestamp(1),
        }
    }

    #[test]
    fn recon_entry_state_machine() {
        let mut e = AuditEngine::new(
            &FrozenClock::new(Timestamp(1)),
            SignerHandle::new(),
            StorageHandle(1),
        );
        e.open_recon(&entry()).unwrap();
        // Open -> Closed directly is a jump: rejected.
        assert_eq!(
            e.close_recon("r1", "n/a"),
            Err(AuditError::ValidationFailed)
        );
        // Open -> AutoSettled -> Closed is the legal path.
        e.state.lock().unwrap().recon.get_mut("r1").unwrap().status = ReconStatus::AutoSettled;
        assert!(e.close_recon("r1", "reconciled").is_ok());
        let st = e.state.lock().unwrap();
        assert_eq!(st.recon["r1"].status, ReconStatus::Closed);
    }
}
