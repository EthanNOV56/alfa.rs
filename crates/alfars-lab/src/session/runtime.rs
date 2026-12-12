//! Session runtime surface: telemetry, watchdog, incident disposition,
//! release/rollback deployment records, and termination replay sidecar helpers
//! (`ADR-020` Stage 1a-iii).

use std::fmt::Display;
use std::path::Path;

use alfars_contracts::domain_ids::audit::{ApprovalId, ArchiveId};
use alfars_core::time::{DateRange, Timestamp, TradingDate};

use super::gates::{CheckStatus, PreflightCheck};
use crate::error::LabError;

// ---------------------------------------------------------------------------
// Telemetry, watchdog & incident disposition
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelemetryKind {
    Latency,
    Throughput,
    ErrorRate,
    QueueDepth,
    Resource,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TelemetryEvent {
    pub at: Timestamp,
    pub kind: TelemetryKind,
    pub module: String,
    pub metric: String,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WatchdogReport {
    pub self_ok: bool,
    pub checks: Vec<PreflightCheck>,
    pub at: Timestamp,
}

/// Error disposition protocol for mid-session incidents (F45).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorDisposition {
    StopNewOrders,
    CancelInFlight,
    Degrade,
    Continue,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IncidentProtocol {
    pub protocol_id: String,
    pub trigger: String,
    pub disposition: ErrorDisposition,
    pub steps: Vec<String>,
    pub audit_id: alfars_contracts::domain_ids::audit::ArchiveId,
}

/// Watchdog checks: persistence readable + clock sane (non-zero epoch).
/// Returns the full check list with per-check status; `self_ok` is the
/// conjunction (algo A-08).
pub(crate) fn watchdog_checks(
    persistence_ok: bool,
    persistence_detail: String,
    clock_ok: bool,
    clock_detail: String,
) -> Vec<PreflightCheck> {
    vec![
        PreflightCheck {
            name: "persistence.readable".into(),
            status: if persistence_ok {
                CheckStatus::Pass
            } else {
                CheckStatus::Fail
            },
            detail: persistence_detail,
        },
        PreflightCheck {
            name: "clock.sane".into(),
            status: if clock_ok {
                CheckStatus::Pass
            } else {
                CheckStatus::Fail
            },
            detail: clock_detail,
        },
    ]
}

// ---------------------------------------------------------------------------
// Release / rollback rituals & deployment records
// ---------------------------------------------------------------------------

/// Release plan. B4 finalizes `version`/`config_version` as required inputs:
/// design 14 F44/G19 bind the release version with the config version before
/// the deploy ritual may run.
#[derive(Debug, Clone, PartialEq)]
pub struct ReleasePlan {
    pub release_id: String,
    pub version: String,
    pub config_version: String,
    pub target: String,
    pub shadow: bool,
    pub takeover_steps: Vec<ReleaseStep>,
    pub window: DateRange,
    pub rollback: RollbackPlan,
    pub approval: Option<ApprovalId>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReleaseStep {
    pub name: String,
    pub kind: ReleaseStepKind,
    pub status: StepStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReleaseStepKind {
    Canary,
    Shadow,
    Warmup,
    Cutover,
    Rollback,
    OwnershipTransfer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepStatus {
    Pending,
    Running,
    Succeeded,
    Failed,
    Skipped,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RollbackPlan {
    pub trigger: String,
    pub steps: Vec<String>,
    pub compatibility: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DeploymentRecord {
    pub release_id: String,
    pub version: String,
    pub config_version: String,
    pub env_diff: Option<String>,
    pub at: Timestamp,
    pub audit_id: ArchiveId,
}

// ---------------------------------------------------------------------------
// Termination policy formatting, decision-timestamp & sidecar helpers
// ---------------------------------------------------------------------------

pub(crate) fn invalid(detail: impl Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("termination replay context: {detail}"),
    }
}

pub(crate) fn termination_policy_tag(
    fingerprint: Option<&str>,
    cutoff_micros: Option<u64>,
) -> serde_json::Value {
    match (fingerprint, cutoff_micros) {
        (Some(fingerprint), Some(data_cutoff_micros)) => serde_json::json!({
            "policy": "public-termination-exit.v1",
            "source_fingerprint": fingerprint,
            "data_cutoff_micros": data_cutoff_micros,
        }),
        _ => serde_json::Value::Null,
    }
}

pub(crate) fn decision_at(date: TradingDate) -> Result<Timestamp, LabError> {
    let micros = date
        .days()
        .checked_mul(86_400_000_000)
        .and_then(|n| n.checked_add(3_600_000_000))
        .ok_or_else(|| invalid("decision time overflow"))?;
    Ok(Timestamp::from_micros(micros))
}

pub(crate) fn write_sidecar_payload(
    payload: &impl serde::Serialize,
    path: &Path,
) -> Result<(), LabError> {
    let bytes = serde_json::to_vec(payload).map_err(invalid)?;
    let options = alfars_persistence::atomic::AtomicWriteOptions {
        create_parents: true,
        unix_mode: Some(0o600),
        sync_parent: true,
    };
    alfars_persistence::atomic::write_bytes_atomic(path, &bytes, &options).map_err(invalid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_sidecar_payload_is_atomic_and_owner_only() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("nested").join("termination_sidecar.json");
        let payload = serde_json::json!({
            "policy": "public-termination-exit.v1",
            "records": 3,
        });
        write_sidecar_payload(&payload, &target).unwrap();

        let loaded: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&target).unwrap()).unwrap();
        assert_eq!(loaded, payload);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&target).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "termination sidecar must be owner-only 0o600");
        }

        // Atomic overwrite preserves valid JSON with no torn state.
        let updated = serde_json::json!({
            "policy": "public-termination-exit.v1",
            "records": 7,
        });
        write_sidecar_payload(&updated, &target).unwrap();
        let reloaded: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&target).unwrap()).unwrap();
        assert_eq!(reloaded, updated);
    }
}
