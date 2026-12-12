//! Session runtime surface: telemetry, watchdog, incident disposition,
//! and release/rollback deployment records (`ADR-020` / `ADR-024`).

use alfars_contracts::domain_ids::audit::{ApprovalId, ArchiveId};
use alfars_core::time::{DateRange, Timestamp};

use super::gates::{CheckStatus, PreflightCheck};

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
