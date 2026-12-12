//! Operations surface: telemetry, watchdog, incident disposition and ops
//! declarations (lab-surface §1.5/§1.6; algo lab-orchestration A-06/A-08).

use alfars_core::time::Timestamp;

use super::gates::{CheckStatus, PreflightCheck};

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
pub fn watchdog_checks(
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
