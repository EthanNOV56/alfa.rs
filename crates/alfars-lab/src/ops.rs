//! Operations surface: telemetry, watchdog, incident disposition and ops
//! declarations (lab-surface §1.5/§1.6; algo lab-orchestration A-06/A-08).

use alfars_core::time::{DateRange, Duration, Timestamp};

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

/// Structured logging declaration (logs = troubleshooting; event stream =
/// fact baseline). B4 keeps the declaration type; enforcement is B5 wiring.
#[derive(Debug, Clone, PartialEq)]
pub struct StructuredLogDecl {
    pub levels: Vec<String>,
    pub modules: Vec<String>,
    pub business_id: String,
    pub metrics: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PerformanceBudget {
    pub budget_id: String,
    pub latency_budget: Duration,
    pub throughput_min: f64,
    pub alert_on_exceed: bool,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AlertRecord {
    pub alert_id: String,
    pub severity: AlertSeverity,
    pub summary: String,
    pub at: Timestamp,
    pub status: AlertStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlertSeverity {
    Info,
    Warning,
    Critical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlertStatus {
    Open,
    Acknowledged,
    Resolved,
    FalsePositive,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DependencyDecl {
    pub kind: DependencyKind,
    pub name: String,
    pub expires_at: Option<Timestamp>,
    pub renew_window: Option<Duration>,
    pub owner: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DependencyKind {
    TlsCertificate,
    ApiToken,
    MarketSubscription,
    FeeContract,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OncallShift {
    pub shift_id: String,
    pub window: DateRange,
    pub primary: String,
    pub escalation: Vec<String>,
}

/// Opaque runbook reference (declaration only; content lives outside lab).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RunbookId(pub String);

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
