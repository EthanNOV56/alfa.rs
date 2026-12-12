//! Lightweight Axum HTTP server projecting `AlfarsLab` orchestration and
//! factor-board endpoints over the native Rust persistence and audit backends.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
    )
)]

use std::sync::{Arc, Mutex, MutexGuard};

use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    routing::{get, post},
};
use serde::{Deserialize, Serialize};

use alfars_audit::{AuditEngine, SignerHandle};
use alfars_core::ids::StorageHandle;
use alfars_core::time::{Clock, DateRange, MarketTz, SystemClock, Timestamp};
use alfars_lab::legacy::execution_legacy::{LegacyLabExecutionExt, ResearchPackage};
use alfars_lab::legacy::task_graph::{
    ErrorClass, LegacyLabTaskGraphExt, RetryPolicy, TaskGraph, TaskId, TaskKind, TaskSpec,
};
use alfars_lab::{
    AlfarsLab, DeploymentRecord, ErrorDisposition, GateKind, GateRequest, GateVerdict,
    IncidentProtocol, LabError, ReleasePlan,
};
use alfars_persistence::PersistenceStore;

type SharedLab = Arc<Mutex<AlfarsLab>>;

fn lock_lab(lab: &SharedLab) -> Result<MutexGuard<'_, AlfarsLab>, (StatusCode, String)> {
    lab.lock().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "lab state lock poisoned".into(),
        )
    })
}

fn lab_err_status(e: LabError) -> (StatusCode, String) {
    match e {
        LabError::GateBlocked { .. }
        | LabError::IdempotencyConflict { .. }
        | LabError::Lookahead { .. }
        | LabError::Universe { .. }
        | LabError::UnsupportedFormat { .. } => (StatusCode::BAD_REQUEST, e.to_string()),
        LabError::TaskNotFound => (StatusCode::NOT_FOUND, "task not found".into()),
        LabError::ResourceLimit { .. } => (StatusCode::TOO_MANY_REQUESTS, e.to_string()),
        other => (StatusCode::INTERNAL_SERVER_ERROR, other.to_string()),
    }
}

fn parse_gate_kind(raw: &str) -> Result<GateKind, (StatusCode, String)> {
    match raw {
        "SubmitGate" => Ok(GateKind::SubmitGate),
        "PreFlight" => Ok(GateKind::PreFlight),
        "ChannelSmoke" => Ok(GateKind::ChannelSmoke),
        "ParamConsistency" => Ok(GateKind::ParamConsistency),
        "CapacityMatch" => Ok(GateKind::CapacityMatch),
        "PreMarketSummary" => Ok(GateKind::PreMarketSummary),
        other => Err((
            StatusCode::BAD_REQUEST,
            format!("unknown GateKind '{other}'"),
        )),
    }
}

fn format_bind_addr(host: &str, port_raw: &str) -> Result<String, String> {
    let trimmed_host = host.trim();
    if trimmed_host.is_empty() {
        return Err("ALFARS_HOST must not be empty".to_string());
    }
    let port: u16 = port_raw
        .trim()
        .parse()
        .map_err(|e| format!("invalid ALFARS_PORT {port_raw:?}: {e}"))?;
    let bare = trimmed_host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed_host);
    if bare.contains(':') {
        Ok(format!("[{bare}]:{port}"))
    } else {
        Ok(format!("{bare}:{port}"))
    }
}

#[derive(Deserialize)]
struct SubmitReq {
    tasks: Vec<TaskSpecJson>,
    edges: Vec<(String, String)>,
    version: String,
}

#[derive(Deserialize)]
struct TaskSpecJson {
    id: String,
    kind: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    retry_max_attempts: usize,
    retry_backoff_micros: u64,
    depends_on: Vec<String>,
}

impl TaskSpecJson {
    fn into_spec(self) -> Result<TaskSpec, String> {
        let kind = match self.kind.as_str() {
            "DataSync" => TaskKind::DataSync,
            "FactorRun" => TaskKind::FactorRun,
            "StratRun" => TaskKind::StratRun,
            "BookRun" => TaskKind::BookRun,
            "MineRun" => TaskKind::MineRun,
            "DiagRun" => TaskKind::DiagRun,
            "RiskRun" => TaskKind::RiskRun,
            "ReportRun" => TaskKind::ReportRun,
            "Publish" => TaskKind::Publish,
            "Backup" => TaskKind::Backup,
            "FactorReserve" => TaskKind::FactorReserve,
            "BacktestRun" => TaskKind::BacktestRun,
            "ReconcileRun" => TaskKind::ReconcileRun,
            "MatrixScreenRun" => TaskKind::MatrixScreenRun,
            "FactorBacktestRun" => TaskKind::FactorBacktestRun,
            "FactorBatchRun" => TaskKind::FactorBatchRun,
            other => return Err(format!("unknown TaskKind '{other}'")),
        };
        Ok(TaskSpec {
            id: TaskId::new(self.id),
            kind,
            inputs: self.inputs,
            outputs: self.outputs,
            retry: RetryPolicy {
                error_class: ErrorClass::NonRetryable,
                max_attempts: self.retry_max_attempts,
                backoff: alfars_core::time::Duration::from_micros(self.retry_backoff_micros),
            },
            depends_on: self.depends_on.into_iter().map(TaskId::new).collect(),
        })
    }
}

#[derive(Deserialize)]
struct GateReq {
    kind: String,
    inputs: Vec<String>,
}

#[derive(Deserialize)]
struct IdReq {
    task_id: String,
}

#[derive(Deserialize)]
struct DeployReq {
    release_id: String,
    version: String,
    config_version: String,
    target: String,
    shadow: bool,
    window_start: u64,
    window_end: u64,
}

#[derive(Deserialize)]
struct RollbackReq {
    release_id: String,
}

#[derive(Deserialize)]
struct IncidentReq {
    protocol_id: String,
    trigger: String,
    disposition: String,
    steps: Vec<String>,
}

#[derive(Serialize)]
struct HealthResp {
    status: &'static str,
    module: &'static str,
    version: &'static str,
}

#[derive(Serialize)]
struct WatchdogResp {
    self_ok: bool,
    checks: Vec<serde_json::Value>,
    at: u64,
}

#[derive(Serialize)]
struct SubmitResp {
    task_id: String,
}

#[derive(Serialize)]
struct RerunResp {
    task_id: String,
    state: String,
    started_at: u64,
    finished_at: Option<u64>,
    artifacts: Vec<String>,
}

#[derive(Serialize)]
struct GateResp {
    verdict: String,
    checks: Vec<serde_json::Value>,
    at: u64,
}

#[derive(Serialize)]
struct DeployResp {
    release_id: String,
    version: String,
    config_version: String,
    audit_id: u64,
}

#[derive(Serialize)]
struct TelemetryResp {
    events: Vec<serde_json::Value>,
}

#[derive(Serialize)]
struct IncidentResp {
    archive_id: u64,
}

fn build_lab() -> AlfarsLab {
    let clock: Box<dyn Clock> = Box::new(SystemClock::new());
    // cr-047: the bootstrap zero handle is an explicit sentinel (real storage seam = DEBT-043 disk backend; not silent).
    // revocation: switch to the real StorageHandle once B5 storage wiring lands.
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(0));
    AlfarsLab::new(
        clock,
        PersistenceStore::new(StorageHandle::new(0), "server".to_string()),
        audit,
    )
}

async fn health() -> Json<HealthResp> {
    Json(HealthResp {
        status: "ok",
        module: "lab",
        version: env!("CARGO_PKG_VERSION"),
    })
}

async fn watchdog(
    State(lab): State<SharedLab>,
) -> Result<Json<WatchdogResp>, (StatusCode, String)> {
    let report = lock_lab(&lab)?.watchdog();
    Ok(Json(WatchdogResp {
        self_ok: report.self_ok,
        checks: report
            .checks
            .iter()
            .map(|c| {
                serde_json::json!({
                    "name": c.name,
                    "status": format!("{:?}", c.status),
                    "detail": c.detail,
                })
            })
            .collect(),
        at: report.at.micros(),
    }))
}

async fn submit(
    State(lab): State<SharedLab>,
    Json(req): Json<SubmitReq>,
) -> Result<Json<SubmitResp>, (StatusCode, String)> {
    let tasks = req
        .tasks
        .into_iter()
        .map(TaskSpecJson::into_spec)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let graph = TaskGraph {
        tasks,
        edges: req
            .edges
            .into_iter()
            .map(|(a, b)| (TaskId::new(a), TaskId::new(b)))
            .collect(),
        version: req.version,
        concurrency_rules: vec![],
    };
    let id = lock_lab(&lab)?.submit(&graph).map_err(lab_err_status)?;
    Ok(Json(SubmitResp {
        task_id: id.as_str().to_string(),
    }))
}

async fn cancel(
    State(lab): State<SharedLab>,
    Json(req): Json<IdReq>,
) -> Result<StatusCode, (StatusCode, String)> {
    lock_lab(&lab)?
        .cancel(&TaskId::new(req.task_id))
        .map_err(lab_err_status)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn rerun(
    State(lab): State<SharedLab>,
    Json(req): Json<IdReq>,
) -> Result<Json<RerunResp>, (StatusCode, String)> {
    let report = lock_lab(&lab)?
        .rerun(&TaskId::new(req.task_id))
        .map_err(lab_err_status)?;
    Ok(Json(RerunResp {
        task_id: report.task_id.as_str().to_string(),
        state: format!("{:?}", report.state),
        started_at: report.started_at.micros(),
        finished_at: report.finished_at.map(|t| t.micros()),
        artifacts: report.artifacts,
    }))
}

async fn gate(
    State(lab): State<SharedLab>,
    Json(req): Json<GateReq>,
) -> Result<Json<GateResp>, (StatusCode, String)> {
    let kind = parse_gate_kind(&req.kind)?;
    let report = lock_lab(&lab)?.gate(&GateRequest {
        kind,
        inputs: req.inputs,
    });
    let verdict = match &report.verdict {
        GateVerdict::Pass => "Pass".to_string(),
        GateVerdict::Block { reason } => format!("Block:{reason}"),
        GateVerdict::Warn { message } => format!("Warn:{message}"),
    };
    Ok(Json(GateResp {
        verdict,
        checks: report
            .checks
            .iter()
            .map(|c| {
                serde_json::json!({
                    "name": c.name,
                    "status": format!("{:?}", c.status),
                    "detail": c.detail,
                })
            })
            .collect(),
        at: report.at.micros(),
    }))
}

async fn deploy(
    State(lab): State<SharedLab>,
    Json(req): Json<DeployReq>,
) -> Result<Json<DeployResp>, (StatusCode, String)> {
    let start = Timestamp::from_micros(req.window_start)
        .date_in(MarketTz::Utc)
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                format!("invalid window_start: {e}"),
            )
        })?;
    let end = Timestamp::from_micros(req.window_end)
        .date_in(MarketTz::Utc)
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("invalid window_end: {e}")))?;
    let window = DateRange::new(start, end)
        .ok_or((StatusCode::BAD_REQUEST, "window start > end".to_string()))?;
    let plan = ReleasePlan {
        release_id: req.release_id,
        version: req.version,
        config_version: req.config_version,
        target: req.target,
        shadow: req.shadow,
        takeover_steps: vec![],
        window,
        rollback: alfars_lab::RollbackPlan {
            trigger: "manual".into(),
            steps: vec![],
            compatibility: String::new(),
        },
        approval: None,
    };
    let record: DeploymentRecord = lock_lab(&lab)?.deploy(&plan).map_err(lab_err_status)?;
    Ok(Json(DeployResp {
        release_id: record.release_id,
        version: record.version,
        config_version: record.config_version,
        audit_id: record.audit_id.as_u64(),
    }))
}

async fn rollback(
    State(lab): State<SharedLab>,
    Json(req): Json<RollbackReq>,
) -> Result<Json<DeployResp>, (StatusCode, String)> {
    let record = lock_lab(&lab)?
        .rollback(&req.release_id)
        .map_err(lab_err_status)?;
    Ok(Json(DeployResp {
        release_id: record.release_id,
        version: record.version,
        config_version: record.config_version,
        audit_id: record.audit_id.as_u64(),
    }))
}

async fn telemetry(
    State(lab): State<SharedLab>,
) -> Result<Json<TelemetryResp>, (StatusCode, String)> {
    let events = lock_lab(&lab)?.telemetry(Timestamp::from_micros(u64::MAX));
    Ok(Json(TelemetryResp {
        events: events
            .iter()
            .map(|e| {
                serde_json::json!({
                    "at": e.at.micros(),
                    "kind": format!("{:?}", e.kind),
                    "module": e.module,
                    "metric": e.metric,
                    "value": e.value,
                })
            })
            .collect(),
    }))
}

async fn incident(
    State(lab): State<SharedLab>,
    Json(req): Json<IncidentReq>,
) -> Result<Json<IncidentResp>, (StatusCode, String)> {
    let disposition = match req.disposition.as_str() {
        "StopNewOrders" => ErrorDisposition::StopNewOrders,
        "CancelInFlight" => ErrorDisposition::CancelInFlight,
        "Degrade" => ErrorDisposition::Degrade,
        "Continue" => ErrorDisposition::Continue,
        _ => return Err((StatusCode::BAD_REQUEST, "unknown disposition".into())),
    };
    let protocol = IncidentProtocol {
        protocol_id: req.protocol_id,
        trigger: req.trigger,
        disposition,
        steps: req.steps,
        // cr-047: new incidents have no prior archive reference (0 = none sentinel, explicit, not silent).
        // revocation: injected by the real source after B5 wiring.
        audit_id: alfars_contracts::domain_ids::audit::ArchiveId::new(0),
    };
    let archive_id = lock_lab(&lab)?
        .incident(&protocol)
        .map_err(lab_err_status)?;
    Ok(Json(IncidentResp {
        archive_id: archive_id.as_u64(),
    }))
}

#[derive(Deserialize)]
struct PublishReq {
    package: String, // ResearchPackage JSON
}

#[derive(Deserialize)]
struct ApproveReq {
    package_id: String,
    version: String,
    actor: String,
    evidence: String,
}

#[derive(Deserialize)]
struct PullReq {
    package_id: String,
    version: String,
}

async fn publish(
    State(lab): State<SharedLab>,
    Json(req): Json<PublishReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let pkg: ResearchPackage = serde_json::from_str(&req.package).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            format!("package json invalid: {e}"),
        )
    })?;
    let id = lock_lab(&lab)?.publish(pkg).map_err(lab_err_status)?;
    Ok(Json(serde_json::json!({ "package_id": id })))
}

async fn approve(
    State(lab): State<SharedLab>,
    Json(req): Json<ApproveReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    lock_lab(&lab)?
        .approve(&req.package_id, &req.version, &req.actor, &req.evidence)
        .map_err(lab_err_status)?;
    Ok(Json(
        serde_json::json!({ "approved": format!("{}.{}", req.package_id, req.version) }),
    ))
}

async fn pull(
    State(lab): State<SharedLab>,
    Json(req): Json<PullReq>,
) -> Result<Json<DeploymentRecord>, (StatusCode, String)> {
    // Production pull: deploy_package (idempotent + fingerprint + reference-data version check, cr-046 I-32/I-38).
    let record = lock_lab(&lab)?
        .deploy_package(&req.package_id, &req.version)
        .map_err(lab_err_status)?;
    Ok(Json(record))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let state: SharedLab = Arc::new(Mutex::new(build_lab()));
    let app = Router::new()
        .route("/health", get(health))
        .route("/api/watchdog", get(watchdog))
        .route("/api/submit", post(submit))
        .route("/api/cancel", post(cancel))
        .route("/api/rerun", post(rerun))
        .route("/api/gate", post(gate))
        .route("/api/deploy", post(deploy))
        .route("/api/rollback", post(rollback))
        .route("/api/telemetry", get(telemetry))
        .route("/api/incident", post(incident))
        .route("/api/publish", post(publish))
        .route("/api/approve", post(approve))
        .route("/api/pull", post(pull))
        .with_state(state);
    let host = std::env::var("ALFARS_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let port = std::env::var("ALFARS_PORT").unwrap_or_else(|_| "8000".to_string());
    let addr = format_bind_addr(&host, &port)?;
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!(
        addr = %addr,
        version = env!("CARGO_PKG_VERSION"),
        "alfars-server listening"
    );
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn health_uses_cargo_pkg_version() {
        let Json(resp) = health().await;
        assert_eq!(resp.status, "ok");
        assert_eq!(resp.module, "lab");
        assert_eq!(resp.version, env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn parse_gate_kind_rejects_unknown_with_400() {
        assert_eq!(parse_gate_kind("SubmitGate"), Ok(GateKind::SubmitGate));
        assert_eq!(parse_gate_kind("PreFlight"), Ok(GateKind::PreFlight));
        assert_eq!(
            parse_gate_kind("PreMarketSummary"),
            Ok(GateKind::PreMarketSummary)
        );
        let err = parse_gate_kind("NotAGate").expect_err("unknown GateKind must return 400");
        assert_eq!(err.0, StatusCode::BAD_REQUEST);
        assert!(err.1.contains("NotAGate"));
    }

    #[test]
    fn lab_err_status_maps_client_and_rate_limit_codes() {
        assert_eq!(
            lab_err_status(LabError::Lookahead {
                detail: "cutoff".into()
            })
            .0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            lab_err_status(LabError::Universe {
                detail: "missing".into()
            })
            .0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            lab_err_status(LabError::TaskNotFound).0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            lab_err_status(LabError::ResourceLimit {
                detail: "budget".into()
            })
            .0,
            StatusCode::TOO_MANY_REQUESTS
        );
    }

    #[test]
    fn format_bind_addr_handles_ipv4_ipv6_and_invalid_ports() {
        assert_eq!(
            format_bind_addr("127.0.0.1", "8000").expect("ipv4"),
            "127.0.0.1:8000"
        );
        assert_eq!(format_bind_addr("::1", "8080").expect("ipv6"), "[::1]:8080");
        assert_eq!(
            format_bind_addr("[::1]", "8080").expect("bracketed ipv6"),
            "[::1]:8080"
        );
        assert!(format_bind_addr("127.0.0.1", "not-a-port").is_err());
        assert!(format_bind_addr("  ", "8000").is_err());
    }
}
