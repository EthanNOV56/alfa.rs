//! Clean core L3 HTTP routes and `spawn_blocking` isolation
//! (Depth 2 — depends strictly on `{config, error, middleware}`).

use std::sync::{Arc, Mutex};

use alfars_contracts::domain_ids::audit::ArchiveId;
use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_core::ids::Sha256Hex;
use alfars_core::time::{DateRange, MarketTz, Timestamp};
use alfars_lab::{
    AlfarsLab, CheckStatus, DeclarativeFactorPage, DeclarativeFactorRecord,
    DeclarativeFactorWarehouse, DeclarativeWarehouseSummary, DeploymentRecord, ErrorDisposition,
    FactorRole, GateKind, GateRequest, GateVerdict, IncidentProtocol, PreflightCheck, ReleasePlan,
    RollbackPlan, TelemetryKind,
};
use axum::{
    Extension, Json, Router,
    extract::{DefaultBodyLimit, Path, Query, Request, State, rejection::QueryRejection},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::OwnedSemaphorePermit;

use crate::config::{
    DEFAULT_TELEMETRY_LIMIT, DEFAULT_WAREHOUSE_LIMIT, MAX_BODY_BYTES, MAX_JSON_DEPTH,
    MAX_TELEMETRY_LIMIT, MAX_WAREHOUSE_LIMIT,
};
use crate::error::ApiError;
use crate::middleware::{BoundedJson, EmptyObject, RequestConcurrencyPermit, read_json_bytes};

const MAX_FACTOR_NAME_BYTES: usize = 256;

/// Shared server state injected into Axum handlers.
#[derive(Clone)]
pub(crate) struct AppState {
    pub(crate) lab: Arc<Mutex<AlfarsLab>>,
    pub(crate) warehouse: Option<Arc<DeclarativeFactorWarehouse>>,
    pub(crate) audit_wal_configured: bool,
}

fn take_permit(
    permit: Option<Extension<RequestConcurrencyPermit>>,
) -> Option<OwnedSemaphorePermit> {
    permit.and_then(|Extension(holder)| holder.take())
}

async fn run_blocking<T: Send + 'static>(
    permit: Option<OwnedSemaphorePermit>,
    work: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        work()
    })
    .await
    .map_err(|err| ApiError::internal("spawn_blocking", err))?
}

async fn run_lab<T: Send + 'static>(
    lab: &Arc<Mutex<AlfarsLab>>,
    permit: Option<OwnedSemaphorePermit>,
    work: impl FnOnce(&mut AlfarsLab) -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    let lab = Arc::clone(lab);
    run_blocking(permit, move || {
        let mut guard = lab
            .lock()
            .map_err(|_| ApiError::internal("lab_mutex", "lab state lock poisoned"))?;
        work(&mut guard)
    })
    .await
}

fn require_warehouse(state: &AppState) -> Result<Arc<DeclarativeFactorWarehouse>, ApiError> {
    state.warehouse.clone().ok_or_else(|| {
        ApiError::service_unavailable("warehouse_not_configured", "warehouse is not configured")
    })
}

fn check_limit(raw: Option<usize>, default: usize, max: usize) -> Result<usize, ApiError> {
    let limit = raw.unwrap_or(default);
    if limit == 0 || limit > max {
        return Err(ApiError::bad_request(
            "invalid_query",
            format!("limit must be between 1 and {max}"),
        ));
    }
    Ok(limit)
}

fn require_non_empty(
    values: &[&str],
    code: &'static str,
    message: &'static str,
) -> Result<(), ApiError> {
    if values.iter().any(|s| s.trim().is_empty()) {
        return Err(ApiError::bad_request(code, message));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Request DTOs (strict `deny_unknown_fields`) & Stable Enum Wire Codecs
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TelemetryQuery {
    limit: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WarehouseFactorsQuery {
    status: Option<String>,
    freshness: Option<String>,
    family_id: Option<String>,
    role: Option<String>,
    pillar: Option<String>,
    search: Option<String>,
    after: Option<String>,
    limit: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GateReq {
    kind: String,
    inputs: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
struct RollbackReq {
    release_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IncidentReq {
    protocol_id: String,
    trigger: String,
    disposition: String,
    steps: Vec<String>,
}

fn checks_to_json(checks: Vec<PreflightCheck>) -> Vec<Value> {
    checks
        .into_iter()
        .map(|c| {
            let status = match c.status {
                CheckStatus::Pass => "pass",
                CheckStatus::Warn => "warn",
                CheckStatus::Fail => "fail",
            };
            json!({ "name": c.name, "status": status, "detail": c.detail })
        })
        .collect()
}

fn deploy_to_json(r: DeploymentRecord) -> Value {
    json!({
        "release_id": r.release_id,
        "version": r.version,
        "config_version": r.config_version,
        "audit_id": r.audit_id.as_u64(),
    })
}

const fn telemetry_kind_str(kind: TelemetryKind) -> &'static str {
    match kind {
        TelemetryKind::Latency => "latency",
        TelemetryKind::Throughput => "throughput",
        TelemetryKind::ErrorRate => "error_rate",
        TelemetryKind::QueueDepth => "queue_depth",
        TelemetryKind::Resource => "resource",
    }
}

fn parse_gate_kind(raw: &str) -> Result<GateKind, ApiError> {
    match raw {
        "SubmitGate" => Ok(GateKind::SubmitGate),
        "PreFlight" => Ok(GateKind::PreFlight),
        "ChannelSmoke" => Ok(GateKind::ChannelSmoke),
        "ParamConsistency" => Ok(GateKind::ParamConsistency),
        "CapacityMatch" => Ok(GateKind::CapacityMatch),
        "PreMarketSummary" => Ok(GateKind::PreMarketSummary),
        _ => Err(ApiError::bad_request(
            "invalid_gate_kind",
            "unknown gate kind",
        )),
    }
}

fn parse_disposition(raw: &str) -> Result<ErrorDisposition, ApiError> {
    match raw {
        "StopNewOrders" => Ok(ErrorDisposition::StopNewOrders),
        "CancelInFlight" => Ok(ErrorDisposition::CancelInFlight),
        "Degrade" => Ok(ErrorDisposition::Degrade),
        "Continue" => Ok(ErrorDisposition::Continue),
        _ => Err(ApiError::bad_request(
            "invalid_disposition",
            "unknown incident disposition",
        )),
    }
}

fn non_empty_opt(raw: Option<String>) -> Option<String> {
    raw.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

// ---------------------------------------------------------------------------
// Router & Handlers (11 Active Core Routes · 0 Legacy Imports)
// ---------------------------------------------------------------------------

pub(crate) fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/api/watchdog", get(watchdog))
        .route("/api/telemetry", get(telemetry))
        .route("/api/gate", post(gate))
        .route("/api/deploy", post(deploy))
        .route("/api/rollback", post(rollback))
        .route("/api/incident", post(incident))
        .route("/api/warehouse/summary", get(warehouse_summary))
        .route("/api/warehouse/factors", get(warehouse_factors))
        .route("/api/warehouse/factors/:name", get(warehouse_factor_get))
        .route("/api/audit/verify", post(audit_verify))
        .fallback(|| async { ApiError::not_found("not_found", "route not found") })
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(state)
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "module": "lab",
        "version": env!("CARGO_PKG_VERSION"),
        "warehouse_configured": state.warehouse.is_some(),
        "audit_wal_configured": state.audit_wal_configured,
    }))
}

async fn watchdog(
    State(state): State<AppState>,
    permit: Option<Extension<RequestConcurrencyPermit>>,
) -> Result<Json<Value>, ApiError> {
    run_lab(&state.lab, take_permit(permit), |lab| {
        let r = lab.watchdog();
        Ok(json!({ "self_ok": r.self_ok, "checks": checks_to_json(r.checks), "at": r.at.micros() }))
    })
    .await
    .map(Json)
}

async fn telemetry(
    State(state): State<AppState>,
    permit: Option<Extension<RequestConcurrencyPermit>>,
    query: Result<Query<TelemetryQuery>, QueryRejection>,
) -> Result<Json<Value>, ApiError> {
    let Query(params) =
        query.map_err(|_| ApiError::bad_request("invalid_query", "invalid telemetry query"))?;
    let limit = check_limit(params.limit, DEFAULT_TELEMETRY_LIMIT, MAX_TELEMETRY_LIMIT)?;
    run_lab(&state.lab, take_permit(permit), move |lab| {
        let all = lab.telemetry(lab.clock_now());
        let total = all.len();
        let events: Vec<Value> = all
            .into_iter()
            .skip(total.saturating_sub(limit))
            .map(|e| {
                json!({
                    "at": e.at.micros(),
                    "kind": telemetry_kind_str(e.kind),
                    "module": e.module,
                    "metric": e.metric,
                    "value": e.value,
                })
            })
            .collect();
        Ok(json!({ "events": events, "limit": limit, "total_available": total, "truncated": total > limit }))
    })
    .await
    .map(Json)
}

async fn gate(
    State(state): State<AppState>,
    permit: Option<Extension<RequestConcurrencyPermit>>,
    BoundedJson(req): BoundedJson<GateReq>,
) -> Result<Json<Value>, ApiError> {
    let kind = parse_gate_kind(&req.kind)?;
    run_lab(&state.lab, take_permit(permit), move |lab| {
        let r = lab.gate(&GateRequest { kind, inputs: req.inputs });
        let (verdict, detail) = match r.verdict {
            GateVerdict::Pass => ("pass", None),
            GateVerdict::Block { reason } => ("block", Some(reason)),
            GateVerdict::Warn { message } => ("warn", Some(message)),
        };
        Ok(json!({ "verdict": verdict, "verdict_detail": detail, "checks": checks_to_json(r.checks), "at": r.at.micros() }))
    })
    .await
    .map(Json)
}

async fn deploy(
    State(state): State<AppState>,
    permit: Option<Extension<RequestConcurrencyPermit>>,
    BoundedJson(req): BoundedJson<DeployReq>,
) -> Result<Json<Value>, ApiError> {
    require_non_empty(
        &[
            &req.release_id,
            &req.version,
            &req.config_version,
            &req.target,
        ],
        "invalid_deploy_request",
        "release_id, version, config_version, and target must be non-empty",
    )?;
    let start = Timestamp::from_micros(req.window_start)
        .date_in(MarketTz::Utc)
        .map_err(|_| ApiError::bad_request("invalid_window", "invalid window_start timestamp"))?;
    let end = Timestamp::from_micros(req.window_end)
        .date_in(MarketTz::Utc)
        .map_err(|_| ApiError::bad_request("invalid_window", "invalid window_end timestamp"))?;
    let window = DateRange::new(start, end).ok_or_else(|| {
        ApiError::bad_request("invalid_window", "window_start exceeds window_end")
    })?;
    let plan = ReleasePlan {
        release_id: req.release_id,
        version: req.version,
        config_version: req.config_version,
        target: req.target,
        shadow: req.shadow,
        takeover_steps: Vec::new(),
        window,
        rollback: RollbackPlan {
            trigger: "manual".into(),
            steps: Vec::new(),
            compatibility: String::new(),
        },
        approval: None,
    };
    run_lab(&state.lab, take_permit(permit), move |lab| {
        lab.deploy(&plan)
            .map(deploy_to_json)
            .map_err(ApiError::from_lab_error)
    })
    .await
    .map(Json)
}

async fn rollback(
    State(state): State<AppState>,
    permit: Option<Extension<RequestConcurrencyPermit>>,
    BoundedJson(req): BoundedJson<RollbackReq>,
) -> Result<Json<Value>, ApiError> {
    require_non_empty(
        &[&req.release_id],
        "invalid_rollback_request",
        "release_id must be non-empty",
    )?;
    run_lab(&state.lab, take_permit(permit), move |lab| {
        lab.rollback(&req.release_id)
            .map(deploy_to_json)
            .map_err(ApiError::from_lab_error)
    })
    .await
    .map(Json)
}

async fn incident(
    State(state): State<AppState>,
    permit: Option<Extension<RequestConcurrencyPermit>>,
    BoundedJson(req): BoundedJson<IncidentReq>,
) -> Result<Json<Value>, ApiError> {
    require_non_empty(
        &[&req.protocol_id, &req.trigger],
        "invalid_incident_request",
        "protocol_id and trigger must be non-empty",
    )?;
    let protocol = IncidentProtocol {
        protocol_id: req.protocol_id,
        trigger: req.trigger,
        disposition: parse_disposition(&req.disposition)?,
        steps: req.steps,
        audit_id: ArchiveId::new(0),
    };
    run_lab(&state.lab, take_permit(permit), move |lab| {
        let id = lab.incident(&protocol).map_err(ApiError::from_lab_error)?;
        Ok(json!({ "archive_id": id.as_u64() }))
    })
    .await
    .map(Json)
}

async fn warehouse_summary(
    State(state): State<AppState>,
    permit: Option<Extension<RequestConcurrencyPermit>>,
) -> Result<Json<DeclarativeWarehouseSummary>, ApiError> {
    let wh = require_warehouse(&state)?;
    run_blocking(take_permit(permit), move || {
        wh.summary().map_err(ApiError::from_warehouse_error)
    })
    .await
    .map(Json)
}

async fn warehouse_factors(
    State(state): State<AppState>,
    permit: Option<Extension<RequestConcurrencyPermit>>,
    query: Result<Query<WarehouseFactorsQuery>, QueryRejection>,
) -> Result<Json<DeclarativeFactorPage>, ApiError> {
    let wh = require_warehouse(&state)?;
    let Query(p) =
        query.map_err(|_| ApiError::bad_request("invalid_query", "invalid warehouse query"))?;
    let limit = check_limit(p.limit, DEFAULT_WAREHOUSE_LIMIT, MAX_WAREHOUSE_LIMIT)?;
    let status = non_empty_opt(p.status).unwrap_or_else(|| "any".to_string());
    let freshness = non_empty_opt(p.freshness).unwrap_or_else(|| "any".to_string());
    let role = non_empty_opt(p.role)
        .map(|raw| FactorRole::parse(&raw).map_err(ApiError::from_warehouse_error))
        .transpose()?;
    let (family_id, pillar, search, after) = (
        non_empty_opt(p.family_id),
        non_empty_opt(p.pillar),
        non_empty_opt(p.search),
        non_empty_opt(p.after),
    );
    run_blocking(take_permit(permit), move || {
        wh.list_filtered(
            &status,
            &freshness,
            family_id.as_deref(),
            None,
            role,
            pillar.as_deref(),
            search.as_deref(),
            after.as_deref(),
            limit,
        )
        .map_err(ApiError::from_warehouse_error)
    })
    .await
    .map(Json)
}

async fn warehouse_factor_get(
    State(state): State<AppState>,
    permit: Option<Extension<RequestConcurrencyPermit>>,
    Path(name): Path<String>,
) -> Result<Json<DeclarativeFactorRecord>, ApiError> {
    let wh = require_warehouse(&state)?;
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_FACTOR_NAME_BYTES {
        return Err(ApiError::bad_request(
            "invalid_factor_name",
            "factor release_id must be 1..=256 bytes",
        ));
    }
    let id = trimmed.to_string();
    run_blocking(take_permit(permit), move || {
        wh.get(&id).map_err(ApiError::from_warehouse_error)
    })
    .await
    .map(Json)
}

async fn audit_verify(
    State(state): State<AppState>,
    req: Request,
) -> Result<Json<Value>, ApiError> {
    let permit = req
        .extensions()
        .get::<RequestConcurrencyPermit>()
        .and_then(RequestConcurrencyPermit::take);
    if let Some(bytes) = read_json_bytes(req, &state, true).await? {
        let _empty: EmptyObject =
            deserialize_json_bounded(&bytes, JsonLimits::new(MAX_BODY_BYTES, MAX_JSON_DEPTH))
                .map_err(ApiError::from_json_error)?;
    }
    run_lab(&state.lab, permit, |lab| {
        let opt = lab
            .audit_engine()
            .verify_wal_chain()
            .map_err(ApiError::from_audit_verify_error)?;
        let (configured, valid_frames, valid_bytes, last_seq, head_hash, truncated_tail_bytes) =
            match opt {
                Some(r) => (
                    true,
                    r.valid_frames,
                    r.valid_bytes,
                    r.last_seq.map(|s| s.0),
                    Some(Sha256Hex::<()>::from_bytes(r.head_hash).into_inner()),
                    r.truncated_tail_bytes,
                ),
                None => (false, 0, 0, None, None, 0),
            };
        Ok(json!({
            "configured": configured,
            "ok": true,
            "valid_frames": valid_frames,
            "valid_bytes": valid_bytes,
            "last_seq": last_seq,
            "head_hash": head_hash,
            "truncated_tail_bytes": truncated_tail_bytes,
        }))
    })
    .await
    .map(Json)
}
