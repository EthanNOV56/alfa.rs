use std::path::PathBuf;

use pyo3::exceptions::{PyFileNotFoundError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyDict, PyList, PyString};

use alfars_audit::{
    AUDIT_WAL_FORMAT_VERSION, AuditEngine, AuditError, AuditQuery, AuditWalConfig,
    DEFAULT_AUDIT_MAX_FILE_BYTES, DEFAULT_AUDIT_MAX_FRAME_BYTES, DEFAULT_AUDIT_MAX_JSON_DEPTH,
    PlanTargetRef, SignedAuditEvent, SignerHandle,
    reconcile_plan_fills as audit_reconcile_plan_fills,
};
use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;
use alfars_contracts::trading::exec::{Fill, FillStatus, OrderId, PartialReason, RejectReason};
use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_core::ids::{InstrumentId, Sha256Hex};
use alfars_core::time::{FrozenClock, Timestamp};
use alfars_distributed::coordination_audit::{
    ResearchCoordinationAuditKind, replay_research_coordination,
};
use alfars_persistence::PersistenceError;
use alfars_persistence::wal::{WalConfig, WalOpenMode, WalSyncPolicy};

use super::AlfarsError;
use super::conversions::nonnegative_u64_arg;

/// Execution reconciliation summary comparing expected vs. realized fill quantities and slippage.
#[pyclass(name = "ExecutionReconcileReport", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyExecutionReconcileReport {
    pub inner: alfars_audit::recon::ExecutionReconcileReport,
}

#[pymethods]
impl PyExecutionReconcileReport {
    #[getter]
    fn plan_id(&self) -> String {
        self.inner.plan_id.clone()
    }
    #[getter]
    fn expected_qty(&self) -> f64 {
        self.inner.expected_qty
    }
    #[getter]
    fn actual_qty(&self) -> f64 {
        self.inner.actual_qty
    }
    #[getter]
    fn fill_rate(&self) -> f64 {
        self.inner.fill_rate
    }
    #[getter]
    fn slippage_bps(&self) -> f64 {
        self.inner.slippage_bps
    }
    #[getter]
    fn deviation(&self) -> f64 {
        self.inner.deviation
    }
    #[getter]
    fn format_version(&self) -> String {
        self.inner.format_version.clone()
    }
    #[getter]
    fn at(&self) -> u64 {
        self.inner.at
    }
    fn __repr__(&self) -> String {
        format!(
            "ExecutionReconcileReport(plan_id={:?}, fill_rate={:.4}, slippage_bps={:.2}, deviation={:.4})",
            self.inner.plan_id, self.inner.fill_rate, self.inner.slippage_bps, self.inner.deviation,
        )
    }
}

/// Executed paper/simulation fill entry carrying instrument id, quantity, fill price, and fees.
#[pyclass(name = "Fill", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyFill {
    pub inner: alfars_executor::Fill,
}

#[pymethods]
impl PyFill {
    #[getter]
    fn instrument(&self) -> u64 {
        self.inner.instrument.as_u64()
    }
    #[getter]
    fn filled_qty(&self) -> f64 {
        self.inner.filled_qty
    }
    #[getter]
    fn price(&self) -> f64 {
        self.inner.price
    }
    #[getter]
    fn fees(&self) -> f64 {
        self.inner.fees
    }
    fn __repr__(&self) -> String {
        format!(
            "Fill(instrument={}, filled_qty={}, price={}, fees={})",
            self.inner.instrument.as_u64(),
            self.inner.filled_qty,
            self.inner.price,
            self.inner.fees,
        )
    }
}

fn mapping_get<'py>(
    obj: &Bound<'py, PyAny>,
    key: &str,
    context: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if let Ok(d) = obj.cast::<PyDict>() {
        return d.get_item(key);
    }
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || !obj.hasattr("keys")?
        || !obj.hasattr("__getitem__")?
    {
        return Err(PyTypeError::new_err(format!(
            "{context} entries must be mappings"
        )));
    }
    match obj.get_item(key) {
        Ok(val) => Ok(Some(val)),
        Err(err) if err.is_instance_of::<PyKeyError>(obj.py()) => Ok(None),
        Err(err) => Err(err),
    }
}

fn require_mapping_field<'py>(
    obj: &Bound<'py, PyAny>,
    key: &str,
    context: &str,
) -> PyResult<Bound<'py, PyAny>> {
    mapping_get(obj, key, context)?.ok_or_else(|| {
        PyValueError::new_err(format!("{context} entry missing required key '{key}'"))
    })
}

fn finite_f64_field(obj: &Bound<'_, PyAny>, field: &str) -> PyResult<f64> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "{field} must be a finite float, not bool"
        )));
    }
    let val: f64 = obj
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{field} must be a finite float")))?;
    if !val.is_finite() {
        return Err(PyValueError::new_err(format!(
            "{field} must be finite (got {val})"
        )));
    }
    Ok(val)
}

fn fill_status_from_py(obj: Option<Bound<'_, PyAny>>) -> PyResult<FillStatus> {
    let Some(val) = obj else {
        return Ok(FillStatus::Filled);
    };
    if val.is_none() {
        return Ok(FillStatus::Filled);
    }
    let s: String = val
        .extract()
        .map_err(|_| PyValueError::new_err("fill status must be a string"))?;
    match s.as_str() {
        "filled" => Ok(FillStatus::Filled),
        "partial" => Ok(FillStatus::Partial {
            reason: PartialReason::Liquidity,
        }),
        "rejected" => Ok(FillStatus::Rejected {
            reason: RejectReason::CannotTrade,
        }),
        other => Err(PyValueError::new_err(format!(
            "unknown fill status {other:?} (expected 'filled', 'partial', or 'rejected')"
        ))),
    }
}

fn parse_targets(targets: &Bound<'_, PyAny>) -> PyResult<Vec<PlanTargetRef>> {
    if targets.is_instance_of::<PyString>() || targets.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "targets must be a sequence of mappings",
        ));
    }
    let mut out = Vec::new();
    for item in targets
        .try_iter()
        .map_err(|_| PyTypeError::new_err("targets must be a sequence of mappings"))?
    {
        let entry = item?;
        let inst_obj = require_mapping_field(&entry, "instrument", "targets")?;
        let qty_obj = require_mapping_field(&entry, "quantity", "targets")?;
        let val_obj = require_mapping_field(&entry, "value", "targets")?;
        let instrument = nonnegative_u64_arg("targets.instrument", &inst_obj)?;
        let quantity = finite_f64_field(&qty_obj, "targets.quantity")?;
        let value = finite_f64_field(&val_obj, "targets.value")?;
        out.push(PlanTargetRef {
            instrument,
            quantity,
            value,
        });
    }
    Ok(out)
}

fn parse_fills(fills: &Bound<'_, PyAny>, default_at: u64) -> PyResult<Vec<Fill>> {
    if fills.is_instance_of::<PyString>() || fills.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "fills must be a sequence of Fill or mapping entries",
        ));
    }
    let mut out = Vec::new();
    for item in fills
        .try_iter()
        .map_err(|_| PyTypeError::new_err("fills must be a sequence of Fill or mapping entries"))?
    {
        let entry = item?;
        if let Ok(py_fill) = entry.extract::<PyFill>() {
            out.push(py_fill.inner);
            continue;
        }
        let inst_obj = require_mapping_field(&entry, "instrument", "fills")?;
        let qty_obj = require_mapping_field(&entry, "filled_qty", "fills")?;
        let price_obj = require_mapping_field(&entry, "price", "fills")?;
        let instrument = nonnegative_u64_arg("fills.instrument", &inst_obj)?;
        let filled_qty = finite_f64_field(&qty_obj, "fills.filled_qty")?;
        let price = finite_f64_field(&price_obj, "fills.price")?;

        let fees = match mapping_get(&entry, "fees", "fills")? {
            Some(v) if !v.is_none() => finite_f64_field(&v, "fills.fees")?,
            _ => 0.0,
        };
        let status = fill_status_from_py(mapping_get(&entry, "status", "fills")?)?;
        let order_id = match mapping_get(&entry, "order_id", "fills")? {
            Some(v) if !v.is_none() => nonnegative_u64_arg("fills.order_id", &v)?,
            _ => 0,
        };
        let fill_at = match mapping_get(&entry, "at", "fills")? {
            Some(v) if !v.is_none() => nonnegative_u64_arg("fills.at", &v)?,
            _ => default_at,
        };

        out.push(Fill {
            order_id: OrderId(order_id),
            instrument: InstrumentId::new(instrument),
            filled_qty,
            price,
            fees,
            status,
            at: Timestamp::from_micros(fill_at),
            event_id: None,
        });
    }
    Ok(out)
}

fn map_audit_wal_py_err(err: AuditError) -> PyErr {
    match err {
        AuditError::StorageUnavailable(msg) => {
            if msg == PersistenceError::NotFound.to_string() {
                PyFileNotFoundError::new_err(format!("audit WAL not found: {msg}"))
            } else if msg.starts_with("invalid persistence configuration:") {
                PyValueError::new_err(msg)
            } else {
                AlfarsError::new_err(msg)
            }
        }
        AuditError::ValidationFailed => {
            AlfarsError::new_err("audit WAL logical chain invariant validation failed")
        }
        AuditError::UnsignedEvent => AlfarsError::new_err(err.to_string()),
        AuditError::Internal(msg) => AlfarsError::new_err(msg),
    }
}

/// Reconcile executed fills against planned target slices under gross aggregation and
/// fail-closed reference-price slippage rules (`lab I-31`).
///
/// Each target mapping must provide ``instrument`` (non-negative int), ``quantity`` (finite float),
/// and ``value`` (finite float). Each fill may be an ``alfars.Fill`` instance or a mapping
/// providing ``instrument``, ``filled_qty``, ``price``, and optional ``fees`` (default ``0.0``),
/// ``status`` (``"filled" | "partial" | "rejected"``, default ``"filled"``), ``order_id``
/// (default ``0``), and ``at`` (default ``at``).
#[pyfunction]
#[pyo3(signature = (plan_id, targets, fills, *, format_version="v1", at=0))]
pub(crate) fn reconcile_plan_fills(
    plan_id: String,
    targets: &Bound<'_, PyAny>,
    fills: &Bound<'_, PyAny>,
    format_version: &str,
    at: i64,
) -> PyResult<PyExecutionReconcileReport> {
    if plan_id.trim().is_empty() {
        return Err(PyValueError::new_err("plan_id must be non-empty"));
    }
    if format_version.trim().is_empty() {
        return Err(PyValueError::new_err("format_version must be non-empty"));
    }
    if at < 0 {
        return Err(PyValueError::new_err(format!("at must be >= 0 (got {at})")));
    }
    let at_u64 = u64::try_from(at)
        .map_err(|_| PyValueError::new_err(format!("at out of u64 range (got {at})")))?;

    let parsed_targets = parse_targets(targets)?;
    let parsed_fills = parse_fills(fills, at_u64)?;

    let report = audit_reconcile_plan_fills(
        plan_id,
        &parsed_targets,
        parsed_fills,
        format_version,
        at_u64,
    )
    .map_err(|err| PyValueError::new_err(err.to_string()))?;

    Ok(PyExecutionReconcileReport { inner: report })
}

/// Strictly verify a hash-chained L3 audit WAL file in read-only mode (`ReadOnlyStrict`).
///
/// Opens the WAL without mutating or truncating disk state, validates both the physical L1
/// SHA-256 frame hash chain and L3 logical audit envelope invariants (`EventId`, `prev` links,
/// canonical actor, and payload validation), and returns verification telemetry.
///
/// Raises ``ValueError`` on invalid path/bounds arguments, ``FileNotFoundError`` if the WAL path
/// does not exist, and ``AlfarsError`` on any physical corruption, torn tail, or logical chain break.
#[pyfunction]
#[pyo3(signature = (
    path,
    *,
    max_frame_bytes = 1_048_576,
    max_file_bytes = 67_108_864,
    max_json_depth = 64,
))]
pub(crate) fn verify_audit_wal<'py>(
    py: Python<'py>,
    path: &Bound<'py, PyAny>,
    max_frame_bytes: i64,
    max_file_bytes: i64,
    max_json_depth: i64,
) -> PyResult<Bound<'py, PyDict>> {
    if path.is_instance_of::<PyBool>() || path.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "path must be a str or os.PathLike[str]",
        ));
    }
    let path_buf: PathBuf = path
        .extract()
        .map_err(|_| PyTypeError::new_err("path must be a str or os.PathLike[str]"))?;
    if path_buf.as_os_str().is_empty() || path_buf.to_str().is_some_and(|s| s.trim().is_empty()) {
        return Err(PyValueError::new_err("path must be non-empty"));
    }

    if max_frame_bytes < 1 || max_frame_bytes > i64::from(u32::MAX) {
        return Err(PyValueError::new_err(format!(
            "max_frame_bytes must be in 1..={} (got {max_frame_bytes})",
            u32::MAX
        )));
    }
    let max_frame_usize = usize::try_from(max_frame_bytes).map_err(|_| {
        PyValueError::new_err(format!(
            "max_frame_bytes out of range (got {max_frame_bytes})"
        ))
    })?;

    if max_file_bytes < 0 {
        return Err(PyValueError::new_err(format!(
            "max_file_bytes must be >= 0 (got {max_file_bytes})"
        )));
    }
    let max_file_u64 = u64::try_from(max_file_bytes).map_err(|_| {
        PyValueError::new_err(format!(
            "max_file_bytes out of u64 range (got {max_file_bytes})"
        ))
    })?;
    let min_file_bytes = 100u64.saturating_add(max_frame_usize as u64);
    if max_file_u64 < min_file_bytes {
        return Err(PyValueError::new_err(format!(
            "max_file_bytes ({max_file_u64}) must be >= {min_file_bytes} (100 + max_frame_bytes)"
        )));
    }

    if max_json_depth < 1 {
        return Err(PyValueError::new_err(format!(
            "max_json_depth must be >= 1 (got {max_json_depth})"
        )));
    }
    let max_depth_usize = usize::try_from(max_json_depth).map_err(|_| {
        PyValueError::new_err(format!(
            "max_json_depth out of range (got {max_json_depth})"
        ))
    })?;

    let wal_config = if max_frame_usize == DEFAULT_AUDIT_MAX_FRAME_BYTES
        && max_file_u64 == DEFAULT_AUDIT_MAX_FILE_BYTES
        && max_depth_usize == DEFAULT_AUDIT_MAX_JSON_DEPTH
    {
        AuditWalConfig::for_path(path_buf, WalOpenMode::ReadOnlyStrict)
    } else {
        let mut cfg = AuditWalConfig::new(WalConfig {
            path: path_buf,
            open_mode: WalOpenMode::ReadOnlyStrict,
            sync_policy: WalSyncPolicy::EveryWrite,
            max_frame_payload_bytes: max_frame_usize,
            max_file_bytes: max_file_u64,
            unix_mode: 0o600,
        });
        cfg.max_json_depth = max_depth_usize;
        cfg
    };

    let clock = FrozenClock::new(Timestamp(0));
    let (engine, open_report) = AuditEngine::with_wal(&clock, SignerHandle::disabled(), wal_config)
        .map_err(map_audit_wal_py_err)?;
    let verified = engine
        .verify_wal_chain()
        .map_err(map_audit_wal_py_err)?
        .ok_or_else(|| AlfarsError::new_err("WAL handle unexpectedly absent after with_wal"))?;
    let stats = engine
        .wal_stats()
        .map_err(map_audit_wal_py_err)?
        .ok_or_else(|| AlfarsError::new_err("WAL stats unexpectedly absent after with_wal"))?;
    if verified != open_report {
        return Err(AlfarsError::new_err(
            "WAL verification report diverged from initial strict open scan",
        ));
    }

    let query_res = engine.query(&AuditQuery::default());
    let head_hash_hex = Sha256Hex::<()>::from_bytes(verified.head_hash).into_inner();
    let first_event_at = query_res.events.first().map(|ev| ev.at.0);
    let last_event_at = query_res.events.last().map(|ev| ev.at.0);

    let out = PyDict::new(py);
    out.set_item("ok", true)?;
    out.set_item("format_version", AUDIT_WAL_FORMAT_VERSION)?;
    out.set_item("valid_frames", verified.valid_frames)?;
    out.set_item("frame_count", stats.frame_count)?;
    out.set_item("valid_bytes", verified.valid_bytes)?;
    out.set_item("file_bytes", stats.file_bytes)?;
    out.set_item("last_seq", verified.last_seq.map(|s| s.0))?;
    out.set_item("next_seq", stats.next_seq.0)?;
    out.set_item("head_hash", head_hash_hex)?;
    out.set_item("truncated_tail_bytes", verified.truncated_tail_bytes)?;
    out.set_item("event_count", query_res.total)?;
    out.set_item("first_event_at", first_event_at)?;
    out.set_item("last_event_at", last_event_at)?;
    out.set_item("query_at", query_res.query_at.0)?;
    Ok(out)
}

const MAX_REPLAY_COORDINATION_AUDIT_BYTES: i64 = 67_108_864;

fn strict_replay_max_bytes_arg(obj: &Bound<'_, PyAny>) -> PyResult<i64> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "max_bytes must be an integer in 1..={MAX_REPLAY_COORDINATION_AUDIT_BYTES}, not bool"
        )));
    }
    obj.extract::<i64>().map_err(|_| {
        PyValueError::new_err(format!(
            "max_bytes must be an integer in 1..={MAX_REPLAY_COORDINATION_AUDIT_BYTES}"
        ))
    })
}

const fn coordination_audit_kind_as_str(kind: ResearchCoordinationAuditKind) -> &'static str {
    match kind {
        ResearchCoordinationAuditKind::AuthorityOpened => "AuthorityOpened",
        ResearchCoordinationAuditKind::AuthorityRejected => "AuthorityRejected",
        ResearchCoordinationAuditKind::WaveTransition => "WaveTransition",
        ResearchCoordinationAuditKind::WorkerRegistered => "WorkerRegistered",
        ResearchCoordinationAuditKind::WorkerDraining => "WorkerDraining",
        ResearchCoordinationAuditKind::WorkerOffline => "WorkerOffline",
        ResearchCoordinationAuditKind::LeaseGranted => "LeaseGranted",
        ResearchCoordinationAuditKind::LeaseRenewed => "LeaseRenewed",
        ResearchCoordinationAuditKind::LeaseExpired => "LeaseExpired",
        ResearchCoordinationAuditKind::LeaseReassigned => "LeaseReassigned",
        ResearchCoordinationAuditKind::CheckpointCommitted => "CheckpointCommitted",
        ResearchCoordinationAuditKind::ResultCommitted => "ResultCommitted",
        ResearchCoordinationAuditKind::ResultReplay => "ResultReplay",
        ResearchCoordinationAuditKind::ResultNondeterministic => "ResultNondeterministic",
        ResearchCoordinationAuditKind::ResultInvalid => "ResultInvalid",
        ResearchCoordinationAuditKind::AdmissionCommitted => "AdmissionCommitted",
    }
}

/// Deterministically replay and validate a signed distributed coordination audit chain.
///
/// Each entry in ``events`` must follow the ``SignedAuditEvent`` schema
/// (``event_id``, ``kind``, ``at``, ``actor``, ``payload``, ``signature``, ``prev``).
/// Non-coordination events are chain-checked and skipped; coordination events
/// are validated fail-closed for canonical JSON, single authority, monotonic
/// ``coordinator_generation``, sorted deduplicated ``owner_ids``, per-kind
/// exact field shapes, and unique transition tuples.
#[pyfunction]
#[pyo3(signature = (events, *, max_bytes = 16_777_216))]
pub(crate) fn replay_coordination_audit<'py>(
    py: Python<'py>,
    events: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = strict_replay_max_bytes_arg)] max_bytes: i64,
) -> PyResult<Bound<'py, PyList>> {
    if events.is_instance_of::<PyString>()
        || events.is_instance_of::<PyBytes>()
        || events.is_instance_of::<PyByteArray>()
        || events.is_instance_of::<PyDict>()
        || (events.hasattr("keys")? && events.hasattr("__getitem__")?)
    {
        return Err(PyTypeError::new_err(
            "events must be a sequence of SignedAuditEvent mappings",
        ));
    }
    if !(1..=MAX_REPLAY_COORDINATION_AUDIT_BYTES).contains(&max_bytes) {
        return Err(PyValueError::new_err(format!(
            "max_bytes must be in 1..={MAX_REPLAY_COORDINATION_AUDIT_BYTES} (got {max_bytes})"
        )));
    }
    let max_bytes_usize = usize::try_from(max_bytes)
        .map_err(|_| PyValueError::new_err(format!("max_bytes out of range (got {max_bytes})")))?;

    let iter = events.try_iter().map_err(|_| {
        PyTypeError::new_err("events must be a sequence of SignedAuditEvent mappings")
    })?;
    let normalized = PyList::empty(py);
    let dict_ctor = py.import("builtins")?.getattr("dict")?;
    for item in iter {
        let entry = item?;
        if entry.is_instance_of::<PyDict>() {
            normalized.append(entry)?;
        } else if !entry.is_instance_of::<PyString>()
            && !entry.is_instance_of::<PyBytes>()
            && !entry.is_instance_of::<PyByteArray>()
            && entry.hasattr("keys")?
            && entry.hasattr("__getitem__")?
        {
            normalized.append(dict_ctor.call1((entry,))?)?;
        } else {
            return Err(PyTypeError::new_err(
                "events entries must be SignedAuditEvent mappings",
            ));
        }
    }

    let json_mod = py.import("json")?;
    let dumps_kwargs = PyDict::new(py);
    dumps_kwargs.set_item("allow_nan", false)?;
    dumps_kwargs.set_item("separators", (",", ":"))?;
    let encoded: String = json_mod
        .call_method("dumps", (&normalized,), Some(&dumps_kwargs))
        .map_err(|err| PyValueError::new_err(format!("events JSON serialization failed: {err}")))?
        .extract()?;

    if encoded.len() > max_bytes_usize {
        return Err(PyValueError::new_err(format!(
            "encoded events size ({} bytes) exceeds max_bytes ({max_bytes_usize})",
            encoded.len()
        )));
    }

    let signed_events: Vec<SignedAuditEvent> =
        deserialize_json_bounded(encoded.as_bytes(), JsonLimits::new(max_bytes_usize, 128))
            .map_err(|err| {
                PyValueError::new_err(format!("invalid SignedAuditEvent payload: {err}"))
            })?;

    let replayed = replay_research_coordination(&signed_events).map_err(|err| match err {
        AuditError::ValidationFailed => {
            AlfarsError::new_err("distributed coordination audit replay validation failed")
        }
        AuditError::Internal(msg) => AlfarsError::new_err(msg),
        other => AlfarsError::new_err(other.to_string()),
    })?;

    let out = PyList::empty(py);
    for entry in replayed {
        let row = PyDict::new(py);
        row.set_item("format_version", entry.format_version)?;
        row.set_item("kind", coordination_audit_kind_as_str(entry.kind))?;
        row.set_item("authority_id", entry.authority_id.as_str())?;
        row.set_item("coordinator_generation", entry.coordinator_generation)?;
        row.set_item("wave_id", entry.wave_id.as_ref().map(|v| v.as_str()))?;
        row.set_item("worker_id", entry.worker_id.as_ref().map(|v| v.as_str()))?;
        row.set_item("session_id", entry.session_id.as_ref().map(|v| v.as_str()))?;
        row.set_item("task_id", entry.task_id.as_ref().map(|v| v.as_str()))?;
        row.set_item("fencing_epoch", entry.fencing_epoch)?;
        row.set_item("owner_ids", entry.owner_ids)?;
        row.set_item(
            "error",
            entry.error.map(DistributedResearchErrorCode::as_str),
        )?;
        out.append(row)?;
    }
    Ok(out)
}
