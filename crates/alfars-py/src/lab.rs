//! Unified `AlfarsLab` (`PyLab`) — single Rust owner holding session state,
//! direct in-memory panel state, lifecycle guards, orchestration verbs, and
//! all 8 native `*NS` namespace getters (`universe`, `data`, `factor`, `strat`,
//! `opt`, `bundle`, `cluster`, `mine`).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};

use chrono::NaiveDate;
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDateTime, PyDict, PyString, PyType};

use alfars_audit::{AuditEngine, SignerHandle};
use alfars_core::ids::StorageHandle;
use alfars_core::time::{Clock, DateRange, SystemClock, Timestamp};
use alfars_data::panel::dataspec::UniverseSpec;
use alfars_lab::legacy::execution_legacy::LegacyLabExecutionExt;
use alfars_lab::legacy::factor_warehouse::{LegacyLabWarehouseExt, load_factor_warehouse_config};
use alfars_lab::legacy::task_graph::{
    LegacyLabDataExt, LegacyLabTaskGraphExt, TaskId, TaskKind, scheduler,
};
use alfars_lab::{AlfarsLab, LabError};
use alfars_persistence::PersistenceStore;

use super::backtest_records::PyPaperSession;
use super::bundle::PyResearchPackage;
use super::conversions::{
    OptArg, expand_tilde, lab_err, naive_date_to_temporal, normalize_naive_date,
    parse_contract_multiplier_arg, positive_u64_arg, positive_usize_arg, report_to_py, ts_from_py,
};
use super::data_env::PyDataEnv;
use super::factor::PyFactor;
use super::lab_backtest::{backtest_impl, backtest_many_impl, benchmark_impl};
use super::lab_quantiles::{backtest_quantiles_impl, backtest_quantiles_many_impl};
use super::ns::{
    PyBundleNS, PyClusterNS, PyDataNS, PyFactorNS, PyMineNS, PyMlNS, PyOptNS, PyStratNS,
    PyUniverseNS,
};
use super::pipeline::{
    PyPipelineComparison, PyPipelineRun, PyPseudoProdResult, PyTruncationAuditReport,
    audit_parity_for_lab, audit_truncation_for_lab, run_pipeline_for_lab, run_pipelines_for_lab,
    run_pseudo_prod_for_lab,
};
use super::reports::{
    PyBacktestComparison, PyBacktestResult, PyEpochView, PyExecutionSpec, PyQuantileReport,
    PyQuantileReportCollection,
};
use super::tasks::{
    PyDeploymentRecord, PyGateReport, PyGateRequest, PyIncidentProtocol, PyPreflightReport,
    PyReleasePlan, PyResearchBatch, PyRunReport, PyTaskGraph, PyTelemetryEvent, PyWatchdogReport,
};
use super::trial_ledger::{
    PyFactorLedgerReport, PyStrategyLedgerReport, PyTrialLedgerConfig, build_factor_trial_record,
    build_scope_key, build_strategy_trial_record, build_test_unseal_record,
    extract_opt_scope_window, extract_scope_window, factor_summary_to_py, map_ledger_err,
    mode_to_str, strategy_summary_to_py, test_unseal_summary_to_py,
};

// ---------------------------------------------------------------------------
// Session State (Python-side defaults & universe mirrors)
// ---------------------------------------------------------------------------

#[derive(Default)]
pub(crate) struct LabSessionState {
    pub(crate) default_mask: Option<Py<PyAny>>,
    pub(crate) default_execution: Option<alfars_lab::execution::reports::ExecutionSpec>,
    pub(crate) data_range: Option<(NaiveDate, NaiveDate)>,
    pub(crate) field_universes: BTreeMap<String, String>,
    pub(crate) universe_specs: BTreeMap<String, UniverseSpec>,
}

// ---------------------------------------------------------------------------
// AlfarsLab
// ---------------------------------------------------------------------------

static NEXT_LAB_INSTANCE_ID: AtomicU64 = AtomicU64::new(0);

/// Quantitative research workstation orchestrator owning the PIT data
/// environment, research cutoff epoch, namespaces (`universe`, `data`,
/// `factor`, `strat`, `opt`, `bundle`, `cluster`, `mine`), pipeline runner,
/// and backtest/live-prediction verbs.
#[pyclass(name = "AlfarsLab")]
pub struct PyLab {
    pub(crate) instance_id: u64,
    pub(crate) inner: Arc<Mutex<AlfarsLab>>,
    pub(crate) distributed: Arc<Mutex<Option<alfars_distributed::DistributedResearchCoordinator>>>,
    pub(crate) research_server: Arc<Mutex<Option<alfars_distributed::CoordinatorServerHandle>>>,
    pub(crate) session: Arc<Mutex<LabSessionState>>,
}

impl Drop for PyLab {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.research_server.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.stop_and_join();
        }
    }
}

/// All namespaces and verbs use this shared gate, including handles retained after close.
pub(crate) fn checked_lab(owner: &Mutex<AlfarsLab>) -> PyResult<MutexGuard<'_, AlfarsLab>> {
    let guard = owner
        .lock()
        .map_err(|_| PyRuntimeError::new_err("Lab resource lock is poisoned"))?;
    if guard.is_closed() {
        return Err(PyRuntimeError::new_err("Lab is closed"));
    }
    Ok(guard)
}

pub(crate) fn local_mine_err(error: LabError) -> PyErr {
    match error {
        LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
        other => lab_err(other),
    }
}

impl PyLab {
    fn next_instance_id() -> u64 {
        NEXT_LAB_INSTANCE_ID.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn from_inner(inner: AlfarsLab) -> Self {
        Self {
            instance_id: Self::next_instance_id(),
            inner: Arc::new(Mutex::new(inner)),
            distributed: Arc::new(Mutex::new(None)),
            research_server: Arc::new(Mutex::new(None)),
            session: Arc::new(Mutex::new(LabSessionState::default())),
        }
    }

    fn from_inner_distributed(
        inner: AlfarsLab,
        coordinator: alfars_distributed::DistributedResearchCoordinator,
    ) -> Self {
        Self {
            instance_id: Self::next_instance_id(),
            inner: Arc::new(Mutex::new(inner)),
            distributed: Arc::new(Mutex::new(Some(coordinator))),
            research_server: Arc::new(Mutex::new(None)),
            session: Arc::new(Mutex::new(LabSessionState::default())),
        }
    }

    pub(crate) fn from_inner_with_session(inner: AlfarsLab, session: LabSessionState) -> Self {
        Self {
            instance_id: Self::next_instance_id(),
            inner: Arc::new(Mutex::new(inner)),
            distributed: Arc::new(Mutex::new(None)),
            research_server: Arc::new(Mutex::new(None)),
            session: Arc::new(Mutex::new(session)),
        }
    }

    pub(crate) fn clone_in_memory_state(&self) -> Option<alfars_lab::InMemoryLabState> {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.in_memory_state().cloned())
    }

    pub(crate) fn clone_default_mask(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        Ok(self
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?
            .default_mask
            .as_ref()
            .map(|m| m.clone_ref(py)))
    }

    pub(crate) fn default_mask_str(&self, py: Python<'_>) -> Option<String> {
        self.clone_default_mask(py)
            .ok()
            .flatten()
            .and_then(|obj| obj.bind(py).extract::<String>().ok())
    }

    /// Resolve an optional `mask` argument when only `str | None` is accepted
    /// (`FactorNS.eval` / `eval_raw` / `eval_many` / `eval_many_raw`).
    pub(crate) fn resolve_mask_str(
        &self,
        py: Python<'_>,
        mask: &OptArg<Option<Py<PyAny>>>,
    ) -> PyResult<Option<String>> {
        match mask {
            OptArg::Unset => {
                let dm = self.clone_default_mask(py)?;
                Ok(dm.and_then(|m| m.bind(py).extract::<String>().ok()))
            }
            OptArg::Set(None) => Ok(None),
            OptArg::Set(Some(obj_py)) => {
                let obj = obj_py.bind(py);
                if let Ok(s) = obj.extract::<String>() {
                    if s.is_empty() { Ok(None) } else { Ok(Some(s)) }
                } else {
                    let ty = obj
                        .get_type()
                        .name()
                        .map(|n| n.to_string())
                        .unwrap_or_else(|_| "unknown".to_string());
                    Err(PyTypeError::new_err(format!(
                        "mask must be a str or None here (got {ty})"
                    )))
                }
            }
        }
    }

    /// Resolve an optional `mask` argument when `str | Factor | None` is accepted.
    pub(crate) fn resolve_mask_any(
        &self,
        py: Python<'_>,
        mask: &OptArg<Option<Py<PyAny>>>,
    ) -> PyResult<Option<Py<PyAny>>> {
        match mask {
            OptArg::Unset => self.clone_default_mask(py),
            OptArg::Set(None) => Ok(None),
            OptArg::Set(Some(obj_py)) => {
                let obj = obj_py.bind(py);
                if let Ok(s) = obj.extract::<String>()
                    && s.is_empty()
                {
                    return Ok(None);
                }
                Ok(Some(obj_py.clone_ref(py)))
            }
        }
    }
}

pub(crate) fn from_env_inner() -> AlfarsLab {
    let clock: Box<dyn Clock> = Box::new(SystemClock::new());
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(0));
    AlfarsLab::new(
        clock,
        PersistenceStore::new(StorageHandle(0), "env".to_string()),
        audit,
    )
}

#[pymethods]
impl PyLab {
    // -----------------------------------------------------------------------
    // 8 Native Rust Namespaces (each checks `checked_lab` up front)
    // -----------------------------------------------------------------------

    #[getter]
    fn universe(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyUniverseNS> {
        drop(checked_lab(&slf.inner)?);
        let py_lab: Py<PyLab> = slf.into_pyobject(py)?.unbind();
        Ok(PyUniverseNS { lab: py_lab })
    }

    #[getter]
    fn data(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyDataNS> {
        drop(checked_lab(&slf.inner)?);
        let py_lab: Py<PyLab> = slf.into_pyobject(py)?.unbind();
        Ok(PyDataNS { lab: py_lab })
    }

    #[getter]
    fn factor(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyFactorNS> {
        drop(checked_lab(&slf.inner)?);
        let py_lab: Py<PyLab> = slf.into_pyobject(py)?.unbind();
        Ok(PyFactorNS { lab: py_lab })
    }

    #[getter]
    fn strat(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyStratNS> {
        drop(checked_lab(&slf.inner)?);
        let py_lab: Py<PyLab> = slf.into_pyobject(py)?.unbind();
        Ok(PyStratNS { lab: py_lab })
    }

    #[getter]
    fn opt(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyOptNS> {
        drop(checked_lab(&slf.inner)?);
        let py_lab: Py<PyLab> = slf.into_pyobject(py)?.unbind();
        Ok(PyOptNS { lab: py_lab })
    }

    #[getter]
    fn bundle(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyBundleNS> {
        drop(checked_lab(&slf.inner)?);
        let py_lab: Py<PyLab> = slf.into_pyobject(py)?.unbind();
        Ok(PyBundleNS { lab: py_lab })
    }

    /// Single-authority distributed discovery control namespace (`ClusterNS`).
    #[getter]
    fn cluster(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyClusterNS> {
        drop(checked_lab(&slf.inner)?);
        let py_lab: Py<PyLab> = slf.into_pyobject(py)?.unbind();
        Ok(PyClusterNS { lab: py_lab })
    }

    #[getter]
    fn mine(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyMineNS> {
        drop(checked_lab(&slf.inner)?);
        let py_lab: Py<PyLab> = slf.into_pyobject(py)?.unbind();
        Ok(PyMineNS { lab: py_lab })
    }

    #[getter]
    fn ml(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyMlNS> {
        drop(checked_lab(&slf.inner)?);
        let py_lab: Py<PyLab> = slf.into_pyobject(py)?.unbind();
        Ok(PyMlNS { lab: py_lab })
    }

    // -----------------------------------------------------------------------
    // Lifecycle & Context Manager
    // -----------------------------------------------------------------------

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        enum CloseError {
            Runtime(&'static str),
            Lab(LabError),
        }

        let research_server = Arc::clone(&self.research_server);
        let inner = Arc::clone(&self.inner);
        let distributed = Arc::clone(&self.distributed);
        py.detach(move || {
            let server = research_server.try_lock().map_err(|error| match error {
                TryLockError::WouldBlock => CloseError::Runtime("Lab is busy"),
                TryLockError::Poisoned(_) => CloseError::Runtime("Lab server lock is poisoned"),
            })?;
            if server.is_some() {
                return Err(CloseError::Runtime(
                    "stop the research coordinator before closing Lab",
                ));
            }
            let mut lab = inner.try_lock().map_err(|error| match error {
                TryLockError::WouldBlock => CloseError::Runtime("Lab is busy"),
                TryLockError::Poisoned(_) => CloseError::Runtime("Lab resource lock is poisoned"),
            })?;
            let mut distributed = distributed.try_lock().map_err(|error| match error {
                TryLockError::WouldBlock => CloseError::Runtime("Lab is busy"),
                TryLockError::Poisoned(_) => {
                    CloseError::Runtime("Lab distributed coordinator lock is poisoned")
                }
            })?;
            if distributed
                .as_ref()
                .is_some_and(alfars_distributed::DistributedResearchCoordinator::is_running)
            {
                return Err(CloseError::Runtime(
                    "stop the research coordinator before closing Lab",
                ));
            }
            *distributed = None;
            lab.close().map_err(CloseError::Lab)
        })
        .map_err(|error| match error {
            CloseError::Runtime(msg) => PyRuntimeError::new_err(msg),
            CloseError::Lab(err) => lab_err(err),
        })?;
        if let Ok(mut sess) = self.session.try_lock() {
            sess.default_mask = None;
        }
        Ok(())
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        drop(checked_lab(&slf.inner)?);
        Ok(slf)
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        exc_type: &Bound<'_, PyAny>,
        exc_value: &Bound<'_, PyAny>,
        traceback: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let _ = (exc_type, exc_value, traceback);
        self.close(py)?;
        Ok(false)
    }

    // -----------------------------------------------------------------------
    // Factory Classmethods
    // -----------------------------------------------------------------------

    /// Construct an orchestration ``AlfarsLab`` without bound file/Parquet sources.
    ///
    /// Note: ``lab.data.panel(...)`` and ``lab.factor.eval(...)`` require a
    /// configured data environment — use ``AlfarsLab.from_config(toml_path)``,
    /// ``AlfarsLab.from_parquet(path)``, ``AlfarsLab.from_dataframe(df)``, or
    /// ``AlfarsLab.from_data_spec(spec)``.
    #[classmethod]
    #[pyo3(signature = (data_env=None))]
    fn from_env(_cls: &Bound<'_, PyType>, data_env: Option<PyDataEnv>) -> PyResult<Self> {
        let mut lab = from_env_inner();
        if let Some(env) = data_env {
            let version = alfars_core::ids::DataVersion {
                dataset: alfars_core::ids::DatasetHandle::new(1),
                schema: alfars_core::ids::SchemaVersion { major: 1, minor: 0 },
                fingerprint: format!(
                    "env:{}:{}",
                    env.scope,
                    env.default_1d.as_deref().unwrap_or("none")
                ),
                created_at: Timestamp::from_micros(0),
                supersedes: None,
            };
            let pool = alfars_data::DataPool::new(version);
            lab.bind_data_pool(pool);
            lab.bind_profile(&env.scope, None);
        }
        Ok(Self::from_inner(lab))
    }

    /// Construct an ``AlfarsLab`` backed by a bounded local research persistence store.
    #[classmethod]
    #[pyo3(signature = (root, *, schema, max_key_bytes, max_record_bytes, max_records, max_state_bytes, max_stale_tmp_entries, max_task_allocation_bytes))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn from_research_store(
        _cls: &Bound<'_, PyType>,
        root: &Bound<'_, PyAny>,
        schema: String,
        max_key_bytes: &Bound<'_, PyAny>,
        max_record_bytes: &Bound<'_, PyAny>,
        max_records: &Bound<'_, PyAny>,
        max_state_bytes: &Bound<'_, PyAny>,
        max_stale_tmp_entries: &Bound<'_, PyAny>,
        max_task_allocation_bytes: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let config = alfars_persistence::ResearchLocalPersistenceConfig {
            root: root.extract::<PathBuf>()?,
            limits: alfars_persistence::PersistenceLimits {
                max_key_bytes: positive_usize_arg("max_key_bytes", max_key_bytes)?,
                max_record_bytes: positive_u64_arg("max_record_bytes", max_record_bytes)?,
                max_records: positive_usize_arg("max_records", max_records)?,
                max_state_bytes: positive_u64_arg("max_state_bytes", max_state_bytes)?,
                max_stale_tmp_entries: positive_usize_arg(
                    "max_stale_tmp_entries",
                    max_stale_tmp_entries,
                )?,
                max_task_allocation_bytes: positive_usize_arg(
                    "max_task_allocation_bytes",
                    max_task_allocation_bytes,
                )?,
            },
        };
        let clock: Box<dyn Clock> = Box::new(SystemClock::new());
        let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(0));
        let lab = AlfarsLab::from_research_store(clock, &config, schema, audit).map_err(lab_err)?;
        Ok(Self::from_inner(lab))
    }

    /// Construct an ``AlfarsLab`` from a fail-closed TOML startup config file.
    ///
    /// TOML Schema (``version = 1`` required):
    ///   - ``[env]``: ``scope = "research" | "production"``
    ///   - ``[instrument]`` (optional):
    ///       * ``symbols = ["000001.SZ", ...]`` or ``[[instrument.symbols]]``
    ///         with ``symbol`` + ``asset_class``
    ///       * ``master_source = "<source_name>"`` (optional)
    ///   - ``[data]``:
    ///       * ``calendar_source = "<source_name>"`` (``tushare`` or ``parquet``)
    ///       * ``[data.routes]``: ``"1d" = "<dataset>"``, ``"1q" = "<dataset>"``, ``"1h" = "<dataset>"``, ``"8h" = "<dataset>"``, ``"5m" = "<dataset>"``, ``"1m" = "<dataset>"``, ``"tick" = "<dataset>"``
    ///       * ``[[data.market_inputs]]`` (optional): ``market = "CN"``, ``frequency = "1d"``, ``dataset = "<dataset>"``
    ///       * ``[[data.sources]]``:
    ///           - ``name``, ``kind`` (``"tushare" | "parquet" | "csv" | "clickhouse"``),
    ///             ``transport`` (``"FileScan"`` for file sources; ``"BatchPull"`` for ClickHouse)
    ///           - ``[data.sources.params]``:
    ///               * ``parquet``: ``root`` (required), ``layout`` (optional: ``"1d_panel"`` | ``"panel_file"`` | ``"q1_asof"`` | ``"calendar_file"``),
    ///                 ``custom_fields = "col1,col2"`` (optional), ``allow_custom_fields = "true" | "false"`` (optional)
    ///               * ``tushare``: ``root`` (required), ``product`` (optional: ``"stock" | "fund" | "cb" | "index" | "futures" | "option" | "macro" | "calendar"``)
    ///           - ``[data.sources.rename]``: ``physical_col = "canonical_field"``
    ///       * ``[[data.datasets]]``:
    ///           - ``name``, ``source``, ``frequency`` (``"1d" | "1q" | "1h" | "8h" | "5m" | "1m" | "tick"``),
    ///             ``partition_keys`` (``["trade_date"]`` or ``["year", "trade_date"]`` for Hive; ``[]`` for positional / ``1d_panel`` / ``panel_file``)
    ///
    /// Minimal flat 1d Parquet example::
    ///
    ///     version = 1
    ///     [env]
    ///     scope = "research"
    ///     [instrument]
    ///     symbols = ["110043.SH"]
    ///     [data]
    ///     calendar_source = "cal_src"
    ///     [data.routes]
    ///     "1d" = "cb_ds"
    ///     [[data.sources]]
    ///     name = "cal_src"
    ///     kind = "parquet"
    ///     transport = "FileScan"
    ///     [data.sources.params]
    ///     root = "/path/to/trade_cal.parquet"
    ///     layout = "calendar_file"
    ///     [[data.sources]]
    ///     name = "cb_src"
    ///     kind = "parquet"
    ///     transport = "FileScan"
    ///     [data.sources.params]
    ///     root = "/path/to/cb_panel.parquet"
    ///     layout = "1d_panel"
    ///     [data.sources.rename]
    ///     ts_code = "symbol"
    ///     trade_date = "trade_date"
    ///     cb_close = "cb_close"
    ///     conv_prem = "conv_prem"
    ///     [[data.datasets]]
    ///     name = "cb_ds"
    ///     source = "cb_src"
    ///     frequency = "1d"
    ///     partition_keys = []
    #[classmethod]
    #[pyo3(signature = (path))]
    fn from_config(_cls: &Bound<'_, PyType>, path: &Bound<'_, PyAny>) -> PyResult<Self> {
        if path.cast::<PyDict>().is_ok() {
            return Err(PyTypeError::new_err(
                "from_config(dict) is retired (cr-057alpha §F): pass a TOML path \
                 (str/os.PathLike); the empty-dict form is from_env()",
            ));
        }
        let expanded = expand_tilde(path.extract::<PathBuf>()?);
        if let Some((lab, coordinator)) =
            alfars_distributed::open_distributed_coordinator_from_toml(&expanded)
                .map_err(lab_err)?
        {
            return Ok(Self::from_inner_distributed(lab, coordinator));
        }
        let env = alfars_data::from_config(&expanded)
            .map_err(|e| PyValueError::new_err(format!("config startup failed: {e:?}")))?;
        let factor_warehouse = load_factor_warehouse_config(&expanded).map_err(lab_err)?;
        let mut lab = from_env_inner();
        let route_1d = env
            .routes
            .get("1d")
            .or(env.master_source.as_ref())
            .cloned()
            .unwrap_or_else(|| "none".to_string());
        let version = alfars_core::ids::DataVersion {
            dataset: alfars_core::ids::DatasetHandle::new(1),
            schema: alfars_core::ids::SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!("config:{}:{}", env.scope, route_1d),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        lab.bind_data_pool(alfars_data::DataPool::new(version));
        lab.bind_profile(&env.scope, None);
        lab.bind_tushare_data_env(env);
        if let Some((config, profile)) = factor_warehouse {
            lab.bind_factor_warehouse(config, profile)
                .map_err(lab_err)?;
        }
        // AF-099: Auto-configure workspace-level [trial_ledger] section from config TOML if present.
        if let Some(mut tl_cfg) =
            alfars_lab::governance::trial_ledger::load_trial_ledger_config_from_toml(&expanded)
                .map_err(map_ledger_err)?
        {
            if !tl_cfg.store_dir.as_os_str().is_empty() {
                tl_cfg.store_dir = expand_tilde(tl_cfg.store_dir);
            }
            lab.set_trial_ledger(tl_cfg).map_err(map_ledger_err)?;
        }
        Ok(Self::from_inner(lab))
    }

    /// Build an ``AlfarsLab`` directly in memory from a local Parquet file or Hive directory.
    ///
    /// Automatically infers Hive/date-leaf partitions, discovers unique symbols when
    /// ``symbols=None``, ingests numeric, boolean (``0.0/1.0``), and string/categorical
    /// grouping columns (via row-local deterministic hash), supports non-destructive
    /// ``aliases={physical: canonical}`` and ``sidecars=[...]`` left-joins, and
    /// constructs a trading calendar from ``calendar_source`` or the dataset's own dates —
    /// all directly in Rust memory with zero temporary Parquet or TOML files.
    #[classmethod]
    #[pyo3(signature = (
        path,
        *,
        symbols=None,
        fields=None,
        rename=None,
        aliases=None,
        sidecars=None,
        calendar_source=None,
        layout=None,
        partition_keys=None,
        custom_fields=None,
        allow_custom_fields=false,
        cutoff=None,
        warmup_start=None,
        data_range=None,
        market="CN",
        scope="research",
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn from_parquet(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        symbols: Option<&Bound<'_, PyAny>>,
        fields: Option<&Bound<'_, PyAny>>,
        rename: Option<&Bound<'_, PyAny>>,
        aliases: Option<&Bound<'_, PyAny>>,
        sidecars: Option<&Bound<'_, PyAny>>,
        calendar_source: Option<&Bound<'_, PyAny>>,
        layout: Option<&str>,
        partition_keys: Option<&Bound<'_, PyAny>>,
        custom_fields: Option<&Bound<'_, PyAny>>,
        allow_custom_fields: bool,
        cutoff: Option<&Bound<'_, PyAny>>,
        warmup_start: Option<&Bound<'_, PyAny>>,
        data_range: Option<&Bound<'_, PyAny>>,
        market: &str,
        scope: &str,
    ) -> PyResult<Self> {
        let _ = layout;
        super::lab_direct::from_parquet_direct_impl(
            py,
            path,
            symbols,
            fields,
            rename,
            aliases,
            sidecars,
            calendar_source,
            partition_keys,
            custom_fields,
            allow_custom_fields,
            cutoff,
            warmup_start,
            data_range,
            market.to_string(),
            scope.to_string(),
        )
    }

    /// Build an ``AlfarsLab`` directly in memory from a Polars, PyArrow, DuckDB, or Pandas DataFrame.
    ///
    /// Imports columns zero-copy via the Arrow PyCapsule C Stream Interface directly into
    /// the Rust engine with zero temporary Parquet or TOML files.
    #[classmethod]
    #[pyo3(signature = (
        df,
        *,
        symbols=None,
        calendar_dates=None,
        rename=None,
        aliases=None,
        sidecars=None,
        custom_fields=None,
        allow_custom_fields=true,
        cutoff=None,
        warmup_start=None,
        data_range=None,
        market="CN",
        scope="research",
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn from_dataframe(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        df: &Bound<'_, PyAny>,
        symbols: Option<&Bound<'_, PyAny>>,
        calendar_dates: Option<&Bound<'_, PyAny>>,
        rename: Option<&Bound<'_, PyAny>>,
        aliases: Option<&Bound<'_, PyAny>>,
        sidecars: Option<&Bound<'_, PyAny>>,
        custom_fields: Option<&Bound<'_, PyAny>>,
        allow_custom_fields: bool,
        cutoff: Option<&Bound<'_, PyAny>>,
        warmup_start: Option<&Bound<'_, PyAny>>,
        data_range: Option<&Bound<'_, PyAny>>,
        market: &str,
        scope: &str,
    ) -> PyResult<Self> {
        super::lab_direct::from_dataframe_direct_impl(
            py,
            df,
            symbols,
            calendar_dates,
            rename,
            aliases,
            sidecars,
            custom_fields,
            allow_custom_fields,
            cutoff,
            warmup_start,
            data_range,
            market.to_string(),
            scope.to_string(),
        )
    }

    /// Build an ``AlfarsLab`` directly in memory from a declarative multi-source PIT ``DataSpec``.
    ///
    /// Executes all PIT joins, Stage-1 DSL derivations, causal ``adj_factor`` sanitization,
    /// and parallel two-tier ``ForeignAsset`` projections natively in Rust with zero
    /// temporary Parquet or TOML files (honoring optional content-addressed ``cache_dir``).
    #[classmethod]
    #[pyo3(signature = (
        spec,
        *,
        cutoff=None,
        warmup_start=None,
        data_range=None,
        cache_dir=None,
        market="CN",
        scope="research",
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn from_data_spec(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        spec: &Bound<'_, PyAny>,
        cutoff: Option<&Bound<'_, PyAny>>,
        warmup_start: Option<&Bound<'_, PyAny>>,
        data_range: Option<&Bound<'_, PyAny>>,
        cache_dir: Option<&Bound<'_, PyAny>>,
        market: &str,
        scope: &str,
    ) -> PyResult<Self> {
        super::lab_direct::from_data_spec_direct_impl(
            py,
            spec,
            cutoff,
            warmup_start,
            data_range,
            cache_dir,
            market.to_string(),
            scope.to_string(),
        )
    }

    // -----------------------------------------------------------------------
    // Session Configuration: Epoch, Data Range, Budget, Mask, Execution, Universe
    // -----------------------------------------------------------------------

    /// Read-only view of the active point-in-time research epoch (`EpochView(cutoff, generation)`).
    ///
    /// `lab.epoch.cutoff` exposes the inclusive ISO `"YYYY-MM-DD"` cutoff date derived from the
    /// session's exclusive end-of-day UTC cutoff timestamp (or `None` before `set_cutoff(...)`),
    /// and `lab.epoch.generation` monotonically increments on every `set_cutoff(...)` update.
    #[getter]
    fn epoch(&self) -> PyResult<Option<PyEpochView>> {
        let lab = checked_lab(&self.inner)?;
        Ok(lab.epoch_snapshot().map(|(ts, generation)| {
            let last_micros = ts.micros().saturating_sub(1);
            let last_day = chrono::DateTime::from_timestamp_micros(last_micros as i64)
                .map(|dt| dt.date_naive().format("%Y-%m-%d").to_string());
            PyEpochView::from_parts(last_day, i64::from(generation))
        }))
    }

    /// Set the session's point-in-time research cutoff (`date`, `datetime`, `YYYYMMDD` int, or ISO str).
    ///
    /// Date inputs map to an exclusive UTC end-of-day cutoff so all observations on or before the
    /// date remain visible (`lab.epoch.cutoff == "YYYY-MM-DD"`). Calling `set_cutoff` again
    /// monotonically increments `lab.epoch.generation` to stain downstream acceptances.
    fn set_cutoff(&self, dt: &Bound<'_, PyAny>) -> PyResult<()> {
        let ts = if dt.is_instance_of::<PyDateTime>() {
            ts_from_py(dt)?
        } else {
            let d = normalize_naive_date(dt, "cutoff")?;
            let td = naive_date_to_temporal(d)?;
            let micros = u64::from(td.days() + 1)
                .checked_mul(86_400_000_000)
                .ok_or_else(|| PyValueError::new_err("cutoff timestamp overflow"))?;
            Timestamp::from_micros(micros)
        };
        let mut lab = checked_lab(&self.inner)?;
        lab.set_cutoff(ts).map(|_| ()).map_err(lab_err)
    }

    fn set_data_range(&self, start: &Bound<'_, PyAny>, end: &Bound<'_, PyAny>) -> PyResult<()> {
        let sd = normalize_naive_date(start, "start")?;
        let ed = normalize_naive_date(end, "end")?;
        let s_date = naive_date_to_temporal(sd)?;
        let e_date = naive_date_to_temporal(ed)?;
        let range = DateRange::new(s_date, e_date)
            .ok_or_else(|| PyValueError::new_err("start must be <= end"))?;
        let mut lab = checked_lab(&self.inner)?;
        lab.set_data_range(range).map_err(lab_err)?;
        self.session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?
            .data_range = Some((sd, ed));
        Ok(())
    }

    #[pyo3(signature = (*, max_bytes=None, max_threads=None))]
    fn set_budget(&self, max_bytes: Option<u64>, max_threads: Option<usize>) -> PyResult<()> {
        let mut lab = checked_lab(&self.inner)?;
        lab.set_budget(max_bytes, max_threads)
            .map_err(|error| match error {
                LabError::ResourceLimit { detail } => PyValueError::new_err(detail),
                other => lab_err(other),
            })
    }

    /// Cutoff-enforced, calendar-aligned market panel loader (backward-compatible
    /// top-level alias forwarding to the same loader as ``lab.data.panel(...)``).
    ///
    /// Accepts either ``window=(start, end)`` or ``start=..., end=...`` (not both).
    #[pyo3(signature = (codes=None, fields=None, *, window=None, start=None, end=None, cutoff=None, adjusted=true, max_bytes=None, max_threads=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn panel(
        &self,
        py: Python<'_>,
        codes: Option<&Bound<'_, PyAny>>,
        fields: Option<&Bound<'_, PyAny>>,
        window: Option<&Bound<'_, PyAny>>,
        start: Option<&Bound<'_, PyAny>>,
        end: Option<&Bound<'_, PyAny>>,
        cutoff: Option<&Bound<'_, PyAny>>,
        adjusted: bool,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        super::ns::data::load_market_panel_py(
            py,
            &self.inner,
            codes,
            fields,
            window,
            start,
            end,
            cutoff,
            adjusted,
            max_bytes,
            max_threads,
        )
    }

    #[getter]
    fn budget(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let lab = checked_lab(&self.inner)?;
        let dict = PyDict::new(py);
        dict.set_item("max_bytes", lab.budget_max_bytes())?;
        dict.set_item("max_threads", lab.budget_max_threads())?;
        Ok(dict.into_any().unbind())
    }

    fn set_default_mask(&self, mask: &Bound<'_, PyAny>) -> PyResult<()> {
        drop(checked_lab(&self.inner)?);
        let mut sess = self
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
        if mask.is_none() {
            sess.default_mask = None;
            return Ok(());
        }
        if let Ok(s) = mask.extract::<String>() {
            if s.trim().is_empty() {
                sess.default_mask = None;
            } else {
                sess.default_mask = Some(PyString::new(mask.py(), &s).into_any().unbind());
            }
            return Ok(());
        }
        if mask.extract::<PyRef<'_, PyFactor>>().is_ok() {
            sess.default_mask = Some(mask.clone().unbind());
            return Ok(());
        }
        let ty = mask
            .get_type()
            .name()
            .map(|n| n.to_string())
            .unwrap_or_else(|_| "unknown".to_string());
        Err(PyTypeError::new_err(format!(
            "default_mask must be a field/Expr/universe str, Factor, or None (got {ty})"
        )))
    }

    #[getter]
    fn default_mask(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        drop(checked_lab(&self.inner)?);
        self.clone_default_mask(py)
    }

    fn set_execution(&self, spec: &Bound<'_, PyAny>) -> PyResult<()> {
        drop(checked_lab(&self.inner)?);
        let mut sess = self
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
        if spec.is_none() {
            sess.default_execution = None;
            return Ok(());
        }
        let ex = spec.extract::<PyRef<'_, PyExecutionSpec>>().map_err(|_| {
            let ty = spec
                .get_type()
                .name()
                .map(|n| n.to_string())
                .unwrap_or_else(|_| "unknown".to_string());
            PyTypeError::new_err(format!(
                "execution spec must be ExecutionSpec or None (got {ty})"
            ))
        })?;
        sess.default_execution = Some(ex.inner.clone());
        Ok(())
    }

    #[getter]
    fn execution(&self) -> PyResult<Option<PyExecutionSpec>> {
        drop(checked_lab(&self.inner)?);
        Ok(self
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?
            .default_execution
            .clone()
            .map(|inner| PyExecutionSpec { inner }))
    }

    #[pyo3(signature = (filter=None))]
    fn set_universe(&self, filter: Option<String>) -> PyResult<()> {
        let mut lab = checked_lab(&self.inner)?;
        lab.set_universe(filter).map_err(lab_err)
    }

    /// Resolve Rust `InstrumentId`s returned by `Factor.instruments` to canonical `ts_code` strings.
    fn resolve_symbols(&self, instruments: Vec<u64>) -> PyResult<Vec<String>> {
        let lab = checked_lab(&self.inner)?;
        let ids: Vec<alfars_core::ids::InstrumentId> = instruments
            .into_iter()
            .map(alfars_core::ids::InstrumentId::new)
            .collect();
        alfars_lab::execution::t2_weights::resolve_symbols(&lab, &ids).map_err(lab_err)
    }

    // -----------------------------------------------------------------------
    // Orchestration & Governance Verbs
    // -----------------------------------------------------------------------

    fn import_package(&self, pkg: PyResearchPackage) -> PyResult<String> {
        let mut lab = checked_lab(&self.inner)?;
        lab.import_package(pkg.inner).map_err(lab_err)
    }

    fn refresh(&self, portfolio_id: String, window: (u64, u64)) -> PyResult<String> {
        let mut lab = checked_lab(&self.inner)?;
        let start_days = u32::try_from(window.0)
            .map_err(|_| PyValueError::new_err("window start day out of u32 range"))?;
        let end_days = u32::try_from(window.1)
            .map_err(|_| PyValueError::new_err("window end day out of u32 range"))?;
        let range = DateRange::new(
            alfars_core::time::Date::from_days(start_days),
            alfars_core::time::Date::from_days(end_days),
        )
        .ok_or_else(|| PyValueError::new_err("window start > end"))?;
        Ok(lab
            .refresh(&portfolio_id, range)
            .map_err(lab_err)?
            .as_str()
            .to_string())
    }

    fn paper_session(&self, plan_id: String, window: (u64, u64)) -> PyResult<PyPaperSession> {
        let mut lab = checked_lab(&self.inner)?;
        let start_days = u32::try_from(window.0)
            .map_err(|_| PyValueError::new_err("window start day out of u32 range"))?;
        let end_days = u32::try_from(window.1)
            .map_err(|_| PyValueError::new_err("window end day out of u32 range"))?;
        let range = DateRange::new(
            alfars_core::time::Date::from_days(start_days),
            alfars_core::time::Date::from_days(end_days),
        )
        .ok_or_else(|| PyValueError::new_err("window start > end"))?;
        Ok(PyPaperSession {
            inner: Some(lab.paper_session(&plan_id, range).map_err(lab_err)?),
        })
    }

    fn submit(&self, graph: PyTaskGraph) -> PyResult<String> {
        for spec in &graph.inner.tasks {
            if spec.kind == TaskKind::PortfolioRun {
                scheduler::portfolio_request_from_task(spec).map_err(lab_err)?;
            }
        }
        let mut lab = checked_lab(&self.inner)?;
        Ok(lab
            .submit(&graph.inner)
            .map_err(lab_err)?
            .as_str()
            .to_string())
    }

    fn cancel(&self, task_id: String) -> PyResult<()> {
        let mut lab = checked_lab(&self.inner)?;
        lab.cancel(&TaskId::new(task_id)).map_err(lab_err)
    }

    fn rerun(&self, task_id: String) -> PyResult<PyRunReport> {
        let mut lab = checked_lab(&self.inner)?;
        Ok(PyRunReport {
            inner: lab.rerun(&TaskId::new(task_id)).map_err(lab_err)?,
        })
    }

    fn preflight(&self, batch: PyResearchBatch) -> PyResult<PyPreflightReport> {
        let lab = checked_lab(&self.inner)?;
        Ok(PyPreflightReport {
            inner: lab.preflight(&batch.inner),
        })
    }

    fn gate(&self, request: PyGateRequest) -> PyResult<PyGateReport> {
        let lab = checked_lab(&self.inner)?;
        Ok(PyGateReport {
            inner: lab.gate(&request.inner),
        })
    }

    fn deploy(&self, plan: PyReleasePlan) -> PyResult<PyDeploymentRecord> {
        let mut lab = checked_lab(&self.inner)?;
        Ok(PyDeploymentRecord {
            inner: lab.deploy(&plan.inner).map_err(lab_err)?,
        })
    }

    fn rollback(&self, release_id: String) -> PyResult<PyDeploymentRecord> {
        let mut lab = checked_lab(&self.inner)?;
        Ok(PyDeploymentRecord {
            inner: lab.rollback(&release_id).map_err(lab_err)?,
        })
    }

    fn telemetry(&self) -> PyResult<Vec<PyTelemetryEvent>> {
        let lab = checked_lab(&self.inner)?;
        Ok(lab
            .telemetry(Timestamp::from_micros(u64::MAX))
            .into_iter()
            .map(|inner| PyTelemetryEvent { inner })
            .collect())
    }

    fn watchdog(&self) -> PyResult<PyWatchdogReport> {
        let lab = checked_lab(&self.inner)?;
        Ok(PyWatchdogReport {
            inner: lab.watchdog(),
        })
    }

    fn incident(&self, protocol: PyIncidentProtocol) -> PyResult<u64> {
        let mut lab = checked_lab(&self.inner)?;
        Ok(lab.incident(&protocol.inner).map_err(lab_err)?.0)
    }

    fn result<'py>(&self, py: Python<'py>, task_id: String) -> PyResult<Bound<'py, PyAny>> {
        let lab = checked_lab(&self.inner)?;
        let report = lab.result(&TaskId::new(task_id)).map_err(lab_err)?;
        report_to_py(py, report)
    }

    fn results<'py>(&self, py: Python<'py>, graph_id: String) -> PyResult<Bound<'py, PyDict>> {
        let lab = checked_lab(&self.inner)?;
        let reports = lab.results(&TaskId::new(graph_id)).map_err(lab_err)?;
        let out = PyDict::new(py);
        for (task_id, report) in reports {
            out.set_item(task_id.as_str(), report_to_py(py, report)?)?;
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // High-Level Backtest, Benchmark, Quantile & Pipeline Verbs
    // -----------------------------------------------------------------------

    /// Run a causal backtest on an `OptResult`, `Factor`, `Strat*`, or explicit weight matrix (`AF-103`).
    ///
    /// Supports `ExecutionSpec` (`exec=`), closed-loop `BookSpec` (`optimizer=`), integer `lot_size`
    /// with `lot_rounding="floor"|"nearest"|"greedy_topup"`, and causal publish-delay stress
    /// (`extra_lag_sessions >= 0`).
    #[pyo3(signature = (target, *, dates=None, codes=None, optimizer=None, exec=None, window=None, top_k=None, top_hold=None, rebalance_every=1, warmup=1, min_score=None, fallback=None, tier=OptArg::Unset, mode="auto", execution=OptArg::Unset, fee=OptArg::Unset, slippage=OptArg::Unset, buy_fee=OptArg::Unset, sell_fee=OptArg::Unset, buy_slippage=OptArg::Unset, sell_slippage=OptArg::Unset, fee_schedule=OptArg::Unset, booksize=OptArg::Unset, sizing=OptArg::Unset, allow_cash=OptArg::Unset, tradable=OptArg::Unset, limit_rule=OptArg::Unset, lot_size=OptArg::Unset, slippage_model=OptArg::Unset, impact_bps=OptArg::Unset, adv_floor=OptArg::Unset, adv_field=OptArg::Unset, min_trade_delta=OptArg::Unset, outside_participation=None, universe=None, cutoff=None, max_bytes=None, max_threads=None, cache_dir=None, lot_rounding=OptArg::Unset, extra_lag_sessions=OptArg::Unset, contract_multiplier=OptArg::Unset, min_commission=OptArg::Unset))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn backtest<'py>(
        &self,
        py: Python<'py>,
        target: &Bound<'py, PyAny>,
        dates: Option<&Bound<'py, PyAny>>,
        codes: Option<&Bound<'py, PyAny>>,
        optimizer: Option<&Bound<'py, PyAny>>,
        exec: Option<&Bound<'py, PyAny>>,
        window: Option<&Bound<'py, PyAny>>,
        top_k: Option<usize>,
        top_hold: Option<usize>,
        rebalance_every: usize,
        warmup: usize,
        min_score: Option<f64>,
        fallback: Option<String>,
        tier: OptArg<String>,
        mode: &str,
        execution: OptArg<String>,
        fee: OptArg<Option<f64>>,
        slippage: OptArg<Option<f64>>,
        buy_fee: OptArg<Option<f64>>,
        sell_fee: OptArg<Option<f64>>,
        buy_slippage: OptArg<Option<f64>>,
        sell_slippage: OptArg<Option<f64>>,
        fee_schedule: OptArg<Option<String>>,
        booksize: OptArg<f64>,
        sizing: OptArg<Option<String>>,
        allow_cash: OptArg<bool>,
        tradable: OptArg<bool>,
        limit_rule: OptArg<String>,
        lot_size: OptArg<Option<usize>>,
        slippage_model: OptArg<String>,
        impact_bps: OptArg<f64>,
        adv_floor: OptArg<f64>,
        adv_field: OptArg<Option<String>>,
        min_trade_delta: OptArg<f64>,
        outside_participation: Option<&Bound<'py, PyAny>>,
        universe: Option<&str>,
        cutoff: Option<&Bound<'py, PyAny>>,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
        cache_dir: Option<PathBuf>,
        lot_rounding: OptArg<String>,
        extra_lag_sessions: OptArg<i64>,
        contract_multiplier: OptArg<Option<Py<PyAny>>>,
        min_commission: OptArg<f64>,
    ) -> PyResult<Bound<'py, PyBacktestResult>> {
        let cm_arg = match contract_multiplier {
            OptArg::Unset => OptArg::Unset,
            OptArg::Set(None) => OptArg::Set(None),
            OptArg::Set(Some(obj)) => {
                OptArg::Set(parse_contract_multiplier_arg(Some(obj.bind(py)))?)
            }
        };
        backtest_impl(
            py,
            self,
            target,
            dates,
            codes,
            optimizer,
            exec,
            window,
            top_k,
            top_hold,
            rebalance_every,
            warmup,
            min_score,
            fallback,
            tier,
            mode,
            execution,
            fee,
            slippage,
            buy_fee,
            sell_fee,
            buy_slippage,
            sell_slippage,
            fee_schedule,
            booksize,
            sizing,
            allow_cash,
            tradable,
            limit_rule,
            lot_size,
            slippage_model,
            impact_bps,
            adv_floor,
            adv_field,
            min_trade_delta,
            outside_participation,
            universe,
            cutoff,
            max_bytes,
            max_threads,
            cache_dir,
            lot_rounding,
            extra_lag_sessions,
            cm_arg,
            min_commission,
        )
    }

    /// Evaluate an equal-weight frictionless benchmark curve over a universe mask.
    #[pyo3(signature = (
        mask=OptArg::Unset,
        *,
        method="equal_weight",
        window=None,
        execution="vwap",
        tradable=false,
        cutoff=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn benchmark<'py>(
        &self,
        py: Python<'py>,
        mask: OptArg<Option<Py<PyAny>>>,
        method: &str,
        window: Option<&Bound<'py, PyAny>>,
        execution: &str,
        tradable: bool,
        cutoff: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyBacktestResult>> {
        benchmark_impl(py, self, mask, method, window, execution, tradable, cutoff)
    }

    /// Backtest multiple named targets side-by-side and return a `BacktestComparison`.
    ///
    /// When `TrialLedgerConfig(mode="record")` is active on `lab`, automatically records
    /// each evaluated strategy trial idempotently and populates cross-session `n_eff`/`dsr_cum`.
    #[pyo3(signature = (targets, *, exec=None, window=None, benchmark=None, **kwargs))]
    fn backtest_many<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        targets: &Bound<'py, PyAny>,
        exec: Option<&Bound<'py, PyAny>>,
        window: Option<&Bound<'py, PyAny>>,
        benchmark: Option<&Bound<'py, PyAny>>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyBacktestComparison>> {
        backtest_many_impl(py, slf, targets, exec, window, benchmark, kwargs)
    }

    /// Run a causal quantile (`Q1..Q{groups}`) + RankIC (`open`, `vwap`, `close`) backtest on a single factor.
    ///
    /// Supports `min_obs_policy="raise"|"skip_day"` for sparse event factors and decouples `ic_only=True`
    /// from quantile bucket counts.
    #[pyo3(signature = (signal, *, groups=10, rebalance_every=1, warmup=None, active_start=None, oos_start=None, include_reverse_ls=false, ic_horizon=1, ic_horizons=None, ic_only=false, return_series=false, execution="vwap", fee=None, slippage=None, buy_fee=None, sell_fee=None, buy_slippage=None, sell_slippage=None, fee_schedule=None, booksize=1.0, tradable=true, cutoff=None, max_bytes=None, max_threads=None, cache_dir=None, role_thresholds=None, mr_bootstrap_reps=0, mr_block_len=10.0, mr_seed=42, min_obs_policy="raise"))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn backtest_quantiles<'py>(
        &self,
        py: Python<'py>,
        signal: &Bound<'py, PyAny>,
        groups: usize,
        rebalance_every: usize,
        warmup: Option<&Bound<'py, PyAny>>,
        active_start: Option<&Bound<'py, PyAny>>,
        oos_start: Option<&Bound<'py, PyAny>>,
        include_reverse_ls: bool,
        ic_horizon: usize,
        ic_horizons: Option<Vec<usize>>,
        ic_only: bool,
        return_series: bool,
        execution: &str,
        fee: Option<f64>,
        slippage: Option<f64>,
        buy_fee: Option<f64>,
        sell_fee: Option<f64>,
        buy_slippage: Option<f64>,
        sell_slippage: Option<f64>,
        fee_schedule: Option<&str>,
        booksize: f64,
        tradable: bool,
        cutoff: Option<&Bound<'py, PyAny>>,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
        cache_dir: Option<PathBuf>,
        role_thresholds: Option<&Bound<'py, PyAny>>,
        mr_bootstrap_reps: usize,
        mr_block_len: f64,
        mr_seed: u64,
        min_obs_policy: &str,
    ) -> PyResult<Bound<'py, PyQuantileReport>> {
        backtest_quantiles_impl(
            py,
            self,
            signal,
            groups,
            rebalance_every,
            warmup,
            active_start,
            oos_start,
            include_reverse_ls,
            ic_horizon,
            ic_horizons,
            ic_only,
            return_series,
            execution,
            fee,
            slippage,
            buy_fee,
            sell_fee,
            buy_slippage,
            sell_slippage,
            fee_schedule,
            booksize,
            tradable,
            cutoff,
            max_bytes,
            max_threads,
            cache_dir,
            role_thresholds,
            mr_bootstrap_reps,
            mr_block_len,
            mr_seed,
            min_obs_policy,
        )
    }

    /// Run parallel quantile + RankIC (`open`, `vwap`, `close`) screening across a batch of factors.
    ///
    /// With `ignore_failures=True`, sparse or failing factors are isolated into `.failures: dict[str, str]`
    /// without aborting the batch. When `TrialLedgerConfig(mode="record")` is active, all evaluated factors
    /// (including failed ones at `p=1.0`) are idempotently recorded into the Factor Ledger and cumulative
    /// `bh_q_cum` / `by_q_cum` columns are attached automatically.
    #[pyo3(signature = (factors, *, groups=10, rebalance_every=1, warmup=None, active_start=None, oos_start=None, include_reverse_ls=false, ic_horizon=1, ic_horizons=None, ic_only=false, return_series=false, execution="vwap", fee=None, slippage=None, buy_fee=None, sell_fee=None, buy_slippage=None, sell_slippage=None, fee_schedule=None, booksize=1.0, tradable=true, cutoff=None, max_bytes=None, max_threads=None, cache_dir=None, role_thresholds=None, mr_bootstrap_reps=0, mr_block_len=10.0, mr_seed=42, ignore_failures=false, min_obs_policy="raise", ledger_scope=None, ledger_horizon=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn backtest_quantiles_many<'py>(
        &self,
        py: Python<'py>,
        factors: &Bound<'py, PyAny>,
        groups: usize,
        rebalance_every: usize,
        warmup: Option<&Bound<'py, PyAny>>,
        active_start: Option<&Bound<'py, PyAny>>,
        oos_start: Option<&Bound<'py, PyAny>>,
        include_reverse_ls: bool,
        ic_horizon: usize,
        ic_horizons: Option<Vec<usize>>,
        ic_only: bool,
        return_series: bool,
        execution: &str,
        fee: Option<f64>,
        slippage: Option<f64>,
        buy_fee: Option<f64>,
        sell_fee: Option<f64>,
        buy_slippage: Option<f64>,
        sell_slippage: Option<f64>,
        fee_schedule: Option<&str>,
        booksize: f64,
        tradable: bool,
        cutoff: Option<&Bound<'py, PyAny>>,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
        cache_dir: Option<PathBuf>,
        role_thresholds: Option<&Bound<'py, PyAny>>,
        mr_bootstrap_reps: usize,
        mr_block_len: f64,
        mr_seed: u64,
        ignore_failures: bool,
        min_obs_policy: &str,
        ledger_scope: Option<&Bound<'py, PyAny>>,
        ledger_horizon: Option<usize>,
    ) -> PyResult<Bound<'py, PyQuantileReportCollection>> {
        backtest_quantiles_many_impl(
            py,
            self,
            factors,
            groups,
            rebalance_every,
            warmup,
            active_start,
            oos_start,
            include_reverse_ls,
            ic_horizon,
            ic_horizons,
            ic_only,
            return_series,
            execution,
            fee,
            slippage,
            buy_fee,
            sell_fee,
            buy_slippage,
            sell_slippage,
            fee_schedule,
            booksize,
            tradable,
            cutoff,
            max_bytes,
            max_threads,
            cache_dir,
            role_thresholds,
            mr_bootstrap_reps,
            mr_block_len,
            mr_seed,
            ignore_failures,
            min_obs_policy,
            ledger_scope,
            ledger_horizon,
        )
    }

    /// Execute a declarative `Pipeline` end-to-end (universes -> factors -> models/blend -> optimizer -> backtest).
    ///
    /// Automatically records strategy trials into the Strategy Ledger when `TrialLedgerConfig(mode="record")`
    /// is active and `run_backtest=True`.
    #[pyo3(signature = (
        pipeline,
        *,
        fit_window=None,
        inference_window=None,
        max_threads=None,
        run_backtest=true,
    ))]
    fn run_pipeline(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        pipeline: &Bound<'_, PyAny>,
        fit_window: Option<&Bound<'_, PyAny>>,
        inference_window: Option<&Bound<'_, PyAny>>,
        max_threads: Option<usize>,
        run_backtest: bool,
    ) -> PyResult<PyPipelineRun> {
        run_pipeline_for_lab(
            py,
            slf.as_any(),
            pipeline,
            fit_window,
            inference_window,
            max_threads,
            run_backtest,
        )
    }

    /// Execute multiple named `Pipeline`s sharing common factor evaluation and return a `PipelineComparison` (`AF-101`).
    ///
    /// Eliminates redundant factor evaluation and double-backtesting when comparing a model complexity ladder.
    #[pyo3(signature = (
        pipelines,
        *,
        fit_window=None,
        inference_window=None,
        benchmark=None,
        benchmark_name="benchmark",
        max_threads=None,
        run_backtest=true,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn run_pipelines(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        pipelines: &Bound<'_, PyAny>,
        fit_window: Option<&Bound<'_, PyAny>>,
        inference_window: Option<&Bound<'_, PyAny>>,
        benchmark: Option<&Bound<'_, PyAny>>,
        benchmark_name: &str,
        max_threads: Option<usize>,
        run_backtest: bool,
    ) -> PyResult<PyPipelineComparison> {
        run_pipelines_for_lab(
            py,
            slf.as_any(),
            pipelines,
            fit_window,
            inference_window,
            benchmark,
            benchmark_name,
            max_threads,
            run_backtest,
        )
    }

    /// Run type-isolated close-of-day live inference (`lag_sessions=0`, `for_execution_session="next_open"`).
    ///
    /// Supports factor-only, `LinearSpec`, `LgbmSpec`, and mixed `BlendSpec` (including `rank_gauss_average`),
    /// honors `fit_window[1]` + `cadence_days` (`refit_mode="anchored_cadence"|"fixed_fit_window"|"latest_expanding"`),
    /// honors `BookSpec.rebalance_every` + `rebalance_anchor`, distinguishes explicit `mask=None` (unmasked) from
    /// omitted `mask` (inherits pipeline/lab default), fails closed on unknown symbols in `current_weights`
    /// (`unknown_initial_policy="error"|"warn"|"ignore"`), and attaches unmasked `lag=0` `ref_prices`,
    /// `universe_flags`, and `max_weight_caps`.
    #[pyo3(signature = (
        pipeline,
        *,
        as_of=None,
        fit_window=None,
        current_weights=None,
        optimizer=None,
        mask=OptArg::Unset,
        refit_mode="anchored_cadence",
        unknown_initial_policy="error",
        max_threads=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn predict_live(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        pipeline: &Bound<'_, PyAny>,
        as_of: Option<&Bound<'_, PyAny>>,
        fit_window: Option<&Bound<'_, PyAny>>,
        current_weights: Option<&Bound<'_, PyAny>>,
        optimizer: Option<&Bound<'_, PyAny>>,
        mask: OptArg<Option<Py<PyAny>>>,
        refit_mode: &str,
        unknown_initial_policy: &str,
        max_threads: Option<usize>,
    ) -> PyResult<super::pipeline::PyLivePrediction> {
        super::pipeline::predict_live_for_lab(
            py,
            slf.as_any(),
            pipeline,
            as_of,
            fit_window,
            current_weights,
            optimizer,
            mask,
            refit_mode,
            unknown_initial_policy,
            max_threads,
        )
    }

    /// Audit PIT truncation invariance (`tol=0.0`) by physically truncating source data at each date in `trunc_dates`.
    ///
    /// Accepts a `Pipeline`, a callback `fn(sub_lab) -> Factor | dict[str, Factor]`, and/or declarative
    /// `universes=["U_alive", ...] | "all"` (`AF-100`). Reports `per_key_max_diff` and exact `first_violation`
    /// coordinates (`trunc_date`, `key`, `trade_date`, `symbol`, `full_val`, `trunc_val`, `abs_diff`) on mismatch.
    #[pyo3(signature = (
        pipeline=None,
        *,
        trunc_dates,
        fit_window=None,
        inference_window=None,
        tol=0.0,
        max_threads=None,
        universes=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn audit_truncation(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        pipeline: Option<&Bound<'_, PyAny>>,
        trunc_dates: &Bound<'_, PyAny>,
        fit_window: Option<&Bound<'_, PyAny>>,
        inference_window: Option<&Bound<'_, PyAny>>,
        tol: f64,
        max_threads: Option<usize>,
        universes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyTruncationAuditReport> {
        audit_truncation_for_lab(
            py,
            slf,
            pipeline,
            trunc_dates,
            fit_window,
            inference_window,
            tol,
            max_threads,
            universes,
        )
    }

    /// Run chronological day-by-day stateful Pseudo-Prod replay on a frozen `Pipeline` (`AF-102`, `AF-108`).
    ///
    /// Supports all three matching tiers (`matching="bar"|"snapshot"|"lob"`):
    /// - `"bar"`: bar-level settlement at `ExecutionSpec` price with statutory/brokerage costs.
    /// - `"snapshot"`: intraday L1/L2 depth-book sweeping & spread crossing from `matching_source`
    ///   (`TableSource`, Parquet path, or DataFrame; supports canonical `bid_px_1..K`/`ask_px_1..K`
    ///   plus CN Futures L1, CN CB 5-level, and CN A-share Wind L2 schemas).
    /// - `"lob"`: intraday L2/L3 MBO order-by-order FIFO price-time queue replay from a unified MBO
    ///   `TableSource` or paired `{"orders": ..., "trades": ...}` / `(orders, trades)` sources.
    ///
    /// `Pipeline` signal evaluation stays 100% invariant across `"bar"`, `"snapshot"`, and `"lob"`;
    /// use `PseudoProdResult.compare_matrix(matrix_run)` and `.summary` slippage/fill-rate metrics.
    #[pyo3(signature = (
        pipeline,
        *,
        fit_window=None,
        window=None,
        initial_cash=100_000.0,
        matching="bar",
        matching_source=None,
        lot_rounding=None,
        sell_before_buy=true,
        refit_mode="anchored_cadence",
        execution=None,
        matching_symbol_field=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn run_pseudo_prod<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        pipeline: &Bound<'py, PyAny>,
        fit_window: Option<&Bound<'py, PyAny>>,
        window: Option<&Bound<'py, PyAny>>,
        initial_cash: f64,
        matching: &str,
        matching_source: Option<&Bound<'py, PyAny>>,
        lot_rounding: Option<&str>,
        sell_before_buy: bool,
        refit_mode: &str,
        execution: Option<&Bound<'py, PyAny>>,
        matching_symbol_field: Option<&str>,
    ) -> PyResult<PyPseudoProdResult> {
        run_pseudo_prod_for_lab(
            py,
            slf.as_any(),
            pipeline,
            fit_window,
            window,
            initial_cash,
            matching,
            matching_source,
            lot_rounding,
            sell_before_buy,
            refit_mode,
            execution,
            matching_symbol_field,
        )
    }

    /// Audit Matrix (`run_pipeline`) vs chronological Pseudo-Prod (`run_pseudo_prod(matching="bar")`) parity (`AF-102`).
    #[pyo3(signature = (
        pipeline,
        *,
        fit_window=None,
        window=None,
        initial_cash=100_000.0,
        lot_rounding=None,
        sell_before_buy=true,
        refit_mode="anchored_cadence",
        execution=None,
        max_threads=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn audit_parity<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        pipeline: &Bound<'py, PyAny>,
        fit_window: Option<&Bound<'py, PyAny>>,
        window: Option<&Bound<'py, PyAny>>,
        initial_cash: f64,
        lot_rounding: Option<&str>,
        sell_before_buy: bool,
        refit_mode: &str,
        execution: Option<&Bound<'py, PyAny>>,
        max_threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        audit_parity_for_lab(
            py,
            slf.as_any(),
            pipeline,
            fit_window,
            window,
            initial_cash,
            lot_rounding,
            sell_before_buy,
            refit_mode,
            execution,
            max_threads,
        )
    }

    // -----------------------------------------------------------------------
    // Cross-Session Asset-Scoped 3-Ledger Trial Governance (AF-062)
    // -----------------------------------------------------------------------

    /// Configure or clear the cross-session asset-scoped 3-ledger TrialLedger (`AF-062`, `AF-099`).
    ///
    /// Pass a `TrialLedgerConfig(store_dir, mode="off"|"readonly"|"record", ...)` or `None` to disable.
    fn configure_trial_ledger(&self, config: Option<PyTrialLedgerConfig>) -> PyResult<()> {
        let mut lab = checked_lab(&self.inner)?;
        match config {
            None => {
                lab.clear_trial_ledger();
                Ok(())
            }
            Some(cfg) => lab.set_trial_ledger(cfg.inner).map_err(map_ledger_err),
        }
    }

    /// Bind a declarative, asset-agnostic FactorWarehouse onto this ``AlfarsLab`` (`AF-107`).
    ///
    /// Accepts either a :class:`FactorWarehouseConfig`, a ``store_dir`` path (str / PathLike)
    /// with keyword overrides, or ``None`` to unbind. When ``store_dir`` is omitted on
    /// ``FactorWarehouseConfig(store_dir=None, ...)``, resolves ``ALFARS_WAREHOUSE_DIR``.
    #[pyo3(signature = (
        config=None,
        *,
        asset_class=None,
        is_val_max_date=None,
        fdr_method=None,
        fdr_alpha=None,
        minimum_effect=None,
        desired_power=None,
        min_monotonicity=None,
        min_coverage=None,
        min_finite_ratio=None,
        require_truncation_audit=None,
        actor=None,
        family=None,
        groups=None,
        ic_horizon=None,
        ic_horizons=None,
        execution=None
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn configure_factor_warehouse(
        &self,
        config: Option<&Bound<'_, PyAny>>,
        asset_class: Option<&str>,
        is_val_max_date: Option<&Bound<'_, PyAny>>,
        fdr_method: Option<&str>,
        fdr_alpha: Option<f64>,
        minimum_effect: Option<f64>,
        desired_power: Option<f64>,
        min_monotonicity: Option<f64>,
        min_coverage: Option<f64>,
        min_finite_ratio: Option<f64>,
        require_truncation_audit: Option<bool>,
        actor: Option<&str>,
        family: Option<&str>,
        groups: Option<usize>,
        ic_horizon: Option<usize>,
        ic_horizons: Option<Vec<usize>>,
        execution: Option<&str>,
    ) -> PyResult<()> {
        let has_overrides = asset_class.is_some()
            || is_val_max_date.is_some_and(|v| !v.is_none())
            || fdr_method.is_some()
            || fdr_alpha.is_some()
            || minimum_effect.is_some()
            || desired_power.is_some()
            || min_monotonicity.is_some()
            || min_coverage.is_some()
            || min_finite_ratio.is_some()
            || require_truncation_audit.is_some()
            || actor.is_some()
            || family.is_some()
            || groups.is_some()
            || ic_horizon.is_some()
            || ic_horizons.is_some()
            || execution.is_some();

        let mut inner = match config.filter(|o| !o.is_none()) {
            None => {
                if !has_overrides {
                    let mut lab = checked_lab(&self.inner)?;
                    lab.clear_declarative_factor_warehouse();
                    return Ok(());
                }
                let dir = crate::declarative_warehouse::resolve_store_dir_arg(None)?;
                alfars_lab::DeclarativeWarehouseConfig {
                    store_dir: dir,
                    ..Default::default()
                }
            }
            Some(cfg_obj) => {
                if let Ok(cfg) = cfg_obj
                    .extract::<PyRef<'_, crate::declarative_warehouse::PyFactorWarehouseConfig>>()
                {
                    cfg.inner.clone()
                } else {
                    let dir = crate::declarative_warehouse::resolve_store_dir_arg(Some(cfg_obj))?;
                    alfars_lab::DeclarativeWarehouseConfig {
                        store_dir: dir,
                        ..Default::default()
                    }
                }
            }
        };

        if let Some(ac) = asset_class {
            inner.asset_class = ac.to_string();
        }
        if let Some(d) =
            crate::declarative_warehouse::parse_opt_iso_date(is_val_max_date, "is_val_max_date")?
        {
            inner.is_val_max_date = Some(d);
        }
        if let Some(m) = fdr_method {
            inner.fdr_method = m.to_string();
        }
        if let Some(a) = fdr_alpha {
            inner.fdr_alpha = a;
        }
        if let Some(e) = minimum_effect {
            inner.minimum_effect = e;
        }
        if let Some(p) = desired_power {
            inner.desired_power = p;
        }
        if let Some(m) = min_monotonicity {
            inner.min_monotonicity = m;
        }
        if let Some(c) = min_coverage {
            inner.min_coverage = c;
        }
        if let Some(f) = min_finite_ratio {
            inner.min_finite_ratio = f;
        }
        if let Some(r) = require_truncation_audit {
            inner.require_truncation_audit = r;
        }
        if let Some(a) = actor {
            inner.actor = a.to_string();
        }
        if let Some(f) = family {
            inner.family = f.to_string();
        }
        if let Some(g) = groups {
            inner.groups = g;
        }
        if let Some(h) = ic_horizon {
            inner.ic_horizon = h;
        }
        if let Some(hs) = ic_horizons {
            inner.ic_horizons = hs;
        }
        if let Some(ex) = execution {
            inner.execution = ex.to_string();
        }

        let mut lab = checked_lab(&self.inner)?;
        lab.set_declarative_factor_warehouse(inner)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn factor_warehouse_config(
        &self,
    ) -> PyResult<Option<crate::declarative_warehouse::PyFactorWarehouseConfig>> {
        let lab = checked_lab(&self.inner)?;
        Ok(lab.declarative_factor_warehouse().map(|wh| {
            crate::declarative_warehouse::PyFactorWarehouseConfig {
                inner: wh.config().clone(),
            }
        }))
    }

    #[getter]
    fn trial_ledger_mode(&self) -> PyResult<&'static str> {
        let lab = checked_lab(&self.inner)?;
        Ok(mode_to_str(lab.trial_ledger_mode()))
    }

    /// Record a factor screening trial idempotently into the asset-scoped Train Factor Ledger.
    #[pyo3(signature = (
        *,
        scope_window,
        label_spec,
        expr_hash,
        factor_name,
        mean_ic,
        hac_t,
        p_value,
        dataset_fingerprint=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn record_factor_trial(
        &self,
        scope_window: &Bound<'_, PyAny>,
        label_spec: String,
        expr_hash: String,
        factor_name: String,
        mean_ic: f64,
        hac_t: f64,
        p_value: f64,
        dataset_fingerprint: Option<String>,
    ) -> PyResult<bool> {
        let window = extract_scope_window(scope_window, "scope_window")?;
        let record = build_factor_trial_record(
            window,
            label_spec,
            expr_hash,
            factor_name,
            mean_ic,
            hac_t,
            p_value,
            dataset_fingerprint,
        );
        let lab = checked_lab(&self.inner)?;
        lab.record_factor_trial(record).map_err(map_ledger_err)
    }

    /// Query the Train Factor Ledger and return a typed, dict-compatible `FactorLedgerReport` (`to_polars()` / `to_pandas()`).
    #[pyo3(signature = (*, scope_window=None))]
    fn query_factor_ledger<'py>(
        &self,
        py: Python<'py>,
        scope_window: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyFactorLedgerReport>> {
        let window = extract_opt_scope_window(scope_window, "scope_window")?;
        let lab = checked_lab(&self.inner)?;
        let asset_class = lab
            .trial_ledger()
            .map_or("default", |l| l.config().asset_class.as_str());
        let scope = build_scope_key(asset_class, alfars_lab::TrialSplitRole::Train, window);
        let summary = lab.query_factor_ledger(&scope).map_err(map_ledger_err)?;
        factor_summary_to_py(py, summary)
    }

    /// Record a strategy trial idempotently into the asset-scoped Val Strategy Ledger.
    #[pyo3(signature = (
        *,
        scope_window,
        pipeline_fingerprint,
        exec_fingerprint,
        strategy_name,
        sharpe_ann,
        daily_dates,
        daily_returns,
        skewness=0.0,
        excess_kurtosis=0.0,
        dataset_fingerprint=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python AlfarsLab API signature"
    )]
    fn record_strategy_trial(
        &self,
        scope_window: &Bound<'_, PyAny>,
        pipeline_fingerprint: String,
        exec_fingerprint: String,
        strategy_name: String,
        sharpe_ann: f64,
        daily_dates: &Bound<'_, PyAny>,
        daily_returns: &Bound<'_, PyAny>,
        skewness: f64,
        excess_kurtosis: f64,
        dataset_fingerprint: Option<String>,
    ) -> PyResult<bool> {
        let window = extract_scope_window(scope_window, "scope_window")?;
        let record = build_strategy_trial_record(
            window,
            pipeline_fingerprint,
            exec_fingerprint,
            strategy_name,
            sharpe_ann,
            daily_dates,
            daily_returns,
            skewness,
            excess_kurtosis,
            dataset_fingerprint,
        )?;
        let lab = checked_lab(&self.inner)?;
        lab.record_strategy_trial(record).map_err(map_ledger_err)
    }

    /// Query the Val Strategy Ledger and return a typed, dict-compatible `StrategyLedgerReport` (`to_polars()` / `to_pandas()`).
    #[pyo3(signature = (*, scope_window=None))]
    fn query_strategy_ledger<'py>(
        &self,
        py: Python<'py>,
        scope_window: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyStrategyLedgerReport>> {
        let window = extract_opt_scope_window(scope_window, "scope_window")?;
        let lab = checked_lab(&self.inner)?;
        let asset_class = lab
            .trial_ledger()
            .map_or("default", |l| l.config().asset_class.as_str());
        let scope = build_scope_key(asset_class, alfars_lab::TrialSplitRole::Val, window);
        let summary = lab.query_strategy_ledger(&scope).map_err(map_ledger_err)?;
        strategy_summary_to_py(py, summary)
    }

    /// Append a Test-split unseal audit record into the append-only Test Unseal Ledger.
    #[pyo3(signature = (*, scope_window, strategy_fingerprint, pre_registered_gate_meta=""))]
    fn record_test_unseal(
        &self,
        scope_window: &Bound<'_, PyAny>,
        strategy_fingerprint: String,
        pre_registered_gate_meta: &str,
    ) -> PyResult<usize> {
        let window = extract_scope_window(scope_window, "scope_window")?;
        let record = build_test_unseal_record(
            window,
            strategy_fingerprint,
            pre_registered_gate_meta.to_string(),
        );
        let lab = checked_lab(&self.inner)?;
        let _ = lab.record_test_unseal(record).map_err(map_ledger_err)?;
        let asset_class = lab
            .trial_ledger()
            .map_or("default", |l| l.config().asset_class.as_str());
        let summary = lab
            .query_test_unseals(asset_class)
            .map_err(map_ledger_err)?;
        Ok(summary.n_test_unseals)
    }

    /// Query append-only Test-split unseal audit records for the configured asset class.
    fn query_test_unseals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let lab = checked_lab(&self.inner)?;
        let asset_class = lab
            .trial_ledger()
            .map_or("default", |l| l.config().asset_class.as_str());
        let summary = lab
            .query_test_unseals(asset_class)
            .map_err(map_ledger_err)?;
        test_unseal_summary_to_py(py, summary)
    }

    fn __repr__(&self) -> String {
        match self.inner.lock() {
            Ok(lab) => {
                if lab.is_closed() {
                    return "AlfarsLab(closed=True)".to_string();
                }
                match lab.epoch_snapshot() {
                    Some((ts, generation)) => {
                        let last_micros = ts.micros().saturating_sub(1);
                        let cutoff = chrono::DateTime::from_timestamp_micros(last_micros as i64)
                            .map(|dt| dt.date_naive().format("%Y-%m-%d").to_string())
                            .unwrap_or_else(|| ts.micros().to_string());
                        format!("AlfarsLab(cutoff={cutoff:?}, generation={generation})")
                    }
                    None => "AlfarsLab(cutoff=None)".to_string(),
                }
            }
            Err(_) => "AlfarsLab(poisoned=True)".to_string(),
        }
    }
}
