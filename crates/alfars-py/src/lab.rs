//! Unified `AlfarsLab` (`PyLab`) PyO3 facade: single `#[pymethods]` delegation
//! block backed by `lab/{state, lifecycle}`, `lab_direct`, `lab_backtest`,
//! `lab_quantiles`, `pipeline`, and the 7 native `*NS` namespaces.

mod lifecycle;
mod state;

pub(crate) use state::{
    DetachedLabError, LabSessionState, PyLab, checked_lab, checked_lab_detached,
};

use std::path::PathBuf;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};

use super::conversions::{OptArg, lab_err, parse_contract_multiplier_arg};
use super::data_env::PyDataEnv;
use super::declarative_warehouse::PyFactorWarehouseConfig;
use super::governance::{
    PyDeploymentRecord, PyGateReport, PyGateRequest, PyIncidentProtocol, PyReleasePlan,
    PyTelemetryEvent, PyWatchdogReport,
};
use super::lab_backtest::{
    BacktestArgs, BenchmarkArgs, backtest_impl, backtest_many_impl, benchmark_impl,
};
use super::lab_direct::{
    FromDataFrameDirectArgs, FromDataSpecDirectArgs, FromParquetDirectArgs,
    from_data_spec_direct_impl, from_dataframe_direct_impl, from_parquet_direct_impl,
};
use super::lab_quantiles::{
    BacktestQuantilesArgs, BacktestQuantilesManyArgs, backtest_quantiles_impl,
    backtest_quantiles_many_impl,
};
use super::ns::data::{LoadMarketPanelArgs, load_market_panel_py};
use super::ns::{PyClusterNS, PyDataNS, PyFactorNS, PyMlNS, PyOptNS, PyStratNS, PyUniverseNS};
use super::pipeline::{
    AuditParityArgs, AuditTruncationArgs, PredictLiveArgs, PseudoProdArgs, PyLivePrediction,
    PyPipelineComparison, PyPipelineRun, PyPseudoProdResult, PyTruncationAuditReport,
    RunPipelinesArgs, audit_parity_for_lab, audit_truncation_for_lab, predict_live_for_lab,
    run_pipeline_for_lab, run_pipelines_for_lab, run_pseudo_prod_for_lab,
};
use super::reports::{
    PyBacktestComparison, PyBacktestResult, PyEpochView, PyExecutionSpec, PyQuantileReport,
    PyQuantileReportCollection,
};
use super::trial_ledger::{PyFactorLedgerReport, PyStrategyLedgerReport, PyTrialLedgerConfig};
use lifecycle::{
    ConfigureFactorWarehouseArgs, RecordFactorTrialArgs, RecordStrategyTrialArgs, ResearchStoreArgs,
};

#[pymethods]
impl PyLab {
    // 7 Native Rust Namespaces (each checks `checked_lab` up front)
    #[getter]
    fn universe(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyUniverseNS> {
        Ok(PyUniverseNS {
            lab: Self::checked_py(slf, py)?,
        })
    }
    #[getter]
    fn data(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyDataNS> {
        Ok(PyDataNS {
            lab: Self::checked_py(slf, py)?,
        })
    }
    #[getter]
    fn factor(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyFactorNS> {
        Ok(PyFactorNS {
            lab: Self::checked_py(slf, py)?,
        })
    }
    #[getter]
    fn strat(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyStratNS> {
        Ok(PyStratNS {
            lab: Self::checked_py(slf, py)?,
        })
    }
    #[getter]
    fn opt(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyOptNS> {
        Ok(PyOptNS {
            lab: Self::checked_py(slf, py)?,
        })
    }
    /// Single-authority distributed discovery control namespace (`ClusterNS`).
    #[getter]
    fn cluster(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyClusterNS> {
        Ok(PyClusterNS {
            lab: Self::checked_py(slf, py)?,
        })
    }
    #[getter]
    fn ml(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyMlNS> {
        Ok(PyMlNS {
            lab: Self::checked_py(slf, py)?,
        })
    }

    // Lifecycle & Context Manager
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        lifecycle::close_lab(self, py)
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
        lifecycle::close_lab(self, py)?;
        Ok(false)
    }

    // Factory Classmethods

    /// Construct an orchestration ``AlfarsLab`` without bound file/Parquet sources.
    ///
    /// Note: ``lab.data.panel(...)`` and ``lab.factor.eval(...)`` require a
    /// configured data environment — use ``AlfarsLab.from_config(toml_path)``,
    /// ``AlfarsLab.from_parquet(path)``, ``AlfarsLab.from_dataframe(df)``, or
    /// ``AlfarsLab.from_data_spec(spec)``.
    #[classmethod]
    #[pyo3(signature = (data_env=None))]
    fn from_env(_cls: &Bound<'_, PyType>, data_env: Option<PyDataEnv>) -> PyResult<Self> {
        lifecycle::from_env_lab(data_env)
    }

    /// Construct an ``AlfarsLab`` backed by a bounded local research persistence store.
    #[classmethod]
    #[pyo3(signature = (root, *, schema, max_key_bytes, max_record_bytes, max_records, max_state_bytes, max_stale_tmp_entries, max_task_allocation_bytes))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
        lifecycle::from_research_store_lab(ResearchStoreArgs {
            root,
            schema,
            max_key_bytes,
            max_record_bytes,
            max_records,
            max_state_bytes,
            max_stale_tmp_entries,
            max_task_allocation_bytes,
        })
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
    ///     [data]
    ///     calendar_source = "cal_src"
    ///     [data.routes]
    ///     "1d" = "cb_ds"
    ///     # Define [[data.sources]] (calendar_file + 1d_panel) and [[data.datasets]] (partition_keys = []).
    #[classmethod]
    #[pyo3(signature = (path))]
    fn from_config(_cls: &Bound<'_, PyType>, path: &Bound<'_, PyAny>) -> PyResult<Self> {
        lifecycle::from_config_lab(path)
    }

    /// Build an ``AlfarsLab`` directly in memory from a local Parquet file or Hive directory
    /// with automatic partition/symbol discovery, ``aliases``, ``sidecars``, and trading calendar construction.
    #[classmethod]
    #[pyo3(signature = (path, *, symbols=None, fields=None, rename=None, aliases=None, sidecars=None, calendar_source=None, layout=None, partition_keys=None, custom_fields=None, allow_custom_fields=false, cutoff=None, warmup_start=None, data_range=None, market="CN", scope="research"))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
        from_parquet_direct_impl(
            py,
            FromParquetDirectArgs {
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
                market: market.to_string(),
                scope: scope.to_string(),
            },
        )
    }

    /// Build an ``AlfarsLab`` directly in memory from a Polars, PyArrow, DuckDB, or Pandas DataFrame
    /// via zero-copy Arrow PyCapsule C Stream import.
    #[classmethod]
    #[pyo3(signature = (df, *, symbols=None, calendar_dates=None, rename=None, aliases=None, sidecars=None, custom_fields=None, allow_custom_fields=true, cutoff=None, warmup_start=None, data_range=None, market="CN", scope="research"))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
        from_dataframe_direct_impl(
            py,
            FromDataFrameDirectArgs {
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
                market: market.to_string(),
                scope: scope.to_string(),
            },
        )
    }

    /// Build an ``AlfarsLab`` directly in memory from a declarative multi-source PIT ``DataSpec``
    /// with optional content-addressed ``cache_dir``.
    #[classmethod]
    #[pyo3(signature = (spec, *, cutoff=None, warmup_start=None, data_range=None, cache_dir=None, market="CN", scope="research"))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
        from_data_spec_direct_impl(
            py,
            FromDataSpecDirectArgs {
                spec,
                cutoff,
                warmup_start,
                data_range,
                cache_dir,
                market: market.to_string(),
                scope: scope.to_string(),
            },
        )
    }

    // Session Configuration: Epoch, Data Range, Budget, Mask, Execution, Universe

    /// Read-only view of the active point-in-time research epoch (`EpochView(cutoff, generation)`).
    ///
    /// `lab.epoch.cutoff` exposes the inclusive ISO `"YYYY-MM-DD"` cutoff date derived from the
    /// session's exclusive end-of-day UTC cutoff timestamp (or `None` before `set_cutoff(...)`),
    /// and `lab.epoch.generation` monotonically increments on every `set_cutoff(...)` update.
    #[getter]
    fn epoch(&self) -> PyResult<Option<PyEpochView>> {
        lifecycle::epoch_view(self)
    }

    /// Set the session's point-in-time research cutoff (`date`, `datetime`, `YYYYMMDD` int, or ISO str).
    ///
    /// Date inputs map to an exclusive UTC end-of-day cutoff so all observations on or before the
    /// date remain visible (`lab.epoch.cutoff == "YYYY-MM-DD"`). Calling `set_cutoff` again
    /// monotonically increments `lab.epoch.generation` to stain downstream acceptances.
    fn set_cutoff(&self, dt: &Bound<'_, PyAny>) -> PyResult<()> {
        lifecycle::set_cutoff_lab(self, dt)
    }

    fn set_data_range(&self, start: &Bound<'_, PyAny>, end: &Bound<'_, PyAny>) -> PyResult<()> {
        lifecycle::set_data_range_lab(self, start, end)
    }

    #[pyo3(signature = (*, max_bytes=None, max_threads=None))]
    fn set_budget(&self, max_bytes: Option<u64>, max_threads: Option<usize>) -> PyResult<()> {
        lifecycle::set_budget_lab(self, max_bytes, max_threads)
    }

    /// Cutoff-enforced, calendar-aligned market panel loader (backward-compatible
    /// top-level alias forwarding to the same loader as ``lab.data.panel(...)``).
    ///
    /// Accepts either ``window=(start, end)`` or ``start=..., end=...`` (not both).
    #[pyo3(signature = (codes=None, fields=None, *, window=None, start=None, end=None, cutoff=None, adjusted=true, max_bytes=None, max_threads=None))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
        load_market_panel_py(
            py,
            LoadMarketPanelArgs {
                inner: &self.inner,
                codes,
                fields,
                window,
                start,
                end,
                cutoff,
                adjusted,
                max_bytes,
                max_threads,
            },
        )
    }

    #[getter]
    fn budget(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        lifecycle::budget_dict(self, py)
    }
    fn set_default_mask(&self, mask: &Bound<'_, PyAny>) -> PyResult<()> {
        lifecycle::set_default_mask_lab(self, mask)
    }
    #[getter]
    fn default_mask(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        drop(checked_lab(&self.inner)?);
        self.clone_default_mask(py)
    }
    fn set_execution(&self, spec: &Bound<'_, PyAny>) -> PyResult<()> {
        lifecycle::set_execution_lab(self, spec)
    }
    #[getter]
    fn execution(&self) -> PyResult<Option<PyExecutionSpec>> {
        lifecycle::execution_spec(self)
    }
    #[pyo3(signature = (filter=None))]
    fn set_universe(&self, filter: Option<String>) -> PyResult<()> {
        checked_lab(&self.inner)?
            .set_universe(filter)
            .map_err(lab_err)
    }
    /// Resolve Rust `InstrumentId`s returned by `Factor.instruments` to canonical `ts_code` strings.
    fn resolve_symbols(&self, instruments: Vec<u64>) -> PyResult<Vec<String>> {
        lifecycle::resolve_symbols_lab(self, instruments)
    }

    // Governance Verbs
    fn gate(&self, request: PyGateRequest) -> PyResult<PyGateReport> {
        lifecycle::gate_lab(self, request)
    }
    fn deploy(&self, plan: PyReleasePlan) -> PyResult<PyDeploymentRecord> {
        lifecycle::deploy_lab(self, plan)
    }
    fn rollback(&self, release_id: String) -> PyResult<PyDeploymentRecord> {
        lifecycle::rollback_lab(self, release_id)
    }
    fn telemetry(&self) -> PyResult<Vec<PyTelemetryEvent>> {
        lifecycle::telemetry_lab(self)
    }
    fn watchdog(&self) -> PyResult<PyWatchdogReport> {
        lifecycle::watchdog_lab(self)
    }
    fn incident(&self, protocol: PyIncidentProtocol) -> PyResult<u64> {
        lifecycle::incident_lab(self, protocol)
    }

    // High-Level Backtest, Benchmark, Quantile & Pipeline Verbs

    /// Run a causal backtest on an `OptResult`, `Factor`, `Strat*`, or explicit weight matrix (`AF-103`).
    ///
    /// Supports `ExecutionSpec` (`exec=`), closed-loop `BookSpec` (`optimizer=`), integer `lot_size`
    /// with `lot_rounding="floor"|"nearest"|"greedy_topup"`, and causal publish-delay stress
    /// (`extra_lag_sessions >= 0`).
    #[pyo3(signature = (target, *, dates=None, codes=None, optimizer=None, exec=None, window=None, top_k=None, top_hold=None, rebalance_every=1, warmup=1, min_score=None, fallback=None, tier=OptArg::Unset, mode="auto", execution=OptArg::Unset, fee=OptArg::Unset, slippage=OptArg::Unset, buy_fee=OptArg::Unset, sell_fee=OptArg::Unset, buy_slippage=OptArg::Unset, sell_slippage=OptArg::Unset, fee_schedule=OptArg::Unset, booksize=OptArg::Unset, sizing=OptArg::Unset, allow_cash=OptArg::Unset, tradable=OptArg::Unset, limit_rule=OptArg::Unset, lot_size=OptArg::Unset, slippage_model=OptArg::Unset, impact_bps=OptArg::Unset, adv_floor=OptArg::Unset, adv_field=OptArg::Unset, min_trade_delta=OptArg::Unset, outside_participation=None, universe=None, cutoff=None, max_bytes=None, max_threads=None, cache_dir=None, lot_rounding=OptArg::Unset, extra_lag_sessions=OptArg::Unset, contract_multiplier=OptArg::Unset, min_commission=OptArg::Unset))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
            BacktestArgs {
                lab_ref: self,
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
                contract_multiplier: cm_arg,
                min_commission,
            },
        )
    }

    /// Evaluate a frictionless equal-weight or custom-weighted benchmark curve over a universe mask.
    #[pyo3(signature = (mask=OptArg::Unset, *, method="equal_weight", weights=None, window=None, execution="vwap", tradable=false, cutoff=None))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
    fn benchmark<'py>(
        &self,
        py: Python<'py>,
        mask: OptArg<Option<Py<PyAny>>>,
        method: &str,
        weights: Option<&Bound<'py, PyAny>>,
        window: Option<&Bound<'py, PyAny>>,
        execution: &str,
        tradable: bool,
        cutoff: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyBacktestResult>> {
        benchmark_impl(
            py,
            BenchmarkArgs {
                lab_ref: self,
                mask,
                method,
                weights,
                window,
                execution,
                tradable,
                cutoff,
            },
        )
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
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
            BacktestQuantilesArgs {
                lab_ref: self,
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
            },
        )
    }

    /// Run parallel quantile + RankIC (`open`, `vwap`, `close`) screening across a batch of factors.
    ///
    /// With `ignore_failures=True`, sparse or failing factors are isolated into `.failures: dict[str, str]`
    /// without aborting the batch. When `TrialLedgerConfig(mode="record")` is active, all evaluated factors
    /// (including failed ones at `p=1.0`) are idempotently recorded into the Factor Ledger and cumulative
    /// `bh_q_cum` / `by_q_cum` columns are attached automatically.
    #[pyo3(signature = (factors, *, groups=10, rebalance_every=1, warmup=None, active_start=None, oos_start=None, include_reverse_ls=false, ic_horizon=1, ic_horizons=None, ic_only=false, return_series=false, execution="vwap", fee=None, slippage=None, buy_fee=None, sell_fee=None, buy_slippage=None, sell_slippage=None, fee_schedule=None, booksize=1.0, tradable=true, cutoff=None, max_bytes=None, max_threads=None, cache_dir=None, role_thresholds=None, mr_bootstrap_reps=0, mr_block_len=10.0, mr_seed=42, ignore_failures=false, min_obs_policy="raise", ledger_scope=None, ledger_horizon=None))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
            BacktestQuantilesManyArgs {
                lab_ref: self,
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
            },
        )
    }

    /// Execute a declarative `Pipeline` end-to-end (universes -> factors -> models/blend -> optimizer -> backtest).
    ///
    /// Automatically records strategy trials into the Strategy Ledger when `TrialLedgerConfig(mode="record")`
    /// is active and `run_backtest=True`.
    #[pyo3(signature = (pipeline, *, fit_window=None, inference_window=None, max_threads=None, run_backtest=true))]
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
    #[pyo3(signature = (pipelines, *, fit_window=None, inference_window=None, benchmark=None, benchmark_name="benchmark", max_threads=None, run_backtest=true))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
            RunPipelinesArgs {
                pipelines,
                fit_window,
                inference_window,
                benchmark,
                benchmark_name,
                max_threads,
                run_backtest,
            },
        )
    }

    /// Run type-isolated close-of-day live inference (`lag_sessions=0`, `for_execution_session="next_open"`).
    ///
    /// Supports factor-only, `LinearSpec`, `LgbmSpec`, and `BlendSpec`; honors `fit_window` + `cadence_days`
    /// (`refit_mode`), `BookSpec.rebalance_every` + `rebalance_anchor`, `mask` override vs default,
    /// `unknown_initial_policy`, and attaches unmasked `lag=0` `ref_prices`, `universe_flags`, and `max_weight_caps`.
    #[pyo3(signature = (pipeline, *, as_of=None, fit_window=None, current_weights=None, optimizer=None, mask=OptArg::Unset, refit_mode="anchored_cadence", unknown_initial_policy="error", max_threads=None))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
    ) -> PyResult<PyLivePrediction> {
        predict_live_for_lab(
            py,
            slf.as_any(),
            PredictLiveArgs {
                pipeline,
                as_of,
                fit_window,
                current_weights,
                optimizer,
                mask,
                refit_mode,
                unknown_initial_policy,
                max_threads,
            },
        )
    }

    /// Audit PIT truncation invariance (`tol=0.0`) by physically truncating source data at each date in `trunc_dates`.
    ///
    /// Accepts a `Pipeline`, a callback `fn(sub_lab) -> Factor | dict[str, Factor]`, and/or declarative
    /// `universes=["U_alive", ...] | "all"` (`AF-100`). Reports `per_key_max_diff` and exact `first_violation`
    /// coordinates (`trunc_date`, `key`, `trade_date`, `symbol`, `full_val`, `trunc_val`, `abs_diff`) on mismatch.
    #[pyo3(signature = (pipeline=None, *, trunc_dates, fit_window=None, inference_window=None, tol=0.0, max_threads=None, universes=None))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
            AuditTruncationArgs {
                pipeline,
                trunc_dates,
                fit_window,
                inference_window,
                tol,
                max_threads,
                universes,
            },
        )
    }

    /// Run chronological day-by-day stateful Pseudo-Prod replay on a frozen `Pipeline` (`AF-102`, `AF-108`).
    ///
    /// Supports `matching="bar"|"snapshot"|"lob"` (`snapshot`/`lob` consume `matching_source` depth or MBO
    /// tables); `Pipeline` signal evaluation stays invariant across all three matching tiers.
    #[pyo3(signature = (pipeline, *, fit_window=None, window=None, initial_cash=100_000.0, matching="bar", matching_source=None, lot_rounding=None, sell_before_buy=true, refit_mode="anchored_cadence", execution=None, matching_symbol_field=None))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
            PseudoProdArgs {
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
            },
        )
    }

    /// Audit Matrix (`run_pipeline`) vs chronological Pseudo-Prod (`run_pseudo_prod(matching="bar")`) parity (`AF-102`).
    #[pyo3(signature = (pipeline, *, fit_window=None, window=None, initial_cash=100_000.0, lot_rounding=None, sell_before_buy=true, refit_mode="anchored_cadence", execution=None, max_threads=None))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
            AuditParityArgs {
                pipeline,
                fit_window,
                window,
                initial_cash,
                lot_rounding,
                sell_before_buy,
                refit_mode,
                execution,
                max_threads,
            },
        )
    }

    // Cross-Session Asset-Scoped 3-Ledger Trial Governance (AF-062)

    /// Configure or clear the cross-session asset-scoped 3-ledger TrialLedger (`AF-062`, `AF-099`).
    ///
    /// Pass a `TrialLedgerConfig(store_dir, mode="off"|"readonly"|"record", ...)` or `None` to disable.
    fn configure_trial_ledger(&self, config: Option<PyTrialLedgerConfig>) -> PyResult<()> {
        lifecycle::configure_trial_ledger_lab(self, config)
    }

    /// Bind a declarative, asset-agnostic FactorWarehouse onto this ``AlfarsLab`` (`AF-107`).
    ///
    /// Accepts either a :class:`FactorWarehouseConfig`, a ``store_dir`` path (str / PathLike)
    /// with keyword overrides, or ``None`` to unbind. When ``store_dir`` is omitted on
    /// ``FactorWarehouseConfig(store_dir=None, ...)``, resolves ``ALFARS_WAREHOUSE_DIR``.
    #[pyo3(signature = (config=None, *, asset_class=None, is_val_max_date=None, fdr_method=None, fdr_alpha=None, minimum_effect=None, desired_power=None, min_monotonicity=None, min_coverage=None, min_finite_ratio=None, require_truncation_audit=None, actor=None, family=None, groups=None, ic_horizon=None, ic_horizons=None, execution=None))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
        lifecycle::configure_factor_warehouse_lab(
            self,
            ConfigureFactorWarehouseArgs {
                config,
                asset_class,
                is_val_max_date,
                fdr_method,
                fdr_alpha,
                minimum_effect,
                desired_power,
                min_monotonicity,
                min_coverage,
                min_finite_ratio,
                require_truncation_audit,
                actor,
                family,
                groups,
                ic_horizon,
                ic_horizons,
                execution,
            },
        )
    }

    #[getter]
    fn factor_warehouse_config(&self) -> PyResult<Option<PyFactorWarehouseConfig>> {
        lifecycle::factor_warehouse_config_lab(self)
    }
    #[getter]
    fn trial_ledger_mode(&self) -> PyResult<&'static str> {
        lifecycle::trial_ledger_mode_lab(self)
    }

    /// Record a factor screening trial idempotently into the asset-scoped Train Factor Ledger.
    #[pyo3(signature = (*, scope_window, label_spec, expr_hash, factor_name, mean_ic, hac_t, p_value, dataset_fingerprint=None))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
        lifecycle::record_factor_trial_lab(
            self,
            RecordFactorTrialArgs {
                scope_window,
                label_spec,
                expr_hash,
                factor_name,
                mean_ic,
                hac_t,
                p_value,
                dataset_fingerprint,
            },
        )
    }

    /// Query the Train Factor Ledger and return a typed, dict-compatible `FactorLedgerReport` (`to_polars()` / `to_pandas()`).
    #[pyo3(signature = (*, scope_window=None))]
    fn query_factor_ledger<'py>(
        &self,
        py: Python<'py>,
        scope_window: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyFactorLedgerReport>> {
        lifecycle::query_factor_ledger_lab(self, py, scope_window)
    }

    /// Record a strategy trial idempotently into the asset-scoped Val Strategy Ledger.
    #[pyo3(signature = (*, scope_window, pipeline_fingerprint, exec_fingerprint, strategy_name, sharpe_ann, daily_dates, daily_returns, skewness=0.0, excess_kurtosis=0.0, dataset_fingerprint=None))]
    #[allow(clippy::too_many_arguments, reason = "PyO3 keyword method")]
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
        lifecycle::record_strategy_trial_lab(
            self,
            RecordStrategyTrialArgs {
                scope_window,
                pipeline_fingerprint,
                exec_fingerprint,
                strategy_name,
                sharpe_ann,
                daily_dates,
                daily_returns,
                skewness,
                excess_kurtosis,
                dataset_fingerprint,
            },
        )
    }

    /// Query the Val Strategy Ledger and return a typed, dict-compatible `StrategyLedgerReport` (`to_polars()` / `to_pandas()`).
    #[pyo3(signature = (*, scope_window=None))]
    fn query_strategy_ledger<'py>(
        &self,
        py: Python<'py>,
        scope_window: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyStrategyLedgerReport>> {
        lifecycle::query_strategy_ledger_lab(self, py, scope_window)
    }

    /// Append a Test-split unseal audit record into the append-only Test Unseal Ledger.
    #[pyo3(signature = (*, scope_window, strategy_fingerprint, pre_registered_gate_meta=""))]
    fn record_test_unseal(
        &self,
        scope_window: &Bound<'_, PyAny>,
        strategy_fingerprint: String,
        pre_registered_gate_meta: &str,
    ) -> PyResult<usize> {
        lifecycle::record_test_unseal_lab(
            self,
            scope_window,
            strategy_fingerprint,
            pre_registered_gate_meta,
        )
    }

    /// Query append-only Test-split unseal audit records for the configured asset class.
    fn query_test_unseals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        lifecycle::query_test_unseals_lab(self, py)
    }
    fn __repr__(&self) -> String {
        lifecycle::format_lab_repr(self)
    }
}
