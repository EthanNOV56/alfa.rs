use ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDate, PyDict};

use alfars_core::time::{Duration, TradingDate};
use alfars_lab::FactorValueRecord;
use alfars_lab::legacy::task_graph::{ErrorClass, RetryPolicy, records};

use super::data_env::sync_window_date;
use super::tasks::{PyRetryPolicy, PyTaskSpec};

use super::conversions::*;

// ---------------------------------------------------------------------------
// cr-058: FactorRunConfig / MatrixScreenConfig / MatrixScreenReport
// ---------------------------------------------------------------------------

/// Declarative single-factor task-graph evaluation configuration (`FactorRun`).
#[pyclass(name = "FactorRunConfig", from_py_object)]
#[derive(Clone)]
pub struct PyFactorRunConfig {
    pub(super) factor_id: String,
    pub(super) expression: String,
    pub(super) market: String,
    pub(super) direction: String,
    /// cr-066: named PIT universe reference (lab.universes key). None =
    /// declared-supply axis + session set_universe filter (the pre-cr-066
    /// behavior, zero regression).
    pub(super) universe: Option<String>,
}

#[pymethods]
impl PyFactorRunConfig {
    /// cr-058 v6/v9 declarative FactorRun config: the data reference is
    /// RETIRED — dataset/window/columns derive from lab state (TOML routes,
    /// `set_data_range`) and the expression's field dependencies. `to_spec`
    /// emits the four-tuple with an EMPTY data_refs slot; `lab.submit`
    /// injects the pool-ref JSON (fail-closed on missing state, N-16).
    /// `direction` = factor value instance property ("long" default |
    /// "reverse" wraps the expression in `neg(...)`; v9 ruling 11).
    /// `universe` (cr-066) = named universe for per-run injection: panel
    /// axis = the universe's window member union, per-day participation
    /// mask, mask fingerprint into the record; the session set_universe
    /// filter is overridden for this run (never intersected).
    #[new]
    #[pyo3(signature = (factor_id, expression, market, direction="long", universe=None))]
    fn new(
        factor_id: String,
        expression: String,
        market: String,
        direction: &str,
        universe: Option<&str>,
    ) -> PyResult<Self> {
        if factor_id.trim().is_empty() {
            return Err(PyValueError::new_err("factor_id must be non-empty"));
        }
        if expression.trim().is_empty() {
            return Err(PyValueError::new_err("expression must be non-empty"));
        }
        if market != "CN" {
            return Err(PyValueError::new_err(
                "market must be exactly \"CN\"; aliases such as \"A\" are not accepted",
            ));
        }
        if direction != "long" && direction != "reverse" {
            return Err(PyValueError::new_err(
                "direction must be \"long\"|\"reverse\"",
            ));
        }
        let universe = match universe {
            None => None,
            Some(name) => {
                let trimmed = name.trim();
                if trimmed.is_empty() {
                    return Err(PyValueError::new_err(
                        "universe must be a non-empty name when given (None = declared supply)",
                    ));
                }
                Some(trimmed.to_string())
            }
        };
        Ok(Self {
            factor_id,
            expression,
            market,
            direction: direction.to_string(),
            universe,
        })
    }

    fn to_spec(&self) -> PyResult<PyTaskSpec> {
        // cr-066: the envelope carries the per-run universe reference when
        // given — the station-side FactorDataRefs struct knows the field
        // (deny_unknown_fields makes the contract structural, not implicit).
        let mut envelope = serde_json::Map::new();
        envelope.insert("direction".into(), serde_json::json!(self.direction));
        if let Some(universe) = &self.universe {
            envelope.insert("universe".into(), serde_json::json!(universe));
        }
        PyTaskSpec::new(
            "factor-run-1".into(),
            "FactorRun".into(),
            vec![
                self.factor_id.clone(),
                self.expression.clone(),
                self.market.clone(),
                // cr-058 v6/v9: direction-only envelope — `lab.submit`
                // injects the pool-ref JSON (dataset = routes["1d"],
                // window = data_range, columns = expr.inputs()) into this
                // slot, keeping the direction field (v9 ruling 11).
                serde_json::Value::Object(envelope).to_string(),
            ],
            vec!["factor-value".into()],
            PyRetryPolicy {
                inner: RetryPolicy {
                    error_class: ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: Duration::from_micros(0),
                },
            },
            vec![],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorRunConfig(factor_id={:?}, market={:?}, direction={:?}, universe={:?})",
            self.factor_id, self.market, self.direction, self.universe
        )
    }
}

/// Strict CPU T2 single-factor backtest configuration.
#[pyclass(name = "FactorBacktestConfig", from_py_object)]
#[derive(Clone)]
pub struct PyFactorBacktestConfig {
    pub(super) spec: records::FactorBacktestSpec,
}

pub(super) fn factor_range_from_strings(
    value: &(String, String),
) -> PyResult<records::FactorDateRange> {
    let start = sync_window_date(&value.0)?;
    let end = sync_window_date(&value.1)?;
    if start > end {
        return Err(PyValueError::new_err(
            "factor evaluation range start must be <= end",
        ));
    }
    Ok(records::FactorDateRange {
        start: TradingDate::from_days(start.days() as u64),
        end: TradingDate::from_days(end.days() as u64),
    })
}

#[pymethods]
impl PyFactorBacktestConfig {
    #[new]
    #[pyo3(signature = (
        factor_run,
        bins,
        booksize,
        capacity_booksize,
        folds,
        final_holdout,
        max_task_allocation_bytes,
        participation_cap=0.05
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor exposes the full strict FactorBacktestConfig parameter set"
    )]
    fn new(
        factor_run: PyFactorRunConfig,
        bins: usize,
        booksize: f64,
        capacity_booksize: f64,
        folds: Vec<((String, String), (String, String))>,
        final_holdout: (String, String),
        max_task_allocation_bytes: u64,
        participation_cap: f64,
    ) -> PyResult<Self> {
        if bins < 2
            || !booksize.is_finite()
            || booksize <= 0.0
            || !capacity_booksize.is_finite()
            || capacity_booksize <= 0.0
            || !participation_cap.is_finite()
            || participation_cap <= 0.0
            || max_task_allocation_bytes == 0
            || folds.is_empty()
        {
            return Err(PyValueError::new_err(
                "strict factor backtest requires bins>=2, positive finite booksize/capacity/participation cap, positive max bytes, and at least one fold",
            ));
        }
        let evaluation_plan = records::ChronologicalEvaluationPlan {
            folds: folds
                .iter()
                .map(|(train, validation)| {
                    Ok(records::ChronologicalFold {
                        train: factor_range_from_strings(train)?,
                        validation: factor_range_from_strings(validation)?,
                    })
                })
                .collect::<PyResult<Vec<_>>>()?,
            final_holdout: factor_range_from_strings(&final_holdout)?,
        };
        let direction = match factor_run.direction.as_str() {
            "long" => alfars_contracts::domain_ids::expr::FactorDirection::Long,
            "reverse" => alfars_contracts::domain_ids::expr::FactorDirection::Reverse,
            _ => unreachable!("FactorRunConfig validates direction"),
        };
        let operator_registry = alfars_expr::OperatorRegistry::platform();
        let expression =
            alfars_expr::parse_checked_program(&factor_run.expression, &operator_registry)
                .map_err(|error| {
                    PyValueError::new_err(format!("factor expression is invalid: {error:?}"))
                })?;
        let spec = records::FactorBacktestSpec {
            schema_version: "factor-backtest-spec.v1".into(),
            share_exchange: None,
            expected_factor_id: factor_run.factor_id.clone(),
            expected_base_factor_key: expression.key().0.clone(),
            expected_market: factor_run.market.clone(),
            expected_direction: direction,
            bins,
            engine: records::FactorBacktestEngine::CpuSerialT2,
            exposure: alfars_executor::legacy::serial_matrix::SerialExposureDecl::SignedFactor {
                caliber: alfars_executor::legacy::serial_matrix::FixedBooksizeAdditive { booksize },
                participation_caliber:
                    alfars_executor::legacy::serial_matrix::ParticipationCaliber::ResearchAdjustedNotionalOverRawCnyAmount,
            },
            lag: alfars_executor::legacy::serial_matrix::FactorLag::OneSession,
            order_execution_model: alfars_executor::legacy::serial_matrix::OrderExecutionModel {
                benchmark: alfars_executor::legacy::serial_matrix::ExecutionBenchmark::CanonicalDailyVwap,
                sizing: alfars_executor::legacy::serial_matrix::SizingPolicy::ContinuousSizing,
            },
            trading_constraints: alfars_executor::legacy::serial_matrix::TradingConstraints::strict_factor(),
            schedule: alfars_executor::RebalanceSchedule::Daily,
            formation_policy:
                alfars_expr::legacy::qcut::FactorFormationPolicy::LeadingUnavailablePrefixThenFail,
            price_coordinate:
                records::FactorResearchPriceCoordinate::BackwardAdjustedFirstValid,
            cost_profile: alfars_executor::FactorCostProfile::AlphaBaseline,
            capacity_booksize,
            participation_cap,
            max_task_allocation_bytes,
            evaluation_plan,
        };
        spec.validate().map_err(|error| {
            PyValueError::new_err(format!("factor backtest config invalid: {error:?}"))
        })?;
        Ok(Self { spec })
    }

    fn to_spec(&self) -> PyResult<PyTaskSpec> {
        let json = serde_json::to_string(&self.spec).map_err(|error| {
            PyRuntimeError::new_err(format!("factor backtest spec encode failed: {error}"))
        })?;
        PyTaskSpec::new(
            "factor-backtest-1".into(),
            "FactorBacktestRun".into(),
            vec![json],
            vec!["factor-backtest-report".into()],
            PyRetryPolicy {
                inner: RetryPolicy {
                    error_class: ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: Duration::from_micros(0),
                },
            },
            vec!["factor-run-1".into()],
        )
    }

    #[getter]
    fn task_id(&self) -> String {
        "factor-backtest-1".into()
    }

    #[getter]
    fn requested_engine(&self) -> String {
        "CpuSerialT2".into()
    }
    #[getter]
    fn resolved_engine(&self) -> String {
        "CpuSerialT2".into()
    }
    #[getter]
    fn execution_benchmark(&self) -> String {
        "CanonicalDailyVwap".into()
    }
    #[getter]
    fn sizing_policy(&self) -> String {
        "ContinuousSizing".into()
    }
    #[getter]
    fn rebalance_schedule(&self) -> String {
        "Daily".into()
    }
    #[getter]
    fn exposure_caliber(&self) -> String {
        "SignedFactor(+1,-1)".into()
    }
    #[getter]
    fn lag(&self) -> String {
        "OneSession".into()
    }
    #[getter]
    fn formation_policy(&self) -> String {
        "leading_unavailable_prefix_then_fail_v1".into()
    }
    #[getter]
    fn price_coordinate(&self) -> String {
        "BackwardAdjustedFirstValid".into()
    }
    #[getter]
    fn participation_caliber(&self) -> String {
        "ResearchAdjustedNotionalOverRawCnyAmount".into()
    }
    #[getter]
    fn blocking_policy(&self) -> String {
        "PinAndRedistribute".into()
    }
    #[getter]
    fn delisting_policy(&self) -> String {
        "FailClosedLivePosition".into()
    }
    #[getter]
    fn booksize(&self) -> f64 {
        let alfars_executor::legacy::serial_matrix::SerialExposureDecl::SignedFactor {
            caliber,
            ..
        } = self.spec.exposure;
        caliber.booksize
    }
    #[getter]
    fn capacity_booksize(&self) -> f64 {
        self.spec.capacity_booksize
    }
    #[getter]
    fn max_task_allocation_bytes(&self) -> u64 {
        self.spec.max_task_allocation_bytes
    }
    #[getter]
    fn participation_cap(&self) -> f64 {
        self.spec.participation_cap
    }
    #[getter]
    fn return_caliber(&self) -> String {
        "FixedBooksizeAdditive".into()
    }

    #[getter]
    fn cost_profile(&self) -> String {
        "AlphaBaseline".into()
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorBacktestConfig(factor_id={:?}, bins={}, booksize={}, n_folds={})",
            self.spec.expected_factor_id,
            self.spec.bins,
            self.booksize(),
            self.spec.evaluation_plan.folds.len(),
        )
    }
}

/// Declarative factor-screen backtest configuration for layered quantile and long-short T1 screening.
#[pyclass(name = "FactorScreenConfig", from_py_object)]
#[derive(Clone)]
pub struct PyFactorScreenConfig {
    pub(super) factor: FactorValueRecord,
    pub(super) bins: usize,
    pub(super) nav_mode: String,
    pub(super) capital: f64,
    pub(super) buy_fee: f64,
    pub(super) sell_fee: f64,
    pub(super) buy_slippage: f64,
    pub(super) sell_slippage: f64,
    pub(super) participation_cap: f64,
}

#[pymethods]
impl PyFactorScreenConfig {
    /// Declarative factor-screen config (`Factor`, `bins`, `nav_mode`, `capital`, bilateral
    /// cost rates, and `participation_cap`). Construction validates non-empty factor axes,
    /// valid dataset provenance, `bins >= 2`, `nav_mode in {"Compound", "Additive"}`,
    /// finite positive `capital` and `participation_cap`, and finite non-negative cost rates;
    /// per-date cross-section bucketing checks (empty/single-layer cross-sections) run during
    /// screen execution.
    #[new]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor exposes the full declarative FactorScreenConfig input set"
    )]
    #[pyo3(signature = (factor, bins, nav_mode, capital, buy_fee=0.0005, sell_fee=0.0015, buy_slippage=0.001, sell_slippage=0.001, participation_cap=0.05))]
    fn new(
        factor: PyFactor,
        bins: usize,
        nav_mode: String,
        capital: f64,
        buy_fee: f64,
        sell_fee: f64,
        buy_slippage: f64,
        sell_slippage: f64,
        participation_cap: f64,
    ) -> PyResult<Self> {
        let panel = factor.inner.panel();
        let factor_core = panel.clone().try_into_core().map_err(|error| {
            PyValueError::new_err(format!("factor canonical panel is invalid: {error}"))
        })?;
        let (_, rows, instruments) = factor_core.shape();
        if rows == 0 || instruments == 0 {
            return Err(PyValueError::new_err(
                "factor must carry non-empty rows/instruments",
            ));
        }
        let datasets = factor.inner.datasets();
        if datasets.is_empty() || datasets.iter().any(|dataset| dataset.trim().is_empty()) {
            return Err(PyValueError::new_err(
                "factor carries no valid dataset provenance — rerun FactorRun",
            ));
        }
        if bins < 2 {
            return Err(PyValueError::new_err("bins must be >= 2"));
        }
        if nav_mode != "Compound" && nav_mode != "Additive" {
            return Err(PyValueError::new_err(
                "nav_mode must be \"Compound\"|\"Additive\"",
            ));
        }
        if !capital.is_finite() || capital <= 0.0 {
            return Err(PyValueError::new_err("capital must be > 0"));
        }
        for (name, v) in [
            ("buy_fee", buy_fee),
            ("sell_fee", sell_fee),
            ("buy_slippage", buy_slippage),
            ("sell_slippage", sell_slippage),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "{name} must be finite non-negative (got {v})"
                )));
            }
        }
        if !participation_cap.is_finite() || participation_cap <= 0.0 {
            return Err(PyValueError::new_err(
                "participation_cap must be finite positive",
            ));
        }
        Ok(Self {
            factor: factor.inner,
            bins,
            nav_mode,
            capital,
            buy_fee,
            sell_fee,
            buy_slippage,
            sell_slippage,
            participation_cap,
        })
    }

    fn to_spec(&self) -> PyResult<PyTaskSpec> {
        let weights_json = serde_json::json!({
            "schema_version": "matrix-weights.v1",
            "factor": &self.factor,
            "bins": self.bins,
        })
        .to_string();
        // The scheduler resolves market authority from the startup-validated
        // MarketInputBinding table. Factor datasets are provenance only.
        let market_refs = serde_json::json!({
            "market": { "schema_version": "market-input-bindings.v1" }
        })
        .to_string();
        let cost_json = serde_json::json!({
            "buy_fee": self.buy_fee,
            "sell_fee": self.sell_fee,
            "buy_slippage": self.buy_slippage,
            "sell_slippage": self.sell_slippage,
        })
        .to_string();
        PyTaskSpec::new(
            "factor-screen-1".into(),
            "MatrixScreenRun".into(),
            vec![
                weights_json,
                market_refs,
                cost_json,
                self.nav_mode.clone(),
                self.capital.to_string(),
                self.participation_cap.to_string(),
            ],
            vec!["matrix-screen-report".into()],
            PyRetryPolicy {
                inner: RetryPolicy {
                    error_class: ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: Duration::from_micros(0),
                },
            },
            vec![],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorScreenConfig(bins={}, nav_mode={:?}, capital={}, participation_cap={})",
            self.bins, self.nav_mode, self.capital, self.participation_cap,
        )
    }
}

/// Completed layered quantile and long-short T1 factor-screen report.
#[pyclass(name = "FactorScreenReport", from_py_object)]
#[derive(Clone)]
pub struct PyFactorScreenReport {
    pub inner: records::MatrixScreenRecord,
}

/// Completed strict CPU T2 single-factor backtest report with audit provenance.
#[pyclass(name = "FactorBacktestReport", from_py_object)]
#[derive(Clone)]
pub struct PyFactorBacktestReport {
    pub inner: records::FactorBacktestRecord,
}

#[pymethods]
impl PyFactorBacktestReport {
    #[getter]
    fn format_version(&self) -> u16 {
        self.inner.format_version
    }

    #[getter]
    fn semantics_version(&self) -> String {
        self.inner.semantics_version.clone()
    }

    #[getter]
    fn factor_id(&self) -> String {
        self.inner.factor_id.clone()
    }

    #[getter]
    fn dates(&self) -> Vec<String> {
        self.inner.dates.iter().map(fmt_trading_day).collect()
    }

    #[getter]
    fn instruments(&self) -> Vec<u64> {
        self.inner
            .instruments
            .iter()
            .map(|instrument| instrument.as_u64())
            .collect()
    }

    #[getter]
    fn factor_key(&self) -> String {
        self.inner.factor_key.clone()
    }

    #[getter]
    fn factor_instance(&self) -> String {
        self.inner.factor_instance.clone()
    }

    #[getter]
    fn expression(&self) -> String {
        self.inner.expression.clone()
    }

    #[getter]
    fn direction(&self) -> String {
        format!("{:?}", self.inner.direction)
    }

    #[getter]
    fn market(&self) -> String {
        self.inner.market.clone()
    }

    #[getter]
    fn universe(&self) -> String {
        self.inner.universe.clone()
    }

    #[getter]
    fn factor_version_seq(&self) -> usize {
        self.inner.factor_version_seq
    }

    #[getter]
    fn mask_fingerprint(&self) -> Option<String> {
        self.inner.mask_fingerprint.clone()
    }

    #[getter]
    fn cutoff_fingerprint(&self) -> String {
        self.inner.cutoff_fingerprint.clone()
    }

    #[getter]
    fn generation(&self) -> u64 {
        self.inner.generation
    }

    #[getter]
    fn code_git_hash(&self) -> String {
        self.inner.code_git_hash.clone()
    }

    #[getter]
    fn returns(&self) -> Vec<f64> {
        self.inner.result.returns.clone()
    }

    #[getter]
    fn normalized_wealth(&self) -> Vec<f64> {
        self.inner.result.normalized_wealth.clone()
    }

    #[getter]
    fn executed_turnover(&self) -> Vec<f64> {
        self.inner.result.executed_turnover.clone()
    }

    #[getter]
    fn return_caliber(&self) -> String {
        "FixedBooksizeAdditive".into()
    }

    #[getter]
    fn booksize(&self) -> f64 {
        self.inner.return_caliber.booksize
    }

    #[getter]
    fn participation_cap(&self) -> f64 {
        self.inner.config.participation_cap
    }

    #[getter]
    fn cost_profile(&self) -> String {
        "AlphaBaseline".into()
    }

    #[getter]
    fn buy_fee(&self) -> f64 {
        self.inner.config.cost_profile.resolve().buy_fee
    }

    #[getter]
    fn sell_fee(&self) -> f64 {
        self.inner.config.cost_profile.resolve().sell_fee
    }

    #[getter]
    fn buy_slippage(&self) -> f64 {
        self.inner.config.cost_profile.resolve().buy_slippage
    }

    #[getter]
    fn sell_slippage(&self) -> f64 {
        self.inner.config.cost_profile.resolve().sell_slippage
    }

    #[getter]
    fn deterministic_fingerprint(&self) -> String {
        self.inner.deterministic_fingerprint.clone()
    }

    #[getter]
    fn lag_sessions(&self) -> u8 {
        1
    }

    #[getter]
    fn long_short_weight_fingerprint(&self) -> String {
        self.inner.long_short_weights.payload_fingerprint.clone()
    }

    #[getter]
    fn factor_input_version(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py(py, &self.inner.factor_input_version)
    }

    #[getter]
    fn config(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py(py, &self.inner.config)
    }

    #[getter]
    fn qcut_labels(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py(py, &self.inner.qcut_labels)
    }

    #[getter]
    fn signed_weights(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py(py, &self.inner.long_short_weights)
    }

    #[getter]
    fn state(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py(py, &self.inner.state)
    }

    #[getter]
    fn result(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py(py, &self.inner.result)
    }

    #[getter]
    fn evaluation(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py(py, &self.inner.evaluation)
    }

    #[getter]
    fn resource_plan(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py(py, &self.inner.resource_plan)
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.encode().map_err(|error| {
            PyRuntimeError::new_err(format!("factor backtest report encode failed: {error:?}"))
        })
    }

    fn __repr__(&self) -> String {
        let fp = &self.inner.deterministic_fingerprint;
        let short_fp = &fp[..fp.len().min(12)];
        format!(
            "FactorBacktestReport(factor_id={:?}, n_dates={}, n_instruments={}, fingerprint='{short_fp}')",
            self.inner.factor_id,
            self.inner.dates.len(),
            self.inner.instruments.len(),
        )
    }
}

#[pymethods]
impl PyFactorScreenReport {
    #[getter]
    fn long_short_weight_fingerprint(&self) -> String {
        self.inner.long_short_weight_fingerprint.clone()
    }

    /// Per-layer results, ordered by ascending bin.
    #[getter]
    fn layers(&self) -> Vec<PyLayerReport> {
        self.inner
            .layers
            .iter()
            .map(|l| PyLayerReport {
                bin: l.bin,
                nav: l
                    .nav
                    .iter()
                    .map(|(d, v)| (fmt_trading_day(d), *v))
                    .collect(),
                returns: l.returns.clone(),
                report: PyBacktestReport {
                    inner: alfars_executor::BacktestReport {
                        dates: l
                            .report
                            .dates
                            .iter()
                            .map(|d| TradingDate::from_days(*d))
                            .collect(),
                        annualized_return: l.report.annualized_return,
                        sharpe_ratio: l.report.sharpe_ratio,
                        max_drawdown: l.report.max_drawdown,
                        turnover: l.report.turnover,
                        weight_turnover: l.report.weight_turnover,
                        win_rate: l.report.win_rate,
                        calmar_ratio: l.report.calmar_ratio,
                        periods_per_year: l.report.periods_per_year,
                    },
                },
            })
            .collect()
    }
    /// Required long-short family.
    #[getter]
    fn long_short(&self) -> PyLongShortReport {
        let ls = &self.inner.long_short;
        PyLongShortReport {
            nav: ls
                .nav
                .iter()
                .map(|(d, v)| (fmt_trading_day(d), *v))
                .collect(),
            returns: ls.returns.clone(),
            report: PyBacktestReport {
                inner: alfars_executor::BacktestReport {
                    dates: ls
                        .report
                        .dates
                        .iter()
                        .map(|d| TradingDate::from_days(*d))
                        .collect(),
                    annualized_return: ls.report.annualized_return,
                    sharpe_ratio: ls.report.sharpe_ratio,
                    max_drawdown: ls.report.max_drawdown,
                    turnover: ls.report.turnover,
                    weight_turnover: ls.report.weight_turnover,
                    win_rate: ls.report.win_rate,
                    calmar_ratio: ls.report.calmar_ratio,
                    periods_per_year: ls.report.periods_per_year,
                },
            },
            spread: ls.spread,
            long_leg: PyLegReport {
                nav: ls
                    .long_leg
                    .nav
                    .iter()
                    .map(|(d, v)| (fmt_trading_day(d), *v))
                    .collect(),
                returns: ls.long_leg.returns.clone(),
                report: PyBacktestReport {
                    inner: alfars_executor::BacktestReport {
                        dates: ls
                            .long_leg
                            .report
                            .dates
                            .iter()
                            .map(|d| TradingDate::from_days(*d))
                            .collect(),
                        annualized_return: ls.long_leg.report.annualized_return,
                        sharpe_ratio: ls.long_leg.report.sharpe_ratio,
                        max_drawdown: ls.long_leg.report.max_drawdown,
                        turnover: ls.long_leg.report.turnover,
                        weight_turnover: ls.long_leg.report.weight_turnover,
                        win_rate: ls.long_leg.report.win_rate,
                        calmar_ratio: ls.long_leg.report.calmar_ratio,
                        periods_per_year: ls.long_leg.report.periods_per_year,
                    },
                },
            },
            short_leg: PyLegReport {
                nav: ls
                    .short_leg
                    .nav
                    .iter()
                    .map(|(d, v)| (fmt_trading_day(d), *v))
                    .collect(),
                returns: ls.short_leg.returns.clone(),
                report: PyBacktestReport {
                    inner: alfars_executor::BacktestReport {
                        dates: ls
                            .short_leg
                            .report
                            .dates
                            .iter()
                            .map(|d| TradingDate::from_days(*d))
                            .collect(),
                        annualized_return: ls.short_leg.report.annualized_return,
                        sharpe_ratio: ls.short_leg.report.sharpe_ratio,
                        max_drawdown: ls.short_leg.report.max_drawdown,
                        turnover: ls.short_leg.report.turnover,
                        weight_turnover: ls.short_leg.report.weight_turnover,
                        win_rate: ls.short_leg.report.win_rate,
                        calmar_ratio: ls.short_leg.report.calmar_ratio,
                        periods_per_year: ls.short_leg.report.periods_per_year,
                    },
                },
            },
            direction: ls.direction.clone(),
        }
    }
    /// cr-058 v6: readable date axis (YYYY-MM-DD).
    #[getter]
    fn dates(&self) -> Vec<String> {
        self.inner
            .long_short
            .nav
            .iter()
            .map(|(d, _)| fmt_trading_day(d))
            .collect()
    }
    /// cr-058 v6: instrument axis as symbol codes (resolved through the
    /// data-layer symbol→id registry).
    #[getter]
    fn instruments(&self) -> Vec<String> {
        self.inner.instruments.clone()
    }
    #[getter]
    fn diagnostics(&self) -> Option<Vec<(String, f64)>> {
        self.inner.diagnostics.as_ref().map(|d| {
            d.violations
                .iter()
                .map(|h| (format!("{}@t{}", h.matrix, h.t), h.participation))
                .collect()
        })
    }
    #[getter]
    fn deterministic_fingerprint(&self) -> String {
        self.inner.deterministic_fingerprint.clone()
    }
    #[getter]
    fn nav_mode(&self) -> String {
        self.inner.nav_mode.clone()
    }
    #[getter]
    fn buy_fee(&self) -> f64 {
        self.inner.buy_fee
    }
    #[getter]
    fn sell_fee(&self) -> f64 {
        self.inner.sell_fee
    }
    #[getter]
    fn buy_slippage(&self) -> f64 {
        self.inner.buy_slippage
    }
    #[getter]
    fn sell_slippage(&self) -> f64 {
        self.inner.sell_slippage
    }
    #[getter]
    fn participation_cap(&self) -> f64 {
        self.inner.participation_cap
    }
    #[getter]
    fn at(&self) -> u64 {
        self.inner.at
    }
    fn __repr__(&self) -> String {
        let fp = &self.inner.deterministic_fingerprint;
        let short_fp = &fp[..fp.len().min(12)];
        format!(
            "FactorScreenReport(n_layers={}, n_dates={}, nav_mode={:?}, fingerprint='{short_fp}')",
            self.inner.layers.len(),
            self.inner.long_short.nav.len(),
            self.inner.nav_mode,
        )
    }
}

/// Evaluated point-in-time factor panel carrying causal values, provenance, and canonical symbol axes.
#[pyclass(name = "Factor", from_py_object)]
#[derive(Clone)]
pub struct PyFactor {
    pub inner: FactorValueRecord,
    pub symbols: Option<Vec<String>>,
}

#[pymethods]
impl PyFactor {
    #[getter]
    fn id(&self) -> u64 {
        self.inner.id()
    }
    #[getter]
    fn market(&self) -> String {
        self.inner.market().to_string()
    }
    /// CR-201: the input panel frequency label this factor value was computed
    /// on ("1d" | "1q"). Q1 records carry "1q"; daily records stay "1d".
    #[getter]
    fn frequency_code(&self) -> String {
        self.inner.frequency_code().to_string()
    }
    /// cr-066: the per-day participation mask fingerprint (None = the run
    /// carried no mask); participates in the deterministic fingerprint.
    #[getter]
    fn mask_fingerprint(&self) -> Option<String> {
        self.inner.mask_fingerprint()
    }
    #[getter]
    fn dates(&self) -> Vec<u64> {
        self.inner.dates().iter().map(|date| date.days()).collect()
    }
    /// ISO `"YYYY-MM-DD"` strings corresponding to `self.dates`.
    #[getter]
    fn date_strs(&self) -> Vec<String> {
        self.inner.dates().iter().map(fmt_trading_day).collect()
    }
    /// Deprecated compatibility alias; dates are the sole row axis.
    #[getter]
    fn rows(&self) -> Vec<u64> {
        self.dates()
    }
    #[getter]
    fn instruments(&self) -> Vec<u64> {
        let raw: Vec<u64> = self
            .inner
            .instruments()
            .iter()
            .map(|instrument| instrument.as_u64())
            .collect();
        match self.canonical_col_order() {
            None => raw,
            Some(order) => order
                .into_iter()
                .filter_map(|i| raw.get(i).copied())
                .collect(),
        }
    }
    /// Resolved canonical instrument codes in deterministic lexicographical order (AF-057),
    /// matching `lab.panel()['codes']` and `self.values` columns.
    #[getter]
    fn symbols(&self) -> PyResult<Vec<String>> {
        let syms = self.symbols.as_ref().ok_or_else(|| {
            PyValueError::new_err(
                "Factor.symbols unavailable on detached artifact; call lab.resolve_symbols(factor.instruments)",
            )
        })?;
        match self.canonical_col_order() {
            None => Ok(syms.clone()),
            Some(order) => Ok(order
                .into_iter()
                .filter_map(|i| syms.get(i).cloned())
                .collect()),
        }
    }
    /// Ergonomic alias for `self.symbols` matching `lab.panel()['codes']` (AF-057).
    #[getter]
    fn codes(&self) -> PyResult<Vec<String>> {
        self.symbols()
    }
    /// Convert this `Factor` into a wide `polars.DataFrame` with a `"date"` column
    /// (ISO `"YYYY-MM-DD"` strings) and one `Float64` column per instrument symbol.
    ///
    /// - `align="lagged"` (default): `values[i]` is the actionable signal for `dates[i]`
    ///   (computed from data through `dates[i - lag_sessions]`).
    /// - `align="raw"`: shifts rows up by `lag_sessions` so row `i` aligns to the
    ///   evaluation date `dates[i]` (trailing `lag_sessions` rows become NaN; for
    ///   complete unlagged parity including the final date, use `lab.factor.eval_raw`).
    #[pyo3(signature = (*, symbols=None, align="lagged"))]
    pub(super) fn to_polars(
        &self,
        py: Python<'_>,
        symbols: Option<Vec<String>>,
        align: &str,
    ) -> PyResult<Py<PyAny>> {
        let (date_strs, col_names, shifted_values) = self.aligned_matrix(symbols, align)?;
        let n_dates = date_strs.len();
        let n_cols = col_names.len();
        let pl = py.import("polars")?;
        let data = PyDict::new(py);
        data.set_item("date", date_strs)?;
        for (c, sym) in col_names.into_iter().enumerate() {
            let mut col_vec = Vec::with_capacity(n_dates);
            for r in 0..n_dates {
                col_vec.push(
                    shifted_values
                        .get(r * n_cols + c)
                        .copied()
                        .unwrap_or(f64::NAN),
                );
            }
            data.set_item(sym, col_vec)?;
        }
        let df = pl.call_method1("DataFrame", (data,))?;
        Ok(df.unbind())
    }
    /// Convert this `Factor` into a `pandas.DataFrame` indexed by ISO `"YYYY-MM-DD"`
    /// date strings with instrument symbols as columns.
    ///
    /// Pass `align="raw"` to un-shift by `lag_sessions` for evaluation-date inspection.
    #[pyo3(signature = (*, symbols=None, align="lagged"))]
    pub(super) fn to_pandas(
        &self,
        py: Python<'_>,
        symbols: Option<Vec<String>>,
        align: &str,
    ) -> PyResult<Py<PyAny>> {
        let (date_strs, col_names, shifted_values) = self.aligned_matrix(symbols, align)?;
        let n_dates = date_strs.len();
        let n_cols = col_names.len();
        let matrix =
            Array2::from_shape_vec((n_dates, n_cols), shifted_values).map_err(|error| {
                PyRuntimeError::new_err(format!("factor value panel shape is invalid: {error}"))
            })?;
        let pd = py.import("pandas")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("index", date_strs)?;
        kwargs.set_item("columns", col_names)?;
        let df = pd.call_method("DataFrame", (matrix.into_pyarray(py),), Some(&kwargs))?;
        Ok(df.unbind())
    }
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let dates = self.inner.dates().len();
        let instruments = self.inner.instruments().len();
        let raw_values: Vec<f64> = self
            .inner
            .values()
            .iter()
            .map(|value| value.unwrap_or(f64::NAN))
            .collect();
        let values = match self.canonical_col_order() {
            None => raw_values,
            Some(order) => {
                let mut permuted = vec![f64::NAN; dates * instruments];
                for r in 0..dates {
                    let off = r * instruments;
                    for (new_c, &old_c) in order.iter().enumerate() {
                        if let (Some(dst), Some(&val)) =
                            (permuted.get_mut(off + new_c), raw_values.get(off + old_c))
                        {
                            *dst = val;
                        }
                    }
                }
                permuted
            }
        };
        let matrix = Array2::from_shape_vec((dates, instruments), values).map_err(|error| {
            PyRuntimeError::new_err(format!("factor value panel shape is invalid: {error}"))
        })?;
        Ok(matrix.into_pyarray(py))
    }
    #[getter]
    fn missing(&self) -> PyResult<Vec<Vec<Option<String>>>> {
        let dates = self.inner.dates().len();
        let instruments = self.inner.instruments().len();
        let missing = self.inner.missing();
        let expected = dates.checked_mul(instruments).ok_or_else(|| {
            PyRuntimeError::new_err("factor missing panel shape overflows address space")
        })?;
        if missing.len() != expected {
            return Err(PyRuntimeError::new_err(format!(
                "factor missing panel has {} cells, expected {dates} x {instruments} = {expected}",
                missing.len()
            )));
        }
        let order = self.canonical_col_order();
        Ok((0..dates)
            .map(|row| {
                let start = row * instruments;
                match order {
                    None => missing
                        .get(start..start + instruments)
                        .unwrap_or_default()
                        .to_vec(),
                    Some(ref ord) => ord
                        .iter()
                        .map(|&old_c| missing.get(start + old_c).cloned().flatten())
                        .collect(),
                }
            })
            .collect())
    }
    #[getter]
    fn datasets(&self) -> Vec<String> {
        self.inner.datasets()
    }
    #[getter]
    fn data_versions(&self) -> std::collections::HashMap<String, String> {
        self.inner.data_versions()
    }
    /// Deprecated compatibility alias; ambiguous multi-input provenance is
    /// intentionally not collapsed to one dataset.
    #[getter]
    fn dataset(&self) -> PyResult<String> {
        let datasets = self.inner.datasets();
        match datasets.as_slice() {
            [dataset] => Ok(dataset.clone()),
            [] => Err(PyValueError::new_err(
                "factor.dataset is unavailable because this artifact has no dataset; use factor.datasets",
            )),
            _ => Err(PyValueError::new_err(
                "factor.dataset is ambiguous for multi-dataset provenance; use factor.datasets",
            )),
        }
    }
    /// cr-058 v9: factor value instance direction self-description
    /// ("long" | "reverse"; instance property, not factor_id-global).
    #[getter]
    fn direction(&self) -> String {
        self.inner.direction().to_string()
    }
    /// cr-058 v9: the user-written expression verbatim.
    #[getter]
    fn expression(&self) -> String {
        self.inner.expression().to_string()
    }
    /// cr-058 v9: normalization note (e.g. "neg(expr)").
    #[getter]
    fn normalization(&self) -> String {
        self.inner.normalization().to_string()
    }
    /// Expr owns the sole one-session lag before any downstream consumer.
    #[getter]
    fn lag_sessions(&self) -> u8 {
        self.inner.lag_sessions()
    }
    #[getter]
    fn raw_factor_fingerprint(&self) -> String {
        self.inner.raw_factor_fingerprint().to_string()
    }
    /// cr-058 v9: instance fingerprint (direction + normalized values feed
    /// it — two direction instances differ).
    #[getter]
    fn deterministic_fingerprint(&self) -> String {
        self.inner.deterministic_fingerprint().to_string()
    }
    fn __repr__(&self) -> String {
        let fp = self.inner.deterministic_fingerprint();
        let fp_short = &fp[..fp.len().min(12)];
        format!(
            "Factor(dates={}, assets={}, lag_sessions={}, direction={:?}, fingerprint={fp_short:?})",
            self.inner.dates().len(),
            self.inner.instruments().len(),
            self.inner.lag_sessions(),
            self.inner.direction(),
        )
    }
}

impl PyFactor {
    /// Deterministic lexicographical symbol column permutation (`AF-057`), or `None` if already sorted / detached.
    pub(crate) fn canonical_col_order(&self) -> Option<Vec<usize>> {
        let syms = self.symbols.as_ref()?;
        let n = syms.len();
        if n <= 1 {
            return None;
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| syms.get(a).cmp(&syms.get(b)));
        if order.iter().enumerate().all(|(i, &p)| i == p) {
            None
        } else {
            Some(order)
        }
    }

    fn aligned_matrix(
        &self,
        symbols: Option<Vec<String>>,
        align: &str,
    ) -> PyResult<(Vec<String>, Vec<String>, Vec<f64>)> {
        let lag_shift = match align {
            "lagged" => 0usize,
            "raw" => self.inner.lag_sessions() as usize,
            other => {
                return Err(PyValueError::new_err(format!(
                    "align must be \"lagged\" or \"raw\", got {other:?}"
                )));
            }
        };
        let n_dates = self.inner.dates().len();
        let n_cols = self.inner.instruments().len();
        let (col_names, perm) = match symbols {
            Some(s) => {
                if s.len() != n_cols {
                    return Err(PyValueError::new_err(format!(
                        "symbols length {} does not match Factor.instruments length {}",
                        s.len(),
                        n_cols
                    )));
                }
                // AF-057: attached Factor artifacts expose canonical sorted order on `.symbols`/`.values`/`.instruments`;
                // keep the same column permutation when callers pass explicit `symbols=factor.symbols` or `panel['codes']`.
                let p = if self.symbols.is_some() {
                    self.canonical_col_order()
                } else {
                    None
                };
                (s, p)
            }
            None => (self.symbols()?, self.canonical_col_order()),
        };
        let date_strs = self.date_strs();
        let raw_vals_unpermuted: Vec<f64> = self
            .inner
            .values()
            .iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect();
        let raw_vals = match perm {
            None => raw_vals_unpermuted,
            Some(order) => {
                let mut permuted = vec![f64::NAN; n_dates * n_cols];
                for r in 0..n_dates {
                    let off = r * n_cols;
                    for (new_c, &old_c) in order.iter().enumerate() {
                        if let (Some(dst), Some(&val)) = (
                            permuted.get_mut(off + new_c),
                            raw_vals_unpermuted.get(off + old_c),
                        ) {
                            *dst = val;
                        }
                    }
                }
                permuted
            }
        };
        if lag_shift == 0 {
            return Ok((date_strs, col_names, raw_vals));
        }
        let mut shifted = vec![f64::NAN; n_dates * n_cols];
        for r in 0..n_dates.saturating_sub(lag_shift) {
            let src_start = (r + lag_shift) * n_cols;
            let dst_start = r * n_cols;
            if let (Some(dst), Some(src)) = (
                shifted.get_mut(dst_start..dst_start + n_cols),
                raw_vals.get(src_start..src_start + n_cols),
            ) {
                dst.copy_from_slice(src);
            }
        }
        Ok((date_strs, col_names, shifted))
    }
}

/// Summary performance metrics for a completed backtest run (annualized return, Sharpe, drawdown, turnover).
#[pyclass(name = "BacktestReport", from_py_object)]
#[derive(Clone)]
pub struct PyBacktestReport {
    pub inner: alfars_executor::BacktestReport,
}

#[pymethods]
impl PyBacktestReport {
    #[getter]
    fn dates<'py>(&self, py: Python<'py>) -> PyResult<Vec<Py<PyDate>>> {
        self.inner
            .dates
            .iter()
            .copied()
            .map(|date| Ok(trading_date_to_py(py, date)?.unbind()))
            .collect()
    }
    #[getter]
    fn annualized_return(&self) -> f64 {
        self.inner.annualized_return
    }
    #[getter]
    fn sharpe_ratio(&self) -> f64 {
        self.inner.sharpe_ratio
    }
    #[getter]
    fn max_drawdown(&self) -> f64 {
        self.inner.max_drawdown
    }
    /// cr-058 v6: single-sided average daily turnover (Σ|ΔW|/2/n).
    #[getter]
    fn turnover(&self) -> f64 {
        self.inner.turnover
    }
    #[getter]
    fn weight_turnover(&self) -> f64 {
        self.inner.weight_turnover
    }
    #[getter]
    fn win_rate(&self) -> f64 {
        self.inner.win_rate
    }
    #[getter]
    fn calmar_ratio(&self) -> f64 {
        self.inner.calmar_ratio
    }
    #[getter]
    fn periods_per_year(&self) -> f64 {
        self.inner.periods_per_year
    }
    fn __repr__(&self) -> String {
        format!(
            "BacktestReport(n_dates={}, ann_return={:.4}, sharpe={:.3}, max_dd={:.4})",
            self.inner.dates.len(),
            self.inner.annualized_return,
            self.inner.sharpe_ratio,
            self.inner.max_drawdown,
        )
    }
}

/// Per-layer factor-screen report projection (ascending bin order; bin 0 = lowest factor-value layer).
#[pyclass(name = "LayerReport", from_py_object)]
#[derive(Clone)]
pub struct PyLayerReport {
    pub bin: usize,
    pub nav: Vec<(String, f64)>,
    pub returns: Vec<f64>,
    pub report: PyBacktestReport,
}

#[pymethods]
impl PyLayerReport {
    #[getter]
    fn bin(&self) -> usize {
        self.bin
    }
    #[getter]
    fn nav(&self) -> Vec<(String, f64)> {
        self.nav.clone()
    }
    #[getter]
    fn returns(&self) -> Vec<f64> {
        self.returns.clone()
    }
    #[getter]
    fn report(&self) -> PyBacktestReport {
        self.report.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "LayerReport(bin={}, n_dates={}, sharpe={:.3})",
            self.bin,
            self.returns.len(),
            self.report.inner.sharpe_ratio,
        )
    }
}

/// Single long-short leg report projection from a factor screen.
#[pyclass(name = "LegReport", from_py_object)]
#[derive(Clone)]
pub struct PyLegReport {
    pub nav: Vec<(String, f64)>,
    pub returns: Vec<f64>,
    pub report: PyBacktestReport,
}

#[pymethods]
impl PyLegReport {
    #[getter]
    fn nav(&self) -> Vec<(String, f64)> {
        self.nav.clone()
    }
    #[getter]
    fn returns(&self) -> Vec<f64> {
        self.returns.clone()
    }
    #[getter]
    fn report(&self) -> PyBacktestReport {
        self.report.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "LegReport(n_dates={}, sharpe={:.3})",
            self.returns.len(),
            self.report.inner.sharpe_ratio,
        )
    }
}

/// Long-short factor-screen family report combining composite curve, long/short legs, spread, and direction.
#[pyclass(name = "LongShortReport", from_py_object)]
#[derive(Clone)]
pub struct PyLongShortReport {
    pub nav: Vec<(String, f64)>,
    pub returns: Vec<f64>,
    pub report: PyBacktestReport,
    pub spread: f64,
    pub long_leg: PyLegReport,
    pub short_leg: PyLegReport,
    pub direction: String,
}

#[pymethods]
impl PyLongShortReport {
    #[getter]
    fn nav(&self) -> Vec<(String, f64)> {
        self.nav.clone()
    }
    #[getter]
    fn returns(&self) -> Vec<f64> {
        self.returns.clone()
    }
    #[getter]
    fn report(&self) -> PyBacktestReport {
        self.report.clone()
    }
    #[getter]
    fn spread(&self) -> f64 {
        self.spread
    }
    #[getter]
    fn long_leg(&self) -> PyLegReport {
        self.long_leg.clone()
    }
    #[getter]
    fn short_leg(&self) -> PyLegReport {
        self.short_leg.clone()
    }
    #[getter]
    fn direction(&self) -> String {
        self.direction.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "LongShortReport(direction={:?}, n_dates={}, spread={:.4}, sharpe={:.3})",
            self.direction,
            self.returns.len(),
            self.spread,
            self.report.inner.sharpe_ratio,
        )
    }
}
