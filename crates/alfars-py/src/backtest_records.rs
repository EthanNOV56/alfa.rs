use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDate, PyTuple};

use alfars_core::time::{DateRange, Timestamp};
use alfars_lab::legacy::execution_legacy::{PaperReport, PaperSession};
use alfars_lab::legacy::task_graph::{BacktestRunRecord, ErrorClass, RetryPolicy};

use super::factor::PyBacktestReport;
use super::portfolio::{PyBook, PyBookInner};
use super::tasks::{PyRetryPolicy, PyTaskSpec};

use super::conversions::*;

/// Completed backtest execution record exposing NAV, returns, fills, daily snapshots, and residuals.
#[pyclass(name = "BacktestRunRecord", from_py_object)]
#[derive(Clone)]
pub struct PyBacktestRunRecord {
    pub(super) inner: PyBacktestRunRecordInner,
}

#[derive(Clone)]
pub(super) enum PyBacktestRunRecordInner {
    Legacy(Box<BacktestRunRecord>),
    Account(Box<alfars_executor::legacy::account_matrix::AccountBacktestRecord>),
}

impl From<BacktestRunRecord> for PyBacktestRunRecordInner {
    fn from(value: BacktestRunRecord) -> Self {
        Self::Legacy(Box::new(value))
    }
}

#[pymethods]
impl PyBacktestRunRecord {
    #[getter]
    fn book_fingerprint(&self) -> String {
        match &self.inner {
            PyBacktestRunRecordInner::Legacy(value) => value.book_fingerprint.clone(),
            PyBacktestRunRecordInner::Account(value) => value
                .ordered_book_fingerprints()
                .last()
                .cloned()
                .unwrap_or_default(),
        }
    }
    #[getter]
    fn nav(&self) -> Vec<(u64, f64)> {
        match &self.inner {
            PyBacktestRunRecordInner::Legacy(value) => {
                value.nav.iter().map(|(d, v)| (d.days(), *v)).collect()
            }
            PyBacktestRunRecordInner::Account(value) => value
                .daily()
                .iter()
                .map(|row| (row.date.days(), row.nav))
                .collect(),
        }
    }
    #[getter]
    fn returns(&self) -> Vec<f64> {
        match &self.inner {
            PyBacktestRunRecordInner::Legacy(value) => value.returns.clone(),
            PyBacktestRunRecordInner::Account(value) => {
                value.daily().iter().map(|row| row.daily_return).collect()
            }
        }
    }
    #[getter]
    fn fills_count(&self) -> usize {
        match &self.inner {
            PyBacktestRunRecordInner::Legacy(value) => value.fills_count,
            PyBacktestRunRecordInner::Account(value) => value.fills().len(),
        }
    }
    #[getter]
    fn deterministic_fingerprint(&self) -> String {
        match &self.inner {
            PyBacktestRunRecordInner::Legacy(value) => value.deterministic_fingerprint.clone(),
            PyBacktestRunRecordInner::Account(value) => value.id().as_str().to_string(),
        }
    }
    #[getter]
    fn id(&self) -> PyResult<String> {
        match &self.inner {
            PyBacktestRunRecordInner::Account(value) => Ok(value.id().as_str().to_string()),
            PyBacktestRunRecordInner::Legacy(_) => Err(PyValueError::new_err(
                "legacy BacktestRunRecord has no T3 owner id",
            )),
        }
    }
    #[getter]
    fn request_fingerprint(&self) -> PyResult<String> {
        match &self.inner {
            PyBacktestRunRecordInner::Account(value) => Ok(value.request_fingerprint().to_string()),
            PyBacktestRunRecordInner::Legacy(_) => Err(PyValueError::new_err(
                "legacy BacktestRunRecord has no typed request fingerprint",
            )),
        }
    }
    #[getter]
    fn opt_run_ids(&self) -> PyResult<Vec<String>> {
        match &self.inner {
            PyBacktestRunRecordInner::Account(value) => Ok(value
                .ordered_opt_runs()
                .iter()
                .map(|id| id.as_str().to_string())
                .collect()),
            PyBacktestRunRecordInner::Legacy(_) => Err(PyValueError::new_err(
                "legacy BacktestRunRecord has no OptRun roster",
            )),
        }
    }
    #[getter]
    fn book_fingerprints(&self) -> PyResult<Vec<String>> {
        match &self.inner {
            PyBacktestRunRecordInner::Account(value) => {
                Ok(value.ordered_book_fingerprints().to_vec())
            }
            PyBacktestRunRecordInner::Legacy(_) => Err(PyValueError::new_err(
                "legacy BacktestRunRecord has no Book roster",
            )),
        }
    }
    #[getter]
    fn market_fingerprint(&self) -> PyResult<String> {
        match &self.inner {
            PyBacktestRunRecordInner::Account(value) => Ok(value.market_fingerprint().into()),
            _ => Err(PyValueError::new_err(
                "legacy BacktestRunRecord has no market owner",
            )),
        }
    }
    #[getter]
    fn rule_fingerprint(&self) -> PyResult<String> {
        match &self.inner {
            PyBacktestRunRecordInner::Account(value) => Ok(value.rule_fingerprint().into()),
            _ => Err(PyValueError::new_err(
                "legacy BacktestRunRecord has no rule owner",
            )),
        }
    }
    #[getter]
    fn fills(&self) -> PyResult<Vec<PyBacktestFill>> {
        match &self.inner {
            PyBacktestRunRecordInner::Account(value) => Ok(value
                .fills()
                .iter()
                .cloned()
                .map(|inner| PyBacktestFill { inner })
                .collect()),
            _ => Err(PyValueError::new_err(
                "legacy BacktestRunRecord has no T3 fill owners",
            )),
        }
    }
    #[getter]
    fn daily(&self) -> PyResult<Vec<PyBacktestDailySnapshot>> {
        match &self.inner {
            PyBacktestRunRecordInner::Account(value) => Ok(value
                .daily()
                .iter()
                .cloned()
                .map(|inner| PyBacktestDailySnapshot { inner })
                .collect()),
            _ => Err(PyValueError::new_err(
                "legacy BacktestRunRecord has no T3 daily owners",
            )),
        }
    }
    #[getter]
    fn residuals(&self) -> PyResult<Vec<PyBacktestResidual>> {
        match &self.inner {
            PyBacktestRunRecordInner::Account(value) => Ok(value
                .residuals()
                .iter()
                .cloned()
                .map(|inner| PyBacktestResidual { inner })
                .collect()),
            _ => Err(PyValueError::new_err(
                "legacy BacktestRunRecord has no T3 residual owners",
            )),
        }
    }
    #[getter]
    fn report(&self) -> PyResult<PyBacktestReport> {
        match &self.inner {
            PyBacktestRunRecordInner::Account(value) => Ok(PyBacktestReport {
                inner: value.report().clone(),
            }),
            _ => Err(PyValueError::new_err(
                "legacy BacktestRunRecord uses nav/returns projection",
            )),
        }
    }
    #[getter]
    fn resource_plan(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner {
            PyBacktestRunRecordInner::Account(value) => serde_to_py(py, value.resource_plan()),
            _ => Err(PyValueError::new_err(
                "legacy BacktestRunRecord has no resource plan",
            )),
        }
    }
    #[getter]
    fn semantic_commitment(&self) -> PyResult<String> {
        match &self.inner {
            PyBacktestRunRecordInner::Account(value) => Ok(value.semantic_commitment().into()),
            _ => Err(PyValueError::new_err(
                "legacy BacktestRunRecord has no semantic commitment",
            )),
        }
    }
    #[getter]
    fn producer_code_hash(&self) -> PyResult<String> {
        match &self.inner {
            PyBacktestRunRecordInner::Account(value) => Ok(value.producer_code_hash().into()),
            _ => Err(PyValueError::new_err(
                "legacy BacktestRunRecord has no producer identity",
            )),
        }
    }
    fn __repr__(&self) -> String {
        let fp = self.deterministic_fingerprint();
        let short_fp = &fp[..fp.len().min(12)];
        match &self.inner {
            PyBacktestRunRecordInner::Legacy(value) => format!(
                "BacktestRunRecord(kind='legacy', n_days={}, fills_count={}, fingerprint='{short_fp}')",
                value.nav.len(),
                value.fills_count,
            ),
            PyBacktestRunRecordInner::Account(value) => format!(
                "BacktestRunRecord(kind='account', n_days={}, fills_count={}, id='{short_fp}')",
                value.daily().len(),
                value.fills().len(),
            ),
        }
    }
}

type PyValuationMarkEntry = (u64, f64, f64, Py<PyDate>, String, String);
type PyResidualDisposition = (String, Option<Py<PyDate>>, Option<String>, Option<f64>);

/// Single executed fill record from a T3 account backtest run.
#[pyclass(name = "BacktestFill", from_py_object)]
#[derive(Clone)]
pub struct PyBacktestFill {
    pub(super) inner: alfars_executor::legacy::account_matrix::AccountFillRecord,
}

#[pymethods]
impl PyBacktestFill {
    #[getter]
    fn date<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDate>> {
        trading_date_to_py(py, self.inner.date)
    }
    #[getter]
    fn instrument(&self) -> u64 {
        self.inner.instrument.as_u64()
    }
    #[getter]
    fn requested_quantity(&self) -> f64 {
        self.inner.requested_quantity
    }
    #[getter]
    fn filled_quantity(&self) -> f64 {
        self.inner.filled_quantity
    }
    #[getter]
    fn benchmark_price(&self) -> f64 {
        self.inner.benchmark_price
    }
    #[getter]
    fn fill_price(&self) -> f64 {
        self.inner.fill_price
    }
    #[getter]
    fn participation(&self) -> f64 {
        self.inner.participation
    }
    #[getter]
    fn commission(&self) -> f64 {
        self.inner.commission
    }
    #[getter]
    fn stamp_tax(&self) -> f64 {
        self.inner.stamp_tax
    }
    #[getter]
    fn fixed_fee(&self) -> f64 {
        self.inner.fixed_fee
    }
    #[getter]
    fn impact_cost(&self) -> f64 {
        self.inner.impact_cost
    }
    #[getter]
    fn total_cost(&self) -> f64 {
        self.inner.total_cost
    }
    #[getter]
    fn split_residual_quantity(&self) -> f64 {
        self.inner.split_residual_quantity
    }
    fn __repr__(&self) -> String {
        format!(
            "BacktestFill(date='{}', instrument={}, filled_qty={}, fill_price={}, total_cost={})",
            fmt_trading_day(&self.inner.date),
            self.inner.instrument.as_u64(),
            self.inner.filled_quantity,
            self.inner.fill_price,
            self.inner.total_cost,
        )
    }
}

/// Daily end-of-day account cash, NAV, positions, and valuation-mark snapshot from a T3 backtest.
#[pyclass(name = "BacktestDailySnapshot", from_py_object)]
#[derive(Clone)]
pub struct PyBacktestDailySnapshot {
    pub(super) inner: alfars_executor::legacy::account_matrix::AccountDailySnapshot,
}

#[pymethods]
impl PyBacktestDailySnapshot {
    #[getter]
    fn date<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDate>> {
        trading_date_to_py(py, self.inner.date)
    }
    #[getter]
    fn cash(&self) -> f64 {
        self.inner.cash
    }
    #[getter]
    fn position_market_value(&self) -> f64 {
        self.inner.position_market_value
    }
    #[getter]
    fn nav(&self) -> f64 {
        self.inner.nav
    }
    #[getter]
    fn daily_return(&self) -> f64 {
        self.inner.daily_return
    }
    #[getter]
    fn positions(&self) -> Vec<(u64, f64)> {
        self.inner
            .positions
            .iter()
            .map(|(id, q)| (id.as_u64(), *q))
            .collect()
    }
    #[getter]
    fn available_positions(&self) -> Vec<(u64, f64)> {
        self.inner
            .available_positions
            .iter()
            .map(|(id, q)| (id.as_u64(), *q))
            .collect()
    }
    #[getter]
    fn valuation_marks<'py>(&self, py: Python<'py>) -> PyResult<Vec<PyValuationMarkEntry>> {
        self.inner
            .valuation_marks
            .iter()
            .map(|mark| {
                Ok((
                    mark.instrument.as_u64(),
                    mark.quantity,
                    mark.price,
                    trading_date_to_py(py, mark.source_date)?.unbind(),
                    format!("{:?}", mark.kind),
                    mark.market_fingerprint.clone(),
                ))
            })
            .collect()
    }
    #[getter]
    fn deterministic_fingerprint(&self) -> String {
        self.inner.deterministic_fingerprint.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "BacktestDailySnapshot(date='{}', nav={}, cash={}, n_positions={})",
            fmt_trading_day(&self.inner.date),
            self.inner.nav,
            self.inner.cash,
            self.inner.positions.len(),
        )
    }
}

/// Unfilled order residual event and disposition recorded during a T3 account backtest.
#[pyclass(name = "BacktestResidual", from_py_object)]
#[derive(Clone)]
pub struct PyBacktestResidual {
    pub(super) inner: alfars_executor::legacy::account_matrix::AccountResidualEvent,
}

#[pymethods]
impl PyBacktestResidual {
    #[getter]
    fn date<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDate>> {
        trading_date_to_py(py, self.inner.date)
    }
    #[getter]
    fn instrument(&self) -> u64 {
        self.inner.instrument.as_u64()
    }
    #[getter]
    fn requested_quantity(&self) -> f64 {
        self.inner.requested_quantity
    }
    #[getter]
    fn filled_quantity(&self) -> f64 {
        self.inner.filled_quantity
    }
    #[getter]
    fn residual_quantity(&self) -> f64 {
        self.inner.residual_quantity
    }
    #[getter]
    fn reason(&self) -> String {
        format!("{:?}", self.inner.reason)
    }
    #[getter]
    fn disposition<'py>(&self, py: Python<'py>) -> PyResult<PyResidualDisposition> {
        match &self.inner.disposition {
            alfars_executor::legacy::account_matrix::AccountResidualDisposition::RetryAt(date) => {
                Ok((
                    "retry".into(),
                    Some(trading_date_to_py(py, *date)?.unbind()),
                    None,
                    None,
                ))
            }
            alfars_executor::legacy::account_matrix::AccountResidualDisposition::ReplacedAt {
                replacement_date,
                replacement_opt_run,
                replacement_requested_quantity,
            } => Ok((
                "replaced".into(),
                Some(trading_date_to_py(py, *replacement_date)?.unbind()),
                Some(replacement_opt_run.as_str().into()),
                Some(*replacement_requested_quantity),
            )),
            alfars_executor::legacy::account_matrix::AccountResidualDisposition::Ending => {
                Ok(("ending".into(), None, None, None))
            }
        }
    }
    fn __repr__(&self) -> String {
        format!(
            "BacktestResidual(date='{}', instrument={}, residual_qty={}, reason='{:?}')",
            fmt_trading_day(&self.inner.date),
            self.inner.instrument.as_u64(),
            self.inner.residual_quantity,
            self.inner.reason,
        )
    }
}

/// Bar-execution runtime configuration (`capital` and `bar_form`).
#[pyclass(name = "ExecConfig", from_py_object)]
#[derive(Clone)]
pub struct PyExecConfig {
    pub inner: serde_json::Value,
    capital: f64,
    bar_form: String,
}

#[pymethods]
impl PyExecConfig {
    #[new]
    fn new(capital: f64, bar_form: String) -> PyResult<Self> {
        if !capital.is_finite() || capital <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "capital must be finite and > 0.0 (got {capital})"
            )));
        }
        if bar_form != "matrix_screen" && bar_form != "faithful" {
            return Err(PyValueError::new_err(
                "bar_form must be matrix_screen|faithful",
            ));
        }
        let wire_form = if bar_form == "faithful" {
            "Faithful"
        } else {
            "MatrixScreen"
        };
        Ok(Self {
            inner: serde_json::json!({
                "capital": capital,
                "bar_form": wire_form,
            }),
            capital,
            bar_form,
        })
    }
    #[getter]
    fn capital(&self) -> f64 {
        self.capital
    }
    #[getter]
    fn bar_form(&self) -> &str {
        &self.bar_form
    }
    fn to_json(&self) -> String {
        self.inner.to_string()
    }
    fn __repr__(&self) -> String {
        format!(
            "ExecConfig(capital={}, bar_form={:?})",
            self.capital, self.bar_form
        )
    }
}

/// Owner-backed T3 daily account backtest configuration.
#[pyclass(name = "BacktestConfig", from_py_object)]
#[derive(Clone)]
pub struct PyBacktestConfig {
    pub(super) inner: alfars_executor::legacy::account_matrix::AccountBacktestRequest,
}

#[pymethods]
impl PyBacktestConfig {
    #[new]
    #[pyo3(signature=(books, window, research_cutoff, market_dataset, rule_catalog, initial_cash, commission_rate, minimum_commission, fixed_fee_per_execution_event, sell_stamp_rate, impact, adverse_bps, half_spread_bps, kappa, volatility_ewma_span, minimum_rebalance_notional, maximum_participation, *, max_task_allocation_bytes, max_dates=4096, max_assets=10000, max_cells=40960000, max_fills=40960000, max_artifact_bytes=1073741824))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor exposes the full T3 AccountBacktestRequest keyword surface"
    )]
    fn new(
        books: Vec<PyBook>,
        window: &Bound<'_, PyTuple>,
        research_cutoff: &Bound<'_, PyAny>,
        market_dataset: String,
        rule_catalog: String,
        initial_cash: f64,
        commission_rate: f64,
        minimum_commission: f64,
        fixed_fee_per_execution_event: f64,
        sell_stamp_rate: f64,
        impact: String,
        adverse_bps: f64,
        half_spread_bps: f64,
        kappa: f64,
        volatility_ewma_span: usize,
        minimum_rebalance_notional: f64,
        maximum_participation: f64,
        max_task_allocation_bytes: usize,
        max_dates: usize,
        max_assets: usize,
        max_cells: usize,
        max_fills: usize,
        max_artifact_bytes: usize,
    ) -> PyResult<Self> {
        if window.len() != 2 {
            return Err(PyValueError::new_err(
                "window must contain exactly two endpoints",
            ));
        }
        let date_range = DateRange::new(
            date_from_py(&window.get_item(0)?)?,
            date_from_py(&window.get_item(1)?)?,
        )
        .ok_or_else(|| PyValueError::new_err("window start must not exceed end"))?;
        let research_cutoff =
            if research_cutoff.extract::<u64>().is_ok() || research_cutoff.hasattr("timestamp")? {
                ts_from_py(research_cutoff)?
            } else {
                let date = date_from_py(research_cutoff)?;
                let micros = u64::from(date.days())
                    .checked_add(1)
                    .and_then(|days| days.checked_mul(86_400_000_000))
                    .and_then(|next| next.checked_sub(1))
                    .ok_or_else(|| PyValueError::new_err("research_cutoff date overflows"))?;
                Timestamp::from_micros(micros)
            };
        let mut ordered_opt_runs = Vec::with_capacity(books.len());
        for book in books {
            match book.inner {
                PyBookInner::Neutral { opt_run_id, .. } => ordered_opt_runs.push(opt_run_id),
                PyBookInner::Legacy(_) => {
                    return Err(PyValueError::new_err(
                        "BacktestConfig accepts only owner-backed OptRun.book values",
                    ));
                }
            }
        }
        let impact = match impact.as_str() {
            "flat_bps" => {
                alfars_executor::legacy::account_matrix::AccountImpactDecl::FlatBps { adverse_bps }
            }
            "square_root" => {
                alfars_executor::legacy::account_matrix::AccountImpactDecl::SquareRoot {
                    half_spread_bps,
                    kappa,
                    volatility_ewma_span,
                }
            }
            _ => {
                return Err(PyValueError::new_err(
                    "impact must be 'flat_bps' or 'square_root'",
                ));
            }
        };
        let inner = alfars_executor::legacy::account_matrix::AccountBacktestRequest {
            ordered_opt_runs,
            window: date_range,
            research_cutoff,
            data: alfars_executor::legacy::account_matrix::AccountDataAuthorityDecl {
                market_dataset,
                rule_catalog,
            },
            initial_cash,
            execution: alfars_executor::legacy::account_matrix::AccountExecutionDecl {
                benchmark:
                    alfars_executor::legacy::account_matrix::AccountBarBenchmark::CanonicalDailyVwap,
                cost: alfars_executor::legacy::account_matrix::AccountCostDecl {
                    commission_rate,
                    minimum_commission,
                    fixed_fee_per_execution_event,
                    sell_stamp_rate,
                    impact,
                },
                minimum_rebalance_notional,
                maximum_participation,
            },
            max_dates,
            max_assets,
            max_cells,
            max_fills,
            max_artifact_bytes,
            max_task_allocation_bytes,
        };
        inner
            .validate()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { inner })
    }
    fn to_spec(&self) -> PyResult<PyTaskSpec> {
        let fingerprint = self
            .inner
            .fingerprint()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let input = serde_json::to_string(&self.inner)
            .map_err(|error| PyValueError::new_err(format!("account request encode: {error}")))?;
        PyTaskSpec::new(
            format!("account-backtest-{fingerprint}"),
            "BacktestRun".into(),
            vec![input],
            vec![format!("account-backtest-result-{fingerprint}")],
            PyRetryPolicy {
                inner: RetryPolicy {
                    error_class: ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: alfars_core::time::Duration::from_micros(0),
                },
            },
            vec![],
        )
    }
    fn __repr__(&self) -> String {
        format!(
            "BacktestConfig(n_books={}, window=('{}', '{}'), initial_cash={})",
            self.inner.ordered_opt_runs.len(),
            fmt_date(self.inner.window.start()),
            fmt_date(self.inner.window.end()),
            self.inner.initial_cash,
        )
    }
}

/// Execution reconciliation task configuration bound to a non-empty `plan_id`.
#[pyclass(name = "ReconcileConfig", from_py_object)]
#[derive(Clone)]
pub struct PyReconcileConfig {
    pub plan_id: String,
}

#[pymethods]
impl PyReconcileConfig {
    #[new]
    fn new(plan_id: String) -> PyResult<Self> {
        if plan_id.trim().is_empty() {
            return Err(PyValueError::new_err("plan_id must be non-empty"));
        }
        Ok(Self { plan_id })
    }
    #[getter]
    fn plan_id(&self) -> &str {
        &self.plan_id
    }
    fn to_spec(&self) -> PyResult<PyTaskSpec> {
        let plan_json = serde_json::json!({"plan_id": self.plan_id}).to_string();
        PyTaskSpec::new(
            "reconcile-1".into(),
            "ReconcileRun".into(),
            vec![plan_json, "[]".into()],
            vec!["reconcile-output".into()],
            PyRetryPolicy {
                inner: RetryPolicy {
                    error_class: ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: alfars_core::time::Duration::from_micros(0),
                },
            },
            vec![],
        )
    }
    fn __repr__(&self) -> String {
        format!("ReconcileConfig(plan_id={:?})", self.plan_id)
    }
}

/// Execution reconciliation summary comparing expected vs. realized fill quantities and slippage.
#[pyclass(name = "ExecutionReconcileReport", from_py_object)]
#[derive(Clone)]
pub struct PyExecutionReconcileReport {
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

/// Stateful paper-trading execution session handle emitting simulated fills until closed.
#[pyclass(name = "PaperSession")]
pub struct PyPaperSession {
    pub inner: Option<PaperSession>,
}

#[pymethods]
impl PyPaperSession {
    fn run(&mut self) -> PyResult<()> {
        let session = self.inner.as_mut().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("paper session already closed")
        })?;
        session.run().map_err(lab_err)
    }
    #[getter]
    fn fills(&self) -> PyResult<Vec<PyFill>> {
        let session = self.inner.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("paper session already closed")
        })?;
        Ok(session
            .fills()
            .into_iter()
            .map(|f| PyFill { inner: f })
            .collect())
    }
    fn close(&mut self) -> PyResult<PyPaperReport> {
        let session = self.inner.take().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("paper session already closed")
        })?;
        Ok(PyPaperReport {
            inner: session.close(),
        })
    }
    fn __repr__(&self) -> String {
        match &self.inner {
            Some(session) => format!(
                "PaperSession(status='open', n_fills={})",
                session.fills().len()
            ),
            None => "PaperSession(status='closed')".to_string(),
        }
    }
}

/// Immutable closeout report produced by closing a `PaperSession`.
#[pyclass(name = "PaperReport", from_py_object)]
#[derive(Clone)]
pub struct PyPaperReport {
    pub inner: PaperReport,
}

#[pymethods]
impl PyPaperReport {
    #[getter]
    fn plan_id(&self) -> String {
        self.inner.plan_id.as_str().to_string()
    }
    #[getter]
    fn fills(&self) -> Vec<PyFill> {
        self.inner
            .fills
            .iter()
            .map(|f| PyFill { inner: f.clone() })
            .collect()
    }
    #[getter]
    fn at(&self) -> u64 {
        self.inner.at.0
    }
    fn __repr__(&self) -> String {
        format!(
            "PaperReport(plan_id={:?}, n_fills={}, at={})",
            self.inner.plan_id.as_str(),
            self.inner.fills.len(),
            self.inner.at.0,
        )
    }
}

/// Executed paper/simulation fill entry carrying instrument id, quantity, fill price, and fees.
#[pyclass(name = "Fill", from_py_object)]
#[derive(Clone)]
pub struct PyFill {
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
