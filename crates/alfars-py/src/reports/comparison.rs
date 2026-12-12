//! Multi-strategy comparison container (`BacktestComparison`) and Arrow
//! `RecordBatch` / CSCV-PBO / overlaid tearsheet rendering.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};

use alfars_lab::execution::reports::{
    BacktestComparisonTable, PmComparisonRowMetrics, build_backtest_comparison_table_ext,
    compute_backtest_comparison_pbo, render_backtest_comparison_html,
};
use alfars_lab::execution::tearsheet::{
    BacktestComparisonOptions, render_backtest_comparison_html as render_cmp_html,
    render_backtest_comparison_svg as render_cmp_svg,
};

use super::backtest::PyBacktestResult;
use super::backtest_helpers::{
    backtest_curve_from_dict, backtest_metrics_from_dict, extract_rf_per_period,
    new_backtest_result_from_mapping,
};
use super::mapping::{
    extract_window_pair, mapping_bool, mapping_contains, mapping_get, mapping_getitem,
    mapping_items, mapping_iter, mapping_keys, mapping_len, mapping_richcmp, mapping_to_dict,
    mapping_values, path_is_html,
};
use super::specs::PyTearsheet;
use crate::arrow_bridge::{record_batch_to_pandas, record_batch_to_polars};
use crate::conversions::lab_err;

fn comparison_table_to_record_batch(table: &BacktestComparisonTable) -> PyResult<RecordBatch> {
    let mut fields = vec![
        Field::new("strategy", DataType::Utf8, false),
        Field::new("start_date", DataType::Utf8, false),
        Field::new("end_date", DataType::Utf8, false),
        Field::new("active_days", DataType::Int64, false),
        Field::new("total_return", DataType::Float64, true),
        Field::new("ann_return", DataType::Float64, true),
        Field::new("ann_vol", DataType::Float64, true),
        Field::new("sharpe", DataType::Float64, true),
        Field::new("dsr", DataType::Float64, true),
        Field::new("max_drawdown", DataType::Float64, true),
        Field::new("calmar", DataType::Float64, true),
        Field::new("avg_daily_turnover_1way", DataType::Float64, false),
        Field::new("avg_daily_turnover_2way", DataType::Float64, false),
    ];
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            table.rows.iter().map(|r| r.strategy.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            table.rows.iter().map(|r| r.start_date.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            table.rows.iter().map(|r| r.end_date.as_str()),
        )),
        Arc::new(Int64Array::from_iter_values(
            table.rows.iter().map(|r| r.active_days),
        )),
        Arc::new(Float64Array::from_iter(
            table.rows.iter().map(|r| r.total_return),
        )),
        Arc::new(Float64Array::from_iter(
            table.rows.iter().map(|r| r.ann_return),
        )),
        Arc::new(Float64Array::from_iter(
            table.rows.iter().map(|r| r.ann_vol),
        )),
        Arc::new(Float64Array::from_iter(table.rows.iter().map(|r| r.sharpe))),
        Arc::new(Float64Array::from_iter(table.rows.iter().map(|r| r.dsr))),
        Arc::new(Float64Array::from_iter(
            table.rows.iter().map(|r| r.max_drawdown),
        )),
        Arc::new(Float64Array::from_iter(table.rows.iter().map(|r| r.calmar))),
        Arc::new(Float64Array::from_iter_values(
            table.rows.iter().map(|r| r.avg_daily_turnover_1way),
        )),
        Arc::new(Float64Array::from_iter_values(
            table.rows.iter().map(|r| r.avg_daily_turnover_2way),
        )),
    ];
    if table.has_benchmark {
        fields.push(Field::new("excess_ann_return", DataType::Float64, true));
        fields.push(Field::new("tracking_error", DataType::Float64, true));
        fields.push(Field::new("info_ratio", DataType::Float64, true));
        arrays.push(Arc::new(Float64Array::from_iter(
            table.rows.iter().map(|r| r.excess_ann_return),
        )));
        arrays.push(Arc::new(Float64Array::from_iter(
            table.rows.iter().map(|r| r.tracking_error),
        )));
        arrays.push(Arc::new(Float64Array::from_iter(
            table.rows.iter().map(|r| r.info_ratio),
        )));
    }
    if table.detail == "pm" {
        type PmColSpec = (&'static str, fn(&PmComparisonRowMetrics) -> Option<f64>);
        let pm_cols: [PmColSpec; 11] = [
            ("monthly_active_win_rate", |p| p.monthly_active_win_rate),
            ("max_underwater_days", |p| p.max_underwater_days),
            ("ex_best_5_sharpe", |p| p.ex_best_5_sharpe),
            ("cvar_95", |p| p.cvar_95),
            ("skew", |p| p.skew),
            ("beta", |p| p.beta),
            ("jensen_alpha_ann", |p| p.jensen_alpha_ann),
            ("up_capture", |p| p.up_capture),
            ("down_capture", |p| p.down_capture),
            ("cash_p90", |p| p.cash_p90),
            ("ret_per_turnover_bps", |p| p.ret_per_turnover_bps),
        ];
        for (cname, getter) in pm_cols {
            fields.push(Field::new(cname, DataType::Float64, true));
            arrays.push(Arc::new(Float64Array::from_iter(
                table.rows.iter().map(|r| r.pm.as_ref().and_then(getter)),
            )));
        }
        if table.columns.iter().any(|c| c == "n_eff") {
            fields.push(Field::new("n_eff", DataType::Float64, true));
            arrays.push(Arc::new(Float64Array::from_iter(
                table
                    .rows
                    .iter()
                    .map(|r| r.pm.as_ref().and_then(|p| p.n_eff)),
            )));
        }
        if table.columns.iter().any(|c| c == "dsr_cum") {
            fields.push(Field::new("dsr_cum", DataType::Float64, true));
            arrays.push(Arc::new(Float64Array::from_iter(
                table
                    .rows
                    .iter()
                    .map(|r| r.pm.as_ref().and_then(|p| p.dsr_cum)),
            )));
        }
    }
    let schema = Arc::new(Schema::new(fields));
    RecordBatch::try_new(schema, arrays).map_err(|e| {
        PyValueError::new_err(format!(
            "failed to build BacktestComparison RecordBatch: {e}"
        ))
    })
}

fn unwrap_backtest_result<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    label: &str,
) -> PyResult<Bound<'py, PyBacktestResult>> {
    if let Ok(existing) = obj.cast::<PyBacktestResult>() {
        return Ok(existing.clone());
    }
    if obj.hasattr("backtest")? {
        let bt = obj.getattr("backtest")?;
        if bt.is_none() {
            return Err(PyValueError::new_err(format!(
                "BacktestComparison entry {label:?} has backtest=None \
                 (ensure run_pipeline(..., run_backtest=True) and Pipeline(execution=...) is set)"
            )));
        }
        if let Ok(existing) = bt.cast::<PyBacktestResult>() {
            return Ok(existing.clone());
        }
        return new_backtest_result_from_mapping(py, &bt, Some(label.to_string()), 1.0, true);
    }
    new_backtest_result_from_mapping(py, obj, Some(label.to_string()), 1.0, true)
}

/// Side-by-side multi-strategy backtest comparison (read-only `Mapping`) returned by
/// `lab.backtest_many(...)` or constructed from existing runs via
/// `BacktestComparison.from_results(...)` (`AF-101`).
///
/// Key surfaces:
/// - `.summary_table(detail="compact" | "pm", ...)`, `.to_polars(...)`, `.to_pandas(...)`:
///   KPI scoreboard with DSR, optional benchmark excess/TE/IR, PM tie-breakers, and
///   cumulative `n_eff` / `dsr_cum` when `TrialLedgerConfig(mode="record")` is active (`AF-099`).
/// - `.pbo(...)`: CSCV Probability of Backtest Overfitting across compared strategies.
/// - `.plot(...)`: zero-dependency Rust SVG/HTML overlaid NAV + drawdown comparison.
#[pyclass(name = "BacktestComparison", mapping)]
pub(crate) struct PyBacktestComparison {
    data: Py<PyDict>,
    benchmark: Option<Py<PyBacktestResult>>,
    benchmark_name: String,
    ledger_dsr: BTreeMap<String, (f64, f64)>,
}

type AlignedBacktestEntries<'py> = (
    Vec<(String, Bound<'py, PyBacktestResult>)>,
    Option<Bound<'py, PyBacktestResult>>,
);

impl PyBacktestComparison {
    pub(crate) fn as_dict<'py>(&self, py: Python<'py>) -> &Bound<'py, PyDict> {
        self.data.bind(py)
    }

    fn aligned_entries<'py>(
        &self,
        py: Python<'py>,
        window: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<AlignedBacktestEntries<'py>> {
        let win_pair = match window {
            Some(w) => Some(extract_window_pair(w)?),
            None => None,
        };
        let maybe_slice =
            |res: Bound<'py, PyBacktestResult>| -> PyResult<Bound<'py, PyBacktestResult>> {
                match &win_pair {
                    None => Ok(res),
                    Some((s, e)) => PyBacktestResult::slice_inner(&res, py, s, Some(e)),
                }
            };

        let dict = self.as_dict(py);
        let mut entries = Vec::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let name = if let Ok(s) = k.extract::<String>() {
                s
            } else {
                k.str()?.to_string()
            };
            let res = unwrap_backtest_result(py, &v, &name)?;
            entries.push((name, maybe_slice(res)?));
        }

        let bm_opt = self.benchmark.as_ref().map(|b| b.clone_ref(py));
        let bm = match bm_opt {
            Some(b) => Some(maybe_slice(b.bind(py).clone())?),
            None => None,
        };
        Ok((entries, bm))
    }

    fn build_table<'py>(
        &self,
        py: Python<'py>,
        window: Option<&Bound<'py, PyAny>>,
        benchmark_override: Option<&Bound<'py, PyAny>>,
        n_trials: Option<usize>,
        rf: Option<&Bound<'py, PyAny>>,
        detail: &str,
    ) -> PyResult<BacktestComparisonTable> {
        if !matches!(detail, "compact" | "pm") {
            return Err(PyValueError::new_err(format!(
                "BacktestComparison.summary_table detail must be 'compact' or 'pm' (got {detail:?})"
            )));
        }
        let (entries, bm_stored) = self.aligned_entries(py, window)?;
        let bm_name = &self.benchmark_name;
        let ledger_dsr = &self.ledger_dsr;
        let mut metrics = Vec::with_capacity(entries.len());
        for (name, res) in &entries {
            let res_ref = res.borrow();
            let mut m = backtest_metrics_from_dict(res_ref.as_dict(py), name)?;
            if let Some(&(n_eff, dsr_cum)) = ledger_dsr.get(name) {
                m.n_eff = Some(n_eff);
                m.dsr_cum = Some(dsr_cum);
            }
            metrics.push(m);
        }
        let bm_metrics = if let Some(bm_any) = benchmark_override.filter(|b| !b.is_none()) {
            let bm_res = unwrap_backtest_result(py, bm_any, bm_name)?;
            let bm_sliced = match window {
                None => bm_res,
                Some(w) => {
                    let (s, e) = extract_window_pair(w)?;
                    PyBacktestResult::slice_inner(&bm_res, py, &s, Some(&e))?
                }
            };
            let bm_ref = bm_sliced.borrow();
            Some(backtest_metrics_from_dict(bm_ref.as_dict(py), bm_name)?)
        } else {
            match &bm_stored {
                Some(b) => {
                    let b_ref = b.borrow();
                    Some(backtest_metrics_from_dict(b_ref.as_dict(py), bm_name)?)
                }
                None => None,
            }
        };
        let ref_dates: &[String] = metrics.first().map(|m| m.dates.as_slice()).unwrap_or(&[]);
        let rf_vec = extract_rf_per_period(rf, ref_dates, 252.0)?;
        Ok(build_backtest_comparison_table_ext(
            &metrics,
            bm_metrics.as_ref().map(|m| (bm_name.as_str(), m)),
            n_trials,
            &rf_vec,
            detail,
        ))
    }
}

#[pymethods]
impl PyBacktestComparison {
    #[new]
    #[pyo3(signature = (results=None, *, benchmark=None, benchmark_name="Benchmark"))]
    fn new(
        py: Python<'_>,
        results: Option<&Bound<'_, PyAny>>,
        benchmark: Option<&Bound<'_, PyAny>>,
        benchmark_name: &str,
    ) -> PyResult<Self> {
        let bm_val = match benchmark {
            None => None,
            Some(bm_any) if bm_any.is_none() => None,
            Some(bm_any) => Some(unwrap_backtest_result(py, bm_any, benchmark_name)?.unbind()),
        };
        let dict = PyDict::new(py);
        if let Some(src) = results {
            let items = src.call_method0("items").map_err(|_| {
                PyTypeError::new_err("BacktestComparison results must be a mapping")
            })?;
            for entry in items.try_iter()? {
                let pair = entry?;
                let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
                let name = if let Ok(s) = k.extract::<String>() {
                    s
                } else {
                    k.str()?.to_string()
                };
                let res = unwrap_backtest_result(py, &v, &name)?;
                dict.set_item(name, res)?;
            }
        }
        Ok(Self {
            data: dict.unbind(),
            benchmark: bm_val,
            benchmark_name: benchmark_name.to_string(),
            ledger_dsr: BTreeMap::new(),
        })
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        mapping_getitem(self.as_dict(py), key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self.as_dict(py), key)
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        mapping_len(self.as_dict(py))
    }

    fn __bool__(&self, py: Python<'_>) -> bool {
        mapping_bool(self.as_dict(py))
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_iter(self.as_dict(py))
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        mapping_richcmp(self.as_dict(py), other, op)
    }

    /// Return a dynamic view of the compared strategy names.
    fn keys(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_keys(self.as_dict(py))
    }

    /// Return a dynamic view of the compared `BacktestResult` values.
    fn values(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_values(self.as_dict(py))
    }

    /// Return a dynamic view of the compared `(name, result)` pairs.
    fn items(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_items(self.as_dict(py))
    }

    /// Return the `BacktestResult` for `key` if present, else `default`.
    #[pyo3(signature = (key, default=None))]
    fn get(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        default: Option<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        mapping_get(self.as_dict(py), key, default)
    }

    /// Return a shallow `dict` copy of this comparison's strategy entries.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        mapping_to_dict(self.as_dict(py))
    }

    /// Construct a `BacktestComparison` directly from a mapping of `BacktestResult` or `PipelineRun`
    /// objects without re-running backtests (`AF-101`).
    ///
    /// Entries that are `PipelineRun` (or expose `.backtest`) are unwrapped automatically;
    /// raises `ValueError` if `.backtest` is `None`.
    #[classmethod]
    #[pyo3(signature = (results, *, benchmark=None, benchmark_name="benchmark"))]
    fn from_results<'py>(
        _cls: &Bound<'py, PyType>,
        py: Python<'py>,
        results: &Bound<'py, PyAny>,
        benchmark: Option<&Bound<'py, PyAny>>,
        benchmark_name: &str,
    ) -> PyResult<Bound<'py, Self>> {
        let items = results.call_method0("items").map_err(|_| {
            PyTypeError::new_err(
                "BacktestComparison.from_results() results must be a Mapping[str, BacktestResult | PipelineRun]",
            )
        })?;
        let mut unwrapped = Vec::new();
        for entry in items.try_iter()? {
            let pair = entry?;
            let (k, v): (Bound<'py, PyAny>, Bound<'py, PyAny>) = pair.extract()?;
            let name = if let Ok(s) = k.extract::<String>() {
                s
            } else {
                k.str()?.to_string()
            };
            let res = unwrap_backtest_result(py, &v, &name)?;
            unwrapped.push((name, res));
        }
        let bm_opt = match benchmark {
            None => None,
            Some(bm_any) if bm_any.is_none() => None,
            Some(bm_any) => Some(unwrap_backtest_result(py, bm_any, benchmark_name)?.unbind()),
        };
        new_backtest_comparison(
            py,
            unwrapped,
            bm_opt,
            benchmark_name.to_string(),
            BTreeMap::new(),
        )
    }

    /// Optional benchmark `BacktestResult` attached to this comparison.
    #[getter]
    fn benchmark(&self, py: Python<'_>) -> Option<Py<PyBacktestResult>> {
        self.benchmark.as_ref().map(|b| b.clone_ref(py))
    }

    /// Display label for the attached benchmark curve.
    #[getter]
    fn benchmark_name(&self) -> &str {
        &self.benchmark_name
    }

    /// Build the aligned KPI comparison table (`detail="compact" | "pm"`).
    ///
    /// Parameters:
    /// - `window`: optional `(start, end)` date pair to slice all curves before summarizing.
    /// - `benchmark`: optional `BacktestResult` or `PipelineRun` override for excess/TE/IR & PM capture metrics.
    /// - `n_trials`: optional explicit trial count for single-batch Deflated Sharpe Ratio (`dsr`).
    /// - `rf`: optional annualized risk-free rate (float), per-period float sequence, or date-keyed mapping.
    /// - `detail`: `"compact"` (default) or `"pm"` (appends 11 PM tie-breaker columns plus `n_eff`/`dsr_cum` when recorded).
    /// - `as_polars`: return `polars.DataFrame` if `True`, else `pandas.DataFrame`.
    #[pyo3(signature = (*, window=None, benchmark=None, n_trials=None, rf=None, detail="compact", as_polars=false))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 BacktestComparison.summary_table mirrors multi-strategy table kwargs"
    )]
    fn summary_table<'py>(
        &self,
        py: Python<'py>,
        window: Option<&Bound<'py, PyAny>>,
        benchmark: Option<&Bound<'py, PyAny>>,
        n_trials: Option<usize>,
        rf: Option<&Bound<'py, PyAny>>,
        detail: &str,
        as_polars: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let table = self.build_table(py, window, benchmark, n_trials, rf, detail)?;
        let batch = comparison_table_to_record_batch(&table)?;
        if as_polars {
            record_batch_to_polars(py, batch)
        } else {
            record_batch_to_pandas(py, batch)
        }
    }

    /// Compute CSCV Probability of Backtest Overfitting (PBO) across compared strategies (AF-048).
    #[pyo3(signature = (*, n_subperiods=16, max_combos=2000, seed=42, rf=None, periods_per_year=252.0, window=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 BacktestComparison.pbo mirrors CSCV-PBO configuration kwargs"
    )]
    fn pbo<'py>(
        &self,
        py: Python<'py>,
        n_subperiods: i64,
        max_combos: i64,
        seed: u64,
        rf: Option<&Bound<'py, PyAny>>,
        periods_per_year: f64,
        window: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if n_subperiods < 2 || n_subperiods % 2 != 0 {
            return Err(PyValueError::new_err(format!(
                "n_subperiods must be an even integer >= 2 (got {n_subperiods})"
            )));
        }
        if max_combos < 1 {
            return Err(PyValueError::new_err(format!(
                "max_combos must be >= 1 (got {max_combos})"
            )));
        }
        if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "periods_per_year must be finite > 0.0 (got {periods_per_year})"
            )));
        }
        let n_sub_u = usize::try_from(n_subperiods)
            .map_err(|_| PyValueError::new_err("n_subperiods out of range"))?;
        let max_combos_u = usize::try_from(max_combos)
            .map_err(|_| PyValueError::new_err("max_combos out of range"))?;

        let (entries, _) = self.aligned_entries(py, window)?;
        if entries.len() < 2 {
            return Err(PyValueError::new_err(format!(
                "BacktestComparison.pbo requires at least 2 strategies (got {})",
                entries.len()
            )));
        }
        let mut metrics = Vec::with_capacity(entries.len());
        for (name, res) in &entries {
            let res_ref = res.borrow();
            metrics.push(backtest_metrics_from_dict(res_ref.as_dict(py), name)?);
        }
        let mut common_set: BTreeSet<&str> = metrics[0].dates.iter().map(String::as_str).collect();
        for m in &metrics[1..] {
            let cur: BTreeSet<&str> = m.dates.iter().map(String::as_str).collect();
            common_set.retain(|d| cur.contains(d));
        }
        let common_dates: Vec<String> = common_set.into_iter().map(str::to_string).collect();
        let rf_vec = extract_rf_per_period(rf, &common_dates, periods_per_year)?;
        let res = compute_backtest_comparison_pbo(
            &metrics,
            n_sub_u,
            max_combos_u,
            seed,
            &rf_vec,
            periods_per_year,
        );
        let d = PyDict::new(py);
        d.set_item("pbo", res.pbo)?;
        d.set_item("logit_median", res.logit_median)?;
        d.set_item("logit_mean", res.logit_mean)?;
        d.set_item("n_combos", res.n_combos)?;
        d.set_item("n_subperiods", res.n_subperiods)?;
        d.set_item("n_strategies", res.n_strategies)?;
        Ok(d)
    }

    /// Export the aligned multi-strategy comparison table as a `polars.DataFrame`.
    #[pyo3(signature = (*, window=None, benchmark=None, n_trials=None, rf=None, detail="compact"))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 BacktestComparison.to_polars mirrors summary_table kwargs"
    )]
    fn to_polars<'py>(
        &self,
        py: Python<'py>,
        window: Option<&Bound<'py, PyAny>>,
        benchmark: Option<&Bound<'py, PyAny>>,
        n_trials: Option<usize>,
        rf: Option<&Bound<'py, PyAny>>,
        detail: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.summary_table(py, window, benchmark, n_trials, rf, detail, true)
    }

    /// Export the aligned multi-strategy comparison table as a `pandas.DataFrame`.
    #[pyo3(signature = (*, window=None, benchmark=None, n_trials=None, rf=None, detail="compact"))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 BacktestComparison.to_pandas mirrors summary_table kwargs"
    )]
    fn to_pandas<'py>(
        &self,
        py: Python<'py>,
        window: Option<&Bound<'py, PyAny>>,
        benchmark: Option<&Bound<'py, PyAny>>,
        n_trials: Option<usize>,
        rf: Option<&Bound<'py, PyAny>>,
        detail: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.summary_table(py, window, benchmark, n_trials, rf, detail, false)
    }

    /// Render a zero-dependency Rust SVG/HTML overlaid NAV + drawdown comparison tearsheet.
    #[pyo3(signature = (*, title=None, window=None, interactive=false, save=None, width=1200, height=760))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 BacktestComparison.plot mirrors BacktestComparisonOptions rendering kwargs"
    )]
    fn plot(
        &self,
        py: Python<'_>,
        title: Option<String>,
        window: Option<&Bound<'_, PyAny>>,
        interactive: bool,
        save: Option<&Bound<'_, PyAny>>,
        width: u32,
        height: u32,
    ) -> PyResult<PyTearsheet> {
        let (entries, bm) = self.aligned_entries(py, window)?;
        let bm_name = &self.benchmark_name;
        let mut curves = Vec::with_capacity(entries.len() + usize::from(bm.is_some()));
        for (name, res) in &entries {
            let res_ref = res.borrow();
            curves.push(backtest_curve_from_dict(res_ref.as_dict(py), name, false)?);
        }
        if let Some(b) = &bm {
            let b_ref = b.borrow();
            curves.push(backtest_curve_from_dict(b_ref.as_dict(py), bm_name, true)?);
        }
        let opts = BacktestComparisonOptions {
            title,
            width,
            height,
        };
        let svg = render_cmp_svg(&curves, &opts).map_err(lab_err)?;
        let need_html = interactive
            || match save {
                Some(p) => path_is_html(py, p)?,
                None => false,
            };
        let html = if need_html {
            Some(render_cmp_html(&curves, &opts).map_err(lab_err)?)
        } else {
            None
        };
        let sheet = PyTearsheet {
            svg,
            html,
            interactive,
        };
        if let Some(p) = save {
            sheet.save(py, p)?;
        }
        Ok(sheet)
    }

    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        let table = self.build_table(py, None, None, None, None, "compact")?;
        Ok(render_backtest_comparison_html(&table))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let dict = self.as_dict(py);
        let bm = if self.benchmark.is_some() {
            format!("{:?}", self.benchmark_name)
        } else {
            "None".to_string()
        };
        Ok(format!(
            "BacktestComparison(n_strategies={}, benchmark={bm})",
            dict.len()
        ))
    }
}

pub(crate) fn new_backtest_comparison<'py>(
    py: Python<'py>,
    results: Vec<(String, Bound<'py, PyBacktestResult>)>,
    benchmark: Option<Py<PyBacktestResult>>,
    benchmark_name: String,
    ledger_dsr: BTreeMap<String, (f64, f64)>,
) -> PyResult<Bound<'py, PyBacktestComparison>> {
    let dict = PyDict::new(py);
    for (k, v) in results {
        dict.set_item(k, v)?;
    }
    Bound::new(
        py,
        PyBacktestComparison {
            data: dict.unbind(),
            benchmark,
            benchmark_name,
            ledger_dsr,
        },
    )
}
