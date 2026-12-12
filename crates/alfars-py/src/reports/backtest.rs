//! `BacktestResult` read-only `Mapping` container and single `#[pymethods]`
//! surface delegating Arrow `RecordBatch` and PM tearsheet builders to
//! `reports::backtest_helpers`.

use pyo3::basic::CompareOp;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyModule, PyString};

use alfars_diag::compute_drawdown;
use alfars_lab::execution::reports::{parse_ymd_dates, slice_backtest};
use alfars_lab::execution::tearsheet::{
    BacktestComparisonOptions, render_backtest_comparison_html as render_cmp_html,
    render_backtest_comparison_svg as render_cmp_svg,
};

use super::backtest_helpers::{
    backtest_curve_from_dict, backtest_metrics_from_dict, build_backtest_pandas_record_batch,
    build_backtest_record_batch, build_monthly_matrix_batch, build_periodic_table_batch,
    build_rolling_metrics_batch, extract_aligned_benchmark_returns, extract_rf_per_period,
    new_backtest_result_from_mapping, normalize_summary_in_dict,
};
use super::mapping::{
    extract_f64_vec, extract_string_vec, mapping_bool, mapping_contains, mapping_get,
    mapping_getitem, mapping_items, mapping_iter, mapping_keys, mapping_len, mapping_richcmp,
    mapping_to_dict, mapping_values, path_is_html, py_mapping_get_str, safe_float,
    update_dict_from_mapping,
};
use super::specs::PyTearsheet;
use crate::arrow_bridge::{record_batch_to_pandas, record_batch_to_polars};
use crate::conversions::{lab_err, normalize_date_iso, serde_to_py_dict};

/// Read-only `Mapping` backtest result returned by `lab.backtest(...)` and `lab.benchmark(...)`.
///
/// Key surfaces:
/// - Mapping keys: `dates`, `returns`, `nav`, `pnl`, `turnover`, `summary`, optional `cost`, `n_holdings`, `cash_ratio`.
/// - Quick properties: `.cagr`, `.sharpe`, `.max_drawdown`, `.metrics` / `.summary_dict()`.
/// - Analytics & exports: `.slice(start, end)`, `.to_polars()`, `.to_pandas()`, `.periodic_table(freq)`,
///   `.monthly_matrix()`, `.rolling_metrics(window)`, `.tearsheet(...)`, `.plot(...)`.
#[pyclass(name = "BacktestResult", mapping)]
pub(crate) struct PyBacktestResult {
    data: Py<PyDict>,
    #[pyo3(get, set)]
    _name: Option<String>,
    #[pyo3(get)]
    _booksize: f64,
    #[pyo3(get)]
    _compound: bool,
}

impl PyBacktestResult {
    pub(super) fn from_parts(
        data: Py<PyDict>,
        name: Option<String>,
        booksize: f64,
        compound: bool,
    ) -> Self {
        Self {
            data,
            _name: name,
            _booksize: booksize,
            _compound: compound,
        }
    }

    pub(crate) fn as_dict<'py>(&self, py: Python<'py>) -> &Bound<'py, PyDict> {
        self.data.bind(py)
    }

    pub(crate) fn set_name(slf: &Bound<'_, Self>, name: Option<String>) {
        slf.borrow_mut()._name = name;
    }

    pub(crate) fn getattr_name(&self) -> Option<String> {
        self._name.clone()
    }

    pub(crate) fn slice_inner<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        start: &Bound<'py, PyAny>,
        end: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        let (dict, name_clone, compound) = {
            let r = slf.borrow();
            (r.as_dict(py).clone(), r._name.clone(), r._compound)
        };
        let dates = extract_string_vec(&dict, "dates")?;
        if dates.is_empty() {
            return Err(PyValueError::new_err(
                "cannot slice an empty BacktestResult",
            ));
        }
        let start_iso = normalize_date_iso(start, "start")?;
        let end_iso_owned = match end {
            Some(e) => Some(normalize_date_iso(e, "end")?),
            None => None,
        };
        let nav = extract_f64_vec(&dict, "nav")?;
        let returns = extract_f64_vec(&dict, "returns")?;
        let pnl = extract_f64_vec(&dict, "pnl")?;
        let turnover = extract_f64_vec(&dict, "turnover")?;

        let sliced = slice_backtest(
            &dates,
            &nav,
            &returns,
            &pnl,
            &turnover,
            &start_iso,
            end_iso_owned.as_deref(),
            compound,
        )
        .map_err(PyValueError::new_err)?;

        let out_dict = PyDict::new(py);
        out_dict.set_item("dates", &sliced.dates)?;
        out_dict.set_item("returns", &sliced.returns)?;
        out_dict.set_item("nav", &sliced.nav)?;
        out_dict.set_item("pnl", &sliced.pnl)?;
        out_dict.set_item("turnover", &sliced.turnover)?;

        let summary_dict = PyDict::new(py);
        summary_dict.set_item("active_days", sliced.summary.active_days)?;
        summary_dict.set_item("total_return", sliced.summary.total_return)?;
        summary_dict.set_item("ann_return", sliced.summary.ann_return)?;
        summary_dict.set_item("ann_vol", sliced.summary.ann_vol)?;
        summary_dict.set_item("sharpe", sliced.summary.sharpe)?;
        summary_dict.set_item("max_drawdown", sliced.summary.max_drawdown)?;
        summary_dict.set_item("calmar", sliced.summary.calmar)?;
        summary_dict.set_item("avg_daily_turnover", sliced.summary.avg_daily_turnover)?;
        summary_dict.set_item("avg_daily_turnover_2way", sliced.avg_daily_turnover_2way)?;
        summary_dict.set_item("avg_daily_turnover_1way", sliced.avg_daily_turnover_1way)?;
        summary_dict.set_item("ann_turnover", sliced.summary.ann_turnover)?;
        summary_dict.set_item("holding_share", PyDict::new(py))?;
        out_dict.set_item("summary", summary_dict)?;

        let cache_hit = dict
            .get_item("cache_hit")?
            .unwrap_or_else(|| PyBool::new(py, false).to_owned().into_any());
        let turnover_convention = dict
            .get_item("turnover_convention")?
            .unwrap_or_else(|| PyString::new(py, "two_sided").into_any());
        out_dict.set_item("cache_hit", cache_hit)?;
        out_dict.set_item("turnover_convention", turnover_convention)?;

        for opt_key in ["cost", "n_holdings", "cash_ratio"] {
            if let Some(val) = dict.get_item(opt_key)?
                && let Ok(list) = val.cast::<PyList>()
            {
                let sub = PyList::empty(py);
                let end_bound = (sliced.i1 + 1).min(list.len());
                if sliced.i0 < end_bound {
                    for idx in sliced.i0..end_bound {
                        sub.append(list.get_item(idx)?)?;
                    }
                }
                out_dict.set_item(opt_key, sub)?;
            }
        }
        Bound::new(
            py,
            PyBacktestResult {
                data: out_dict.unbind(),
                _name: name_clone,
                _booksize: 1.0,
                _compound: compound,
            },
        )
    }
}

#[pymethods]
impl PyBacktestResult {
    #[new]
    #[pyo3(signature = (data=None, *, name=None, booksize=1.0, compound=true))]
    fn new(
        py: Python<'_>,
        data: Option<&Bound<'_, PyAny>>,
        name: Option<String>,
        booksize: f64,
        compound: bool,
    ) -> PyResult<Self> {
        let dict = PyDict::new(py);
        if let Some(src) = data {
            update_dict_from_mapping(&dict, src)?;
        }
        normalize_summary_in_dict(&dict)?;
        Ok(Self {
            data: dict.unbind(),
            _name: name,
            _booksize: booksize,
            _compound: compound,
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

    /// Return a dynamic view of the backtest result's keys.
    fn keys(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_keys(self.as_dict(py))
    }

    /// Return a dynamic view of the backtest result's values.
    fn values(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_values(self.as_dict(py))
    }

    /// Return a dynamic view of the backtest result's `(key, value)` pairs.
    fn items(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_items(self.as_dict(py))
    }

    /// Return the value for `key` if present, else `default`.
    #[pyo3(signature = (key, default=None))]
    fn get(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        default: Option<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        mapping_get(self.as_dict(py), key, default)
    }

    /// Return a shallow `dict` copy of this backtest result's entries.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        mapping_to_dict(self.as_dict(py))
    }

    /// Slice NAV/returns/turnover onto `[start, end]`, re-normalize NAV to 1.0,
    /// and recompute summary KPIs via Rust `t2_weights::summarize_backtest_series`.
    #[pyo3(signature = (start, end=None))]
    fn slice<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        start: &Bound<'py, PyAny>,
        end: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        Self::slice_inner(slf, py, start, end)
    }

    /// Return NAV as a `pandas.Series` indexed by ISO trade date.
    fn nav_series<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let dict = self.as_dict(py);
        let series_name = self._name.clone().unwrap_or_else(|| "nav".to_string());
        let dates = extract_string_vec(dict, "dates")?;
        let nav = extract_f64_vec(dict, "nav")?;
        let pd = PyModule::import(py, "pandas")?;
        let idx_kwargs = PyDict::new(py);
        idx_kwargs.set_item("name", "trade_date")?;
        let index = pd.getattr("Index")?.call((dates,), Some(&idx_kwargs))?;
        let s_kwargs = PyDict::new(py);
        s_kwargs.set_item("index", index)?;
        s_kwargs.set_item("name", series_name)?;
        s_kwargs.set_item("dtype", "float64")?;
        pd.getattr("Series")?.call((nav,), Some(&s_kwargs))
    }

    /// Return underwater drawdown (`nav / running_peak - 1.0`) as a `pandas.Series`.
    fn drawdown_series<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let dict = self.as_dict(py);
        let base_name = self._name.clone().unwrap_or_else(|| "strategy".to_string());
        let dates = extract_string_vec(dict, "dates")?;
        let nav = extract_f64_vec(dict, "nav")?;
        let dd = compute_drawdown(&nav);
        let pd = PyModule::import(py, "pandas")?;
        let idx_kwargs = PyDict::new(py);
        idx_kwargs.set_item("name", "trade_date")?;
        let index = pd.getattr("Index")?.call((dates,), Some(&idx_kwargs))?;
        let s_kwargs = PyDict::new(py);
        s_kwargs.set_item("index", index)?;
        s_kwargs.set_item("name", format!("{base_name}_dd"))?;
        s_kwargs.set_item("dtype", "float64")?;
        pd.getattr("Series")?.call((dd,), Some(&s_kwargs))
    }

    /// Convert daily time-series (`trade_date`, `nav`, `return`, `drawdown`, `turnover`,
    /// `turnover_1way`, `turnover_2way`, plus optional `cost`, `n_holdings`, `cash_ratio`)
    /// to `polars.DataFrame` via the zero-copy Arrow C Data Interface (`AF-157`).
    ///
    /// Turnover convention: `turnover` is 2-way (`sum |Δw|`), `turnover_2way == turnover`,
    /// and `turnover_1way == 0.5 * turnover_2way`.
    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let batch = build_backtest_record_batch(self.as_dict(py))?;
        record_batch_to_polars(py, batch)
    }

    #[pyo3(signature = (*, name, is_benchmark=false))]
    fn _to_curve_dict<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        is_benchmark: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let curve = backtest_curve_from_dict(self.as_dict(py), name, is_benchmark)?;
        let d = PyDict::new(py);
        d.set_item("name", curve.name)?;
        d.set_item("dates", curve.dates)?;
        d.set_item("nav", curve.nav)?;
        d.set_item("sharpe", curve.sharpe)?;
        d.set_item("ann_return", curve.ann_return)?;
        d.set_item("max_drawdown", curve.max_drawdown)?;
        d.set_item("is_benchmark", curve.is_benchmark)?;
        Ok(d)
    }

    /// Render a native zero-matplotlib Rust SVG/HTML NAV + Drawdown tearsheet.
    #[pyo3(signature = (*, benchmark=None, title=None, interactive=false, save=None, width=1200, height=760))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 BacktestResult.plot mirrors BacktestComparisonOptions rendering kwargs"
    )]
    fn plot(
        &self,
        py: Python<'_>,
        benchmark: Option<&Bound<'_, PyAny>>,
        title: Option<String>,
        interactive: bool,
        save: Option<&Bound<'_, PyAny>>,
        width: u32,
        height: u32,
    ) -> PyResult<PyTearsheet> {
        let self_name = self._name.clone().unwrap_or_else(|| "Strategy".to_string());
        let mut curves = vec![backtest_curve_from_dict(
            self.as_dict(py),
            &self_name,
            false,
        )?];
        if let Some(bm_any) = benchmark {
            if let Ok(bm_bound) = bm_any.cast::<PyBacktestResult>() {
                let bm_ref = bm_bound.borrow();
                let bm_name = bm_ref
                    ._name
                    .clone()
                    .unwrap_or_else(|| "Benchmark".to_string());
                curves.push(backtest_curve_from_dict(
                    bm_ref.as_dict(py),
                    &bm_name,
                    true,
                )?);
            } else {
                let wrapped = new_backtest_result_from_mapping(py, bm_any, None, 1.0, true)?;
                let bm_ref = wrapped.borrow();
                curves.push(backtest_curve_from_dict(
                    bm_ref.as_dict(py),
                    "Benchmark",
                    true,
                )?);
            }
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

    #[getter]
    fn cagr(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        let dict = self.as_dict(py);
        Ok(dict
            .get_item("summary")?
            .and_then(|s| safe_float(py_mapping_get_str(&s, "ann_return").ok().flatten())))
    }

    #[getter]
    fn sharpe(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        let dict = self.as_dict(py);
        Ok(dict
            .get_item("summary")?
            .and_then(|s| safe_float(py_mapping_get_str(&s, "sharpe").ok().flatten())))
    }

    #[getter]
    fn max_drawdown(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        let dict = self.as_dict(py);
        Ok(dict
            .get_item("summary")?
            .and_then(|s| safe_float(py_mapping_get_str(&s, "max_drawdown").ok().flatten())))
    }

    /// Compact summary dict excluding verbose per-symbol `holding_share` maps (AF-045).
    #[getter]
    fn metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.summary_dict(py)
    }

    /// Return a compact copy of `self['summary']` without per-symbol `holding_share` spam (AF-045).
    fn summary_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = self.as_dict(py);
        let out = PyDict::new(py);
        if let Some(summary) = dict.get_item("summary")?
            && let Ok(items) = summary.call_method0("items")
        {
            for entry in items.try_iter()? {
                let (k, v): (Bound<'py, PyAny>, Bound<'py, PyAny>) = entry?.extract()?;
                if let Ok(ks) = k.extract::<String>()
                    && ks == "holding_share"
                {
                    continue;
                }
                out.set_item(k, v)?;
            }
        }
        Ok(out)
    }

    /// Convert daily time-series to `pandas.DataFrame`, preserving legacy columns
    /// (`date`, `returns`, `nav`, `pnl`, `turnover`, `drawdown`) alongside harmonized
    /// columns (`trade_date`, `return`, `turnover_1way`, `turnover_2way`, plus optional
    /// `cost`, `n_holdings`, `cash_ratio`) (`AF-157`).
    ///
    /// Turnover convention: `turnover` is 2-way (`sum |Δw|`), `turnover_2way == turnover`,
    /// and `turnover_1way == 0.5 * turnover_2way`.
    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let batch = build_backtest_pandas_record_batch(self.as_dict(py))?;
        record_batch_to_pandas(py, batch)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let dict = self.as_dict(py);
        let name = self
            ._name
            .clone()
            .unwrap_or_else(|| "BacktestResult".to_string());
        let dates = extract_string_vec(dict, "dates").unwrap_or_default();
        let n = dates.len();
        let start = dates.first().map(String::as_str).unwrap_or("");
        let end = dates.last().map(String::as_str).unwrap_or("");
        let cagr = self.cagr(py)?.unwrap_or(f64::NAN);
        let sh = self.sharpe(py)?.unwrap_or(f64::NAN);
        let mdd = self.max_drawdown(py)?.unwrap_or(f64::NAN);
        Ok(format!(
            "BacktestResult(name={name:?}, dates={n} [{start}..{end}], cagr={:.2}%, sharpe={:.2}, mdd={:.2}%)",
            cagr * 100.0,
            sh,
            mdd * 100.0,
        ))
    }

    /// Compute periodic (`freq="M" | "W" | "Y"`) return, vol, MDD, turnover, and optional benchmark-active table (`AF-061`).
    #[pyo3(signature = (freq="M", *, benchmark=None, periods_per_year=252.0, as_polars=false))]
    fn periodic_table<'py>(
        &self,
        py: Python<'py>,
        freq: &str,
        benchmark: Option<&Bound<'py, PyAny>>,
        periods_per_year: f64,
        as_polars: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let batch =
            build_periodic_table_batch(py, self.as_dict(py), freq, benchmark, periods_per_year)?;
        if as_polars {
            record_batch_to_polars(py, batch)
        } else {
            record_batch_to_pandas(py, batch)
        }
    }

    /// Compute calendar Year x Month return matrix with `YTD` column (`AF-061`).
    #[pyo3(signature = (*, as_polars=false))]
    fn monthly_matrix<'py>(&self, py: Python<'py>, as_polars: bool) -> PyResult<Bound<'py, PyAny>> {
        let batch = build_monthly_matrix_batch(self.as_dict(py))?;
        if as_polars {
            record_batch_to_polars(py, batch)
        } else {
            record_batch_to_pandas(py, batch)
        }
    }

    /// Compute rolling return, volatility, Sharpe, MDD, and optional benchmark active/IR/beta series (`AF-061`).
    #[pyo3(signature = (window=63, *, benchmark=None, rf=None, periods_per_year=252.0, as_polars=false))]
    fn rolling_metrics<'py>(
        &self,
        py: Python<'py>,
        window: i64,
        benchmark: Option<&Bound<'py, PyAny>>,
        rf: Option<&Bound<'py, PyAny>>,
        periods_per_year: f64,
        as_polars: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let batch = build_rolling_metrics_batch(
            py,
            self.as_dict(py),
            window,
            benchmark,
            rf,
            periods_per_year,
        )?;
        if as_polars {
            record_batch_to_polars(py, batch)
        } else {
            record_batch_to_pandas(py, batch)
        }
    }

    /// Compute a comprehensive institutional PM tearsheet dict (`AF-061`).
    ///
    /// Returns tail-risk (`cvar_95`, `skew`, `kurtosis`), drawdown (`max_underwater_days`),
    /// fragility (`ex_best_n_sharpe`), cash/turnover efficiency (`cash_p90`, `ret_per_turnover_bps`),
    /// and optional benchmark attribution (`beta`, `jensen_alpha_ann`, `up_capture_monthly`,
    /// `down_capture_monthly`, `monthly_active_win_rate`).
    #[pyo3(signature = (*, benchmark=None, rf=None, ex_best_days=5, rolling_window=63, periods_per_year=252.0))]
    fn tearsheet<'py>(
        &self,
        py: Python<'py>,
        benchmark: Option<&Bound<'py, PyAny>>,
        rf: Option<&Bound<'py, PyAny>>,
        ex_best_days: i64,
        rolling_window: i64,
        periods_per_year: f64,
    ) -> PyResult<Py<PyAny>> {
        if ex_best_days < 0 {
            return Err(PyValueError::new_err(format!(
                "ex_best_days must be >= 0 (got {ex_best_days})"
            )));
        }
        if rolling_window < 2 {
            return Err(PyValueError::new_err(format!(
                "rolling_window must be >= 2 (got {rolling_window})"
            )));
        }
        if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "periods_per_year must be finite > 0.0 (got {periods_per_year})"
            )));
        }
        let ex_best_u = usize::try_from(ex_best_days)
            .map_err(|_| PyValueError::new_err("ex_best_days out of range"))?;
        let roll_u = usize::try_from(rolling_window)
            .map_err(|_| PyValueError::new_err("rolling_window out of range"))?;
        let dict = self.as_dict(py);
        let metrics = backtest_metrics_from_dict(dict, "Strategy")?;
        let naive_dates = parse_ymd_dates(&metrics.dates);
        let bm_aligned = extract_aligned_benchmark_returns(py, &metrics.dates, benchmark)?;
        let rf_vec = extract_rf_per_period(rf, &metrics.dates, periods_per_year)?;
        let input = alfars_diag::tearsheet_metrics::BacktestSeriesInput {
            dates: &naive_dates,
            returns: &metrics.returns,
            turnover_1way: metrics.turnover_1way_series.as_deref(),
            cash_ratio: metrics.cash_ratio_series.as_deref(),
            n_holdings: metrics.n_holdings_series.as_deref(),
        };
        let ts = alfars_diag::tearsheet_metrics::compute_pm_tearsheet(
            &input,
            bm_aligned.as_deref(),
            &rf_vec,
            ex_best_u,
            roll_u,
            periods_per_year,
        );
        serde_to_py_dict(py, &ts)
    }
}
