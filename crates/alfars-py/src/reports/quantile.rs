//! Quantile backtest report containers (`QuantileReport`, `QuantileReportCollection`)
//! and scoreboard Arrow `RecordBatch` conversion helpers.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use pyo3::basic::CompareOp;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use alfars_lab::execution::reports::{
    QuantileFactorInput, QuantileScoreboardTable, build_quantile_scoreboard_ext,
    render_quantile_scoreboard_html,
};
use alfars_lab::execution::tearsheet::{
    TearsheetOptions, render_quantile_tearsheet_html, render_quantile_tearsheet_svg,
};

use super::mapping::{
    mapping_bool, mapping_contains, mapping_get, mapping_getitem, mapping_items, mapping_iter,
    mapping_keys, mapping_len, mapping_richcmp, mapping_to_dict, mapping_values, path_is_html,
    py_mapping_get_str, safe_float, update_dict_from_mapping,
};
use super::specs::PyTearsheet;
use crate::arrow_bridge::{record_batch_to_pandas, record_batch_to_polars};
use crate::conversions::{extract_tearsheet_data, lab_err, normalize_date_iso, resolve_ic_source};

/// Read-only `Mapping` quantile backtest report returned by `lab.backtest_quantiles(...)`.
///
/// Key fields:
/// - `rank_ic_open`, `rank_ic_vwap`, `rank_ic_close`: cross-sectional RankIC summaries
///   (including `mean_rank_ic`, `ann_icir`, `t_stat`, `t_stat_hac`, `p_value`, `positive_ic_rate`).
/// - `ic_decay`: optional multi-horizon RankIC map `{h: {'horizon', 'open', 'vwap', 'close'}}`.
/// - `deciles` / `quantiles`: per-quantile (`Q1..Q{groups}`) net backtest summaries.
/// - `top_minus_bottom_net`, `top_minus_bottom_gross`, `decile_geometry`, `rank_autocorr`.
/// - `execution`: execution basis (`"open"` | `"vwap"` | `"close"`).
/// - `.plot(...)`: zero-dependency Rust SVG/HTML 3-panel factor tearsheet.
#[pyclass(name = "QuantileReport", mapping)]
pub(crate) struct PyQuantileReport {
    data: Py<PyDict>,
    #[pyo3(get, set)]
    _oos_start: Option<String>,
}

impl PyQuantileReport {
    pub(crate) fn as_dict<'py>(&self, py: Python<'py>) -> &Bound<'py, PyDict> {
        self.data.bind(py)
    }
}

#[pymethods]
impl PyQuantileReport {
    #[new]
    #[pyo3(signature = (data=None, *, oos_start=None))]
    fn new(
        py: Python<'_>,
        data: Option<&Bound<'_, PyAny>>,
        oos_start: Option<String>,
    ) -> PyResult<Self> {
        let dict = PyDict::new(py);
        if let Some(src) = data {
            update_dict_from_mapping(&dict, src)?;
        }
        Ok(Self {
            data: dict.unbind(),
            _oos_start: oos_start,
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

    /// Return a dynamic view of the report's keys.
    fn keys(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_keys(self.as_dict(py))
    }

    /// Return a dynamic view of the report's values.
    fn values(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_values(self.as_dict(py))
    }

    /// Return a dynamic view of the report's `(key, value)` pairs.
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

    /// Return a shallow `dict` copy of this report's entries.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        mapping_to_dict(self.as_dict(py))
    }

    /// Render a zero-dependency Rust SVG/HTML 3-panel factor tearsheet (`AF-098`).
    ///
    /// Parameters:
    /// - `ic_source`: `"auto"` (matches `report['execution']`, default) | `"open"` | `"vwap"` | `"close"`.
    /// - `invert`: `bool` or `"causal"` (flips sign based on IS RankIC sign).
    /// - `oos_start`: optional date marker drawn as a vertical split line.
    #[pyo3(signature = (
        title=None,
        *,
        ic_source="auto",
        invert=None,
        oos_start=None,
        interactive=false,
        save=None,
        width=1200,
        height=1060,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 QuantileReport.plot mirrors TearsheetOptions rendering kwargs"
    )]
    fn plot(
        &self,
        py: Python<'_>,
        title: Option<String>,
        ic_source: &str,
        invert: Option<&Bound<'_, PyAny>>,
        oos_start: Option<&Bound<'_, PyAny>>,
        interactive: bool,
        save: Option<&Bound<'_, PyAny>>,
        width: u32,
        height: u32,
    ) -> PyResult<PyTearsheet> {
        let dict = self.as_dict(py);
        if !dict.contains("series_dates")? {
            return Err(PyValueError::new_err(
                "QuantileReport.plot() requires time-series output; \
                 call lab.backtest_quantiles(..., return_series=True)",
            ));
        }

        let eff_ic_source = resolve_ic_source(dict.as_any(), ic_source)?;
        let eff_invert = match invert {
            None => false,
            Some(obj) if obj.is_instance_of::<PyString>() => {
                let s: String = obj.extract()?;
                if s == "causal" {
                    let mut chosen: Option<bool> = None;
                    if let Some(causal) = dict.get_item("causal_summary")?
                        && let Ok(causal_dict) = causal.cast::<PyDict>()
                        && let Some(v) = causal_dict.get_item("is_mean_rank_ic_vwap")?
                        && let Ok(f) = v.extract::<f64>()
                    {
                        chosen = Some(f < 0.0);
                    }
                    match chosen {
                        Some(flag) => flag,
                        None => {
                            let ic_key = match eff_ic_source {
                                "open" => "rank_ic_open",
                                "close" => "rank_ic_close",
                                _ => "rank_ic_vwap",
                            };
                            if let Some(ic_block) = dict.get_item(ic_key)?
                                && let Ok(ic_dict) = ic_block.cast::<PyDict>()
                            {
                                let mean_ic = ic_dict
                                    .get_item("mean_rank_ic")?
                                    .and_then(|v| v.extract::<f64>().ok())
                                    .unwrap_or(0.0);
                                mean_ic < 0.0
                            } else {
                                false
                            }
                        }
                    }
                } else {
                    return Err(PyValueError::new_err(format!(
                        "invert must be bool or 'causal' (got {s:?})"
                    )));
                }
            }
            Some(obj) => obj.is_truthy()?,
        };

        let eff_oos = match oos_start {
            Some(v) => Some(normalize_date_iso(v, "oos_start")?),
            None => self._oos_start.clone(),
        };

        let data = extract_tearsheet_data(dict, eff_ic_source)?;
        let opts = TearsheetOptions {
            title,
            ic_source: eff_ic_source.to_string(),
            invert: eff_invert,
            oos_start: eff_oos,
            width,
            height,
        };
        let svg = render_quantile_tearsheet_svg(&data, &opts).map_err(lab_err)?;
        let need_html = interactive
            || match save {
                Some(p) => path_is_html(py, p)?,
                None => false,
            };
        let html = if need_html {
            Some(render_quantile_tearsheet_html(&data, &opts).map_err(lab_err)?)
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

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let dict = self.as_dict(py);
        let exec = dict
            .get_item("execution")?
            .and_then(|v| v.extract::<String>().ok())
            .unwrap_or_else(|| "unknown".to_string());
        let oos = match self._oos_start.as_deref() {
            Some(v) => format!("{v:?}"),
            None => "None".to_string(),
        };
        Ok(format!(
            "QuantileReport(execution={exec:?}, keys={}, oos_start={oos})",
            dict.len()
        ))
    }
}

fn extract_quantile_inputs(
    dict: &Bound<'_, PyDict>,
    ic_source: &str,
    cum_fdr: &BTreeMap<String, (f64, f64)>,
) -> PyResult<Vec<QuantileFactorInput>> {
    if !matches!(ic_source, "auto" | "open" | "vwap" | "close") {
        return Err(PyValueError::new_err(format!(
            "ic_source must be 'auto', 'open', 'vwap', or 'close' (got {ic_source:?})"
        )));
    }

    let mut inputs = Vec::with_capacity(dict.len());
    for (k, rep) in dict.iter() {
        let name = if let Ok(s) = k.extract::<String>() {
            s
        } else {
            k.str()?.to_string()
        };

        let eff_src = resolve_ic_source(&rep, ic_source)?;
        let ic_key = match eff_src {
            "open" => "rank_ic_open",
            "close" => "rank_ic_close",
            _ => "rank_ic_vwap",
        };

        let ic_block = py_mapping_get_str(&rep, ic_key)?;
        let (mean_ic, ann_icir, hac_t, win_rate, has_oos, is_ic, oos_ic) = match &ic_block {
            Some(b) => {
                let is_s = py_mapping_get_str(b, "is_summary")?;
                let oos_s = py_mapping_get_str(b, "oos_summary")?;
                let has_oos = is_s.is_some() || oos_s.is_some();
                let is_ic = match &is_s {
                    Some(s) => safe_float(py_mapping_get_str(s, "mean_rank_ic")?),
                    None => None,
                };
                let oos_ic = match &oos_s {
                    Some(s) => safe_float(py_mapping_get_str(s, "mean_rank_ic")?),
                    None => None,
                };
                (
                    safe_float(py_mapping_get_str(b, "mean_rank_ic")?),
                    safe_float(py_mapping_get_str(b, "ann_icir")?),
                    safe_float(py_mapping_get_str(b, "t_stat_hac")?),
                    safe_float(py_mapping_get_str(b, "positive_ic_rate")?),
                    has_oos,
                    is_ic,
                    oos_ic,
                )
            }
            None => (None, None, None, None, false, None, None),
        };

        let mut ic_decay = BTreeMap::new();
        if let Some(decay) = py_mapping_get_str(&rep, "ic_decay")?
            && let Ok(items) = decay.call_method0("items")
        {
            for entry in items.try_iter()? {
                let pair = entry?;
                let (hk, hv): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
                let horizon = hk.extract::<i64>().ok().or_else(|| {
                    hk.extract::<String>()
                        .ok()
                        .and_then(|s| s.parse::<i64>().ok())
                });
                if let Some(h) = horizon {
                    let src_entry = py_mapping_get_str(&hv, eff_src)?;
                    let val = match &src_entry {
                        Some(se) => safe_float(py_mapping_get_str(se, "mean_rank_ic")?),
                        None => None,
                    };
                    ic_decay.insert(h, val);
                }
            }
        }

        let ls = py_mapping_get_str(&rep, "top_minus_bottom_net")?;
        let (ls_ann_ret, ls_sharpe, ls_mdd) = match &ls {
            Some(l) => (
                safe_float(py_mapping_get_str(l, "ann_return")?),
                safe_float(py_mapping_get_str(l, "sharpe")?),
                safe_float(py_mapping_get_str(l, "max_drawdown")?),
            ),
            None => (None, None, None),
        };

        // AF-045 / AF-098: extract top-quantile (long leg, highest Q{k}) stats for long-only QRs
        let (top_ann_ret, top_sharpe, top_mdd) = {
            let decs = py_mapping_get_str(&rep, "deciles")?
                .or(py_mapping_get_str(&rep, "quantiles")?)
                .or(py_mapping_get_str(&rep, "groups")?);
            let mut best_q: Option<(i64, Bound<'_, PyAny>)> = None;
            if let Some(d_obj) = decs
                && let Ok(items) = d_obj.call_method0("items")
            {
                for entry in items.try_iter()? {
                    let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
                    let ks = k.str()?.to_string();
                    if let Some(num_s) = ks.strip_prefix('Q').or_else(|| ks.strip_prefix('q'))
                        && let Ok(num) = num_s.parse::<i64>()
                        && best_q.as_ref().is_none_or(|(b, _)| num > *b)
                    {
                        best_q = Some((num, v));
                    }
                }
            }
            match best_q {
                Some((_, top_v)) => {
                    let src = py_mapping_get_str(&top_v, "net")?.unwrap_or(top_v);
                    (
                        safe_float(py_mapping_get_str(&src, "ann_return")?),
                        safe_float(py_mapping_get_str(&src, "sharpe")?),
                        safe_float(py_mapping_get_str(&src, "max_drawdown")?),
                    )
                }
                None => (None, None, None),
            }
        };

        let geom_full = match py_mapping_get_str(&rep, "decile_geometry")? {
            Some(g) => py_mapping_get_str(&g, "full")?,
            None => None,
        };
        let (mono, has_mr, mr_pvalue) = match &geom_full {
            Some(gf) => {
                let mr_raw = py_mapping_get_str(gf, "mr_pvalue")?;
                let has_mr = mr_raw.is_some();
                (
                    safe_float(py_mapping_get_str(gf, "spearman_mono")?),
                    has_mr,
                    safe_float(mr_raw),
                )
            }
            None => (None, false, None),
        };

        let ac = py_mapping_get_str(&rep, "rank_autocorr")?;
        let rank_autocorr = match &ac {
            Some(a) => {
                let m = py_mapping_get_str(a, "mean")?;
                if m.is_some() {
                    safe_float(m)
                } else {
                    safe_float(py_mapping_get_str(a, "lag_1_mean")?)
                }
            }
            None => None,
        };

        let (bh_q_cum, by_q_cum) = cum_fdr
            .get(&name)
            .map(|&(bh, by)| (Some(bh), Some(by)))
            .unwrap_or((None, None));

        inputs.push(QuantileFactorInput {
            factor: name,
            mean_ic,
            ann_icir,
            hac_t,
            win_rate,
            has_oos,
            is_ic,
            oos_ic,
            ic_decay,
            ls_ann_ret,
            ls_sharpe,
            ls_mdd,
            top_ann_ret,
            top_sharpe,
            top_mdd,
            mono,
            has_mr,
            mr_pvalue,
            rank_autocorr,
            bh_q_cum,
            by_q_cum,
        });
    }
    Ok(inputs)
}

fn quantile_table_to_record_batch(table: &QuantileScoreboardTable) -> PyResult<RecordBatch> {
    let mut fields: Vec<Field> = Vec::with_capacity(table.columns.len());
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(table.columns.len());
    for col in &table.columns {
        if col == "factor" {
            fields.push(Field::new(col, DataType::Utf8, false));
            let arr = StringArray::from_iter_values(table.rows.iter().map(|r| r.factor.as_str()));
            arrays.push(Arc::new(arr));
        } else {
            fields.push(Field::new(col, DataType::Float64, true));
            let arr: Float64Array = table
                .rows
                .iter()
                .map(|r| r.values.get(col).copied().flatten())
                .collect();
            arrays.push(Arc::new(arr));
        }
    }
    let schema = Arc::new(Schema::new(fields));
    RecordBatch::try_new(schema, arrays)
        .map_err(|e| PyValueError::new_err(format!("failed to build scoreboard RecordBatch: {e}")))
}

/// Read-only `Mapping` collection of `QuantileReport` objects returned by `lab.backtest_quantiles_many(...)`.
///
/// Key surfaces:
/// - `.summary_table(...)`, `.to_polars(...)`, `.to_pandas(...)`: RankIC/ICIR/HAC-t/p-value/BH-FDR
///   scoreboard (plus cumulative `bh_q_cum`/`by_q_cum` when `TrialLedgerConfig(mode="record")` is active).
/// - `ic_source`: `"auto"` (default; aligns with each report's `execution`) | `"open"` | `"vwap"` | `"close"`.
/// - `alternative`: `"two-sided"` (default) | `"greater"` (one-sided directional BH-FDR, `AF-098`).
/// - `.top(k=1, ...)`: select top-`k` factors by scoreboard metric.
/// - `.failures`: `dict[str, str]` of isolated per-factor errors when `ignore_failures=True` (`AF-097`).
#[pyclass(name = "QuantileReportCollection", mapping)]
pub(crate) struct PyQuantileReportCollection {
    data: Py<PyDict>,
    failures: BTreeMap<String, String>,
    cum_fdr: BTreeMap<String, (f64, f64)>,
}

impl PyQuantileReportCollection {
    pub(crate) fn as_dict<'py>(&self, py: Python<'py>) -> &Bound<'py, PyDict> {
        self.data.bind(py)
    }
}

#[pymethods]
impl PyQuantileReportCollection {
    #[new]
    #[pyo3(signature = (data=None))]
    fn new(py: Python<'_>, data: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let dict = PyDict::new(py);
        if let Some(src) = data {
            update_dict_from_mapping(&dict, src)?;
        }
        Ok(Self {
            data: dict.unbind(),
            failures: BTreeMap::new(),
            cum_fdr: BTreeMap::new(),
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

    /// Return a dynamic view of the collection's factor names.
    fn keys(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_keys(self.as_dict(py))
    }

    /// Return a dynamic view of the collection's `QuantileReport` values.
    fn values(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_values(self.as_dict(py))
    }

    /// Return a dynamic view of the collection's `(name, report)` pairs.
    fn items(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_items(self.as_dict(py))
    }

    /// Return the report for `key` if present, else `default`.
    #[pyo3(signature = (key, default=None))]
    fn get(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        default: Option<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        mapping_get(self.as_dict(py), key, default)
    }

    /// Return a shallow `dict` copy of this collection's entries.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        mapping_to_dict(self.as_dict(py))
    }

    /// Per-factor error messages isolated when `ignore_failures=True` (`AF-097`).
    #[getter]
    fn failures<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.failures {
            d.set_item(k, v)?;
        }
        Ok(d)
    }

    /// Build a sorted factor scoreboard DataFrame (`ic_source="auto"|"open"|"vwap"|"close"`, `alternative="two-sided"|"greater"`).
    ///
    /// Note: cumulative `bh_q_cum`/`by_q_cum` columns use conservative two-sided `TrialLedger` p-values even when `alternative="greater"`.
    #[pyo3(signature = (*, ic_source="auto", sort_by="ann_icir", ascending=false, by_abs=false, alternative="two-sided", as_polars=false))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 QuantileReportCollection.summary_table mirrors scoreboard filter/sort kwargs"
    )]
    fn summary_table<'py>(
        &self,
        py: Python<'py>,
        ic_source: &str,
        sort_by: &str,
        ascending: bool,
        by_abs: bool,
        alternative: &str,
        as_polars: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let inputs = extract_quantile_inputs(self.as_dict(py), ic_source, &self.cum_fdr)?;
        let table = build_quantile_scoreboard_ext(&inputs, sort_by, ascending, by_abs, alternative)
            .map_err(PyValueError::new_err)?;
        let batch = quantile_table_to_record_batch(&table)?;
        if as_polars {
            record_batch_to_polars(py, batch)
        } else {
            record_batch_to_pandas(py, batch)
        }
    }

    /// Export the factor scoreboard as a `polars.DataFrame`.
    #[pyo3(signature = (*, ic_source="auto", sort_by="ann_icir", ascending=false, by_abs=false, alternative="two-sided"))]
    fn to_polars<'py>(
        &self,
        py: Python<'py>,
        ic_source: &str,
        sort_by: &str,
        ascending: bool,
        by_abs: bool,
        alternative: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.summary_table(py, ic_source, sort_by, ascending, by_abs, alternative, true)
    }

    /// Export the factor scoreboard as a `pandas.DataFrame`.
    #[pyo3(signature = (*, ic_source="auto", sort_by="ann_icir", ascending=false, by_abs=false, alternative="two-sided"))]
    fn to_pandas<'py>(
        &self,
        py: Python<'py>,
        ic_source: &str,
        sort_by: &str,
        ascending: bool,
        by_abs: bool,
        alternative: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.summary_table(
            py,
            ic_source,
            sort_by,
            ascending,
            by_abs,
            alternative,
            false,
        )
    }

    /// Select the top-`k` factor (`QuantileReport` when `k=1`, `QuantileReportCollection` when `k>1`).
    #[pyo3(signature = (k=1, *, by="ann_icir", ic_source="auto", ascending=false, by_abs=false, alternative="two-sided"))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 QuantileReportCollection.top mirrors scoreboard ranking kwargs"
    )]
    fn top<'py>(
        &self,
        py: Python<'py>,
        k: isize,
        by: &str,
        ic_source: &str,
        ascending: bool,
        by_abs: bool,
        alternative: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        if k < 1 {
            return Err(PyValueError::new_err(format!("k must be >= 1 (got {k})")));
        }
        let dict = self.as_dict(py);
        if dict.is_empty() {
            return Err(PyValueError::new_err("QuantileReportCollection is empty"));
        }
        let inputs = extract_quantile_inputs(dict, ic_source, &self.cum_fdr)?;
        let table = build_quantile_scoreboard_ext(&inputs, by, ascending, by_abs, alternative)
            .map_err(PyValueError::new_err)?;
        if k == 1 {
            let name = &table.rows[0].factor;
            return dict
                .get_item(name)?
                .ok_or_else(|| PyValueError::new_err(format!("missing factor {name:?}")));
        }
        let mut sub_cum = BTreeMap::new();
        for row in table.rows.iter().take(k as usize) {
            if let Some(&pair) = self.cum_fdr.get(&row.factor) {
                sub_cum.insert(row.factor.clone(), pair);
            }
        }
        let out_dict = PyDict::new(py);
        for row in table.rows.iter().take(k as usize) {
            if let Some(val) = dict.get_item(&row.factor)? {
                out_dict.set_item(&row.factor, val)?;
            }
        }
        let out = Bound::new(
            py,
            PyQuantileReportCollection {
                data: out_dict.unbind(),
                failures: BTreeMap::new(),
                cum_fdr: sub_cum,
            },
        )?;
        Ok(out.into_any())
    }

    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        let inputs = extract_quantile_inputs(self.as_dict(py), "auto", &self.cum_fdr)?;
        let table = build_quantile_scoreboard_ext(&inputs, "ann_icir", false, false, "two-sided")
            .map_err(PyValueError::new_err)?;
        Ok(render_quantile_scoreboard_html(&table))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let dict = self.as_dict(py);
        let n_fail = self.failures.len();
        Ok(format!(
            "QuantileReportCollection(n_factors={}, n_failures={n_fail})",
            dict.len()
        ))
    }
}

pub(crate) fn new_quantile_report_from_dict<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    oos_start: Option<String>,
) -> PyResult<Bound<'py, PyQuantileReport>> {
    let dict = PyDict::new(py);
    update_dict_from_mapping(&dict, data)?;
    // AF-045 / AF-098: expose ergonomic "groups" and "quantiles" aliases alongside "deciles"
    if let Ok(Some(decs)) = dict.get_item("deciles") {
        if !dict.contains("groups")? {
            dict.set_item("groups", &decs)?;
        }
        if !dict.contains("quantiles")? {
            dict.set_item("quantiles", decs)?;
        }
    }
    Bound::new(
        py,
        PyQuantileReport {
            data: dict.unbind(),
            _oos_start: oos_start,
        },
    )
}

pub(crate) fn new_quantile_collection_from_map<'py>(
    py: Python<'py>,
    items: Vec<(String, Bound<'py, PyQuantileReport>)>,
    failures: BTreeMap<String, String>,
    cum_fdr: BTreeMap<String, (f64, f64)>,
) -> PyResult<Bound<'py, PyQuantileReportCollection>> {
    let dict = PyDict::new(py);
    for (k, v) in items {
        dict.set_item(k, v)?;
    }
    Bound::new(
        py,
        PyQuantileReportCollection {
            data: dict.unbind(),
            failures,
            cum_fdr,
        },
    )
}
