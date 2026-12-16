//! PyO3 surface for cross-session asset-scoped 3-ledger trial governance (`AF-062`).
//!
//! Exposes `TrialLedgerConfig` and helper functions used by `AlfarsLab` methods:
//! - `configure_trial_ledger`, `trial_ledger_mode`
//! - `record_factor_trial`, `query_factor_ledger`
//! - `record_strategy_trial`, `query_strategy_ledger`
//! - `record_test_unseal`, `query_test_unseals`

use std::path::PathBuf;

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use alfars_lab::governance::trial_ledger::{
    FactorLedgerSummary, FactorTrialRecord, StrategyLedgerSummary, StrategyTrialRecord,
    TestUnsealRecord, TestUnsealSummary, TrialLedger, TrialLedgerConfig, TrialLedgerMode,
    TrialScopeKey, TrialSplitRole,
};

use super::conversions::{expand_tilde, lab_err, normalize_naive_date};
use super::reports::{
    mapping_bool, mapping_contains, mapping_get, mapping_getitem, mapping_items, mapping_iter,
    mapping_keys, mapping_len, mapping_richcmp, mapping_to_dict, mapping_values,
};

pub(crate) fn mode_to_str(mode: TrialLedgerMode) -> &'static str {
    match mode {
        TrialLedgerMode::Off => "off",
        TrialLedgerMode::Readonly => "readonly",
        TrialLedgerMode::Record => "record",
    }
}

pub(crate) fn parse_mode(raw: &str) -> PyResult<TrialLedgerMode> {
    match raw {
        "off" => Ok(TrialLedgerMode::Off),
        "readonly" => Ok(TrialLedgerMode::Readonly),
        "record" => Ok(TrialLedgerMode::Record),
        other => Err(PyValueError::new_err(format!(
            "TrialLedgerConfig.mode must be 'off', 'readonly', or 'record' (got {other:?})"
        ))),
    }
}

/// Configuration for opt-in cross-session asset-scoped 3-ledger trial governance.
///
/// Parameters:
/// - `store_dir`: Directory path for persisted JSON ledgers, or `None` to resolve from
///   `ALFARS_TRIAL_LEDGER_DIR` or `[trial_ledger].store_dir` in `from_config` TOML.
/// - `mode`: One of `"off"` (disabled, default), `"readonly"` (query-only, writes fail closed),
///   or `"record"` (automatically and idempotently records factor and strategy trials).
/// - `asset_class`: Asset-class namespace (e.g. `"cn_cb"`, `"cn_ashare"`, `"default"`).
/// - `is_val_max_date`: Optional `YYYY-MM-DD` upper bound separating Train/Val from Test;
///   any Train/Val write exceeding this date fails closed with `LookaheadError`.
#[pyclass(name = "TrialLedgerConfig", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub(crate) struct PyTrialLedgerConfig {
    pub(crate) inner: TrialLedgerConfig,
}

#[pymethods]
impl PyTrialLedgerConfig {
    #[new]
    #[pyo3(signature = (store_dir=None, *, mode="off", asset_class="default", is_val_max_date=None))]
    fn new(
        store_dir: Option<&Bound<'_, PyAny>>,
        mode: &str,
        asset_class: &str,
        is_val_max_date: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let parsed_mode = parse_mode(mode)?;
        let explicit_dir: Option<PathBuf> = match store_dir {
            None => None,
            Some(v) if v.is_none() => None,
            Some(v) => {
                if let Ok(s) = v.extract::<String>() {
                    if s.is_empty() {
                        None
                    } else {
                        Some(expand_tilde(PathBuf::from(s)))
                    }
                } else if let Ok(p) = v.extract::<PathBuf>() {
                    Some(expand_tilde(p))
                } else {
                    return Err(PyTypeError::new_err(
                        "TrialLedgerConfig.store_dir must be a str, os.PathLike, or None",
                    ));
                }
            }
        };
        let dir_path = alfars_lab::governance::trial_ledger::resolve_trial_ledger_store_dir(
            explicit_dir,
            None,
            parsed_mode,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let max_date_iso = match is_val_max_date {
            None => None,
            Some(v) if v.is_none() => None,
            Some(v) => Some(
                normalize_naive_date(v, "is_val_max_date")?
                    .format("%Y-%m-%d")
                    .to_string(),
            ),
        };

        let inner = TrialLedgerConfig {
            store_dir: dir_path,
            mode: parsed_mode,
            asset_class: asset_class.to_string(),
            is_val_max_date: max_date_iso,
        };
        // Validate configuration without touching disk (TrialLedger::new performs zero I/O).
        TrialLedger::new(inner.clone()).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn store_dir(&self) -> String {
        self.inner.store_dir.to_string_lossy().to_string()
    }

    #[getter]
    fn mode(&self) -> &'static str {
        mode_to_str(self.inner.mode)
    }

    #[getter]
    fn asset_class(&self) -> &str {
        &self.inner.asset_class
    }

    #[getter]
    fn is_val_max_date(&self) -> Option<&str> {
        self.inner.is_val_max_date.as_deref()
    }

    fn __repr__(&self) -> String {
        let max_date = match self.inner.is_val_max_date.as_deref() {
            Some(v) => format!("{v:?}"),
            None => "None".to_string(),
        };
        format!(
            "TrialLedgerConfig(store_dir={:?}, mode={:?}, asset_class={:?}, is_val_max_date={max_date})",
            self.inner.store_dir.to_string_lossy(),
            self.mode(),
            self.inner.asset_class,
        )
    }
}

pub(crate) fn extract_scope_window(
    window: &Bound<'_, PyAny>,
    arg: &str,
) -> PyResult<(String, String)> {
    let items: Vec<Bound<'_, PyAny>> = window.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let [start_obj, end_obj] = items.as_slice() else {
        return Err(PyValueError::new_err(format!(
            "{arg} must be a (start, end) 2-tuple"
        )));
    };
    let start = normalize_naive_date(start_obj, &format!("{arg}[0]"))?;
    let end = normalize_naive_date(end_obj, &format!("{arg}[1]"))?;
    if start > end {
        return Err(PyValueError::new_err(format!(
            "{arg} start ({}) must be <= end ({})",
            start.format("%Y-%m-%d"),
            end.format("%Y-%m-%d")
        )));
    }
    Ok((
        start.format("%Y-%m-%d").to_string(),
        end.format("%Y-%m-%d").to_string(),
    ))
}

pub(crate) fn extract_opt_scope_window(
    window: Option<&Bound<'_, PyAny>>,
    arg: &str,
) -> PyResult<(String, String)> {
    match window {
        None => Ok((String::new(), String::new())),
        Some(v) if v.is_none() => Ok((String::new(), String::new())),
        Some(v) => extract_scope_window(v, arg),
    }
}

pub(crate) fn build_scope_key(
    asset_class: &str,
    split_role: TrialSplitRole,
    window: (String, String),
) -> TrialScopeKey {
    TrialScopeKey {
        asset_class: asset_class.to_string(),
        split_role,
        window_start: window.0,
        window_end: window.1,
    }
}

pub(crate) fn now_rfc3339() -> String {
    chrono::Utc::now().to_rfc3339()
}

pub(crate) struct FactorTrialRecordArgs {
    pub(crate) scope_window: (String, String),
    pub(crate) label_spec: String,
    pub(crate) expr_hash: String,
    pub(crate) factor_name: String,
    pub(crate) mean_ic: f64,
    pub(crate) hac_t: f64,
    pub(crate) p_value: f64,
    pub(crate) dataset_fingerprint: Option<String>,
}

pub(crate) fn build_factor_trial_record(args: FactorTrialRecordArgs) -> FactorTrialRecord {
    FactorTrialRecord {
        dataset_fingerprint: args
            .dataset_fingerprint
            .unwrap_or_else(|| "default".to_string()),
        eval_window: args.scope_window,
        label_spec: args.label_spec,
        canonical_expr_ast_hash: args.expr_hash,
        factor_name: args.factor_name,
        mean_ic: args.mean_ic,
        hac_t: args.hac_t,
        p_value: args.p_value,
        recorded_at: now_rfc3339(),
    }
}

/// Typed Factor Ledger query report (read-only `Mapping` with `.to_polars()`, `.to_pandas()`, `.summary_table()`, `AF-099`).
#[pyclass(name = "FactorLedgerReport", mapping)]
pub(crate) struct PyFactorLedgerReport {
    data: Py<PyDict>,
}

impl PyFactorLedgerReport {
    pub(crate) fn as_dict<'py>(&self, py: Python<'py>) -> &Bound<'py, PyDict> {
        self.data.bind(py)
    }
}

#[pymethods]
impl PyFactorLedgerReport {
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

    /// Return a dynamic view of the ledger report's keys.
    fn keys(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_keys(self.as_dict(py))
    }

    /// Return a dynamic view of the ledger report's values.
    fn values(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_values(self.as_dict(py))
    }

    /// Return a dynamic view of the ledger report's `(key, value)` pairs.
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

    /// Return a shallow `dict` copy of this ledger report's entries.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        mapping_to_dict(self.as_dict(py))
    }

    /// Convert recorded factor trials into a Polars DataFrame.
    fn to_polars(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        ledger_entries_to_df(self.as_dict(py), py, true, true)
    }

    /// Convert recorded factor trials into a Pandas DataFrame.
    fn to_pandas(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        ledger_entries_to_df(self.as_dict(py), py, false, true)
    }

    /// Return a summary DataFrame (`as_polars=True` returns Polars, `False` returns Pandas).
    #[pyo3(signature = (*, as_polars=true))]
    fn summary_table(&self, py: Python<'_>, as_polars: bool) -> PyResult<Py<PyAny>> {
        ledger_entries_to_df(self.as_dict(py), py, as_polars, true)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let dict = self.as_dict(py);
        let m_cum = dict
            .get_item("m_cum")?
            .and_then(|v| v.extract::<usize>().ok())
            .unwrap_or(0);
        let n_entries = dict
            .get_item("entries")?
            .and_then(|v| v.len().ok())
            .unwrap_or(0);
        Ok(format!(
            "FactorLedgerReport(m_cum={m_cum}, n_entries={n_entries})"
        ))
    }
}

/// Typed Strategy Ledger query report (read-only `Mapping` with `.to_polars()`, `.to_pandas()`, `.summary_table()`, `AF-099`).
#[pyclass(name = "StrategyLedgerReport", mapping)]
pub(crate) struct PyStrategyLedgerReport {
    data: Py<PyDict>,
}

impl PyStrategyLedgerReport {
    pub(crate) fn as_dict<'py>(&self, py: Python<'py>) -> &Bound<'py, PyDict> {
        self.data.bind(py)
    }
}

#[pymethods]
impl PyStrategyLedgerReport {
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

    /// Return a dynamic view of the ledger report's keys.
    fn keys(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_keys(self.as_dict(py))
    }

    /// Return a dynamic view of the ledger report's values.
    fn values(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping_values(self.as_dict(py))
    }

    /// Return a dynamic view of the ledger report's `(key, value)` pairs.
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

    /// Return a shallow `dict` copy of this ledger report's entries.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        mapping_to_dict(self.as_dict(py))
    }

    /// Convert recorded strategy trials into a Polars DataFrame.
    fn to_polars(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        ledger_entries_to_df(self.as_dict(py), py, true, false)
    }

    /// Convert recorded strategy trials into a Pandas DataFrame.
    fn to_pandas(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        ledger_entries_to_df(self.as_dict(py), py, false, false)
    }

    /// Return a summary DataFrame (`as_polars=True` returns Polars, `False` returns Pandas).
    #[pyo3(signature = (*, as_polars=true))]
    fn summary_table(&self, py: Python<'_>, as_polars: bool) -> PyResult<Py<PyAny>> {
        ledger_entries_to_df(self.as_dict(py), py, as_polars, false)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let dict = self.as_dict(py);
        let k_trials = dict
            .get_item("k_trials")?
            .and_then(|v| v.extract::<usize>().ok())
            .unwrap_or(0);
        let n_eff = dict
            .get_item("n_eff")?
            .and_then(|v| v.extract::<f64>().ok())
            .map_or_else(|| "None".to_string(), |v| format!("{v:.2}"));
        Ok(format!(
            "StrategyLedgerReport(k_trials={k_trials}, n_eff={n_eff})"
        ))
    }
}

fn ledger_entries_to_df(
    dict: &Bound<'_, PyDict>,
    py: Python<'_>,
    as_polars: bool,
    is_factor: bool,
) -> PyResult<Py<PyAny>> {
    let entries_obj = dict
        .get_item("entries")?
        .unwrap_or_else(|| PyList::empty(py).into_any());
    let rows = PyList::empty(py);
    for item in entries_obj.try_iter()? {
        let entry = item?;
        let d = PyDict::new(py);
        if let Ok(ed) = entry.cast::<PyDict>() {
            for (k, v) in ed.iter() {
                if let Ok(ks) = k.extract::<String>()
                    && ks == "eval_window"
                {
                    if let Ok((s, e)) = v.extract::<(String, String)>() {
                        d.set_item("window_start", s)?;
                        d.set_item("window_end", e)?;
                    }
                    continue;
                }
                d.set_item(k, v)?;
            }
        }
        rows.append(d)?;
    }
    let lib = if as_polars {
        py.import("polars")?
    } else {
        py.import("pandas")?
    };
    if rows.is_empty() {
        let empty = PyDict::new(py);
        let cols: &[&str] = if is_factor {
            &[
                "factor_name",
                "label_spec",
                "expr_hash",
                "mean_ic",
                "hac_t",
                "p_value",
                "bh_q",
                "by_q",
                "window_start",
                "window_end",
            ]
        } else {
            &[
                "strategy_name",
                "pipeline_fingerprint",
                "exec_fingerprint",
                "sharpe_ann",
                "cumulative_dsr",
                "sr_benchmark_ann",
                "n_obs",
                "window_start",
                "window_end",
            ]
        };
        for c in cols {
            empty.set_item(*c, PyList::empty(py))?;
        }
        return Ok(lib.call_method1("DataFrame", (empty,))?.into_any().unbind());
    }
    Ok(lib.call_method1("DataFrame", (rows,))?.into_any().unbind())
}

pub(crate) fn factor_summary_to_py<'py>(
    py: Python<'py>,
    summary: FactorLedgerSummary,
) -> PyResult<Bound<'py, PyFactorLedgerReport>> {
    let entries = PyList::empty(py);
    for entry in summary.entries {
        let d = PyDict::new(py);
        let rec = entry.record;
        d.set_item("dataset_fingerprint", rec.dataset_fingerprint)?;
        d.set_item(
            "eval_window",
            PyTuple::new(py, [rec.eval_window.0, rec.eval_window.1])?,
        )?;
        d.set_item("label_spec", rec.label_spec)?;
        d.set_item("expr_hash", rec.canonical_expr_ast_hash.as_str())?;
        d.set_item("canonical_expr_ast_hash", rec.canonical_expr_ast_hash)?;
        d.set_item("factor_name", rec.factor_name)?;
        d.set_item("mean_ic", rec.mean_ic)?;
        d.set_item("hac_t", rec.hac_t)?;
        d.set_item("p_value", rec.p_value)?;
        d.set_item("recorded_at", rec.recorded_at)?;
        d.set_item("bh_q", entry.bh_q)?;
        d.set_item("by_q", entry.by_q)?;
        entries.append(d)?;
    }
    let dict = PyDict::new(py);
    dict.set_item("m_cum", summary.m_cum)?;
    dict.set_item("entries", entries)?;
    Bound::new(
        py,
        PyFactorLedgerReport {
            data: dict.unbind(),
        },
    )
}

pub(crate) struct StrategyTrialRecordArgs<'a, 'py> {
    pub(crate) scope_window: (String, String),
    pub(crate) pipeline_fingerprint: String,
    pub(crate) exec_fingerprint: String,
    pub(crate) strategy_name: String,
    pub(crate) sharpe_ann: f64,
    pub(crate) daily_dates_obj: &'a Bound<'py, PyAny>,
    pub(crate) daily_returns_obj: &'a Bound<'py, PyAny>,
    pub(crate) skewness: f64,
    pub(crate) excess_kurtosis: f64,
    pub(crate) dataset_fingerprint: Option<String>,
}

pub(crate) fn build_strategy_trial_record(
    args: StrategyTrialRecordArgs<'_, '_>,
) -> PyResult<StrategyTrialRecord> {
    let StrategyTrialRecordArgs {
        scope_window,
        pipeline_fingerprint,
        exec_fingerprint,
        strategy_name,
        sharpe_ann,
        daily_dates_obj,
        daily_returns_obj,
        skewness,
        excess_kurtosis,
        dataset_fingerprint,
    } = args;
    let mut daily_dates = Vec::new();
    for item in daily_dates_obj.try_iter()? {
        daily_dates.push(
            normalize_naive_date(&item?, "daily_dates")?
                .format("%Y-%m-%d")
                .to_string(),
        );
    }
    let mut daily_returns = Vec::new();
    for item in daily_returns_obj.try_iter()? {
        daily_returns.push(item?.extract::<f64>()?);
    }
    if daily_dates.len() != daily_returns.len() {
        return Err(PyValueError::new_err(format!(
            "daily_dates length ({}) != daily_returns length ({})",
            daily_dates.len(),
            daily_returns.len()
        )));
    }
    let n_obs = daily_returns.iter().filter(|v| v.is_finite()).count();
    Ok(StrategyTrialRecord {
        dataset_fingerprint: dataset_fingerprint.unwrap_or_else(|| "default".to_string()),
        eval_window: scope_window,
        pipeline_fingerprint,
        exec_fingerprint,
        strategy_name,
        sharpe_ann,
        skewness,
        excess_kurtosis,
        n_obs,
        daily_dates,
        daily_returns,
        recorded_at: now_rfc3339(),
    })
}

pub(crate) fn strategy_summary_to_py<'py>(
    py: Python<'py>,
    summary: StrategyLedgerSummary,
) -> PyResult<Bound<'py, PyStrategyLedgerReport>> {
    let k = summary.n_strategies;
    let corr_rows = PyList::empty(py);
    if k > 0 {
        for row_slice in summary.corr_matrix.chunks(k) {
            let row = PyList::new(py, row_slice)?;
            corr_rows.append(row)?;
        }
    }

    let entries = PyList::empty(py);
    for entry in summary.entries {
        let d = PyDict::new(py);
        let rec = entry.record;
        d.set_item("dataset_fingerprint", rec.dataset_fingerprint)?;
        d.set_item(
            "eval_window",
            PyTuple::new(py, [rec.eval_window.0, rec.eval_window.1])?,
        )?;
        d.set_item("pipeline_fingerprint", rec.pipeline_fingerprint)?;
        d.set_item("exec_fingerprint", rec.exec_fingerprint)?;
        d.set_item("strategy_name", rec.strategy_name)?;
        d.set_item("sharpe_ann", rec.sharpe_ann)?;
        d.set_item("skewness", rec.skewness)?;
        d.set_item("excess_kurtosis", rec.excess_kurtosis)?;
        d.set_item("n_obs", rec.n_obs)?;
        d.set_item("recorded_at", rec.recorded_at)?;
        d.set_item("cumulative_dsr", entry.cumulative_dsr)?;
        d.set_item("sr_benchmark_ann", entry.sr_benchmark_ann)?;
        entries.append(d)?;
    }

    let dict = PyDict::new(py);
    dict.set_item("k_trials", summary.n_strategies)?;
    dict.set_item("n_strategies", summary.n_strategies)?;
    dict.set_item("n_eff", summary.n_eff)?;
    dict.set_item("n_eff_corr", summary.n_eff_corr)?;
    dict.set_item("n_eff_eigen", summary.n_eff_eigen)?;
    dict.set_item("sr_trials_std_ann", summary.sr_trials_std_ann)?;
    dict.set_item("corr_matrix", corr_rows)?;
    dict.set_item("entries", entries)?;
    Bound::new(
        py,
        PyStrategyLedgerReport {
            data: dict.unbind(),
        },
    )
}

pub(crate) fn build_test_unseal_record(
    scope_window: (String, String),
    strategy_fingerprint: String,
    pre_registered_gate_meta: String,
) -> TestUnsealRecord {
    TestUnsealRecord {
        strategy_fingerprint,
        eval_window: scope_window,
        pre_registered_gate_meta,
        recorded_at: now_rfc3339(),
    }
}

pub(crate) fn test_unseal_summary_to_py<'py>(
    py: Python<'py>,
    summary: TestUnsealSummary,
) -> PyResult<Bound<'py, PyDict>> {
    let entries = PyList::empty(py);
    for rec in summary.entries {
        let d = PyDict::new(py);
        d.set_item("strategy_fingerprint", rec.strategy_fingerprint)?;
        d.set_item(
            "eval_window",
            PyTuple::new(py, [rec.eval_window.0, rec.eval_window.1])?,
        )?;
        d.set_item("pre_registered_gate_meta", rec.pre_registered_gate_meta)?;
        d.set_item("recorded_at", rec.recorded_at)?;
        entries.append(d)?;
    }
    let out = PyDict::new(py);
    out.set_item("n_test_unseals", summary.n_test_unseals)?;
    out.set_item("entries", entries)?;
    Ok(out)
}

pub(crate) fn map_ledger_err(e: alfars_lab::LabError) -> PyErr {
    lab_err(e)
}
