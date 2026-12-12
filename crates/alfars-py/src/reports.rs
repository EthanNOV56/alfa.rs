//! Native Rust report containers, execution specs, scoreboard tables, and tearsheets
//! (`ExecutionSpec`, `BacktestSpec`, `BacktestResult`, `BacktestComparison`,
//! `Tearsheet`, `QuantileReport`, `QuantileReportCollection`, `EpochView`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use arrow::array::{ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyList, PyModule, PyString, PyType};

use alfars_diag::compute_drawdown;
use alfars_lab::execution::reports::{
    BacktestComparisonTable, BacktestCurveMetricsInput, ExecutionSpec, QuantileFactorInput,
    QuantileScoreboardTable, build_backtest_comparison_table_ext, build_quantile_scoreboard_ext,
    compute_backtest_comparison_pbo, parse_ymd_dates, render_backtest_comparison_html,
    render_quantile_scoreboard_html, slice_backtest,
};
use alfars_lab::execution::tearsheet::{
    BacktestComparisonOptions, BacktestCurve, TearsheetOptions,
    render_backtest_comparison_html as render_cmp_html,
    render_backtest_comparison_svg as render_cmp_svg, render_quantile_tearsheet_html,
    render_quantile_tearsheet_svg,
};

use super::arrow_bridge::{record_batch_to_pandas, record_batch_to_polars};
use super::conversions::{
    contract_multiplier_to_py, extract_tearsheet_data, lab_err, normalize_date_iso,
    normalize_naive_date, parse_contract_multiplier_arg, resolve_ic_source,
};

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn safe_float(obj: Option<Bound<'_, PyAny>>) -> Option<f64> {
    let val = obj?;
    if val.is_none() || val.is_instance_of::<PyBool>() {
        return None;
    }
    let f = val.extract::<f64>().ok()?;
    if f.is_finite() { Some(f) } else { None }
}

fn update_dict_from_mapping(target: &Bound<'_, PyDict>, source: &Bound<'_, PyAny>) -> PyResult<()> {
    if let Ok(d) = source.cast::<PyDict>() {
        target.update(d.as_mapping())?;
        return Ok(());
    }
    let items = source
        .call_method0("items")
        .map_err(|_| PyTypeError::new_err("expected a mapping"))?;
    for entry in items.try_iter()? {
        let pair = entry?;
        let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
        target.set_item(k, v)?;
    }
    Ok(())
}

fn py_mapping_get_str<'py>(
    obj: &Bound<'py, PyAny>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        return d.get_item(key);
    }
    if let Ok(val) = obj.call_method1("get", (key,)) {
        if val.is_none() {
            return Ok(None);
        }
        return Ok(Some(val));
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// Shared read-only Python `collections.abc.Mapping` protocol helpers
// ---------------------------------------------------------------------------

pub(crate) fn mapping_getitem(
    dict: &Bound<'_, PyDict>,
    key: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    match dict.get_item(key)? {
        Some(val) => Ok(val.unbind()),
        None => Err(PyKeyError::new_err((key.clone().unbind(),))),
    }
}

pub(crate) fn mapping_contains(dict: &Bound<'_, PyDict>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
    dict.contains(key)
}

pub(crate) fn mapping_len(dict: &Bound<'_, PyDict>) -> usize {
    dict.len()
}

pub(crate) fn mapping_bool(dict: &Bound<'_, PyDict>) -> bool {
    !dict.is_empty()
}

pub(crate) fn mapping_iter(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
    Ok(dict.as_any().call_method0("__iter__")?.unbind())
}

pub(crate) fn mapping_richcmp(
    dict: &Bound<'_, PyDict>,
    other: &Bound<'_, PyAny>,
    op: CompareOp,
) -> PyResult<Py<PyAny>> {
    let py = dict.py();
    let want_eq = match op {
        CompareOp::Eq => true,
        CompareOp::Ne => false,
        CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge => {
            return Ok(py.NotImplemented());
        }
    };
    let is_eq = if other.cast::<PyDict>().is_ok() {
        dict.as_any().eq(other)?
    } else {
        let abc = PyModule::import(py, "collections.abc")?;
        let mapping_abc = abc.getattr("Mapping")?;
        if !other.is_instance(&mapping_abc)? {
            return Ok(py.NotImplemented());
        }
        if other.len()? != dict.len() {
            false
        } else {
            let mut all_match = true;
            for (k, v) in dict.iter() {
                if !other.contains(&k)? {
                    all_match = false;
                    break;
                }
                let other_val = other.get_item(&k)?;
                if !other_val.is(&v) && !other_val.eq(&v)? {
                    all_match = false;
                    break;
                }
            }
            all_match
        }
    };
    let res = if want_eq { is_eq } else { !is_eq };
    Ok(res.into_pyobject(py)?.to_owned().into_any().unbind())
}

pub(crate) fn mapping_keys(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
    Ok(dict.as_any().call_method0("keys")?.unbind())
}

pub(crate) fn mapping_values(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
    Ok(dict.as_any().call_method0("values")?.unbind())
}

pub(crate) fn mapping_items(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
    Ok(dict.as_any().call_method0("items")?.unbind())
}

pub(crate) fn mapping_get(
    dict: &Bound<'_, PyDict>,
    key: &Bound<'_, PyAny>,
    default: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    match dict.get_item(key)? {
        Some(val) => Ok(val.unbind()),
        None => Ok(default.unwrap_or_else(|| dict.py().None())),
    }
}

pub(crate) fn mapping_to_dict(dict: &Bound<'_, PyDict>) -> PyResult<Py<PyDict>> {
    Ok(dict.copy()?.unbind())
}

pub(crate) fn extract_string_vec(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<String>> {
    let Some(val) = dict.get_item(key)? else {
        return Ok(Vec::new());
    };
    if val.is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for item in val.try_iter()? {
        let elem = item?;
        if let Ok(s) = elem.extract::<String>() {
            out.push(s);
        } else {
            out.push(elem.str()?.to_string());
        }
    }
    Ok(out)
}

pub(crate) fn extract_f64_vec(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
    let Some(val) = dict.get_item(key)? else {
        return Ok(Vec::new());
    };
    if val.is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for item in val.try_iter()? {
        out.push(item?.extract::<f64>()?);
    }
    Ok(out)
}

fn path_is_html(py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<bool> {
    let pathlib = PyModule::import(py, "pathlib")?;
    let p = pathlib.getattr("Path")?.call1((path,))?;
    let suffix: String = p.getattr("suffix")?.extract()?;
    let lower = suffix.to_ascii_lowercase();
    Ok(lower == ".html" || lower == ".htm")
}

fn extract_window_pair<'py>(
    window: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let items: Vec<Bound<'py, PyAny>> = window.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    if items.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "window must be a 2-tuple (start, end), got length {}",
            items.len()
        )));
    }
    Ok((items[0].clone(), items[1].clone()))
}

// ---------------------------------------------------------------------------
// 1. ExecutionSpec
// ---------------------------------------------------------------------------

const EXECUTION_SPEC_FIELDS: [&str; 24] = [
    "tier",
    "sizing",
    "execution",
    "fee",
    "slippage",
    "buy_fee",
    "sell_fee",
    "buy_slippage",
    "sell_slippage",
    "fee_schedule",
    "booksize",
    "allow_cash",
    "tradable",
    "limit_rule",
    "lot_size",
    "lot_rounding",
    "extra_lag_sessions",
    "slippage_model",
    "impact_bps",
    "adv_floor",
    "adv_field",
    "min_trade_delta",
    "contract_multiplier",
    "min_commission",
];

fn validate_tier(raw: &str) -> PyResult<String> {
    match raw {
        "t1" | "t2" => Ok(raw.to_string()),
        other => Err(PyValueError::new_err(format!(
            "unknown tier {other:?} (expected 't1' or 't2')"
        ))),
    }
}

fn validate_sizing(raw: Option<String>) -> PyResult<Option<String>> {
    match raw.as_deref() {
        None | Some("booksize" | "nav") => Ok(raw),
        Some(other) => Err(PyValueError::new_err(format!(
            "unknown sizing {other:?} (expected None, 'booksize', or 'nav')"
        ))),
    }
}

fn validate_execution(raw: &str) -> PyResult<String> {
    match raw {
        "vwap" | "open" | "close" => Ok(raw.to_string()),
        other => Err(PyValueError::new_err(format!(
            "unknown execution {other:?} (expected 'vwap', 'open', or 'close')"
        ))),
    }
}

fn validate_fee_schedule(raw: Option<String>) -> PyResult<Option<String>> {
    match raw.as_deref() {
        None | Some("constant" | "cn_ashare_pit" | "cn_cb_pit") => Ok(raw),
        Some(other) => Err(PyValueError::new_err(format!(
            "unknown fee_schedule {other:?} (expected None, 'constant', 'cn_ashare_pit', or 'cn_cb_pit')"
        ))),
    }
}

fn validate_limit_rule(raw: &str) -> PyResult<String> {
    match raw {
        "auto" | "columns_only" | "cn_cb_pit" | "cn_ashare_pit" | "none" => Ok(raw.to_string()),
        other => Err(PyValueError::new_err(format!(
            "unknown limit_rule {other:?} (expected 'auto', 'columns_only', 'cn_cb_pit', 'cn_ashare_pit', or 'none')"
        ))),
    }
}

fn validate_slippage_model(raw: &str) -> PyResult<String> {
    match raw {
        "flat" | "sqrt_impact" => Ok(raw.to_string()),
        other => Err(PyValueError::new_err(format!(
            "unknown slippage_model {other:?} (expected 'flat' or 'sqrt_impact')"
        ))),
    }
}

fn validate_positive_finite(name: &str, raw: f64) -> PyResult<f64> {
    if !raw.is_finite() || raw <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be finite > 0.0 (got {raw})"
        )));
    }
    Ok(raw)
}

fn validate_nonneg_finite(name: &str, raw: f64) -> PyResult<f64> {
    if !raw.is_finite() || raw < 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be finite >= 0.0 (got {raw})"
        )));
    }
    Ok(raw)
}

fn validate_opt_nonneg_finite(name: &str, raw: Option<f64>) -> PyResult<Option<f64>> {
    match raw {
        None => Ok(None),
        Some(v) => Ok(Some(validate_nonneg_finite(name, v)?)),
    }
}

fn validate_opt_lot_size(val: Option<&Bound<'_, PyAny>>) -> PyResult<Option<i64>> {
    let Some(obj) = val else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if obj.is_instance_of::<PyBool>() || obj.cast::<PyInt>().is_err() {
        return Err(PyTypeError::new_err(
            "lot_size must be a positive integer or None",
        ));
    }
    let v: i64 = obj
        .extract()
        .map_err(|_| PyValueError::new_err("lot_size must be a positive integer within i64"))?;
    if v <= 0 {
        return Err(PyValueError::new_err(format!(
            "lot_size must be > 0 (got {v})"
        )));
    }
    Ok(Some(v))
}

fn validate_lot_rounding(raw: &str) -> PyResult<String> {
    match raw {
        "floor" | "nearest" | "greedy_topup" => Ok(raw.to_string()),
        other => Err(PyValueError::new_err(format!(
            "unknown lot_rounding {other:?} (expected 'floor', 'nearest', or 'greedy_topup')"
        ))),
    }
}

fn validate_extra_lag_sessions(raw: i64) -> PyResult<usize> {
    if raw < 0 {
        return Err(PyValueError::new_err(format!(
            "extra_lag_sessions must be >= 0 (got {raw})"
        )));
    }
    usize::try_from(raw)
        .map_err(|_| PyValueError::new_err(format!("extra_lag_sessions out of range: {raw}")))
}

fn validate_min_commission(raw: f64) -> PyResult<f64> {
    validate_nonneg_finite("min_commission", raw)
}

fn extract_opt_nonneg_field(name: &str, val: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if val.is_none() {
        return Ok(None);
    }
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a float >= 0.0 or None, not bool"
        )));
    }
    let v: f64 = val.extract()?;
    Ok(Some(validate_nonneg_finite(name, v)?))
}

fn extract_positive_field(name: &str, val: &Bound<'_, PyAny>) -> PyResult<f64> {
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a float > 0.0, not bool"
        )));
    }
    let v: f64 = val.extract()?;
    validate_positive_finite(name, v)
}

fn extract_nonneg_field(name: &str, val: &Bound<'_, PyAny>) -> PyResult<f64> {
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a float >= 0.0, not bool"
        )));
    }
    let v: f64 = val.extract()?;
    validate_nonneg_finite(name, v)
}

fn apply_execution_spec_field(
    spec: &mut ExecutionSpec,
    key: &str,
    val: &Bound<'_, PyAny>,
) -> PyResult<()> {
    match key {
        "tier" => {
            let s: String = val.extract()?;
            spec.tier = validate_tier(&s)?;
        }
        "sizing" => {
            let s: Option<String> = val.extract()?;
            spec.sizing = validate_sizing(s)?;
        }
        "execution" => {
            let s: String = val.extract()?;
            spec.execution = validate_execution(&s)?;
        }
        "fee" => spec.fee = extract_opt_nonneg_field("fee", val)?,
        "slippage" => spec.slippage = extract_opt_nonneg_field("slippage", val)?,
        "buy_fee" => spec.buy_fee = extract_opt_nonneg_field("buy_fee", val)?,
        "sell_fee" => spec.sell_fee = extract_opt_nonneg_field("sell_fee", val)?,
        "buy_slippage" => spec.buy_slippage = extract_opt_nonneg_field("buy_slippage", val)?,
        "sell_slippage" => spec.sell_slippage = extract_opt_nonneg_field("sell_slippage", val)?,
        "fee_schedule" => {
            let s: Option<String> = val.extract()?;
            spec.fee_schedule = validate_fee_schedule(s)?;
        }
        "booksize" => spec.booksize = extract_positive_field("booksize", val)?,
        "allow_cash" => spec.allow_cash = val.extract()?,
        "tradable" => spec.tradable = val.extract()?,
        "limit_rule" => {
            let s: String = val.extract()?;
            spec.limit_rule = validate_limit_rule(&s)?;
        }
        "lot_size" => spec.lot_size = validate_opt_lot_size(Some(val))?,
        "lot_rounding" => {
            let s: String = val.extract()?;
            spec.lot_rounding = validate_lot_rounding(&s)?;
        }
        "extra_lag_sessions" => {
            if val.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(
                    "extra_lag_sessions must be an int >= 0, not bool",
                ));
            }
            let v: i64 = val.extract()?;
            spec.extra_lag_sessions = validate_extra_lag_sessions(v)?;
        }
        "slippage_model" => {
            let s: String = val.extract()?;
            spec.slippage_model = validate_slippage_model(&s)?;
        }
        "impact_bps" => spec.impact_bps = extract_nonneg_field("impact_bps", val)?,
        "adv_floor" => spec.adv_floor = extract_positive_field("adv_floor", val)?,
        "adv_field" => spec.adv_field = val.extract()?,
        "min_trade_delta" => spec.min_trade_delta = extract_nonneg_field("min_trade_delta", val)?,
        "contract_multiplier" => {
            spec.contract_multiplier = parse_contract_multiplier_arg(Some(val))?;
        }
        "min_commission" => {
            if val.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(
                    "min_commission must be a float >= 0.0, not bool",
                ));
            }
            let v: f64 = val.extract()?;
            spec.min_commission = validate_min_commission(v)?;
        }
        _ => {}
    }
    Ok(())
}

/// Apply any `ExecutionSpec`-matching keys from a kwargs dict onto `spec` (ignoring unrelated kwargs).
pub(crate) fn apply_execution_spec_overrides(
    spec: &mut ExecutionSpec,
    overrides: &Bound<'_, PyDict>,
) -> PyResult<()> {
    for (k, v) in overrides.iter() {
        let Ok(ks) = k.extract::<String>() else {
            continue;
        };
        if EXECUTION_SPEC_FIELDS.contains(&ks.as_str()) {
            apply_execution_spec_field(spec, &ks, &v)?;
        }
    }
    Ok(())
}

/// Reusable execution, fee, slippage, lot-rounding, and limit-lock specification (mirrors `BookSpec`).
///
/// Portfolio cadence lives exclusively in `BookSpec.rebalance_every` (or signal `rebalance_every`),
/// while drift-dust suppression lives in `min_trade_delta` (`AF-118`).
///
/// Key parameters & valid literals:
/// - `tier`: `"t1"` (stateless) | `"t2"` (stateful, default).
/// - `sizing`: `None` (auto) | `"booksize"` | `"nav"` (compounding account T3).
/// - `execution`: `"vwap"` (default) | `"open"` | `"close"`.
/// - `fee_schedule`: `None` | `"constant"` | `"cn_ashare_pit"` | `"cn_cb_pit"`.
/// - `limit_rule`: `"auto"` (default) | `"columns_only"` | `"cn_cb_pit"` | `"cn_ashare_pit"` | `"none"`.
/// - `lot_size`: optional integer lot multiple (`int | None`, e.g. `10` for CN CB or `100` for A-shares).
/// - `lot_rounding`: `"floor"` (default) | `"nearest"` | `"greedy_topup"` (`AF-103`).
/// - `extra_lag_sessions`: non-negative integer additional causal publish-delay sessions (`>= 0`, `AF-103`).
/// - `slippage_model`: `"flat"` (default) | `"sqrt_impact"` (with `impact_bps`, `adv_floor`, `adv_field`).
/// - `min_trade_delta`: minimum weight delta threshold to suppress dust trades.
/// - `contract_multiplier`: `None | float | str | Mapping[str, float]` per-instrument multiplier (`AF-119`).
/// - `min_commission`: per-fill brokerage-only minimum commission floor in account currency (`>= 0.0`, `AF-134`).
/// - `.fingerprint`: deterministic 16-hex SHA-256 identity digest (`AF-099`).
#[pyclass(name = "ExecutionSpec", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub struct PyExecutionSpec {
    pub(crate) inner: ExecutionSpec,
}

#[pymethods]
impl PyExecutionSpec {
    #[new]
    #[pyo3(signature = (
        tier="t2",
        sizing=None,
        execution="vwap",
        fee=None,
        slippage=None,
        buy_fee=None,
        sell_fee=None,
        buy_slippage=None,
        sell_slippage=None,
        fee_schedule=None,
        booksize=1.0,
        allow_cash=false,
        tradable=true,
        limit_rule="auto",
        lot_size=None,
        slippage_model="flat",
        impact_bps=0.0,
        adv_floor=100.0,
        adv_field=None,
        min_trade_delta=0.0,
        lot_rounding="floor",
        extra_lag_sessions=0,
        contract_multiplier=None,
        min_commission=0.0,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor exposes the full declarative ExecutionSpec parameter surface"
    )]
    fn new(
        tier: &str,
        sizing: Option<String>,
        execution: &str,
        fee: Option<f64>,
        slippage: Option<f64>,
        buy_fee: Option<f64>,
        sell_fee: Option<f64>,
        buy_slippage: Option<f64>,
        sell_slippage: Option<f64>,
        fee_schedule: Option<String>,
        booksize: f64,
        allow_cash: bool,
        tradable: bool,
        limit_rule: &str,
        lot_size: Option<&Bound<'_, PyAny>>,
        slippage_model: &str,
        impact_bps: f64,
        adv_floor: f64,
        adv_field: Option<String>,
        min_trade_delta: f64,
        lot_rounding: &str,
        extra_lag_sessions: i64,
        contract_multiplier: Option<&Bound<'_, PyAny>>,
        min_commission: f64,
    ) -> PyResult<Self> {
        let valid_tier = validate_tier(tier)?;
        let valid_sizing = validate_sizing(sizing)?;
        let valid_execution = validate_execution(execution)?;
        let valid_fee = validate_opt_nonneg_finite("fee", fee)?;
        let valid_slippage = validate_opt_nonneg_finite("slippage", slippage)?;
        let valid_buy_fee = validate_opt_nonneg_finite("buy_fee", buy_fee)?;
        let valid_sell_fee = validate_opt_nonneg_finite("sell_fee", sell_fee)?;
        let valid_buy_slippage = validate_opt_nonneg_finite("buy_slippage", buy_slippage)?;
        let valid_sell_slippage = validate_opt_nonneg_finite("sell_slippage", sell_slippage)?;
        let valid_fee_schedule = validate_fee_schedule(fee_schedule)?;
        let valid_booksize = validate_positive_finite("booksize", booksize)?;
        let valid_limit_rule = validate_limit_rule(limit_rule)?;
        let valid_lot_size = validate_opt_lot_size(lot_size)?;
        let valid_lot_rounding = validate_lot_rounding(lot_rounding)?;
        let valid_extra_lag = validate_extra_lag_sessions(extra_lag_sessions)?;
        let valid_slippage_model = validate_slippage_model(slippage_model)?;
        let valid_impact_bps = validate_nonneg_finite("impact_bps", impact_bps)?;
        let valid_adv_floor = validate_positive_finite("adv_floor", adv_floor)?;
        let valid_min_trade_delta = validate_nonneg_finite("min_trade_delta", min_trade_delta)?;
        let parsed_mult = parse_contract_multiplier_arg(contract_multiplier)?;
        let valid_min_comm = validate_min_commission(min_commission)?;
        Ok(Self {
            inner: ExecutionSpec {
                tier: valid_tier,
                sizing: valid_sizing,
                execution: valid_execution,
                fee: valid_fee,
                slippage: valid_slippage,
                buy_fee: valid_buy_fee,
                sell_fee: valid_sell_fee,
                buy_slippage: valid_buy_slippage,
                sell_slippage: valid_sell_slippage,
                fee_schedule: valid_fee_schedule,
                booksize: valid_booksize,
                allow_cash,
                tradable,
                limit_rule: valid_limit_rule,
                lot_size: valid_lot_size,
                lot_rounding: valid_lot_rounding,
                extra_lag_sessions: valid_extra_lag,
                slippage_model: valid_slippage_model,
                impact_bps: valid_impact_bps,
                adv_floor: valid_adv_floor,
                adv_field,
                min_trade_delta: valid_min_trade_delta,
                contract_multiplier: parsed_mult,
                min_commission: valid_min_comm,
            },
        })
    }

    #[getter]
    fn tier(&self) -> &str {
        &self.inner.tier
    }
    #[getter]
    fn sizing(&self) -> Option<&str> {
        self.inner.sizing.as_deref()
    }
    #[getter]
    fn execution(&self) -> &str {
        &self.inner.execution
    }
    #[getter]
    fn fee(&self) -> Option<f64> {
        self.inner.fee
    }
    #[getter]
    fn slippage(&self) -> Option<f64> {
        self.inner.slippage
    }
    #[getter]
    fn buy_fee(&self) -> Option<f64> {
        self.inner.buy_fee
    }
    #[getter]
    fn sell_fee(&self) -> Option<f64> {
        self.inner.sell_fee
    }
    #[getter]
    fn buy_slippage(&self) -> Option<f64> {
        self.inner.buy_slippage
    }
    #[getter]
    fn sell_slippage(&self) -> Option<f64> {
        self.inner.sell_slippage
    }
    #[getter]
    fn fee_schedule(&self) -> Option<&str> {
        self.inner.fee_schedule.as_deref()
    }
    #[getter]
    fn booksize(&self) -> f64 {
        self.inner.booksize
    }
    #[getter]
    fn allow_cash(&self) -> bool {
        self.inner.allow_cash
    }
    #[getter]
    fn tradable(&self) -> bool {
        self.inner.tradable
    }
    #[getter]
    fn limit_rule(&self) -> &str {
        &self.inner.limit_rule
    }
    #[getter]
    fn lot_size(&self) -> Option<i64> {
        self.inner.lot_size
    }
    #[getter]
    fn lot_rounding(&self) -> &str {
        &self.inner.lot_rounding
    }
    #[getter]
    fn extra_lag_sessions(&self) -> usize {
        self.inner.extra_lag_sessions
    }
    #[getter]
    fn slippage_model(&self) -> &str {
        &self.inner.slippage_model
    }
    #[getter]
    fn impact_bps(&self) -> f64 {
        self.inner.impact_bps
    }
    #[getter]
    fn adv_floor(&self) -> f64 {
        self.inner.adv_floor
    }
    #[getter]
    fn adv_field(&self) -> Option<&str> {
        self.inner.adv_field.as_deref()
    }
    #[getter]
    fn min_trade_delta(&self) -> f64 {
        self.inner.min_trade_delta
    }
    #[getter]
    fn contract_multiplier(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        contract_multiplier_to_py(py, &self.inner.contract_multiplier)
    }
    #[getter]
    fn min_commission(&self) -> f64 {
        self.inner.min_commission
    }
    /// Deterministic canonical 16-hex SHA-256 fingerprint of this `ExecutionSpec` (`AF-099`).
    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.fingerprint()
    }

    /// Return a new `ExecutionSpec` with selected fields overridden.
    #[pyo3(signature = (**overrides))]
    fn replace(&self, overrides: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut next = self.inner.clone();
        if let Some(ov) = overrides {
            let mut unknown = BTreeSet::new();
            for (k, _) in ov.iter() {
                let ks: String = k.extract()?;
                if !EXECUTION_SPEC_FIELDS.contains(&ks.as_str()) {
                    unknown.insert(ks);
                }
            }
            if !unknown.is_empty() {
                let list: Vec<String> = unknown.into_iter().collect();
                return Err(PyTypeError::new_err(format!(
                    "ExecutionSpec.replace() got unexpected field(s): {list:?}"
                )));
            }
            for (k, v) in ov.iter() {
                let ks: String = k.extract()?;
                apply_execution_spec_field(&mut next, &ks, &v)?;
            }
        }
        Ok(Self { inner: next })
    }

    pub(crate) fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("tier", self.inner.tier.as_str())?;
        d.set_item("sizing", self.inner.sizing.as_deref())?;
        d.set_item("execution", self.inner.execution.as_str())?;
        d.set_item("fee", self.inner.fee)?;
        d.set_item("slippage", self.inner.slippage)?;
        d.set_item("buy_fee", self.inner.buy_fee)?;
        d.set_item("sell_fee", self.inner.sell_fee)?;
        d.set_item("buy_slippage", self.inner.buy_slippage)?;
        d.set_item("sell_slippage", self.inner.sell_slippage)?;
        d.set_item("fee_schedule", self.inner.fee_schedule.as_deref())?;
        d.set_item("booksize", self.inner.booksize)?;
        d.set_item("allow_cash", self.inner.allow_cash)?;
        d.set_item("tradable", self.inner.tradable)?;
        d.set_item("limit_rule", self.inner.limit_rule.as_str())?;
        d.set_item("lot_size", self.inner.lot_size)?;
        d.set_item("lot_rounding", self.inner.lot_rounding.as_str())?;
        d.set_item("extra_lag_sessions", self.inner.extra_lag_sessions)?;
        d.set_item("slippage_model", self.inner.slippage_model.as_str())?;
        d.set_item("impact_bps", self.inner.impact_bps)?;
        d.set_item("adv_floor", self.inner.adv_floor)?;
        d.set_item("adv_field", self.inner.adv_field.as_deref())?;
        d.set_item("min_trade_delta", self.inner.min_trade_delta)?;
        d.set_item(
            "contract_multiplier",
            contract_multiplier_to_py(py, &self.inner.contract_multiplier)?,
        )?;
        d.set_item("min_commission", self.inner.min_commission)?;
        Ok(d)
    }

    #[classmethod]
    pub(crate) fn from_dict(_cls: &Bound<'_, PyType>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut spec = ExecutionSpec::default();
        let items = data
            .call_method0("items")
            .map_err(|_| PyTypeError::new_err("ExecutionSpec.from_dict() expected a mapping"))?;
        let mut pairs: Vec<(String, Bound<'_, PyAny>)> = Vec::new();
        let mut unknown = BTreeSet::new();
        for entry in items.try_iter()? {
            let pair = entry?;
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
            let ks: String = k.extract()?;
            if !EXECUTION_SPEC_FIELDS.contains(&ks.as_str()) {
                unknown.insert(ks);
            } else {
                pairs.push((ks, v));
            }
        }
        if !unknown.is_empty() {
            let list: Vec<String> = unknown.into_iter().collect();
            return Err(PyValueError::new_err(format!(
                "ExecutionSpec.from_dict() got unknown field(s): {list:?}"
            )));
        }
        for (ks, v) in pairs {
            apply_execution_spec_field(&mut spec, &ks, &v)?;
        }
        Ok(Self { inner: spec })
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other_spec) = other.extract::<PyRef<'_, PyExecutionSpec>>() else {
            return Ok(py.NotImplemented());
        };
        match op {
            CompareOp::Eq => Ok((self.inner == other_spec.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            CompareOp::Ne => Ok((self.inner != other_spec.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }

    fn __repr__(&self) -> String {
        let s = &self.inner;
        format!(
            "ExecutionSpec(tier={:?}, sizing={:?}, execution={:?}, fee_schedule={:?}, booksize={}, allow_cash={}, limit_rule={:?}, lot_size={:?}, lot_rounding={:?}, extra_lag_sessions={}, contract_multiplier={:?}, min_commission={})",
            s.tier,
            s.sizing,
            s.execution,
            s.fee_schedule,
            s.booksize,
            s.allow_cash,
            s.limit_rule,
            s.lot_size,
            s.lot_rounding,
            s.extra_lag_sessions,
            s.contract_multiplier,
            s.min_commission,
        )
    }
}

// ---------------------------------------------------------------------------
// 2. BacktestSpec
// ---------------------------------------------------------------------------

/// Structured target descriptor for heterogeneous `lab.backtest_many(...)` runs.
#[pyclass(name = "BacktestSpec", from_py_object)]
pub struct PyBacktestSpec {
    pub(crate) target: Py<PyAny>,
    pub(crate) optimizer: Option<Py<PyAny>>,
    pub(crate) exec: Option<Py<PyAny>>,
    pub(crate) kwargs: Py<PyDict>,
}

impl Clone for PyBacktestSpec {
    fn clone(&self) -> Self {
        Python::attach(|py| Self {
            target: self.target.clone_ref(py),
            optimizer: self.optimizer.as_ref().map(|v| v.clone_ref(py)),
            exec: self.exec.as_ref().map(|v| v.clone_ref(py)),
            kwargs: self.kwargs.clone_ref(py),
        })
    }
}

#[pymethods]
impl PyBacktestSpec {
    #[new]
    #[pyo3(signature = (target, *, optimizer=None, exec=None, **kwargs))]
    fn new(
        py: Python<'_>,
        target: Py<PyAny>,
        optimizer: Option<Py<PyAny>>,
        exec: Option<Py<PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let kw_dict = PyDict::new(py);
        if let Some(kw) = kwargs {
            kw_dict.update(kw.as_mapping())?;
        }
        Ok(Self {
            target,
            optimizer,
            exec,
            kwargs: kw_dict.unbind(),
        })
    }

    #[getter]
    fn target(&self, py: Python<'_>) -> Py<PyAny> {
        self.target.clone_ref(py)
    }

    #[getter]
    fn optimizer(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.optimizer.as_ref().map(|v| v.clone_ref(py))
    }

    #[getter]
    fn exec(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.exec.as_ref().map(|v| v.clone_ref(py))
    }

    #[getter]
    fn kwargs(&self, py: Python<'_>) -> Py<PyDict> {
        self.kwargs.clone_ref(py)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let target_ty = self
            .target
            .bind(py)
            .get_type()
            .name()
            .map(|n| n.to_string())
            .unwrap_or_else(|_| "object".to_string());
        let opt_repr = match &self.optimizer {
            Some(o) => o.bind(py).repr()?.to_string(),
            None => "None".to_string(),
        };
        let exec_repr = match &self.exec {
            Some(e) => e.bind(py).repr()?.to_string(),
            None => "None".to_string(),
        };
        Ok(format!(
            "BacktestSpec(target={target_ty}, optimizer={opt_repr}, exec={exec_repr})"
        ))
    }
}

// ---------------------------------------------------------------------------
// 3. Tearsheet
// ---------------------------------------------------------------------------

/// Zero-dependency Rust-rendered factor/backtest tearsheet with native Jupyter display.
#[pyclass(name = "Tearsheet", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyTearsheet {
    #[pyo3(get)]
    pub(crate) svg: String,
    #[pyo3(get)]
    pub(crate) html: Option<String>,
    #[pyo3(get)]
    pub(crate) interactive: bool,
}

#[pymethods]
impl PyTearsheet {
    #[new]
    #[pyo3(signature = (svg, html=None, *, interactive=false))]
    fn new(svg: String, html: Option<String>, interactive: bool) -> Self {
        Self {
            svg,
            html,
            interactive,
        }
    }

    fn _repr_svg_(&self) -> String {
        self.svg.clone()
    }

    fn _repr_html_(&self) -> Option<String> {
        if self.interactive {
            self.html.clone()
        } else {
            None
        }
    }

    fn save<'py>(&self, py: Python<'py>, path: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let pathlib = PyModule::import(py, "pathlib")?;
        let out = pathlib
            .getattr("Path")?
            .call1((path,))?
            .call_method0("expanduser")?;
        let parent = out.getattr("parent")?;
        let mk_kwargs = PyDict::new(py);
        mk_kwargs.set_item("parents", true)?;
        mk_kwargs.set_item("exist_ok", true)?;
        parent.call_method("mkdir", (), Some(&mk_kwargs))?;

        let suffix: String = out.getattr("suffix")?.extract()?;
        let lower = suffix.to_ascii_lowercase();
        let content: String = if lower == ".html" || lower == ".htm" {
            match &self.html {
                Some(h) => h.clone(),
                None => format!(
                    "<!DOCTYPE html><html><head><meta charset='utf-8'></head>\
                     <body style='margin:0;padding:12px;background:#fff;'>{}</body></html>",
                    self.svg
                ),
            }
        } else {
            self.svg.clone()
        };
        let wr_kwargs = PyDict::new(py);
        wr_kwargs.set_item("encoding", "utf-8")?;
        out.call_method("write_text", (content,), Some(&wr_kwargs))?;
        Ok(out)
    }

    fn __repr__(&self) -> String {
        let mode = if self.interactive {
            "interactive-html"
        } else {
            "svg"
        };
        format!("Tearsheet(mode='{mode}', svg_bytes={})", self.svg.len())
    }
}

// ---------------------------------------------------------------------------
// 4. QuantileReport (read-only Mapping)
// ---------------------------------------------------------------------------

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
pub struct PyQuantileReport {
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
        let oos = self._oos_start.clone();
        Ok(format!(
            "QuantileReport(execution={exec:?}, keys={}, oos_start={oos:?})",
            dict.len()
        ))
    }
}

// ---------------------------------------------------------------------------
// 5. QuantileReportCollection (read-only Mapping)
// ---------------------------------------------------------------------------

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
pub struct PyQuantileReportCollection {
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

// ---------------------------------------------------------------------------
// 6. BacktestResult (read-only Mapping)
// ---------------------------------------------------------------------------

fn normalize_summary_in_dict(py: Python<'_>, dict: &Bound<'_, PyDict>) -> PyResult<()> {
    if let Some(summary_any) = dict.get_item("summary")?
        && let Ok(summary_dict) = summary_any.cast::<PyDict>()
    {
        let s = summary_dict.copy()?;
        let tv2 = safe_float(s.get_item("avg_daily_turnover")?).unwrap_or(0.0);
        if !s.contains("avg_daily_turnover_2way")? {
            s.set_item("avg_daily_turnover_2way", tv2)?;
        }
        if !s.contains("avg_daily_turnover_1way")? {
            s.set_item("avg_daily_turnover_1way", 0.5 * tv2)?;
        }
        let _ = py;
        dict.set_item("summary", s)?;
    }
    Ok(())
}

fn backtest_curve_from_dict(
    dict: &Bound<'_, PyDict>,
    name: &str,
    is_benchmark: bool,
) -> PyResult<BacktestCurve> {
    let dates = extract_string_vec(dict, "dates")?;
    let nav = extract_f64_vec(dict, "nav")?;
    let summary = dict.get_item("summary")?;
    let (sharpe, ann_return, max_drawdown) = match &summary {
        Some(s) => (
            safe_float(py_mapping_get_str(s, "sharpe")?),
            safe_float(py_mapping_get_str(s, "ann_return")?),
            safe_float(py_mapping_get_str(s, "max_drawdown")?),
        ),
        None => (None, None, None),
    };
    Ok(BacktestCurve {
        name: name.to_string(),
        dates,
        nav,
        sharpe,
        ann_return,
        max_drawdown,
        is_benchmark,
    })
}

fn backtest_metrics_from_dict(
    dict: &Bound<'_, PyDict>,
    name: &str,
) -> PyResult<BacktestCurveMetricsInput> {
    let dates = extract_string_vec(dict, "dates")?;
    let returns = extract_f64_vec(dict, "returns")?;
    let summary = dict.get_item("summary")?;
    let default_active = (dates.len() as i64 - 1).max(0);
    let (active_days, total_return, ann_return, ann_vol, sharpe, max_drawdown, calmar, tv1, tv2) =
        match &summary {
            Some(s) => {
                let tv2 = safe_float(py_mapping_get_str(s, "avg_daily_turnover_2way")?)
                    .or_else(|| {
                        safe_float(py_mapping_get_str(s, "avg_daily_turnover").ok().flatten())
                    })
                    .unwrap_or(0.0);
                let tv1 = safe_float(py_mapping_get_str(s, "avg_daily_turnover_1way")?)
                    .unwrap_or(0.5 * tv2);
                let active_days = py_mapping_get_str(s, "active_days")?
                    .and_then(|v| v.extract::<i64>().ok())
                    .unwrap_or(default_active);
                (
                    active_days,
                    safe_float(py_mapping_get_str(s, "total_return")?),
                    safe_float(py_mapping_get_str(s, "ann_return")?),
                    safe_float(py_mapping_get_str(s, "ann_vol")?),
                    safe_float(py_mapping_get_str(s, "sharpe")?),
                    safe_float(py_mapping_get_str(s, "max_drawdown")?),
                    safe_float(py_mapping_get_str(s, "calmar")?),
                    tv1,
                    tv2,
                )
            }
            None => (default_active, None, None, None, None, None, None, 0.0, 0.0),
        };
    let turnover_1way_series = extract_f64_vec(dict, "turnover")
        .ok()
        .filter(|v| v.len() == dates.len())
        .map(|v| v.into_iter().map(|x| 0.5 * x).collect());
    let cash_ratio_series = extract_f64_vec(dict, "cash_ratio")
        .ok()
        .filter(|v| v.len() == dates.len());
    let n_holdings_series = extract_f64_vec(dict, "n_holdings")
        .ok()
        .filter(|v| v.len() == dates.len());
    Ok(BacktestCurveMetricsInput {
        name: name.to_string(),
        dates,
        returns,
        active_days,
        total_return,
        ann_return,
        ann_vol,
        sharpe,
        max_drawdown,
        calmar,
        avg_daily_turnover_1way: tv1,
        avg_daily_turnover_2way: tv2,
        turnover_1way_series,
        cash_ratio_series,
        n_holdings_series,
        n_eff: None,
        dsr_cum: None,
    })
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

pub(crate) fn new_backtest_result_from_mapping<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    name: Option<String>,
    booksize: f64,
    compound: bool,
) -> PyResult<Bound<'py, PyBacktestResult>> {
    let dict = PyDict::new(py);
    update_dict_from_mapping(&dict, data)?;
    normalize_summary_in_dict(py, &dict)?;
    Bound::new(
        py,
        PyBacktestResult {
            data: dict.unbind(),
            _name: name,
            _booksize: booksize,
            _compound: compound,
        },
    )
}

fn build_backtest_record_batch(dict: &Bound<'_, PyDict>) -> PyResult<RecordBatch> {
    let dates = extract_string_vec(dict, "dates")?;
    let nav = extract_f64_vec(dict, "nav")?;
    let returns = extract_f64_vec(dict, "returns")?;
    let turnover = extract_f64_vec(dict, "turnover")?;
    let turnover_1way: Vec<f64> = turnover.iter().map(|&v| 0.5 * v).collect();
    let turnover_2way = turnover.clone();
    let dd = compute_drawdown(&nav);

    let mut fields = vec![
        Field::new("trade_date", DataType::Utf8, false),
        Field::new("nav", DataType::Float64, false),
        Field::new("return", DataType::Float64, false),
        Field::new("drawdown", DataType::Float64, false),
        Field::new("turnover", DataType::Float64, false),
        Field::new("turnover_1way", DataType::Float64, false),
        Field::new("turnover_2way", DataType::Float64, false),
    ];
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            dates.iter().map(String::as_str),
        )),
        Arc::new(Float64Array::from(nav)),
        Arc::new(Float64Array::from(returns)),
        Arc::new(Float64Array::from(dd)),
        Arc::new(Float64Array::from(turnover)),
        Arc::new(Float64Array::from(turnover_1way)),
        Arc::new(Float64Array::from(turnover_2way)),
    ];

    for opt_key in ["cost", "n_holdings", "cash_ratio"] {
        if let Some(val) = dict.get_item(opt_key)?
            && let Ok(list) = val.cast::<PyList>()
        {
            if opt_key == "n_holdings" {
                let mut ints: Option<Vec<i64>> = Some(Vec::with_capacity(list.len()));
                for item in list.iter() {
                    if let Ok(v) = item.extract::<i64>() {
                        if let Some(ref mut vec) = ints {
                            vec.push(v);
                        }
                    } else {
                        ints = None;
                        break;
                    }
                }
                if let Some(vec) = ints {
                    fields.push(Field::new(opt_key, DataType::Int64, false));
                    arrays.push(Arc::new(Int64Array::from(vec)));
                } else {
                    let floats: Vec<f64> = list
                        .iter()
                        .map(|x| x.extract::<f64>())
                        .collect::<PyResult<_>>()?;
                    fields.push(Field::new(opt_key, DataType::Float64, false));
                    arrays.push(Arc::new(Float64Array::from(floats)));
                }
            } else {
                let floats: Vec<f64> = list
                    .iter()
                    .map(|x| x.extract::<f64>())
                    .collect::<PyResult<_>>()?;
                fields.push(Field::new(opt_key, DataType::Float64, false));
                arrays.push(Arc::new(Float64Array::from(floats)));
            }
        }
    }

    let schema = Arc::new(Schema::new(fields));
    RecordBatch::try_new(schema, arrays).map_err(|e| {
        PyValueError::new_err(format!("failed to build BacktestResult RecordBatch: {e}"))
    })
}

/// Read-only `Mapping` backtest result returned by `lab.backtest(...)` and `lab.benchmark(...)`.
///
/// Key surfaces:
/// - Mapping keys: `dates`, `returns`, `nav`, `pnl`, `turnover`, `summary`, optional `cost`, `n_holdings`, `cash_ratio`.
/// - Quick properties: `.cagr`, `.sharpe`, `.max_drawdown`, `.metrics` / `.summary_dict()`.
/// - Analytics & exports: `.slice(start, end)`, `.to_polars()`, `.to_pandas()`, `.periodic_table(freq)`,
///   `.monthly_matrix()`, `.rolling_metrics(window)`, `.tearsheet(...)`, `.plot(...)`.
#[pyclass(name = "BacktestResult", mapping)]
pub struct PyBacktestResult {
    data: Py<PyDict>,
    #[pyo3(get, set)]
    _name: Option<String>,
    #[pyo3(get)]
    _booksize: f64,
    #[pyo3(get)]
    _compound: bool,
}

impl PyBacktestResult {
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
            .unwrap_or_else(|| pyo3::types::PyBool::new(py, false).to_owned().into_any());
        let turnover_convention = dict
            .get_item("turnover_convention")?
            .unwrap_or_else(|| pyo3::types::PyString::new(py, "two_sided").into_any());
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
        normalize_summary_in_dict(py, &dict)?;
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

    // -----------------------------------------------------------------------
    // AF-045 ergonomics: compact properties, summary_dict(), __repr__, to_pandas()
    // -----------------------------------------------------------------------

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
        let dict = self.as_dict(py);
        let dates = extract_string_vec(dict, "dates")?;
        let returns = extract_f64_vec(dict, "returns")?;
        let nav = extract_f64_vec(dict, "nav")?;
        let pnl = extract_f64_vec(dict, "pnl")?;
        let turnover = extract_f64_vec(dict, "turnover")?;
        let turnover_1way: Vec<f64> = turnover.iter().map(|&v| 0.5 * v).collect();
        let turnover_2way = turnover.clone();
        let dd = compute_drawdown(&nav);

        let mut fields = vec![
            Field::new("date", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("returns", DataType::Float64, false),
            Field::new("return", DataType::Float64, false),
            Field::new("nav", DataType::Float64, false),
            Field::new("pnl", DataType::Float64, false),
            Field::new("turnover", DataType::Float64, false),
            Field::new("turnover_1way", DataType::Float64, false),
            Field::new("turnover_2way", DataType::Float64, false),
            Field::new("drawdown", DataType::Float64, false),
        ];
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(
                dates.iter().map(String::as_str),
            )),
            Arc::new(StringArray::from(dates)),
            Arc::new(Float64Array::from(returns.clone())),
            Arc::new(Float64Array::from(returns)),
            Arc::new(Float64Array::from(nav)),
            Arc::new(Float64Array::from(pnl)),
            Arc::new(Float64Array::from(turnover)),
            Arc::new(Float64Array::from(turnover_1way)),
            Arc::new(Float64Array::from(turnover_2way)),
            Arc::new(Float64Array::from(dd)),
        ];

        for opt_key in ["cost", "n_holdings", "cash_ratio"] {
            if let Some(val) = dict.get_item(opt_key)?
                && let Ok(list) = val.cast::<PyList>()
            {
                if opt_key == "n_holdings" {
                    let mut ints: Option<Vec<i64>> = Some(Vec::with_capacity(list.len()));
                    for item in list.iter() {
                        if let Ok(v) = item.extract::<i64>() {
                            if let Some(ref mut vec) = ints {
                                vec.push(v);
                            }
                        } else {
                            ints = None;
                            break;
                        }
                    }
                    if let Some(vec) = ints {
                        fields.push(Field::new(opt_key, DataType::Int64, false));
                        arrays.push(Arc::new(Int64Array::from(vec)));
                    } else {
                        let floats: Vec<f64> = list
                            .iter()
                            .map(|x| x.extract::<f64>())
                            .collect::<PyResult<_>>()?;
                        fields.push(Field::new(opt_key, DataType::Float64, false));
                        arrays.push(Arc::new(Float64Array::from(floats)));
                    }
                } else {
                    let floats: Vec<f64> = list
                        .iter()
                        .map(|x| x.extract::<f64>())
                        .collect::<PyResult<_>>()?;
                    fields.push(Field::new(opt_key, DataType::Float64, false));
                    arrays.push(Arc::new(Float64Array::from(floats)));
                }
            }
        }

        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(schema, arrays)
            .map_err(|e| PyValueError::new_err(format!("BacktestResult.to_pandas failed: {e}")))?;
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

    // -----------------------------------------------------------------------
    // AF-061: Multi-granularity PM tearsheet & regime diagnostics
    // -----------------------------------------------------------------------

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
        if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "periods_per_year must be finite > 0.0 (got {periods_per_year})"
            )));
        }
        let pfreq = match freq.to_ascii_uppercase().as_str() {
            "M" | "ME" | "MONTHLY" => alfars_diag::tearsheet_metrics::PeriodicFreq::Monthly,
            "W" | "W-FRI" | "WEEKLY" => alfars_diag::tearsheet_metrics::PeriodicFreq::Weekly,
            "Y" | "YE" | "A" | "YEARLY" => alfars_diag::tearsheet_metrics::PeriodicFreq::Yearly,
            other => {
                return Err(PyValueError::new_err(format!(
                    "periodic_table freq must be 'M', 'W', or 'Y' (got {other:?})"
                )));
            }
        };
        let dict = self.as_dict(py);
        let metrics = backtest_metrics_from_dict(dict, "Strategy")?;
        let naive_dates = parse_ymd_dates(&metrics.dates);
        let bm_aligned = extract_aligned_benchmark_returns(py, &metrics.dates, benchmark)?;
        let input = alfars_diag::tearsheet_metrics::BacktestSeriesInput {
            dates: &naive_dates,
            returns: &metrics.returns,
            turnover_1way: metrics.turnover_1way_series.as_deref(),
            cash_ratio: metrics.cash_ratio_series.as_deref(),
            n_holdings: metrics.n_holdings_series.as_deref(),
        };
        let rows = alfars_diag::tearsheet_metrics::compute_periodic_table(
            &input,
            pfreq,
            bm_aligned.as_deref(),
            periods_per_year,
        );
        let has_bm = bm_aligned.is_some();
        let mut fields = vec![
            Field::new("period", DataType::Utf8, false),
            Field::new("n_days", DataType::Int64, false),
            Field::new("ret", DataType::Float64, true),
            Field::new("vol_ann", DataType::Float64, true),
            Field::new("mdd", DataType::Float64, true),
            Field::new("to_1way_mean", DataType::Float64, true),
            Field::new("cash_mean", DataType::Float64, true),
        ];
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.period.as_str()),
            )),
            Arc::new(Int64Array::from_iter_values(
                rows.iter().map(|r| r.n_days as i64),
            )),
            Arc::new(Float64Array::from_iter(
                rows.iter().map(|r| r.ret.is_finite().then_some(r.ret)),
            )),
            Arc::new(Float64Array::from_iter(
                rows.iter()
                    .map(|r| r.vol_ann.is_finite().then_some(r.vol_ann)),
            )),
            Arc::new(Float64Array::from_iter(
                rows.iter().map(|r| r.mdd.is_finite().then_some(r.mdd)),
            )),
            Arc::new(Float64Array::from_iter(
                rows.iter()
                    .map(|r| r.to_1way_mean.is_finite().then_some(r.to_1way_mean)),
            )),
            Arc::new(Float64Array::from_iter(
                rows.iter()
                    .map(|r| r.cash_mean.is_finite().then_some(r.cash_mean)),
            )),
        ];
        if has_bm {
            fields.push(Field::new("bm_ret", DataType::Float64, true));
            fields.push(Field::new("active_ret", DataType::Float64, true));
            fields.push(Field::new("beat_bm", DataType::Boolean, true));
            arrays.push(Arc::new(Float64Array::from_iter(
                rows.iter()
                    .map(|r| r.bm_ret.is_finite().then_some(r.bm_ret)),
            )));
            arrays.push(Arc::new(Float64Array::from_iter(
                rows.iter()
                    .map(|r| r.active_ret.is_finite().then_some(r.active_ret)),
            )));
            arrays.push(Arc::new(BooleanArray::from_iter(
                rows.iter().map(|r| r.beat_bm),
            )));
        }
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)
            .map_err(|e| PyValueError::new_err(format!("periodic_table RecordBatch: {e}")))?;
        if as_polars {
            record_batch_to_polars(py, batch)
        } else {
            record_batch_to_pandas(py, batch)
        }
    }

    /// Compute calendar Year x Month return matrix with `YTD` column (`AF-061`).
    #[pyo3(signature = (*, as_polars=false))]
    fn monthly_matrix<'py>(&self, py: Python<'py>, as_polars: bool) -> PyResult<Bound<'py, PyAny>> {
        let dict = self.as_dict(py);
        let metrics = backtest_metrics_from_dict(dict, "Strategy")?;
        let naive_dates = parse_ymd_dates(&metrics.dates);
        let input = alfars_diag::tearsheet_metrics::BacktestSeriesInput {
            dates: &naive_dates,
            returns: &metrics.returns,
            turnover_1way: None,
            cash_ratio: None,
            n_holdings: None,
        };
        let rows = alfars_diag::tearsheet_metrics::compute_monthly_matrix(&input);
        const MONTH_NAMES: [&str; 12] = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ];
        let mut fields = vec![Field::new("year", DataType::Int64, false)];
        let mut arrays: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| i64::from(r.year)),
        ))];
        for (m_idx, &m_name) in MONTH_NAMES.iter().enumerate() {
            fields.push(Field::new(m_name, DataType::Float64, true));
            arrays
                .push(Arc::new(Float64Array::from_iter(rows.iter().map(|r| {
                    r.months[m_idx].is_finite().then_some(r.months[m_idx])
                }))));
        }
        fields.push(Field::new("YTD", DataType::Float64, true));
        arrays.push(Arc::new(Float64Array::from_iter(
            rows.iter().map(|r| r.ytd.is_finite().then_some(r.ytd)),
        )));
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)
            .map_err(|e| PyValueError::new_err(format!("monthly_matrix RecordBatch: {e}")))?;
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
        if window < 2 {
            return Err(PyValueError::new_err(format!(
                "rolling_metrics window must be >= 2 (got {window})"
            )));
        }
        let window_usize = usize::try_from(window).map_err(|_| {
            PyValueError::new_err(format!(
                "rolling_metrics window out of range (got {window})"
            ))
        })?;
        if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "periods_per_year must be finite > 0.0 (got {periods_per_year})"
            )));
        }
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
        let rows = alfars_diag::tearsheet_metrics::compute_rolling_metrics(
            &input,
            window_usize,
            bm_aligned.as_deref(),
            &rf_vec,
            periods_per_year,
        );
        let has_bm = bm_aligned.is_some();
        let mut fields = vec![
            Field::new("date", DataType::Utf8, false),
            Field::new("ret", DataType::Float64, true),
            Field::new("vol_ann", DataType::Float64, true),
            Field::new("sharpe", DataType::Float64, true),
            Field::new("mdd", DataType::Float64, true),
        ];
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.date.as_str()),
            )),
            Arc::new(Float64Array::from_iter(
                rows.iter().map(|r| r.ret.is_finite().then_some(r.ret)),
            )),
            Arc::new(Float64Array::from_iter(
                rows.iter()
                    .map(|r| r.vol_ann.is_finite().then_some(r.vol_ann)),
            )),
            Arc::new(Float64Array::from_iter(
                rows.iter()
                    .map(|r| r.sharpe.is_finite().then_some(r.sharpe)),
            )),
            Arc::new(Float64Array::from_iter(
                rows.iter().map(|r| r.mdd.is_finite().then_some(r.mdd)),
            )),
        ];
        if has_bm {
            fields.push(Field::new("active_ret", DataType::Float64, true));
            fields.push(Field::new("ir", DataType::Float64, true));
            fields.push(Field::new("beta", DataType::Float64, true));
            arrays.push(Arc::new(Float64Array::from_iter(
                rows.iter()
                    .map(|r| r.active_ret.is_finite().then_some(r.active_ret)),
            )));
            arrays.push(Arc::new(Float64Array::from_iter(
                rows.iter().map(|r| r.ir.is_finite().then_some(r.ir)),
            )));
            arrays.push(Arc::new(Float64Array::from_iter(
                rows.iter().map(|r| r.beta.is_finite().then_some(r.beta)),
            )));
        }
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)
            .map_err(|e| PyValueError::new_err(format!("rolling_metrics RecordBatch: {e}")))?;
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
        super::conversions::serde_to_py_dict(py, &ts)
    }
}

fn extract_rf_per_period(
    rf: Option<&Bound<'_, PyAny>>,
    dates: &[String],
    periods_per_year: f64,
) -> PyResult<Vec<f64>> {
    if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "periods_per_year must be finite > 0.0 (got {periods_per_year})"
        )));
    }
    let Some(obj) = rf else {
        return Ok(Vec::new());
    };
    if obj.is_none() {
        return Ok(Vec::new());
    }
    if obj.is_instance_of::<PyBool>()
        || obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
    {
        return Err(PyTypeError::new_err(
            "rf must be a float, a per-period float sequence, or a date-keyed Mapping[date, float]",
        ));
    }
    if let Ok(v) = obj.extract::<f64>() {
        if !v.is_finite() {
            return Err(PyValueError::new_err("rf must be finite"));
        }
        return Ok(vec![v / periods_per_year]);
    }
    // Python dict or Mapping: align per-period risk-free values by canonical YYYY-MM-DD date key.
    if obj.is_instance_of::<PyDict>() || (obj.hasattr("items")? && obj.hasattr("get")?) {
        let items = obj.call_method0("items")?;
        let mut by_date: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
        for entry in items.try_iter()? {
            let pair = entry?;
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
            let key_iso = normalize_naive_date(&k, "rf")?
                .format("%Y-%m-%d")
                .to_string();
            if v.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(
                    "rf mapping values must be finite floats, not bool",
                ));
            }
            let val: f64 = v
                .extract()
                .map_err(|_| PyTypeError::new_err("rf mapping values must be finite floats"))?;
            if !val.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "rf value for date {key_iso:?} must be finite (got {val})"
                )));
            }
            by_date.insert(key_iso, val);
        }
        return Ok(dates
            .iter()
            .map(|d| by_date.get(d).copied().unwrap_or(f64::NAN))
            .collect());
    }
    let mut vals = Vec::with_capacity(dates.len());
    for (idx, item) in obj.try_iter()?.enumerate() {
        let elem = item?;
        if elem.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(
                "rf sequence values must be finite floats, not bool",
            ));
        }
        let val: f64 = elem
            .extract()
            .map_err(|_| PyTypeError::new_err("rf sequence values must be numeric floats"))?;
        if !val.is_finite() {
            return Err(PyValueError::new_err(format!(
                "rf[{idx}] must be finite (got {val})"
            )));
        }
        vals.push(val);
    }
    if !dates.is_empty() && !vals.is_empty() && vals.len() != 1 && vals.len() != dates.len() {
        return Err(PyValueError::new_err(format!(
            "rf sequence length ({}) does not match dates length ({})",
            vals.len(),
            dates.len()
        )));
    }
    Ok(vals)
}

fn extract_aligned_benchmark_returns(
    py: Python<'_>,
    dates: &[String],
    benchmark: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Vec<f64>>> {
    let Some(bm_any) = benchmark else {
        return Ok(None);
    };
    if bm_any.is_none() {
        return Ok(None);
    }
    let bm_dict: Bound<'_, PyDict> = if let Ok(bm_res) = bm_any.cast::<PyBacktestResult>() {
        bm_res.borrow().as_dict(py).clone()
    } else if let Ok(d) = bm_any.cast::<PyDict>() {
        d.clone()
    } else {
        let wrapped = new_backtest_result_from_mapping(py, bm_any, None, 1.0, true)?;
        wrapped.borrow().as_dict(py).clone()
    };
    let bm_dates = extract_string_vec(&bm_dict, "dates")?;
    let bm_rets = extract_f64_vec(&bm_dict, "returns")?;
    let map: std::collections::HashMap<&str, f64> = bm_dates
        .iter()
        .zip(bm_rets.iter())
        .map(|(d, &r)| (d.as_str(), r))
        .collect();
    let aligned: Vec<f64> = dates
        .iter()
        .map(|d| map.get(d.as_str()).copied().unwrap_or(f64::NAN))
        .collect();
    Ok(Some(aligned))
}

// ---------------------------------------------------------------------------
// 7. BacktestComparison (read-only Mapping)
// ---------------------------------------------------------------------------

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
        type PmColSpec = (
            &'static str,
            fn(&alfars_lab::execution::reports::PmComparisonRowMetrics) -> Option<f64>,
        );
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
pub struct PyBacktestComparison {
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

// ---------------------------------------------------------------------------
// 8. EpochView
// ---------------------------------------------------------------------------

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

/// Read-only epoch face (`lab.epoch`): `cutoff` (ISO date str or None) + `generation`.
#[pyclass(name = "EpochView", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub struct PyEpochView {
    #[pyo3(get)]
    cutoff: Option<String>,
    #[pyo3(get)]
    generation: i64,
}

impl PyEpochView {
    pub(crate) fn from_parts(cutoff: Option<String>, generation: i64) -> Self {
        Self { cutoff, generation }
    }
}

#[pymethods]
impl PyEpochView {
    #[new]
    #[pyo3(signature = (cutoff, generation))]
    fn new(cutoff: Option<String>, generation: i64) -> Self {
        Self { cutoff, generation }
    }

    fn __repr__(&self) -> String {
        match &self.cutoff {
            Some(c) => format!("EpochView(cutoff='{c}', generation={})", self.generation),
            None => format!("EpochView(cutoff=None, generation={})", self.generation),
        }
    }
}
