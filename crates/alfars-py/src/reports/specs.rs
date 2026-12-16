//! Declarative execution/backtest specifications, SVG/HTML tearsheets, and
//! epoch views (`ExecutionSpec`, `BacktestSpec`, `Tearsheet`, `EpochView`).

use std::collections::BTreeSet;

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyModule, PyType};

use alfars_lab::execution::reports::ExecutionSpec;

use crate::conversions::{contract_multiplier_to_py, parse_contract_multiplier_arg};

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
pub(crate) struct PyExecutionSpec {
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
        let fmt_opt_str = |opt: &Option<String>| match opt {
            Some(v) => format!("{v:?}"),
            None => "None".to_string(),
        };
        let fmt_bool = |b: bool| if b { "True" } else { "False" };
        let lot_size = match s.lot_size {
            Some(v) => v.to_string(),
            None => "None".to_string(),
        };
        let mult = match &s.contract_multiplier {
            None => "None".to_string(),
            Some(alfars_lab::ContractMultiplierSpec::Scalar(v)) => format!("{v}"),
            Some(alfars_lab::ContractMultiplierSpec::Field(f)) => format!("{f:?}"),
            Some(alfars_lab::ContractMultiplierSpec::Map(m)) => {
                let items: Vec<String> = m.iter().map(|(k, v)| format!("{k:?}: {v}")).collect();
                format!("{{{}}}", items.join(", "))
            }
        };
        format!(
            "ExecutionSpec(tier={:?}, sizing={}, execution={:?}, fee_schedule={}, booksize={}, allow_cash={}, limit_rule={:?}, lot_size={}, lot_rounding={:?}, extra_lag_sessions={}, contract_multiplier={}, min_commission={})",
            s.tier,
            fmt_opt_str(&s.sizing),
            s.execution,
            fmt_opt_str(&s.fee_schedule),
            s.booksize,
            fmt_bool(s.allow_cash),
            s.limit_rule,
            lot_size,
            s.lot_rounding,
            s.extra_lag_sessions,
            mult,
            s.min_commission,
        )
    }
}

/// Structured target descriptor for heterogeneous `lab.backtest_many(...)` runs.
#[pyclass(name = "BacktestSpec", from_py_object)]
pub(crate) struct PyBacktestSpec {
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

/// Zero-dependency Rust-rendered factor/backtest tearsheet with native Jupyter display.
#[pyclass(name = "Tearsheet", from_py_object)]
#[derive(Debug, Clone)]
pub(crate) struct PyTearsheet {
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

    pub(super) fn save<'py>(
        &self,
        py: Python<'py>,
        path: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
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

/// Read-only epoch face (`lab.epoch`): `cutoff` (ISO date str or None) + `generation`.
#[pyclass(name = "EpochView", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub(crate) struct PyEpochView {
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
