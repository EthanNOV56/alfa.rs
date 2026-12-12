//! Cross-asset market rollup join specifications (`IntradayRollupJoin`,
//! `FuturesRollJoin`, `OptionSurfaceJoin`).

use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyString, PyTuple};

use alfars_data::panel::dataspec::{
    FuturesRollJoinSpec, IntradayRollupJoinSpec, OptionSurfaceJoinSpec,
};

use super::extract::{
    extract_join_by_keys, extract_str_seq, is_mapping, json_value_to_py, map_data_err,
    mapping_str_pairs, py_type_name,
};
use super::sources::{PySessionClock, extract_opt_session_clock, extract_table_source};

fn extract_ordered_str_pairs(
    obj: Option<&Bound<'_, PyAny>>,
    ctx: &str,
) -> PyResult<Vec<(String, String)>> {
    let Some(val) = obj else {
        return Ok(Vec::new());
    };
    if val.is_none() {
        return Ok(Vec::new());
    }
    if is_mapping(val) {
        return mapping_str_pairs(val, ctx);
    }
    if val.is_instance_of::<PyString>() || val.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{ctx} expected a mapping or sequence of (name, expr) pairs (got {})",
            py_type_name(val)
        )));
    }
    let mut out = Vec::new();
    for item in val.try_iter()? {
        let entry = item?;
        let (k, v): (String, String) = entry.extract().map_err(|_| {
            PyTypeError::new_err(format!(
                "{ctx} sequence items must be 2-tuples (name: str, expr: str)"
            ))
        })?;
        out.push((k, v));
    }
    Ok(out)
}

/// Intraday bar/tick rollup join aggregating sub-daily market data onto daily trading sessions.
#[pyclass(name = "IntradayRollupJoin", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyIntradayRollupJoin {
    pub(crate) inner: IntradayRollupJoinSpec,
    source_py: Arc<Py<PyAny>>,
}

#[pymethods]
impl PyIntradayRollupJoin {
    #[new]
    #[pyo3(signature = (
        source,
        *,
        by=None,
        left_on=None,
        right_on=None,
        bar_derived=None,
        aggs=None,
        bar_cutoff_time=None,
        filter=None,
        session_clock=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataSpec join specification signature"
    )]
    fn new(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        by: Option<&Bound<'_, PyAny>>,
        left_on: Option<String>,
        right_on: Option<String>,
        bar_derived: Option<&Bound<'_, PyAny>>,
        aggs: Option<&Bound<'_, PyAny>>,
        bar_cutoff_time: Option<String>,
        filter: Option<String>,
        session_clock: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let (ts, source_py) = extract_table_source(py, source)?;
        let (eff_by, eff_left, eff_right) = match by {
            Some(b) => extract_join_by_keys(b, left_on, right_on, "IntradayRollupJoin")?,
            None => ("ts_code".to_string(), left_on, right_on),
        };
        let left_key = eff_left.unwrap_or_else(|| eff_by.clone());
        let right_key = eff_right.unwrap_or(eff_by);
        let bar_derived_vec =
            extract_ordered_str_pairs(bar_derived, "IntradayRollupJoin.bar_derived")?;
        let aggs_vec = extract_ordered_str_pairs(aggs, "IntradayRollupJoin.aggs")?;
        let clock = extract_opt_session_clock(session_clock)?;

        let inner = IntradayRollupJoinSpec {
            source: ts,
            left_key,
            right_key,
            bar_derived: bar_derived_vec,
            aggs: aggs_vec,
            bar_cutoff_time,
            filter,
            session_clock: clock,
        };
        inner.validate().map_err(map_data_err)?;
        Ok(Self { inner, source_py })
    }

    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.source_py.as_ref().bind(py).clone()
    }
    #[getter]
    fn left_key(&self) -> &str {
        &self.inner.left_key
    }
    #[getter]
    fn right_key(&self) -> &str {
        &self.inner.right_key
    }
    #[getter]
    fn bar_derived<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.bar_derived)
    }
    #[getter]
    fn aggs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (col, expr) in &self.inner.aggs {
            d.set_item(col, expr)?;
        }
        Ok(d)
    }
    #[getter]
    fn bar_cutoff_time(&self) -> Option<&str> {
        self.inner.bar_cutoff_time.as_deref()
    }
    #[getter]
    fn filter(&self) -> Option<&str> {
        self.inner.filter.as_deref()
    }
    #[getter]
    fn session_clock(&self) -> Option<PySessionClock> {
        self.inner
            .session_clock
            .clone()
            .map(|inner| PySessionClock { inner })
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    fn __repr__(&self) -> String {
        format!(
            "IntradayRollupJoin(source={}, aggs={}, bar_cutoff_time={:?})",
            self.inner.source.source.to_json_repr(),
            self.inner.aggs.len(),
            self.inner.bar_cutoff_time,
        )
    }
}

/// Strictly causal futures continuous-contract & term-structure join (`AF-086`, `AF-131`).
///
/// Key capabilities:
/// - `slots`: any non-empty subset of `"dominant"`, `"sub_dominant"` (2nd highest by `rank_by`
///   after excluding `dominant`), `"near"`, `"next"`, `"far"`.
/// - `expiry_col`: optional explicit expiry-date column (e.g. `"delist_date"`); when `None`,
///   expiry is inferred deterministically from the contract ticker YYMM suffix (3-digit CZCE or
///   4-digit SHFE/DCE/CFFEX/INE/GFEX format) and emits `<slot>_dte` days-to-expiry columns.
/// - `compute_roll_adjusted_ret=True`: emits causal `roll_adj_ret`, `is_roll_day`, cumulative
///   multiplicative `roll_factor`, and forward-adjusted `roll_adj_open`, `roll_adj_high`,
///   `roll_adj_low`, `roll_adj_close` (using only strictly causal `<= t` information).
#[pyclass(name = "FuturesRollJoin", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyFuturesRollJoin {
    pub(crate) inner: FuturesRollJoinSpec,
    source_py: Arc<Py<PyAny>>,
}

#[pymethods]
impl PyFuturesRollJoin {
    #[new]
    #[pyo3(signature = (
        source,
        *,
        product_col="fut_code",
        contract_col="ts_code",
        expiry_col=None,
        rank_by="oi",
        decision_lag_td=1,
        monotonic_forward=true,
        confirm_days=1,
        slots=None,
        fields=None,
        compute_roll_adjusted_ret=true,
        filter=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataSpec join specification signature"
    )]
    fn new(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        product_col: &str,
        contract_col: &str,
        expiry_col: Option<String>,
        rank_by: &str,
        decision_lag_td: i64,
        monotonic_forward: bool,
        confirm_days: i64,
        slots: Option<&Bound<'_, PyAny>>,
        fields: Option<&Bound<'_, PyAny>>,
        compute_roll_adjusted_ret: bool,
        filter: Option<String>,
    ) -> PyResult<Self> {
        if decision_lag_td < 1 {
            return Err(PyValueError::new_err(format!(
                "FuturesRollJoin.decision_lag_td must be >= 1 (got {decision_lag_td}); zero-lag selection leaks same-day OI/volume"
            )));
        }
        if confirm_days < 1 {
            return Err(PyValueError::new_err(format!(
                "FuturesRollJoin.confirm_days must be >= 1 (got {confirm_days})"
            )));
        }
        let (ts, source_py) = extract_table_source(py, source)?;
        let slots_vec = match slots {
            None => vec![
                "dominant".into(),
                "near".into(),
                "next".into(),
                "far".into(),
            ],
            Some(v) if v.is_none() => vec![
                "dominant".into(),
                "near".into(),
                "next".into(),
                "far".into(),
            ],
            Some(v) => extract_str_seq(v, "FuturesRollJoin.slots")?,
        };
        let fields_vec = match fields {
            None => vec![
                "open".into(),
                "high".into(),
                "low".into(),
                "close".into(),
                "settle".into(),
                "vol".into(),
                "oi".into(),
                "amount".into(),
            ],
            Some(v) if v.is_none() => vec![
                "open".into(),
                "high".into(),
                "low".into(),
                "close".into(),
                "settle".into(),
                "vol".into(),
                "oi".into(),
                "amount".into(),
            ],
            Some(v) => extract_str_seq(v, "FuturesRollJoin.fields")?,
        };

        let inner = FuturesRollJoinSpec {
            source: ts,
            product_col: product_col.to_string(),
            contract_col: contract_col.to_string(),
            expiry_col,
            rank_by: rank_by.to_string(),
            decision_lag_td: decision_lag_td as usize,
            monotonic_forward,
            confirm_days: confirm_days as usize,
            slots: slots_vec,
            fields: fields_vec,
            compute_roll_adjusted_ret,
            filter,
        };
        inner.validate().map_err(map_data_err)?;
        Ok(Self { inner, source_py })
    }

    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.source_py.as_ref().bind(py).clone()
    }
    #[getter]
    fn product_col(&self) -> &str {
        &self.inner.product_col
    }
    #[getter]
    fn contract_col(&self) -> &str {
        &self.inner.contract_col
    }
    #[getter]
    fn expiry_col(&self) -> Option<&str> {
        self.inner.expiry_col.as_deref()
    }
    #[getter]
    fn rank_by(&self) -> &str {
        &self.inner.rank_by
    }
    #[getter]
    fn decision_lag_td(&self) -> usize {
        self.inner.decision_lag_td
    }
    #[getter]
    fn monotonic_forward(&self) -> bool {
        self.inner.monotonic_forward
    }
    #[getter]
    fn confirm_days(&self) -> usize {
        self.inner.confirm_days
    }
    #[getter]
    fn slots<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.slots)
    }
    #[getter]
    fn fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.fields)
    }
    #[getter]
    fn compute_roll_adjusted_ret(&self) -> bool {
        self.inner.compute_roll_adjusted_ret
    }
    #[getter]
    fn filter(&self) -> Option<&str> {
        self.inner.filter.as_deref()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    fn __repr__(&self) -> String {
        format!(
            "FuturesRollJoin(source={}, product_col={:?}, rank_by={:?}, decision_lag_td={})",
            self.inner.source.source.to_json_repr(),
            self.inner.product_col,
            self.inner.rank_by,
            self.inner.decision_lag_td,
        )
    }
}

/// Option implied-volatility surface rollup join projecting term/moneyness slices onto daily underlyings.
#[pyclass(name = "OptionSurfaceJoin", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyOptionSurfaceJoin {
    pub(crate) inner: OptionSurfaceJoinSpec,
    source_py: Arc<Py<PyAny>>,
}

#[pymethods]
impl PyOptionSurfaceJoin {
    #[new]
    #[pyo3(signature = (
        source,
        *,
        underlying_col="underlying",
        contract_col="ts_code",
        call_put_col="call_put",
        strike_col="exercise_price",
        expiry_col="maturity_date",
        price_col="close",
        spot_col=None,
        vol_col="vol",
        oi_col="oi",
        multiplier_col=Some("per_unit".to_string()),
        multiplier_policy="dominant_oi",
        min_dte=7,
        target_tenors_days=None,
        metrics=None,
        rf_field="rf",
        div_yield_field=None,
        filter=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataSpec join specification signature"
    )]
    fn new(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        underlying_col: &str,
        contract_col: &str,
        call_put_col: &str,
        strike_col: &str,
        expiry_col: &str,
        price_col: &str,
        spot_col: Option<String>,
        vol_col: &str,
        oi_col: &str,
        multiplier_col: Option<String>,
        multiplier_policy: &str,
        min_dte: i64,
        target_tenors_days: Option<&Bound<'_, PyAny>>,
        metrics: Option<&Bound<'_, PyAny>>,
        rf_field: &str,
        div_yield_field: Option<String>,
        filter: Option<String>,
    ) -> PyResult<Self> {
        let (ts, source_py) = extract_table_source(py, source)?;
        let tenors_vec = match target_tenors_days {
            None => vec![30i64, 60i64],
            Some(v) if v.is_none() => vec![30i64, 60i64],
            Some(v) => {
                if v.is_instance_of::<PyString>() || v.is_instance_of::<PyBytes>() {
                    return Err(PyTypeError::new_err(format!(
                        "OptionSurfaceJoin.target_tenors_days must be a sequence of positive ints (got {})",
                        py_type_name(v)
                    )));
                }
                let mut out = Vec::new();
                for item in v.try_iter()? {
                    let elem = item?;
                    if elem.is_instance_of::<PyBool>() || !elem.is_instance_of::<PyInt>() {
                        return Err(PyTypeError::new_err(format!(
                            "OptionSurfaceJoin.target_tenors_days entries must be ints (got {})",
                            py_type_name(&elem)
                        )));
                    }
                    out.push(elem.extract::<i64>()?);
                }
                out
            }
        };
        let metrics_vec = match metrics {
            None => vec![
                "atm_iv".into(),
                "rr25".into(),
                "bf25".into(),
                "term_slope".into(),
                "pc_vol_ratio".into(),
                "pc_oi_ratio".into(),
            ],
            Some(v) if v.is_none() => vec![
                "atm_iv".into(),
                "rr25".into(),
                "bf25".into(),
                "term_slope".into(),
                "pc_vol_ratio".into(),
                "pc_oi_ratio".into(),
            ],
            Some(v) => extract_str_seq(v, "OptionSurfaceJoin.metrics")?,
        };

        let inner = OptionSurfaceJoinSpec {
            source: ts,
            underlying_col: underlying_col.to_string(),
            contract_col: contract_col.to_string(),
            call_put_col: call_put_col.to_string(),
            strike_col: strike_col.to_string(),
            expiry_col: expiry_col.to_string(),
            price_col: price_col.to_string(),
            spot_col,
            vol_col: vol_col.to_string(),
            oi_col: oi_col.to_string(),
            multiplier_col,
            multiplier_policy: multiplier_policy.to_string(),
            min_dte,
            target_tenors_days: tenors_vec,
            metrics: metrics_vec,
            rf_field: rf_field.to_string(),
            div_yield_field,
            filter,
        };
        inner.validate().map_err(map_data_err)?;
        Ok(Self { inner, source_py })
    }

    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.source_py.as_ref().bind(py).clone()
    }
    #[getter]
    fn underlying_col(&self) -> &str {
        &self.inner.underlying_col
    }
    #[getter]
    fn contract_col(&self) -> &str {
        &self.inner.contract_col
    }
    #[getter]
    fn call_put_col(&self) -> &str {
        &self.inner.call_put_col
    }
    #[getter]
    fn strike_col(&self) -> &str {
        &self.inner.strike_col
    }
    #[getter]
    fn expiry_col(&self) -> &str {
        &self.inner.expiry_col
    }
    #[getter]
    fn price_col(&self) -> &str {
        &self.inner.price_col
    }
    #[getter]
    fn spot_col(&self) -> Option<&str> {
        self.inner.spot_col.as_deref()
    }
    #[getter]
    fn vol_col(&self) -> &str {
        &self.inner.vol_col
    }
    #[getter]
    fn oi_col(&self) -> &str {
        &self.inner.oi_col
    }
    #[getter]
    fn multiplier_col(&self) -> Option<&str> {
        self.inner.multiplier_col.as_deref()
    }
    #[getter]
    fn multiplier_policy(&self) -> &str {
        &self.inner.multiplier_policy
    }
    #[getter]
    fn min_dte(&self) -> i64 {
        self.inner.min_dte
    }
    #[getter]
    fn target_tenors_days<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.target_tenors_days)
    }
    #[getter]
    fn metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.metrics)
    }
    #[getter]
    fn rf_field(&self) -> &str {
        &self.inner.rf_field
    }
    #[getter]
    fn div_yield_field(&self) -> Option<&str> {
        self.inner.div_yield_field.as_deref()
    }
    #[getter]
    fn filter(&self) -> Option<&str> {
        self.inner.filter.as_deref()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    fn __repr__(&self) -> String {
        format!(
            "OptionSurfaceJoin(source={}, underlying_col={:?}, multiplier_policy={:?}, target_tenors_days={:?})",
            self.inner.source.source.to_json_repr(),
            self.inner.underlying_col,
            self.inner.multiplier_policy,
            self.inner.target_tenors_days,
        )
    }
}
