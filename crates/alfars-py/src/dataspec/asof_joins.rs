//! Calendar-date as-of, financial-statement fundamental as-of, and stateful
//! event-transition join specifications (`DateAsofJoin`, `FundamentalAsofJoin`,
//! `EventStateJoin`).

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyString, PyTuple};

use alfars_data::panel::dataspec::{
    DateAsofJoin, EventStateJoinSpec, EventStateTransition, FundamentalAsofJoinSpec,
    FundamentalDedupMode,
};

use super::extract::{
    extract_fields_and_aliases, extract_join_by_keys, extract_opt_str_or_seq, extract_str_seq,
    is_mapping, json_value_to_py, map_data_err, mapping_str_pairs, opt_py_clone, opt_store,
    py_type_name,
};
use super::sources::extract_table_source;

/// Point-in-time calendar-date as-of join broadcasting macro or cross-market series onto trading dates.
#[pyclass(name = "DateAsofJoin", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyDateAsofJoin {
    pub(crate) inner: DateAsofJoin,
    source_py: Arc<Py<PyAny>>,
    fields_py: Option<Arc<Py<PyAny>>>,
    aliases_py: Option<Arc<Py<PyAny>>>,
}

#[pymethods]
impl PyDateAsofJoin {
    #[new]
    #[pyo3(signature = (
        source,
        event_date="trade_date",
        fields=None,
        aliases=None,
        filter=None,
        freshness_days=None,
        order_by=None,
        strict_after=false,
        date_offset_days=0,
        vintage_date=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataSpec join specification signature"
    )]
    fn new(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        event_date: &str,
        fields: Option<&Bound<'_, PyAny>>,
        aliases: Option<&Bound<'_, PyAny>>,
        filter: Option<String>,
        freshness_days: Option<i64>,
        order_by: Option<&Bound<'_, PyAny>>,
        strict_after: bool,
        date_offset_days: i64,
        vintage_date: Option<String>,
    ) -> PyResult<Self> {
        if date_offset_days < 0 {
            return Err(PyValueError::new_err(format!(
                "DateAsofJoin.date_offset_days must be >= 0 (got {date_offset_days})"
            )));
        }
        if let Some(ref vd) = vintage_date
            && vd.trim().is_empty()
        {
            return Err(PyValueError::new_err(
                "DateAsofJoin.vintage_date must be non-empty when specified",
            ));
        }
        let (ts, source_py) = extract_table_source(py, source)?;
        let (phys_fields, merged_aliases) =
            extract_fields_and_aliases(fields, aliases, "DateAsofJoin")?;
        let order_by_vec =
            extract_opt_str_or_seq(order_by, "DateAsofJoin.order_by")?.unwrap_or_default();
        Ok(Self {
            inner: DateAsofJoin {
                source: ts,
                event_date: event_date.to_string(),
                fields: phys_fields,
                aliases: merged_aliases,
                filter,
                freshness_days,
                order_by: order_by_vec,
                strict_after,
                date_offset_days,
                vintage_date,
            },
            source_py,
            fields_py: opt_store(fields),
            aliases_py: opt_store(aliases),
        })
    }

    #[getter]
    fn order_by<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        if self.inner.order_by.is_empty() {
            Ok(None)
        } else {
            Ok(Some(PyTuple::new(py, &self.inner.order_by)?))
        }
    }
    #[getter]
    fn strict_after(&self) -> bool {
        self.inner.strict_after
    }
    #[getter]
    fn date_offset_days(&self) -> i64 {
        self.inner.date_offset_days
    }
    #[getter]
    fn vintage_date(&self) -> Option<&str> {
        self.inner.vintage_date.as_deref()
    }
    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.source_py.as_ref().bind(py).clone()
    }
    #[getter]
    fn event_date(&self) -> &str {
        &self.inner.event_date
    }
    #[getter]
    fn fields<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        opt_py_clone(py, &self.fields_py)
    }
    #[getter]
    fn aliases<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        opt_py_clone(py, &self.aliases_py)
    }
    #[getter]
    fn filter(&self) -> Option<&str> {
        self.inner.filter.as_deref()
    }
    #[getter]
    fn freshness_days(&self) -> Option<i64> {
        self.inner.freshness_days
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    fn __repr__(&self) -> String {
        format!(
            "DateAsofJoin(source={}, event_date={:?})",
            self.inner.source.source.to_json_repr(),
            self.inner.event_date
        )
    }
}

fn extract_field_pairs(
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
    let seq = extract_str_seq(val, ctx)?;
    Ok(seq.into_iter().map(|c| (c.clone(), c)).collect())
}

fn extract_quarter_lags(obj: Option<&Bound<'_, PyAny>>) -> PyResult<BTreeMap<String, Vec<usize>>> {
    let Some(val) = obj else {
        return Ok(BTreeMap::new());
    };
    if val.is_none() {
        return Ok(BTreeMap::new());
    }
    if !is_mapping(val) {
        return Err(PyTypeError::new_err(format!(
            "FundamentalAsofJoin.quarter_lags must be a mapping (got {})",
            py_type_name(val)
        )));
    }
    let items = val.call_method0("items")?;
    let mut out = BTreeMap::new();
    for entry in items.try_iter()? {
        let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
        let col = k.str()?.to_string();
        if v.is_instance_of::<PyString>() || v.is_instance_of::<PyBytes>() {
            return Err(PyTypeError::new_err(format!(
                "FundamentalAsofJoin.quarter_lags[{col:?}] must be a sequence of positive ints (got {})",
                py_type_name(&v)
            )));
        }
        let mut lags = Vec::new();
        for lag_item in v.try_iter()? {
            let lag_obj = lag_item?;
            if lag_obj.is_instance_of::<PyBool>() || !lag_obj.is_instance_of::<PyInt>() {
                return Err(PyTypeError::new_err(format!(
                    "FundamentalAsofJoin.quarter_lags[{col:?}] elements must be positive ints (got {})",
                    py_type_name(&lag_obj)
                )));
            }
            let n: i64 = lag_obj.extract()?;
            if n <= 0 {
                return Err(PyValueError::new_err(format!(
                    "FundamentalAsofJoin.quarter_lags[{col:?}] lags must be >= 1 (got {n})"
                )));
            }
            lags.push(n as usize);
        }
        out.insert(col, lags);
    }
    Ok(out)
}

/// Point-in-time financial-statement as-of join enforcing disclosure-date visibility and period deduplication.
#[pyclass(name = "FundamentalAsofJoin", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyFundamentalAsofJoin {
    pub(crate) inner: FundamentalAsofJoinSpec,
    source_py: Arc<Py<PyAny>>,
}

#[pymethods]
impl PyFundamentalAsofJoin {
    #[new]
    #[pyo3(signature = (
        source,
        *,
        by=None,
        left_on=None,
        right_on=None,
        ann_date="ann_date",
        f_ann_date=Some("f_ann_date".to_string()),
        update_flag=Some("update_flag".to_string()),
        period_end="end_date",
        valid_period_mmdd=None,
        dedup_mode="first_filing",
        enforce_monotonic_period=true,
        map_non_trading_to=Some("next_open".to_string()),
        ytd_flow_fields=None,
        stock_fields=None,
        quarter_lags=None,
        expose_period_index=None,
        filter=None,
        freshness_days=None,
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
        ann_date: &str,
        f_ann_date: Option<String>,
        update_flag: Option<String>,
        period_end: &str,
        valid_period_mmdd: Option<&Bound<'_, PyAny>>,
        dedup_mode: &str,
        enforce_monotonic_period: bool,
        map_non_trading_to: Option<String>,
        ytd_flow_fields: Option<&Bound<'_, PyAny>>,
        stock_fields: Option<&Bound<'_, PyAny>>,
        quarter_lags: Option<&Bound<'_, PyAny>>,
        expose_period_index: Option<String>,
        filter: Option<String>,
        freshness_days: Option<i64>,
    ) -> PyResult<Self> {
        let (ts, source_py) = extract_table_source(py, source)?;
        let (eff_by, eff_left, eff_right) = match by {
            Some(b) => extract_join_by_keys(b, left_on, right_on, "FundamentalAsofJoin")?,
            None => ("ts_code".to_string(), left_on, right_on),
        };
        let left_key = eff_left.unwrap_or_else(|| eff_by.clone());
        let right_key = eff_right.unwrap_or(eff_by);
        let mmdd = match valid_period_mmdd {
            None => vec!["0331".into(), "0630".into(), "0930".into(), "1231".into()],
            Some(v) if v.is_none() => {
                vec!["0331".into(), "0630".into(), "0930".into(), "1231".into()]
            }
            Some(v) => extract_str_seq(v, "FundamentalAsofJoin.valid_period_mmdd")?,
        };
        let parsed_mode = FundamentalDedupMode::parse(dedup_mode).map_err(map_data_err)?;
        let ytd_pairs =
            extract_field_pairs(ytd_flow_fields, "FundamentalAsofJoin.ytd_flow_fields")?;
        let stock_pairs = extract_field_pairs(stock_fields, "FundamentalAsofJoin.stock_fields")?;
        let qlags = extract_quarter_lags(quarter_lags)?;

        let inner = FundamentalAsofJoinSpec {
            source: ts,
            left_key,
            right_key,
            ann_date: ann_date.to_string(),
            f_ann_date,
            update_flag,
            period_end: period_end.to_string(),
            valid_period_mmdd: mmdd,
            dedup_mode: parsed_mode,
            enforce_monotonic_period,
            map_non_trading_to,
            ytd_flow_fields: ytd_pairs,
            stock_fields: stock_pairs,
            quarter_lags: qlags,
            expose_period_index,
            filter,
            freshness_days,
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
    fn ann_date(&self) -> &str {
        &self.inner.ann_date
    }
    #[getter]
    fn f_ann_date(&self) -> Option<&str> {
        self.inner.f_ann_date.as_deref()
    }
    #[getter]
    fn update_flag(&self) -> Option<&str> {
        self.inner.update_flag.as_deref()
    }
    #[getter]
    fn period_end(&self) -> &str {
        &self.inner.period_end
    }
    #[getter]
    fn valid_period_mmdd<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.valid_period_mmdd)
    }
    #[getter]
    fn dedup_mode(&self) -> &'static str {
        self.inner.dedup_mode.as_str()
    }
    #[getter]
    fn enforce_monotonic_period(&self) -> bool {
        self.inner.enforce_monotonic_period
    }
    #[getter]
    fn map_non_trading_to(&self) -> Option<&str> {
        self.inner.map_non_trading_to.as_deref()
    }
    #[getter]
    fn ytd_flow_fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (src, prefix) in &self.inner.ytd_flow_fields {
            d.set_item(src, prefix)?;
        }
        Ok(d)
    }
    #[getter]
    fn stock_fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (src, out) in &self.inner.stock_fields {
            d.set_item(src, out)?;
        }
        Ok(d)
    }
    #[getter]
    fn quarter_lags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (col, lags) in &self.inner.quarter_lags {
            d.set_item(col, PyTuple::new(py, lags)?)?;
        }
        Ok(d)
    }
    #[getter]
    fn expose_period_index(&self) -> Option<&str> {
        self.inner.expose_period_index.as_deref()
    }
    #[getter]
    fn filter(&self) -> Option<&str> {
        self.inner.filter.as_deref()
    }
    #[getter]
    fn freshness_days(&self) -> Option<i64> {
        self.inner.freshness_days
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    fn __repr__(&self) -> String {
        format!(
            "FundamentalAsofJoin(source={}, ann_date={:?}, period_end={:?}, dedup_mode={:?})",
            self.inner.source.source.to_json_repr(),
            self.inner.ann_date,
            self.inner.period_end,
            self.inner.dedup_mode.as_str()
        )
    }
}

/// Point-in-time stateful event join tracking active state transitions (e.g., ST, pledge, or halt flags).
#[pyclass(name = "EventStateJoin", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyEventStateJoin {
    pub(crate) inner: EventStateJoinSpec,
    source_py: Arc<Py<PyAny>>,
}

#[pymethods]
impl PyEventStateJoin {
    #[new]
    #[pyo3(signature = (
        source,
        *,
        by=None,
        left_on=None,
        right_on=None,
        event_date="ann_date",
        transitions=None,
        alias="event_state",
        initial_state=0.0,
        ttl_days=None,
        expiry_date_col=None,
        subkey=None,
        subkey_value_col=None,
        subkey_agg=None,
        filter=None,
        map_non_trading_to=None,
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
        event_date: &str,
        transitions: Option<&Bound<'_, PyAny>>,
        alias: &str,
        initial_state: f64,
        ttl_days: Option<i64>,
        expiry_date_col: Option<String>,
        subkey: Option<String>,
        subkey_value_col: Option<String>,
        subkey_agg: Option<String>,
        filter: Option<String>,
        map_non_trading_to: Option<String>,
    ) -> PyResult<Self> {
        let (ts, source_py) = extract_table_source(py, source)?;
        let (eff_by, eff_left, eff_right) = match by {
            Some(b) => extract_join_by_keys(b, left_on, right_on, "EventStateJoin")?,
            None => ("ts_code".to_string(), left_on, right_on),
        };
        let left_key = eff_left.unwrap_or_else(|| eff_by.clone());
        let right_key = eff_right.unwrap_or(eff_by);

        let mut trans_vec = Vec::new();
        if let Some(tr_obj) = transitions
            && !tr_obj.is_none()
        {
            if tr_obj.is_instance_of::<PyString>() || tr_obj.is_instance_of::<PyBytes>() {
                return Err(PyTypeError::new_err(format!(
                    "EventStateJoin.transitions must be a sequence of (predicate, state_value, priority) tuples (got {})",
                    py_type_name(tr_obj)
                )));
            }
            for item in tr_obj.try_iter()? {
                let entry = item?;
                let (predicate, state_value, priority): (String, f64, i32) =
                    entry.extract().map_err(|_| {
                        PyTypeError::new_err(
                            "EventStateJoin.transitions items must be 3-tuples (predicate: str, state_value: float, priority: int)",
                        )
                    })?;
                trans_vec.push(EventStateTransition {
                    predicate,
                    state_value,
                    priority,
                });
            }
        }

        let inner = EventStateJoinSpec {
            source: ts,
            left_key,
            right_key,
            event_date: event_date.to_string(),
            transitions: trans_vec,
            alias: alias.to_string(),
            initial_state,
            ttl_days,
            expiry_date_col,
            subkey,
            subkey_value_col,
            subkey_agg,
            filter,
            map_non_trading_to,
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
    fn event_date(&self) -> &str {
        &self.inner.event_date
    }
    #[getter]
    fn transitions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<(String, f64, i32)> = self
            .inner
            .transitions
            .iter()
            .map(|t| (t.predicate.clone(), t.state_value, t.priority))
            .collect();
        PyTuple::new(py, items)
    }
    #[getter]
    fn alias(&self) -> &str {
        &self.inner.alias
    }
    #[getter]
    fn initial_state(&self) -> f64 {
        self.inner.initial_state
    }
    #[getter]
    fn ttl_days(&self) -> Option<i64> {
        self.inner.ttl_days
    }
    #[getter]
    fn expiry_date_col(&self) -> Option<&str> {
        self.inner.expiry_date_col.as_deref()
    }
    #[getter]
    fn subkey(&self) -> Option<&str> {
        self.inner.subkey.as_deref()
    }
    #[getter]
    fn subkey_value_col(&self) -> Option<&str> {
        self.inner.subkey_value_col.as_deref()
    }
    #[getter]
    fn subkey_agg(&self) -> Option<&str> {
        self.inner.subkey_agg.as_deref()
    }
    #[getter]
    fn filter(&self) -> Option<&str> {
        self.inner.filter.as_deref()
    }
    #[getter]
    fn map_non_trading_to(&self) -> Option<&str> {
        self.inner.map_non_trading_to.as_deref()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    fn __repr__(&self) -> String {
        format!(
            "EventStateJoin(source={}, event_date={:?}, alias={:?}, transitions={})",
            self.inner.source.source.to_json_repr(),
            self.inner.event_date,
            self.inner.alias,
            self.inner.transitions.len()
        )
    }
}
