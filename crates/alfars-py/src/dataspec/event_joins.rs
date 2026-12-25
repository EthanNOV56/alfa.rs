//! Exact, static, as-of, event-trigger, event-count, event-aggregation, and
//! validity-interval join specifications (`TableJoin`, `StaticJoin`, `AsofJoin`,
//! `EventTriggerJoin`, `EventCountJoin`, `EventAggJoin`, `IntervalJoin`).

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use alfars_data::panel::dataspec::{
    AsofJoin, EventAggJoin, EventCountJoin, EventTriggerJoin, IntervalJoin, StaticJoin, TableJoin,
    parse_event_agg_expr,
};

use super::extract::{
    extract_fields_and_aliases, extract_join_by_keys, extract_opt_str_or_seq, extract_str_seq,
    json_value_to_py, map_data_err, mapping_str_pairs, opt_py_clone, opt_store,
};
use super::sources::extract_table_source;

/// Exact-key tabular left join aligning sidecar columns onto the primary market panel.
#[pyclass(name = "TableJoin", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyTableJoin {
    pub(crate) inner: TableJoin,
    source_py: Arc<Py<PyAny>>,
    fields_py: Option<Arc<Py<PyAny>>>,
    aliases_py: Option<Arc<Py<PyAny>>>,
}

#[pymethods]
impl PyTableJoin {
    #[new]
    #[pyo3(signature = (source, on=None, fields=None, aliases=None, filter=None))]
    fn new(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        on: Option<&Bound<'_, PyAny>>,
        fields: Option<&Bound<'_, PyAny>>,
        aliases: Option<&Bound<'_, PyAny>>,
        filter: Option<String>,
    ) -> PyResult<Self> {
        let (ts, source_py) = extract_table_source(py, source)?;
        let on_vec = match on {
            None => vec!["ts_code".to_string(), "trade_date".to_string()],
            Some(o) if o.is_none() => vec!["ts_code".to_string(), "trade_date".to_string()],
            Some(o) => {
                if let Ok(s) = o.extract::<String>() {
                    vec![s]
                } else {
                    extract_str_seq(o, "TableJoin.on")?
                }
            }
        };
        let (phys_fields, merged_aliases) =
            extract_fields_and_aliases(fields, aliases, "TableJoin")?;
        Ok(Self {
            inner: TableJoin {
                source: ts,
                on: on_vec,
                fields: phys_fields,
                aliases: merged_aliases,
                filter,
            },
            source_py,
            fields_py: opt_store(fields),
            aliases_py: opt_store(aliases),
        })
    }

    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.source_py.as_ref().bind(py).clone()
    }

    #[getter]
    fn on<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.on)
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

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    fn __repr__(&self) -> String {
        format!(
            "TableJoin(source={}, on={:?}, filter={:?})",
            self.inner.source.source.to_json_repr(),
            self.inner.on,
            self.inner.filter
        )
    }
}

/// Static instrument-level metadata left join (e.g., sector, listing date, or contract spec).
#[pyclass(name = "StaticJoin", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyStaticJoin {
    pub(crate) inner: StaticJoin,
    source_py: Arc<Py<PyAny>>,
    fields_py: Option<Arc<Py<PyAny>>>,
    aliases_py: Option<Arc<Py<PyAny>>>,
}

#[pymethods]
impl PyStaticJoin {
    #[new]
    #[pyo3(signature = (source, on="ts_code", fields=None, aliases=None, filter=None))]
    fn new(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        on: &str,
        fields: Option<&Bound<'_, PyAny>>,
        aliases: Option<&Bound<'_, PyAny>>,
        filter: Option<String>,
    ) -> PyResult<Self> {
        let (ts, source_py) = extract_table_source(py, source)?;
        let (phys_fields, merged_aliases) =
            extract_fields_and_aliases(fields, aliases, "StaticJoin")?;
        Ok(Self {
            inner: StaticJoin {
                source: ts,
                on: on.to_string(),
                fields: phys_fields,
                aliases: merged_aliases,
                filter,
            },
            source_py,
            fields_py: opt_store(fields),
            aliases_py: opt_store(aliases),
        })
    }

    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.source_py.as_ref().bind(py).clone()
    }

    #[getter]
    fn on(&self) -> &str {
        &self.inner.on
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

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticJoin(source={}, on={:?}, filter={:?})",
            self.inner.source.source.to_json_repr(),
            self.inner.on,
            self.inner.filter
        )
    }
}

/// Point-in-time backward as-of join aligning timestamped or disclosure-dated records without look-ahead.
#[pyclass(name = "AsofJoin", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyAsofJoin {
    pub(crate) inner: AsofJoin,
    source_py: Arc<Py<PyAny>>,
    fields_py: Option<Arc<Py<PyAny>>>,
    aliases_py: Option<Arc<Py<PyAny>>>,
}

#[pymethods]
impl PyAsofJoin {
    #[new]
    #[pyo3(signature = (
        source,
        by=None,
        event_date="ann_date",
        fields=None,
        aliases=None,
        filter=None,
        freshness_days=None,
        map_non_trading_to=None,
        order_by=None,
        left_on=None,
        right_on=None,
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
        by: Option<&Bound<'_, PyAny>>,
        event_date: &str,
        fields: Option<&Bound<'_, PyAny>>,
        aliases: Option<&Bound<'_, PyAny>>,
        filter: Option<String>,
        freshness_days: Option<i64>,
        map_non_trading_to: Option<String>,
        order_by: Option<&Bound<'_, PyAny>>,
        left_on: Option<String>,
        right_on: Option<String>,
        strict_after: bool,
        date_offset_days: i64,
        vintage_date: Option<String>,
    ) -> PyResult<Self> {
        if date_offset_days < 0 {
            return Err(PyValueError::new_err(format!(
                "AsofJoin.date_offset_days must be >= 0 (got {date_offset_days})"
            )));
        }
        if let Some(ref vd) = vintage_date
            && vd.trim().is_empty()
        {
            return Err(PyValueError::new_err(
                "AsofJoin.vintage_date must be non-empty when specified",
            ));
        }
        let (ts, source_py) = extract_table_source(py, source)?;
        let (phys_fields, merged_aliases) =
            extract_fields_and_aliases(fields, aliases, "AsofJoin")?;
        let (eff_by, eff_left, eff_right) = match by {
            Some(b) => extract_join_by_keys(b, left_on, right_on, "AsofJoin")?,
            None => ("ts_code".to_string(), left_on, right_on),
        };
        let order_by_vec =
            extract_opt_str_or_seq(order_by, "AsofJoin.order_by")?.unwrap_or_default();
        Ok(Self {
            inner: AsofJoin {
                source: ts,
                by: eff_by,
                left_on: eff_left,
                right_on: eff_right,
                event_date: event_date.to_string(),
                fields: phys_fields,
                aliases: merged_aliases,
                filter,
                freshness_days,
                map_non_trading_to,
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
    fn source<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.source_py.as_ref().bind(py).clone()
    }
    #[getter]
    fn by(&self) -> &str {
        &self.inner.by
    }
    #[getter]
    fn left_on(&self) -> Option<&str> {
        self.inner.left_on.as_deref()
    }
    #[getter]
    fn right_on(&self) -> Option<&str> {
        self.inner.right_on.as_deref()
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
    #[getter]
    fn map_non_trading_to(&self) -> Option<&str> {
        self.inner.map_non_trading_to.as_deref()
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

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    fn __repr__(&self) -> String {
        format!(
            "AsofJoin(source={}, by={:?}, event_date={:?})",
            self.inner.source.source.to_json_repr(),
            self.inner.by,
            self.inner.event_date
        )
    }
}

/// Point-in-time event trigger indicator join marking trading sessions within a causal post-event window.
#[pyclass(name = "EventTriggerJoin", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyEventTriggerJoin {
    pub(crate) inner: EventTriggerJoin,
    source_py: Arc<Py<PyAny>>,
}

#[pymethods]
impl PyEventTriggerJoin {
    #[new]
    #[pyo3(signature = (
        source,
        by=None,
        event_date="ann_date",
        predicate=None,
        alias="triggered",
        mode="ever_triggered",
        filter=None,
        left_on=None,
        right_on=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataSpec join specification signature"
    )]
    fn new(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        by: Option<&Bound<'_, PyAny>>,
        event_date: &str,
        predicate: Option<String>,
        alias: &str,
        mode: &str,
        filter: Option<String>,
        left_on: Option<String>,
        right_on: Option<String>,
    ) -> PyResult<Self> {
        let (ts, source_py) = extract_table_source(py, source)?;
        let (eff_by, eff_left, eff_right) = match by {
            Some(b) => extract_join_by_keys(b, left_on, right_on, "EventTriggerJoin")?,
            None => ("ts_code".to_string(), left_on, right_on),
        };
        Ok(Self {
            inner: EventTriggerJoin {
                source: ts,
                by: eff_by,
                left_on: eff_left,
                right_on: eff_right,
                event_date: event_date.to_string(),
                predicate,
                alias: alias.to_string(),
                mode: mode.to_string(),
                filter,
            },
            source_py,
        })
    }

    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.source_py.as_ref().bind(py).clone()
    }
    #[getter]
    fn by(&self) -> &str {
        &self.inner.by
    }
    #[getter]
    fn left_on(&self) -> Option<&str> {
        self.inner.left_on.as_deref()
    }
    #[getter]
    fn right_on(&self) -> Option<&str> {
        self.inner.right_on.as_deref()
    }
    #[getter]
    fn event_date(&self) -> &str {
        &self.inner.event_date
    }
    #[getter]
    fn predicate(&self) -> Option<&str> {
        self.inner.predicate.as_deref()
    }
    #[getter]
    fn alias(&self) -> &str {
        &self.inner.alias
    }
    #[getter]
    fn mode(&self) -> &str {
        &self.inner.mode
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
            "EventTriggerJoin(source={}, by={:?}, event_date={:?}, alias={:?})",
            self.inner.source.source.to_json_repr(),
            self.inner.by,
            self.inner.event_date,
            self.inner.alias
        )
    }
}

/// Point-in-time rolling event-count join tallying disclosed events within a backward lookback window.
#[pyclass(name = "EventCountJoin", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyEventCountJoin {
    pub(crate) inner: EventCountJoin,
    source_py: Arc<Py<PyAny>>,
}

#[pymethods]
impl PyEventCountJoin {
    #[new]
    #[pyo3(signature = (
        source,
        by=None,
        date_col="trade_date",
        predicate=None,
        window_td=20,
        alias="event_count",
        filter=None,
        left_on=None,
        right_on=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataSpec join specification signature"
    )]
    fn new(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        by: Option<&Bound<'_, PyAny>>,
        date_col: &str,
        predicate: Option<String>,
        window_td: usize,
        alias: &str,
        filter: Option<String>,
        left_on: Option<String>,
        right_on: Option<String>,
    ) -> PyResult<Self> {
        let (ts, source_py) = extract_table_source(py, source)?;
        let (eff_by, eff_left, eff_right) = match by {
            Some(b) => extract_join_by_keys(b, left_on, right_on, "EventCountJoin")?,
            None => ("ts_code".to_string(), left_on, right_on),
        };
        Ok(Self {
            inner: EventCountJoin {
                source: ts,
                by: eff_by,
                left_on: eff_left,
                right_on: eff_right,
                date_col: date_col.to_string(),
                predicate,
                window_td,
                alias: alias.to_string(),
                filter,
            },
            source_py,
        })
    }

    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.source_py.as_ref().bind(py).clone()
    }
    #[getter]
    fn by(&self) -> &str {
        &self.inner.by
    }
    #[getter]
    fn left_on(&self) -> Option<&str> {
        self.inner.left_on.as_deref()
    }
    #[getter]
    fn right_on(&self) -> Option<&str> {
        self.inner.right_on.as_deref()
    }
    #[getter]
    fn date_col(&self) -> &str {
        &self.inner.date_col
    }
    #[getter]
    fn predicate(&self) -> Option<&str> {
        self.inner.predicate.as_deref()
    }
    #[getter]
    fn window_td(&self) -> usize {
        self.inner.window_td
    }
    #[getter]
    fn alias(&self) -> &str {
        &self.inner.alias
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
            "EventCountJoin(source={}, by={:?}, window_td={}, alias={:?})",
            self.inner.source.source.to_json_repr(),
            self.inner.by,
            self.inner.window_td,
            self.inner.alias
        )
    }
}

/// Point-in-time rolling event aggregation join (`sum`, `mean`, `min`, `max`, `last`) over causal lookback windows.
#[pyclass(name = "EventAggJoin", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyEventAggJoin {
    pub(crate) inner: EventAggJoin,
    source_py: Arc<Py<PyAny>>,
}

#[pymethods]
impl PyEventAggJoin {
    #[new]
    #[pyo3(signature = (
        source,
        by=None,
        event_date="ann_date",
        window_days=None,
        aggs=None,
        filter=None,
        freshness_days=None,
        left_on=None,
        right_on=None,
        dedup_by=None,
        order_by=None,
        target_date=None,
        target_window_days=None,
        window_offset_days=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataSpec join specification signature"
    )]
    fn new(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        by: Option<&Bound<'_, PyAny>>,
        event_date: &str,
        window_days: Option<i64>,
        aggs: Option<&Bound<'_, PyAny>>,
        filter: Option<String>,
        freshness_days: Option<i64>,
        left_on: Option<String>,
        right_on: Option<String>,
        dedup_by: Option<&Bound<'_, PyAny>>,
        order_by: Option<&Bound<'_, PyAny>>,
        target_date: Option<String>,
        target_window_days: Option<(i64, i64)>,
        window_offset_days: Option<(i64, i64)>,
    ) -> PyResult<Self> {
        let (ts, source_py) = extract_table_source(py, source)?;
        let (eff_by, eff_left, eff_right) = match by {
            Some(b) => extract_join_by_keys(b, left_on, right_on, "EventAggJoin")?,
            None => ("ts_code".to_string(), left_on, right_on),
        };
        let win_u32 = match window_days {
            None => None,
            Some(w) if w < 0 => {
                return Err(PyValueError::new_err(format!(
                    "EventAggJoin.window_days must be >= 0 (got {w})"
                )));
            }
            Some(w) => Some(u32::try_from(w).map_err(|_| {
                PyValueError::new_err(format!("EventAggJoin.window_days out of range: {w}"))
            })?),
        };
        let win_offset_u32 = match window_offset_days {
            None => None,
            Some((lo, hi)) => {
                if lo < 0 || hi < 0 || lo > hi {
                    return Err(PyValueError::new_err(format!(
                        "EventAggJoin.window_offset_days requires 0 <= lo <= hi (got ({lo}, {hi}))"
                    )));
                }
                let lo_u = u32::try_from(lo).map_err(|_| {
                    PyValueError::new_err(format!(
                        "EventAggJoin.window_offset_days[0] out of range: {lo}"
                    ))
                })?;
                let hi_u = u32::try_from(hi).map_err(|_| {
                    PyValueError::new_err(format!(
                        "EventAggJoin.window_offset_days[1] out of range: {hi}"
                    ))
                })?;
                Some((lo_u, hi_u))
            }
        };
        if win_u32.is_some() && win_offset_u32.is_some() {
            return Err(PyValueError::new_err(
                "EventAggJoin.window_days and window_offset_days are mutually exclusive",
            ));
        }
        let fresh_u32 = match freshness_days {
            None => None,
            Some(f) if f < 0 => {
                return Err(PyValueError::new_err(format!(
                    "EventAggJoin.freshness_days must be >= 0 (got {f})"
                )));
            }
            Some(f) => Some(u32::try_from(f).map_err(|_| {
                PyValueError::new_err(format!("EventAggJoin.freshness_days out of range: {f}"))
            })?),
        };
        let dedup_by_vec =
            extract_opt_str_or_seq(dedup_by, "EventAggJoin.dedup_by")?.unwrap_or_default();
        let order_by_vec =
            extract_opt_str_or_seq(order_by, "EventAggJoin.order_by")?.unwrap_or_default();
        if let Some(ref td) = target_date
            && td.trim().is_empty()
        {
            return Err(PyValueError::new_err(
                "EventAggJoin.target_date must be non-empty when specified",
            ));
        }
        if target_date.is_some() != target_window_days.is_some() {
            return Err(PyValueError::new_err(
                "EventAggJoin.target_date and target_window_days must either both be set or both be None",
            ));
        }
        if let Some((lo, hi)) = target_window_days
            && lo > hi
        {
            return Err(PyValueError::new_err(format!(
                "EventAggJoin.target_window_days must have lo <= hi (got ({lo}, {hi}))"
            )));
        }
        let mut aggs_map = BTreeMap::new();
        if let Some(a_obj) = aggs
            && !a_obj.is_none()
        {
            if let Ok(d) = a_obj.cast::<PyDict>() {
                for (k, v) in d.iter() {
                    let alias = k.str()?.to_string();
                    let expr = if let Ok(s) = v.extract::<String>() {
                        if s.trim().eq_ignore_ascii_case("count") {
                            "count()".to_string()
                        } else {
                            s
                        }
                    } else if let Ok((col, op)) = v.extract::<(String, String)>() {
                        format!("{}({})", op.trim(), col.trim())
                    } else {
                        return Err(PyTypeError::new_err(format!(
                            "EventAggJoin.aggs[{alias:?}] must be 'op(col)', 'count', or (col, op)"
                        )));
                    };
                    aggs_map.insert(alias, expr);
                }
            } else {
                for (k, v) in mapping_str_pairs(a_obj, "EventAggJoin.aggs")? {
                    let expr = if v.trim().eq_ignore_ascii_case("count") {
                        "count()".to_string()
                    } else {
                        v
                    };
                    aggs_map.insert(k, expr);
                }
            }
        }
        if aggs_map.is_empty() {
            return Err(PyValueError::new_err(
                "EventAggJoin.aggs must be a non-empty mapping of {alias: agg_expr}",
            ));
        }
        for (alias, expr) in &aggs_map {
            let parsed = parse_event_agg_expr(expr).map_err(map_data_err)?;
            if parsed.is_revision() && dedup_by_vec.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "EventAggJoin.aggs[{alias:?}]={expr:?} requires non-empty dedup_by"
                )));
            }
        }
        let inner = EventAggJoin {
            source: ts,
            by: eff_by,
            left_on: eff_left,
            right_on: eff_right,
            event_date: event_date.to_string(),
            window_days: win_u32,
            window_offset_days: win_offset_u32,
            aggs: aggs_map,
            filter,
            freshness_days: fresh_u32,
            dedup_by: dedup_by_vec,
            order_by: order_by_vec,
            target_date,
            target_window_days,
        };
        Ok(Self { inner, source_py })
    }

    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.source_py.as_ref().bind(py).clone()
    }
    #[getter]
    fn by(&self) -> &str {
        &self.inner.by
    }
    #[getter]
    fn left_on(&self) -> Option<&str> {
        self.inner.left_on.as_deref()
    }
    #[getter]
    fn right_on(&self) -> Option<&str> {
        self.inner.right_on.as_deref()
    }
    #[getter]
    fn event_date(&self) -> &str {
        &self.inner.event_date
    }
    #[getter]
    fn window_days(&self) -> Option<u32> {
        self.inner.window_days
    }
    #[getter]
    fn window_offset_days(&self) -> Option<(u32, u32)> {
        self.inner.window_offset_days
    }
    #[getter]
    fn aggs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.inner.aggs {
            d.set_item(k, v)?;
        }
        Ok(d)
    }
    #[getter]
    fn filter(&self) -> Option<&str> {
        self.inner.filter.as_deref()
    }
    #[getter]
    fn freshness_days(&self) -> Option<u32> {
        self.inner.freshness_days
    }
    #[getter]
    fn dedup_by<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        if self.inner.dedup_by.is_empty() {
            Ok(None)
        } else {
            Ok(Some(PyTuple::new(py, &self.inner.dedup_by)?))
        }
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
    fn target_date(&self) -> Option<&str> {
        self.inner.target_date.as_deref()
    }
    #[getter]
    fn target_window_days(&self) -> Option<(i64, i64)> {
        self.inner.target_window_days
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    fn __repr__(&self) -> String {
        format!(
            "EventAggJoin(source={}, by={:?}, event_date={:?}, window_days={:?}, aggs={:?})",
            self.inner.source.source.to_json_repr(),
            self.inner.by,
            self.inner.event_date,
            self.inner.window_days,
            self.inner.aggs
        )
    }
}

/// Point-in-time validity-interval join matching `[effective_start, effective_end]` spans causally.
#[pyclass(name = "IntervalJoin", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyIntervalJoin {
    pub(crate) inner: IntervalJoin,
    source_py: Arc<Py<PyAny>>,
    fields_py: Option<Arc<Py<PyAny>>>,
    aliases_py: Option<Arc<Py<PyAny>>>,
}

#[pymethods]
impl PyIntervalJoin {
    #[new]
    #[pyo3(signature = (
        source,
        by=None,
        start_date="start_date",
        end_date="end_date",
        predicate=None,
        alias="in_interval",
        fields=None,
        aliases=None,
        filter=None,
        left_on=None,
        right_on=None,
        ann_date=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataSpec join specification signature"
    )]
    fn new(
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        by: Option<&Bound<'_, PyAny>>,
        start_date: &str,
        end_date: &str,
        predicate: Option<String>,
        alias: &str,
        fields: Option<&Bound<'_, PyAny>>,
        aliases: Option<&Bound<'_, PyAny>>,
        filter: Option<String>,
        left_on: Option<String>,
        right_on: Option<String>,
        ann_date: Option<String>,
    ) -> PyResult<Self> {
        if let Some(ref ad) = ann_date
            && ad.trim().is_empty()
        {
            return Err(PyValueError::new_err(
                "IntervalJoin.ann_date must be non-empty when specified",
            ));
        }
        let (ts, source_py) = extract_table_source(py, source)?;
        let (phys_fields, merged_aliases) =
            extract_fields_and_aliases(fields, aliases, "IntervalJoin")?;
        let (eff_by, eff_left, eff_right) = match by {
            Some(b) => extract_join_by_keys(b, left_on, right_on, "IntervalJoin")?,
            None => ("ts_code".to_string(), left_on, right_on),
        };
        Ok(Self {
            inner: IntervalJoin {
                source: ts,
                by: eff_by,
                left_on: eff_left,
                right_on: eff_right,
                start_date: start_date.to_string(),
                end_date: end_date.to_string(),
                ann_date,
                predicate,
                alias: alias.to_string(),
                fields: phys_fields,
                aliases: merged_aliases,
                filter,
            },
            source_py,
            fields_py: opt_store(fields),
            aliases_py: opt_store(aliases),
        })
    }

    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.source_py.as_ref().bind(py).clone()
    }
    #[getter]
    fn left_on(&self) -> Option<&str> {
        self.inner.left_on.as_deref()
    }
    #[getter]
    fn right_on(&self) -> Option<&str> {
        self.inner.right_on.as_deref()
    }
    #[getter]
    fn by(&self) -> &str {
        &self.inner.by
    }
    #[getter]
    fn start_date(&self) -> &str {
        &self.inner.start_date
    }
    #[getter]
    fn end_date(&self) -> &str {
        &self.inner.end_date
    }
    #[getter]
    fn ann_date(&self) -> Option<&str> {
        self.inner.ann_date.as_deref()
    }
    #[getter]
    fn predicate(&self) -> Option<&str> {
        self.inner.predicate.as_deref()
    }
    #[getter]
    fn alias(&self) -> &str {
        &self.inner.alias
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

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    fn __repr__(&self) -> String {
        format!(
            "IntervalJoin(source={}, by={:?}, start_date={:?}, end_date={:?}, alias={:?})",
            self.inner.source.source.to_json_repr(),
            self.inner.by,
            self.inner.start_date,
            self.inner.end_date,
            self.inner.alias
        )
    }
}
