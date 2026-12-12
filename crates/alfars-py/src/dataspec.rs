//! Native Rust PyO3 surface for declarative Stage-1 `DataSpec` types (L4):
//! `UniverseSpec`, `TableSource`, `TableJoin`, `StaticJoin`, `AsofJoin`,
//! `EventTriggerJoin`, `EventCountJoin`, `IntervalJoin`, `DateAsofJoin`,
//! `ForeignAsset`, `DataSpec`, plus `_resolve_source_files`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyList, PyModule, PyString, PyTuple, PyType};
use serde_json::Value;

use alfars_data::DataError;
use alfars_data::panel::dataspec::{
    AsofJoin, ClickHouseTableSpec, DataSpec, DateAsofJoin, EventAggJoin, EventCountJoin,
    EventStateJoinSpec, EventStateTransition, EventTriggerJoin, ForeignAsset,
    FundamentalAsofJoinSpec, FundamentalDedupMode, FuturesRollJoinSpec, IntervalJoin,
    IntradayRollupJoinSpec, JoinSpec, OptionSurfaceJoinSpec, SanitizeAdjFactor, SessionClock,
    SourceRef, StaticJoin, TableJoin, TableSource, UniverseSpec, normalize_fields_spec,
    parse_event_agg_expr, resolve_source_files,
};

use super::arrow_bridge::py_to_record_batch;
use super::conversions::{expand_tilde, normalize_naive_date};

// ---------------------------------------------------------------------------
// Shared Python <-> Rust extraction & serialization helpers
// ---------------------------------------------------------------------------

fn py_type_name(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .name()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

fn map_data_err(e: DataError) -> PyErr {
    match e {
        DataError::VisibilityBreach { reason } => crate::LookaheadError::new_err(reason),
        DataError::Contract { detail } => PyValueError::new_err(detail),
        DataError::Storage { reason, .. } if reason.contains("does not exist") => {
            PyFileNotFoundError::new_err(reason)
        }
        other => PyRuntimeError::new_err(format!("{other:?}")),
    }
}

fn is_mapping(obj: &Bound<'_, PyAny>) -> bool {
    if obj.cast::<PyDict>().is_ok() {
        return true;
    }
    if let Ok(py_abc) = PyModule::import(obj.py(), "collections.abc")
        && let Ok(mapping_cls) = py_abc.getattr("Mapping")
        && let Ok(ok) = obj.is_instance(&mapping_cls)
    {
        return ok;
    }
    false
}

fn mapping_str_pairs(obj: &Bound<'_, PyAny>, ctx: &str) -> PyResult<Vec<(String, String)>> {
    if let Ok(d) = obj.cast::<PyDict>() {
        let mut out = Vec::with_capacity(d.len());
        for (k, v) in d.iter() {
            out.push((k.str()?.to_string(), v.str()?.to_string()));
        }
        return Ok(out);
    }
    if !is_mapping(obj) {
        return Err(PyTypeError::new_err(format!(
            "{ctx} expected a mapping (got {})",
            py_type_name(obj)
        )));
    }
    let items = obj.call_method0("items")?;
    let mut out = Vec::new();
    for entry in items.try_iter()? {
        let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
        out.push((k.str()?.to_string(), v.str()?.to_string()));
    }
    Ok(out)
}

fn mapping_to_btreemap(
    obj: Option<&Bound<'_, PyAny>>,
    ctx: &str,
) -> PyResult<Option<BTreeMap<String, String>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let pairs = mapping_str_pairs(val, ctx)?;
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        map.insert(k, v);
    }
    Ok(Some(map))
}

fn extract_str_seq(obj: &Bound<'_, PyAny>, ctx: &str) -> PyResult<Vec<String>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{ctx} expected a sequence of strings (got {})",
            py_type_name(obj)
        )));
    }
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        out.push(item?.str()?.to_string());
    }
    Ok(out)
}

fn extract_opt_str_seq(obj: Option<&Bound<'_, PyAny>>, ctx: &str) -> PyResult<Option<Vec<String>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    Ok(Some(extract_str_seq(val, ctx)?))
}

fn extract_opt_str_or_seq(
    obj: Option<&Bound<'_, PyAny>>,
    ctx: &str,
) -> PyResult<Option<Vec<String>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if val.is_instance_of::<PyString>() {
        return Ok(Some(vec![val.extract::<String>()?]));
    }
    Ok(Some(extract_str_seq(val, ctx)?))
}

type FieldsAndAliases = (Option<Vec<String>>, BTreeMap<String, String>);

/// Extract `(fields, aliases)` supporting both `Sequence[str]` and `Mapping[str, str]` for `fields`.
fn extract_fields_and_aliases(
    fields: Option<&Bound<'_, PyAny>>,
    aliases: Option<&Bound<'_, PyAny>>,
    ctx: &str,
) -> PyResult<FieldsAndAliases> {
    let mut alias_map = BTreeMap::new();
    if let Some(am) = mapping_to_btreemap(aliases, ctx)? {
        alias_map = am;
    }
    let (phys, merged_aliases) = match fields {
        None => normalize_fields_spec(None, None, &alias_map),
        Some(f) if f.is_none() => normalize_fields_spec(None, None, &alias_map),
        Some(f) if is_mapping(f) => {
            let pairs = mapping_str_pairs(f, ctx)?;
            normalize_fields_spec(None, Some(&pairs), &alias_map)
        }
        Some(f) => {
            let seq = extract_str_seq(f, ctx)?;
            normalize_fields_spec(Some(&seq), None, &alias_map)
        }
    };
    Ok((phys, merged_aliases))
}

fn is_pathlike(obj: &Bound<'_, PyAny>) -> bool {
    if obj.is_instance_of::<PyString>() {
        return false;
    }
    if let Ok(os) = PyModule::import(obj.py(), "os")
        && let Ok(pl_cls) = os.getattr("PathLike")
        && let Ok(ok) = obj.is_instance(&pl_cls)
    {
        return ok;
    }
    false
}

/// Extract a `SourceRef` plus a canonical Python representation (`Path` for `PathLike`,
/// `str` for `str`, tuple of `Path`/`str` for file-list sequences, original DataFrame for in-memory objects).
pub(crate) fn extract_source_ref<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<(SourceRef, Bound<'py, PyAny>)> {
    if let Ok(s) = obj.extract::<String>() {
        return Ok((SourceRef::Path(PathBuf::from(s)), obj.clone()));
    }
    if is_pathlike(obj) {
        let p: PathBuf = obj.extract()?;
        let pathlib = PyModule::import(py, "pathlib")?;
        let py_path = pathlib.getattr("Path")?.call1((obj,))?;
        return Ok((SourceRef::Path(p), py_path));
    }
    // AF-038: support explicit Sequence[str | PathLike] of parquet files
    if (obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>())
        && let Ok(iter) = obj.try_iter()
    {
        let mut files: Vec<PathBuf> = Vec::new();
        let mut py_items: Vec<Py<PyAny>> = Vec::new();
        let pathlib = PyModule::import(py, "pathlib")?;
        let mut all_paths = true;
        for item in iter {
            let item = item?;
            if let Ok(s) = item.extract::<String>() {
                files.push(PathBuf::from(s));
                py_items.push(item.unbind());
            } else if is_pathlike(&item) {
                let p: PathBuf = item.extract()?;
                let py_p = pathlib.getattr("Path")?.call1((&item,))?;
                files.push(p);
                py_items.push(py_p.unbind());
            } else {
                all_paths = false;
                break;
            }
        }
        if all_paths {
            let tup = PyTuple::new(py, py_items)?;
            return Ok((SourceRef::Files(files), tup.into_any()));
        }
    }
    let batch = py_to_record_batch(py, obj)?;
    Ok((SourceRef::Batch(Arc::new(batch)), obj.clone()))
}

/// Extract `(by, left_on, right_on)` from `by: str | tuple[str, str]` + optional `left_on`/`right_on` (AF-054).
fn extract_join_by_keys(
    by: &Bound<'_, PyAny>,
    left_on: Option<String>,
    right_on: Option<String>,
    cls_name: &str,
) -> PyResult<(String, Option<String>, Option<String>)> {
    if let Ok(s) = by.extract::<String>() {
        return Ok((s, left_on, right_on));
    }
    if let Ok((l, r)) = by.extract::<(String, String)>() {
        if left_on.is_some() || right_on.is_some() {
            return Err(PyValueError::new_err(format!(
                "{cls_name}: pass either by=(left, right) or left_on/right_on, not both"
            )));
        }
        return Ok((l.clone(), Some(l), Some(r)));
    }
    Err(PyTypeError::new_err(format!(
        "{cls_name}.by must be str or 2-tuple (left_col, right_col), got {}",
        py_type_name(by)
    )))
}

/// Extract a `TableSource` from `TableSource | str | PathLike | DataFrame`, returning
/// `(rust_table_source, python_orig_source_obj)`.
fn extract_table_source<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<(TableSource, Arc<Py<PyAny>>)> {
    if let Ok(ts) = obj.extract::<PyRef<'_, PyTableSource>>() {
        return Ok((ts.inner.clone(), Arc::new(obj.clone().unbind())));
    }
    let (src_ref, py_repr) = extract_source_ref(py, obj)?;
    Ok((TableSource::new(src_ref), Arc::new(py_repr.unbind())))
}

fn json_value_to_py<'py>(py: Python<'py>, val: &Value) -> PyResult<Bound<'py, PyAny>> {
    match val {
        Value::Null => Ok(py.None().into_bound(py)),
        Value::Bool(b) => Ok((*b).into_pyobject(py)?.to_owned().into_any()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any())
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.into_any())
            } else {
                Err(PyValueError::new_err(format!(
                    "unsupported JSON number {n}"
                )))
            }
        }
        Value::String(s) => Ok(s.as_str().into_pyobject(py)?.into_any()),
        Value::Array(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(json_value_to_py(py, item)?)?;
            }
            Ok(list.into_any())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_value_to_py(py, v)?)?;
            }
            Ok(dict.into_any())
        }
    }
}

fn dump_json_py(py: Python<'_>, val: &Value, indent: Option<usize>) -> PyResult<String> {
    let py_obj = json_value_to_py(py, val)?;
    let json_mod = PyModule::import(py, "json")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("sort_keys", true)?;
    match indent {
        Some(n) => kwargs.set_item("indent", n)?,
        None => kwargs.set_item("indent", py.None())?,
    }
    json_mod
        .getattr("dumps")?
        .call((py_obj,), Some(&kwargs))?
        .extract()
}

fn opt_py_clone<'py>(py: Python<'py>, opt: &Option<Arc<Py<PyAny>>>) -> Bound<'py, PyAny> {
    match opt {
        Some(a) => a.as_ref().bind(py).clone(),
        None => py.None().into_bound(py),
    }
}

fn opt_store(obj: Option<&Bound<'_, PyAny>>) -> Option<Arc<Py<PyAny>>> {
    obj.filter(|v| !v.is_none())
        .map(|v| Arc::new(v.clone().unbind()))
}

// ---------------------------------------------------------------------------
// 1. UniverseSpec
// ---------------------------------------------------------------------------

/// Named declarative PIT universe specification with optional base, exclusions, and liquidity filter.
#[pyclass(name = "UniverseSpec", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub struct PyUniverseSpec {
    pub(crate) inner: UniverseSpec,
}

#[pymethods]
impl PyUniverseSpec {
    #[new]
    #[pyo3(signature = (name, expr, parent=None, description=None))]
    fn new(
        name: &Bound<'_, PyAny>,
        expr: &Bound<'_, PyAny>,
        parent: Option<&Bound<'_, PyAny>>,
        description: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let name_s: String = name
            .extract()
            .map_err(|_| PyValueError::new_err("UniverseSpec.name must be a non-empty string"))?;
        let expr_s: String = expr
            .extract()
            .map_err(|_| PyValueError::new_err("UniverseSpec.expr must be a non-empty string"))?;
        let parent_s = match parent {
            None => None,
            Some(p) if p.is_none() => None,
            Some(p) => Some(p.str()?.to_string()),
        };
        let desc_s = match description {
            None => None,
            Some(d) if d.is_none() => None,
            Some(d) => Some(d.str()?.to_string()),
        };
        let inner =
            UniverseSpec::try_new(name_s, expr_s, parent_s, desc_s).map_err(map_data_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn expr(&self) -> &str {
        &self.inner.expr
    }

    #[getter]
    fn parent(&self) -> Option<&str> {
        self.inner.parent.as_deref()
    }

    #[getter]
    fn description(&self) -> Option<&str> {
        self.inner.description.as_deref()
    }

    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.fingerprint()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    #[pyo3(signature = (*, indent=Some(2)))]
    fn to_json(&self, py: Python<'_>, indent: Option<usize>) -> PyResult<String> {
        dump_json_py(py, &self.inner.to_json_value(), indent)
    }

    #[classmethod]
    fn from_dict(_cls: &Bound<'_, PyType>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        if !is_mapping(data) {
            return Err(PyTypeError::new_err(format!(
                "UniverseSpec.from_dict expects a mapping (got {})",
                py_type_name(data)
            )));
        }
        let name = data.get_item("name")?.str()?.to_string();
        let expr = data.get_item("expr")?.str()?.to_string();
        let parent = data
            .call_method1("get", ("parent",))?
            .extract::<Option<Bound<'_, PyAny>>>()?
            .filter(|v| !v.is_none())
            .map(|v| v.str().map(|s| s.to_string()))
            .transpose()?;
        let description = data
            .call_method1("get", ("description",))?
            .extract::<Option<Bound<'_, PyAny>>>()?
            .filter(|v| !v.is_none())
            .map(|v| v.str().map(|s| s.to_string()))
            .transpose()?;
        let inner = UniverseSpec::try_new(name, expr, parent, description).map_err(map_data_err)?;
        Ok(Self { inner })
    }

    #[classmethod]
    fn from_json(_cls: &Bound<'_, PyType>, payload: &str) -> PyResult<Self> {
        let inner = UniverseSpec::from_json(payload).map_err(map_data_err)?;
        Ok(Self { inner })
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other_u) = other.extract::<PyRef<'_, PyUniverseSpec>>() else {
            return Ok(py.NotImplemented());
        };
        match op {
            CompareOp::Eq => Ok((self.inner == other_u.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            CompareOp::Ne => Ok((self.inner != other_u.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "UniverseSpec(name={:?}, expr={:?}, parent={:?}, description={:?})",
            self.inner.name, self.inner.expr, self.inner.parent, self.inner.description
        )
    }
}

// ---------------------------------------------------------------------------
// 1b. SessionClock (AF-084 / AF-085 / AF-090)
// ---------------------------------------------------------------------------

/// Exchange intraday session clock controlling lunch-break resets and cross-midnight
/// `trading_day` rollover (`"cn_equity"`, `"cn_futures"`, `"utc_24x7"`, or `"custom"`).
#[pyclass(name = "SessionClock", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub struct PySessionClock {
    pub(crate) inner: SessionClock,
}

fn extract_session_clock(obj: &Bound<'_, PyAny>) -> PyResult<SessionClock> {
    if let Ok(clk) = obj.extract::<PyRef<'_, PySessionClock>>() {
        return Ok(clk.inner.clone());
    }
    if let Ok(name) = obj.extract::<String>() {
        return SessionClock::parse_name(&name).map_err(map_data_err);
    }
    Err(PyTypeError::new_err(format!(
        "session_clock must be SessionClock or str (got {})",
        py_type_name(obj)
    )))
}

fn extract_opt_session_clock(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<SessionClock>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    Ok(Some(extract_session_clock(val)?))
}

#[pymethods]
impl PySessionClock {
    #[new]
    #[pyo3(signature = (name="cn_equity", *, sessions=None, night_rollover_sec=None))]
    fn new(
        name: &str,
        sessions: Option<&Bound<'_, PyAny>>,
        night_rollover_sec: Option<i32>,
    ) -> PyResult<Self> {
        let trimmed = name.trim().to_ascii_lowercase();
        if trimmed == "custom" {
            let Some(sess_obj) = sessions.filter(|v| !v.is_none()) else {
                return Err(PyValueError::new_err(
                    "SessionClock('custom', ...) requires a non-empty sessions sequence of (start_sec, end_sec) tuples",
                ));
            };
            if sess_obj.is_instance_of::<PyString>() || sess_obj.is_instance_of::<PyBytes>() {
                return Err(PyTypeError::new_err(format!(
                    "SessionClock.sessions must be a sequence of (start_sec, end_sec) tuples (got {})",
                    py_type_name(sess_obj)
                )));
            }
            let mut parsed: Vec<(i32, i32)> = Vec::new();
            for item in sess_obj.try_iter()? {
                let pair = item?;
                let (lo, hi): (i32, i32) = pair.extract().map_err(|_| {
                    PyTypeError::new_err(
                        "SessionClock.sessions items must be 2-tuples of ints (start_sec, end_sec)",
                    )
                })?;
                parsed.push((lo, hi));
            }
            let inner = SessionClock::Custom {
                sessions: parsed,
                night_rollover_sec,
            };
            inner.validate().map_err(map_data_err)?;
            return Ok(Self { inner });
        }

        if sessions.is_some_and(|v| !v.is_none()) || night_rollover_sec.is_some() {
            return Err(PyValueError::new_err(
                "sessions and night_rollover_sec are only valid when name='custom'",
            ));
        }
        let inner = SessionClock::parse_name(name).map_err(map_data_err)?;
        inner.validate().map_err(map_data_err)?;
        Ok(Self { inner })
    }

    #[classmethod]
    fn cn_equity(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: SessionClock::CnEquity,
        }
    }

    #[classmethod]
    fn cn_futures(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: SessionClock::CnFutures,
        }
    }

    #[classmethod]
    fn utc_24x7(_cls: &Bound<'_, PyType>) -> Self {
        Self {
            inner: SessionClock::Utc24x7,
        }
    }

    #[getter]
    fn name(&self) -> &'static str {
        self.inner.as_str()
    }

    #[getter]
    fn night_rollover_sec(&self) -> Option<i32> {
        self.inner.night_rollover_sec()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other_c) = other.extract::<PyRef<'_, PySessionClock>>() else {
            return Ok(py.NotImplemented());
        };
        match op {
            CompareOp::Eq => Ok((self.inner == other_c.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            CompareOp::Ne => Ok((self.inner != other_c.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            SessionClock::CnEquity => "SessionClock('cn_equity')".to_string(),
            SessionClock::CnFutures => "SessionClock('cn_futures')".to_string(),
            SessionClock::Utc24x7 => "SessionClock('utc_24x7')".to_string(),
            SessionClock::Custom {
                sessions,
                night_rollover_sec,
            } => format!(
                "SessionClock('custom', sessions={sessions:?}, night_rollover_sec={night_rollover_sec:?})"
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// 2. TableSource
// ---------------------------------------------------------------------------

/// Declarative primary or sidecar tabular market data source (`Parquet`, DataFrame, or Hive tree).
#[pyclass(name = "TableSource", from_py_object, frozen)]
#[derive(Clone)]
pub struct PyTableSource {
    pub(crate) inner: TableSource,
    path_py: Arc<Py<PyAny>>,
}

#[pymethods]
impl PyTableSource {
    #[new]
    #[pyo3(signature = (
        path,
        key="ts_code",
        date_col="trade_date",
        partition_keys=None,
        glob=None,
        frequency=None,
        timestamp_col=None,
        session_clock=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataSpec join specification signature"
    )]
    fn new(
        py: Python<'_>,
        path: &Bound<'_, PyAny>,
        key: &str,
        date_col: &str,
        partition_keys: Option<&Bound<'_, PyAny>>,
        glob: Option<String>,
        frequency: Option<String>,
        timestamp_col: Option<String>,
        session_clock: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let (src_ref, py_path) = extract_source_ref(py, path)?;
        let pkeys = extract_opt_str_seq(partition_keys, "TableSource.partition_keys")?;
        let clock = extract_opt_session_clock(session_clock)?;
        let mut inner = TableSource::new(src_ref)
            .with_key(key)
            .with_date_col(date_col);
        if let Some(ks) = pkeys {
            inner = inner.with_partition_keys(ks);
        }
        if let Some(g) = glob {
            inner = inner.with_glob(g);
        }
        if let Some(f) = frequency {
            inner = inner.with_frequency(f);
        }
        if let Some(ts) = timestamp_col {
            inner = inner.with_timestamp_col(ts);
        }
        if let Some(clk) = clock {
            inner = inner.with_session_clock(clk);
        }
        inner.validate().map_err(map_data_err)?;
        Ok(Self {
            inner,
            path_py: Arc::new(py_path.unbind()),
        })
    }

    /// Construct a pure declarative, read-only ClickHouse `TableSource` (`AF-147`).
    ///
    /// Zero raw SQL is exposed: table/column/order identifiers and optional row-level `where`
    /// predicates are eagerly validated before internal SQL construction, every HTTP query
    /// enforces `readonly=1`, and credentials/URLs are resolved solely from environment variables
    /// (never serialized into canonical JSON, fingerprints, or cache keys).
    #[classmethod]
    #[pyo3(signature = (
        table,
        *,
        date_col="trade_date",
        symbol_col=Some("ts_code".to_string()),
        columns=None,
        r#where=None,
        final_=false,
        dedup_order_by=None,
        date_format="auto",
        cache_dir=None,
        url_env="ALFARS_CH_URL",
        user_env="ALFARS_CH_USER",
        password_env="ALFARS_CH_PASSWORD",
        database_env="ALFARS_CH_DATABASE",
        timeout_secs=120,
        max_rows=None,
        date_tz="UTC",
        key_col=None,
        key=None,
        name=None,
        frequency=None,
        timestamp_col=None,
        session_clock=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataSpec join specification signature"
    )]
    fn from_clickhouse(
        cls: &Bound<'_, PyType>,
        table: &str,
        date_col: &str,
        symbol_col: Option<String>,
        columns: Option<&Bound<'_, PyAny>>,
        r#where: Option<String>,
        final_: bool,
        dedup_order_by: Option<String>,
        date_format: &str,
        cache_dir: Option<&Bound<'_, PyAny>>,
        url_env: &str,
        user_env: &str,
        password_env: &str,
        database_env: &str,
        timeout_secs: u64,
        max_rows: Option<usize>,
        date_tz: &str,
        key_col: Option<String>,
        key: Option<String>,
        name: Option<String>,
        frequency: Option<String>,
        timestamp_col: Option<String>,
        session_clock: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if key.is_some() && key_col.is_some() {
            return Err(PyValueError::new_err(
                "TableSource.from_clickhouse: pass at most one of key or key_col",
            ));
        }
        if date_tz.trim().is_empty() {
            return Err(PyValueError::new_err(
                "TableSource.from_clickhouse: date_tz must be non-empty",
            ));
        }
        if let Some(ref n) = name
            && n.trim().is_empty()
        {
            return Err(PyValueError::new_err(
                "TableSource.from_clickhouse: name must be non-empty when specified",
            ));
        }
        let cols_vec = extract_opt_str_seq(columns, "TableSource.from_clickhouse.columns")?;
        let cache_path: Option<PathBuf> = match cache_dir {
            None => None,
            Some(v) if v.is_none() => None,
            Some(v) => {
                let p: PathBuf = v.extract().map_err(|_| {
                    PyTypeError::new_err(format!(
                        "TableSource.from_clickhouse cache_dir must be str, PathLike, or None (got {})",
                        py_type_name(v)
                    ))
                })?;
                if p.as_os_str().is_empty() {
                    return Err(PyValueError::new_err(
                        "TableSource.from_clickhouse cache_dir must be non-empty when specified",
                    ));
                }
                Some(expand_tilde(p))
            }
        };
        let clock = extract_opt_session_clock(session_clock)?;

        let mut ch = ClickHouseTableSpec::new(table)
            .with_final(final_)
            .with_url_env(url_env)
            .with_user_env(user_env)
            .with_password_env(password_env)
            .with_database_env(database_env)
            .with_timeout_secs(timeout_secs);
        if let Some(cols) = cols_vec {
            ch = ch.with_columns(cols);
        }
        if let Some(clause) = r#where {
            ch = ch.with_where_clause(clause);
        }
        if let Some(ord) = dedup_order_by {
            ch = ch.with_dedup_order_by(ord);
        }
        if date_format.trim() != "auto" {
            ch = ch.with_date_format(date_format.trim());
        }
        if let Some(dir) = cache_path {
            ch = ch.with_cache_dir(dir);
        }
        if let Some(mr) = max_rows {
            ch = ch.with_max_rows(mr);
        }
        ch.validate().map_err(map_data_err)?;

        let eff_key = if let Some(k) = key.or(key_col) {
            k
        } else {
            symbol_col.unwrap_or_default()
        };
        let mut inner = TableSource::new(SourceRef::ClickHouse(ch))
            .with_key(eff_key)
            .with_date_col(date_col);
        if let Some(f) = frequency {
            inner = inner.with_frequency(f);
        }
        if let Some(ts) = timestamp_col {
            inner = inner.with_timestamp_col(ts);
        }
        if let Some(clk) = clock {
            inner = inner.with_session_clock(clk);
        }
        inner.validate().map_err(map_data_err)?;

        let py = cls.py();
        let py_path = format!("clickhouse://{table}")
            .into_pyobject(py)?
            .into_any()
            .unbind();
        Ok(Self {
            inner,
            path_py: Arc::new(py_path),
        })
    }

    #[getter]
    fn path<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.path_py.as_ref().bind(py).clone()
    }

    #[getter]
    fn key(&self) -> &str {
        &self.inner.key
    }

    #[getter]
    fn date_col(&self) -> &str {
        &self.inner.date_col
    }

    #[getter]
    fn partition_keys<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        match &self.inner.partition_keys {
            None => Ok(None),
            Some(ks) => Ok(Some(PyTuple::new(py, ks)?)),
        }
    }

    #[getter]
    fn glob(&self) -> Option<&str> {
        self.inner.glob.as_deref()
    }

    #[getter]
    fn frequency(&self) -> Option<&str> {
        self.inner.frequency.as_deref()
    }

    #[getter]
    fn timestamp_col(&self) -> Option<&str> {
        self.inner.timestamp_col.as_deref()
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
            "TableSource(path={}, key={:?}, date_col={:?}, partition_keys={:?}, frequency={:?}, timestamp_col={:?})",
            self.inner.source.to_json_repr(),
            self.inner.key,
            self.inner.date_col,
            self.inner.partition_keys,
            self.inner.frequency,
            self.inner.timestamp_col,
        )
    }
}

// ---------------------------------------------------------------------------
// 3. TableJoin
// ---------------------------------------------------------------------------

/// Exact-key tabular left join aligning sidecar columns onto the primary market panel.
#[pyclass(name = "TableJoin", from_py_object, frozen)]
#[derive(Clone)]
pub struct PyTableJoin {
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

// ---------------------------------------------------------------------------
// 4. StaticJoin
// ---------------------------------------------------------------------------

/// Static instrument-level metadata left join (e.g., sector, listing date, or contract spec).
#[pyclass(name = "StaticJoin", from_py_object, frozen)]
#[derive(Clone)]
pub struct PyStaticJoin {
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

// ---------------------------------------------------------------------------
// 5. AsofJoin
// ---------------------------------------------------------------------------

/// Point-in-time backward as-of join aligning timestamped or disclosure-dated records without look-ahead.
#[pyclass(name = "AsofJoin", from_py_object, frozen)]
#[derive(Clone)]
pub struct PyAsofJoin {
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

// ---------------------------------------------------------------------------
// 6. EventTriggerJoin
// ---------------------------------------------------------------------------

/// Point-in-time event trigger indicator join marking trading sessions within a causal post-event window.
#[pyclass(name = "EventTriggerJoin", from_py_object, frozen)]
#[derive(Clone)]
pub struct PyEventTriggerJoin {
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

// ---------------------------------------------------------------------------
// 7. EventCountJoin
// ---------------------------------------------------------------------------

/// Point-in-time rolling event-count join tallying disclosed events within a backward lookback window.
#[pyclass(name = "EventCountJoin", from_py_object, frozen)]
#[derive(Clone)]
pub struct PyEventCountJoin {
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

// ---------------------------------------------------------------------------
// 7b. EventAggJoin (AF-053)
// ---------------------------------------------------------------------------

/// Point-in-time rolling event aggregation join (`sum`, `mean`, `min`, `max`, `last`) over causal lookback windows.
#[pyclass(name = "EventAggJoin", from_py_object, frozen)]
#[derive(Clone)]
pub struct PyEventAggJoin {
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

// ---------------------------------------------------------------------------
// 8. IntervalJoin
// ---------------------------------------------------------------------------

/// Point-in-time validity-interval join matching `[effective_start, effective_end]` spans causally.
#[pyclass(name = "IntervalJoin", from_py_object, frozen)]
#[derive(Clone)]
pub struct PyIntervalJoin {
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

// ---------------------------------------------------------------------------
// 9. DateAsofJoin
// ---------------------------------------------------------------------------

/// Point-in-time calendar-date as-of join broadcasting macro or cross-market series onto trading dates.
#[pyclass(name = "DateAsofJoin", from_py_object, frozen)]
#[derive(Clone)]
pub struct PyDateAsofJoin {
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

// ---------------------------------------------------------------------------
// 9b. FundamentalAsofJoin (AF-075)
// ---------------------------------------------------------------------------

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
pub struct PyFundamentalAsofJoin {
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

// ---------------------------------------------------------------------------
// 9c. EventStateJoin (AF-076)
// ---------------------------------------------------------------------------

/// Point-in-time stateful event join tracking active state transitions (e.g., ST, pledge, or halt flags).
#[pyclass(name = "EventStateJoin", from_py_object, frozen)]
#[derive(Clone)]
pub struct PyEventStateJoin {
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

// ---------------------------------------------------------------------------
// 9d. IntradayRollupJoin (AF-084 / AF-085 / AF-090)
// ---------------------------------------------------------------------------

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
pub struct PyIntradayRollupJoin {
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

// ---------------------------------------------------------------------------
// 9e. FuturesRollJoin (AF-086)
// ---------------------------------------------------------------------------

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
pub struct PyFuturesRollJoin {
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

// ---------------------------------------------------------------------------
// 9f. OptionSurfaceJoin (AF-087)
// ---------------------------------------------------------------------------

/// Option implied-volatility surface rollup join projecting term/moneyness slices onto daily underlyings.
#[pyclass(name = "OptionSurfaceJoin", from_py_object, frozen)]
#[derive(Clone)]
pub struct PyOptionSurfaceJoin {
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

// ---------------------------------------------------------------------------
// 10. ForeignAsset
// ---------------------------------------------------------------------------

/// Secondary asset-class reference (`DataSpec` + field bindings) joined into a multi-asset panel.
#[pyclass(name = "ForeignAsset", from_py_object, frozen)]
#[derive(Clone)]
pub struct PyForeignAsset {
    pub(crate) inner: ForeignAsset,
    data_py: PyDataSpec,
}

#[pymethods]
impl PyForeignAsset {
    #[new]
    #[pyo3(signature = (
        data,
        foreign_key="stk_code",
        target_key="ts_code",
        project_fields=None,
        project_universes=None,
        lookback_days=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataSpec join specification signature"
    )]
    fn new(
        data: &Bound<'_, PyAny>,
        foreign_key: &str,
        target_key: &str,
        project_fields: Option<&Bound<'_, PyAny>>,
        project_universes: Option<&Bound<'_, PyAny>>,
        lookback_days: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let data_spec = data.extract::<PyDataSpec>().map_err(|_| {
            PyTypeError::new_err(format!(
                "ForeignAsset.data must be a DataSpec (got {})",
                py_type_name(data)
            ))
        })?;
        let pf = match project_fields {
            None => None,
            Some(v) if v.is_none() => None,
            Some(v) => Some(mapping_str_pairs(v, "ForeignAsset.project_fields")?),
        };
        let pu = extract_opt_str_seq(project_universes, "ForeignAsset.project_universes")?;
        let lb = match lookback_days {
            None => None,
            Some(v) if v.is_none() => None,
            Some(v) => {
                if v.is_instance_of::<PyBool>() || !v.is_instance_of::<PyInt>() {
                    return Err(PyTypeError::new_err(format!(
                        "ForeignAsset.lookback_days must be a non-negative int or None (got {})",
                        py_type_name(v)
                    )));
                }
                let n: i64 = v.extract()?;
                if n < 0 {
                    return Err(PyValueError::new_err(format!(
                        "ForeignAsset.lookback_days must be >= 0 (got {n})"
                    )));
                }
                Some(n as usize)
            }
        };

        let inner = ForeignAsset {
            data: Box::new(data_spec.inner.clone()),
            foreign_key: foreign_key.to_string(),
            target_key: target_key.to_string(),
            project_fields: pf,
            project_universes: pu,
            lookback_days: lb,
        };
        inner.validate().map_err(map_data_err)?;
        Ok(Self {
            inner,
            data_py: data_spec,
        })
    }

    #[getter]
    fn data(&self) -> PyDataSpec {
        self.data_py.clone()
    }

    #[getter]
    fn foreign_key(&self) -> &str {
        &self.inner.foreign_key
    }

    #[getter]
    fn target_key(&self) -> &str {
        &self.inner.target_key
    }

    #[getter]
    fn project_fields<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.inner.project_fields {
            None => Ok(None),
            Some(pairs) => {
                let d = PyDict::new(py);
                for (k, v) in pairs {
                    d.set_item(k, v)?;
                }
                Ok(Some(d))
            }
        }
    }

    #[getter]
    fn project_universes<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        match &self.inner.project_universes {
            None => Ok(None),
            Some(us) => Ok(Some(PyTuple::new(py, us)?)),
        }
    }

    #[getter]
    fn lookback_days(&self) -> Option<usize> {
        self.inner.lookback_days
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    fn __repr__(&self) -> String {
        format!(
            "ForeignAsset(foreign_key={:?}, target_key={:?}, lookback_days={:?})",
            self.inner.foreign_key, self.inner.target_key, self.inner.lookback_days
        )
    }
}

// ---------------------------------------------------------------------------
// 11. DataSpec
// ---------------------------------------------------------------------------

/// Declarative multi-source Stage-1 PIT panel specification (`AF-032`..`AF-147`).
///
/// Stage-1 expressions (`row_filter`, `derived`, `post_derived`, and join `filter` predicates)
/// support arithmetic, comparisons, boolean logic (`&`, `|`, `~`, `and`, `or`, `not`),
/// null/finite checks, date/trading-day math, and string predicates (`starts_with` / `startswith`,
/// `ends_with` / `endswith`, `contains` / `contains_str`, with unary `~` / `not`, `AF-135`).
#[pyclass(name = "DataSpec", from_py_object, frozen)]
#[derive(Clone)]
pub struct PyDataSpec {
    pub(crate) inner: DataSpec,
    primary_py: PyTableSource,
    calendar_py: Option<Arc<Py<PyAny>>>,
    joins_py: Vec<Arc<Py<PyAny>>>,
    foreign_assets_py: Option<Vec<(String, PyForeignAsset)>>,
    has_derived: bool,
    has_post_derived: bool,
    has_aliases: bool,
    has_rename: bool,
}

fn extract_join_spec(obj: &Bound<'_, PyAny>) -> PyResult<JoinSpec> {
    if let Ok(j) = obj.extract::<PyRef<'_, PyTableJoin>>() {
        return Ok(JoinSpec::Table(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyStaticJoin>>() {
        return Ok(JoinSpec::Static(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyAsofJoin>>() {
        return Ok(JoinSpec::Asof(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyEventTriggerJoin>>() {
        return Ok(JoinSpec::EventTrigger(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyEventCountJoin>>() {
        return Ok(JoinSpec::EventCount(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyEventAggJoin>>() {
        return Ok(JoinSpec::EventAgg(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyIntervalJoin>>() {
        return Ok(JoinSpec::Interval(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyDateAsofJoin>>() {
        return Ok(JoinSpec::DateAsof(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyFundamentalAsofJoin>>() {
        return Ok(JoinSpec::FundamentalAsof(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyEventStateJoin>>() {
        return Ok(JoinSpec::EventState(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyIntradayRollupJoin>>() {
        return Ok(JoinSpec::IntradayRollup(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyFuturesRollJoin>>() {
        return Ok(JoinSpec::FuturesRoll(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyOptionSurfaceJoin>>() {
        return Ok(JoinSpec::OptionSurface(j.inner.clone()));
    }
    Err(PyTypeError::new_err(format!(
        "DataSpec.joins item must be a *Join spec (got {})",
        py_type_name(obj)
    )))
}

#[pymethods]
impl PyDataSpec {
    #[new]
    #[pyo3(signature = (
        primary,
        calendar=None,
        joins=None,
        row_filter=None,
        derived=None,
        foreign_assets=None,
        universes=None,
        aliases=None,
        rename=None,
        symbols=None,
        custom_fields=None,
        allow_custom_fields=true,
        post_derived=None,
        sanitize_adj_factor="ffill_or_one",
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataSpec join specification signature"
    )]
    fn new(
        py: Python<'_>,
        primary: &Bound<'_, PyAny>,
        calendar: Option<&Bound<'_, PyAny>>,
        joins: Option<&Bound<'_, PyAny>>,
        row_filter: Option<String>,
        derived: Option<&Bound<'_, PyAny>>,
        foreign_assets: Option<&Bound<'_, PyAny>>,
        universes: Option<&Bound<'_, PyAny>>,
        aliases: Option<&Bound<'_, PyAny>>,
        rename: Option<&Bound<'_, PyAny>>,
        symbols: Option<&Bound<'_, PyAny>>,
        custom_fields: Option<&Bound<'_, PyAny>>,
        allow_custom_fields: bool,
        post_derived: Option<&Bound<'_, PyAny>>,
        sanitize_adj_factor: &str,
    ) -> PyResult<Self> {
        let primary_py = if let Ok(ts) = primary.extract::<PyTableSource>() {
            ts
        } else {
            let (src_ref, py_path) = extract_source_ref(py, primary)?;
            PyTableSource {
                inner: TableSource::new(src_ref),
                path_py: Arc::new(py_path.unbind()),
            }
        };

        let (calendar_rust, calendar_py) = match calendar {
            None => (None, None),
            Some(c) if c.is_none() => (None, None),
            Some(c) => {
                let (ts, orig) = extract_table_source(py, c)?;
                (Some(ts), Some(orig))
            }
        };

        let mut join_specs = Vec::new();
        let mut joins_py = Vec::new();
        if let Some(js) = joins
            && !js.is_none()
        {
            for item in js.try_iter()? {
                let b = item?;
                join_specs.push(extract_join_spec(&b)?);
                joins_py.push(Arc::new(b.unbind()));
            }
        }

        let (derived_vec, has_derived) = match derived {
            None => (Vec::new(), false),
            Some(v) if v.is_none() => (Vec::new(), false),
            Some(v) => (mapping_str_pairs(v, "DataSpec.derived")?, true),
        };
        let (post_derived_vec, has_post_derived) = match post_derived {
            None => (Vec::new(), false),
            Some(v) if v.is_none() => (Vec::new(), false),
            Some(v) => (mapping_str_pairs(v, "DataSpec.post_derived")?, true),
        };

        let sanitize_policy =
            SanitizeAdjFactor::parse(sanitize_adj_factor).map_err(map_data_err)?;

        let mut fa_rust: BTreeMap<String, ForeignAsset> = BTreeMap::new();
        let mut fa_py_opt: Option<Vec<(String, PyForeignAsset)>> = None;
        if let Some(fa_obj) = foreign_assets
            && !fa_obj.is_none()
        {
            if !is_mapping(fa_obj) {
                return Err(PyTypeError::new_err(format!(
                    "DataSpec.foreign_assets must be a mapping (got {})",
                    py_type_name(fa_obj)
                )));
            }
            let items = fa_obj.call_method0("items")?;
            let mut pairs = Vec::new();
            for entry in items.try_iter()? {
                let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
                let ks = k.str()?.to_string();
                let fa = v.extract::<PyForeignAsset>().map_err(|_| {
                    PyTypeError::new_err(format!(
                        "foreign_assets[{ks:?}] must be a ForeignAsset (got {})",
                        py_type_name(&v)
                    ))
                })?;
                fa_rust.insert(ks.clone(), fa.inner.clone());
                pairs.push((ks, fa));
            }
            fa_py_opt = Some(pairs);
        }

        let mut univ_specs = Vec::new();
        if let Some(us) = universes
            && !us.is_none()
        {
            for item in us.try_iter()? {
                let b = item?;
                let u = b.extract::<PyRef<'_, PyUniverseSpec>>().map_err(|_| {
                    PyTypeError::new_err(format!(
                        "DataSpec.universes items must be UniverseSpec (got {})",
                        py_type_name(&b)
                    ))
                })?;
                univ_specs.push(u.inner.clone());
            }
        }

        let aliases_opt = mapping_to_btreemap(aliases, "DataSpec.aliases")?;
        let has_aliases = aliases_opt.is_some();
        let rename_opt = mapping_to_btreemap(rename, "DataSpec.rename")?;
        let has_rename = rename_opt.is_some();
        let symbols_opt = extract_opt_str_seq(symbols, "DataSpec.symbols")?;
        let custom_fields_opt = extract_opt_str_seq(custom_fields, "DataSpec.custom_fields")?;

        let inner = DataSpec {
            primary: primary_py.inner.clone(),
            calendar: calendar_rust,
            joins: join_specs,
            row_filter,
            derived: derived_vec,
            foreign_assets: fa_rust,
            universes: univ_specs,
            aliases: aliases_opt.unwrap_or_default(),
            rename: rename_opt.unwrap_or_default(),
            symbols: symbols_opt,
            custom_fields: custom_fields_opt,
            allow_custom_fields,
            post_derived: post_derived_vec,
            sanitize_adj_factor: sanitize_policy,
        };
        inner.validate().map_err(map_data_err)?;

        Ok(Self {
            inner,
            primary_py,
            calendar_py,
            joins_py,
            foreign_assets_py: fa_py_opt,
            has_derived,
            has_post_derived,
            has_aliases,
            has_rename,
        })
    }

    #[getter]
    fn primary(&self) -> PyTableSource {
        self.primary_py.clone()
    }

    #[getter]
    fn calendar<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        opt_py_clone(py, &self.calendar_py)
    }

    #[getter]
    fn joins<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<Bound<'py, PyAny>> = self
            .joins_py
            .iter()
            .map(|a| a.as_ref().bind(py).clone())
            .collect();
        PyTuple::new(py, items)
    }

    #[getter]
    fn row_filter(&self) -> Option<&str> {
        self.inner.row_filter.as_deref()
    }

    #[getter]
    fn derived<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if !self.has_derived {
            return Ok(None);
        }
        let d = PyDict::new(py);
        for (k, v) in &self.inner.derived {
            d.set_item(k, v)?;
        }
        Ok(Some(d))
    }

    #[getter]
    fn foreign_assets<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(ref pairs) = self.foreign_assets_py else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        for (k, fa) in pairs {
            d.set_item(k, fa.clone().into_pyobject(py)?)?;
        }
        Ok(Some(d))
    }

    #[getter]
    fn universes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<Bound<'py, PyAny>> = self
            .inner
            .universes
            .iter()
            .map(|u| {
                PyUniverseSpec { inner: u.clone() }
                    .into_pyobject(py)
                    .map(|b| b.into_any())
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, items)
    }

    #[getter]
    fn aliases<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if !self.has_aliases {
            return Ok(None);
        }
        let d = PyDict::new(py);
        for (k, v) in &self.inner.aliases {
            d.set_item(k, v)?;
        }
        Ok(Some(d))
    }

    #[getter]
    fn rename<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if !self.has_rename {
            return Ok(None);
        }
        let d = PyDict::new(py);
        for (k, v) in &self.inner.rename {
            d.set_item(k, v)?;
        }
        Ok(Some(d))
    }

    #[getter]
    fn symbols<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        match &self.inner.symbols {
            None => Ok(None),
            Some(s) => Ok(Some(PyTuple::new(py, s)?)),
        }
    }

    #[getter]
    fn custom_fields<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        match &self.inner.custom_fields {
            None => Ok(None),
            Some(c) => Ok(Some(PyTuple::new(py, c)?)),
        }
    }

    #[getter]
    fn allow_custom_fields(&self) -> bool {
        self.inner.allow_custom_fields
    }

    #[getter]
    fn post_derived<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if !self.has_post_derived {
            return Ok(None);
        }
        let d = PyDict::new(py);
        for (k, v) in &self.inner.post_derived {
            d.set_item(k, v)?;
        }
        Ok(Some(d))
    }

    #[getter]
    fn sanitize_adj_factor(&self) -> &'static str {
        self.inner.sanitize_adj_factor.as_str()
    }

    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.fingerprint()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    #[pyo3(signature = (*, indent=Some(2)))]
    fn to_json(&self, py: Python<'_>, indent: Option<usize>) -> PyResult<String> {
        dump_json_py(py, &self.inner.to_json_value(), indent)
    }

    fn __repr__(&self) -> String {
        format!(
            "DataSpec(primary={}, joins={}, foreign_assets={}, universes={})",
            self.inner.primary.source.to_json_repr(),
            self.inner.joins.len(),
            self.inner.foreign_assets.len(),
            self.inner.universes.len(),
        )
    }
}

// ---------------------------------------------------------------------------
// Internal Rust Hive Partition Discovery Helper (for tests & diagnostics)
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (path, *, cutoff=None, min_date=None, partition_keys=None))]
pub(crate) fn _resolve_source_files<'py>(
    py: Python<'py>,
    path: &Bound<'py, PyAny>,
    cutoff: Option<&Bound<'py, PyAny>>,
    min_date: Option<&Bound<'py, PyAny>>,
    partition_keys: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyList>, bool)> {
    let p: PathBuf = path.extract()?;
    let norm_cutoff = match cutoff {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => Some(normalize_naive_date(v, "cutoff")?),
    };
    let norm_min = match min_date {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => Some(normalize_naive_date(v, "min_date")?),
    };
    let pkeys = extract_opt_str_seq(partition_keys, "partition_keys")?;

    let (files, is_hive) =
        resolve_source_files(&p, norm_cutoff, norm_min, pkeys.as_deref()).map_err(map_data_err)?;
    let pathlib_path = PyModule::import(py, "pathlib")?.getattr("Path")?;
    let list = PyList::empty(py);
    for f in files {
        list.append(pathlib_path.call1((f,))?)?;
    }
    Ok((list, is_hive))
}
