//! Primary source, universe, and session-clock declarations (`UniverseSpec`,
//! `SessionClock`, `TableSource`) for Stage-1 `DataSpec`.

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString, PyTuple, PyType};

use alfars_data::panel::dataspec::{
    ClickHouseTableSpec, SessionClock, SourceRef, TableSource, UniverseSpec,
};

use super::extract::{
    dump_json_py, extract_opt_str_seq, extract_source_ref, is_mapping, json_value_to_py,
    map_data_err, py_type_name,
};
use crate::conversions::expand_tilde;

/// Named declarative PIT universe specification with optional base, exclusions, and liquidity filter.
#[pyclass(name = "UniverseSpec", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub(crate) struct PyUniverseSpec {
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

/// Exchange intraday session clock controlling lunch-break resets and cross-midnight
/// `trading_day` rollover (`"cn_equity"`, `"cn_futures"`, `"utc_24x7"`, or `"custom"`).
#[pyclass(name = "SessionClock", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub(crate) struct PySessionClock {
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

pub(super) fn extract_opt_session_clock(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<SessionClock>> {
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

/// Declarative primary or sidecar tabular market data source (`Parquet`, DataFrame, or Hive tree).
#[pyclass(name = "TableSource", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyTableSource {
    pub(crate) inner: TableSource,
    pub(super) path_py: Arc<Py<PyAny>>,
}

/// Extract a `TableSource` from `TableSource | str | PathLike | DataFrame`, returning
/// `(rust_table_source, python_orig_source_obj)`.
pub(super) fn extract_table_source<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<(TableSource, Arc<Py<PyAny>>)> {
    if let Ok(ts) = obj.extract::<PyRef<'_, PyTableSource>>() {
        return Ok((ts.inner.clone(), Arc::new(obj.clone().unbind())));
    }
    let (src_ref, py_repr) = extract_source_ref(py, obj)?;
    Ok((TableSource::new(src_ref), Arc::new(py_repr.unbind())))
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
