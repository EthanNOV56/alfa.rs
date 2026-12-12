use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use alfars_core::time::Date;
use alfars_data::legacy::research::universe::UniverseDefinition;
use alfars_lab::legacy::task_graph::{ErrorClass, RetryPolicy};

use super::tasks::{PyRetryPolicy, PyTaskSpec};

// ---------------------------------------------------------------------------
// cr-046 (T6 batch 2): B5 29-class completion (lib-surface §1.1 roster; single-source reuse of Rust types)
// ---------------------------------------------------------------------------

/// Declarative market data source specification rejecting credential-like parameter keys (`I-14`).
#[pyclass(name = "DataSource", from_py_object)]
#[derive(Clone)]
pub struct PyDataSource {
    pub name: String,
    pub kind: String,
    pub capabilities: Vec<String>,
    pub params: std::collections::HashMap<String, String>,
}

#[pymethods]
impl PyDataSource {
    #[new]
    fn new(
        name: String,
        kind: String,
        capabilities: Vec<String>,
        params: std::collections::HashMap<String, String>,
    ) -> PyResult<Self> {
        // I-14: credentials never land in DataSource parameters. The
        // vocabulary is the shared config.rs implementation (cr-057alpha §C
        // F-6: binding layer and config scan share one source — secret /
        // api / token / key / password).
        for key in params.keys() {
            if alfars_data::credential_like_key(key) {
                return Err(PyValueError::new_err(format!(
                    "credential-like parameter '{key}' is forbidden in DataSource.params (I-14); use .env"
                )));
            }
        }
        Ok(Self {
            name,
            kind,
            capabilities,
            params,
        })
    }
    #[getter]
    fn name(&self) -> String {
        self.name.clone()
    }
    #[getter]
    fn kind(&self) -> String {
        self.kind.clone()
    }
    #[getter]
    fn capabilities(&self) -> Vec<String> {
        self.capabilities.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "DataSource(name={:?}, kind={:?}, capabilities={:?})",
            self.name, self.kind, self.capabilities
        )
    }
}

/// Session data-environment declaration mapping research/production scope, sources, calendars, and frequency routes.
#[pyclass(name = "DataEnv", from_py_object)]
#[derive(Clone)]
pub struct PyDataEnv {
    pub scope: String,
    /// Declared sources remain retrievable after construction.
    pub sources: Vec<PyDataSource>,
    /// Optional aliases of the routes table's `"1d"` / `"tick"` keys.
    pub default_1d: Option<String>,
    pub default_tick: Option<String>,
    pub calendar_source: String,
    pub master_source: String,
    /// cr-057alpha §1.2-bis: frequency route table — key = Frequency prefix
    /// + "tick" (closed vocabulary, every key optional); value = declared
    /// dataset name (physical or composite). Undeclared frequencies
    /// hard-error at resolve time.
    pub routes: std::collections::BTreeMap<String, String>,
}

#[pymethods]
impl PyDataEnv {
    #[new]
    #[pyo3(signature = (scope, sources, default_1d, default_tick, calendar_source, master_source, routes=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataEnv signature"
    )]
    fn new(
        scope: String,
        sources: Vec<PyDataSource>,
        default_1d: Option<String>,
        default_tick: Option<String>,
        calendar_source: String,
        master_source: String,
        routes: Option<std::collections::BTreeMap<String, String>>,
    ) -> PyResult<Self> {
        if scope != "research" && scope != "production" {
            return Err(PyValueError::new_err("scope must be research|production"));
        }
        // Migration-period dual semantics (cr-057alpha §1.2-bis: dual calibers
        // coexist during the migration period): without an explicit routes table the defaults name SOURCES
        // (legacy form) and the capability-completeness check applies (Q8
        // static check); with routes the values name DATASETS (physical or
        // composite) whose existence is validated at config assembly
        // (dangling route = startup Err), not against this shell's sources.
        let routes = match routes {
            Some(table) => table,
            None => {
                let names: Vec<&str> = sources.iter().map(|s| s.name.as_str()).collect();
                for default in [&default_1d, &default_tick].into_iter().flatten() {
                    if !names.contains(&default.as_str()) {
                        return Err(PyValueError::new_err(
                            "default_1d/default_tick must reference a declared source",
                        ));
                    }
                }
                let mut table = std::collections::BTreeMap::new();
                if let Some(v) = &default_1d {
                    table.insert("1d".to_string(), v.clone());
                }
                if let Some(v) = &default_tick {
                    table.insert("tick".to_string(), v.clone());
                }
                table
            }
        };
        Ok(Self {
            scope,
            sources,
            default_1d,
            default_tick,
            calendar_source,
            master_source,
            routes,
        })
    }
    #[getter]
    fn scope(&self) -> String {
        self.scope.clone()
    }
    #[getter]
    fn sources(&self) -> Vec<PyDataSource> {
        self.sources.clone()
    }
    #[getter]
    fn default_1d(&self) -> Option<String> {
        self.default_1d.clone()
    }
    #[getter]
    fn default_tick(&self) -> Option<String> {
        self.default_tick.clone()
    }
    #[getter]
    fn calendar_source(&self) -> String {
        self.calendar_source.clone()
    }
    #[getter]
    fn master_source(&self) -> String {
        self.master_source.clone()
    }
    #[getter]
    fn routes(&self) -> std::collections::BTreeMap<String, String> {
        self.routes.clone()
    }
    /// cr-057alpha: dispatch through the routes table — the returned value
    /// IS the dataset name (physical or composite); an undeclared frequency
    /// is a hard error (no silent fallback). Exact key match (acceptance
    /// F-3): prefix matching would route "1mn" onto the "1m" entry.
    fn resolve(&self, field: String, frequency: String) -> PyResult<String> {
        let _ = field;
        self.routes
            .get(&frequency)
            .cloned()
            .ok_or_else(|| PyValueError::new_err(format!("unsupported frequency '{frequency}'")))
    }
    fn __repr__(&self) -> String {
        format!(
            "DataEnv(scope={:?}, sources={}, routes={:?})",
            self.scope,
            self.sources.len(),
            self.routes
        )
    }
}

// ---------------------------------------------------------------------------
// cr-057beta (batch 4): DataSyncConfig — DataSync station task config
// ---------------------------------------------------------------------------

/// Construction-time fail-closed validation of one DataSync window date
/// (spec §3): the string must be a well-formed YYYY-MM-DD calendar date.
pub(super) fn sync_window_date(s: &str) -> PyResult<Date> {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "window dates must be YYYY-MM-DD (got {s:?})"
        )));
    }
    let year = parts[0]
        .parse::<i32>()
        .map_err(|_| PyValueError::new_err(format!("invalid window date {s:?}")))?;
    let month = parts[1]
        .parse::<u8>()
        .map_err(|_| PyValueError::new_err(format!("invalid window date {s:?}")))?;
    let day = parts[2]
        .parse::<u8>()
        .map_err(|_| PyValueError::new_err(format!("invalid window date {s:?}")))?;
    Date::from_civil(year, month, day)
        .ok_or_else(|| PyValueError::new_err(format!("invalid window date {s:?}")))
}

/// cr-057beta §B / lib-surface §3: DataSync task config — `dataset` = a
/// registered dataset name (physical or composite; the row-plane verbs are
/// symbol-bound, checked at station time — no registry contact at
/// construction), `window` None = full coverage window, `mode` = closed
/// vocabulary ("full" | "incremental"). Construction-time fail-closed
/// validation (spec §3): empty dataset / illegal mode / malformed window
/// date / window start > end = ValueError (the FactorRunConfig precedent).
#[pyclass(name = "DataSyncConfig", from_py_object)]
#[derive(Clone)]
pub struct PyDataSyncConfig {
    pub dataset: String,
    pub window: Option<(String, String)>,
    pub mode: String,
}

#[pymethods]
impl PyDataSyncConfig {
    #[new]
    pub(crate) fn new(
        dataset: String,
        window: Option<(String, String)>,
        mode: String,
    ) -> PyResult<Self> {
        if dataset.trim().is_empty() {
            return Err(PyValueError::new_err("dataset must be non-empty"));
        }
        match mode.as_str() {
            "full" | "incremental" => {}
            other => {
                return Err(PyValueError::new_err(format!(
                    "mode must be \"full\" or \"incremental\" (got {other:?})"
                )));
            }
        }
        if let Some((start, end)) = &window {
            let start_date = sync_window_date(start)?;
            let end_date = sync_window_date(end)?;
            if start_date > end_date {
                return Err(PyValueError::new_err("window start must be <= end"));
            }
        }
        Ok(Self {
            dataset,
            window,
            mode,
        })
    }

    /// Station contract (cr-057beta §B): 4-tuple inputs
    /// [dataset, window start, window end, mode]; window None → two empty
    /// strings (full coverage, revalidated by the station).
    fn to_spec(&self) -> PyResult<PyTaskSpec> {
        let (start, end) = self.window.clone().unwrap_or_default();
        PyTaskSpec::new(
            "datasync-1".into(),
            "DataSync".into(),
            vec![self.dataset.clone(), start, end, self.mode.clone()],
            vec!["sync-output".into()],
            PyRetryPolicy {
                inner: RetryPolicy {
                    error_class: ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: alfars_core::time::Duration::from_micros(0),
                },
            },
            vec![],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "DataSyncConfig(dataset={:?}, mode={:?}, window={:?})",
            self.dataset, self.mode, self.window
        )
    }
}

/// cr-061: named PIT universe definition projection (README §1 · E0 A3).
/// Pure data handle — membership queries go through the lab verb
/// (`universe_members`), keeping the epoch guard at the single authority.
#[pyclass(name = "UniverseDefinition")]
pub struct PyUniverseDefinition {
    pub inner: UniverseDefinition,
}

#[pymethods]
impl PyUniverseDefinition {
    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }
    #[getter]
    fn base(&self) -> String {
        self.inner.base.clone()
    }
    #[getter]
    fn base_alias(&self) -> String {
        self.inner.base_alias.clone()
    }
    #[getter]
    fn excludes(&self) -> Vec<String> {
        self.inner.excludes.clone()
    }
    #[getter]
    fn axis_fingerprint(&self) -> String {
        self.inner.axis_fingerprint.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "UniverseDefinition(name={:?}, base={:?}, excludes={:?})",
            self.inner.name, self.inner.base, self.inner.excludes
        )
    }
}
