use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

// ---------------------------------------------------------------------------
// Clean DataSource & DataEnv declarative environment descriptors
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
