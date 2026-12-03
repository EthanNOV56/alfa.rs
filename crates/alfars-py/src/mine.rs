use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyType;

use alfars_lab::RetryPolicy;

use super::cluster_warehouse::PyFactorResearchProfile;
use super::factor_warehouse::parse_factor_research_range;
use super::lab::local_mine_err;
use super::tasks::{PyRetryPolicy, PyTaskSpec};

use super::conversions::*;

#[pyclass(name = "MineProviderSelection", from_py_object)]
#[derive(Clone)]
pub struct PyMineProviderSelection {
    pub(super) inner: alfars_lab::MineProviderSelection,
}

#[pymethods]
impl PyMineProviderSelection {
    #[new]
    fn new(config_path: std::path::PathBuf, profile_name: String) -> PyResult<Self> {
        let config_path = config_path
            .to_str()
            .ok_or_else(|| PyValueError::new_err("provider config path must be UTF-8"))?
            .to_string();
        Ok(Self {
            inner: alfars_lab::MineProviderSelection {
                config_path,
                profile_name,
            },
        })
    }

    #[getter]
    fn config_path(&self) -> String {
        self.inner.config_path.clone()
    }

    #[getter]
    fn profile_name(&self) -> String {
        self.inner.profile_name.clone()
    }
}

#[pyclass(name = "MineWorkflowDiscoveryRequest", from_py_object)]
#[derive(Clone)]
pub struct PyMineWorkflowDiscoveryRequest {
    pub(super) inner: alfars_lab::MineWorkflowDiscoveryRequest,
}

#[pymethods]
impl PyMineWorkflowDiscoveryRequest {
    #[new]
    #[pyo3(signature = (request, provider=None))]
    fn new(request: PyMineConfig, provider: Option<PyMineProviderSelection>) -> Self {
        Self {
            inner: alfars_lab::MineWorkflowDiscoveryRequest {
                request: request.inner,
                provider: provider.map(|value| value.inner),
            },
        }
    }

    #[getter]
    fn request(&self) -> PyMineConfig {
        PyMineConfig {
            inner: self.inner.request.clone(),
        }
    }

    #[getter]
    fn provider(&self) -> Option<PyMineProviderSelection> {
        self.inner
            .provider
            .clone()
            .map(|inner| PyMineProviderSelection { inner })
    }
}

#[pyclass(name = "MineWorkflowRequest", from_py_object)]
#[derive(Clone)]
pub struct PyMineWorkflowRequest {
    pub(super) inner: alfars_lab::MineWorkflowRequest,
}

#[pymethods]
impl PyMineWorkflowRequest {
    #[new]
    #[pyo3(signature = (profile, discovery_requests, *, seed, max_cache_bytes, max_task_allocation_bytes, max_directed_candidates))]
    fn new(
        profile: PyFactorResearchProfile,
        discovery_requests: Vec<PyMineWorkflowDiscoveryRequest>,
        seed: &Bound<'_, PyAny>,
        max_cache_bytes: &Bound<'_, PyAny>,
        max_task_allocation_bytes: &Bound<'_, PyAny>,
        max_directed_candidates: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let inner = alfars_lab::MineWorkflowRequest {
            profile: profile.inner,
            discovery_requests: discovery_requests
                .into_iter()
                .map(|value| value.inner)
                .collect(),
            seed: nonnegative_u64_arg("seed", seed)?,
            max_cache_bytes: nonnegative_u64_arg("max_cache_bytes", max_cache_bytes)?,
            max_task_allocation_bytes: positive_u64_arg(
                "max_task_allocation_bytes",
                max_task_allocation_bytes,
            )?,
            max_directed_candidates: positive_usize_arg(
                "max_directed_candidates",
                max_directed_candidates,
            )?,
        };
        inner.validate().map_err(local_mine_err)?;
        Ok(Self { inner })
    }

    #[classmethod]
    fn from_file(_cls: &Bound<'_, PyType>, path: std::path::PathBuf) -> PyResult<Self> {
        alfars_lab::MineWorkflowRequest::from_path(&path)
            .map(|inner| Self { inner })
            .map_err(local_mine_err)
    }

    #[getter]
    fn profile(&self) -> PyFactorResearchProfile {
        PyFactorResearchProfile {
            inner: self.inner.profile.clone(),
        }
    }

    #[getter]
    fn discovery_requests(&self) -> Vec<PyMineWorkflowDiscoveryRequest> {
        self.inner
            .discovery_requests
            .iter()
            .cloned()
            .map(|inner| PyMineWorkflowDiscoveryRequest { inner })
            .collect()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }

    #[getter]
    fn max_cache_bytes(&self) -> u64 {
        self.inner.max_cache_bytes
    }

    #[getter]
    fn max_task_allocation_bytes(&self) -> u64 {
        self.inner.max_task_allocation_bytes
    }

    #[getter]
    fn max_directed_candidates(&self) -> usize {
        self.inner.max_directed_candidates
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, &self.inner)
    }
}

#[pyclass(name = "MineWorkflowStatus", from_py_object)]
#[derive(Clone)]
pub struct PyMineWorkflowStatus {
    pub(super) inner: alfars_lab::MineWorkflowStatus,
}

#[pymethods]
impl PyMineWorkflowStatus {
    #[getter]
    fn workflow_id(&self) -> String {
        self.inner.workflow_id.as_str().to_string()
    }

    #[getter]
    fn stage(&self) -> String {
        format!("{:?}", self.inner.stage)
    }

    #[getter]
    fn completed_discovery_requests(&self) -> usize {
        self.inner.completed_discovery_requests
    }

    #[getter]
    fn total_discovery_requests(&self) -> usize {
        self.inner.total_discovery_requests
    }

    #[getter]
    fn recommendation_count(&self) -> usize {
        self.inner.recommendation_count
    }

    #[getter]
    fn directed_candidate_count(&self) -> usize {
        self.inner.directed_candidate_count
    }

    #[getter]
    fn provider_requests_used(&self) -> u64 {
        self.inner.provider_requests_used
    }

    #[getter]
    fn publication_id(&self) -> Option<String> {
        self.inner.publication_id.clone()
    }

    #[getter]
    fn incomplete(&self) -> bool {
        self.inner.incomplete
    }

    #[getter]
    fn failure(&self) -> Option<String> {
        self.inner.failure.clone()
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, &self.inner)
    }
}

#[pyclass(name = "MineWorkflowPreflight", from_py_object)]
#[derive(Clone)]
pub struct PyMineWorkflowPreflight {
    pub(super) inner: alfars_lab::MineWorkflowPreflight,
}

#[pymethods]
impl PyMineWorkflowPreflight {
    #[getter]
    fn planned_peak_bytes(&self) -> u64 {
        self.inner.planned_peak_bytes
    }

    #[getter]
    fn max_task_allocation_bytes(&self) -> u64 {
        self.inner.max_task_allocation_bytes
    }

    #[getter]
    fn request_count(&self) -> usize {
        self.inner.request_count
    }

    #[getter]
    fn maximum_provider_requests(&self) -> u64 {
        self.inner.maximum_provider_requests
    }

    #[getter]
    fn maximum_directed_candidates(&self) -> usize {
        self.inner.maximum_directed_candidates
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, &self.inner)
    }
}

#[pyclass(name = "MineConfig", from_py_object)]
#[derive(Clone)]
pub struct PyMineConfig {
    pub inner: alfars_mine::MineRunRequest,
}

type PyMineWindow = ((String, String), (String, String), Option<(String, String)>);

#[pymethods]
impl PyMineConfig {
    #[new]
    #[pyo3(signature = (objective, universe, operators, fields, window, budget, max_task_allocation_bytes, source, external=None))]
    // The argument list is the frozen Python constructor and remains explicit.
    #[allow(clippy::too_many_arguments)]
    fn new(
        objective: String,
        universe: Vec<u64>,
        operators: Vec<String>,
        fields: Vec<String>,
        window: PyMineWindow,
        budget: u64,
        max_task_allocation_bytes: u64,
        source: &str,
        external: Option<String>,
    ) -> PyResult<Self> {
        let source = match (source, external) {
            ("gp", None) => alfars_mine::MineRunSourceDecl::Gp,
            ("gp", Some(_)) => {
                return Err(PyValueError::new_err("source='gp' requires external=None"));
            }
            ("external_model", Some(json)) => {
                let declaration: alfars_mine::MineExternalModelDecl = serde_json::from_str(&json)
                    .map_err(|error| {
                    PyValueError::new_err(format!("external model declaration is invalid: {error}"))
                })?;
                alfars_mine::MineRunSourceDecl::ExternalModel(declaration)
            }
            ("external_model", None) => {
                return Err(PyValueError::new_err(
                    "source='external_model' requires external JSON",
                ));
            }
            (other, _) => {
                return Err(PyValueError::new_err(format!(
                    "unknown Mine source {other:?}; expected 'gp' or 'external_model'"
                )));
            }
        };
        let inner = alfars_mine::MineRunRequest {
            objective,
            universe,
            operators,
            fields,
            train: parse_factor_research_range(&window.0)?,
            validation: parse_factor_research_range(&window.1)?,
            test: window
                .2
                .as_ref()
                .map(parse_factor_research_range)
                .transpose()?,
            budget,
            max_task_allocation_bytes,
            source,
        };
        inner.validate().map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }
    fn to_spec(&self) -> PyResult<PyTaskSpec> {
        let request_fingerprint = self
            .inner
            .deterministic_fingerprint()
            .map_err(PyValueError::new_err)?;
        let inputs = String::from_utf8(
            self.inner
                .encode_canonical()
                .map_err(PyValueError::new_err)?,
        )
        .map_err(|error| PyValueError::new_err(format!("Mine request is not UTF-8: {error}")))?;
        PyTaskSpec::new(
            format!("mine-{request_fingerprint}"),
            "MineRun".into(),
            vec![inputs],
            vec![request_fingerprint],
            PyRetryPolicy {
                inner: RetryPolicy {
                    error_class: alfars_lab::ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: alfars_core::temporal::Duration::from_micros(0),
                },
            },
            vec![],
        )
    }
}

#[pyclass(name = "MineRecommendations", from_py_object)]
#[derive(Clone)]
pub struct PyMineRecommendations {
    pub inner: alfars_mine::MineRunRecord,
}

#[pymethods]
impl PyMineRecommendations {
    #[getter]
    fn recommended(&self) -> Vec<String> {
        self.inner
            .recommendations
            .iter()
            .map(|(expr, _score)| expr.clone())
            .collect()
    }
    #[getter]
    fn scores(&self) -> Vec<f64> {
        self.inner
            .recommendations
            .iter()
            .map(|(_expression, score)| *score)
            .collect()
    }
    #[getter]
    fn confidence(&self) -> String {
        match self.inner.recommendations.len() {
            0 => "none",
            1..=4 => "medium",
            _ => "high",
        }
        .to_string()
    }
    #[getter]
    fn request_fingerprint(&self) -> String {
        self.inner.request_fingerprint.clone()
    }
    #[getter]
    fn execution_fingerprint(&self) -> String {
        self.inner.execution_fingerprint.clone()
    }
    #[getter]
    fn input_fingerprint(&self) -> String {
        self.inner.input_fingerprint.clone()
    }
    #[getter]
    fn deterministic_fingerprint(&self) -> String {
        self.inner.deterministic_fingerprint.clone()
    }
    #[getter]
    fn valid(&self) -> bool {
        !self.inner.recommendations.is_empty()
    }
}
