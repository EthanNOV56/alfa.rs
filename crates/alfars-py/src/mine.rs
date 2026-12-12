use std::collections::{BTreeMap, BTreeSet, HashSet};

use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyString, PyTuple, PyType};

use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::{DataVersion, DatasetHandle, FieldName, InstrumentId, SchemaVersion};
use alfars_core::time::{Date, DateRange, Timestamp, TradingDate};
use alfars_data::{ColumnSlice, Panel, PanelCore, PanelPriceBasis};
use alfars_expr::{OperatorRegistry, ast::split_field, parse_checked_expression};
use alfars_lab::legacy::local_mine_legacy::{
    MineProviderSelection, MineWorkflowDiscoveryRequest, MineWorkflowPreflight,
    MineWorkflowRequest, MineWorkflowStatus,
};
use alfars_lab::legacy::task_graph::{ErrorClass, RetryPolicy};

use super::AlfarsError;
use super::cluster_warehouse::PyFactorResearchProfile;
use super::conversions::*;
use super::factor_warehouse::{format_factor_research_range, parse_factor_research_range};
use super::lab::local_mine_err;
use super::tasks::{PyRetryPolicy, PyTaskSpec};

fn confidence_tier(count: usize) -> &'static str {
    match count {
        0 => "none",
        1..=4 => "medium",
        _ => "high",
    }
}

fn rejection_reason_str(reason: alfars_mine::MineExternalCandidateRejection) -> &'static str {
    match reason {
        alfars_mine::MineExternalCandidateRejection::ParseError => "parse_error",
        alfars_mine::MineExternalCandidateRejection::OperatorNotAllowed => "operator_not_allowed",
        alfars_mine::MineExternalCandidateRejection::FieldNotAllowed => "field_not_allowed",
        alfars_mine::MineExternalCandidateRejection::ComplexityLimitExceeded => {
            "complexity_limit_exceeded"
        }
        alfars_mine::MineExternalCandidateRejection::CanonicalizationError => {
            "canonicalization_error"
        }
    }
}

fn extract_str_sequence(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<String>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a sequence of strings, not str or bytes"
        )));
    }
    let iter = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a sequence of strings")))?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        let text = elem
            .cast::<PyString>()
            .map_err(|_| PyTypeError::new_err(format!("{name} elements must be str")))?
            .to_str()?
            .to_string();
        out.push(text);
    }
    Ok(out)
}

fn extract_unique_nonempty_strings(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<String>> {
    let values = extract_str_sequence(obj, name)?;
    if values.is_empty() {
        return Err(PyValueError::new_err(format!("{name} must be non-empty")));
    }
    let mut seen = HashSet::with_capacity(values.len());
    for value in &values {
        if value.trim().is_empty() {
            return Err(PyValueError::new_err(format!(
                "{name} entries must be non-empty strings"
            )));
        }
        if !seen.insert(value.as_str()) {
            return Err(PyValueError::new_err(format!(
                "{name} contains duplicate entry {value:?}"
            )));
        }
    }
    Ok(values)
}

fn extract_u64_sequence(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u64>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a sequence of integers, not str or bytes"
        )));
    }
    let iter = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a sequence of integers")))?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        out.push(nonnegative_u64_arg(name, &elem)?);
    }
    Ok(out)
}

fn extract_2d_f64_matrix(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(Vec<Vec<f64>>, usize, usize)> {
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyBool>()
    {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 2D sequence of finite floats or NaN"
        )));
    }
    let outer = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} must be a 2D sequence of finite floats or NaN"
        ))
    })?;
    let mut rows = Vec::new();
    let mut expected_cols: Option<usize> = None;
    for (row_idx, row_item) in outer.enumerate() {
        let row_obj = row_item?;
        if row_obj.is_instance_of::<PyString>()
            || row_obj.is_instance_of::<PyBytes>()
            || row_obj.is_instance_of::<PyBool>()
        {
            return Err(PyTypeError::new_err(format!(
                "{name}[{row_idx}] must be a sequence of finite floats or NaN"
            )));
        }
        let inner = row_obj.try_iter().map_err(|_| {
            PyTypeError::new_err(format!(
                "{name}[{row_idx}] must be a sequence of finite floats or NaN"
            ))
        })?;
        let mut row = Vec::new();
        for (col_idx, cell_item) in inner.enumerate() {
            let cell = cell_item?;
            if cell.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "{name}[{row_idx}][{col_idx}] must be numeric, not bool"
                )));
            }
            let val: f64 = cell.extract().map_err(|_| {
                PyValueError::new_err(format!(
                    "{name}[{row_idx}][{col_idx}] must be a float or int"
                ))
            })?;
            if val.is_infinite() {
                return Err(PyValueError::new_err(format!(
                    "{name}[{row_idx}][{col_idx}] must not be infinite"
                )));
            }
            row.push(val);
        }
        if let Some(cols) = expected_cols {
            if row.len() != cols {
                return Err(PyValueError::new_err(format!(
                    "{name} row {row_idx} has length {}, expected {cols}",
                    row.len()
                )));
            }
        } else {
            expected_cols = Some(row.len());
        }
        rows.push(row);
    }
    let n_rows = rows.len();
    let n_cols = expected_cols.unwrap_or(0);
    if n_rows < 2 || n_cols < 2 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (T >= 2, N >= 2), got ({n_rows}, {n_cols})"
        )));
    }
    Ok((rows, n_rows, n_cols))
}

type ExtractedFieldMatrices = (BTreeMap<String, Vec<Vec<f64>>>, usize, usize);

fn extract_fields_mapping(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<ExtractedFieldMatrices> {
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyBool>()
        || !obj.hasattr("keys")?
        || !obj.hasattr("__getitem__")?
    {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a mapping of field name to 2D numeric matrix"
        )));
    }
    let keys_iter = obj.call_method0("keys")?;
    let mut fields = BTreeMap::new();
    let mut expected_shape: Option<(usize, usize)> = None;
    for key_item in keys_iter.try_iter()? {
        let key_obj = key_item?;
        let key = key_obj
            .cast::<PyString>()
            .map_err(|_| PyTypeError::new_err(format!("{name} keys must be str")))?
            .to_str()?
            .to_string();
        if key.trim().is_empty() {
            return Err(PyValueError::new_err(format!(
                "{name} field names must be non-empty strings"
            )));
        }
        let matrix_obj = obj.get_item(&key_obj)?;
        let (matrix, n_rows, n_cols) =
            extract_2d_f64_matrix(&matrix_obj, &format!("{name}[{key:?}]"))?;
        if let Some((exp_r, exp_c)) = expected_shape {
            if (n_rows, n_cols) != (exp_r, exp_c) {
                return Err(PyValueError::new_err(format!(
                    "{name}[{key:?}] shape ({n_rows}, {n_cols}) does not match expected ({exp_r}, {exp_c})"
                )));
            }
        } else {
            expected_shape = Some((n_rows, n_cols));
        }
        fields.insert(key, matrix);
    }
    let Some((n_rows, n_cols)) = expected_shape else {
        return Err(PyValueError::new_err(format!("{name} must be non-empty")));
    };
    Ok((fields, n_rows, n_cols))
}

fn build_synthetic_phase(
    start_day: u32,
    fields: &BTreeMap<String, Vec<Vec<f64>>>,
    returns: &[Vec<f64>],
    n_rows: usize,
    n_cols: usize,
    phase_tag: &str,
) -> PyResult<(Panel, Vec<ColumnSlice>)> {
    let end_day = u32::try_from(n_rows)
        .ok()
        .and_then(|rows_u32| rows_u32.checked_sub(1))
        .and_then(|span| start_day.checked_add(span))
        .ok_or_else(|| PyValueError::new_err("synthetic date axis overflow"))?;
    let dates: Vec<TradingDate> = (start_day..=end_day)
        .map(|day| TradingDate::from_days(u64::from(day)))
        .collect();
    let instruments: Vec<InstrumentId> = (1..=n_cols)
        .map(|id| InstrumentId::new(id as u64))
        .collect();
    let channel_count = fields.len();
    let total_cells = channel_count
        .checked_mul(n_rows)
        .and_then(|v| v.checked_mul(n_cols))
        .ok_or_else(|| PyMemoryError::new_err("panel shape overflow"))?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(total_cells)
        .map_err(|_| PyMemoryError::new_err("unable to allocate panel value buffer"))?;
    let mut missing = Vec::new();
    missing
        .try_reserve_exact(total_cells)
        .map_err(|_| PyMemoryError::new_err("unable to allocate panel missing buffer"))?;

    for matrix in fields.values() {
        for row in matrix {
            for &cell in row {
                if cell.is_nan() {
                    values.push(f64::NAN);
                    missing.push(Some(MissingReason::Missing));
                } else {
                    values.push(cell);
                    missing.push(None);
                }
            }
        }
    }

    let core = PanelCore::try_new(channel_count, dates.clone(), instruments, values, missing)
        .map_err(|err| PyValueError::new_err(format!("invalid {phase_tag} panel: {err}")))?;
    let field_names: Vec<FieldName> = fields.keys().map(FieldName::new).collect();
    let panel =
        Panel::try_new_ephemeral(core, field_names, "CN", PanelPriceBasis::Raw).map_err(|err| {
            AlfarsError::new_err(format!("failed to construct {phase_tag} panel: {err}"))
        })?;

    let window = DateRange::new(Date::from_days(start_day), Date::from_days(end_day))
        .ok_or_else(|| PyValueError::new_err("invalid synthetic phase date window"))?;
    let mut return_slices = Vec::with_capacity(n_cols);
    for col in 0..n_cols {
        let mut ret_col = Vec::with_capacity(n_rows);
        let mut miss_col = Vec::with_capacity(n_rows);
        for row in returns {
            let v = row[col];
            if v.is_nan() {
                ret_col.push(f64::NAN);
                miss_col.push(Some(MissingReason::Missing));
            } else {
                ret_col.push(v);
                miss_col.push(None);
            }
        }
        return_slices.push(ColumnSlice {
            dataset: DatasetHandle::new(1),
            window,
            rows: dates.clone(),
            columns: vec![(FieldName::new("return"), ret_col)],
            missing: vec![(FieldName::new("return"), miss_col)],
            marks: vec![],
            version: DataVersion {
                dataset: DatasetHandle::new(1),
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: format!("py-gp-mine-{phase_tag}-ret-{col}"),
                created_at: Timestamp::from_micros(0),
                supersedes: None,
            },
        });
    }
    Ok((panel, return_slices))
}

fn map_mine_error(err: alfars_mine::MineError) -> PyErr {
    match err {
        alfars_mine::MineError::BudgetExceeded => PyMemoryError::new_err(err.to_string()),
        alfars_mine::MineError::CheckpointInvalid
        | alfars_mine::MineError::DistributedContractViolation
        | alfars_mine::MineError::Internal => AlfarsError::new_err(err.to_string()),
    }
}

/// Selector binding a TOML provider configuration file path to a named v2 provider profile.
#[pyclass(name = "MineProviderSelection", from_py_object)]
#[derive(Clone)]
pub struct PyMineProviderSelection {
    pub(super) inner: MineProviderSelection,
}

#[pymethods]
impl PyMineProviderSelection {
    #[new]
    fn new(config_path: std::path::PathBuf, profile_name: String) -> PyResult<Self> {
        let expanded = expand_tilde(config_path);
        let config_path = expanded
            .to_str()
            .ok_or_else(|| PyValueError::new_err("provider config path must be UTF-8"))?
            .to_string();
        if config_path.trim().is_empty() {
            return Err(PyValueError::new_err(
                "provider config_path must be non-empty",
            ));
        }
        if profile_name.trim().is_empty() {
            return Err(PyValueError::new_err(
                "provider profile_name must be non-empty",
            ));
        }
        Ok(Self {
            inner: MineProviderSelection {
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

    fn __repr__(&self) -> String {
        format!(
            "MineProviderSelection(config_path={:?}, profile_name={:?})",
            self.inner.config_path, self.inner.profile_name,
        )
    }
}

/// Single mining discovery request bundled with an optional named external LLM provider selector.
#[pyclass(name = "MineWorkflowDiscoveryRequest", from_py_object)]
#[derive(Clone)]
pub struct PyMineWorkflowDiscoveryRequest {
    pub(super) inner: MineWorkflowDiscoveryRequest,
}

#[pymethods]
impl PyMineWorkflowDiscoveryRequest {
    #[new]
    #[pyo3(signature = (request, provider=None))]
    fn new(request: PyMineConfig, provider: Option<PyMineProviderSelection>) -> Self {
        Self {
            inner: MineWorkflowDiscoveryRequest {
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

    fn __repr__(&self) -> String {
        let source = match &self.inner.request.source {
            alfars_mine::MineRunSourceDecl::Gp => "gp",
            alfars_mine::MineRunSourceDecl::ExternalModel(_) => "external_model",
        };
        let provider = self
            .inner
            .provider
            .as_ref()
            .map(|value| value.profile_name.as_str());
        format!(
            "MineWorkflowDiscoveryRequest(objective={:?}, source={:?}, budget={}, provider={:?})",
            self.inner.request.objective, source, self.inner.request.budget, provider,
        )
    }
}

/// Validated end-to-end local factor mining workflow request specification.
#[pyclass(name = "MineWorkflowRequest", from_py_object)]
#[derive(Clone)]
pub struct PyMineWorkflowRequest {
    pub(super) inner: MineWorkflowRequest,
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
        let inner = MineWorkflowRequest {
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
        let expanded = expand_tilde(path);
        MineWorkflowRequest::from_path(&expanded)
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

    fn __repr__(&self) -> String {
        format!(
            "MineWorkflowRequest(discovery_requests={}, seed={}, max_cache_bytes={}, max_task_allocation_bytes={}, max_directed_candidates={})",
            self.inner.discovery_requests.len(),
            self.inner.seed,
            self.inner.max_cache_bytes,
            self.inner.max_task_allocation_bytes,
            self.inner.max_directed_candidates,
        )
    }
}

/// Durable stage and progress snapshot for a local factor mining workflow.
#[pyclass(name = "MineWorkflowStatus", from_py_object)]
#[derive(Clone)]
pub struct PyMineWorkflowStatus {
    pub(super) inner: MineWorkflowStatus,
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

    fn __repr__(&self) -> String {
        format!(
            "MineWorkflowStatus(workflow_id={:?}, stage={:?}, completed={}/{}, recommendations={}, incomplete={})",
            self.inner.workflow_id.as_str(),
            format!("{:?}", self.inner.stage),
            self.inner.completed_discovery_requests,
            self.inner.total_discovery_requests,
            self.inner.recommendation_count,
            self.inner.incomplete,
        )
    }
}

/// Conservative memory and request-count preflight summary for a local mining workflow.
#[pyclass(name = "MineWorkflowPreflight", from_py_object)]
#[derive(Clone)]
pub struct PyMineWorkflowPreflight {
    pub(super) inner: MineWorkflowPreflight,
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

    fn __repr__(&self) -> String {
        format!(
            "MineWorkflowPreflight(planned_peak_bytes={}, max_task_allocation_bytes={}, request_count={}, maximum_provider_requests={}, maximum_directed_candidates={})",
            self.inner.planned_peak_bytes,
            self.inner.max_task_allocation_bytes,
            self.inner.request_count,
            self.inner.maximum_provider_requests,
            self.inner.maximum_directed_candidates,
        )
    }
}

/// Canonical expression-mining run request (`MineRunRequest`) for GP or external model search.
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
    #[allow(
        clippy::too_many_arguments,
        reason = "Preserves frozen Python MineConfig constructor signature"
    )]
    fn new(
        objective: String,
        universe: &Bound<'_, PyAny>,
        operators: &Bound<'_, PyAny>,
        fields: &Bound<'_, PyAny>,
        window: PyMineWindow,
        budget: &Bound<'_, PyAny>,
        max_task_allocation_bytes: &Bound<'_, PyAny>,
        source: &str,
        external: Option<String>,
    ) -> PyResult<Self> {
        let universe = extract_u64_sequence(universe, "universe")?;
        let operators = extract_str_sequence(operators, "operators")?;
        let fields = extract_str_sequence(fields, "fields")?;
        let budget = positive_u64_arg("budget", budget)?;
        let max_task_allocation_bytes =
            positive_u64_arg("max_task_allocation_bytes", max_task_allocation_bytes)?;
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

    #[getter]
    fn objective(&self) -> String {
        self.inner.objective.clone()
    }

    #[getter]
    fn universe(&self) -> Vec<u64> {
        self.inner.universe.clone()
    }

    #[getter]
    fn operators(&self) -> Vec<String> {
        self.inner.operators.clone()
    }

    #[getter]
    fn fields(&self) -> Vec<String> {
        self.inner.fields.clone()
    }

    #[getter]
    fn window(&self) -> PyMineWindow {
        (
            format_factor_research_range(self.inner.train),
            format_factor_research_range(self.inner.validation),
            self.inner.test.map(format_factor_research_range),
        )
    }

    #[getter]
    fn budget(&self) -> u64 {
        self.inner.budget
    }

    #[getter]
    fn max_task_allocation_bytes(&self) -> u64 {
        self.inner.max_task_allocation_bytes
    }

    #[getter]
    fn source(&self) -> &'static str {
        match &self.inner.source {
            alfars_mine::MineRunSourceDecl::Gp => "gp",
            alfars_mine::MineRunSourceDecl::ExternalModel(_) => "external_model",
        }
    }

    #[getter]
    fn external(&self) -> PyResult<Option<String>> {
        match &self.inner.source {
            alfars_mine::MineRunSourceDecl::Gp => Ok(None),
            alfars_mine::MineRunSourceDecl::ExternalModel(decl) => {
                serde_json::to_string(decl).map(Some).map_err(|error| {
                    AlfarsError::new_err(format!("failed to serialize external model: {error}"))
                })
            }
        }
    }

    #[getter]
    fn deterministic_fingerprint(&self) -> PyResult<String> {
        self.inner
            .deterministic_fingerprint()
            .map_err(PyValueError::new_err)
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
            "MineConfig(objective={:?}, universe_len={}, operators={}, fields={}, budget={}, max_task_allocation_bytes={}, source={:?})",
            self.inner.objective,
            self.inner.universe.len(),
            self.inner.operators.len(),
            self.inner.fields.len(),
            self.inner.budget,
            self.inner.max_task_allocation_bytes,
            self.source(),
        )
    }
}

/// Sealed validation-ranked expression recommendations produced by a mining run.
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
        confidence_tier(self.inner.recommendations.len()).to_string()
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

    fn __repr__(&self) -> String {
        format!(
            "MineRecommendations(count={}, confidence={:?}, valid={}, deterministic_fingerprint={:?})",
            self.inner.recommendations.len(),
            confidence_tier(self.inner.recommendations.len()),
            !self.inner.recommendations.is_empty(),
            self.inner.deterministic_fingerprint,
        )
    }
}

/// Validate a candidate expression string against closed mining operators, fields, and depth bound.
///
/// Calls ``alfars_mine::classify_candidate`` and ``alfars_mine::validate_checked_grammar`` over
/// ``OperatorRegistry::platform()``, returning admission status, canonical expression, rejection
/// reason, and structural AST telemetry (``node_count``, ``depth``, ``operators_used``, ``fields_used``).
#[pyfunction]
#[pyo3(signature = (expression, operators, fields, *, max_depth=OptArg::Unset))]
pub fn validate_mine_grammar<'py>(
    py: Python<'py>,
    expression: &str,
    operators: &Bound<'py, PyAny>,
    fields: &Bound<'py, PyAny>,
    max_depth: OptArg<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let operators_vec = extract_unique_nonempty_strings(operators, "operators")?;
    let fields_vec = extract_unique_nonempty_strings(fields, "fields")?;
    let max_depth_usize = match max_depth {
        OptArg::Unset => alfars_mine::MAX_MINE_EXPR_DEPTH,
        OptArg::Set(value) => positive_usize_arg("max_depth", value.bind(py))?,
    };
    let registry = OperatorRegistry::platform();
    if let Some(unknown) = operators_vec
        .iter()
        .find(|op| registry.resolve(op).is_none())
    {
        return Err(PyValueError::new_err(format!(
            "unknown Expr operator {unknown:?}"
        )));
    }

    let disposition = alfars_mine::classify_candidate(
        expression,
        &operators_vec,
        &fields_vec,
        max_depth_usize,
        &registry,
    );

    let out = PyDict::new(py);
    match disposition {
        alfars_mine::MineExternalCandidateDisposition::Accepted {
            canonical_expression,
        } => {
            let tree = parse_checked_expression(expression, &registry).map_err(|err| {
                AlfarsError::new_err(format!("admitted expression failed re-parse: {err:?}"))
            })?;
            alfars_mine::validate_checked_grammar(
                &tree,
                &operators_vec,
                &fields_vec,
                Some(max_depth_usize),
            )
            .map_err(|reason| {
                AlfarsError::new_err(format!(
                    "admitted expression failed grammar consistency check: {reason:?}"
                ))
            })?;
            let operators_used: Vec<String> = tree
                .operator_construction_closure()
                .iter()
                .map(|op| op.operator().0.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let fields_used: Vec<String> = tree
                .referenced_fields()
                .iter()
                .map(|field| split_field(field.as_str()).1.to_string())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            out.set_item("admitted", true)?;
            out.set_item("canonical_expression", canonical_expression)?;
            out.set_item("rejection_reason", py.None())?;
            out.set_item("node_count", tree.structural().unique_nodes())?;
            out.set_item("depth", tree.structural().maximum_depth())?;
            out.set_item("operators_used", PyList::new(py, operators_used)?)?;
            out.set_item("fields_used", PyList::new(py, fields_used)?)?;
        }
        alfars_mine::MineExternalCandidateDisposition::Rejected { reason } => {
            out.set_item("admitted", false)?;
            out.set_item("canonical_expression", py.None())?;
            out.set_item("rejection_reason", rejection_reason_str(reason))?;
            out.set_item("node_count", py.None())?;
            out.set_item("depth", py.None())?;
            out.set_item("operators_used", PyList::empty(py))?;
            out.set_item("fields_used", PyList::empty(py))?;
        }
    }
    Ok(out)
}

/// Compute the checked conservative peak-byte allocation preflight and canonical fingerprint for a ``MineConfig``.
///
/// Validates operator vocabulary via ``MineRunRequest::validate_operators``, evaluates
/// ``alfars_mine::mine_task_allocation_plan``, and returns planned peak bytes, headroom,
/// canonical SHA-256 request fingerprint, and GP population/generation limits when ``source == 'gp'``.
#[pyfunction]
#[pyo3(signature = (config, *, external_body_bytes=None))]
pub fn plan_mine_allocation<'py>(
    py: Python<'py>,
    config: PyRef<'py, PyMineConfig>,
    external_body_bytes: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ext_bytes = match external_body_bytes {
        None => None,
        Some(value) if value.is_none() => None,
        Some(value) => {
            let raw = nonnegative_u64_arg("external_body_bytes", value)?;
            let as_usize = usize::try_from(raw).map_err(|_| {
                PyMemoryError::new_err(
                    "external_body_bytes cannot fit the platform allocation width",
                )
            })?;
            Some(as_usize)
        }
    };
    config.inner.validate().map_err(PyValueError::new_err)?;
    config
        .inner
        .validate_operators()
        .map_err(PyValueError::new_err)?;
    let plan = alfars_mine::mine_task_allocation_plan(&config.inner, ext_bytes).map_err(|err| {
        if err.contains("planned bytes") || err.contains("overflow") {
            PyMemoryError::new_err(err)
        } else {
            PyValueError::new_err(err)
        }
    })?;
    let request_fingerprint = config
        .inner
        .deterministic_fingerprint()
        .map_err(PyValueError::new_err)?;
    let (source_label, gp_population_size, gp_max_generations) = match &config.inner.source {
        alfars_mine::MineRunSourceDecl::Gp => {
            let decl = alfars_mine::gp_execution_decl(&config.inner, 0).map_err(map_mine_error)?;
            ("gp", Some(decl.population_size), Some(decl.max_generations))
        }
        alfars_mine::MineRunSourceDecl::ExternalModel(_) => ("external_model", None, None),
    };
    let headroom_bytes = config
        .inner
        .max_task_allocation_bytes
        .saturating_sub(plan.planned_peak_bytes);

    let out = PyDict::new(py);
    out.set_item("planned_peak_bytes", plan.planned_peak_bytes)?;
    out.set_item(
        "max_task_allocation_bytes",
        config.inner.max_task_allocation_bytes,
    )?;
    out.set_item("headroom_bytes", headroom_bytes)?;
    out.set_item("budget", config.inner.budget)?;
    out.set_item("source", source_label)?;
    out.set_item("request_fingerprint", request_fingerprint)?;
    out.set_item("gp_population_size", gp_population_size)?;
    out.set_item("gp_max_generations", gp_max_generations)?;
    Ok(out)
}

/// Run deterministic in-memory GP expression mining over caller-supplied train/validation panels.
///
/// Constructs clean core L1 ``Panel`` and ``ColumnSlice`` buffers with zero disk I/O or legacy
/// dependencies, executes ``PanelFitnessEvaluator`` + ``alfars_mine::run_gp_search`` +
/// ``alfars_mine::resolve_recommended_expressions``, and returns the GP declaration, scored
/// candidates with equivalence clustering, ranked recommendations, confidence tier, derived GP
/// seed, and validation cache telemetry.
#[pyfunction]
#[pyo3(signature = (
    train_fields,
    train_returns,
    validation_fields,
    validation_returns,
    operators,
    *,
    budget=OptArg::Unset,
    seed=OptArg::Unset,
    max_cache_bytes=OptArg::Unset,
    max_task_allocation_bytes=OptArg::Unset,
    task_id="py-gp-mine",
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Matches ADR-019 Stage 3 stateless core GP mining entrypoint signature"
)]
pub fn run_gp_mine<'py>(
    py: Python<'py>,
    train_fields: &Bound<'py, PyAny>,
    train_returns: &Bound<'py, PyAny>,
    validation_fields: &Bound<'py, PyAny>,
    validation_returns: &Bound<'py, PyAny>,
    operators: &Bound<'py, PyAny>,
    budget: OptArg<Py<PyAny>>,
    seed: OptArg<Py<PyAny>>,
    max_cache_bytes: OptArg<Py<PyAny>>,
    max_task_allocation_bytes: OptArg<Py<PyAny>>,
    task_id: &str,
) -> PyResult<Bound<'py, PyDict>> {
    if task_id.trim().is_empty() {
        return Err(PyValueError::new_err("task_id must be non-empty"));
    }
    let operators_vec = extract_unique_nonempty_strings(operators, "operators")?;
    let budget_u64 = match budget {
        OptArg::Unset => 20,
        OptArg::Set(value) => positive_u64_arg("budget", value.bind(py))?,
    };
    let seed_u64 = match seed {
        OptArg::Unset => 1,
        OptArg::Set(value) => nonnegative_u64_arg("seed", value.bind(py))?,
    };
    let cache_bytes_u64 = match max_cache_bytes {
        OptArg::Unset => 0,
        OptArg::Set(value) => nonnegative_u64_arg("max_cache_bytes", value.bind(py))?,
    };
    let max_alloc_u64 = match max_task_allocation_bytes {
        OptArg::Unset => 67_108_864,
        OptArg::Set(value) => positive_u64_arg("max_task_allocation_bytes", value.bind(py))?,
    };

    let (train_map, t_train, n_train) = extract_fields_mapping(train_fields, "train_fields")?;
    let (train_ret, rt_rows, rt_cols) = extract_2d_f64_matrix(train_returns, "train_returns")?;
    if (rt_rows, rt_cols) != (t_train, n_train) {
        return Err(PyValueError::new_err(format!(
            "train_returns shape ({rt_rows}, {rt_cols}) does not match train_fields shape ({t_train}, {n_train})"
        )));
    }

    let (val_map, t_val, n_val) = extract_fields_mapping(validation_fields, "validation_fields")?;
    let (val_ret, rv_rows, rv_cols) =
        extract_2d_f64_matrix(validation_returns, "validation_returns")?;
    if (rv_rows, rv_cols) != (t_val, n_val) {
        return Err(PyValueError::new_err(format!(
            "validation_returns shape ({rv_rows}, {rv_cols}) does not match validation_fields shape ({t_val}, {n_val})"
        )));
    }
    if n_train != n_val {
        return Err(PyValueError::new_err(format!(
            "train instrument count ({n_train}) must match validation instrument count ({n_val})"
        )));
    }
    let train_keys: Vec<&String> = train_map.keys().collect();
    let val_keys: Vec<&String> = val_map.keys().collect();
    if train_keys != val_keys {
        return Err(PyValueError::new_err(
            "train_fields and validation_fields must expose identical field key sets",
        ));
    }

    let t_train_u32 = u32::try_from(t_train)
        .map_err(|_| PyValueError::new_err("train_fields row count exceeds date range"))?;
    let t_val_u32 = u32::try_from(t_val)
        .map_err(|_| PyValueError::new_err("validation_fields row count exceeds date range"))?;
    let val_start_day = t_train_u32
        .checked_add(1)
        .ok_or_else(|| PyValueError::new_err("synthetic date axis overflow"))?;
    let val_end_day = t_train_u32
        .checked_add(t_val_u32)
        .ok_or_else(|| PyValueError::new_err("synthetic date axis overflow"))?;

    let train_range = DateRange::new(Date::from_days(1), Date::from_days(t_train_u32))
        .ok_or_else(|| PyValueError::new_err("invalid synthetic train date range"))?;
    let val_range = DateRange::new(Date::from_days(val_start_day), Date::from_days(val_end_day))
        .ok_or_else(|| PyValueError::new_err("invalid synthetic validation date range"))?;

    let request = alfars_mine::MineRunRequest {
        objective: "rank_ic".to_string(),
        universe: (1..=n_train as u64).collect(),
        operators: operators_vec,
        fields: train_map.keys().cloned().collect(),
        train: train_range,
        validation: val_range,
        test: None,
        budget: budget_u64,
        max_task_allocation_bytes: max_alloc_u64,
        source: alfars_mine::MineRunSourceDecl::Gp,
    };
    request.validate().map_err(PyValueError::new_err)?;
    request
        .validate_operators()
        .map_err(PyValueError::new_err)?;
    let request_fingerprint = request
        .deterministic_fingerprint()
        .map_err(PyValueError::new_err)?;
    let derived_seed = alfars_mine::derive_gp_seed(
        &request_fingerprint,
        "py-gp-mine-train",
        "py-gp-mine-validation",
        0,
        0,
    )
    .map_err(map_mine_error)?;

    let (train_panel, train_ret_slices) =
        build_synthetic_phase(1, &train_map, &train_ret, t_train, n_train, "train")?;
    let (val_panel, val_ret_slices) = build_synthetic_phase(
        val_start_day,
        &val_map,
        &val_ret,
        t_val,
        n_val,
        "validation",
    )?;

    let train_version = DataVersion {
        dataset: DatasetHandle::new(1),
        schema: SchemaVersion { major: 1, minor: 0 },
        fingerprint: "py-gp-mine-train".to_string(),
        created_at: Timestamp::from_micros(0),
        supersedes: None,
    };
    let val_version = DataVersion {
        dataset: DatasetHandle::new(1),
        schema: SchemaVersion { major: 1, minor: 0 },
        fingerprint: "py-gp-mine-validation".to_string(),
        created_at: Timestamp::from_micros(0),
        supersedes: None,
    };

    let train_eval =
        alfars_mine::PanelFitnessEvaluator::new(train_panel, train_ret_slices, "CN", train_version)
            .with_cache_budget(cache_bytes_u64)
            .map_err(map_mine_error)?;
    let val_eval =
        alfars_mine::PanelFitnessEvaluator::new(val_panel, val_ret_slices, "CN", val_version)
            .with_cache_budget(cache_bytes_u64)
            .map_err(map_mine_error)?;

    let result =
        alfars_mine::run_gp_search(task_id, &request, seed_u64, Box::new(train_eval), &val_eval)
            .map_err(map_mine_error)?;
    let resolved =
        alfars_mine::resolve_recommended_expressions(&result.candidates, &result.recommendations)
            .map_err(map_mine_error)?;
    let cache_stats = val_eval.cache_stats();

    let rec_tuples: Vec<Bound<'py, PyTuple>> = result
        .recommendations
        .iter()
        .map(|(expr, score)| {
            PyTuple::new(
                py,
                [
                    expr.into_pyobject(py)?.into_any(),
                    score.into_pyobject(py)?.into_any(),
                ],
            )
        })
        .collect::<PyResult<_>>()?;
    let resolved_tuples: Vec<Bound<'py, PyTuple>> = resolved
        .iter()
        .map(|(canonical, original, score)| {
            PyTuple::new(
                py,
                [
                    canonical.into_pyobject(py)?.into_any(),
                    original.into_pyobject(py)?.into_any(),
                    score.into_pyobject(py)?.into_any(),
                ],
            )
        })
        .collect::<PyResult<_>>()?;
    let stats_dict = PyDict::new(py);
    stats_dict.set_item("evaluated_panels", cache_stats.evaluated_panels)?;
    stats_dict.set_item("cache_hits", cache_stats.cache_hits)?;
    stats_dict.set_item("entries", cache_stats.entries)?;
    stats_dict.set_item("allocated_bytes", cache_stats.allocated_bytes)?;
    stats_dict.set_item("max_bytes", cache_stats.max_bytes)?;

    let out = PyDict::new(py);
    out.set_item("declaration", serde_to_py_dict(py, &result.declaration)?)?;
    out.set_item("candidates", serde_to_py_dict(py, &result.candidates)?)?;
    out.set_item("recommendations", PyList::new(py, rec_tuples)?)?;
    out.set_item(
        "resolved_recommendations",
        PyList::new(py, resolved_tuples)?,
    )?;
    out.set_item("confidence", confidence_tier(result.recommendations.len()))?;
    out.set_item("valid", !result.recommendations.is_empty())?;
    out.set_item("request_fingerprint", request_fingerprint)?;
    out.set_item("derived_seed", derived_seed)?;
    out.set_item("train_evaluations", result.train_evaluations)?;
    out.set_item("validation_evaluations", result.validation_evaluations)?;
    out.set_item("validation_cache_stats", stats_dict)?;
    Ok(out)
}
