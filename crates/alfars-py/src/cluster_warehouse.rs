use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDateTime, PyTuple};

use alfars_lab::AlfarsLab;
use alfars_lab::legacy::factor_warehouse::{
    FactorBatchTaskRequest, FactorPolicyRevisionRequest, FactorResearchProfile,
    LegacyLabWarehouseExt, OnboardingEvaluation,
};
use alfars_lab::legacy::task_graph::{LegacyLabTaskGraphExt, Report, TaskGraph};

use super::factor_warehouse::{
    PyFactorBatchReport, PyFactorCandidate, PyFactorHistory, PyFactorReservation,
    PyFactorReserveConfig, PyFactorWarehousePage, PyFactorWarehouseRecord, factor_batch_task_spec,
    format_factor_research_range,
};
use super::lab::checked_lab;
use super::mine::PyMineConfig;

use super::conversions::*;

/// Bound research-session handle for factor library onboarding, reservation, and governed batch testing.
#[pyclass(name = "FactorResearch", from_py_object)]
#[derive(Clone)]
pub struct PyFactorResearch {
    pub(crate) lab: Arc<Mutex<AlfarsLab>>,
}

/// Frozen research-family policy, walk-forward fold, and capacity profile for factor evaluation.
#[pyclass(name = "FactorResearchProfile", from_py_object)]
#[derive(Clone)]
pub struct PyFactorResearchProfile {
    pub(super) inner: FactorResearchProfile,
}

#[pymethods]
impl PyFactorResearchProfile {
    #[getter]
    fn family_alias(&self) -> String {
        self.inner.family_alias.clone()
    }
    #[getter]
    fn family_description(&self) -> String {
        self.inner.family_description.clone()
    }
    #[getter]
    fn market(&self) -> String {
        self.inner.market.clone()
    }
    #[getter]
    fn universe(&self) -> String {
        self.inner.universe.clone()
    }
    #[getter]
    fn fdr_method(&self) -> &'static str {
        match self.inner.fdr_method {
            alfars_warehouse::FalseDiscoveryRateMethod::BenjaminiHochberg => "bh",
            alfars_warehouse::FalseDiscoveryRateMethod::BenjaminiYekutieli => "by",
        }
    }
    #[getter]
    fn fdr_alpha(&self) -> f64 {
        self.inner.fdr_alpha
    }
    #[getter]
    fn minimum_effect(&self) -> f64 {
        self.inner.minimum_effect
    }
    #[getter]
    fn desired_power(&self) -> f64 {
        self.inner.desired_power
    }
    #[getter]
    fn actor(&self) -> String {
        self.inner.actor.clone()
    }
    #[getter]
    fn window(&self) -> (String, String) {
        format_factor_research_range(self.inner.window)
    }
    #[getter]
    fn folds(&self) -> Vec<((String, String), (String, String))> {
        self.inner
            .folds
            .iter()
            .map(|fold| {
                (
                    (
                        fmt_trading_day(&fold.train.start),
                        fmt_trading_day(&fold.train.end),
                    ),
                    (
                        fmt_trading_day(&fold.validation.start),
                        fmt_trading_day(&fold.validation.end),
                    ),
                )
            })
            .collect()
    }
    #[getter]
    fn final_holdout(&self) -> (String, String) {
        format_factor_research_range(self.inner.final_holdout)
    }
    #[getter]
    fn bins(&self) -> usize {
        self.inner.bins
    }
    #[getter]
    fn booksize(&self) -> f64 {
        self.inner.booksize
    }
    #[getter]
    fn capacity_booksize(&self) -> f64 {
        self.inner.capacity_booksize
    }
    #[getter]
    fn participation_cap(&self) -> f64 {
        self.inner.participation_cap
    }
    #[getter]
    fn max_task_allocation_bytes(&self) -> u64 {
        self.inner.max_task_allocation_bytes
    }
    #[getter]
    fn deterministic_fingerprint(&self) -> String {
        self.inner.deterministic_fingerprint.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorResearchProfile(family_alias={:?}, market={:?}, universe={:?}, fdr_method={:?}, bins={})",
            self.inner.family_alias,
            self.inner.market,
            self.inner.universe,
            self.fdr_method(),
            self.inner.bins,
        )
    }
}

/// Explicit memory, payload, worker, and batch resource ceilings for distributed research waves.
#[pyclass(name = "DistributedTaskLimits", from_py_object)]
#[derive(Clone)]
pub struct PyDistributedTaskLimits {
    pub(super) inner: alfars_distributed::DistributedTaskLimits,
}

#[pymethods]
impl PyDistributedTaskLimits {
    /// Construct validated v1 resource ceilings for distributed research waves and workers.
    #[new]
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches public Python DistributedTaskLimits 15-bound constructor signature"
    )]
    fn new(
        max_manifest_members: usize,
        max_manifest_bytes: u64,
        max_snapshot_bytes: u64,
        max_wave_tasks: usize,
        max_workers: usize,
        max_task_inputs: usize,
        max_directed_candidates: usize,
        max_json_depth: usize,
        max_task_bytes: u64,
        max_checkpoint_bytes: u64,
        max_result_bytes: u64,
        max_transfer_blob_bytes: u64,
        max_lease_batch: usize,
        max_concurrent_tasks_per_worker: usize,
        max_task_allocation_bytes: usize,
    ) -> PyResult<Self> {
        alfars_distributed::DistributedTaskLimits::new(
            max_manifest_members,
            max_manifest_bytes,
            max_snapshot_bytes,
            max_wave_tasks,
            max_workers,
            max_task_inputs,
            max_directed_candidates,
            max_json_depth,
            max_task_bytes,
            max_checkpoint_bytes,
            max_result_bytes,
            max_transfer_blob_bytes,
            max_lease_batch,
            max_concurrent_tasks_per_worker,
            max_task_allocation_bytes,
        )
        .map(|inner| Self { inner })
        .map_err(lab_err)
    }
    #[getter]
    fn max_manifest_members(&self) -> usize {
        self.inner.max_manifest_members
    }
    #[getter]
    fn max_manifest_bytes(&self) -> u64 {
        self.inner.max_manifest_bytes
    }
    #[getter]
    fn max_snapshot_bytes(&self) -> u64 {
        self.inner.max_snapshot_bytes
    }
    #[getter]
    fn max_wave_tasks(&self) -> usize {
        self.inner.max_wave_tasks
    }
    #[getter]
    fn max_workers(&self) -> usize {
        self.inner.max_workers
    }
    #[getter]
    fn max_task_inputs(&self) -> usize {
        self.inner.max_task_inputs
    }
    #[getter]
    fn max_directed_candidates(&self) -> usize {
        self.inner.max_directed_candidates
    }
    #[getter]
    fn max_json_depth(&self) -> usize {
        self.inner.max_json_depth
    }
    #[getter]
    fn max_task_bytes(&self) -> u64 {
        self.inner.max_task_bytes
    }
    #[getter]
    fn max_checkpoint_bytes(&self) -> u64 {
        self.inner.max_checkpoint_bytes
    }
    #[getter]
    fn max_result_bytes(&self) -> u64 {
        self.inner.max_result_bytes
    }
    #[getter]
    fn max_transfer_blob_bytes(&self) -> u64 {
        self.inner.max_transfer_blob_bytes
    }
    #[getter]
    fn max_lease_batch(&self) -> usize {
        self.inner.max_lease_batch
    }
    #[getter]
    fn max_concurrent_tasks_per_worker(&self) -> usize {
        self.inner.max_concurrent_tasks_per_worker
    }
    #[getter]
    fn max_task_allocation_bytes(&self) -> usize {
        self.inner.max_task_allocation_bytes
    }

    fn __repr__(&self) -> String {
        format!(
            "DistributedTaskLimits(max_workers={}, max_wave_tasks={}, max_task_allocation_bytes={})",
            self.inner.max_workers, self.inner.max_wave_tasks, self.inner.max_task_allocation_bytes,
        )
    }
}

/// Content-addressed specification for a distributed factor-mining wave.
#[pyclass(name = "MiningWaveSpec", from_py_object)]
#[derive(Clone)]
pub struct PyMiningWaveSpec {
    pub(super) inner: alfars_distributed::MiningWaveSpec,
}

#[pymethods]
impl PyMiningWaveSpec {
    /// Construct a validated, content-addressed distributed mining wave specification from raw SHA-256 IDs.
    #[new]
    fn new(
        research_namespace: String,
        profile: PyFactorResearchProfile,
        research_scope_id: String,
        data_snapshot_id: String,
        discovery_requests: Vec<PyMineConfig>,
        limits: PyDistributedTaskLimits,
    ) -> PyResult<Self> {
        alfars_distributed::MiningWaveSpec::from_raw_ids(
            research_namespace,
            profile.inner,
            research_scope_id,
            data_snapshot_id,
            discovery_requests
                .into_iter()
                .map(|request| request.inner)
                .collect(),
            limits.inner,
        )
        .map(|inner| Self { inner })
        .map_err(lab_err)
    }
    #[getter]
    fn format_version(&self) -> u16 {
        self.inner.format_version
    }
    #[getter]
    fn spec_id(&self) -> String {
        self.inner.spec_id.as_str().to_string()
    }
    #[getter]
    fn research_namespace(&self) -> String {
        self.inner.research_namespace.clone()
    }
    #[getter]
    fn profile(&self) -> PyFactorResearchProfile {
        PyFactorResearchProfile {
            inner: self.inner.profile.clone(),
        }
    }
    #[getter]
    fn research_scope_id(&self) -> String {
        self.inner.research_scope_id.as_str().to_string()
    }
    #[getter]
    fn data_snapshot_id(&self) -> String {
        self.inner.data_snapshot_id.as_str().to_string()
    }
    #[getter]
    fn discovery_requests<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let rows = self
            .inner
            .discovery_requests
            .iter()
            .cloned()
            .map(|inner| Py::new(py, PyMineConfig { inner }))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, rows)
    }
    #[getter]
    fn limits(&self) -> PyDistributedTaskLimits {
        PyDistributedTaskLimits {
            inner: self.inner.limits.clone(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "MiningWaveSpec(spec_id={:?}, research_namespace={:?}, discovery_requests={})",
            self.inner.spec_id.as_str(),
            self.inner.research_namespace,
            self.inner.discovery_requests.len(),
        )
    }
}

/// Live or completed distributed factor-mining wave state snapshot.
#[pyclass(name = "MiningWave", from_py_object)]
#[derive(Clone)]
pub struct PyMiningWave {
    pub(super) inner: alfars_distributed::MiningWave,
}

#[pymethods]
impl PyMiningWave {
    #[getter]
    fn format_version(&self) -> u16 {
        self.inner.format_version
    }
    #[getter]
    fn id(&self) -> String {
        self.inner.id.as_str().to_string()
    }
    #[getter]
    fn spec_id(&self) -> String {
        self.inner.spec_id.as_str().to_string()
    }
    #[getter]
    fn sequence(&self) -> u64 {
        self.inner.sequence
    }
    #[getter]
    fn state(&self) -> &'static str {
        self.inner.state.as_str()
    }
    #[getter]
    fn coordinator_generation(&self) -> u64 {
        self.inner.coordinator_generation
    }
    #[getter]
    fn profile_fingerprint(&self) -> String {
        self.inner.profile_fingerprint.clone()
    }
    #[getter]
    fn research_scope_id(&self) -> String {
        self.inner.research_scope_id.as_str().to_string()
    }
    #[getter]
    fn data_snapshot_id(&self) -> String {
        self.inner.data_snapshot_id.as_str().to_string()
    }
    #[getter]
    fn discovery_task_count(&self) -> usize {
        self.inner.discovery_task_count
    }
    #[getter]
    fn discovery_completed_task_count(&self) -> usize {
        self.inner.discovery_completed_task_count
    }
    #[getter]
    fn directed_candidate_count(&self) -> usize {
        self.inner.directed_candidate_count
    }
    #[getter]
    fn terminal_error(&self) -> Option<String> {
        self.inner
            .terminal_error
            .map(|value| value.as_str().to_string())
    }
    #[getter]
    fn warehouse_batch_id(&self) -> Option<String> {
        self.inner
            .warehouse_batch_id
            .as_ref()
            .map(|value| value.as_str().to_string())
    }
    #[getter]
    fn created_at<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDateTime>> {
        timestamp_to_py(py, self.inner.created_at)
    }
    #[getter]
    fn updated_at<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDateTime>> {
        timestamp_to_py(py, self.inner.updated_at)
    }

    fn __repr__(&self) -> String {
        format!(
            "MiningWave(id={:?}, sequence={}, state={:?}, completed_tasks={}/{})",
            self.inner.id.as_str(),
            self.inner.sequence,
            self.inner.state.as_str(),
            self.inner.discovery_completed_task_count,
            self.inner.discovery_task_count,
        )
    }
}

/// Registered distributed research worker session and build-provenance record.
#[pyclass(name = "ResearchWorkerSession", from_py_object)]
#[derive(Clone)]
pub struct PyResearchWorkerSession {
    pub(super) inner: alfars_distributed::ResearchWorkerSession,
}

#[pymethods]
impl PyResearchWorkerSession {
    #[getter]
    fn format_version(&self) -> u16 {
        self.inner.format_version
    }
    #[getter]
    fn worker_id(&self) -> String {
        self.inner.worker_id.as_str().to_string()
    }
    #[getter]
    fn node_name(&self) -> String {
        self.inner.node_name.clone()
    }
    #[getter]
    fn session_id(&self) -> String {
        self.inner.session_id.as_str().to_string()
    }
    #[getter]
    fn coordinator_generation(&self) -> u64 {
        self.inner.coordinator_generation
    }
    #[getter]
    fn state(&self) -> &'static str {
        self.inner.state.as_str()
    }
    #[getter]
    fn code_git_hash(&self) -> String {
        self.inner.build.code_git_hash.clone()
    }
    #[getter]
    fn cargo_lock_sha256(&self) -> String {
        self.inner.build.cargo_lock_sha256.clone()
    }
    #[getter]
    fn rustc_semver(&self) -> String {
        self.inner.build.rustc_semver.clone()
    }
    #[getter]
    fn feature_fingerprint(&self) -> String {
        self.inner.build.feature_fingerprint.clone()
    }
    #[getter]
    fn binary_sha256(&self) -> String {
        self.inner.build.binary_sha256.clone()
    }
    #[getter]
    fn operating_system(&self) -> &'static str {
        self.inner.platform.operating_system.as_str()
    }
    #[getter]
    fn architecture(&self) -> &'static str {
        self.inner.platform.architecture.as_str()
    }
    #[getter]
    fn pointer_width(&self) -> u8 {
        self.inner.platform.pointer_width
    }
    #[getter]
    fn compute(&self) -> &'static str {
        self.inner.platform.compute.as_str()
    }
    #[getter]
    fn capabilities(&self) -> Vec<String> {
        self.inner
            .capabilities
            .iter()
            .map(|cap| cap.as_str().to_string())
            .collect()
    }
    #[getter]
    fn registered_at<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDateTime>> {
        timestamp_to_py(py, self.inner.registered_at)
    }

    fn __repr__(&self) -> String {
        format!(
            "ResearchWorkerSession(worker_id={:?}, node_name={:?}, state={:?}, coordinator_generation={})",
            self.inner.worker_id.as_str(),
            self.inner.node_name,
            self.inner.state.as_str(),
            self.inner.coordinator_generation,
        )
    }
}

/// Receipt confirming graceful task drain and state transition for a research worker session.
#[pyclass(name = "ResearchWorkerDrainReceipt", from_py_object)]
#[derive(Clone)]
pub struct PyResearchWorkerDrainReceipt {
    pub(super) inner: alfars_distributed::ResearchWorkerDrainReceipt,
}

#[pymethods]
impl PyResearchWorkerDrainReceipt {
    #[getter]
    fn format_version(&self) -> u16 {
        self.inner.format_version
    }
    #[getter]
    fn worker_id(&self) -> String {
        self.inner.worker_id.as_str().to_string()
    }
    #[getter]
    fn session_id(&self) -> String {
        self.inner.session_id.as_str().to_string()
    }
    #[getter]
    fn state(&self) -> &'static str {
        self.inner.state.as_str()
    }
    #[getter]
    fn active_task_count(&self) -> usize {
        self.inner.active_task_count
    }
    #[getter]
    fn released_task_count(&self) -> usize {
        self.inner.released_task_count
    }
    #[getter]
    fn at<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDateTime>> {
        timestamp_to_py(py, self.inner.at)
    }

    fn __repr__(&self) -> String {
        format!(
            "ResearchWorkerDrainReceipt(worker_id={:?}, state={:?}, active_tasks={}, released_tasks={})",
            self.inner.worker_id.as_str(),
            self.inner.state.as_str(),
            self.inner.active_task_count,
            self.inner.released_task_count,
        )
    }
}

#[pymethods]
impl PyFactorResearch {
    /// Return the factor library catalog metadata, optionally filtered by ``readiness``.
    #[pyo3(signature = (*, readiness=None))]
    pub(crate) fn catalog(&self, py: Python<'_>, readiness: Option<&str>) -> PyResult<Py<PyAny>> {
        let catalog = checked_lab(&self.lab)?
            .factor_catalog(readiness)
            .map_err(lab_err)?;
        serde_to_py_dict(py, &catalog)
    }

    /// Fetch the full canonical definition record for library factor ``id``.
    pub(crate) fn definition(&self, py: Python<'_>, id: &str) -> PyResult<Py<PyAny>> {
        let definition = checked_lab(&self.lab)?
            .factor_definition(id)
            .map_err(lab_err)?;
        serde_to_py_dict(py, &definition)
    }

    /// Materialize a governed ``FactorCandidate`` from library factor ``id``, ``universe``, and ``direction``.
    #[pyo3(signature = (id, *, universe, direction))]
    pub(crate) fn candidate(
        &self,
        id: &str,
        universe: &str,
        direction: &str,
    ) -> PyResult<PyFactorCandidate> {
        let direction = match direction {
            "long" => alfars_contracts::domain_ids::expr::FactorDirection::Long,
            "reverse" => alfars_contracts::domain_ids::expr::FactorDirection::Reverse,
            _ => {
                return Err(PyValueError::new_err(
                    "direction must be \"long\"|\"reverse\"",
                ));
            }
        };
        let inner = checked_lab(&self.lab)?
            .factor_library_candidate(id, universe, direction)
            .map_err(lab_err)?;
        Ok(PyFactorCandidate {
            inner,
            role: alfars_lab::FactorRole::Alpha,
            pillar: None,
            hypothesis: None,
        })
    }

    /// Plan a chunked factor library onboarding run with explicit allocation and evaluation policy.
    #[pyo3(signature = (ids=None, *, chunk_size=1, max_allocation_bytes=4_294_967_296, evaluation="daily_library", share_exchange_catalog=None))]
    pub(crate) fn plan_onboarding(
        &self,
        py: Python<'_>,
        ids: Option<Vec<String>>,
        chunk_size: usize,
        max_allocation_bytes: u64,
        evaluation: &str,
        share_exchange_catalog: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let evaluation = match evaluation {
            "daily_library" => OnboardingEvaluation::DailyLibrary,
            "pre2020_lgbm" => OnboardingEvaluation::Pre2020Lgbm,
            _ => {
                return Err(PyValueError::new_err(
                    "evaluation must be daily_library or pre2020_lgbm",
                ));
            }
        };
        let plan = checked_lab(&self.lab)?
            .plan_factor_onboarding_with_policy(
                ids,
                chunk_size,
                max_allocation_bytes,
                evaluation,
                share_exchange_catalog,
            )
            .map_err(lab_err)?;
        serde_to_py_dict(py, &plan)
    }

    /// Update chunk size and allocation ceiling on an existing onboarding plan.
    #[pyo3(signature = (plan_id, *, chunk_size, max_allocation_bytes))]
    pub(crate) fn revise_onboarding_resources(
        &self,
        py: Python<'_>,
        plan_id: &str,
        chunk_size: usize,
        max_allocation_bytes: u64,
    ) -> PyResult<Py<PyAny>> {
        let plan = checked_lab(&self.lab)?
            .revise_factor_onboarding_resources(plan_id, chunk_size, max_allocation_bytes)
            .map_err(lab_err)?;
        serde_to_py_dict(py, &plan)
    }

    /// Repair declaration metadata for onboarding plan ``plan_id``.
    pub(crate) fn repair_onboarding_declaration(
        &self,
        py: Python<'_>,
        plan_id: &str,
    ) -> PyResult<Py<PyAny>> {
        let plan = checked_lab(&self.lab)?
            .repair_factor_onboarding_declaration(plan_id)
            .map_err(lab_err)?;
        serde_to_py_dict(py, &plan)
    }

    /// Repair failed or incomplete execution state for onboarding plan ``plan_id``.
    pub(crate) fn repair_onboarding_execution(
        &self,
        py: Python<'_>,
        plan_id: &str,
    ) -> PyResult<Py<PyAny>> {
        let plan = checked_lab(&self.lab)?
            .repair_onboarding_execution(plan_id)
            .map_err(lab_err)?;
        serde_to_py_dict(py, &plan)
    }

    /// Execute onboarding plan ``plan_id`` and return the updated onboarding status record.
    pub(crate) fn onboard(&self, py: Python<'_>, plan_id: &str) -> PyResult<Py<PyAny>> {
        let status = checked_lab(&self.lab)?
            .onboard_factors(plan_id)
            .map_err(lab_err)?;
        serde_to_py_dict(py, &status)
    }

    /// Query current progress and completion status for onboarding plan ``plan_id``.
    pub(crate) fn onboarding_status(&self, py: Python<'_>, plan_id: &str) -> PyResult<Py<PyAny>> {
        let status = checked_lab(&self.lab)?
            .factor_onboarding_status(plan_id)
            .map_err(lab_err)?;
        serde_to_py_dict(py, &status)
    }

    /// Return the frozen ``FactorResearchProfile`` bound to the active lab session.
    pub(crate) fn profile(&self) -> PyResult<PyFactorResearchProfile> {
        let lab = checked_lab(&self.lab)?;
        let inner = lab.factor_research_profile().map_err(lab_err)?;
        Ok(PyFactorResearchProfile { inner })
    }

    /// Reserve a candidate factor identity in the warehouse and return its ``FactorReservation``.
    pub(crate) fn reserve(&self, candidate: PyFactorCandidate) -> PyResult<PyFactorReservation> {
        let config = PyFactorReserveConfig::new(candidate);
        let spec = config.to_spec()?;
        let graph = TaskGraph {
            tasks: vec![spec.inner],
            edges: Vec::new(),
            version: "factor-reserve-direct-1".to_string(),
            concurrency_rules: Vec::new(),
        };
        let mut lab = checked_lab(&self.lab)?;
        let task_id = lab.submit(&graph).map_err(lab_err)?;
        match lab.result(&task_id).map_err(lab_err)? {
            Report::Reservation(inner) => Ok(PyFactorReservation { inner }),
            _ => Err(PyRuntimeError::new_err(
                "FactorReserve returned a non-reservation report",
            )),
        }
    }

    /// Evaluate a governed cohort of factor candidates under the active research profile.
    #[pyo3(signature = (candidates, *, fdr_alpha=None, reason=None))]
    pub(crate) fn test_batch(
        &self,
        candidates: Vec<PyFactorCandidate>,
        fdr_alpha: Option<f64>,
        reason: Option<String>,
    ) -> PyResult<PyFactorBatchReport> {
        let mut lab = checked_lab(&self.lab)?;
        let request = lab
            .default_factor_batch_request(
                candidates
                    .into_iter()
                    .map(|candidate| candidate.inner)
                    .collect(),
                fdr_alpha,
                reason,
            )
            .map_err(lab_err)?;
        let spec = factor_batch_task_spec(&FactorBatchTaskRequest::TestCohort(Box::new(request)))?;
        let graph = TaskGraph {
            tasks: vec![spec.inner],
            edges: Vec::new(),
            version: "factor-test-batch-direct-1".to_string(),
            concurrency_rules: Vec::new(),
        };
        let task_id = lab.submit(&graph).map_err(lab_err)?;
        match lab.result(&task_id).map_err(lab_err)? {
            Report::FactorBatch(inner) => Ok(PyFactorBatchReport { inner }),
            _ => Err(PyRuntimeError::new_err(
                "FactorBatchRun returned a non-batch report",
            )),
        }
    }

    /// Submit an audited hypothesis-family policy revision for ``family_id``.
    #[pyo3(signature = (
        family_id,
        *,
        fdr_method,
        fdr_alpha,
        minimum_effect,
        desired_power,
        actor,
        reason,
        max_task_allocation_bytes
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches public Python FactorResearch.revise_policy keyword-argument signature"
    )]
    pub(crate) fn revise_policy(
        &self,
        family_id: String,
        fdr_method: &str,
        fdr_alpha: f64,
        minimum_effect: f64,
        desired_power: f64,
        actor: String,
        reason: String,
        max_task_allocation_bytes: u64,
    ) -> PyResult<PyFactorBatchReport> {
        let family_id = alfars_warehouse::HypothesisFamilyId::parse(family_id)
            .map_err(|error| PyValueError::new_err(format!("invalid family_id: {error:?}")))?;
        let fdr_method = match fdr_method {
            "bh" => alfars_warehouse::FalseDiscoveryRateMethod::BenjaminiHochberg,
            "by" => alfars_warehouse::FalseDiscoveryRateMethod::BenjaminiYekutieli,
            _ => return Err(PyValueError::new_err("fdr_method must be \"bh\"|\"by\"")),
        };
        let request = FactorPolicyRevisionRequest {
            family_id,
            fdr_method,
            fdr_alpha,
            minimum_effect,
            desired_power,
            actor,
            reason,
            max_task_allocation_bytes,
        };
        request.validate().map_err(|error| {
            PyValueError::new_err(format!("invalid policy revision: {error:?}"))
        })?;
        let spec = factor_batch_task_spec(&FactorBatchTaskRequest::RevisePolicy(request))?;
        let graph = TaskGraph {
            tasks: vec![spec.inner],
            edges: Vec::new(),
            version: "factor-policy-revision-direct-1".to_string(),
            concurrency_rules: Vec::new(),
        };
        let mut lab = checked_lab(&self.lab)?;
        let task_id = lab.submit(&graph).map_err(lab_err)?;
        match lab.result(&task_id).map_err(lab_err)? {
            Report::FactorBatch(inner) => Ok(PyFactorBatchReport { inner }),
            _ => Err(PyRuntimeError::new_err(
                "FactorBatchRun returned a non-policy report",
            )),
        }
    }

    /// Retrieve the current ``FactorWarehouseRecord`` for ``release_id``.
    pub(crate) fn get(&self, release_id: String) -> PyResult<PyFactorWarehouseRecord> {
        let release_id = alfars_contracts::domain_ids::expr::FactorReleaseId::parse(release_id)
            .map_err(|error| PyValueError::new_err(format!("invalid release_id: {error:?}")))?;
        let lab = checked_lab(&self.lab)?;
        Ok(PyFactorWarehouseRecord {
            inner: lab.factor_get(&release_id).map_err(lab_err)?,
        })
    }

    /// Fetch paginated decision-event history for ``release_id``.
    #[pyo3(signature = (release_id, after_event_id=None, limit=100))]
    pub(crate) fn history(
        &self,
        release_id: String,
        after_event_id: Option<String>,
        limit: usize,
    ) -> PyResult<PyFactorHistory> {
        let release_id = alfars_contracts::domain_ids::expr::FactorReleaseId::parse(release_id)
            .map_err(|error| PyValueError::new_err(format!("invalid release_id: {error:?}")))?;
        let after_event_id = after_event_id
            .map(alfars_contracts::domain_ids::audit::DecisionEventId::parse)
            .transpose()
            .map_err(|error| PyValueError::new_err(format!("invalid event cursor: {error}")))?;
        let lab = checked_lab(&self.lab)?;
        Ok(PyFactorHistory {
            inner: lab
                .factor_history(&release_id, after_event_id.as_ref(), limit)
                .map_err(lab_err)?,
        })
    }

    /// List candidate aliases associated with ``release_id``.
    #[pyo3(signature = (release_id, after_candidate_id=None, limit=100))]
    pub(crate) fn aliases(
        &self,
        release_id: String,
        after_candidate_id: Option<String>,
        limit: usize,
    ) -> PyResult<Vec<PyFactorCandidate>> {
        let release_id = alfars_contracts::domain_ids::expr::FactorReleaseId::parse(release_id)
            .map_err(|error| PyValueError::new_err(format!("invalid release_id: {error:?}")))?;
        let after_candidate_id = after_candidate_id
            .map(alfars_contracts::domain_ids::expr::FactorCandidateId::parse)
            .transpose()
            .map_err(|error| {
                PyValueError::new_err(format!("invalid candidate cursor: {error:?}"))
            })?;
        let lab = checked_lab(&self.lab)?;
        Ok(lab
            .factor_aliases(&release_id, after_candidate_id.as_ref(), limit)
            .map_err(lab_err)?
            .into_iter()
            .map(|inner| PyFactorCandidate {
                inner,
                role: alfars_lab::FactorRole::Alpha,
                pillar: None,
                hypothesis: None,
            })
            .collect())
    }

    /// Query paginated warehouse factor records filtered by lifecycle, freshness, family, and tags.
    #[pyo3(signature = (
        status="registered",
        freshness="valid",
        family_id=None,
        tags=None,
        after_release_id=None,
        limit=100
    ))]
    pub(crate) fn list(
        &self,
        status: &str,
        freshness: &str,
        family_id: Option<String>,
        tags: Option<Vec<String>>,
        after_release_id: Option<String>,
        limit: usize,
    ) -> PyResult<PyFactorWarehousePage> {
        let lifecycle = match status {
            "any" => None,
            "sandbox" => Some(alfars_contracts::domain_ids::expr::FactorLifecycle::Sandbox),
            "candidate" => Some(alfars_contracts::domain_ids::expr::FactorLifecycle::Candidate),
            "registered" => Some(alfars_contracts::domain_ids::expr::FactorLifecycle::Registered),
            "rejected" => Some(alfars_contracts::domain_ids::expr::FactorLifecycle::Rejected),
            "invalidated" => Some(alfars_contracts::domain_ids::expr::FactorLifecycle::Invalidated),
            "retired" => Some(alfars_contracts::domain_ids::expr::FactorLifecycle::Retired),
            _ => return Err(PyValueError::new_err("unknown factor lifecycle filter")),
        };
        let freshness = match freshness {
            "any" => None,
            "valid" => Some(alfars_contracts::domain_ids::expr::FactorFreshness::Valid),
            "due" => Some(alfars_contracts::domain_ids::expr::FactorFreshness::Due),
            "invalid" => Some(alfars_contracts::domain_ids::expr::FactorFreshness::Invalid),
            _ => return Err(PyValueError::new_err("unknown factor freshness filter")),
        };
        let family_id = family_id
            .map(alfars_warehouse::HypothesisFamilyId::parse)
            .transpose()
            .map_err(|error| PyValueError::new_err(format!("invalid family_id: {error:?}")))?;
        let after_release_id = after_release_id
            .map(alfars_contracts::domain_ids::expr::FactorReleaseId::parse)
            .transpose()
            .map_err(|error| PyValueError::new_err(format!("invalid release cursor: {error:?}")))?;
        let mut tags = tags.unwrap_or_default();
        if tags.iter().any(|tag| tag.trim().is_empty()) {
            return Err(PyValueError::new_err("tags must be non-empty strings"));
        }
        tags.sort_unstable();
        tags.dedup();
        let lab = checked_lab(&self.lab)?;
        Ok(PyFactorWarehousePage {
            inner: lab
                .factor_list(
                    lifecycle,
                    freshness,
                    family_id.as_ref(),
                    &tags,
                    after_release_id.as_ref(),
                    limit,
                )
                .map_err(lab_err)?,
        })
    }

    fn __repr__(&self) -> &'static str {
        "FactorResearch(bound=True)"
    }
}
