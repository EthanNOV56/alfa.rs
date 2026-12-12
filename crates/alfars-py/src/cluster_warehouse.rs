use pyo3::prelude::*;
use pyo3::types::{PyDateTime, PyTuple};

use alfars_lab::FactorResearchProfile;

use super::conversions::{fmt_trading_day, format_factor_research_range, lab_err, timestamp_to_py};
use super::mine::PyMineConfig;

/// Frozen research-family policy, walk-forward fold, and capacity profile for factor evaluation.
#[pyclass(name = "FactorResearchProfile", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyFactorResearchProfile {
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
pub(crate) struct PyDistributedTaskLimits {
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
pub(crate) struct PyMiningWaveSpec {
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
pub(crate) struct PyMiningWave {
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
pub(crate) struct PyResearchWorkerSession {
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
pub(crate) struct PyResearchWorkerDrainReceipt {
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
