//! Native Rust `ClusterNS` (`lab.cluster` and `lab.mine.cluster`).

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, MutexGuard};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use alfars_distributed::{
    CoordinatorServerHandle, DistributedResearchCoordinator, DistributedResearchErrorCode,
    MiningWaveAdmissionSummary, MiningWaveId, ResearchWorkerId,
};
use alfars_lab::{AlfarsLab, LabError};

use crate::cluster_warehouse::{
    PyDistributedTaskLimits, PyFactorResearchProfile, PyMiningWave, PyMiningWaveSpec,
    PyResearchWorkerDrainReceipt, PyResearchWorkerSession,
};
use crate::conversions::{lab_err, positive_usize_arg, serde_to_py_dict};
use crate::lab::PyLab;

enum ClusterOpError {
    Runtime(&'static str),
    Lab(LabError),
}

impl ClusterOpError {
    fn into_py_err(self) -> PyErr {
        match self {
            Self::Runtime(msg) => PyRuntimeError::new_err(msg),
            Self::Lab(err) => lab_err(err),
        }
    }
}

fn checked_lab_detached(
    owner: &Mutex<AlfarsLab>,
) -> Result<MutexGuard<'_, AlfarsLab>, ClusterOpError> {
    let guard = owner
        .lock()
        .map_err(|_| ClusterOpError::Runtime("Lab resource lock is poisoned"))?;
    if guard.is_closed() {
        return Err(ClusterOpError::Runtime("Lab is closed"));
    }
    Ok(guard)
}

fn lock_distributed(
    distributed: &Mutex<Option<DistributedResearchCoordinator>>,
) -> Result<MutexGuard<'_, Option<DistributedResearchCoordinator>>, ClusterOpError> {
    distributed
        .lock()
        .map_err(|_| ClusterOpError::Runtime("distributed coordinator lock is poisoned"))
}

fn require_coordinator(
    guard: &Option<DistributedResearchCoordinator>,
) -> Result<&DistributedResearchCoordinator, ClusterOpError> {
    guard.as_ref().ok_or_else(|| {
        ClusterOpError::Lab(LabError::DistributedResearch {
            code: DistributedResearchErrorCode::CoordinatorUnavailable,
            detail: "Lab was not opened from a distributed research config".into(),
        })
    })
}

fn require_coordinator_mut(
    guard: &mut Option<DistributedResearchCoordinator>,
) -> Result<&mut DistributedResearchCoordinator, ClusterOpError> {
    guard.as_mut().ok_or_else(|| {
        ClusterOpError::Lab(LabError::DistributedResearch {
            code: DistributedResearchErrorCode::CoordinatorUnavailable,
            detail: "Lab was not opened from a distributed research config".into(),
        })
    })
}

/// Single-authority distributed discovery control surface (`lab.cluster` / `lab.mine.cluster`).
#[pyclass(name = "ClusterNS")]
pub struct PyClusterNS {
    pub(crate) lab: Py<PyLab>,
}

impl PyClusterNS {
    fn with_coordinator<T, F>(&self, py: Python<'_>, op: F) -> PyResult<T>
    where
        T: Send,
        F: FnOnce(&DistributedResearchCoordinator) -> Result<T, LabError> + Send,
    {
        let (inner, distributed) = {
            let lab_ref = self.lab.borrow(py);
            (Arc::clone(&lab_ref.inner), Arc::clone(&lab_ref.distributed))
        };
        py.detach(move || {
            let _lab = checked_lab_detached(&inner)?;
            let distributed = lock_distributed(&distributed)?;
            op(require_coordinator(&distributed)?).map_err(ClusterOpError::Lab)
        })
        .map_err(ClusterOpError::into_py_err)
    }

    fn with_coordinator_mut<T, F>(&self, py: Python<'_>, op: F) -> PyResult<T>
    where
        T: Send,
        F: FnOnce(&mut AlfarsLab, &mut DistributedResearchCoordinator) -> Result<T, LabError>
            + Send,
    {
        let (inner, distributed) = {
            let lab_ref = self.lab.borrow(py);
            (Arc::clone(&lab_ref.inner), Arc::clone(&lab_ref.distributed))
        };
        py.detach(move || {
            let mut lab = checked_lab_detached(&inner)?;
            let mut distributed = lock_distributed(&distributed)?;
            op(&mut lab, require_coordinator_mut(&mut distributed)?).map_err(ClusterOpError::Lab)
        })
        .map_err(ClusterOpError::into_py_err)
    }
}

#[pymethods]
impl PyClusterNS {
    /// Return the frozen ``FactorResearchProfile`` bound to the distributed research coordinator.
    fn profile(&self, py: Python<'_>) -> PyResult<PyFactorResearchProfile> {
        let (inner, distributed) = {
            let lab_ref = self.lab.borrow(py);
            (Arc::clone(&lab_ref.inner), Arc::clone(&lab_ref.distributed))
        };
        let profile = py
            .detach(move || {
                let lab = checked_lab_detached(&inner)?;
                let distributed = lock_distributed(&distributed)?;
                require_coordinator(&distributed)?
                    .research_profile(&lab)
                    .map_err(ClusterOpError::Lab)
            })
            .map_err(ClusterOpError::into_py_err)?;
        Ok(PyFactorResearchProfile { inner: profile })
    }

    /// Materialize a content-addressed PIT mining snapshot for a dataset and research profile.
    fn snapshot(
        &self,
        py: Python<'_>,
        dataset: &str,
        profile: PyFactorResearchProfile,
        limits: PyDistributedTaskLimits,
    ) -> PyResult<(String, String, Vec<u64>)> {
        if dataset.trim().is_empty() {
            return Err(PyValueError::new_err("dataset must be non-empty"));
        }
        let dataset = dataset.to_string();
        let (snapshot, scope, instruments) =
            self.with_coordinator_mut(py, move |lab, coordinator| {
                coordinator.create_mining_snapshot(lab, &dataset, &profile.inner, &limits.inner)
            })?;
        Ok((
            snapshot.as_str().to_string(),
            scope.as_str().to_string(),
            instruments,
        ))
    }

    /// Start the distributed research coordinator HTTP listener and return its bound endpoint.
    fn start(&self, py: Python<'_>) -> PyResult<String> {
        let (inner, distributed, research_server) = {
            let lab_ref = self.lab.borrow(py);
            (
                Arc::clone(&lab_ref.inner),
                Arc::clone(&lab_ref.distributed),
                Arc::clone(&lab_ref.research_server),
            )
        };
        py.detach(move || -> Result<String, ClusterOpError> {
            let mut server = research_server
                .lock()
                .map_err(|_| ClusterOpError::Runtime("research server lock poisoned"))?;
            if let Some(handle) = server.as_ref() {
                let _lab = checked_lab_detached(&inner)?;
                let distributed = lock_distributed(&distributed)?;
                let _ = require_coordinator(&distributed)?;
                return Ok(handle.endpoint().to_string());
            }
            let listener = {
                let mut lab = checked_lab_detached(&inner)?;
                let mut distributed = lock_distributed(&distributed)?;
                let coordinator = require_coordinator_mut(&mut distributed)?;
                let _ = coordinator
                    .start_research_coordinator(&mut lab)
                    .map_err(ClusterOpError::Lab)?;
                coordinator
                    .research_listener_clone()
                    .map_err(ClusterOpError::Lab)?
            };
            let handle = match CoordinatorServerHandle::spawn(
                Arc::clone(&inner),
                Arc::clone(&distributed),
                listener,
                Arc::new(AtomicBool::new(false)),
            ) {
                Ok(handle) => handle,
                Err(error) => {
                    if let Ok(mut guard) = distributed.lock()
                        && let Some(coordinator) = guard.as_mut()
                    {
                        let _ = coordinator.stop_research_coordinator();
                    }
                    return Err(ClusterOpError::Lab(error));
                }
            };
            let endpoint = handle.endpoint().to_string();
            *server = Some(handle);
            Ok(endpoint)
        })
        .map_err(ClusterOpError::into_py_err)
    }

    /// Stop the distributed research coordinator HTTP listener and join its server thread.
    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        let (inner, distributed, research_server) = {
            let lab_ref = self.lab.borrow(py);
            (
                Arc::clone(&lab_ref.inner),
                Arc::clone(&lab_ref.distributed),
                Arc::clone(&lab_ref.research_server),
            )
        };
        py.detach(move || -> Result<(), ClusterOpError> {
            {
                let _lab = checked_lab_detached(&inner)?;
                let mut distributed = lock_distributed(&distributed)?;
                require_coordinator_mut(&mut distributed)?
                    .stop_research_coordinator()
                    .map_err(ClusterOpError::Lab)?;
            }
            let handle = research_server
                .lock()
                .map_err(|_| ClusterOpError::Runtime("research server lock poisoned"))?
                .take();
            if let Some(handle) = handle {
                handle.stop_and_join().map_err(ClusterOpError::Lab)?;
            }
            Ok(())
        })
        .map_err(ClusterOpError::into_py_err)
    }

    /// Register a new content-addressed distributed mining wave from ``spec``.
    fn create(&self, py: Python<'_>, spec: PyMiningWaveSpec) -> PyResult<PyMiningWave> {
        self.with_coordinator_mut(py, move |lab, coordinator| {
            coordinator.create_mining_wave(lab, &spec.inner)
        })
        .map(|inner| PyMiningWave { inner })
    }

    /// Fetch the current durable state snapshot for ``wave_id``.
    fn wave(&self, py: Python<'_>, wave_id: String) -> PyResult<PyMiningWave> {
        let id = MiningWaveId::parse(wave_id).map_err(lab_err)?;
        self.with_coordinator(py, move |coordinator| coordinator.mining_wave(&id))
            .map(|inner| PyMiningWave { inner })
    }

    /// Transition a draft mining wave into active worker discovery.
    fn start_discovery(&self, py: Python<'_>, wave_id: String) -> PyResult<PyMiningWave> {
        let id = MiningWaveId::parse(wave_id).map_err(lab_err)?;
        self.with_coordinator_mut(py, move |lab, coordinator| {
            coordinator.start_mining_discovery(lab, &id)
        })
        .map(|inner| PyMiningWave { inner })
    }

    /// List up to ``maximum`` registered distributed research worker sessions.
    #[pyo3(signature = (*, maximum))]
    fn workers(
        &self,
        py: Python<'_>,
        maximum: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyResearchWorkerSession>> {
        let maximum = positive_usize_arg("maximum", maximum)?;
        self.with_coordinator(py, move |coordinator| coordinator.research_workers(maximum))
            .map(|workers| {
                workers
                    .into_iter()
                    .map(|inner| PyResearchWorkerSession { inner })
                    .collect()
            })
    }

    /// Gracefully drain a registered worker and release its active leases.
    fn drain(&self, py: Python<'_>, worker_id: String) -> PyResult<PyResearchWorkerDrainReceipt> {
        let id = ResearchWorkerId::parse(worker_id).map_err(lab_err)?;
        self.with_coordinator_mut(py, move |lab, coordinator| {
            coordinator.drain_research_worker(lab, &id)
        })
        .map(|inner| PyResearchWorkerDrainReceipt { inner })
    }

    /// Close worker discovery for ``wave_id`` and freeze completed candidate records.
    fn close_discovery(&self, py: Python<'_>, wave_id: String) -> PyResult<PyMiningWave> {
        let id = MiningWaveId::parse(wave_id).map_err(lab_err)?;
        self.with_coordinator_mut(py, move |lab, coordinator| {
            coordinator.close_mining_discovery(lab, &id)
        })
        .map(|inner| PyMiningWave { inner })
    }

    /// Admit a closed discovery wave through factor-batch evaluation and warehouse governance.
    fn admit(&self, py: Python<'_>, wave_id: String) -> PyResult<Py<PyAny>> {
        let id = MiningWaveId::parse(wave_id).map_err(lab_err)?;
        let summary: MiningWaveAdmissionSummary = self
            .with_coordinator_mut(py, move |lab, coordinator| {
                coordinator.admit_mining_wave_summary(lab, &id)
            })?;
        serde_to_py_dict(py, &summary)
    }

    fn __repr__(&self) -> &'static str {
        "ClusterNS()"
    }
}
