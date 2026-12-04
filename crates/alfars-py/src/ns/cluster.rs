//! Native Rust `ClusterNS` (`lab.cluster` and `lab.mine.cluster`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use alfars_distributed::{
    DistributedResearchCoordinator, DistributedResearchErrorCode, MiningWaveId, ResearchWorkerId,
};
use alfars_lab::LabError;

use crate::cluster_warehouse::{
    PyDistributedTaskLimits, PyFactorResearchProfile, PyMiningWave, PyMiningWaveSpec,
    PyResearchWorkerDrainReceipt, PyResearchWorkerSession,
};
use crate::conversions::lab_err;
use crate::factor_warehouse::PyFactorBatchReport;
use crate::lab::{PyLab, ResearchServer, checked_lab};

fn lock_distributed(
    distributed: &Mutex<Option<DistributedResearchCoordinator>>,
) -> PyResult<MutexGuard<'_, Option<DistributedResearchCoordinator>>> {
    distributed
        .lock()
        .map_err(|_| PyRuntimeError::new_err("distributed coordinator lock is poisoned"))
}

fn require_coordinator(
    guard: &Option<DistributedResearchCoordinator>,
) -> PyResult<&DistributedResearchCoordinator> {
    guard.as_ref().ok_or_else(|| {
        lab_err(LabError::DistributedResearch {
            code: DistributedResearchErrorCode::CoordinatorUnavailable,
            detail: "Lab was not opened from a distributed research config".into(),
        })
    })
}

fn require_coordinator_mut(
    guard: &mut Option<DistributedResearchCoordinator>,
) -> PyResult<&mut DistributedResearchCoordinator> {
    guard.as_mut().ok_or_else(|| {
        lab_err(LabError::DistributedResearch {
            code: DistributedResearchErrorCode::CoordinatorUnavailable,
            detail: "Lab was not opened from a distributed research config".into(),
        })
    })
}

/// Single-authority distributed discovery control surface.
#[pyclass(name = "ClusterNS")]
pub struct PyClusterNS {
    pub(crate) lab: Py<PyLab>,
}

#[pymethods]
impl PyClusterNS {
    fn snapshot(
        &self,
        py: Python<'_>,
        dataset: &str,
        profile: PyFactorResearchProfile,
        limits: PyDistributedTaskLimits,
    ) -> PyResult<(String, String, Vec<u64>)> {
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let mut distributed = lock_distributed(&lab_ref.distributed)?;
        let (snapshot, scope, instruments) = require_coordinator_mut(&mut distributed)?
            .create_mining_snapshot(&mut lab, dataset, &profile.inner, &limits.inner)
            .map_err(lab_err)?;
        Ok((
            snapshot.as_str().to_string(),
            scope.as_str().to_string(),
            instruments,
        ))
    }

    fn start(&self, py: Python<'_>) -> PyResult<String> {
        let lab_ref = self.lab.borrow(py);
        let mut server = lab_ref
            .research_server
            .lock()
            .map_err(|_| PyRuntimeError::new_err("research server lock poisoned"))?;
        if server.is_some() {
            let _lab = checked_lab(&lab_ref.inner)?;
            let distributed = lock_distributed(&lab_ref.distributed)?;
            return require_coordinator(&distributed)?
                .research_coordinator_endpoint()
                .map_err(lab_err);
        }
        let (endpoint, listener) = {
            let mut lab = checked_lab(&lab_ref.inner)?;
            let mut distributed = lock_distributed(&lab_ref.distributed)?;
            let coordinator = require_coordinator_mut(&mut distributed)?;
            let endpoint = coordinator
                .start_research_coordinator(&mut lab)
                .map_err(lab_err)?;
            let listener = coordinator.research_listener_clone().map_err(lab_err)?;
            (endpoint, listener)
        };
        let stop = Arc::new(AtomicBool::new(false));
        let thread_lab = Arc::clone(&lab_ref.inner);
        let thread_distributed = Arc::clone(&lab_ref.distributed);
        let thread_stop = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            alfars_distributed::serve_research_listener(
                thread_lab,
                thread_distributed,
                listener,
                thread_stop,
            )
        });
        *server = Some(ResearchServer { stop, thread });
        Ok(endpoint)
    }

    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        let lab_ref = self.lab.borrow(py);
        {
            let _lab = checked_lab(&lab_ref.inner)?;
            let mut distributed = lock_distributed(&lab_ref.distributed)?;
            require_coordinator_mut(&mut distributed)?
                .stop_research_coordinator()
                .map_err(lab_err)?;
        }
        if let Some(server) = lab_ref
            .research_server
            .lock()
            .map_err(|_| PyRuntimeError::new_err("research server lock poisoned"))?
            .take()
        {
            server.stop.store(true, Ordering::Release);
            server
                .thread
                .join()
                .map_err(|_| PyRuntimeError::new_err("research coordinator thread panicked"))?
                .map_err(lab_err)?;
        }
        Ok(())
    }

    fn create(&self, py: Python<'_>, spec: PyMiningWaveSpec) -> PyResult<PyMiningWave> {
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let mut distributed = lock_distributed(&lab_ref.distributed)?;
        require_coordinator_mut(&mut distributed)?
            .create_mining_wave(&mut lab, &spec.inner)
            .map(|inner| PyMiningWave { inner })
            .map_err(lab_err)
    }

    fn wave(&self, py: Python<'_>, wave_id: String) -> PyResult<PyMiningWave> {
        let id = MiningWaveId::parse(wave_id).map_err(lab_err)?;
        let lab_ref = self.lab.borrow(py);
        let _lab = checked_lab(&lab_ref.inner)?;
        let distributed = lock_distributed(&lab_ref.distributed)?;
        require_coordinator(&distributed)?
            .mining_wave(&id)
            .map(|inner| PyMiningWave { inner })
            .map_err(lab_err)
    }

    fn start_discovery(&self, py: Python<'_>, wave_id: String) -> PyResult<PyMiningWave> {
        let id = MiningWaveId::parse(wave_id).map_err(lab_err)?;
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let mut distributed = lock_distributed(&lab_ref.distributed)?;
        require_coordinator_mut(&mut distributed)?
            .start_mining_discovery(&mut lab, &id)
            .map(|inner| PyMiningWave { inner })
            .map_err(lab_err)
    }

    #[pyo3(signature = (*, maximum))]
    fn workers(&self, py: Python<'_>, maximum: usize) -> PyResult<Vec<PyResearchWorkerSession>> {
        let lab_ref = self.lab.borrow(py);
        let _lab = checked_lab(&lab_ref.inner)?;
        let distributed = lock_distributed(&lab_ref.distributed)?;
        require_coordinator(&distributed)?
            .research_workers(maximum)
            .map(|workers| {
                workers
                    .into_iter()
                    .map(|inner| PyResearchWorkerSession { inner })
                    .collect()
            })
            .map_err(lab_err)
    }

    fn drain(&self, py: Python<'_>, worker_id: String) -> PyResult<PyResearchWorkerDrainReceipt> {
        let id = ResearchWorkerId::parse(worker_id).map_err(lab_err)?;
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let mut distributed = lock_distributed(&lab_ref.distributed)?;
        require_coordinator_mut(&mut distributed)?
            .drain_research_worker(&mut lab, &id)
            .map(|inner| PyResearchWorkerDrainReceipt { inner })
            .map_err(lab_err)
    }

    fn close_discovery(&self, py: Python<'_>, wave_id: String) -> PyResult<PyMiningWave> {
        let id = MiningWaveId::parse(wave_id).map_err(lab_err)?;
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let mut distributed = lock_distributed(&lab_ref.distributed)?;
        require_coordinator_mut(&mut distributed)?
            .close_mining_discovery(&mut lab, &id)
            .map(|inner| PyMiningWave { inner })
            .map_err(lab_err)
    }

    fn admit(&self, py: Python<'_>, wave_id: String) -> PyResult<PyFactorBatchReport> {
        let id = MiningWaveId::parse(wave_id).map_err(lab_err)?;
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let mut distributed = lock_distributed(&lab_ref.distributed)?;
        require_coordinator_mut(&mut distributed)?
            .admit_mining_wave(&mut lab, &id)
            .map(|inner| PyFactorBatchReport { inner })
            .map_err(lab_err)
    }
}
