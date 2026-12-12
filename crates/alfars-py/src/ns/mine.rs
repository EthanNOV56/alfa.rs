//! Native Rust `MineNS` (`lab.mine`).

use std::path::PathBuf;

use alfars_lab::legacy::local_mine_legacy::{LegacyLabMineExt, MineWorkflowId};
use pyo3::prelude::*;

use crate::conversions::{expand_tilde, lab_err};
use crate::lab::{PyLab, checked_lab, local_mine_err};
use crate::mine::{PyMineWorkflowPreflight, PyMineWorkflowRequest, PyMineWorkflowStatus};
use crate::ns::PyClusterNS;

/// Local and distributed expression-mining workflow namespace (`lab.mine`).
#[pyclass(name = "MineNS")]
pub struct PyMineNS {
    pub(crate) lab: Py<PyLab>,
}

#[pymethods]
impl PyMineNS {
    /// Return the distributed mining coordinator control surface (`lab.mine.cluster`).
    #[getter]
    fn cluster(&self, py: Python<'_>) -> PyResult<PyClusterNS> {
        let lab_ref = self.lab.borrow(py);
        drop(checked_lab(&lab_ref.inner)?);
        Ok(PyClusterNS {
            lab: self.lab.clone_ref(py),
        })
    }

    /// Compute conservative memory, provider-request, and candidate preflight bounds without mutating state.
    fn preflight(
        &self,
        py: Python<'_>,
        request: PyMineWorkflowRequest,
    ) -> PyResult<PyMineWorkflowPreflight> {
        let lab_ref = self.lab.borrow(py);
        checked_lab(&lab_ref.inner)?
            .mine_preflight(&request.inner)
            .map(|inner| PyMineWorkflowPreflight { inner })
            .map_err(local_mine_err)
    }

    /// Persist a new local mining workflow plan and return its initial durable status.
    fn plan(
        &self,
        py: Python<'_>,
        request: PyMineWorkflowRequest,
    ) -> PyResult<PyMineWorkflowStatus> {
        let lab_ref = self.lab.borrow(py);
        checked_lab(&lab_ref.inner)?
            .mine_plan(request.inner)
            .map(|inner| PyMineWorkflowStatus { inner })
            .map_err(local_mine_err)
    }

    /// Execute GP and optional external-provider discovery requests for a planned workflow.
    #[pyo3(signature = (workflow_id, *, env_file=None))]
    fn discover(
        &self,
        py: Python<'_>,
        workflow_id: String,
        env_file: Option<PathBuf>,
    ) -> PyResult<PyMineWorkflowStatus> {
        let id = MineWorkflowId::parse(workflow_id).map_err(lab_err)?;
        let expanded = env_file.map(expand_tilde);
        let lab_ref = self.lab.borrow(py);
        checked_lab(&lab_ref.inner)?
            .mine_discover(&id, expanded.as_deref())
            .map(|inner| PyMineWorkflowStatus { inner })
            .map_err(local_mine_err)
    }

    /// Freeze discovered candidates and evaluate directed factor batches for publication.
    fn freeze_and_evaluate(
        &self,
        py: Python<'_>,
        workflow_id: String,
    ) -> PyResult<PyMineWorkflowStatus> {
        let id = MineWorkflowId::parse(workflow_id).map_err(lab_err)?;
        let lab_ref = self.lab.borrow(py);
        checked_lab(&lab_ref.inner)?
            .mine_freeze_and_evaluate(&id)
            .map(|inner| PyMineWorkflowStatus { inner })
            .map_err(local_mine_err)
    }

    /// Resume an incomplete or checkpointed mining workflow idempotently.
    #[pyo3(signature = (workflow_id, *, env_file=None))]
    fn resume(
        &self,
        py: Python<'_>,
        workflow_id: String,
        env_file: Option<PathBuf>,
    ) -> PyResult<PyMineWorkflowStatus> {
        let id = MineWorkflowId::parse(workflow_id).map_err(lab_err)?;
        let expanded = env_file.map(expand_tilde);
        let lab_ref = self.lab.borrow(py);
        checked_lab(&lab_ref.inner)?
            .mine_resume(&id, expanded.as_deref())
            .map(|inner| PyMineWorkflowStatus { inner })
            .map_err(local_mine_err)
    }

    /// Return the latest persisted workflow status without triggering discovery or evaluation.
    fn status(&self, py: Python<'_>, workflow_id: String) -> PyResult<PyMineWorkflowStatus> {
        let id = MineWorkflowId::parse(workflow_id).map_err(lab_err)?;
        let lab_ref = self.lab.borrow(py);
        checked_lab(&lab_ref.inner)?
            .mine_status(&id)
            .map(|inner| PyMineWorkflowStatus { inner })
            .map_err(local_mine_err)
    }

    fn __repr__(&self) -> &'static str {
        "MineNS()"
    }
}
