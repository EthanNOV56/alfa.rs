//! `AlfarsLab` (`PyLab`) struct definition, session state, lifecycle lock gate,
//! and inherent Rust helper methods.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use chrono::NaiveDate;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;

use alfars_audit::{AuditEngine, SignerHandle};
use alfars_core::ids::StorageHandle;
use alfars_core::time::{Clock, SystemClock};
use alfars_data::panel::dataspec::UniverseSpec;
use alfars_lab::AlfarsLab;
use alfars_persistence::PersistenceStore;

use crate::conversions::OptArg;

#[derive(Default)]
pub(crate) struct LabSessionState {
    pub(crate) default_mask: Option<Py<PyAny>>,
    pub(crate) default_execution: Option<alfars_lab::execution::reports::ExecutionSpec>,
    pub(crate) data_range: Option<(NaiveDate, NaiveDate)>,
    pub(crate) field_universes: BTreeMap<String, String>,
    pub(crate) universe_specs: BTreeMap<String, UniverseSpec>,
}

static NEXT_LAB_INSTANCE_ID: AtomicU64 = AtomicU64::new(0);

/// Quantitative research workstation orchestrator owning the PIT data
/// environment, research cutoff epoch, namespaces (`universe`, `data`,
/// `factor`, `strat`, `opt`, `cluster`, `ml`), pipeline runner,
/// and backtest/live-prediction verbs.
#[pyclass(name = "AlfarsLab")]
pub(crate) struct PyLab {
    pub(crate) instance_id: u64,
    pub(crate) inner: Arc<Mutex<AlfarsLab>>,
    pub(crate) distributed: Arc<Mutex<Option<alfars_distributed::DistributedResearchCoordinator>>>,
    pub(crate) research_server: Arc<Mutex<Option<alfars_distributed::CoordinatorServerHandle>>>,
    pub(crate) session: Arc<Mutex<LabSessionState>>,
}

impl Drop for PyLab {
    fn drop(&mut self) {
        let mut pending = self
            .research_server
            .lock()
            .ok()
            .and_then(|mut guard| guard.take());
        if pending.is_some() {
            let _ = Python::try_attach(|py| {
                if let Some(handle) = pending.take() {
                    py.detach(move || {
                        let _ = handle.stop_and_join();
                    });
                }
            });
            if let Some(handle) = pending {
                let _ = handle.stop_and_join();
            }
        }
    }
}

/// Pure-Rust error returned from `py.detach(...)` closures so `MutexGuard<AlfarsLab>`
/// always drops before the GIL is re-acquired and before any `PyErr` is constructed.
pub(crate) enum DetachedLabError {
    Poisoned,
    Closed,
    Lab(alfars_lab::LabError),
}

impl DetachedLabError {
    pub(crate) fn into_py_err(self, map_lab: impl FnOnce(alfars_lab::LabError) -> PyErr) -> PyErr {
        match self {
            Self::Poisoned => PyRuntimeError::new_err("Lab resource lock is poisoned"),
            Self::Closed => PyRuntimeError::new_err("Lab is closed"),
            Self::Lab(err) => map_lab(err),
        }
    }
}

/// Detached-safe lab gate for use inside `py.detach(...)` closures.
pub(crate) fn checked_lab_detached(
    owner: &Mutex<AlfarsLab>,
) -> Result<MutexGuard<'_, AlfarsLab>, DetachedLabError> {
    let guard = owner.lock().map_err(|_| DetachedLabError::Poisoned)?;
    if guard.is_closed() {
        return Err(DetachedLabError::Closed);
    }
    Ok(guard)
}

/// All namespaces and verbs use this shared gate, including handles retained after close.
pub(crate) fn checked_lab(owner: &Mutex<AlfarsLab>) -> PyResult<MutexGuard<'_, AlfarsLab>> {
    checked_lab_detached(owner).map_err(|err| err.into_py_err(crate::conversions::lab_err))
}

impl PyLab {
    fn next_instance_id() -> u64 {
        NEXT_LAB_INSTANCE_ID.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub(super) fn from_inner(inner: AlfarsLab) -> Self {
        Self {
            instance_id: Self::next_instance_id(),
            inner: Arc::new(Mutex::new(inner)),
            distributed: Arc::new(Mutex::new(None)),
            research_server: Arc::new(Mutex::new(None)),
            session: Arc::new(Mutex::new(LabSessionState::default())),
        }
    }

    pub(super) fn from_inner_distributed(
        inner: AlfarsLab,
        coordinator: alfars_distributed::DistributedResearchCoordinator,
    ) -> Self {
        Self {
            instance_id: Self::next_instance_id(),
            inner: Arc::new(Mutex::new(inner)),
            distributed: Arc::new(Mutex::new(Some(coordinator))),
            research_server: Arc::new(Mutex::new(None)),
            session: Arc::new(Mutex::new(LabSessionState::default())),
        }
    }

    pub(super) fn checked_py(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<Self>> {
        drop(checked_lab(&slf.inner)?);
        Ok(slf.into_pyobject(py)?.unbind())
    }

    pub(crate) fn from_inner_with_session(inner: AlfarsLab, session: LabSessionState) -> Self {
        Self {
            instance_id: Self::next_instance_id(),
            inner: Arc::new(Mutex::new(inner)),
            distributed: Arc::new(Mutex::new(None)),
            research_server: Arc::new(Mutex::new(None)),
            session: Arc::new(Mutex::new(session)),
        }
    }

    pub(crate) fn clone_in_memory_state(&self) -> Option<alfars_lab::InMemoryLabState> {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.in_memory_state().cloned())
    }

    pub(crate) fn clone_default_mask(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        Ok(self
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?
            .default_mask
            .as_ref()
            .map(|m| m.clone_ref(py)))
    }

    pub(crate) fn default_mask_str(&self, py: Python<'_>) -> Option<String> {
        self.clone_default_mask(py)
            .ok()
            .flatten()
            .and_then(|obj| obj.bind(py).extract::<String>().ok())
    }

    /// Resolve an optional `mask` argument when only `str | None` is accepted
    /// (`FactorNS.eval` / `eval_raw` / `eval_many` / `eval_many_raw`).
    pub(crate) fn resolve_mask_str(
        &self,
        py: Python<'_>,
        mask: &OptArg<Option<Py<PyAny>>>,
    ) -> PyResult<Option<String>> {
        match mask {
            OptArg::Unset => {
                let dm = self.clone_default_mask(py)?;
                Ok(dm.and_then(|m| m.bind(py).extract::<String>().ok()))
            }
            OptArg::Set(None) => Ok(None),
            OptArg::Set(Some(obj_py)) => {
                let obj = obj_py.bind(py);
                if let Ok(s) = obj.extract::<String>() {
                    if s.is_empty() { Ok(None) } else { Ok(Some(s)) }
                } else {
                    let ty = obj
                        .get_type()
                        .name()
                        .map(|n| n.to_string())
                        .unwrap_or_else(|_| "unknown".to_string());
                    Err(PyTypeError::new_err(format!(
                        "mask must be a str or None here (got {ty})"
                    )))
                }
            }
        }
    }

    /// Resolve an optional `mask` argument when `str | Factor | None` is accepted.
    pub(crate) fn resolve_mask_any(
        &self,
        py: Python<'_>,
        mask: &OptArg<Option<Py<PyAny>>>,
    ) -> PyResult<Option<Py<PyAny>>> {
        match mask {
            OptArg::Unset => self.clone_default_mask(py),
            OptArg::Set(None) => Ok(None),
            OptArg::Set(Some(obj_py)) => {
                let obj = obj_py.bind(py);
                if let Ok(s) = obj.extract::<String>()
                    && s.is_empty()
                {
                    return Ok(None);
                }
                Ok(Some(obj_py.clone_ref(py)))
            }
        }
    }
}

pub(crate) fn from_env_inner() -> AlfarsLab {
    let clock: Box<dyn Clock> = Box::new(SystemClock::new());
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(0));
    AlfarsLab::new(
        clock,
        PersistenceStore::new(StorageHandle(0), "env".to_string()),
        audit,
    )
}
