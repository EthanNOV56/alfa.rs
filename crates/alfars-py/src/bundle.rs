use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyType;

use super::backtest_records::{PyBacktestRunRecord, PyBacktestRunRecordInner};
use super::opt::PyOptRun;
use super::strat::PyStrat;

#[pyclass(name = "ResearchPackage", from_py_object)]
#[derive(Clone)]
pub struct PyResearchPackage {
    pub inner: alfars_lab::package::ResearchPackage,
}

#[pymethods]
impl PyResearchPackage {
    #[getter]
    fn package_id(&self) -> String {
        self.inner.package_id.clone()
    }
    #[getter]
    fn version(&self) -> String {
        self.inner.version.clone()
    }
    #[getter]
    fn author(&self) -> String {
        self.inner.author.clone()
    }
    fn to_json(&self) -> String {
        serde_json::to_string(&self.inner).unwrap_or_else(|_| "{}".into())
    }
}

#[pyclass(name = "ResearchBundleRoot", from_py_object)]
#[derive(Clone)]
pub struct PyResearchBundleRoot {
    pub(super) inner: alfars_lab::ResearchBundleRoot,
}

#[pymethods]
impl PyResearchBundleRoot {
    #[classmethod]
    fn strat_run(_cls: &Bound<'_, PyType>, value: PyStrat) -> Self {
        Self {
            inner: alfars_lab::ResearchBundleRoot::from_strat(&value.inner),
        }
    }

    #[classmethod]
    fn opt_run(_cls: &Bound<'_, PyType>, value: PyOptRun) -> Self {
        Self {
            inner: alfars_lab::ResearchBundleRoot::from_opt(&value.inner),
        }
    }

    #[classmethod]
    fn account_backtest(_cls: &Bound<'_, PyType>, value: PyBacktestRunRecord) -> PyResult<Self> {
        match value.inner {
            PyBacktestRunRecordInner::Account(value) => Ok(Self {
                inner: alfars_lab::ResearchBundleRoot::from_account_backtest(&value),
            }),
            PyBacktestRunRecordInner::Legacy(_) => Err(PyValueError::new_err(
                "ResearchBundleRoot.account_backtest requires an account-kind T3 result",
            )),
        }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match &self.inner {
            alfars_lab::ResearchBundleRoot::StratRun { .. } => "strat_run",
            alfars_lab::ResearchBundleRoot::OptRun { .. } => "opt_run",
            alfars_lab::ResearchBundleRoot::AccountBacktest { .. } => "account_backtest",
        }
    }

    #[getter]
    fn id(&self) -> String {
        match &self.inner {
            alfars_lab::ResearchBundleRoot::StratRun { fingerprint } => fingerprint.clone(),
            alfars_lab::ResearchBundleRoot::OptRun { id } => id.as_str().to_string(),
            alfars_lab::ResearchBundleRoot::AccountBacktest { id } => id.as_str().to_string(),
        }
    }
}

#[pyclass(name = "ResearchBundleManifest", from_py_object)]
#[derive(Clone)]
pub struct PyResearchBundleManifest {
    pub(super) inner: alfars_lab::ResearchBundleManifest,
}

#[pymethods]
impl PyResearchBundleManifest {
    #[getter]
    fn bundle_id(&self) -> String {
        self.inner.bundle_id.clone()
    }

    #[getter]
    fn format(&self) -> String {
        self.inner.format.clone()
    }

    #[getter]
    fn format_version(&self) -> u16 {
        self.inner.format_version
    }

    #[getter]
    fn media_type(&self) -> String {
        self.inner.media_type.clone()
    }

    #[getter]
    fn composition(&self) -> &'static str {
        match self.inner.composition {
            alfars_lab::ResearchBundleComposition::ComposedIndependentEvidence => {
                "composed_independent_evidence"
            }
        }
    }

    #[getter]
    fn operating_system(&self) -> &'static str {
        match self.inner.producer.operating_system {
            alfars_lab::ResearchBundleOperatingSystem::Linux => "linux",
        }
    }

    #[getter]
    fn architecture(&self) -> &'static str {
        match self.inner.producer.architecture {
            alfars_lab::ResearchBundleArchitecture::X86_64 => "x86_64",
            alfars_lab::ResearchBundleArchitecture::Aarch64 => "aarch64",
        }
    }

    #[getter]
    fn execution_target(&self) -> &'static str {
        match self.inner.producer.execution_target {
            alfars_lab::ResearchBundleExecutionTarget::Cpu => "cpu",
        }
    }

    #[getter]
    fn pointer_width_bits(&self) -> u16 {
        self.inner.producer.pointer_width_bits
    }

    #[getter]
    fn endianness(&self) -> &'static str {
        match self.inner.producer.endianness {
            alfars_lab::ResearchBundleEndianness::Little => "little",
            alfars_lab::ResearchBundleEndianness::Big => "big",
        }
    }

    #[getter]
    fn roots(&self) -> Vec<PyResearchBundleRoot> {
        self.inner
            .roots
            .iter()
            .cloned()
            .map(|inner| PyResearchBundleRoot { inner })
            .collect()
    }

    #[getter]
    fn owner_count(&self) -> usize {
        self.inner.owners.len()
    }

    #[getter]
    fn edge_count(&self) -> usize {
        self.inner.edges.len()
    }

    #[getter]
    fn code_hash_count(&self) -> usize {
        self.inner.code_hashes.len()
    }

    #[getter]
    fn blob_count(&self) -> u64 {
        self.inner.blob_count
    }

    #[getter]
    fn payload_bytes(&self) -> u64 {
        self.inner.payload_bytes
    }
}

#[pyclass(name = "ResearchBundleImportReceipt", from_py_object)]
#[derive(Clone)]
pub struct PyResearchBundleImportReceipt {
    pub(super) inner: alfars_lab::ResearchBundleImportReceipt,
}

#[pymethods]
impl PyResearchBundleImportReceipt {
    #[getter]
    fn bundle_id(&self) -> String {
        self.inner.bundle_id.clone()
    }

    #[getter]
    fn manifest_sha256(&self) -> String {
        self.inner.manifest_sha256.clone()
    }

    #[getter]
    fn roots(&self) -> Vec<PyResearchBundleRoot> {
        self.inner
            .roots
            .iter()
            .cloned()
            .map(|inner| PyResearchBundleRoot { inner })
            .collect()
    }

    #[getter]
    fn inserted_owners(&self) -> u64 {
        self.inner.inserted_owners
    }

    #[getter]
    fn reused_owners(&self) -> u64 {
        self.inner.reused_owners
    }

    #[getter]
    fn verified_blobs(&self) -> u64 {
        self.inner.verified_blobs
    }

    #[getter]
    fn payload_bytes(&self) -> u64 {
        self.inner.payload_bytes
    }
}
