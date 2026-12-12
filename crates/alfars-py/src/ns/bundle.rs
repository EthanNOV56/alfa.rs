//! Native Rust `BundleNS` (`lab.bundle`).
//!
//! All paths (`destination`, `source`) are forwarded raw to `alfars_lab` with
//! zero tilde expansion, resolution, or canonicalization policy in PyO3.

use alfars_lab::legacy::research_bundle_legacy::{LegacyLabBundleExt, ResearchBundleRootRecord};
use pyo3::prelude::*;

use crate::backtest_records::{PyBacktestRunRecord, PyBacktestRunRecordInner};
use crate::bundle::{
    PyResearchBundleImportReceipt, PyResearchBundleManifest, PyResearchBundleRoot,
};
use crate::conversions::{lab_err, positive_usize_arg, research_bundle_limits_from_py};
use crate::lab::{PyLab, checked_lab};
use crate::opt::PyOptRun;
use crate::strat::PyStrat;

/// Typed durable `ResearchBundle` handoff; all policy remains in Rust.
#[pyclass(name = "BundleNS")]
pub struct PyBundleNS {
    pub(crate) lab: Py<PyLab>,
}

#[pymethods]
impl PyBundleNS {
    #[pyo3(signature = (roots, destination, *, max_roots, max_entries, max_edges, max_code_hashes, max_depth, max_name_bytes, max_manifest_bytes, max_blob_bytes, max_archive_bytes, max_payload_bytes, max_task_allocation_bytes))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python BundleNS export/import limits signature"
    )]
    fn export(
        &self,
        py: Python<'_>,
        roots: Vec<PyResearchBundleRoot>,
        destination: &Bound<'_, PyAny>,
        max_roots: &Bound<'_, PyAny>,
        max_entries: &Bound<'_, PyAny>,
        max_edges: &Bound<'_, PyAny>,
        max_code_hashes: &Bound<'_, PyAny>,
        max_depth: &Bound<'_, PyAny>,
        max_name_bytes: &Bound<'_, PyAny>,
        max_manifest_bytes: &Bound<'_, PyAny>,
        max_blob_bytes: &Bound<'_, PyAny>,
        max_archive_bytes: &Bound<'_, PyAny>,
        max_payload_bytes: &Bound<'_, PyAny>,
        max_task_allocation_bytes: &Bound<'_, PyAny>,
    ) -> PyResult<PyResearchBundleManifest> {
        let roots = roots.into_iter().map(|root| root.inner).collect::<Vec<_>>();
        let destination = destination.extract::<std::path::PathBuf>()?;
        let limits = research_bundle_limits_from_py(
            max_roots,
            max_entries,
            max_edges,
            max_code_hashes,
            max_depth,
            max_name_bytes,
            max_manifest_bytes,
            max_blob_bytes,
            max_archive_bytes,
            max_payload_bytes,
            max_task_allocation_bytes,
        )?;
        let lab_ref = self.lab.borrow(py);
        let lab = checked_lab(&lab_ref.inner)?;
        Ok(PyResearchBundleManifest {
            inner: lab
                .export_research_bundle(&roots, &destination, &limits)
                .map_err(lab_err)?,
        })
    }

    #[pyo3(signature = (source, *, max_roots, max_entries, max_edges, max_code_hashes, max_depth, max_name_bytes, max_manifest_bytes, max_blob_bytes, max_archive_bytes, max_payload_bytes, max_task_allocation_bytes))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python BundleNS export/import limits signature"
    )]
    fn import_file(
        &self,
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        max_roots: &Bound<'_, PyAny>,
        max_entries: &Bound<'_, PyAny>,
        max_edges: &Bound<'_, PyAny>,
        max_code_hashes: &Bound<'_, PyAny>,
        max_depth: &Bound<'_, PyAny>,
        max_name_bytes: &Bound<'_, PyAny>,
        max_manifest_bytes: &Bound<'_, PyAny>,
        max_blob_bytes: &Bound<'_, PyAny>,
        max_archive_bytes: &Bound<'_, PyAny>,
        max_payload_bytes: &Bound<'_, PyAny>,
        max_task_allocation_bytes: &Bound<'_, PyAny>,
    ) -> PyResult<PyResearchBundleImportReceipt> {
        let source = source.extract::<std::path::PathBuf>()?;
        let limits = research_bundle_limits_from_py(
            max_roots,
            max_entries,
            max_edges,
            max_code_hashes,
            max_depth,
            max_name_bytes,
            max_manifest_bytes,
            max_blob_bytes,
            max_archive_bytes,
            max_payload_bytes,
            max_task_allocation_bytes,
        )?;
        let lab_ref = self.lab.borrow(py);
        let lab = checked_lab(&lab_ref.inner)?;
        Ok(PyResearchBundleImportReceipt {
            inner: lab
                .import_research_bundle(&source, &limits)
                .map_err(lab_err)?,
        })
    }

    #[pyo3(signature = (bundle_id, *, max_artifact_bytes, max_task_allocation_bytes))]
    fn manifest(
        &self,
        py: Python<'_>,
        bundle_id: &str,
        max_artifact_bytes: &Bound<'_, PyAny>,
        max_task_allocation_bytes: &Bound<'_, PyAny>,
    ) -> PyResult<PyResearchBundleManifest> {
        let max_artifact_bytes = positive_usize_arg("max_artifact_bytes", max_artifact_bytes)?;
        let max_task_allocation_bytes =
            positive_usize_arg("max_task_allocation_bytes", max_task_allocation_bytes)?;
        let lab_ref = self.lab.borrow(py);
        let lab = checked_lab(&lab_ref.inner)?;
        Ok(PyResearchBundleManifest {
            inner: lab
                .research_bundle_manifest(bundle_id, max_artifact_bytes, max_task_allocation_bytes)
                .map_err(lab_err)?,
        })
    }

    #[pyo3(signature = (manifest, root, *, max_artifact_bytes, max_task_allocation_bytes))]
    fn reopen(
        &self,
        py: Python<'_>,
        manifest: PyResearchBundleManifest,
        root: PyResearchBundleRoot,
        max_artifact_bytes: &Bound<'_, PyAny>,
        max_task_allocation_bytes: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let max_artifact_bytes = positive_usize_arg("max_artifact_bytes", max_artifact_bytes)?;
        let max_task_allocation_bytes =
            positive_usize_arg("max_task_allocation_bytes", max_task_allocation_bytes)?;
        let lab_ref = self.lab.borrow(py);
        let record = checked_lab(&lab_ref.inner)?
            .reopen_research_bundle_root(
                &manifest.inner,
                &root.inner,
                max_artifact_bytes,
                max_task_allocation_bytes,
            )
            .map_err(lab_err)?;
        let value = match record {
            ResearchBundleRootRecord::StratRun(inner) => {
                Bound::new(py, PyStrat { inner })?.into_any()
            }
            ResearchBundleRootRecord::OptRun(inner) => {
                Bound::new(py, PyOptRun { inner })?.into_any()
            }
            ResearchBundleRootRecord::AccountBacktest(inner) => Bound::new(
                py,
                PyBacktestRunRecord {
                    inner: PyBacktestRunRecordInner::Account(Box::new(inner)),
                },
            )?
            .into_any(),
        };
        Ok(value.unbind())
    }

    fn __repr__(&self) -> &'static str {
        "BundleNS()"
    }
}
