//! Paginated query results, history, batch reports, and filter parsers for
//! declarative FactorWarehouse.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

use alfars_lab::governance::declarative_warehouse::{render_catalog_html, render_catalog_markdown};
use alfars_warehouse::declarative::{
    DeclarativeDisposition, DeclarativeFactorBatchReport, DeclarativeFactorHistory,
    DeclarativeFactorPage, DeclarativeFreshness, DeclarativeLifecycle, DeclarativeWarehouseConfig,
    FactorRole,
};

use super::records::{PyDeclarativeFactorRecord, declarative_records_to_record_batch};
use crate::arrow_bridge::{record_batch_to_pandas, record_batch_to_polars};

/// Paginated declarative FactorWarehouse query result with `.to_polars()`,
/// `.summary_table()`, and Train-only Markdown/HTML catalog export (`AF-107`).
#[pyclass(name = "DeclarativeFactorPage", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyDeclarativeFactorPage {
    pub(crate) inner: DeclarativeFactorPage,
    pub(crate) config: DeclarativeWarehouseConfig,
}

#[pymethods]
impl PyDeclarativeFactorPage {
    #[getter]
    fn records(&self) -> Vec<PyDeclarativeFactorRecord> {
        self.inner
            .records
            .iter()
            .cloned()
            .map(|inner| PyDeclarativeFactorRecord { inner })
            .collect()
    }

    #[getter]
    fn next_after_release_id(&self) -> Option<&str> {
        self.inner.next_after_release_id.as_deref()
    }

    #[getter]
    fn m_cum(&self) -> usize {
        self.inner.m_cum
    }

    #[getter]
    fn asset_class(&self) -> &str {
        &self.inner.asset_class
    }

    /// Convert records in this page to a Polars DataFrame.
    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let batch = declarative_records_to_record_batch(&self.inner.records)?;
        record_batch_to_polars(py, batch)
    }

    /// Convert records in this page to a pandas DataFrame.
    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let batch = declarative_records_to_record_batch(&self.inner.records)?;
        record_batch_to_pandas(py, batch)
    }

    /// Return a tidy Polars (default) or pandas summary table of records in this page.
    #[pyo3(signature = (*, as_polars=true))]
    fn summary_table<'py>(&self, py: Python<'py>, as_polars: bool) -> PyResult<Bound<'py, PyAny>> {
        if as_polars {
            self.to_polars(py)
        } else {
            self.to_pandas(py)
        }
    }

    /// Render a read-only Train-only Markdown catalog from this page.
    #[pyo3(signature = (*, include_graveyard=true))]
    fn to_markdown(&self, include_graveyard: bool) -> String {
        render_catalog_markdown(&self.config, &self.inner, include_graveyard, None)
    }

    /// Render a read-only Train-only static HTML catalog from this page.
    #[pyo3(signature = (*, include_graveyard=true))]
    fn to_html(&self, include_graveyard: bool) -> String {
        render_catalog_html(&self.config, &self.inner, include_graveyard, None)
    }

    fn __len__(&self) -> usize {
        self.inner.records.len()
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let list = PyList::empty(py);
        for r in &self.inner.records {
            list.append(PyDeclarativeFactorRecord { inner: r.clone() }.into_pyobject(py)?)?;
        }
        list.call_method0("__iter__")
    }

    fn __repr__(&self) -> String {
        format!(
            "DeclarativeFactorPage(asset_class={:?}, records={}, m_cum={}, has_next={})",
            self.inner.asset_class,
            self.inner.records.len(),
            self.inner.m_cum,
            self.inner.next_after_release_id.is_some(),
        )
    }
}

/// Decision history for a declarative factor release (`AF-107`).
#[pyclass(name = "DeclarativeFactorHistory", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyDeclarativeFactorHistory {
    pub(crate) inner: DeclarativeFactorHistory,
}

#[pymethods]
impl PyDeclarativeFactorHistory {
    #[getter]
    fn release_id(&self) -> &str {
        &self.inner.release_id
    }

    #[getter]
    fn records(&self) -> Vec<PyDeclarativeFactorRecord> {
        self.inner
            .records
            .iter()
            .cloned()
            .map(|inner| PyDeclarativeFactorRecord { inner })
            .collect()
    }

    #[getter]
    fn current(&self) -> PyDeclarativeFactorRecord {
        PyDeclarativeFactorRecord {
            inner: self.inner.current.clone(),
        }
    }

    #[getter]
    fn next_event_id(&self) -> Option<&str> {
        self.inner.next_event_id.as_deref()
    }

    /// Convert history events to a Polars DataFrame.
    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let batch = declarative_records_to_record_batch(&self.inner.records)?;
        record_batch_to_polars(py, batch)
    }

    /// Convert history events to a pandas DataFrame.
    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let batch = declarative_records_to_record_batch(&self.inner.records)?;
        record_batch_to_pandas(py, batch)
    }

    /// Return a tidy Polars (default) or pandas table of history events.
    #[pyo3(signature = (*, as_polars=true))]
    fn summary_table<'py>(&self, py: Python<'py>, as_polars: bool) -> PyResult<Bound<'py, PyAny>> {
        if as_polars {
            self.to_polars(py)
        } else {
            self.to_pandas(py)
        }
    }

    fn __len__(&self) -> usize {
        self.inner.records.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "DeclarativeFactorHistory(release_id={:?}, events={}, current_lifecycle={:?})",
            self.inner.release_id,
            self.inner.records.len(),
            self.inner.current.lifecycle.as_str(),
        )
    }
}

/// Batch test / policy revision report for declarative FactorWarehouse (`AF-107`).
#[pyclass(name = "DeclarativeFactorBatchReport", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyDeclarativeFactorBatchReport {
    pub(crate) inner: DeclarativeFactorBatchReport,
    pub(crate) config: DeclarativeWarehouseConfig,
}

#[pymethods]
impl PyDeclarativeFactorBatchReport {
    #[getter]
    fn family_id(&self) -> &str {
        &self.inner.family_id
    }
    #[getter]
    fn policy_id(&self) -> &str {
        &self.inner.policy_id
    }
    #[getter]
    fn trigger(&self) -> &str {
        &self.inner.trigger
    }
    #[getter]
    fn cohort_id(&self) -> Option<&str> {
        self.inner.cohort_id.as_deref()
    }
    #[getter]
    fn warehouse_batch_id(&self) -> &str {
        &self.inner.warehouse_batch_id
    }
    #[getter]
    fn eval_window(&self) -> Option<(String, String)> {
        self.inner.eval_window.clone()
    }
    #[getter]
    fn m_cum(&self) -> usize {
        self.inner.m_cum
    }
    #[getter]
    fn entries(&self) -> Vec<PyDeclarativeFactorRecord> {
        self.inner
            .entries
            .iter()
            .cloned()
            .map(|inner| PyDeclarativeFactorRecord { inner })
            .collect()
    }
    #[getter]
    fn accepted(&self) -> Vec<PyDeclarativeFactorRecord> {
        self.inner
            .entries
            .iter()
            .filter(|e| {
                matches!(
                    e.disposition,
                    Some(
                        DeclarativeDisposition::Registered
                            | DeclarativeDisposition::KeptValid
                            | DeclarativeDisposition::Revalidated
                    )
                )
            })
            .cloned()
            .map(|inner| PyDeclarativeFactorRecord { inner })
            .collect()
    }
    #[getter]
    fn rejected(&self) -> Vec<PyDeclarativeFactorRecord> {
        self.inner
            .entries
            .iter()
            .filter(|e| matches!(e.disposition, Some(DeclarativeDisposition::Rejected)))
            .cloned()
            .map(|inner| PyDeclarativeFactorRecord { inner })
            .collect()
    }
    #[getter]
    fn due(&self) -> Vec<PyDeclarativeFactorRecord> {
        self.inner
            .entries
            .iter()
            .filter(|e| {
                matches!(
                    e.disposition,
                    Some(DeclarativeDisposition::MarkedDue | DeclarativeDisposition::RemainsDue)
                )
            })
            .cloned()
            .map(|inner| PyDeclarativeFactorRecord { inner })
            .collect()
    }
    #[getter]
    fn aliases(&self) -> Vec<PyDeclarativeFactorRecord> {
        self.inner
            .entries
            .iter()
            .filter(|e| matches!(e.disposition, Some(DeclarativeDisposition::ExactAlias)))
            .cloned()
            .map(|inner| PyDeclarativeFactorRecord { inner })
            .collect()
    }
    #[getter]
    fn lifecycle_updates(&self) -> Vec<PyDeclarativeFactorRecord> {
        self.inner
            .lifecycle_updates
            .iter()
            .cloned()
            .map(|inner| PyDeclarativeFactorRecord { inner })
            .collect()
    }
    #[getter]
    fn decision_event_ids(&self) -> Vec<String> {
        self.inner.decision_event_ids.clone()
    }

    /// Convert batch entries (or lifecycle updates for policy revisions) to a Polars DataFrame.
    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let rows = if !self.inner.entries.is_empty() {
            &self.inner.entries
        } else {
            &self.inner.lifecycle_updates
        };
        let batch = declarative_records_to_record_batch(rows)?;
        record_batch_to_polars(py, batch)
    }

    /// Convert batch entries to a pandas DataFrame.
    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let rows = if !self.inner.entries.is_empty() {
            &self.inner.entries
        } else {
            &self.inner.lifecycle_updates
        };
        let batch = declarative_records_to_record_batch(rows)?;
        record_batch_to_pandas(py, batch)
    }

    /// Return a tidy Polars (default) or pandas summary table of this batch report.
    #[pyo3(signature = (*, as_polars=true))]
    fn summary_table<'py>(&self, py: Python<'py>, as_polars: bool) -> PyResult<Bound<'py, PyAny>> {
        if as_polars {
            self.to_polars(py)
        } else {
            self.to_pandas(py)
        }
    }

    /// Render a read-only Train-only Markdown summary of this batch.
    #[pyo3(signature = (*, include_graveyard=true))]
    fn to_markdown(&self, include_graveyard: bool) -> String {
        let rows = if !self.inner.entries.is_empty() {
            self.inner.entries.clone()
        } else {
            self.inner.lifecycle_updates.clone()
        };
        let page = DeclarativeFactorPage {
            records: rows,
            next_after_release_id: None,
            m_cum: self.inner.m_cum,
            asset_class: self.config.asset_class.clone(),
        };
        render_catalog_markdown(&self.config, &page, include_graveyard, None)
    }

    /// Render a read-only Train-only static HTML summary of this batch.
    #[pyo3(signature = (*, include_graveyard=true))]
    fn to_html(&self, include_graveyard: bool) -> String {
        let rows = if !self.inner.entries.is_empty() {
            self.inner.entries.clone()
        } else {
            self.inner.lifecycle_updates.clone()
        };
        let page = DeclarativeFactorPage {
            records: rows,
            next_after_release_id: None,
            m_cum: self.inner.m_cum,
            asset_class: self.config.asset_class.clone(),
        };
        render_catalog_html(&self.config, &page, include_graveyard, None)
    }

    fn __repr__(&self) -> String {
        let accepted = self
            .inner
            .entries
            .iter()
            .filter(|e| {
                matches!(
                    e.disposition,
                    Some(
                        DeclarativeDisposition::Registered
                            | DeclarativeDisposition::KeptValid
                            | DeclarativeDisposition::Revalidated
                    )
                )
            })
            .count();
        let rejected = self
            .inner
            .entries
            .iter()
            .filter(|e| matches!(e.disposition, Some(DeclarativeDisposition::Rejected)))
            .count();
        let aliases = self
            .inner
            .entries
            .iter()
            .filter(|e| matches!(e.disposition, Some(DeclarativeDisposition::ExactAlias)))
            .count();
        format!(
            "DeclarativeFactorBatchReport(trigger={:?}, entries={}, accepted={}, rejected={}, \
             aliases={}, m_cum={})",
            self.inner.trigger,
            self.inner.entries.len(),
            accepted,
            rejected,
            aliases,
            self.inner.m_cum,
        )
    }
}

pub(crate) fn parse_lifecycle_filter(raw: &str) -> PyResult<Option<DeclarativeLifecycle>> {
    DeclarativeLifecycle::parse_filter(raw).map_err(|e| PyValueError::new_err(e.to_string()))
}

pub(crate) fn parse_freshness_filter(raw: &str) -> PyResult<Option<DeclarativeFreshness>> {
    DeclarativeFreshness::parse_filter(raw).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Resolve status-aware default freshness filter (`AF-122`):
/// - Explicit `freshness` (including `"any"`) is always honored verbatim.
/// - `freshness=None` defaults to `"valid"` when `status == "registered"` and `"any"` otherwise
///   (so graveyard queries like `status="rejected"` / `"invalidated"` / `"retired"` / `"any"`
///   are never silently emptied by a `"valid"` filter).
pub(crate) fn resolve_default_freshness<'a>(status: &str, freshness: Option<&'a str>) -> &'a str {
    if let Some(f) = freshness {
        return f;
    }
    match status.trim() {
        "registered" => "valid",
        _ => "any",
    }
}

pub(crate) fn parse_opt_role(raw: Option<&str>) -> PyResult<Option<FactorRole>> {
    match raw {
        None => Ok(None),
        Some(r) => FactorRole::parse(r)
            .map(Some)
            .map_err(|e| PyValueError::new_err(e.to_string())),
    }
}
