//! Standalone read-only `FactorWarehouse` handle and `FactorBoardServer` HTTP
//! server lifecycle wrapper.

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyType};

use alfars_lab::governance::declarative_warehouse::{
    corr_matrix_report, render_catalog_html, render_catalog_markdown,
};
use alfars_lab::governance::factor_board::{FactorBoardConfig, FactorBoardServer};
use alfars_warehouse::declarative::DeclarativeFactorWarehouse;

use super::candidate::{
    PyFactorCandidate, alias_record_to_py_candidate, map_declarative_readonly_err,
    map_readonly_warehouse_err, resolve_store_dir_arg,
};
use super::records::{PyDeclarativeFactorRecord, family_policy_to_py};
use super::reports::{
    PyDeclarativeFactorHistory, PyDeclarativeFactorPage, parse_freshness_filter,
    parse_lifecycle_filter, parse_opt_role, resolve_default_freshness,
};
use crate::ns::PyFactorCorrMatrix;

/// Running handle to the local read-only interactive Factor Board HTTP server (`AF-113`).
///
/// Supports context-manager usage (``with FactorWarehouse.serve(..., background=True) as srv:``)
/// and cleanly shuts down its background listener thread on ``stop()`` or drop.
#[pyclass(name = "FactorBoardServer")]
pub(crate) struct PyFactorBoardServer {
    inner: Mutex<Option<FactorBoardServer>>,
    host: String,
    port: u16,
    url: String,
    store_dir: PathBuf,
}

impl Drop for PyFactorBoardServer {
    fn drop(&mut self) {
        let mut pending = self.inner.lock().ok().and_then(|mut guard| guard.take());
        if pending.is_some() {
            let _ = Python::try_attach(|py| {
                if let Some(srv) = pending.take() {
                    py.detach(move || srv.stop());
                }
            });
            if let Some(srv) = pending {
                srv.stop();
            }
        }
    }
}

impl PyFactorBoardServer {
    fn from_running(server: FactorBoardServer) -> Self {
        let host = server.host().to_string();
        let port = server.port();
        let url = server.url();
        let store_dir = server.store_dir().to_path_buf();
        Self {
            inner: Mutex::new(Some(server)),
            host,
            port,
            url,
            store_dir,
        }
    }
}

#[pymethods]
impl PyFactorBoardServer {
    /// Base HTTP URL where the local Factor Board is listening (e.g. ``http://127.0.0.1:8765/``).
    #[getter]
    fn url(&self) -> &str {
        &self.url
    }

    /// Configured bind host address.
    #[getter]
    fn host(&self) -> &str {
        &self.host
    }

    /// Actual bound TCP port (resolves OS-assigned ephemeral port when started with ``port=0``).
    #[getter]
    fn port(&self) -> u16 {
        self.port
    }

    /// Root warehouse store directory served by this Factor Board instance.
    #[getter]
    fn store_dir(&self) -> String {
        self.store_dir.to_string_lossy().to_string()
    }

    /// Return ``True`` while the background HTTP accept loop is running.
    #[getter]
    fn is_running(&self) -> bool {
        match self.inner.lock() {
            Ok(guard) => guard.as_ref().is_some_and(FactorBoardServer::is_running),
            Err(_) => false,
        }
    }

    /// Idempotently stop the local Factor Board HTTP server and join its listener thread.
    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        let taken = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("FactorBoardServer lock poisoned"))?;
            guard.take()
        };
        if let Some(srv) = taken {
            py.detach(move || srv.stop());
        }
        Ok(())
    }

    /// Enter the context manager and return this running server handle.
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// Exit the context manager, stopping the server cleanly without suppressing exceptions.
    fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.stop(py)?;
        Ok(false)
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorBoardServer(url={:?}, store_dir={:?}, is_running={})",
            self.url,
            self.store_dir.to_string_lossy(),
            self.is_running(),
        )
    }
}

/// Standalone read-only handle to a persisted declarative FactorWarehouse (`AF-111`, `AF-113`).
///
/// Opens persisted warehouse JSON artifacts directly without instantiating ``AlfarsLab``
/// or touching raw market Parquet data. Write operations (``reserve``, ``test_batch``,
/// ``revise_policy``) are intentionally absent.
#[pyclass(name = "FactorWarehouse")]
pub(crate) struct PyFactorWarehouse {
    inner: DeclarativeFactorWarehouse,
}

#[pymethods]
impl PyFactorWarehouse {
    /// Open an existing declarative factor warehouse in standalone read-only mode.
    ///
    /// When ``store_dir`` is ``None``, resolves ``ALFARS_WAREHOUSE_DIR`` from the environment.
    /// Fails closed with ``FileNotFoundError`` if the directory or asset warehouse does not exist.
    #[classmethod]
    #[pyo3(signature = (store_dir=None, *, asset_class="default"))]
    fn open_readonly(
        _cls: &Bound<'_, PyType>,
        store_dir: Option<&Bound<'_, PyAny>>,
        asset_class: &str,
    ) -> PyResult<Self> {
        let dir = resolve_store_dir_arg(store_dir)?;
        if !dir.exists() {
            return Err(PyFileNotFoundError::new_err(format!(
                "FactorWarehouse store_dir does not exist: {}",
                dir.display()
            )));
        }
        if !dir.is_dir() {
            return Err(PyValueError::new_err(format!(
                "FactorWarehouse store_dir is not a directory: {}",
                dir.display()
            )));
        }
        let inner = DeclarativeFactorWarehouse::open_readonly(dir, asset_class)
            .map_err(map_declarative_readonly_err)?;
        Ok(Self { inner })
    }

    /// Discover all asset-class subdirectories under ``store_dir`` containing a persisted warehouse.
    ///
    /// When ``store_dir`` is ``None``, resolves ``ALFARS_WAREHOUSE_DIR`` from the environment.
    #[classmethod]
    #[pyo3(signature = (store_dir=None))]
    fn list_asset_classes(
        _cls: &Bound<'_, PyType>,
        store_dir: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<String>> {
        let dir = resolve_store_dir_arg(store_dir)?;
        if !dir.exists() {
            return Err(PyFileNotFoundError::new_err(format!(
                "FactorWarehouse store_dir does not exist: {}",
                dir.display()
            )));
        }
        if !dir.is_dir() {
            return Err(PyValueError::new_err(format!(
                "FactorWarehouse store_dir is not a directory: {}",
                dir.display()
            )));
        }
        DeclarativeFactorWarehouse::list_asset_classes(&dir).map_err(map_declarative_readonly_err)
    }

    /// Launch the local read-only interactive Factor Board HTTP server (`AF-113`).
    ///
    /// When ``background=True``, returns a running :class:`FactorBoardServer` handle immediately.
    /// When ``background=False``, blocks until interrupted (``Ctrl-C``) and stops cleanly.
    #[classmethod]
    #[pyo3(signature = (
        store_dir=None,
        *,
        host="127.0.0.1",
        port=8765,
        asset_class=None,
        open_browser=false,
        background=false
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches public Python FactorWarehouse.serve HTTP launcher kwargs"
    )]
    fn serve(
        cls: &Bound<'_, PyType>,
        store_dir: Option<&Bound<'_, PyAny>>,
        host: &str,
        port: u16,
        asset_class: Option<String>,
        open_browser: bool,
        background: bool,
    ) -> PyResult<PyFactorBoardServer> {
        let py = cls.py();
        let dir = resolve_store_dir_arg(store_dir)?;
        if !dir.exists() {
            return Err(PyFileNotFoundError::new_err(format!(
                "FactorWarehouse store_dir does not exist: {}",
                dir.display()
            )));
        }
        if !dir.is_dir() {
            return Err(PyValueError::new_err(format!(
                "FactorWarehouse store_dir is not a directory: {}",
                dir.display()
            )));
        }
        let server = FactorBoardServer::start(FactorBoardConfig {
            store_dir: dir,
            host: host.to_string(),
            port,
            default_asset_class: asset_class,
        })
        .map_err(map_readonly_warehouse_err)?;

        if open_browser && let Ok(wb) = py.import("webbrowser") {
            let _opened = wb.call_method1("open", (server.url(),)).is_ok();
        }

        if background {
            return Ok(PyFactorBoardServer::from_running(server));
        }

        while server.is_running() {
            py.detach(|| std::thread::sleep(Duration::from_millis(100)));
            if let Err(err) = py.check_signals() {
                py.detach(move || server.stop());
                return Err(err);
            }
        }
        Ok(PyFactorBoardServer::from_running(server))
    }

    /// Root directory backing this warehouse store.
    #[getter]
    fn store_dir(&self) -> String {
        self.inner.config().store_dir.to_string_lossy().to_string()
    }

    /// Asset-class namespace opened by this read-only warehouse handle.
    #[getter]
    fn asset_class(&self) -> &str {
        &self.inner.config().asset_class
    }

    /// Always ``True`` for standalone read-only warehouse handles.
    #[getter]
    fn read_only(&self) -> bool {
        self.inner.is_read_only()
    }

    /// List persisted factor records filtered by status, freshness, family, tags, role, pillar, and search text.
    ///
    /// When `freshness=None`, defaults to `"valid"` for `status="registered"` and `"any"` for
    /// non-registered / wildcard statuses (`"rejected"`, `"invalidated"`, `"retired"`, `"any"`,
    /// or `None`) (`AF-122`).
    #[pyo3(signature = (
        status=Some("registered"),
        freshness=None,
        family_id=None,
        tags=None,
        role=None,
        pillar=None,
        search=None,
        after_release_id=None,
        limit=100
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches public Python FactorWarehouse.list multi-axis filter signature"
    )]
    fn list(
        &self,
        status: Option<&str>,
        freshness: Option<&str>,
        family_id: Option<String>,
        tags: Option<Vec<String>>,
        role: Option<&str>,
        pillar: Option<String>,
        search: Option<String>,
        after_release_id: Option<String>,
        limit: usize,
    ) -> PyResult<PyDeclarativeFactorPage> {
        let eff_status = status.unwrap_or("any").trim();
        let eff_freshness = resolve_default_freshness(eff_status, freshness);
        parse_lifecycle_filter(eff_status)?;
        parse_freshness_filter(eff_freshness)?;
        let parsed_role = parse_opt_role(role)?;
        let mut norm_tags = tags.unwrap_or_default();
        if norm_tags.iter().any(|t| t.trim().is_empty()) {
            return Err(PyValueError::new_err("tags must be non-empty strings"));
        }
        norm_tags.sort_unstable();
        norm_tags.dedup();
        let tags_opt = if norm_tags.is_empty() {
            None
        } else {
            Some(norm_tags.as_slice())
        };
        let page = self
            .inner
            .list_filtered(
                eff_status,
                eff_freshness,
                family_id.as_deref(),
                tags_opt,
                parsed_role,
                pillar.as_deref(),
                search.as_deref(),
                after_release_id.as_deref(),
                limit,
            )
            .map_err(map_declarative_readonly_err)?;
        Ok(PyDeclarativeFactorPage {
            inner: page,
            config: self.inner.config().clone(),
        })
    }

    /// Fetch the current persisted record for ``release_id``.
    fn get(&self, release_id: String) -> PyResult<PyDeclarativeFactorRecord> {
        let rec = self
            .inner
            .get(&release_id)
            .map_err(map_declarative_readonly_err)?;
        Ok(PyDeclarativeFactorRecord { inner: rec })
    }

    /// Fetch paginated chronological decision history for ``release_id``.
    #[pyo3(signature = (release_id, after_event_id=None, limit=100))]
    fn history(
        &self,
        release_id: String,
        after_event_id: Option<String>,
        limit: usize,
    ) -> PyResult<PyDeclarativeFactorHistory> {
        let hist = self
            .inner
            .history(&release_id, after_event_id.as_deref(), limit)
            .map_err(map_declarative_readonly_err)?;
        Ok(PyDeclarativeFactorHistory { inner: hist })
    }

    /// Fetch synonym aliases registered under ``release_id``.
    #[pyo3(signature = (release_id, after_candidate_id=None, limit=100))]
    fn aliases(
        &self,
        release_id: String,
        after_candidate_id: Option<String>,
        limit: usize,
    ) -> PyResult<Vec<PyFactorCandidate>> {
        let aliases = self
            .inner
            .aliases(&release_id, after_candidate_id.as_deref(), limit)
            .map_err(map_declarative_readonly_err)?;
        Ok(aliases
            .into_iter()
            .map(alias_record_to_py_candidate)
            .collect())
    }

    /// Return a read-only overview summary dict for this asset-class warehouse.
    fn summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let s = self.inner.summary().map_err(map_declarative_readonly_err)?;
        let out = PyDict::new(py);
        out.set_item("asset_class", &s.asset_class)?;
        out.set_item("is_val_max_date", s.is_val_max_date.as_deref())?;
        let policies = PyList::empty(py);
        for pol in &s.active_policies {
            policies.append(family_policy_to_py(py, pol)?)?;
        }
        out.set_item("active_policies", policies)?;
        out.set_item("m_cum", s.m_cum)?;
        out.set_item("admitted_alpha_count", s.admitted_alpha_count)?;
        out.set_item("admitted_context_count", s.admitted_context_count)?;
        out.set_item("graveyard_count", s.graveyard_count)?;
        out.set_item("total_releases", s.total_releases)?;
        out.set_item("last_updated_micros", s.last_updated_micros)?;
        out.set_item("last_updated_iso", s.last_updated_iso.as_deref())?;
        Ok(out.into_any().unbind())
    }

    /// Return the persisted Train-only pairwise Spearman correlation matrix without loading market data.
    ///
    /// Returns ``None`` if no correlation snapshot exists or fewer than two factors match the filter.
    #[pyo3(signature = (*, role=Some("alpha"), status="registered"))]
    fn corr_matrix(
        &self,
        role: Option<&str>,
        status: &str,
    ) -> PyResult<Option<PyFactorCorrMatrix>> {
        parse_lifecycle_filter(status)?;
        let parsed_role = parse_opt_role(role)?;
        let maybe_rep = corr_matrix_report(&self.inner, parsed_role, status)
            .map_err(map_readonly_warehouse_err)?;
        Ok(maybe_rep.map(|inner| PyFactorCorrMatrix { inner }))
    }

    /// Render a read-only Train-only Markdown or HTML catalog over filtered persisted factors.
    #[pyo3(signature = (
        format="markdown",
        *,
        status="registered",
        freshness="valid",
        family_id=None,
        tags=None,
        role=None,
        pillar=None,
        search=None,
        title=None
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches public Python FactorWarehouse.export_catalog filter and rendering kwargs"
    )]
    fn export_catalog(
        &self,
        format: &str,
        status: &str,
        freshness: &str,
        family_id: Option<String>,
        tags: Option<Vec<String>>,
        role: Option<&str>,
        pillar: Option<String>,
        search: Option<String>,
        title: Option<String>,
    ) -> PyResult<String> {
        if !matches!(format, "markdown" | "md" | "html") {
            return Err(PyValueError::new_err(format!(
                "export_catalog format must be 'markdown', 'md', or 'html' (got {format:?})"
            )));
        }
        parse_lifecycle_filter(status)?;
        parse_freshness_filter(freshness)?;
        let parsed_role = parse_opt_role(role)?;
        let mut norm_tags = tags.unwrap_or_default();
        if norm_tags.iter().any(|t| t.trim().is_empty()) {
            return Err(PyValueError::new_err("tags must be non-empty strings"));
        }
        norm_tags.sort_unstable();
        norm_tags.dedup();
        let tags_opt = if norm_tags.is_empty() {
            None
        } else {
            Some(norm_tags.as_slice())
        };
        let page = self
            .inner
            .list_filtered(
                status,
                freshness,
                family_id.as_deref(),
                tags_opt,
                parsed_role,
                pillar.as_deref(),
                search.as_deref(),
                None,
                usize::MAX,
            )
            .map_err(map_declarative_readonly_err)?;
        let mut render_cfg = self.inner.config().clone();
        if let Ok(summary) = self.inner.summary() {
            if summary.is_val_max_date.is_some() {
                render_cfg.is_val_max_date = summary.is_val_max_date;
            }
            if let Some(latest_policy) = summary
                .active_policies
                .iter()
                .max_by_key(|p| p.updated_at_micros)
            {
                render_cfg.fdr_method = latest_policy.fdr_method.clone();
                render_cfg.fdr_alpha = latest_policy.fdr_alpha;
                render_cfg.minimum_effect = latest_policy.minimum_effect;
                render_cfg.desired_power = latest_policy.desired_power;
                render_cfg.min_monotonicity = latest_policy.min_monotonicity;
                render_cfg.min_coverage = latest_policy.min_coverage;
                render_cfg.min_finite_ratio = latest_policy.min_finite_ratio;
                render_cfg.require_truncation_audit = latest_policy.require_truncation_audit;
            }
        }
        let include_graveyard = matches!(status.trim(), "any" | "rejected");
        if format == "html" {
            Ok(render_catalog_html(
                &render_cfg,
                &page,
                include_graveyard,
                title.as_deref(),
            ))
        } else {
            Ok(render_catalog_markdown(
                &render_cfg,
                &page,
                include_graveyard,
                title.as_deref(),
            ))
        }
    }

    /// Check the underlying persisted state file and reload from disk if modified.
    ///
    /// Returns ``True`` when fresh state was loaded from disk, ``False`` if unchanged.
    fn reload(&self) -> PyResult<bool> {
        self.inner.reload().map_err(map_declarative_readonly_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorWarehouse(store_dir={:?}, asset_class={:?}, read_only={})",
            self.inner.config().store_dir.to_string_lossy(),
            self.inner.config().asset_class,
            self.inner.is_read_only(),
        )
    }
}
