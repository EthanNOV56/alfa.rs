//! PyO3 surface for declarative, asset-agnostic FactorWarehouse (`AF-107`, `AF-111`, `AF-112`, `AF-113`).
//!
//! Exposes:
//! - `FactorWarehouseConfig` (mirroring `TrialLedgerConfig` with `ALFARS_WAREHOUSE_DIR` resolution)
//! - `FactorWarehouse` (standalone read-only handle + `.serve(...)` Factor Board launcher)
//! - `FactorBoardServer` (local read-only HTTP Factor Board handle with context-manager lifecycle)
//! - `DeclarativeFactorRecord` (including Train-only diagnostic payloads)
//! - `DeclarativeFactorPage` (`.to_polars()`, `.to_pandas()`, `.summary_table()`, `.to_markdown()`, `.to_html()`)
//! - `DeclarativeFactorBatchReport` (`.to_polars()`, `.to_pandas()`, `.summary_table()`, `.to_markdown()`, `.to_html()`)
//! - `DeclarativeFactorHistory` (`.to_polars()`, `.to_pandas()`, `.summary_table()`)

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow::array::{ArrayRef, BooleanArray, Float64Array, StringArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use pyo3::exceptions::{
    PyFileNotFoundError, PyPermissionError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyType};

use alfars_lab::LabError;
use alfars_lab::governance::declarative_warehouse::{
    corr_matrix_report, render_catalog_html, render_catalog_markdown,
};
use alfars_lab::governance::factor_board::{FactorBoardConfig, FactorBoardServer};
use alfars_warehouse::declarative::{
    DeclarativeAliasRecord, DeclarativeCandidateInput, DeclarativeDisposition,
    DeclarativeFactorBatchReport, DeclarativeFactorHistory, DeclarativeFactorPage,
    DeclarativeFactorRecord, DeclarativeFactorWarehouse, DeclarativeFamilyPolicy,
    DeclarativeFreshness, DeclarativeLifecycle, DeclarativeOosVerdict, DeclarativePowerStatus,
    DeclarativeReservation, DeclarativeWarehouseConfig, DeclarativeWarehouseError,
    DistributionSummaryPayload, FactorRole, IcDecayHorizonStats, NearestPeerEntry,
    QuantileProfilePayload, YearlyIcStats,
};

use crate::arrow_bridge::{record_batch_to_pandas, record_batch_to_polars};
use crate::conversions::{expand_tilde, lab_err, normalize_naive_date};
use crate::ns::PyFactorCorrMatrix;

pub(crate) const UNBOUND_WAREHOUSE_MSG: &str = "FactorWarehouse is not configured on this lab; \
    call lab.configure_factor_warehouse(store_dir, asset_class=...) first";

pub(crate) fn map_warehouse_err(err: impl Into<LabError>) -> PyErr {
    match err.into() {
        LabError::Lookahead { detail } => crate::LookaheadError::new_err(detail),
        other => lab_err(other),
    }
}

fn map_declarative_readonly_err(err: DeclarativeWarehouseError) -> PyErr {
    match err {
        DeclarativeWarehouseError::NotFound(msg) => PyFileNotFoundError::new_err(msg),
        DeclarativeWarehouseError::InvalidInput(msg) => PyValueError::new_err(msg),
        DeclarativeWarehouseError::Lookahead(detail) => crate::LookaheadError::new_err(detail),
        DeclarativeWarehouseError::ReadOnlyViolation(msg) => PyPermissionError::new_err(msg),
        DeclarativeWarehouseError::Storage(msg) => crate::AlfarsError::new_err(msg),
    }
}

fn map_readonly_warehouse_err(err: impl Into<LabError>) -> PyErr {
    match err.into() {
        LabError::Lookahead { detail } => crate::LookaheadError::new_err(detail),
        other => {
            let msg = other.to_string();
            if msg.contains("not found") || msg.contains("does not exist") {
                PyFileNotFoundError::new_err(msg)
            } else if msg.contains("asset_class")
                || msg.contains("not a directory")
                || msg.contains("unknown factor")
                || msg.contains("factor role must be")
                || msg.contains("export_catalog format")
                || msg.contains("host must be")
                || msg.contains("must be non-empty")
            {
                PyValueError::new_err(msg)
            } else {
                lab_err(other)
            }
        }
    }
}

fn normalize_opt_text(raw: Option<String>) -> Option<String> {
    raw.and_then(|s| {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

/// Declarative factor expression candidate with provenance metadata.
#[pyclass(name = "FactorCandidate", from_py_object)]
#[derive(Clone)]
pub struct PyFactorCandidate {
    pub(crate) inner: DeclarativeCandidateInput,
}

#[pymethods]
impl PyFactorCandidate {
    #[new]
    #[pyo3(signature = (
        name,
        expression,
        *,
        universe="default",
        direction="long",
        tags=None,
        market="CN",
        supersedes=None,
        revision_reason=None,
        role="alpha",
        pillar=None,
        hypothesis=None
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches public Python FactorCandidate constructor signature with metadata kwargs"
    )]
    fn new(
        name: String,
        expression: String,
        universe: &str,
        direction: &str,
        tags: Option<Vec<String>>,
        market: &str,
        supersedes: Option<String>,
        revision_reason: Option<String>,
        role: &str,
        pillar: Option<String>,
        hypothesis: Option<String>,
    ) -> PyResult<Self> {
        if name.trim().is_empty() || expression.trim().is_empty() || universe.trim().is_empty() {
            return Err(PyValueError::new_err(
                "name, expression, and universe must be non-empty",
            ));
        }
        if market.trim().is_empty() || market == "A" {
            return Err(PyValueError::new_err(
                "market must be \"CN\" or a non-empty asset-class market identifier; aliases such as \"A\" are not accepted",
            ));
        }
        let parsed_role = alfars_lab::FactorRole::parse(role)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        if !matches!(direction, "long" | "reverse") {
            return Err(PyValueError::new_err(
                "direction must be \"long\"|\"reverse\"",
            ));
        }
        if supersedes.is_some() != revision_reason.is_some()
            || revision_reason
                .as_deref()
                .is_some_and(|reason| reason.trim().is_empty())
        {
            return Err(PyValueError::new_err(
                "supersedes and a non-empty revision_reason must be supplied together",
            ));
        }
        let validated_supersedes = supersedes
            .map(alfars_contracts::domain_ids::expr::FactorReleaseId::parse)
            .transpose()
            .map_err(|error| PyValueError::new_err(format!("invalid supersedes id: {error:?}")))?
            .map(|id| id.as_str().to_string());
        let mut tags = tags.unwrap_or_default();
        if tags.iter().any(|tag| tag.trim().is_empty()) {
            return Err(PyValueError::new_err("tags must be non-empty strings"));
        }
        tags.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
        tags.dedup();
        let trimmed_u = universe.trim();
        let stored_universe = if trimmed_u == "default" {
            None
        } else {
            Some(trimmed_u.to_string())
        };
        Ok(Self {
            inner: DeclarativeCandidateInput {
                name,
                expression,
                universe: stored_universe,
                direction: direction.to_string(),
                role: parsed_role,
                tags,
                market: market.to_string(),
                supersedes: validated_supersedes,
                revision_reason,
                truncation_max_diff: None,
                paper_vs_live_gap: None,
                max_peer_corr: None,
                pillar: normalize_opt_text(pillar),
                hypothesis: normalize_opt_text(hypothesis),
            },
        })
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }
    #[getter]
    fn expression(&self) -> String {
        self.inner.expression.clone()
    }
    #[getter]
    fn universe(&self) -> String {
        self.inner
            .universe
            .as_deref()
            .unwrap_or("default")
            .to_string()
    }
    #[getter]
    fn direction(&self) -> &str {
        self.inner.direction.as_str()
    }
    #[getter]
    fn tags(&self) -> Vec<String> {
        self.inner.tags.clone()
    }
    #[getter]
    fn market(&self) -> String {
        self.inner.market.clone()
    }
    #[getter]
    fn supersedes(&self) -> Option<String> {
        self.inner.supersedes.clone()
    }
    #[getter]
    fn revision_reason(&self) -> Option<String> {
        self.inner.revision_reason.clone()
    }
    #[getter]
    fn role(&self) -> &'static str {
        self.inner.role.as_str()
    }
    /// Optional economic research pillar / category tag (`AF-112`).
    #[getter]
    fn pillar(&self) -> Option<&str> {
        self.inner.pillar.as_deref()
    }
    /// Optional economic hypothesis description (`AF-112`).
    #[getter]
    fn hypothesis(&self) -> Option<&str> {
        self.inner.hypothesis.as_deref()
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorCandidate(name={:?}, universe={:?}, direction={:?}, role={:?}, market={:?})",
            self.inner.name,
            self.universe(),
            self.direction(),
            self.inner.role.as_str(),
            self.inner.market,
        )
    }
}

/// Deterministic identity reservation receipt returned after reserving a FactorCandidate.
#[pyclass(name = "FactorReservation", from_py_object)]
#[derive(Clone)]
pub struct PyFactorReservation {
    pub(crate) inner: DeclarativeReservation,
}

#[pymethods]
impl PyFactorReservation {
    #[getter]
    fn candidate_id(&self) -> String {
        self.inner.candidate_id.clone()
    }
    #[getter]
    fn definition_id(&self) -> String {
        self.inner.definition_id.clone()
    }
    #[getter]
    fn release_id(&self) -> String {
        self.inner.release_id.clone()
    }
    #[getter]
    fn factor_id(&self) -> u64 {
        self.inner.factor_id
    }
    #[getter]
    fn existing_definition_alias(&self) -> bool {
        self.inner.existing_definition_alias
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorReservation(factor_id={}, release_id={:?}, existing_definition_alias={})",
            self.inner.factor_id, self.inner.release_id, self.inner.existing_definition_alias,
        )
    }
}

pub(crate) fn alias_record_to_py_candidate(a: DeclarativeAliasRecord) -> PyFactorCandidate {
    let trimmed_u = a.universe.trim();
    let universe = if trimmed_u.is_empty() || trimmed_u == "default" {
        None
    } else {
        Some(trimmed_u.to_string())
    };
    PyFactorCandidate {
        inner: DeclarativeCandidateInput {
            name: a.name,
            expression: a.expression,
            universe,
            direction: a.direction,
            role: a.role,
            tags: a.tags,
            market: a.market,
            supersedes: a.supersedes,
            revision_reason: a.revision_reason,
            truncation_max_diff: None,
            paper_vs_live_gap: None,
            max_peer_corr: None,
            pillar: a.pillar,
            hypothesis: a.hypothesis,
        },
    }
}

pub(crate) fn resolve_store_dir_arg(store_dir: Option<&Bound<'_, PyAny>>) -> PyResult<PathBuf> {
    match store_dir {
        Some(obj) if !obj.is_none() => {
            if let Ok(s) = obj.extract::<String>() {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    return Err(PyValueError::new_err(
                        "FactorWarehouseConfig.store_dir must be non-empty",
                    ));
                }
                Ok(expand_tilde(PathBuf::from(trimmed)))
            } else if let Ok(p) = obj.extract::<PathBuf>() {
                if p.as_os_str().is_empty() {
                    return Err(PyValueError::new_err(
                        "FactorWarehouseConfig.store_dir must be non-empty",
                    ));
                }
                Ok(expand_tilde(p))
            } else {
                Err(PyTypeError::new_err(
                    "FactorWarehouseConfig.store_dir must be a str, os.PathLike, or None",
                ))
            }
        }
        _ => {
            if let Ok(env_val) = std::env::var("ALFARS_WAREHOUSE_DIR") {
                let trimmed = env_val.trim();
                if !trimmed.is_empty() {
                    return Ok(expand_tilde(PathBuf::from(trimmed)));
                }
            }
            Err(PyValueError::new_err(
                "FactorWarehouseConfig.store_dir is required when ALFARS_WAREHOUSE_DIR is not set",
            ))
        }
    }
}

pub(crate) fn parse_opt_iso_date(
    val: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<Option<String>> {
    match val {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) => Ok(Some(
            normalize_naive_date(v, field)?
                .format("%Y-%m-%d")
                .to_string(),
        )),
    }
}

/// Configuration for declarative, asset-agnostic FactorWarehouse binding (`AF-107`).
///
/// Mirrors ``TrialLedgerConfig``. When ``store_dir`` is ``None``, resolves
/// ``ALFARS_WAREHOUSE_DIR`` from the environment.
#[pyclass(name = "FactorWarehouseConfig", from_py_object, frozen)]
#[derive(Debug, Clone)]
pub struct PyFactorWarehouseConfig {
    pub(crate) inner: DeclarativeWarehouseConfig,
}

#[pymethods]
impl PyFactorWarehouseConfig {
    #[new]
    #[pyo3(signature = (
        store_dir=None,
        *,
        asset_class="default",
        is_val_max_date=None,
        fdr_method="bh",
        fdr_alpha=0.05,
        minimum_effect=0.02,
        desired_power=0.80,
        min_monotonicity=0.50,
        min_coverage=0.50,
        min_finite_ratio=0.80,
        require_truncation_audit=true,
        actor="researcher",
        family="default",
        groups=5,
        ic_horizon=5,
        ic_horizons=None,
        execution="open"
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches public Python FactorWarehouseConfig declarative configuration kwargs"
    )]
    fn new(
        store_dir: Option<&Bound<'_, PyAny>>,
        asset_class: &str,
        is_val_max_date: Option<&Bound<'_, PyAny>>,
        fdr_method: &str,
        fdr_alpha: f64,
        minimum_effect: f64,
        desired_power: f64,
        min_monotonicity: f64,
        min_coverage: f64,
        min_finite_ratio: f64,
        require_truncation_audit: bool,
        actor: &str,
        family: &str,
        groups: usize,
        ic_horizon: usize,
        ic_horizons: Option<Vec<usize>>,
        execution: &str,
    ) -> PyResult<Self> {
        let dir_path = resolve_store_dir_arg(store_dir)?;
        let max_date_iso = parse_opt_iso_date(is_val_max_date, "is_val_max_date")?;
        let inner = DeclarativeWarehouseConfig {
            store_dir: dir_path,
            asset_class: asset_class.to_string(),
            is_val_max_date: max_date_iso,
            fdr_method: fdr_method.to_string(),
            fdr_alpha,
            minimum_effect,
            desired_power,
            min_monotonicity,
            min_coverage,
            min_finite_ratio,
            require_truncation_audit,
            actor: actor.to_string(),
            family: family.to_string(),
            groups,
            ic_horizon,
            ic_horizons: ic_horizons.unwrap_or_else(|| vec![1, 5, 10, 20]),
            execution: execution.to_string(),
        };
        inner
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn store_dir(&self) -> String {
        self.inner.store_dir.to_string_lossy().to_string()
    }
    #[getter]
    fn asset_class(&self) -> &str {
        &self.inner.asset_class
    }
    #[getter]
    fn is_val_max_date(&self) -> Option<&str> {
        self.inner.is_val_max_date.as_deref()
    }
    #[getter]
    fn fdr_method(&self) -> &str {
        &self.inner.fdr_method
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
    fn min_monotonicity(&self) -> f64 {
        self.inner.min_monotonicity
    }
    #[getter]
    fn min_coverage(&self) -> f64 {
        self.inner.min_coverage
    }
    #[getter]
    fn min_finite_ratio(&self) -> f64 {
        self.inner.min_finite_ratio
    }
    #[getter]
    fn require_truncation_audit(&self) -> bool {
        self.inner.require_truncation_audit
    }
    #[getter]
    fn actor(&self) -> &str {
        &self.inner.actor
    }
    #[getter]
    fn family(&self) -> &str {
        &self.inner.family
    }
    #[getter]
    fn groups(&self) -> usize {
        self.inner.groups
    }
    #[getter]
    fn ic_horizon(&self) -> usize {
        self.inner.ic_horizon
    }
    /// Multi-horizon Train-only Rank IC decay horizons (`AF-112`).
    #[getter]
    fn ic_horizons(&self) -> Vec<usize> {
        self.inner.ic_horizons.clone()
    }
    #[getter]
    fn execution(&self) -> &str {
        &self.inner.execution
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorWarehouseConfig(store_dir={:?}, asset_class={:?}, is_val_max_date={:?}, \
             fdr_method={:?}, fdr_alpha={}, minimum_effect={}, execution={:?})",
            self.inner.store_dir.to_string_lossy(),
            self.inner.asset_class,
            self.inner.is_val_max_date,
            self.inner.fdr_method,
            self.inner.fdr_alpha,
            self.inner.minimum_effect,
            self.inner.execution,
        )
    }
}

/// Extract a `DeclarativeCandidateInput` from either a `FactorCandidate` or a Python `dict`.
pub(crate) fn extract_declarative_candidate(
    obj: &Bound<'_, PyAny>,
) -> PyResult<DeclarativeCandidateInput> {
    if let Ok(cand) = obj.extract::<PyRef<'_, PyFactorCandidate>>() {
        let mut out = cand.inner.clone();
        out.universe = out
            .universe
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty() && *u != "default")
            .map(ToOwned::to_owned);
        return Ok(out);
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        let name: String = d
            .get_item("name")?
            .ok_or_else(|| PyValueError::new_err("candidate dict missing required key 'name'"))?
            .extract()?;
        let expression: String = d
            .get_item("expression")?
            .ok_or_else(|| {
                PyValueError::new_err("candidate dict missing required key 'expression'")
            })?
            .extract()?;
        let universe: Option<String> = match d.get_item("universe")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let direction: String = match d.get_item("direction")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => "long".to_string(),
        };
        let role_str: String = match d.get_item("role")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => "alpha".to_string(),
        };
        let role =
            FactorRole::parse(&role_str).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let tags: Vec<String> = match d.get_item("tags")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let market: String = match d.get_item("market")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => "CN".to_string(),
        };
        let supersedes: Option<String> = match d.get_item("supersedes")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let revision_reason: Option<String> = match d.get_item("revision_reason")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        // B2: Callers must never self-certify truncation_max_diff; the warehouse always
        // runs its own internal causal truncation probe.
        let paper_vs_live_gap: Option<f64> = match d.get_item("paper_vs_live_gap")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let max_peer_corr: Option<f64> = match d.get_item("max_peer_corr")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let pillar: Option<String> = normalize_opt_text(match d.get_item("pillar")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        });
        let raw_hypothesis: Option<String> = match d.get_item("hypothesis")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => match d.get_item("description")? {
                Some(v) if !v.is_none() => Some(v.extract()?),
                _ => None,
            },
        };
        let hypothesis = normalize_opt_text(raw_hypothesis);
        return Ok(DeclarativeCandidateInput {
            name,
            expression,
            universe,
            direction,
            role,
            tags,
            market,
            supersedes,
            revision_reason,
            truncation_max_diff: None,
            paper_vs_live_gap,
            max_peer_corr,
            pillar,
            hypothesis,
        });
    }
    Err(PyTypeError::new_err(
        "candidate must be a FactorCandidate or dict with 'name' and 'expression'",
    ))
}

fn ic_decay_to_py(
    py: Python<'_>,
    decay: &BTreeMap<usize, IcDecayHorizonStats>,
) -> PyResult<Py<PyAny>> {
    let out = PyDict::new(py);
    for (&horizon, stats) in decay {
        let row = PyDict::new(py);
        row.set_item("mean_ic", stats.mean_ic)?;
        row.set_item("ann_icir", stats.ann_icir)?;
        row.set_item("hac_t", stats.hac_t)?;
        row.set_item("p_value", stats.p_value)?;
        row.set_item("win_rate", stats.win_rate)?;
        row.set_item("days", stats.days)?;
        out.set_item(horizon, row)?;
    }
    Ok(out.into_any().unbind())
}

fn yearly_ic_to_py(
    py: Python<'_>,
    yearly: &BTreeMap<String, YearlyIcStats>,
) -> PyResult<Py<PyAny>> {
    let out = PyDict::new(py);
    for (year, stats) in yearly {
        let row = PyDict::new(py);
        row.set_item("days", stats.days)?;
        row.set_item("mean_ic", stats.mean_ic)?;
        row.set_item("ann_icir", stats.ann_icir)?;
        row.set_item("win_rate", stats.win_rate)?;
        out.set_item(year, row)?;
    }
    Ok(out.into_any().unbind())
}

fn quantile_profile_to_py(py: Python<'_>, profile: &QuantileProfilePayload) -> PyResult<Py<PyAny>> {
    let out = PyDict::new(py);
    out.set_item("groups", profile.groups)?;
    let buckets = PyList::empty(py);
    for b in &profile.buckets {
        let row = PyDict::new(py);
        row.set_item("bucket", b.bucket)?;
        row.set_item("ann_return", b.ann_return)?;
        row.set_item("sharpe", b.sharpe)?;
        row.set_item("max_drawdown", b.max_drawdown)?;
        row.set_item("avg_daily_turnover", b.avg_daily_turnover)?;
        buckets.append(row)?;
    }
    out.set_item("buckets", buckets)?;
    out.set_item("dates", &profile.dates)?;
    let nav_rows = PyList::empty(py);
    for curve in &profile.cum_bucket_nav {
        nav_rows.append(PyList::new(py, curve)?)?;
    }
    out.set_item("cum_bucket_nav", nav_rows)?;
    out.set_item("cum_rank_ic", PyList::new(py, &profile.cum_rank_ic)?)?;
    Ok(out.into_any().unbind())
}

fn nearest_peers_to_py(py: Python<'_>, peers: &[NearestPeerEntry]) -> PyResult<Py<PyAny>> {
    let out = PyList::empty(py);
    for p in peers {
        let row = PyDict::new(py);
        row.set_item("release_id", &p.release_id)?;
        row.set_item("display_name", &p.display_name)?;
        row.set_item("pillar", p.pillar.as_deref())?;
        row.set_item("role", p.role.as_str())?;
        row.set_item("spearman_corr", p.spearman_corr)?;
        out.append(row)?;
    }
    Ok(out.into_any().unbind())
}

fn distribution_summary_to_py(
    py: Python<'_>,
    summary: &DistributionSummaryPayload,
) -> PyResult<Py<PyAny>> {
    let out = PyDict::new(py);
    out.set_item("p05", summary.p05)?;
    out.set_item("p25", summary.p25)?;
    out.set_item("p50", summary.p50)?;
    out.set_item("p75", summary.p75)?;
    out.set_item("p95", summary.p95)?;
    out.set_item("skew", summary.skew)?;
    out.set_item("kurtosis", summary.kurtosis)?;
    let yearly_cov = PyDict::new(py);
    for (year, cov) in &summary.yearly_coverage {
        yearly_cov.set_item(year, *cov)?;
    }
    out.set_item("yearly_coverage", yearly_cov)?;
    Ok(out.into_any().unbind())
}

fn family_policy_to_py<'py>(
    py: Python<'py>,
    policy: &DeclarativeFamilyPolicy,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("family_id", &policy.family_id)?;
    d.set_item("family_alias", &policy.family_alias)?;
    d.set_item("policy_id", &policy.policy_id)?;
    d.set_item("fdr_method", &policy.fdr_method)?;
    d.set_item("fdr_alpha", policy.fdr_alpha)?;
    d.set_item("minimum_effect", policy.minimum_effect)?;
    d.set_item("desired_power", policy.desired_power)?;
    d.set_item("min_monotonicity", policy.min_monotonicity)?;
    d.set_item("min_coverage", policy.min_coverage)?;
    d.set_item("min_finite_ratio", policy.min_finite_ratio)?;
    d.set_item("require_truncation_audit", policy.require_truncation_audit)?;
    d.set_item("actor", &policy.actor)?;
    d.set_item("reason", &policy.reason)?;
    d.set_item("updated_at_micros", policy.updated_at_micros)?;
    Ok(d)
}

/// Declarative factor warehouse record with tiered `role` ("alpha" | "context")
/// and full Train-only diagnostic metadata (`AF-107`, `AF-112`).
#[pyclass(name = "DeclarativeFactorRecord", from_py_object)]
#[derive(Clone)]
pub struct PyDeclarativeFactorRecord {
    pub(crate) inner: DeclarativeFactorRecord,
}

#[pymethods]
impl PyDeclarativeFactorRecord {
    #[getter]
    fn release_id(&self) -> &str {
        &self.inner.release_id
    }
    #[getter]
    fn definition_id(&self) -> &str {
        &self.inner.definition_id
    }
    #[getter]
    fn display_name(&self) -> &str {
        &self.inner.display_name
    }
    #[getter]
    fn expression(&self) -> &str {
        &self.inner.expression
    }
    #[getter]
    fn canonical_ast_hash(&self) -> &str {
        &self.inner.canonical_ast_hash
    }
    #[getter]
    fn universe(&self) -> &str {
        &self.inner.universe
    }
    #[getter]
    fn direction(&self) -> &str {
        &self.inner.direction
    }
    #[getter]
    fn role(&self) -> &'static str {
        self.inner.role.as_str()
    }
    #[getter]
    fn asset_class(&self) -> &str {
        &self.inner.asset_class
    }
    #[getter]
    fn alias_count(&self) -> usize {
        self.inner.alias_count
    }
    #[getter]
    fn tags(&self) -> Vec<String> {
        self.inner.tags.clone()
    }
    #[getter]
    fn factor_id(&self) -> u64 {
        self.inner.factor_id
    }
    #[getter]
    fn family_id(&self) -> &str {
        &self.inner.family_id
    }
    #[getter]
    fn policy_id(&self) -> &str {
        &self.inner.policy_id
    }
    #[getter]
    fn cohort_id(&self) -> Option<&str> {
        self.inner.cohort_id.as_deref()
    }
    #[getter]
    fn attempt_id(&self) -> Option<&str> {
        self.inner.attempt_id.as_deref()
    }
    #[getter]
    fn warehouse_batch_id(&self) -> &str {
        &self.inner.warehouse_batch_id
    }
    #[getter]
    fn decision_event_id(&self) -> &str {
        &self.inner.decision_event_id
    }
    #[getter]
    fn decision(&self) -> &str {
        &self.inner.decision
    }
    #[getter]
    fn admission_rejections(&self) -> Vec<String> {
        self.inner.admission_rejections.clone()
    }
    #[getter]
    fn lifecycle(&self) -> &'static str {
        self.inner.lifecycle.as_str()
    }
    #[getter]
    fn freshness(&self) -> &'static str {
        self.inner.freshness.as_str()
    }
    #[getter]
    fn disposition(&self) -> Option<&'static str> {
        self.inner.disposition.map(DeclarativeDisposition::as_str)
    }
    #[getter]
    fn eval_window(&self) -> Option<(String, String)> {
        self.inner.eval_window.clone()
    }
    #[getter]
    fn mean_ic(&self) -> Option<f64> {
        self.inner.mean_ic
    }
    #[getter]
    fn hac_t(&self) -> Option<f64> {
        self.inner.hac_t
    }
    #[getter]
    fn raw_p_value(&self) -> Option<f64> {
        self.inner.raw_p_value
    }
    #[getter]
    fn effective_p_value(&self) -> f64 {
        self.inner.effective_p_value
    }
    #[getter]
    fn adjusted_q_value(&self) -> Option<f64> {
        self.inner.adjusted_q_value
    }
    #[getter]
    fn observed_effect(&self) -> Option<f64> {
        self.inner.observed_effect
    }
    #[getter]
    fn minimum_effect(&self) -> f64 {
        self.inner.minimum_effect
    }
    #[getter]
    fn meets_minimum_effect(&self) -> bool {
        self.inner.meets_minimum_effect
    }
    #[getter]
    fn monotonicity(&self) -> Option<f64> {
        self.inner.monotonicity
    }
    #[getter]
    fn coverage(&self) -> Option<f64> {
        self.inner.coverage
    }
    #[getter]
    fn finite_ratio(&self) -> Option<f64> {
        self.inner.finite_ratio
    }
    #[getter]
    fn truncation_max_diff(&self) -> Option<f64> {
        self.inner.truncation_max_diff
    }
    #[getter]
    fn paper_return_ann(&self) -> Option<f64> {
        self.inner.paper_return_ann
    }
    #[getter]
    fn live_return_ann(&self) -> Option<f64> {
        self.inner.live_return_ann
    }
    #[getter]
    fn paper_vs_live_gap(&self) -> Option<f64> {
        self.inner.paper_vs_live_gap
    }
    #[getter]
    fn max_peer_corr(&self) -> Option<f64> {
        self.inner.max_peer_corr
    }
    #[getter]
    fn power_status(&self) -> Option<&'static str> {
        self.inner.power_status.map(DeclarativePowerStatus::as_str)
    }
    #[getter]
    fn out_of_sample_verdict(&self) -> Option<&'static str> {
        self.inner
            .out_of_sample_verdict
            .map(DeclarativeOosVerdict::as_str)
    }
    #[getter]
    fn m_cum(&self) -> usize {
        self.inner.m_cum
    }
    #[getter]
    fn actor(&self) -> &str {
        &self.inner.actor
    }
    #[getter]
    fn reason(&self) -> &str {
        &self.inner.reason
    }
    #[getter]
    fn event_sequence(&self) -> u64 {
        self.inner.event_sequence
    }
    #[getter]
    fn at_micros(&self) -> u64 {
        self.inner.at_micros
    }
    #[getter]
    fn is_current(&self) -> bool {
        self.inner.is_current
    }
    /// Optional economic research pillar / category tag (`AF-112`).
    #[getter]
    fn pillar(&self) -> Option<&str> {
        self.inner.pillar.as_deref()
    }
    /// Optional economic hypothesis description (`AF-112`).
    #[getter]
    fn hypothesis(&self) -> Option<&str> {
        self.inner.hypothesis.as_deref()
    }
    /// Multi-horizon Train-only Rank IC decay statistics (`AF-112`, `None` for `context`).
    #[getter]
    fn ic_decay(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .ic_decay
            .as_ref()
            .map(|decay| ic_decay_to_py(py, decay))
            .transpose()
    }
    /// Average 1-day cross-sectional Spearman rank autocorrelation inside `eval_window` (`AF-112`).
    #[getter]
    fn rank_autocorr(&self) -> Option<f64> {
        self.inner.rank_autocorr
    }
    /// Calendar-year Train-only primary-horizon Rank IC breakdown (`AF-112`, `None` for `context`).
    #[getter]
    fn yearly_ic(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .yearly_ic
            .as_ref()
            .map(|yearly| yearly_ic_to_py(py, yearly))
            .transpose()
    }
    /// Persisted Train-only quantile profile & cumulative curves strictly `<= eval_window[1]` (`AF-112`).
    #[getter]
    fn quantile_profile(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .quantile_profile
            .as_ref()
            .map(|profile| quantile_profile_to_py(py, profile))
            .transpose()
    }
    /// Top nearest admitted peer factors sorted by descending `|spearman_corr|` (`AF-112`).
    #[getter]
    fn nearest_peers(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        nearest_peers_to_py(py, &self.inner.nearest_peers)
    }
    /// Train-only distribution & calendar-year coverage summary (`AF-112`, populated for `context`).
    #[getter]
    fn distribution_summary(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .distribution_summary
            .as_ref()
            .map(|summary| distribution_summary_to_py(py, summary))
            .transpose()
    }

    /// Return all fields as a plain Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("release_id", &self.inner.release_id)?;
        d.set_item("definition_id", &self.inner.definition_id)?;
        d.set_item("display_name", &self.inner.display_name)?;
        d.set_item("expression", &self.inner.expression)?;
        d.set_item("canonical_ast_hash", &self.inner.canonical_ast_hash)?;
        d.set_item("universe", &self.inner.universe)?;
        d.set_item("direction", &self.inner.direction)?;
        d.set_item("role", self.inner.role.as_str())?;
        d.set_item("asset_class", &self.inner.asset_class)?;
        d.set_item("alias_count", self.inner.alias_count)?;
        d.set_item("tags", &self.inner.tags)?;
        d.set_item("factor_id", self.inner.factor_id)?;
        d.set_item("family_id", &self.inner.family_id)?;
        d.set_item("policy_id", &self.inner.policy_id)?;
        d.set_item("cohort_id", self.inner.cohort_id.as_deref())?;
        d.set_item("attempt_id", self.inner.attempt_id.as_deref())?;
        d.set_item("warehouse_batch_id", &self.inner.warehouse_batch_id)?;
        d.set_item("decision_event_id", &self.inner.decision_event_id)?;
        d.set_item("lifecycle", self.inner.lifecycle.as_str())?;
        d.set_item("freshness", self.inner.freshness.as_str())?;
        d.set_item(
            "disposition",
            self.inner.disposition.map(DeclarativeDisposition::as_str),
        )?;
        d.set_item("decision", &self.inner.decision)?;
        d.set_item("admission_rejections", &self.inner.admission_rejections)?;
        d.set_item("eval_window", self.inner.eval_window.clone())?;
        d.set_item("mean_ic", self.inner.mean_ic)?;
        d.set_item("hac_t", self.inner.hac_t)?;
        d.set_item("raw_p_value", self.inner.raw_p_value)?;
        d.set_item("effective_p_value", self.inner.effective_p_value)?;
        d.set_item("adjusted_q_value", self.inner.adjusted_q_value)?;
        d.set_item("observed_effect", self.inner.observed_effect)?;
        d.set_item("minimum_effect", self.inner.minimum_effect)?;
        d.set_item("meets_minimum_effect", self.inner.meets_minimum_effect)?;
        d.set_item("monotonicity", self.inner.monotonicity)?;
        d.set_item("coverage", self.inner.coverage)?;
        d.set_item("finite_ratio", self.inner.finite_ratio)?;
        d.set_item("truncation_max_diff", self.inner.truncation_max_diff)?;
        d.set_item("paper_return_ann", self.inner.paper_return_ann)?;
        d.set_item("live_return_ann", self.inner.live_return_ann)?;
        d.set_item("paper_vs_live_gap", self.inner.paper_vs_live_gap)?;
        d.set_item("max_peer_corr", self.inner.max_peer_corr)?;
        d.set_item(
            "power_status",
            self.inner.power_status.map(DeclarativePowerStatus::as_str),
        )?;
        d.set_item(
            "out_of_sample_verdict",
            self.inner
                .out_of_sample_verdict
                .map(DeclarativeOosVerdict::as_str),
        )?;
        d.set_item("m_cum", self.inner.m_cum)?;
        d.set_item("actor", &self.inner.actor)?;
        d.set_item("reason", &self.inner.reason)?;
        d.set_item("event_sequence", self.inner.event_sequence)?;
        d.set_item("at_micros", self.inner.at_micros)?;
        d.set_item("is_current", self.inner.is_current)?;
        d.set_item("pillar", self.inner.pillar.as_deref())?;
        d.set_item("hypothesis", self.inner.hypothesis.as_deref())?;
        d.set_item("ic_decay", self.ic_decay(py)?)?;
        d.set_item("rank_autocorr", self.inner.rank_autocorr)?;
        d.set_item("yearly_ic", self.yearly_ic(py)?)?;
        d.set_item("quantile_profile", self.quantile_profile(py)?)?;
        d.set_item("nearest_peers", self.nearest_peers(py)?)?;
        d.set_item("distribution_summary", self.distribution_summary(py)?)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "DeclarativeFactorRecord(name={:?}, role={:?}, lifecycle={:?}, freshness={:?}, \
             mean_ic={:?}, q={:?}, rejections={:?})",
            self.inner.display_name,
            self.inner.role.as_str(),
            self.inner.lifecycle.as_str(),
            self.inner.freshness.as_str(),
            self.inner.mean_ic,
            self.inner.adjusted_q_value,
            self.inner.admission_rejections,
        )
    }
}

pub(crate) fn declarative_records_to_record_batch(
    records: &[DeclarativeFactorRecord],
) -> PyResult<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("display_name", DataType::Utf8, false),
        Field::new("role", DataType::Utf8, false),
        Field::new("lifecycle", DataType::Utf8, false),
        Field::new("freshness", DataType::Utf8, false),
        Field::new("disposition", DataType::Utf8, true),
        Field::new("decision", DataType::Utf8, false),
        Field::new("mean_ic", DataType::Float64, true),
        Field::new("hac_t", DataType::Float64, true),
        Field::new("raw_p_value", DataType::Float64, true),
        Field::new("adjusted_q_value", DataType::Float64, true),
        Field::new("monotonicity", DataType::Float64, true),
        Field::new("coverage", DataType::Float64, true),
        Field::new("finite_ratio", DataType::Float64, true),
        Field::new("truncation_max_diff", DataType::Float64, true),
        Field::new("paper_return_ann", DataType::Float64, true),
        Field::new("live_return_ann", DataType::Float64, true),
        Field::new("paper_vs_live_gap", DataType::Float64, true),
        Field::new("max_peer_corr", DataType::Float64, true),
        Field::new("power_status", DataType::Utf8, true),
        Field::new("out_of_sample_verdict", DataType::Utf8, true),
        Field::new("admission_rejections", DataType::Utf8, false),
        Field::new("m_cum", DataType::UInt64, false),
        Field::new("alias_count", DataType::UInt64, false),
        Field::new("universe", DataType::Utf8, false),
        Field::new("direction", DataType::Utf8, false),
        Field::new("release_id", DataType::Utf8, false),
        Field::new("canonical_ast_hash", DataType::Utf8, false),
        Field::new("expression", DataType::Utf8, false),
        Field::new("meets_minimum_effect", DataType::Boolean, false),
        Field::new("is_current", DataType::Boolean, false),
        Field::new("pillar", DataType::Utf8, true),
        Field::new("hypothesis", DataType::Utf8, true),
        Field::new("rank_autocorr", DataType::Float64, true),
    ]));

    let opt_f = |v: Option<f64>| v.filter(|x| x.is_finite());
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.display_name.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.role.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.lifecycle.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.freshness.as_str()),
        )),
        Arc::new(StringArray::from_iter(
            records
                .iter()
                .map(|r| r.disposition.map(DeclarativeDisposition::as_str)),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.decision.as_str()),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.mean_ic)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.hac_t)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.raw_p_value)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.adjusted_q_value)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.monotonicity)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.coverage)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.finite_ratio)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.truncation_max_diff)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.paper_return_ann)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.live_return_ann)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.paper_vs_live_gap)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.max_peer_corr)),
        )),
        Arc::new(StringArray::from_iter(
            records
                .iter()
                .map(|r| r.power_status.map(DeclarativePowerStatus::as_str)),
        )),
        Arc::new(StringArray::from_iter(records.iter().map(|r| {
            r.out_of_sample_verdict.map(DeclarativeOosVerdict::as_str)
        }))),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.admission_rejections.join(",")),
        )),
        Arc::new(UInt64Array::from_iter_values(
            records.iter().map(|r| r.m_cum as u64),
        )),
        Arc::new(UInt64Array::from_iter_values(
            records.iter().map(|r| r.alias_count as u64),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.universe.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.direction.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.release_id.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.canonical_ast_hash.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.expression.as_str()),
        )),
        Arc::new(BooleanArray::from_iter(
            records.iter().map(|r| Some(r.meets_minimum_effect)),
        )),
        Arc::new(BooleanArray::from_iter(
            records.iter().map(|r| Some(r.is_current)),
        )),
        Arc::new(StringArray::from_iter(
            records.iter().map(|r| r.pillar.as_deref()),
        )),
        Arc::new(StringArray::from_iter(
            records.iter().map(|r| r.hypothesis.as_deref()),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.rank_autocorr)),
        )),
    ];

    RecordBatch::try_new(schema, arrays)
        .map_err(|e| PyRuntimeError::new_err(format!("failed to build warehouse RecordBatch: {e}")))
}

/// Paginated declarative FactorWarehouse query result with `.to_polars()`,
/// `.summary_table()`, and Train-only Markdown/HTML catalog export (`AF-107`).
#[pyclass(name = "DeclarativeFactorPage", from_py_object)]
#[derive(Clone)]
pub struct PyDeclarativeFactorPage {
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
pub struct PyDeclarativeFactorHistory {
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
pub struct PyDeclarativeFactorBatchReport {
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

/// Running handle to the local read-only interactive Factor Board HTTP server (`AF-113`).
///
/// Supports context-manager usage (``with FactorWarehouse.serve(..., background=True) as srv:``)
/// and cleanly shuts down its background listener thread on ``stop()`` or drop.
#[pyclass(name = "FactorBoardServer", skip_from_py_object)]
pub struct PyFactorBoardServer {
    inner: Mutex<Option<FactorBoardServer>>,
    host: String,
    port: u16,
    url: String,
    store_dir: PathBuf,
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
#[pyclass(name = "FactorWarehouse", skip_from_py_object)]
pub struct PyFactorWarehouse {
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
        let eff_status = status.unwrap_or("any");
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
