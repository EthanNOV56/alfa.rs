//! `FactorCandidate`, `FactorReservation`, `FactorWarehouseConfig`, and candidate extraction.

use std::path::PathBuf;

use pyo3::exceptions::{PyFileNotFoundError, PyPermissionError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use alfars_lab::LabError;
use alfars_warehouse::declarative::{
    DeclarativeAliasRecord, DeclarativeCandidateInput, DeclarativeReservation,
    DeclarativeWarehouseConfig, DeclarativeWarehouseError, FactorRole,
};

use crate::conversions::{expand_tilde, lab_err, normalize_naive_date};

pub(crate) const UNBOUND_WAREHOUSE_MSG: &str = "FactorWarehouse is not configured on this lab; \
    call lab.configure_factor_warehouse(store_dir, asset_class=...) first";

pub(crate) fn map_warehouse_err(err: impl Into<LabError>) -> PyErr {
    match err.into() {
        LabError::Lookahead { detail } => crate::LookaheadError::new_err(detail),
        other => lab_err(other),
    }
}

pub(super) fn map_declarative_readonly_err(err: DeclarativeWarehouseError) -> PyErr {
    match err {
        DeclarativeWarehouseError::NotFound(msg) => PyFileNotFoundError::new_err(msg),
        DeclarativeWarehouseError::InvalidInput(msg) => PyValueError::new_err(msg),
        DeclarativeWarehouseError::Lookahead(detail) => crate::LookaheadError::new_err(detail),
        DeclarativeWarehouseError::ReadOnlyViolation(msg) => PyPermissionError::new_err(msg),
        DeclarativeWarehouseError::Storage(msg) => crate::AlfarsError::new_err(msg),
    }
}

pub(super) fn map_readonly_warehouse_err(err: impl Into<LabError>) -> PyErr {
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
pub(crate) struct PyFactorCandidate {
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
pub(crate) struct PyFactorReservation {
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
pub(crate) struct PyFactorWarehouseConfig {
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
