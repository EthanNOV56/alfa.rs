use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sha2::Digest;

use alfars_core::time::{Date, DateRange, Duration, TradingDate};
use alfars_lab::RetryPolicy;

use super::tasks::{PyRetryPolicy, PyTaskSpec};

use super::conversions::*;

// ---------------------------------------------------------------------------
// Phase Two: GateEvidence / FactorCandidate / FactorReserveConfig / FactorReservation
// ---------------------------------------------------------------------------

/// Governance gate evidence bundle required for factor candidate admission.
#[pyclass(name = "GateEvidence", from_py_object)]
#[derive(Clone)]
pub struct PyGateEvidence {
    pub(super) inner: alfars_expr::legacy::registry::GateEvidence,
}

#[pymethods]
impl PyGateEvidence {
    #[new]
    #[pyo3(signature = (definition_doc, inspection_report, code_id, dependency_data, version, author))]
    fn new(
        definition_doc: String,
        inspection_report: String,
        code_id: String,
        dependency_data: Vec<u64>,
        version: String,
        author: String,
    ) -> PyResult<Self> {
        for (name, v) in [
            ("definition_doc", &definition_doc),
            ("inspection_report", &inspection_report),
            ("code_id", &code_id),
            ("version", &version),
            ("author", &author),
        ] {
            if v.trim().is_empty() {
                return Err(PyValueError::new_err(format!("{name} must be non-empty")));
            }
        }
        if dependency_data.is_empty() {
            return Err(PyValueError::new_err("dependency_data must be non-empty"));
        }
        Ok(Self {
            inner: alfars_expr::legacy::registry::GateEvidence {
                definition_doc,
                inspection_report,
                code_id,
                dependency_data: dependency_data
                    .into_iter()
                    .map(alfars_core::ids::DatasetHandle)
                    .collect(),
                version,
                author,
            },
        })
    }

    #[getter]
    fn definition_doc(&self) -> &str {
        &self.inner.definition_doc
    }
    #[getter]
    fn inspection_report(&self) -> &str {
        &self.inner.inspection_report
    }
    #[getter]
    fn code_id(&self) -> &str {
        &self.inner.code_id
    }
    #[getter]
    fn dependency_data(&self) -> Vec<u64> {
        self.inner.dependency_data.iter().map(|h| h.0).collect()
    }
    #[getter]
    fn version(&self) -> &str {
        &self.inner.version
    }
    #[getter]
    fn author(&self) -> &str {
        &self.inner.author
    }

    fn __repr__(&self) -> String {
        format!(
            "GateEvidence(version={:?}, author={:?}, code_id={:?}, dependency_data={})",
            self.inner.version,
            self.inner.author,
            self.inner.code_id,
            self.inner.dependency_data.len(),
        )
    }
}

fn normalize_opt_metadata(raw: Option<String>) -> Option<String> {
    raw.and_then(|s| {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

/// Declarative or governed factor expression candidate with provenance metadata.
#[pyclass(name = "FactorCandidate", from_py_object)]
#[derive(Clone)]
pub struct PyFactorCandidate {
    pub(crate) inner: alfars_lab::FactorCandidateSpec,
    pub(crate) role: alfars_lab::FactorRole,
    pub(crate) pillar: Option<String>,
    pub(crate) hypothesis: Option<String>,
}

#[pymethods]
impl PyFactorCandidate {
    #[new]
    #[pyo3(signature = (
        name,
        expression,
        evidence=None,
        universe="default",
        direction="long",
        tags=None,
        market="CN",
        supersedes=None,
        revision_reason=None,
        *,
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
        evidence: Option<PyGateEvidence>,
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
        let direction = match direction {
            "long" => alfars_contracts::domain_ids::expr::FactorDirection::Long,
            "reverse" => alfars_contracts::domain_ids::expr::FactorDirection::Reverse,
            _ => {
                return Err(PyValueError::new_err(
                    "direction must be \"long\"|\"reverse\"",
                ));
            }
        };
        if supersedes.is_some() != revision_reason.is_some()
            || revision_reason
                .as_deref()
                .is_some_and(|reason| reason.trim().is_empty())
        {
            return Err(PyValueError::new_err(
                "supersedes and a non-empty revision_reason must be supplied together",
            ));
        }
        let supersedes = supersedes
            .map(alfars_contracts::domain_ids::expr::FactorReleaseId::parse)
            .transpose()
            .map_err(|error| PyValueError::new_err(format!("invalid supersedes id: {error:?}")))?;
        let mut tags = tags.unwrap_or_default();
        if tags.iter().any(|tag| tag.trim().is_empty()) {
            return Err(PyValueError::new_err("tags must be non-empty strings"));
        }
        tags.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
        tags.dedup();
        let eff_evidence = match evidence {
            Some(ev) => ev.inner,
            None => alfars_expr::legacy::registry::GateEvidence {
                definition_doc: "declarative".to_string(),
                inspection_report: "declarative".to_string(),
                code_id: "declarative".to_string(),
                dependency_data: vec![alfars_core::ids::DatasetHandle(0)],
                version: "1".to_string(),
                author: "researcher".to_string(),
            },
        };
        Ok(Self {
            inner: alfars_lab::FactorCandidateSpec {
                name,
                tags,
                expression,
                evidence: eff_evidence,
                market: market.to_string(),
                universe: universe.to_string(),
                direction,
                supersedes,
                revision_reason,
            },
            role: parsed_role,
            pillar: normalize_opt_metadata(pillar),
            hypothesis: normalize_opt_metadata(hypothesis),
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
    fn evidence(&self) -> PyGateEvidence {
        PyGateEvidence {
            inner: self.inner.evidence.clone(),
        }
    }
    #[getter]
    fn universe(&self) -> String {
        self.inner.universe.clone()
    }
    #[getter]
    fn direction(&self) -> &'static str {
        match self.inner.direction {
            alfars_contracts::domain_ids::expr::FactorDirection::Long => "long",
            alfars_contracts::domain_ids::expr::FactorDirection::Reverse => "reverse",
        }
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
        self.inner
            .supersedes
            .as_ref()
            .map(|id| id.as_str().to_string())
    }
    #[getter]
    fn revision_reason(&self) -> Option<String> {
        self.inner.revision_reason.clone()
    }
    #[getter]
    fn role(&self) -> &'static str {
        self.role.as_str()
    }
    /// Optional economic research pillar / category tag (`AF-112`).
    #[getter]
    fn pillar(&self) -> Option<&str> {
        self.pillar.as_deref()
    }
    /// Optional economic hypothesis description (`AF-112`).
    #[getter]
    fn hypothesis(&self) -> Option<&str> {
        self.hypothesis.as_deref()
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorCandidate(name={:?}, universe={:?}, direction={:?}, role={:?}, market={:?})",
            self.inner.name,
            self.inner.universe,
            self.direction(),
            self.role.as_str(),
            self.inner.market,
        )
    }
}

/// Task configuration wrapper for reserving a FactorCandidate in the research warehouse.
#[pyclass(name = "FactorReserveConfig", from_py_object)]
#[derive(Clone)]
pub struct PyFactorReserveConfig {
    pub(super) candidate: PyFactorCandidate,
}

#[pymethods]
impl PyFactorReserveConfig {
    #[new]
    pub(super) fn new(candidate: PyFactorCandidate) -> Self {
        Self { candidate }
    }

    #[getter]
    fn candidate(&self) -> PyFactorCandidate {
        self.candidate.clone()
    }

    pub(super) fn to_spec(&self) -> PyResult<PyTaskSpec> {
        let candidate = serde_json::to_string(&self.candidate.inner)
            .map_err(|error| PyValueError::new_err(format!("candidate encode failed: {error}")))?;
        let digest = format!("{:x}", sha2::Sha256::digest(candidate.as_bytes()));
        PyTaskSpec::new(
            format!("factor-reserve-{}", &digest[..16]),
            "FactorReserve".to_string(),
            vec![candidate],
            vec!["factor-reservation".to_string()],
            PyRetryPolicy {
                inner: RetryPolicy {
                    error_class: alfars_lab::ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: alfars_core::time::Duration::from_micros(0),
                },
            },
            vec![],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorReserveConfig(candidate={:?}, universe={:?})",
            self.candidate.inner.name, self.candidate.inner.universe,
        )
    }
}

/// Deterministic identity reservation receipt returned after reserving a FactorCandidate.
#[pyclass(name = "FactorReservation", from_py_object)]
#[derive(Clone)]
pub struct PyFactorReservation {
    pub(crate) inner: alfars_expr::legacy::registry::FactorReservation,
}

#[pymethods]
impl PyFactorReservation {
    #[getter]
    fn candidate_id(&self) -> String {
        self.inner.candidate_id.as_str().to_string()
    }
    #[getter]
    fn definition_id(&self) -> String {
        self.inner.definition_id.as_str().to_string()
    }
    #[getter]
    fn release_id(&self) -> String {
        self.inner.release_id.as_str().to_string()
    }
    #[getter]
    fn factor_id(&self) -> u64 {
        self.inner.local_factor_id.as_u64()
    }
    #[getter]
    fn existing_definition_alias(&self) -> bool {
        self.inner.existing_definition_alias
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorReservation(factor_id={}, release_id={:?}, existing_definition_alias={})",
            self.inner.local_factor_id.as_u64(),
            self.inner.release_id.as_str(),
            self.inner.existing_definition_alias,
        )
    }
}

pub(super) fn parse_factor_research_date(value: &str) -> PyResult<Date> {
    let parsed = chrono::NaiveDate::parse_from_str(value, "%Y-%m-%d")
        .map_err(|error| PyValueError::new_err(format!("invalid date {value:?}: {error}")))?;
    Date::from_civil(
        chrono::Datelike::year(&parsed),
        chrono::Datelike::month(&parsed) as u8,
        chrono::Datelike::day(&parsed) as u8,
    )
    .ok_or_else(|| PyValueError::new_err(format!("invalid date {value:?}")))
}

pub(super) fn parse_factor_research_range(value: &(String, String)) -> PyResult<DateRange> {
    DateRange::new(
        parse_factor_research_date(&value.0)?,
        parse_factor_research_date(&value.1)?,
    )
    .ok_or_else(|| PyValueError::new_err("date range start must not follow end"))
}

pub(super) fn format_factor_research_date(value: Date) -> String {
    chrono::NaiveDate::try_from(value)
        .map(|nd| nd.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|_| format!("day-{}", value.days()))
}

pub(super) fn format_factor_research_range(value: DateRange) -> (String, String) {
    (
        format_factor_research_date(value.start()),
        format_factor_research_date(value.end()),
    )
}

pub(super) fn factor_batch_task_spec(
    request: &alfars_lab::FactorBatchTaskRequest,
) -> PyResult<PyTaskSpec> {
    let input = serde_json::to_string(request)
        .map_err(|error| PyValueError::new_err(format!("batch config encode failed: {error}")))?;
    let digest = format!("{:x}", sha2::Sha256::digest(input.as_bytes()));
    PyTaskSpec::new(
        format!("factor-batch-{}", &digest[..16]),
        "FactorBatchRun".to_string(),
        vec![input],
        vec!["factor-batch-report".to_string()],
        PyRetryPolicy {
            inner: RetryPolicy {
                error_class: alfars_lab::ErrorClass::NonRetryable,
                max_attempts: 0,
                backoff: Duration::from_micros(0),
            },
        },
        vec![],
    )
}

/// Governed walk-forward factor cohort evaluation and multiple-testing task configuration.
#[pyclass(name = "FactorBatchTestConfig", from_py_object)]
#[derive(Clone)]
pub struct PyFactorBatchTestConfig {
    pub(super) inner: alfars_lab::FactorBatchTestRequest,
}

#[pymethods]
impl PyFactorBatchTestConfig {
    #[new]
    #[pyo3(signature = (
        candidates,
        *,
        family,
        fdr_method,
        fdr_alpha,
        minimum_effect,
        desired_power,
        actor,
        reason,
        window,
        folds,
        final_holdout,
        bins,
        booksize,
        capacity_booksize,
        participation_cap,
        max_task_allocation_bytes
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches frozen public Python FactorBatchTestConfig constructor signature"
    )]
    fn new(
        candidates: Vec<PyFactorCandidate>,
        family: String,
        fdr_method: String,
        fdr_alpha: f64,
        minimum_effect: f64,
        desired_power: f64,
        actor: String,
        reason: String,
        window: (String, String),
        folds: Vec<((String, String), (String, String))>,
        final_holdout: (String, String),
        bins: usize,
        booksize: f64,
        capacity_booksize: f64,
        participation_cap: f64,
        max_task_allocation_bytes: u64,
    ) -> PyResult<Self> {
        let fdr_method = match fdr_method.as_str() {
            "bh" => alfars_warehouse::FalseDiscoveryRateMethod::BenjaminiHochberg,
            "by" => alfars_warehouse::FalseDiscoveryRateMethod::BenjaminiYekutieli,
            _ => return Err(PyValueError::new_err("fdr_method must be \"bh\"|\"by\"")),
        };
        let folds = folds
            .iter()
            .map(|(train, validation)| {
                let train = parse_factor_research_range(train)?;
                let validation = parse_factor_research_range(validation)?;
                Ok(alfars_lab::records::ChronologicalFold {
                    train: alfars_lab::records::FactorDateRange {
                        start: TradingDate::from(train.start()),
                        end: TradingDate::from(train.end()),
                    },
                    validation: alfars_lab::records::FactorDateRange {
                        start: TradingDate::from(validation.start()),
                        end: TradingDate::from(validation.end()),
                    },
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let inner = alfars_lab::FactorBatchTestRequest {
            share_exchange: None,
            candidates: candidates.into_iter().map(|value| value.inner).collect(),
            family,
            fdr_method,
            fdr_alpha,
            minimum_effect,
            desired_power,
            actor,
            reason,
            window: parse_factor_research_range(&window)?,
            folds,
            final_holdout: parse_factor_research_range(&final_holdout)?,
            bins,
            booksize,
            capacity_booksize,
            participation_cap,
            max_task_allocation_bytes,
        };
        inner
            .validate()
            .map_err(|error| PyValueError::new_err(format!("invalid factor batch: {error:?}")))?;
        Ok(Self { inner })
    }

    fn to_spec(&self) -> PyResult<PyTaskSpec> {
        factor_batch_task_spec(&alfars_lab::FactorBatchTaskRequest::TestCohort(Box::new(
            self.inner.clone(),
        )))
    }

    #[getter]
    fn candidates(&self) -> Vec<PyFactorCandidate> {
        self.inner
            .candidates
            .iter()
            .cloned()
            .map(|inner| PyFactorCandidate {
                inner,
                role: alfars_lab::FactorRole::Alpha,
                pillar: None,
                hypothesis: None,
            })
            .collect()
    }
    #[getter]
    fn family(&self) -> String {
        self.inner.family.clone()
    }
    #[getter]
    fn fdr_method(&self) -> &'static str {
        match self.inner.fdr_method {
            alfars_warehouse::FalseDiscoveryRateMethod::BenjaminiHochberg => "bh",
            alfars_warehouse::FalseDiscoveryRateMethod::BenjaminiYekutieli => "by",
        }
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
    fn actor(&self) -> String {
        self.inner.actor.clone()
    }
    #[getter]
    fn reason(&self) -> String {
        self.inner.reason.clone()
    }
    #[getter]
    fn window(&self) -> (String, String) {
        format_factor_research_range(self.inner.window)
    }
    #[getter]
    fn folds(&self) -> Vec<((String, String), (String, String))> {
        self.inner
            .folds
            .iter()
            .map(|fold| {
                let range = |value: &alfars_lab::records::FactorDateRange| {
                    (fmt_trading_day(&value.start), fmt_trading_day(&value.end))
                };
                (range(&fold.train), range(&fold.validation))
            })
            .collect()
    }
    #[getter]
    fn final_holdout(&self) -> (String, String) {
        format_factor_research_range(self.inner.final_holdout)
    }
    #[getter]
    fn bins(&self) -> usize {
        self.inner.bins
    }
    #[getter(booksize)]
    fn research_booksize(&self) -> f64 {
        self.inner.booksize
    }
    #[getter(capacity_booksize)]
    fn research_capacity_booksize(&self) -> f64 {
        self.inner.capacity_booksize
    }
    #[getter(participation_cap)]
    fn research_participation_cap(&self) -> f64 {
        self.inner.participation_cap
    }
    #[getter(max_task_allocation_bytes)]
    fn research_max_task_allocation_bytes(&self) -> u64 {
        self.inner.max_task_allocation_bytes
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorBatchTestConfig(family={:?}, candidates={}, fdr_method={:?}, fdr_alpha={:.4}, bins={})",
            self.inner.family,
            self.inner.candidates.len(),
            self.fdr_method(),
            self.inner.fdr_alpha,
            self.inner.bins,
        )
    }
}

pub(super) fn lifecycle_token(
    value: alfars_contracts::domain_ids::expr::FactorLifecycle,
) -> &'static str {
    match value {
        alfars_contracts::domain_ids::expr::FactorLifecycle::Sandbox => "sandbox",
        alfars_contracts::domain_ids::expr::FactorLifecycle::Candidate => "candidate",
        alfars_contracts::domain_ids::expr::FactorLifecycle::Registered => "registered",
        alfars_contracts::domain_ids::expr::FactorLifecycle::Rejected => "rejected",
        alfars_contracts::domain_ids::expr::FactorLifecycle::Invalidated => "invalidated",
        alfars_contracts::domain_ids::expr::FactorLifecycle::Retired => "retired",
    }
}

pub(super) fn freshness_token(
    value: alfars_contracts::domain_ids::expr::FactorFreshness,
) -> &'static str {
    match value {
        alfars_contracts::domain_ids::expr::FactorFreshness::Valid => "valid",
        alfars_contracts::domain_ids::expr::FactorFreshness::Due => "due",
        alfars_contracts::domain_ids::expr::FactorFreshness::Invalid => "invalid",
    }
}

pub(super) fn decision_token(value: alfars_audit::FactorDecisionKind) -> &'static str {
    match value {
        alfars_audit::FactorDecisionKind::Reserve => "reserve",
        alfars_audit::FactorDecisionKind::Register => "register",
        alfars_audit::FactorDecisionKind::Reject => "reject",
        alfars_audit::FactorDecisionKind::MarkDue => "mark_due",
        alfars_audit::FactorDecisionKind::Revalidate => "revalidate",
        alfars_audit::FactorDecisionKind::ConfirmValid => "confirm_valid",
        alfars_audit::FactorDecisionKind::ConfirmDue => "confirm_due",
        alfars_audit::FactorDecisionKind::Invalidate => "invalidate",
        alfars_audit::FactorDecisionKind::Retire => "retire",
    }
}

pub(super) fn power_token(value: &alfars_warehouse::PowerStatus) -> &'static str {
    match value {
        alfars_warehouse::PowerStatus::Adequate => "adequate",
        alfars_warehouse::PowerStatus::InadequateForDeclaredEffect => "inadequate",
        alfars_warehouse::PowerStatus::NotEvaluated { .. } => "not_evaluated",
    }
}

pub(super) fn oos_token(value: alfars_warehouse::OutOfSampleVerdict) -> &'static str {
    match value {
        alfars_warehouse::OutOfSampleVerdict::Fresh => "fresh",
        alfars_warehouse::OutOfSampleVerdict::Reused => "reused",
    }
}

pub(super) fn disposition_token(value: &alfars_lab::CandidateDisposition) -> &'static str {
    match value {
        alfars_lab::CandidateDisposition::Registered => "registered",
        alfars_lab::CandidateDisposition::Rejected { .. } => "rejected",
        alfars_lab::CandidateDisposition::KeptValid => "kept_valid",
        alfars_lab::CandidateDisposition::MarkedDue { .. } => "marked_due",
        alfars_lab::CandidateDisposition::Revalidated => "revalidated",
        alfars_lab::CandidateDisposition::RemainsDue => "remains_due",
        alfars_lab::CandidateDisposition::ExactAlias { .. } => "exact_alias",
    }
}

pub(super) fn admission_rejection_token(
    value: alfars_contracts::domain_ids::expr::FactorAdmissionRejection,
) -> &'static str {
    match value {
        alfars_contracts::domain_ids::expr::FactorAdmissionRejection::MultipleTestingNotSelected => {
            "multiple_testing_not_selected"
        }
        alfars_contracts::domain_ids::expr::FactorAdmissionRejection::HoldoutNotFresh => "holdout_not_fresh",
        alfars_contracts::domain_ids::expr::FactorAdmissionRejection::MinimumEffectNotMet => "minimum_effect_not_met",
        alfars_contracts::domain_ids::expr::FactorAdmissionRejection::PowerNotAdequate => "power_not_adequate",
    }
}

/// Per-candidate evaluation and multiple-testing admission outcome within a FactorBatchReport.
#[pyclass(name = "FactorBatchEntry", from_py_object)]
#[derive(Clone)]
pub struct PyFactorBatchEntry {
    pub(super) inner: alfars_lab::FactorBatchEntry,
}

#[pymethods]
impl PyFactorBatchEntry {
    #[getter]
    fn candidate_id(&self) -> String {
        self.inner.candidate_id.as_str().to_string()
    }
    #[getter]
    fn definition_id(&self) -> String {
        self.inner.definition_id.as_str().to_string()
    }
    #[getter]
    fn release_id(&self) -> String {
        self.inner.release_id.as_str().to_string()
    }
    #[getter]
    fn factor_id(&self) -> u64 {
        self.inner.local_factor_id.as_u64()
    }
    #[getter]
    fn value_id(&self) -> String {
        self.inner.value_id.as_str().to_string()
    }
    #[getter]
    fn performance_id(&self) -> Option<String> {
        self.inner.performance_id.as_ref().map(ToString::to_string)
    }
    #[getter]
    fn attempt_id(&self) -> String {
        self.inner.attempt_id.as_str().to_string()
    }
    #[getter]
    fn representative_id(&self) -> String {
        self.inner.representative_id.as_str().to_string()
    }
    #[getter]
    fn disposition(&self) -> &'static str {
        disposition_token(&self.inner.disposition)
    }
    #[getter]
    fn lifecycle(&self) -> &'static str {
        lifecycle_token(self.inner.lifecycle)
    }
    #[getter]
    fn freshness(&self) -> &'static str {
        freshness_token(self.inner.freshness)
    }
    #[getter]
    fn raw_p_value(&self) -> Option<f64> {
        match self.inner.p_value {
            alfars_warehouse::AttemptPValue::Evaluated {
                raw_two_sided_p_value,
            } => Some(raw_two_sided_p_value),
            alfars_warehouse::AttemptPValue::NotEvaluated { .. } => None,
        }
    }
    #[getter]
    fn effective_p_value(&self) -> f64 {
        self.inner.effective_p_value
    }
    #[getter]
    fn adjusted_q_value(&self) -> f64 {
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
    fn power_status(&self) -> &'static str {
        power_token(&self.inner.power_status)
    }
    #[getter]
    fn out_of_sample_verdict(&self) -> &'static str {
        oos_token(self.inner.out_of_sample_verdict)
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorBatchEntry(factor_id={}, release_id={:?}, disposition={:?}, lifecycle={:?}, adjusted_q_value={:.6})",
            self.inner.local_factor_id.as_u64(),
            self.inner.release_id.as_str(),
            self.disposition(),
            self.lifecycle(),
            self.inner.adjusted_q_value,
        )
    }
}

/// Persisted lifecycle and governance decision record for a warehouse factor release.
#[pyclass(name = "FactorWarehouseRecord", from_py_object)]
#[derive(Clone)]
pub struct PyFactorWarehouseRecord {
    pub(super) inner: alfars_lab::FactorWarehouseRecord,
}

#[pymethods]
impl PyFactorWarehouseRecord {
    #[getter]
    fn release_id(&self) -> String {
        self.inner.release_id.as_str().to_string()
    }
    #[getter]
    fn definition_id(&self) -> String {
        self.inner.definition_id.as_str().to_string()
    }
    #[getter]
    fn display_name(&self) -> String {
        self.inner.display_name.clone()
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
        self.inner.local_factor_id.as_u64()
    }
    #[getter]
    fn family_id(&self) -> String {
        self.inner.family_id.as_str().to_string()
    }
    #[getter]
    fn policy_id(&self) -> String {
        self.inner.policy_id.as_str().to_string()
    }
    #[getter]
    fn cohort_id(&self) -> Option<String> {
        self.inner
            .cohort_id
            .as_ref()
            .map(|id| id.as_str().to_string())
    }
    #[getter]
    fn attempt_id(&self) -> Option<String> {
        self.inner
            .attempt_id
            .as_ref()
            .map(|id| id.as_str().to_string())
    }
    #[getter]
    fn value_id(&self) -> Option<String> {
        self.inner
            .value_id
            .as_ref()
            .map(|id| id.as_str().to_string())
    }
    #[getter]
    fn performance_id(&self) -> Option<String> {
        self.inner
            .performance_id
            .as_ref()
            .map(|id| id.as_str().to_string())
    }
    #[getter]
    fn warehouse_batch_id(&self) -> String {
        self.inner.warehouse_batch_id.as_str().to_string()
    }
    #[getter]
    fn decision_event_id(&self) -> String {
        self.inner.decision_event_id.as_str().to_string()
    }
    #[getter]
    fn decision(&self) -> &'static str {
        decision_token(self.inner.decision)
    }
    #[getter]
    fn admission_rejections(&self) -> Vec<&'static str> {
        self.inner
            .admission_rejections
            .iter()
            .copied()
            .map(admission_rejection_token)
            .collect()
    }
    #[getter]
    fn lifecycle(&self) -> &'static str {
        lifecycle_token(self.inner.lifecycle)
    }
    #[getter]
    fn freshness(&self) -> &'static str {
        freshness_token(self.inner.freshness)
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
    fn power_status(&self) -> Option<&'static str> {
        self.inner.power_status.as_ref().map(power_token)
    }
    #[getter]
    fn out_of_sample_verdict(&self) -> Option<&'static str> {
        self.inner.out_of_sample_verdict.map(oos_token)
    }
    #[getter]
    fn actor(&self) -> String {
        self.inner.actor.clone()
    }
    #[getter]
    fn reason(&self) -> String {
        self.inner.reason.clone()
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

    fn __repr__(&self) -> String {
        format!(
            "FactorWarehouseRecord(factor_id={}, display_name={:?}, lifecycle={:?}, freshness={:?}, decision={:?}, is_current={})",
            self.inner.local_factor_id.as_u64(),
            self.inner.display_name,
            self.lifecycle(),
            self.freshness(),
            self.decision(),
            self.inner.is_current,
        )
    }
}

/// Paginated query result of FactorWarehouseRecord entries.
#[pyclass(name = "FactorWarehousePage", from_py_object)]
#[derive(Clone)]
pub struct PyFactorWarehousePage {
    pub(super) inner: alfars_lab::FactorWarehousePage,
}

#[pymethods]
impl PyFactorWarehousePage {
    #[getter]
    fn records(&self) -> Vec<PyFactorWarehouseRecord> {
        self.inner
            .records
            .iter()
            .cloned()
            .map(|inner| PyFactorWarehouseRecord { inner })
            .collect()
    }
    #[getter]
    fn next_after_release_id(&self) -> Option<String> {
        self.inner
            .next_after_release_id
            .as_ref()
            .map(|id| id.as_str().to_string())
    }

    /// Convert records in this warehouse page to a Polars DataFrame.
    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let batch =
            crate::declarative_warehouse::legacy_records_to_record_batch(&self.inner.records)?;
        crate::arrow_bridge::record_batch_to_polars(py, batch)
    }

    /// Return a Polars (default) or pandas summary table of records in this page.
    #[pyo3(signature = (*, as_polars=true))]
    fn summary_table<'py>(&self, py: Python<'py>, as_polars: bool) -> PyResult<Bound<'py, PyAny>> {
        let batch =
            crate::declarative_warehouse::legacy_records_to_record_batch(&self.inner.records)?;
        if as_polars {
            crate::arrow_bridge::record_batch_to_polars(py, batch)
        } else {
            crate::arrow_bridge::record_batch_to_pandas(py, batch)
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorWarehousePage(records={}, has_next={})",
            self.inner.records.len(),
            self.inner.next_after_release_id.is_some(),
        )
    }
}

/// Chronological governance decision history for a single factor release.
#[pyclass(name = "FactorHistory", from_py_object)]
#[derive(Clone)]
pub struct PyFactorHistory {
    pub(super) inner: alfars_lab::FactorHistory,
}

#[pymethods]
impl PyFactorHistory {
    #[getter]
    fn release_id(&self) -> String {
        self.inner.release_id.as_str().to_string()
    }
    #[getter]
    fn records(&self) -> Vec<PyFactorWarehouseRecord> {
        self.inner
            .records
            .iter()
            .cloned()
            .map(|inner| PyFactorWarehouseRecord { inner })
            .collect()
    }
    #[getter]
    fn current(&self) -> PyFactorWarehouseRecord {
        PyFactorWarehouseRecord {
            inner: self.inner.current.clone(),
        }
    }
    #[getter]
    fn next_event_id(&self) -> Option<String> {
        self.inner
            .next_event_id
            .as_ref()
            .map(|id| id.as_str().to_string())
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorHistory(release_id={:?}, records={}, current_lifecycle={:?})",
            self.inner.release_id.as_str(),
            self.inner.records.len(),
            lifecycle_token(self.inner.current.lifecycle),
        )
    }
}

/// Auditable cohort evaluation or policy-revision batch report from the factor warehouse.
#[pyclass(name = "FactorBatchReport", from_py_object)]
#[derive(Clone)]
pub struct PyFactorBatchReport {
    pub(super) inner: alfars_lab::FactorBatchReport,
}

#[pymethods]
impl PyFactorBatchReport {
    #[getter]
    fn family_id(&self) -> String {
        self.inner.family_id.as_str().to_string()
    }
    #[getter]
    fn policy_id(&self) -> String {
        self.inner.policy_id.as_str().to_string()
    }
    #[getter]
    fn trigger(&self) -> &'static str {
        match self.inner.trigger {
            alfars_warehouse::MultipleTestingTrigger::Cohort(_) => "cohort",
            alfars_warehouse::MultipleTestingTrigger::PolicyRevision(_) => "policy_revision",
        }
    }
    #[getter]
    fn cohort_id(&self) -> Option<String> {
        self.inner
            .cohort_id
            .as_ref()
            .map(|id| id.as_str().to_string())
    }
    #[getter]
    fn warehouse_batch_id(&self) -> String {
        self.inner.warehouse_batch_id.as_str().to_string()
    }
    #[getter]
    fn entries(&self) -> Vec<PyFactorBatchEntry> {
        self.inner
            .entries
            .iter()
            .cloned()
            .map(|inner| PyFactorBatchEntry { inner })
            .collect()
    }
    #[getter]
    fn accepted(&self) -> Vec<PyFactorBatchEntry> {
        self.inner
            .entries
            .iter()
            .filter(|entry| {
                matches!(
                    entry.disposition,
                    alfars_lab::CandidateDisposition::Registered
                        | alfars_lab::CandidateDisposition::KeptValid
                        | alfars_lab::CandidateDisposition::Revalidated
                )
            })
            .cloned()
            .map(|inner| PyFactorBatchEntry { inner })
            .collect()
    }
    #[getter]
    fn rejected(&self) -> Vec<PyFactorBatchEntry> {
        self.inner
            .entries
            .iter()
            .filter(|entry| {
                matches!(
                    entry.disposition,
                    alfars_lab::CandidateDisposition::Rejected { .. }
                )
            })
            .cloned()
            .map(|inner| PyFactorBatchEntry { inner })
            .collect()
    }
    #[getter]
    fn due(&self) -> Vec<PyFactorBatchEntry> {
        self.inner
            .entries
            .iter()
            .filter(|entry| {
                matches!(
                    entry.disposition,
                    alfars_lab::CandidateDisposition::MarkedDue { .. }
                        | alfars_lab::CandidateDisposition::RemainsDue
                )
            })
            .cloned()
            .map(|inner| PyFactorBatchEntry { inner })
            .collect()
    }
    #[getter]
    fn aliases(&self) -> Vec<PyFactorBatchEntry> {
        self.inner
            .entries
            .iter()
            .filter(|entry| {
                matches!(
                    entry.disposition,
                    alfars_lab::CandidateDisposition::ExactAlias { .. }
                )
            })
            .cloned()
            .map(|inner| PyFactorBatchEntry { inner })
            .collect()
    }
    #[getter]
    fn lifecycle_updates(&self) -> Vec<PyFactorWarehouseRecord> {
        self.inner
            .lifecycle_updates
            .iter()
            .cloned()
            .map(|inner| PyFactorWarehouseRecord { inner })
            .collect()
    }
    #[getter(max_task_allocation_bytes)]
    fn batch_max_task_allocation_bytes(&self) -> u64 {
        self.inner.resource_plan.max_task_allocation_bytes
    }
    #[getter]
    fn planned_peak_bytes(&self) -> u64 {
        self.inner.resource_plan.planned_peak_bytes
    }
    #[getter]
    fn planned_parallel_representatives(&self) -> u32 {
        self.inner.resource_plan.planned_parallel_representatives
    }
    #[getter]
    fn cpu_permits(&self) -> u32 {
        self.inner.resource_plan.cpu_permits
    }
    #[getter]
    fn multiple_testing_fingerprint(&self) -> String {
        self.inner.multiple_testing_fingerprint.clone()
    }
    #[getter]
    fn similarity_fingerprint(&self) -> Option<String> {
        self.inner.similarity_fingerprint.clone()
    }
    #[getter]
    fn decision_event_ids(&self) -> Vec<String> {
        self.inner
            .decision_event_ids
            .iter()
            .map(|id| id.as_str().to_string())
            .collect()
    }
    #[getter]
    fn source_batch_digest(&self) -> String {
        self.inner.source_batch_digest.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "FactorBatchReport(trigger={:?}, family_id={:?}, entries={}, lifecycle_updates={})",
            self.trigger(),
            self.inner.family_id.as_str(),
            self.inner.entries.len(),
            self.inner.lifecycle_updates.len(),
        )
    }
}
