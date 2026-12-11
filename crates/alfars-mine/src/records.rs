//! Owner-complete canonical mining request, allocation preflight, score evidence,
//! run record, and external source/checkpoint contracts.

use std::collections::HashSet;
use std::hash::Hash;

use serde::{Deserialize, Serialize};

use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_core::time::{DateRange, Timestamp};
use alfars_expr::OperatorRegistry;

use crate::error::MineError;
use crate::grammar::{
    MAX_MINE_EXPR_DEPTH, MineExternalCandidateDisposition, PerturbationDecl, ProvenanceLog,
    SimplifyDecl, SourceProvenance,
};
use crate::hash::{is_valid_digest, sha256_domain_bytes, sha256_domain_json, sha256_domain_slices};

const RUN_FORMAT: u16 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MinePhase {
    Train,
    Validation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum MineRunSourceDecl {
    Gp,
    ExternalModel(MineExternalModelDecl),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineExternalModelDecl {
    pub provider: String,
    pub model: String,
    pub request_template: String,
    pub max_candidates: u64,
    pub timeout_micros: u64,
    pub temperature: f64,
    pub max_tokens: u64,
    pub max_response_bytes: u64,
    pub endpoint: String,
    pub api_key_file: String,
}

impl MineExternalModelDecl {
    pub fn validate(&self) -> Result<(), String> {
        let endpoint = reqwest::Url::parse(&self.endpoint).ok();
        let credential = std::path::Path::new(&self.api_key_file);
        if self.provider.is_empty()
            || self.provider.len() > 64
            || !self.provider.bytes().all(|byte| {
                byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_' || byte == b'-'
            })
            || self.model.trim().is_empty()
            || self.model.len() > 128
            || self.request_template.trim().is_empty()
            || self.request_template.len() > 16_384
            || self.max_candidates == 0
            || self.timeout_micros == 0
            || !self.temperature.is_finite()
            || self.temperature < 0.0
            || self.temperature > 2.0
            || self.max_tokens == 0
            || self.max_response_bytes == 0
            || self.max_response_bytes > 1_048_576
            || self.api_key_file.trim().is_empty()
            || self.api_key_file.len() > 4096
            || self.api_key_file.contains('\0')
            || !(credential.is_absolute() || self.api_key_file.starts_with("~/"))
            || credential
                .components()
                .any(|component| component == std::path::Component::ParentDir)
            || endpoint.as_ref().is_none_or(|url| {
                url.scheme() != "https"
                    || url.host_str().is_none()
                    || !url.username().is_empty()
                    || url.password().is_some()
                    || url.query().is_some()
                    || url.fragment().is_some()
                    || !url.path().ends_with("/chat/completions")
            })
        {
            return Err("invalid external Mine model declaration".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineRunRequest {
    pub objective: String,
    pub universe: Vec<u64>,
    pub operators: Vec<String>,
    pub fields: Vec<String>,
    pub train: DateRange,
    pub validation: DateRange,
    pub test: Option<DateRange>,
    pub budget: u64,
    pub max_task_allocation_bytes: u64,
    pub source: MineRunSourceDecl,
}

impl MineRunRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.objective != "rank_ic"
            || self.universe.is_empty()
            || self.operators.is_empty()
            || self.fields.is_empty()
            || !(6..=4096).contains(&self.budget)
            || self.max_task_allocation_bytes == 0
            || !unique(&self.universe)
            || self.universe.contains(&0)
            || !self.universe.windows(2).all(|pair| pair[0] < pair[1])
            || !unique(&self.operators)
            || !unique(&self.fields)
            || self.operators.iter().any(|value| value.trim().is_empty())
            || self.fields.iter().any(|value| value.trim().is_empty())
            || self.train.end() >= self.validation.start()
            || self
                .test
                .is_some_and(|test| self.validation.end() >= test.start())
        {
            return Err("invalid MineRun request".into());
        }
        if let MineRunSourceDecl::ExternalModel(decl) = &self.source {
            decl.validate()?;
            if decl.max_candidates > 16 || decl.max_candidates > self.budget / 2 {
                return Err("external Mine candidate bound exceeds the request budget".into());
            }
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        serde_json::to_vec(self).map_err(|error| error.to_string())
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, String> {
        let value: Self = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        value.validate()?;
        if value.encode_canonical()? != bytes {
            return Err("non-canonical MineRun request".into());
        }
        Ok(value)
    }

    pub fn deterministic_fingerprint(&self) -> Result<String, String> {
        let encoded = self.encode_canonical()?;
        sha256_domain_bytes(b"alfars.mine-run-request\0", &encoded).map_err(str::to_string)
    }

    /// Validates every operator in `self.operators` exists in `OperatorRegistry::platform()`.
    ///
    /// Returns `Err(format!("unknown Expr operator {unknown:?}"))` on the first unknown operator.
    pub fn validate_operators(&self) -> Result<(), String> {
        let operators = OperatorRegistry::platform();
        if let Some(unknown) = self
            .operators
            .iter()
            .find(|operator| operators.resolve(operator).is_none())
        {
            return Err(format!("unknown Expr operator {unknown:?}"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MineTaskAllocationPlan {
    pub planned_peak_bytes: u64,
}

fn allocation_u64(value: usize) -> Result<u64, String> {
    u64::try_from(value).map_err(|_| "Mine allocation accounting overflow".into())
}

fn allocation_add(left: u64, right: u64) -> Result<u64, String> {
    left.checked_add(right)
        .ok_or_else(|| "Mine allocation accounting overflow".into())
}

fn allocation_mul(left: u64, right: u64) -> Result<u64, String> {
    left.checked_mul(right)
        .ok_or_else(|| "Mine allocation accounting overflow".into())
}

fn allocation_sum(values: impl IntoIterator<Item = u64>) -> Result<u64, String> {
    values.into_iter().try_fold(0u64, allocation_add)
}

fn allocation_range_days(window: DateRange) -> Result<u64, String> {
    u64::from(window.end().days())
        .checked_sub(u64::from(window.start().days()))
        .and_then(|days| days.checked_add(1))
        .ok_or_else(|| "Mine allocation date range overflow".into())
}

fn maximum_expression_bytes(request: &MineRunRequest) -> Result<u64, String> {
    let registry = OperatorRegistry::platform();
    let mut current = 0u64;
    let mut has_field = false;
    for field in &request.fields {
        has_field = true;
        let len = allocation_add(3, allocation_u64(field.len())?)?;
        current = current.max(len);
    }
    if !has_field {
        return Err("Mine allocation requires one terminal".to_string());
    }
    for _ in 1..MAX_MINE_EXPR_DEPTH {
        let mut next = current;
        for name in &request.operators {
            let contract = registry
                .resolve(name)
                .ok_or_else(|| format!("unknown Mine operator {name:?}"))?;
            let mut rendered = allocation_add(allocation_u64(name.len())?, 2)?;
            for (ordinal, input) in contract.input_schema.iter().enumerate() {
                if ordinal > 0 {
                    rendered = allocation_add(rendered, 2)?;
                }
                rendered = allocation_add(rendered, if input.is_parameter { 4 } else { current })?;
            }
            next = next.max(rendered);
        }
        current = next;
    }
    Ok(current)
}

/// Checked, conservative upper bound for the largest Mine-owned live stage.
/// It intentionally models logical capacities rather than allocator/RSS
/// behavior. The stage maxima cover panel+wire capture, retained phase and
/// checkpoint encodings, both evaluators, GP/equivalence rows, external
/// request/response/checkpoint/source owners, the final run encoding, and the
/// returned artifact vector.
pub fn mine_task_allocation_plan(
    request: &MineRunRequest,
    external_body_bytes: Option<usize>,
) -> Result<MineTaskAllocationPlan, String> {
    request.validate()?;
    const OWNER_BASE: u64 = 64 * 1024;
    const SECRET_BOUND: u64 = 16 * 1024;
    const JSON_CELL_BOUND: u64 = 96;

    let train_days = allocation_range_days(request.train)?;
    let validation_days = allocation_range_days(request.validation)?;
    let maximum_days = train_days.max(validation_days);
    let instruments = allocation_u64(request.universe.len())?;
    let candidate_fields = allocation_u64(request.fields.len())?;
    let candidate_cells =
        allocation_mul(allocation_mul(maximum_days, instruments)?, candidate_fields)?;
    let label_cells = allocation_mul(allocation_mul(maximum_days, instruments)?, 2)?;
    let all_cells = allocation_add(candidate_cells, label_cells)?;
    let axes = allocation_add(
        allocation_mul(maximum_days, 8)?,
        allocation_mul(instruments, 8)?,
    )?;
    let mut declaration_bytes = 0u64;
    for value in request.fields.iter().chain(&request.operators) {
        declaration_bytes = allocation_add(declaration_bytes, allocation_u64(value.len())?)?;
    }
    // The cap value is itself serialized in the request. Reserve the closed
    // maximum u64 decimal width so the required peak is independent of the
    // cap being tested (and therefore has a stable exact-cap fixed point).
    let encoded_request_bytes = allocation_u64(request.encode_canonical()?.len())?;
    let cap_digits = allocation_u64(request.max_task_allocation_bytes.to_string().len())?;
    let request_bytes = encoded_request_bytes
        .checked_sub(cap_digits)
        .and_then(|bytes| bytes.checked_add(20))
        .ok_or_else(|| "Mine request allocation accounting overflow".to_string())?;
    let wire_cell_bytes = allocation_add(
        allocation_u64(std::mem::size_of::<f64>())?,
        allocation_u64(std::mem::size_of::<
            Option<alfars_contracts::market::missing::MissingReason>,
        >())?,
    )?;

    // Pool panels and their independent persisted wires coexist while Diag
    // builds participation and label evidence.
    let phase_typed_peak = allocation_sum([
        allocation_mul(allocation_mul(all_cells, wire_cell_bytes)?, 2)?,
        allocation_mul(axes, 6)?,
        allocation_mul(allocation_mul(maximum_days, instruments)?, 17)?,
        allocation_mul(label_cells, 24)?,
        allocation_mul(declaration_bytes, 8)?,
        OWNER_BASE,
    ])?;
    // Closed JSON owners use finite numbers and closed enum/string tags. This
    // is the exact declared per-cell capacity reserved for owner encoding.
    let phase_owner_bytes = allocation_sum([
        allocation_mul(all_cells, JSON_CELL_BOUND)?,
        allocation_mul(axes, 32)?,
        allocation_mul(declaration_bytes, 8)?,
        request_bytes,
        OWNER_BASE,
    ])?;
    let capture_peak = allocation_sum([phase_typed_peak, allocation_mul(phase_owner_bytes, 2)?])?;
    let checkpoint_peak = allocation_sum([
        allocation_mul(phase_typed_peak, 2)?,
        allocation_mul(phase_owner_bytes, 4)?,
        allocation_mul(request_bytes, 4)?,
        OWNER_BASE,
    ])?;

    let expression_bytes = maximum_expression_bytes(request)?;
    let candidate_owner_bytes = allocation_sum([
        allocation_u64(std::mem::size_of::<MineCandidateScore>())?,
        allocation_mul(expression_bytes, 8)?,
        4096,
    ])?;
    let population = 50u64.min(request.budget / 2);
    let gp_search_peak = allocation_sum([
        allocation_mul(phase_typed_peak, 2)?,
        allocation_mul(
            candidate_owner_bytes,
            allocation_add(request.budget, population)?,
        )?,
        allocation_mul(phase_owner_bytes, 2)?,
        OWNER_BASE,
    ])?;

    let external_config_bytes = match &request.source {
        MineRunSourceDecl::Gp => 0,
        MineRunSourceDecl::ExternalModel(declaration) => allocation_sum([
            allocation_u64(declaration.provider.len())?,
            allocation_u64(declaration.model.len())?,
            allocation_u64(declaration.request_template.len())?,
            allocation_u64(declaration.endpoint.len())?,
            allocation_u64(declaration.api_key_file.len())?,
        ])?,
    };
    let external_candidates = match &request.source {
        MineRunSourceDecl::Gp => 0,
        MineRunSourceDecl::ExternalModel(declaration) => declaration.max_candidates,
    };
    let response_bytes = match &request.source {
        MineRunSourceDecl::Gp => 0,
        MineRunSourceDecl::ExternalModel(declaration) => declaration.max_response_bytes,
    };
    let body_bytes = allocation_u64(external_body_bytes.unwrap_or(0))?;
    let external_source_peak = allocation_sum([
        allocation_mul(body_bytes, 2)?,
        allocation_mul(response_bytes, 4)?,
        allocation_mul(candidate_owner_bytes, external_candidates)?,
        allocation_mul(external_config_bytes, 8)?,
        if external_candidates == 0 {
            0
        } else {
            SECRET_BOUND
        },
        OWNER_BASE,
    ])?;
    let external_checkpoint_peak = allocation_sum([
        allocation_mul(external_source_peak, 2)?,
        allocation_mul(request_bytes, 2)?,
        OWNER_BASE,
    ])?;
    let string_slot = allocation_add(allocation_u64(std::mem::size_of::<String>())?, 256)?;
    let publication_peak = allocation_sum([
        allocation_mul(phase_owner_bytes, 2)?,
        allocation_mul(candidate_owner_bytes, request.budget)?,
        allocation_mul(candidate_owner_bytes, request.budget)?,
        external_source_peak,
        allocation_mul(string_slot, 4)?,
        OWNER_BASE,
    ])?;
    let planned_peak_bytes = [
        capture_peak,
        checkpoint_peak,
        gp_search_peak,
        external_checkpoint_peak,
        publication_peak,
    ]
    .into_iter()
    .max()
    .ok_or_else(|| "Mine allocation plan has no stages".to_string())?;
    if planned_peak_bytes > request.max_task_allocation_bytes {
        return Err(format!(
            "Mine requires {planned_peak_bytes} planned bytes, max_task_allocation_bytes is {}",
            request.max_task_allocation_bytes
        ));
    }
    Ok(MineTaskAllocationPlan { planned_peak_bytes })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineGpExecutionDecl {
    pub algorithm: String,
    pub population_size: u64,
    pub max_generations: u64,
    pub operators: Vec<String>,
    pub terminals: Vec<String>,
    pub max_depth: u64,
    pub tournament_size: u64,
    pub elitism: u64,
    pub crossover_rate: f64,
    pub mutation_rate: f64,
    pub stall_generations: u64,
    pub seed: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum MineSourcePlanDecl {
    Gp(MineGpExecutionDecl),
    ExternalModel(MineExternalRequestPlan),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineExternalRequestPlan {
    pub provider: String,
    pub endpoint: String,
    pub model: String,
    pub api_key_file: String,
    pub temperature: f64,
    pub max_tokens: u64,
    pub max_candidates: u64,
    pub prompt_hash: String,
    pub request_body_fingerprint: String,
    pub max_response_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MineScoreRejection {
    NoEligibleDates,
    EvaluationError,
    NonFiniteDatedRankIc,
    NotSelectedForValidation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MineScoreEvidence {
    Measured {
        signed_mean_rank_ic: f64,
        measured_dates: u64,
    },
    Rejected {
        reason: MineScoreRejection,
    },
}

impl MineScoreEvidence {
    #[must_use]
    pub fn signed_score(&self) -> Option<f64> {
        match self {
            Self::Measured {
                signed_mean_rank_ic,
                ..
            } => Some(*signed_mean_rank_ic),
            Self::Rejected { .. } => None,
        }
    }

    fn is_valid(&self) -> bool {
        match self {
            Self::Measured {
                signed_mean_rank_ic,
                measured_dates,
            } => signed_mean_rank_ic.is_finite() && *measured_dates > 0,
            Self::Rejected { .. } => true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MineEquivalenceDisposition {
    Distinct,
    CanonicalDuplicate,
    NumericEquivalent,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineEquivalenceEvidence {
    pub disposition: MineEquivalenceDisposition,
    pub canonical_representative: String,
    pub numeric_representative: Option<String>,
    pub similarity: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineCandidateScore {
    pub expression: String,
    pub canonical_expression: String,
    pub provenance: SourceProvenance,
    pub generation: u64,
    pub ordinal: u64,
    pub train: MineScoreEvidence,
    pub validation: MineScoreEvidence,
    pub equivalence: MineEquivalenceEvidence,
    pub simplification: SimplifyDecl,
    pub direction: Option<FactorDirection>,
    pub node_count: u64,
}

impl MineCandidateScore {
    pub fn validate(&self) -> Result<(), String> {
        if self.expression.is_empty()
            || self.canonical_expression.is_empty()
            || self.direction.is_some()
            || !self.train.is_valid()
            || !self.validation.is_valid()
            || self.node_count == 0
            || self.equivalence.canonical_representative.is_empty()
            || self
                .equivalence
                .similarity
                .is_some_and(|value| !value.is_finite() || !(-1.0..=1.0).contains(&value))
        {
            return Err("invalid Mine candidate score".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineExternalCompletionDecl {
    pub source_batch_fingerprint: String,
    pub provider_response_id: String,
    pub returned_model: String,
    pub finish_reason: String,
    pub accepted_candidates: u64,
    pub rejected_candidates: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineExternalSourceId {
    pub role: String,
    pub payload_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineRunRecord {
    pub format_version: u16,
    pub task_id: String,
    pub request: MineRunRequest,
    pub request_fingerprint: String,
    pub execution_fingerprint: String,
    pub input_fingerprint: String,
    pub cutoff_micros: u64,
    pub cutoff_fingerprint: String,
    pub generation: u64,
    pub test_declaration_fingerprint: String,
    pub market: String,
    pub calendar_fingerprint: String,
    pub source_plan: MineSourcePlanDecl,
    pub source_completion: Option<MineExternalCompletionDecl>,
    pub source_artifact: Option<MineExternalSourceId>,
    pub train_input_fingerprint: String,
    pub validation_input_fingerprint: Option<String>,
    pub perturbation: PerturbationDecl,
    pub provenance: ProvenanceLog,
    pub candidates: Vec<MineCandidateScore>,
    pub recommendations: Vec<(String, f64)>,
    pub train_evaluations: u64,
    pub validation_evaluations: u64,
    pub budget_used: u64,
    pub deterministic_fingerprint: String,
}

impl MineRunRecord {
    pub fn recompute_fingerprint(&self) -> Result<String, String> {
        let mut value = self.clone();
        value.deterministic_fingerprint.clear();
        let bytes = serde_json::to_vec(&value).map_err(|error| error.to_string())?;
        sha256_domain_bytes(b"alfars.mine-run-record\0", &bytes).map_err(str::to_string)
    }

    pub fn seal(mut self) -> Result<Self, String> {
        self.deterministic_fingerprint = self.recompute_fingerprint()?;
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.request.validate()?;
        let source_valid = match (&self.request.source, &self.source_plan) {
            (MineRunSourceDecl::Gp, MineSourcePlanDecl::Gp(_)) => {
                self.source_completion.is_none() && self.source_artifact.is_none()
            }
            (
                MineRunSourceDecl::ExternalModel(declaration),
                MineSourcePlanDecl::ExternalModel(plan),
            ) => self
                .source_completion
                .as_ref()
                .zip(self.source_artifact.as_ref())
                .is_some_and(|(completion, artifact)| {
                    plan.provider == declaration.provider
                        && plan.endpoint == declaration.endpoint
                        && plan.model == declaration.model
                        && plan.api_key_file == declaration.api_key_file
                        && plan.temperature == declaration.temperature
                        && plan.max_tokens == declaration.max_tokens
                        && plan.max_candidates == declaration.max_candidates
                        && plan.max_response_bytes == declaration.max_response_bytes
                        && completion.source_batch_fingerprint == artifact.payload_fingerprint
                        && completion.returned_model == declaration.model
                        && completion.finish_reason == "stop"
                        && completion.accepted_candidates > 0
                        && artifact.role == "mine-source"
                }),
            _ => false,
        };
        let total_evaluations = self
            .train_evaluations
            .checked_add(self.validation_evaluations)
            .ok_or_else(|| "MineRun evaluation count overflow".to_string())?;
        if self.format_version != RUN_FORMAT
            || self.task_id.is_empty()
            || self.request_fingerprint != self.request.deterministic_fingerprint()?
            || self.execution_fingerprint.is_empty()
            || self.input_fingerprint.is_empty()
            || self.cutoff_fingerprint.is_empty()
            || self.market != "CN"
            || self.calendar_fingerprint.is_empty()
            || self.train_input_fingerprint.is_empty()
            || self
                .validation_input_fingerprint
                .as_ref()
                .is_none_or(String::is_empty)
            || self.budget_used != total_evaluations
            || self.budget_used > self.request.budget
            || !source_valid
            || self
                .candidates
                .iter()
                .any(|candidate| candidate.validate().is_err())
            || self.recommendations.iter().any(|(expression, score)| {
                expression.is_empty()
                    || !score.is_finite()
                    || !self.candidates.iter().any(|candidate| {
                        candidate.canonical_expression == *expression
                            && candidate.validation.signed_score() == Some(*score)
                    })
            })
            || self.recompute_fingerprint()? != self.deterministic_fingerprint
        {
            return Err("invalid MineRun record".into());
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        serde_json::to_vec(self).map_err(|error| error.to_string())
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, String> {
        let value: Self = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        value.validate()?;
        if value.encode_canonical()? != bytes {
            return Err("non-canonical MineRun record".into());
        }
        Ok(value)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineExternalCandidateEvidence {
    pub ordinal: u64,
    pub expression: String,
    pub rationale: Option<String>,
    pub disposition: MineExternalCandidateDisposition,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineExternalSourceBatch {
    pub format_version: u16,
    pub request_fingerprint: String,
    pub provider: String,
    pub requested_model: String,
    pub provider_response_id: String,
    pub returned_model: String,
    pub finish_reason: String,
    pub prompt_hash: String,
    pub request_body_fingerprint: String,
    pub candidates: Vec<MineExternalCandidateEvidence>,
    pub accepted_count: u64,
    pub rejected_count: u64,
    pub deterministic_fingerprint: String,
}

impl MineExternalSourceBatch {
    pub fn recompute_fingerprint(&self) -> Result<String, String> {
        let mut value = self.clone();
        value.deterministic_fingerprint.clear();
        let bytes = serde_json::to_vec(&value).map_err(|error| error.to_string())?;
        sha256_domain_bytes(b"alfars.mine-external-source-batch\0", &bytes).map_err(str::to_string)
    }

    pub fn seal(mut self) -> Result<Self, String> {
        self.deterministic_fingerprint = self.recompute_fingerprint()?;
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), String> {
        let total = allocation_u64(self.candidates.len())?;
        let accepted = allocation_u64(
            self.candidates
                .iter()
                .filter(|candidate| {
                    matches!(
                        candidate.disposition,
                        MineExternalCandidateDisposition::Accepted { .. }
                    )
                })
                .count(),
        )?;
        let expected_rejected = total
            .checked_sub(accepted)
            .ok_or_else(|| "invalid Mine external source batch".to_string())?;
        if self.format_version != RUN_FORMAT
            || self.request_fingerprint.is_empty()
            || self.provider.is_empty()
            || self.requested_model.is_empty()
            || self.provider_response_id.is_empty()
            || self.returned_model != self.requested_model
            || self.finish_reason != "stop"
            || self.prompt_hash.is_empty()
            || self.request_body_fingerprint.is_empty()
            || self.candidates.is_empty()
            || self
                .candidates
                .iter()
                .enumerate()
                .any(|(ordinal, candidate)| {
                    u64::try_from(ordinal).ok() != Some(candidate.ordinal)
                        || candidate.expression.trim().is_empty()
                        || matches!(
                            &candidate.disposition,
                            MineExternalCandidateDisposition::Accepted {
                                canonical_expression
                            } if canonical_expression.is_empty()
                        )
                })
            || accepted != self.accepted_count
            || expected_rejected != self.rejected_count
            || self.recompute_fingerprint()? != self.deterministic_fingerprint
        {
            return Err("invalid Mine external source batch".into());
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        serde_json::to_vec(self).map_err(|error| error.to_string())
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, String> {
        let value: Self = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        value.validate()?;
        if value.encode_canonical()? != bytes {
            return Err("non-canonical Mine external source batch".into());
        }
        Ok(value)
    }

    /// Builds the canonical external completion declaration from this sealed batch.
    #[must_use]
    pub fn completion_decl(&self) -> MineExternalCompletionDecl {
        MineExternalCompletionDecl {
            source_batch_fingerprint: self.deterministic_fingerprint.clone(),
            provider_response_id: self.provider_response_id.clone(),
            returned_model: self.returned_model.clone(),
            finish_reason: self.finish_reason.clone(),
            accepted_candidates: self.accepted_count,
            rejected_candidates: self.rejected_count,
        }
    }

    /// Builds the canonical external source artifact descriptor from this sealed batch.
    #[must_use]
    pub fn source_id(&self) -> MineExternalSourceId {
        MineExternalSourceId {
            role: "mine-source".into(),
            payload_fingerprint: self.deterministic_fingerprint.clone(),
        }
    }
}

#[allow(
    clippy::large_enum_variant,
    reason = "Preserves frozen canonical JSON wire representation and downstream pattern matches on MineExternalRequestState::Completed"
)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MineExternalRequestState {
    Running,
    Completed {
        source_batch: MineExternalSourceBatch,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineExternalRequestCheckpoint {
    pub format_version: u16,
    pub graph_id: String,
    pub graph_submitted_at_micros: u64,
    pub task_id: String,
    pub execution_instance_id: String,
    pub request_fingerprint: String,
    pub local_request_id: String,
    pub source_batch_ordinal: u64,
    pub plan: MineExternalRequestPlan,
    pub state: MineExternalRequestState,
    pub deterministic_fingerprint: String,
}

impl MineExternalRequestCheckpoint {
    pub fn recompute_fingerprint(&self) -> Result<String, String> {
        let mut value = self.clone();
        value.deterministic_fingerprint.clear();
        let bytes = serde_json::to_vec(&value).map_err(|error| error.to_string())?;
        sha256_domain_bytes(b"alfars.mine.external-request-checkpoint\0", &bytes)
            .map_err(str::to_string)
    }

    pub fn seal(mut self) -> Result<Self, String> {
        self.deterministic_fingerprint = self.recompute_fingerprint()?;
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.format_version != RUN_FORMAT
            || self.graph_id.is_empty()
            || self.task_id.is_empty()
            || !is_valid_digest(&self.execution_instance_id)
            || !is_valid_digest(&self.request_fingerprint)
            || !is_valid_digest(&self.local_request_id)
            || self.source_batch_ordinal != 0
            || self.plan.provider.is_empty()
            || self.plan.endpoint.is_empty()
            || self.plan.model.is_empty()
            || self.plan.api_key_file.is_empty()
            || !is_valid_digest(&self.plan.prompt_hash)
            || !is_valid_digest(&self.plan.request_body_fingerprint)
            || self.plan.max_candidates == 0
            || self.plan.max_response_bytes == 0
            || local_external_request_id(
                &self.graph_id,
                &self.task_id,
                &self.execution_instance_id,
                &self.request_fingerprint,
                &self.plan.provider,
                &self.plan.endpoint,
                &self.plan.model,
            ) != self.local_request_id
            || matches!(
                &self.state,
                MineExternalRequestState::Completed { source_batch }
                    if source_batch.validate().is_err()
                        || source_batch.request_fingerprint != self.request_fingerprint
                        || source_batch.provider != self.plan.provider
                        || source_batch.requested_model != self.plan.model
                        || source_batch.prompt_hash != self.plan.prompt_hash
                        || source_batch.request_body_fingerprint
                            != self.plan.request_body_fingerprint
            )
            || self.recompute_fingerprint()? != self.deterministic_fingerprint
        {
            return Err("invalid Mine external request checkpoint".into());
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        serde_json::to_vec(self).map_err(|error| error.to_string())
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, String> {
        let value: Self = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        value.validate()?;
        if value.encode_canonical()? != bytes {
            return Err("non-canonical Mine external request checkpoint".into());
        }
        Ok(value)
    }
}

#[must_use]
pub fn local_external_request_id(
    graph_id: &str,
    task_id: &str,
    execution_instance_id: &str,
    request_fingerprint: &str,
    provider: &str,
    endpoint: &str,
    model: &str,
) -> String {
    sha256_domain_slices(
        b"alfars.mine.external-request\0",
        &[
            graph_id.as_bytes(),
            task_id.as_bytes(),
            execution_instance_id.as_bytes(),
            request_fingerprint.as_bytes(),
            provider.as_bytes(),
            endpoint.as_bytes(),
            model.as_bytes(),
        ],
        Some(0),
    )
    .unwrap_or_default()
}

fn unique<T: Eq + Hash>(values: &[T]) -> bool {
    let mut seen = HashSet::with_capacity(values.len());
    values.iter().all(|value| seen.insert(value))
}

/// Deterministic 64-bit GP seed from domain `"alfars.mine-gp-seed\0"` over compact JSON
/// `(request_fingerprint, train_input_fingerprint, validation_input_fingerprint, cutoff_micros, generation)`,
/// parsing the leading 16 lowercase hex chars as big-endian `u64`.
pub fn derive_gp_seed(
    request_fingerprint: &str,
    train_input_fingerprint: &str,
    validation_input_fingerprint: &str,
    cutoff_micros: u64,
    generation: u64,
) -> Result<u64, MineError> {
    let seed_hash = sha256_domain_json(
        b"alfars.mine-gp-seed\0",
        &(
            request_fingerprint,
            train_input_fingerprint,
            validation_input_fingerprint,
            cutoff_micros,
            generation,
        ),
    )
    .map_err(|_| MineError::Internal)?;
    let prefix = seed_hash.get(..16).ok_or(MineError::Internal)?;
    u64::from_str_radix(prefix, 16).map_err(|_| MineError::Internal)
}

/// Canonical execution fingerprint from domain `"alfars.mine-execution\0"` over compact JSON
/// `(request_fingerprint, train_input_fingerprint, validation_input_fingerprint, cutoff_micros, generation, source_plan)`.
pub fn mine_execution_fingerprint(
    request_fingerprint: &str,
    train_input_fingerprint: &str,
    validation_input_fingerprint: &str,
    cutoff_micros: u64,
    generation: u64,
    source_plan: &MineSourcePlanDecl,
) -> Result<String, MineError> {
    sha256_domain_json(
        b"alfars.mine-execution\0",
        &(
            request_fingerprint,
            train_input_fingerprint,
            validation_input_fingerprint,
            cutoff_micros,
            generation,
            source_plan,
        ),
    )
    .map_err(|_| MineError::Internal)
}

/// Typed input struct for [`seal_mine_run_record`].
#[derive(Debug, Clone)]
pub struct MineRunRecordAssembly {
    pub task_id: String,
    pub request: MineRunRequest,
    pub train_input_fingerprint: String,
    pub validation_input_fingerprint: String,
    pub cutoff_micros: u64,
    pub generation: u64,
    pub calendar_fingerprint: String,
    pub source_plan: MineSourcePlanDecl,
    pub source_completion: Option<MineExternalCompletionDecl>,
    pub source_artifact: Option<MineExternalSourceId>,
    pub candidates: Vec<MineCandidateScore>,
    pub recommendations: Vec<(String, f64)>,
    pub train_evaluations: u64,
    pub validation_evaluations: u64,
}

/// Assembles all derived domain digests (`request_fingerprint`, `execution_fingerprint`,
/// `input_fingerprint`, `cutoff_fingerprint`, `test_declaration_fingerprint`), checked
/// `budget_used = train_evaluations.checked_add(validation_evaluations)`, canonical empty
/// `PerturbationDecl`, `ProvenanceLog`, and returns a sealed, validated [`MineRunRecord`].
pub fn seal_mine_run_record(input: MineRunRecordAssembly) -> Result<MineRunRecord, MineError> {
    let request_fingerprint = input
        .request
        .deterministic_fingerprint()
        .map_err(|_| MineError::Internal)?;
    let execution_fingerprint = mine_execution_fingerprint(
        &request_fingerprint,
        &input.train_input_fingerprint,
        &input.validation_input_fingerprint,
        input.cutoff_micros,
        input.generation,
        &input.source_plan,
    )?;
    let input_fingerprint = sha256_domain_json(
        b"alfars.mine-public-input\0",
        &(
            input.train_input_fingerprint.as_str(),
            input.validation_input_fingerprint.as_str(),
            request_fingerprint.as_str(),
            &input.source_plan,
        ),
    )
    .map_err(|_| MineError::Internal)?;
    let cutoff_fingerprint = sha256_domain_json(
        b"alfars.mine-cutoff\0",
        &(input.cutoff_micros, input.generation),
    )
    .map_err(|_| MineError::Internal)?;
    let test_declaration_fingerprint =
        sha256_domain_json(b"alfars.mine-test-window\0", &input.request.test)
            .map_err(|_| MineError::Internal)?;
    let budget_used = input
        .train_evaluations
        .checked_add(input.validation_evaluations)
        .ok_or(MineError::BudgetExceeded)?;
    let timestamp = Timestamp::from_micros(input.cutoff_micros);
    let provenance = input
        .candidates
        .iter()
        .map(|candidate| candidate.provenance.clone())
        .collect::<Vec<_>>();
    MineRunRecord {
        format_version: RUN_FORMAT,
        task_id: input.task_id.clone(),
        request: input.request,
        request_fingerprint,
        execution_fingerprint,
        input_fingerprint,
        cutoff_micros: input.cutoff_micros,
        cutoff_fingerprint,
        generation: input.generation,
        test_declaration_fingerprint,
        market: "CN".into(),
        calendar_fingerprint: input.calendar_fingerprint,
        source_plan: input.source_plan,
        source_completion: input.source_completion,
        source_artifact: input.source_artifact,
        train_input_fingerprint: input.train_input_fingerprint,
        validation_input_fingerprint: Some(input.validation_input_fingerprint),
        perturbation: PerturbationDecl {
            perturbations: Vec::new(),
            robustness_threshold: None,
            at: timestamp,
        },
        provenance: ProvenanceLog {
            task_id: input.task_id,
            entries: provenance,
            at: timestamp,
        },
        candidates: input.candidates,
        recommendations: input.recommendations,
        train_evaluations: input.train_evaluations,
        validation_evaluations: input.validation_evaluations,
        budget_used,
        deterministic_fingerprint: String::new(),
    }
    .seal()
    .map_err(|_| MineError::Internal)
}

/// Resolves each `(canonical_expression, signed_validation_score)` entry in `recommendations`
/// to the lexicographically smallest original `candidate.expression` in `candidates` whose
/// `canonical_expression` matches and whose `validation.signed_score()` matches bit-identically
/// (`v.to_bits() == score.to_bits()`).
///
/// Returns `Vec<(canonical_expression, original_expression, score)>` in recommendation order,
/// or `Err(MineError::Internal)` if any recommendation is non-finite or lacks a matching candidate.
pub fn resolve_recommended_expressions<'a>(
    candidates: &'a [MineCandidateScore],
    recommendations: &'a [(String, f64)],
) -> Result<Vec<(&'a str, &'a str, f64)>, MineError> {
    let mut resolved = Vec::with_capacity(recommendations.len());
    for (canonical_expression, score) in recommendations {
        if !score.is_finite() {
            return Err(MineError::Internal);
        }
        let original = candidates
            .iter()
            .filter(|candidate| {
                candidate.canonical_expression == *canonical_expression
                    && candidate
                        .validation
                        .signed_score()
                        .is_some_and(|value| value.to_bits() == score.to_bits())
            })
            .map(|candidate| candidate.expression.as_str())
            .min()
            .ok_or(MineError::Internal)?;
        resolved.push((canonical_expression.as_str(), original, *score));
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::time::{Date, Timestamp};

    fn request() -> MineRunRequest {
        MineRunRequest {
            objective: "rank_ic".into(),
            universe: vec![1, 2, 3],
            operators: vec!["add".into(), "ts_mean".into()],
            fields: vec!["close".into(), "volume".into()],
            train: DateRange::new(Date::from_days(1), Date::from_days(10)).unwrap(),
            validation: DateRange::new(Date::from_days(11), Date::from_days(15)).unwrap(),
            test: None,
            budget: 20,
            max_task_allocation_bytes: 1 << 20,
            source: MineRunSourceDecl::Gp,
        }
    }

    #[test]
    fn mine_run_request_canonical_owner_roundtrip() {
        let request = request();
        let bytes = request.encode_canonical().unwrap();
        assert_eq!(MineRunRequest::decode_canonical(&bytes).unwrap(), request);
        assert_eq!(request.deterministic_fingerprint().unwrap().len(), 64);
    }

    #[test]
    fn mine_run_request_declaration_order_enters_identity() {
        let a = request();
        let mut b = a.clone();
        b.operators.reverse();
        assert_ne!(
            a.deterministic_fingerprint().unwrap(),
            b.deterministic_fingerprint().unwrap()
        );
    }

    #[test]
    fn mine_run_request_budget_closed_range() {
        let mut value = request();
        value.budget = 6;
        assert!(value.validate().is_ok());
        value.budget = 4096;
        assert!(value.validate().is_ok());
        value.budget = 5;
        assert!(value.validate().is_err());
        value.budget = 4097;
        assert!(value.validate().is_err());
    }

    #[test]
    fn mine_run_resource_preflight_cap_exact() {
        let mut request = request();
        request.max_task_allocation_bytes = u64::MAX;
        let required = mine_task_allocation_plan(&request, None)
            .unwrap()
            .planned_peak_bytes;
        request.max_task_allocation_bytes = required;
        assert_eq!(
            mine_task_allocation_plan(&request, None)
                .unwrap()
                .planned_peak_bytes,
            required
        );
        request.max_task_allocation_bytes = required - 1;
        assert!(mine_task_allocation_plan(&request, None).is_err());
    }

    #[test]
    fn mine_external_decl_requires_configured_https_endpoint() {
        let mut request = request();
        request.source = MineRunSourceDecl::ExternalModel(MineExternalModelDecl {
            provider: "deepseek".into(),
            model: "deepseek-v4-flash".into(),
            request_template: "expr-json".into(),
            max_candidates: 8,
            timeout_micros: 60_000_000,
            temperature: 0.0,
            max_tokens: 2048,
            max_response_bytes: 1 << 20,
            endpoint: "https://api.deepseek.com/chat/completions".into(),
            api_key_file: "~/.config/alfars/credentials/ds-mine.key".into(),
        });
        assert!(request.validate().is_ok());
        let valid = request.clone();
        let MineRunSourceDecl::ExternalModel(decl) = &mut request.source else {
            unreachable!()
        };
        decl.endpoint = "http://localhost/chat/completions".into();
        assert!(request.validate().is_err());

        let mut invalid = valid.clone();
        let MineRunSourceDecl::ExternalModel(decl) = &mut invalid.source else {
            unreachable!()
        };
        decl.provider = "DeepSeek".into();
        assert!(invalid.validate().is_err());

        let mut invalid = valid.clone();
        let MineRunSourceDecl::ExternalModel(decl) = &mut invalid.source else {
            unreachable!()
        };
        decl.endpoint = "https://user@example.com/chat/completions?x=1".into();
        assert!(invalid.validate().is_err());

        let mut invalid = valid.clone();
        let MineRunSourceDecl::ExternalModel(decl) = &mut invalid.source else {
            unreachable!()
        };
        decl.request_template = "x".repeat(16_385);
        assert!(invalid.validate().is_err());

        let mut invalid = valid.clone();
        let MineRunSourceDecl::ExternalModel(decl) = &mut invalid.source else {
            unreachable!()
        };
        decl.max_candidates = invalid.budget / 2 + 1;
        assert!(invalid.validate().is_err());

        let mut invalid = valid.clone();
        let MineRunSourceDecl::ExternalModel(decl) = &mut invalid.source else {
            unreachable!()
        };
        decl.temperature = 2.000_001;
        assert!(invalid.validate().is_err());

        let mut invalid = valid.clone();
        let MineRunSourceDecl::ExternalModel(decl) = &mut invalid.source else {
            unreachable!()
        };
        decl.max_response_bytes = 1_048_577;
        assert!(invalid.validate().is_err());

        let mut invalid = valid;
        let MineRunSourceDecl::ExternalModel(decl) = &mut invalid.source else {
            unreachable!()
        };
        decl.api_key_file = "~/credentials/../foreign.key".into();
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn mine_run_source_union_closed() {
        let gp = request();
        assert!(gp.validate().is_ok());
        let mut external = gp.clone();
        external.source = MineRunSourceDecl::ExternalModel(MineExternalModelDecl {
            provider: "deepseek".into(),
            model: "deepseek-v4-flash".into(),
            request_template: "factor JSON".into(),
            max_candidates: 4,
            timeout_micros: 60_000_000,
            temperature: 0.0,
            max_tokens: 2048,
            max_response_bytes: 1 << 20,
            endpoint: "https://api.deepseek.com/chat/completions".into(),
            api_key_file: "~/.config/alfars/credentials/ds-mine.key".into(),
        });
        assert!(external.validate().is_ok());
        let mut value = serde_json::to_value(&external).unwrap();
        value["source"] = serde_json::json!({"Manual": {}});
        assert!(serde_json::from_value::<MineRunRequest>(value).is_err());
    }

    #[test]
    fn mine_run_record_rejects_u64_evaluation_overflow_without_panic() {
        let req = request();
        let fp = req.deterministic_fingerprint().unwrap();
        let decl = crate::gp::gp_execution_decl(&req, 7).unwrap();
        let record = MineRunRecord {
            format_version: 1,
            task_id: "overflow-check".into(),
            request: req,
            request_fingerprint: fp.clone(),
            execution_fingerprint: fp.clone(),
            input_fingerprint: fp.clone(),
            cutoff_micros: 1,
            cutoff_fingerprint: fp.clone(),
            generation: 1,
            test_declaration_fingerprint: fp.clone(),
            market: "CN".into(),
            calendar_fingerprint: fp.clone(),
            source_plan: MineSourcePlanDecl::Gp(decl),
            source_completion: None,
            source_artifact: None,
            train_input_fingerprint: fp.clone(),
            validation_input_fingerprint: Some(fp),
            perturbation: PerturbationDecl {
                perturbations: Vec::new(),
                robustness_threshold: None,
                at: Timestamp::from_micros(1),
            },
            provenance: ProvenanceLog {
                task_id: "overflow-check".into(),
                entries: Vec::new(),
                at: Timestamp::from_micros(1),
            },
            candidates: Vec::new(),
            recommendations: Vec::new(),
            train_evaluations: u64::MAX,
            validation_evaluations: 1,
            budget_used: 0,
            deterministic_fingerprint: String::new(),
        };
        let err = record.validate().unwrap_err();
        assert!(err.contains("overflow"), "unexpected error: {err}");
    }

    #[test]
    fn mine_run_report_and_python_projection_exact() {
        let binding = include_str!("../../alfars-py/src/mine.rs");
        let stub = include_str!("../../../py-alfars/alfars/__init__.pyi");
        assert!(binding.contains("#[pyclass(name = \"MineRecommendations\""));
        for getter in [
            "recommended",
            "scores",
            "confidence",
            "request_fingerprint",
            "execution_fingerprint",
            "input_fingerprint",
            "deterministic_fingerprint",
            "valid",
        ] {
            assert!(stub.contains(&format!("def {getter}(self)")));
        }
    }

    #[test]
    fn mine_run_request_validate_operators_accepts_known_and_rejects_unknown() {
        let valid = request();
        assert!(valid.validate_operators().is_ok());

        let mut invalid = valid;
        invalid.operators.push("not_a_platform_operator".into());
        let err = invalid.validate_operators().unwrap_err();
        assert_eq!(err, "unknown Expr operator \"not_a_platform_operator\"");
    }

    #[test]
    fn derive_gp_seed_and_seal_mine_run_record_match_sha256_golden_vectors() {
        let req = request();
        let req_fp = req.deterministic_fingerprint().unwrap();
        assert_eq!(
            req_fp,
            "42acee827773960f1731095224c89b9433936296cd005b20e19fa90a91925288"
        );
        let train_fp = "a".repeat(64);
        let val_fp = "b".repeat(64);
        let cutoff = 1_700_000_000_000_000u64;
        let generation = 7u64;

        let seed = derive_gp_seed(&req_fp, &train_fp, &val_fp, cutoff, generation).unwrap();
        assert_eq!(seed, 0xc573_892b_1d7e_6238);

        let gp_decl = crate::gp::gp_execution_decl(&req, seed).unwrap();
        let source_plan = MineSourcePlanDecl::Gp(gp_decl);
        let exec_fp = mine_execution_fingerprint(
            &req_fp,
            &train_fp,
            &val_fp,
            cutoff,
            generation,
            &source_plan,
        )
        .unwrap();
        assert_eq!(
            exec_fp,
            "f60e5170084f767a5e06c2c2fb32f875c2bc53e22f41d34760d5d7916b1074e2"
        );

        let record = seal_mine_run_record(MineRunRecordAssembly {
            task_id: format!("mine-{req_fp}"),
            request: req.clone(),
            train_input_fingerprint: train_fp.clone(),
            validation_input_fingerprint: val_fp.clone(),
            cutoff_micros: cutoff,
            generation,
            calendar_fingerprint: "c".repeat(64),
            source_plan: source_plan.clone(),
            source_completion: None,
            source_artifact: None,
            candidates: Vec::new(),
            recommendations: Vec::new(),
            train_evaluations: 10,
            validation_evaluations: 5,
        })
        .unwrap();
        assert_eq!(record.request_fingerprint, req_fp);
        assert_eq!(record.execution_fingerprint, exec_fp);
        assert_eq!(
            record.input_fingerprint,
            "e7bc3e981af89a7a49998f01362e499ca0e2b9d2fcca5ac1096c340e17f546bb"
        );
        assert_eq!(
            record.cutoff_fingerprint,
            "a9e1911a3833852f7fb074bef562d37ddc82e1ae90594010642f67d78b06d370"
        );
        assert_eq!(
            record.test_declaration_fingerprint,
            "1e2a9e8829c8abe5d3edf91078e8359901f478a2e6369e2178bc342b47fa6012"
        );
        assert_eq!(record.budget_used, 15);
        assert!(record.validate().is_ok());

        // Checked arithmetic overflow fails closed with BudgetExceeded.
        let overflow = seal_mine_run_record(MineRunRecordAssembly {
            task_id: format!("mine-{req_fp}"),
            request: req,
            train_input_fingerprint: train_fp,
            validation_input_fingerprint: val_fp,
            cutoff_micros: cutoff,
            generation,
            calendar_fingerprint: "c".repeat(64),
            source_plan,
            source_completion: None,
            source_artifact: None,
            candidates: Vec::new(),
            recommendations: Vec::new(),
            train_evaluations: u64::MAX,
            validation_evaluations: 1,
        });
        assert_eq!(overflow, Err(MineError::BudgetExceeded));
    }

    #[test]
    fn external_source_batch_completion_and_source_id_builders_exact() {
        let batch = MineExternalSourceBatch {
            format_version: RUN_FORMAT,
            request_fingerprint: "a".repeat(64),
            provider: "deepseek".into(),
            requested_model: "deepseek-v4-flash".into(),
            provider_response_id: "resp-123".into(),
            returned_model: "deepseek-v4-flash".into(),
            finish_reason: "stop".into(),
            prompt_hash: "b".repeat(64),
            request_body_fingerprint: "c".repeat(64),
            candidates: vec![MineExternalCandidateEvidence {
                ordinal: 0,
                expression: "1d:close".into(),
                rationale: None,
                disposition: MineExternalCandidateDisposition::Accepted {
                    canonical_expression: "1d:close".into(),
                },
            }],
            accepted_count: 1,
            rejected_count: 0,
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .unwrap();

        let completion = batch.completion_decl();
        assert_eq!(
            completion.source_batch_fingerprint,
            batch.deterministic_fingerprint
        );
        assert_eq!(completion.provider_response_id, "resp-123");
        assert_eq!(completion.returned_model, "deepseek-v4-flash");
        assert_eq!(completion.finish_reason, "stop");
        assert_eq!(completion.accepted_candidates, 1);
        assert_eq!(completion.rejected_candidates, 0);

        let source_id = batch.source_id();
        assert_eq!(source_id.role, "mine-source");
        assert_eq!(
            source_id.payload_fingerprint,
            batch.deterministic_fingerprint
        );
    }

    #[test]
    fn resolve_recommended_expressions_is_bit_exact_and_lexicographic() {
        let make_candidate = |expr: &str, canonical: &str, val_score: f64| MineCandidateScore {
            expression: expr.into(),
            canonical_expression: canonical.into(),
            provenance: SourceProvenance {
                source: crate::grammar::SourceKind::Gp,
                request_id: "gp-req-0-0".into(),
                model_version: None,
                prompt_hash: None,
                at: Timestamp::from_micros(0),
            },
            generation: 0,
            ordinal: 0,
            train: MineScoreEvidence::Measured {
                signed_mean_rank_ic: 0.1,
                measured_dates: 5,
            },
            validation: MineScoreEvidence::Measured {
                signed_mean_rank_ic: val_score,
                measured_dates: 5,
            },
            equivalence: MineEquivalenceEvidence {
                disposition: MineEquivalenceDisposition::Distinct,
                canonical_representative: canonical.into(),
                numeric_representative: None,
                similarity: None,
            },
            simplification: SimplifyDecl {
                rule: "none".into(),
                domain_preserved: true,
                nan_preserved: true,
                boundary_preserved: true,
            },
            direction: None,
            node_count: 1,
        };

        let candidates = vec![
            make_candidate("1d:volume + 1d:close", "add(1d:close,1d:volume)", 0.25),
            make_candidate("1d:close + 1d:volume", "add(1d:close,1d:volume)", 0.25),
            make_candidate("neg(1d:close)", "neg(1d:close)", -0.0),
            make_candidate("1d:close", "1d:close", 0.0),
        ];
        let recs = vec![
            ("add(1d:close,1d:volume)".into(), 0.25),
            ("neg(1d:close)".into(), -0.0),
            ("1d:close".into(), 0.0),
        ];
        let resolved = resolve_recommended_expressions(&candidates, &recs).unwrap();
        assert_eq!(
            resolved,
            vec![
                ("add(1d:close,1d:volume)", "1d:close + 1d:volume", 0.25),
                ("neg(1d:close)", "neg(1d:close)", -0.0),
                ("1d:close", "1d:close", 0.0),
            ]
        );
        // Bit-exactness: +0.0 does not match -0.0 candidate.
        assert_eq!(
            resolve_recommended_expressions(&candidates, &[("neg(1d:close)".into(), 0.0)]),
            Err(MineError::Internal)
        );
        // Non-finite score fails closed.
        assert_eq!(
            resolve_recommended_expressions(&candidates, &[("1d:close".into(), f64::NAN)]),
            Err(MineError::Internal)
        );
        // Orphan recommendation fails closed.
        assert_eq!(
            resolve_recommended_expressions(&candidates, &[("1d:high".into(), 0.5)]),
            Err(MineError::Internal)
        );
    }
}
