//! Owner-complete records for the real Lab MineRun.

use std::collections::HashSet;
use std::hash::Hash;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_core::time::DateRange;
use alfars_data::PanelWire;
use alfars_data::legacy::research::StablePanelVersion;
use alfars_diag::legacy::factor_evidence::FactorLabelEvidence;
use alfars_expr::OperatorRegistry;

use super::{PerturbationDecl, ProvenanceLog, SimplifyDecl, SourceProvenance};

const RUN_FORMAT: u16 = 1;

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
        Ok(digest(
            "alfars.mine-run-request\0",
            &self.encode_canonical()?,
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MineTaskAllocationPlan {
    pub planned_peak_bytes: u64,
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
    let mut current = request
        .fields
        .iter()
        .map(|field| 3u64 + field.len() as u64)
        .max()
        .ok_or_else(|| "Mine allocation requires one terminal".to_string())?;
    for _ in 1..6 {
        let mut next = current;
        for name in &request.operators {
            let contract = registry
                .resolve(name)
                .ok_or_else(|| format!("unknown Mine operator {name:?}"))?;
            let mut rendered = name.len() as u64 + 2;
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
    let instruments = request.universe.len() as u64;
    let candidate_fields = request.fields.len() as u64;
    let candidate_cells =
        allocation_mul(allocation_mul(maximum_days, instruments)?, candidate_fields)?;
    let label_cells = allocation_mul(allocation_mul(maximum_days, instruments)?, 2)?;
    let all_cells = allocation_add(candidate_cells, label_cells)?;
    let axes = allocation_add(
        allocation_mul(maximum_days, 8)?,
        allocation_mul(instruments, 8)?,
    )?;
    let declaration_bytes = allocation_sum(
        request
            .fields
            .iter()
            .chain(&request.operators)
            .map(|value| value.len() as u64),
    )?;
    // The cap value is itself serialized in the request. Reserve the closed
    // maximum u64 decimal width so the required peak is independent of the
    // cap being tested (and therefore has a stable exact-cap fixed point).
    let encoded_request_bytes = request.encode_canonical()?.len() as u64;
    let cap_digits = request.max_task_allocation_bytes.to_string().len() as u64;
    let request_bytes = encoded_request_bytes
        .checked_sub(cap_digits)
        .and_then(|bytes| bytes.checked_add(20))
        .ok_or_else(|| "Mine request allocation accounting overflow".to_string())?;
    let wire_cell_bytes = (std::mem::size_of::<f64>()
        + std::mem::size_of::<Option<alfars_contracts::market::missing::MissingReason>>())
        as u64;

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
        std::mem::size_of::<MineCandidateScore>() as u64,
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
            declaration.provider.len() as u64,
            declaration.model.len() as u64,
            declaration.request_template.len() as u64,
            declaration.endpoint.len() as u64,
            declaration.api_key_file.len() as u64,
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
    let body_bytes = external_body_bytes.unwrap_or(0) as u64;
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
    let publication_peak = allocation_sum([
        allocation_mul(phase_owner_bytes, 2)?,
        allocation_mul(candidate_owner_bytes, request.budget)?,
        allocation_mul(candidate_owner_bytes, request.budget)?,
        external_source_peak,
        allocation_mul(std::mem::size_of::<String>() as u64 + 256, 4)?,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MinePhase {
    Train,
    Validation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MinePhaseInputRecord {
    pub format_version: u16,
    pub phase: MinePhase,
    pub window: DateRange,
    pub request_fingerprint: String,
    pub cutoff_micros: u64,
    pub generation: u64,
    pub candidate_input_version: StablePanelVersion,
    pub candidate_panel: PanelWire,
    pub label_input_version: StablePanelVersion,
    pub label_evidence: FactorLabelEvidence,
    pub deterministic_fingerprint: String,
}

struct UnsignedMinePhaseInput<'a>(&'a MinePhaseInputRecord);

impl Serialize for UnsignedMinePhaseInput<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;

        let value = self.0;
        let mut state = serializer.serialize_struct("MinePhaseInputRecord", 11)?;
        state.serialize_field("format_version", &value.format_version)?;
        state.serialize_field("phase", &value.phase)?;
        state.serialize_field("window", &value.window)?;
        state.serialize_field("request_fingerprint", &value.request_fingerprint)?;
        state.serialize_field("cutoff_micros", &value.cutoff_micros)?;
        state.serialize_field("generation", &value.generation)?;
        state.serialize_field("candidate_input_version", &value.candidate_input_version)?;
        state.serialize_field("candidate_panel", &value.candidate_panel)?;
        state.serialize_field("label_input_version", &value.label_input_version)?;
        state.serialize_field("label_evidence", &value.label_evidence)?;
        state.serialize_field("deterministic_fingerprint", "")?;
        state.end()
    }
}

impl MinePhaseInputRecord {
    pub fn recompute_fingerprint(&self) -> Result<String, String> {
        struct Writer(Sha256);
        impl std::io::Write for Writer {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.update(bytes);
                Ok(bytes.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let unsigned = UnsignedMinePhaseInput(self);
        let length = alfars_core::codec::canonical_json::canonical_json_exact_len(&unsigned)
            .map_err(|error| error.to_string())?;
        let mut writer = Writer(Sha256::new());
        writer.0.update(b"alfars.mine-phase-input\0");
        writer.0.update((length as u64).to_be_bytes());
        serde_json::to_writer(&mut writer, &unsigned).map_err(|error| error.to_string())?;
        Ok(format!("{:x}", writer.0.finalize()))
    }

    #[cfg(test)]
    pub fn assert_legacy_fingerprint_parity_for_test(&self) -> Result<(), String> {
        struct CompareWriter<'a> {
            expected: &'a [u8],
            position: usize,
        }

        impl std::io::Write for CompareWriter<'_> {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                let end = self
                    .position
                    .checked_add(bytes.len())
                    .ok_or_else(|| std::io::Error::other("phase stream length overflow"))?;
                if self.expected.get(self.position..end) != Some(bytes) {
                    return Err(std::io::Error::other(
                        "phase stream differs from legacy bytes",
                    ));
                }
                self.position = end;
                Ok(bytes.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let mut legacy = self.clone();
        legacy.deterministic_fingerprint.clear();
        let bytes = serde_json::to_vec(&legacy).map_err(|error| error.to_string())?;
        let mut comparison = CompareWriter {
            expected: &bytes,
            position: 0,
        };
        serde_json::to_writer(&mut comparison, &UnsignedMinePhaseInput(self))
            .map_err(|error| error.to_string())?;
        assert_eq!(comparison.position, bytes.len());
        assert_eq!(
            alfars_core::codec::canonical_json::canonical_json_exact_len(&UnsignedMinePhaseInput(
                self
            ))
            .map_err(|error| error.to_string())?,
            bytes.len()
        );
        assert_eq!(
            self.recompute_fingerprint()?,
            digest("alfars.mine-phase-input\0", &bytes)
        );
        Ok(())
    }

    pub fn seal(mut self) -> Result<Self, String> {
        self.deterministic_fingerprint = self.recompute_fingerprint()?;
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.label_evidence
            .validate()
            .map_err(|error| format!("invalid Mine label evidence: {error:?}"))?;
        let cells = self
            .candidate_panel
            .dates
            .len()
            .checked_mul(self.candidate_panel.instruments.len())
            .and_then(|cells| cells.checked_mul(self.candidate_panel.channel_count))
            .ok_or_else(|| "Mine phase panel shape overflow".to_string())?;
        if self.format_version != RUN_FORMAT
            || self.request_fingerprint.is_empty()
            || self.candidate_panel.channel_count == 0
            || self.candidate_panel.values.len() != cells
            || self.candidate_panel.missing.len() != cells
            || self.candidate_panel.dates != self.label_evidence.panel.dates
            || self.candidate_panel.instruments != self.label_evidence.panel.instruments
            || self.candidate_input_version.dates != self.candidate_panel.dates
            || self.candidate_input_version.instruments != self.candidate_panel.instruments
            || self.label_input_version != self.label_evidence.source_input_version
            || self.recompute_fingerprint()? != self.deterministic_fingerprint
        {
            return Err("invalid Mine phase input".into());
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
            return Err("non-canonical Mine phase input".into());
        }
        Ok(value)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineInputCheckpoint {
    pub format_version: u16,
    pub execution_instance_id: String,
    pub stored_graph_id: String,
    pub graph_submitted_at_micros: u64,
    pub stored_node_task_id: String,
    pub request_fingerprint: String,
    pub execution_fingerprint: String,
    pub cutoff_micros: u64,
    pub generation: u64,
    pub market: String,
    pub calendar_fingerprint: String,
    pub source_plan: MineSourcePlanDecl,
    pub train: MinePhaseInputRecord,
    pub validation: MinePhaseInputRecord,
    pub deterministic_fingerprint: String,
}

impl MineInputCheckpoint {
    pub fn recompute_fingerprint(&self) -> Result<String, String> {
        let mut value = self.clone();
        value.deterministic_fingerprint.clear();
        let bytes = serde_json::to_vec(&value).map_err(|error| error.to_string())?;
        Ok(digest("alfars.mine-input-checkpoint\0", &bytes))
    }

    pub fn seal(mut self) -> Result<Self, String> {
        self.deterministic_fingerprint = self.recompute_fingerprint()?;
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.train.validate()?;
        self.validation.validate()?;
        if self.format_version != RUN_FORMAT
            || self.execution_instance_id.is_empty()
            || self.stored_graph_id.is_empty()
            || self.stored_node_task_id.is_empty()
            || self.request_fingerprint.is_empty()
            || self.execution_fingerprint.is_empty()
            || self.market != "CN"
            || self.calendar_fingerprint.is_empty()
            || self.train.phase != MinePhase::Train
            || self.validation.phase != MinePhase::Validation
            || self.train.request_fingerprint != self.request_fingerprint
            || self.validation.request_fingerprint != self.request_fingerprint
            || self.train.cutoff_micros != self.cutoff_micros
            || self.validation.cutoff_micros != self.cutoff_micros
            || self.train.generation != self.generation
            || self.validation.generation != self.generation
            || self.recompute_fingerprint()? != self.deterministic_fingerprint
        {
            return Err("invalid Mine input checkpoint".into());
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
            return Err("non-canonical Mine input checkpoint".into());
        }
        Ok(value)
    }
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
        Ok(digest("alfars.mine-run-record\0", &bytes))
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
            || self.budget_used != self.train_evaluations + self.validation_evaluations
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MineExternalCandidateRejection {
    ParseError,
    OperatorNotAllowed,
    FieldNotAllowed,
    ComplexityLimitExceeded,
    CanonicalizationError,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MineExternalCandidateDisposition {
    Accepted {
        canonical_expression: String,
    },
    Rejected {
        reason: MineExternalCandidateRejection,
    },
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
        Ok(digest("alfars.mine-external-source-batch\0", &bytes))
    }

    pub fn seal(mut self) -> Result<Self, String> {
        self.deterministic_fingerprint = self.recompute_fingerprint()?;
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), String> {
        let accepted = self
            .candidates
            .iter()
            .filter(|candidate| {
                matches!(
                    candidate.disposition,
                    MineExternalCandidateDisposition::Accepted { .. }
                )
            })
            .count() as u64;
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
                    candidate.ordinal != ordinal as u64
                        || candidate.expression.trim().is_empty()
                        || matches!(
                            &candidate.disposition,
                            MineExternalCandidateDisposition::Accepted {
                                canonical_expression
                            } if canonical_expression.is_empty()
                        )
                })
            || accepted != self.accepted_count
            || self.candidates.len() as u64 - accepted != self.rejected_count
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
}

// The persisted completed state intentionally owns its full source evidence;
// boxing it would change the frozen public carrier for a cold-path size issue.
#[allow(clippy::large_enum_variant)]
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
        Ok(digest("alfars.mine.external-request-checkpoint\0", &bytes))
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
            || self.execution_instance_id.len() != 64
            || self.request_fingerprint.len() != 64
            || self.local_request_id.len() != 64
            || self.source_batch_ordinal != 0
            || self.plan.provider.is_empty()
            || self.plan.endpoint.is_empty()
            || self.plan.model.is_empty()
            || self.plan.api_key_file.is_empty()
            || self.plan.prompt_hash.len() != 64
            || self.plan.request_body_fingerprint.len() != 64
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

pub fn local_external_request_id(
    graph_id: &str,
    task_id: &str,
    execution_instance_id: &str,
    request_fingerprint: &str,
    provider: &str,
    endpoint: &str,
    model: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"alfars.mine.external-request\0");
    for value in [
        graph_id,
        task_id,
        execution_instance_id,
        request_fingerprint,
        provider,
        endpoint,
        model,
    ] {
        hasher.update((value.len() as u64).to_be_bytes());
        hasher.update(value.as_bytes());
    }
    hasher.update(0u64.to_be_bytes());
    format!("{:x}", hasher.finalize())
}

fn unique<T: Eq + Hash>(values: &[T]) -> bool {
    let mut seen = HashSet::with_capacity(values.len());
    values.iter().all(|value| seen.insert(value))
}

fn digest(domain: &str, bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(domain.as_bytes());
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::time::Date;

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
}
