//! Stable Phase Two factor identities and owner validation (CR-074 A-01).
//!
//! This module deliberately owns no warehouse, statistical, or audit type.
//! It turns already owner-resolved Expr/Data declarations into deterministic
//! content identities before any factor outcome is observed.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};

use alfars_core::ids::{DataVersion, DatasetHandle, SchemaVersion};
use alfars_core::time::{Date, DateRange, Frequency, ResampleRule, Timestamp};
use alfars_data::legacy::research::universe::ResolvedUniverseSelection;
use alfars_data::{FieldName, ResolvedExplicitUniverseSelection};

use super::ast::{Expr, GroupKeyDecl, Literal, ValueType, VecReduceOp};
use super::cs::{
    CsPipeline, CsPipelineDecl, MissingAction, MissingHandlingDecl, NeutralizeDecl,
    NeutralizeFactor, StatsWindow, StatsWindowKind, StdDecl, StdMethod, WinsorDecl, WinsorMethod,
};
use super::error::FactorError;
use super::operator::{
    AllMissing, EmptyInput, NegativeValue, OperatorContract, OperatorDepKind, OperatorId,
    OperatorRegistry, OperatorVersion, RankStability, TieRule, ValueDomain, WindowFill,
    ZeroDivision,
};
use super::qcut::FactorDirection;
use super::registry::{
    CheckedFactorContract, CoverageDecl, FactorContract, GateEvidence, MarketParamsDecl,
    PremiseDecl,
};
use super::version::{FactorVersion, RevisionReason};

const LEGACY_FORMAT_VERSION: u16 = 1;
const REPLAY_FORMAT_VERSION: u16 = 2;
const FORMAT_VERSION: u16 = 3;
const LEGACY_CANONICALIZATION_VERSION: &str = "expr-canonical-v1";
const CANONICALIZATION_VERSION: &str = "expr-canonical-v2";
const CONSTRUCTION_VERSION: &str = "expr-construction-v1";
const MAX_RELEASE_ENVELOPE_BYTES: usize = 8_388_608;

pub use alfars_contracts::domain_ids::expr::{
    FactorCandidateId, FactorDefinitionId, FactorEvaluationId, FactorReleaseId,
    FactorResearchScopeId,
};

pub fn derive_research_scope_id(
    market_params: &MarketParamsDecl,
    universe: &UniverseSelectionDecl,
    frequency: Frequency,
) -> Result<FactorResearchScopeId, FactorError> {
    let mut canonical = Canonical::domain(b"alfars.factor-research-scope\0");
    encode_market_params(market_params, &mut canonical)?;
    universe.encode(&mut canonical)?;
    encode_frequency(frequency, &mut canonical);
    Ok(FactorResearchScopeId::from_digest(canonical.as_bytes()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperatorContractFingerprint {
    pub operator_id: OperatorId,
    pub operator_version: OperatorVersion,
    pub contract_fingerprint: String,
    pub construction_schema_version: Option<u16>,
    pub construction_fingerprint: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactorDefinition {
    pub id: FactorDefinitionId,
    pub canonical_expression: String,
    pub canonicalization_version: String,
    pub construction_version: Option<String>,
    pub operator_closure: Vec<OperatorContractFingerprint>,
    pub output_frequency: Frequency,
    pub cs_pipeline: Option<CsPipelineDecl>,
    pub dependency_fields: Vec<FieldName>,
    pub format_version: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NamedUniverseSelectionSemantics {
    PublishedMembershipMinusNamedExcludes,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UniverseSelectionDecl {
    kind: UniverseSelectionKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum UniverseSelectionKind {
    NamedPit {
        resolved_base: String,
        sorted_excludes: Vec<String>,
        semantics: NamedUniverseSelectionSemantics,
    },
    ExplicitContract {
        contract_fingerprint: String,
    },
}

impl UniverseSelectionDecl {
    /// Project Data's owner-resolved named-universe carrier into stable factor
    /// identity. No public string/fingerprint constructor exists.
    pub fn from_named_pit(selection: &ResolvedUniverseSelection) -> Result<Self, FactorError> {
        Self::from_persisted_named_pit(
            selection.resolved_base().to_string(),
            selection.sorted_excludes().to_vec(),
        )
    }

    fn from_persisted_named_pit(
        resolved_base: String,
        sorted_excludes: Vec<String>,
    ) -> Result<Self, FactorError> {
        let resolved_base = canonical_text(resolved_base, "resolved universe base", true)?;
        let canonical_excludes = sorted_excludes
            .iter()
            .cloned()
            .map(|value| canonical_text(value, "universe exclusion", true))
            .collect::<Result<Vec<_>, _>>()?;
        if canonical_excludes != sorted_excludes
            || sorted_excludes
                .windows(2)
                .any(|pair| pair[0].as_bytes() >= pair[1].as_bytes())
        {
            return Err(contract_error(
                "persisted named-universe exclusions must be canonical, sorted, and unique",
            ));
        }
        Ok(Self {
            kind: UniverseSelectionKind::NamedPit {
                resolved_base,
                sorted_excludes,
                semantics: NamedUniverseSelectionSemantics::PublishedMembershipMinusNamedExcludes,
            },
        })
    }

    #[cfg(test)]
    pub fn from_test_named_pit(
        resolved_base: impl Into<String>,
        excludes: impl IntoIterator<Item = String>,
    ) -> Result<Self, FactorError> {
        let mut sorted_excludes = excludes
            .into_iter()
            .map(|value| canonical_text(value, "universe exclusion", true))
            .collect::<Result<Vec<_>, _>>()?;
        sorted_excludes.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
        sorted_excludes.dedup();
        Self::from_persisted_named_pit(resolved_base.into().trim().to_string(), sorted_excludes)
    }

    /// Project only Data's private-field explicit-universe capability into
    /// stable factor identity; no PoolContract/fingerprint constructor exists.
    pub fn from_explicit_selection(
        selection: &ResolvedExplicitUniverseSelection,
    ) -> Result<Self, FactorError> {
        Self::from_persisted_explicit_fingerprint(selection.contract_fingerprint().to_string())
    }

    fn from_persisted_explicit_fingerprint(fingerprint: String) -> Result<Self, FactorError> {
        validate_sha256_hex(&fingerprint, "explicit universe fingerprint")?;
        Ok(Self {
            kind: UniverseSelectionKind::ExplicitContract {
                contract_fingerprint: fingerprint,
            },
        })
    }

    pub fn named_pit(&self) -> Option<(&str, &[String])> {
        match &self.kind {
            UniverseSelectionKind::NamedPit {
                resolved_base,
                sorted_excludes,
                ..
            } => Some((resolved_base, sorted_excludes)),
            UniverseSelectionKind::ExplicitContract { .. } => None,
        }
    }

    pub fn explicit_contract_fingerprint(&self) -> Option<&str> {
        match &self.kind {
            UniverseSelectionKind::NamedPit { .. } => None,
            UniverseSelectionKind::ExplicitContract {
                contract_fingerprint,
            } => Some(contract_fingerprint),
        }
    }

    fn encode(&self, out: &mut Canonical) -> Result<(), FactorError> {
        match &self.kind {
            UniverseSelectionKind::NamedPit {
                resolved_base,
                sorted_excludes,
                semantics,
            } => {
                out.u16(1);
                out.string(resolved_base);
                out.u16(match semantics {
                    NamedUniverseSelectionSemantics::PublishedMembershipMinusNamedExcludes => 1,
                });
                out.len(sorted_excludes.len())?;
                let mut prior: Option<&[u8]> = None;
                for exclusion in sorted_excludes {
                    if prior.is_some_and(|value| value >= exclusion.as_bytes()) {
                        return Err(contract_error(
                            "named-universe exclusions must be strictly byte-sorted",
                        ));
                    }
                    prior = Some(exclusion.as_bytes());
                    out.string(exclusion);
                }
            }
            UniverseSelectionKind::ExplicitContract {
                contract_fingerprint,
            } => {
                out.u16(2);
                out.string(contract_fingerprint);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FactorDependencyRole {
    InputFactor,
    BaseFactor,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactorReleaseDependency {
    pub role: FactorDependencyRole,
    pub release_id: FactorReleaseId,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactorRelease {
    pub id: FactorReleaseId,
    pub definition_id: FactorDefinitionId,
    pub evaluation_id: FactorEvaluationId,
    pub market_params: MarketParamsDecl,
    pub universe: UniverseSelectionDecl,
    pub direction: FactorDirection,
    pub dependencies: Vec<FactorReleaseDependency>,
    pub coverage: CoverageDecl,
    pub premise: PremiseDecl,
    pub evidence: GateEvidence,
    pub revision: u64,
    pub supersedes: Option<FactorReleaseId>,
    pub revision_reason: Option<RevisionReason>,
    pub format_version: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorCandidate {
    pub format_version: u16,
    pub id: FactorCandidateId,
    pub release_id: FactorReleaseId,
    pub canonical_name: String,
    pub sorted_tags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactorAliasProjection {
    pub release_id: FactorReleaseId,
    pub alias_count: u64,
    pub display_candidate_id: FactorCandidateId,
    pub display_name: String,
    pub sorted_tags: Vec<String>,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactorReleaseInput {
    pub contract: FactorContract,
    pub definition: FactorDefinition,
    pub release: FactorRelease,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CheckedFactorReleaseInput {
    contract: CheckedFactorContract,
    definition: FactorDefinition,
    release: FactorRelease,
}

#[derive(Clone)]
pub struct FactorReservationInput {
    pub release: FactorReleaseInput,
    pub candidate: FactorCandidate,
}

#[derive(Clone)]
pub struct CheckedFactorReservationInput {
    release: CheckedFactorReleaseInput,
    candidate: FactorCandidate,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactorUseScope {
    pub market_params: MarketParamsDecl,
    pub universe: UniverseSelectionDecl,
    pub output_frequency: Frequency,
    pub direction: FactorDirection,
}

#[derive(Debug, Serialize)]
struct ReleaseInputWire<E: Serialize> {
    format_version: u16,
    contract: ContractWire<E>,
    definition: DefinitionWire,
    release: ReleaseWire,
}

#[derive(Debug, Serialize)]
struct ContractWire<E: Serialize> {
    canonical_expression: String,
    expression: E,
    output_frequency: u16,
    market_params: Vec<MarketWire>,
    coverage: CoverageWire,
    premise: Vec<PremiseWire>,
    cs_pipeline: Option<CsPipelineWire>,
    operator_refs: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReleaseInputWireRaw {
    format_version: u16,
    contract: ContractWireRaw,
    definition: DefinitionWire,
    release: ReleaseWire,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractWireRaw {
    canonical_expression: String,
    // The shallow decoder validates this JSON field as `null`; the actual
    // expression bytes are decoded separately by the versioned iterative codec.
    #[serde(rename = "expression")]
    _expression_placeholder: (),
    output_frequency: u16,
    market_params: Vec<MarketWire>,
    coverage: CoverageWire,
    premise: Vec<PremiseWire>,
    cs_pipeline: Option<CsPipelineWire>,
    operator_refs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", content = "payload", deny_unknown_fields)]
enum ExprEventV2 {
    Literal { tag: u16, bits: u64 },
    Column(String),
    VectorInput(String),
    VectorReduce { op: u16 },
    VectorIndex { index: u64 },
    Binary { op: String },
    Unary { op: String },
    Call { name: String, argc: u32 },
    Let { slot: u32, name: String },
    Align { rule: u16, target: u16 },
    GroupBy { keys: Vec<GroupKeyWire> },
    Conditional,
    BindingRef { slot: u32 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", content = "payload", deny_unknown_fields)]
enum GroupKeyWire {
    Field(String),
    Frequency(u16),
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DefinitionWire {
    format_version: u16,
    id: String,
    canonical_expression: String,
    canonicalization_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    construction_version: Option<String>,
    operator_closure: Vec<OperatorClosureWire>,
    output_frequency: u16,
    cs_pipeline: Option<CsPipelineWire>,
    dependency_fields: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReleaseWire {
    format_version: u16,
    id: String,
    definition_id: String,
    evaluation_id: String,
    market_params: Vec<MarketWire>,
    universe: UniverseWire,
    direction: u16,
    dependencies: Vec<ReleaseDependencyWire>,
    coverage: CoverageWire,
    premise: Vec<PremiseWire>,
    evidence: GateWire,
    revision: u64,
    supersedes: Option<String>,
    revision_reason: Option<u16>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MarketWire {
    market: String,
    params: Vec<(String, u64)>,
    version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CoverageWire {
    covered_range: Option<(u32, u32)>,
    min_coverage_bits: u64,
    expected_missing_ratio_bits: u64,
    changes_watch: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PremiseWire {
    kind: String,
    description: String,
    watch: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GateWire {
    definition_doc: String,
    inspection_report: String,
    code_id: String,
    dependency_data: Vec<u64>,
    version: String,
    author: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OperatorClosureWire {
    operator_id: String,
    operator_version: u32,
    contract_fingerprint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    construction_schema_version: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    construction_fingerprint: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReleaseDependencyWire {
    role: u16,
    release_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct UniverseWire {
    kind: u16,
    resolved_base: Option<String>,
    sorted_excludes: Vec<String>,
    contract_fingerprint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CsPipelineWire {
    winsorize: Option<WinsorWire>,
    standardize: Option<u16>,
    neutralize: Option<Vec<NeutralizeWire>>,
    missing: Vec<(u16, u16)>,
    statistics_window_kind: u16,
    statistics_window_length: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WinsorWire {
    method: u16,
    first_bits: u64,
    second_bits: u64,
    lower_bound_bits: u64,
    upper_bound_bits: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NeutralizeWire {
    field: String,
    version: Option<DataVersionWire>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DataVersionWire {
    dataset: u64,
    schema_major: u32,
    schema_minor: u32,
    fingerprint: String,
    created_at_micros: u64,
    supersedes: Option<Box<DataVersionWire>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodecVersion {
    V1,
    V2,
    V3,
}

impl CodecVersion {
    fn select(
        outer_format: u16,
        definition_format: u16,
        release_format: u16,
        canonicalization_version: &str,
        construction_version: Option<&str>,
    ) -> Result<Self, FactorError> {
        match (
            outer_format,
            definition_format,
            release_format,
            canonicalization_version,
        ) {
            (
                LEGACY_FORMAT_VERSION,
                LEGACY_FORMAT_VERSION,
                LEGACY_FORMAT_VERSION,
                LEGACY_CANONICALIZATION_VERSION,
            ) => Ok(Self::V1),
            (
                REPLAY_FORMAT_VERSION,
                REPLAY_FORMAT_VERSION,
                REPLAY_FORMAT_VERSION,
                CANONICALIZATION_VERSION,
            ) if construction_version.is_none() => Ok(Self::V2),
            (FORMAT_VERSION, FORMAT_VERSION, FORMAT_VERSION, CANONICALIZATION_VERSION)
                if construction_version == Some(CONSTRUCTION_VERSION) =>
            {
                Ok(Self::V3)
            }
            _ => Err(contract_error(
                "unsupported or crossed factor release version tuple",
            )),
        }
    }

    fn for_definition(definition: &FactorDefinition) -> Result<Self, FactorError> {
        Self::select(
            definition.format_version,
            definition.format_version,
            definition.format_version,
            &definition.canonicalization_version,
            definition.construction_version.as_deref(),
        )
    }

    fn for_input(input: &FactorReleaseInput) -> Result<Self, FactorError> {
        Self::select(
            input.definition.format_version,
            input.definition.format_version,
            input.release.format_version,
            &input.definition.canonicalization_version,
            input.definition.construction_version.as_deref(),
        )
    }

    fn format_version(self) -> u16 {
        match self {
            Self::V1 => LEGACY_FORMAT_VERSION,
            Self::V2 => REPLAY_FORMAT_VERSION,
            Self::V3 => FORMAT_VERSION,
        }
    }

    fn canonicalization_version(self) -> &'static str {
        match self {
            Self::V1 => LEGACY_CANONICALIZATION_VERSION,
            Self::V2 | Self::V3 => CANONICALIZATION_VERSION,
        }
    }

    fn construction_version(self) -> Option<&'static str> {
        match self {
            Self::V1 | Self::V2 => None,
            Self::V3 => Some(CONSTRUCTION_VERSION),
        }
    }
}

fn ensure_envelope_limit(bytes: usize) -> Result<(), FactorError> {
    if bytes > MAX_RELEASE_ENVELOPE_BYTES {
        return Err(resource_error(
            "factor release envelope exceeds the configured byte limit",
        ));
    }
    Ok(())
}

fn raw_json(bytes: Vec<u8>) -> Result<Box<RawValue>, FactorError> {
    let text = String::from_utf8(bytes)
        .map_err(|_| contract_error("factor expression encoding is not UTF-8"))?;
    RawValue::from_string(text)
        .map_err(|error| contract_error(format!("factor expression JSON failed: {error}")))
}

fn split_expression_payload(payload: &[u8]) -> Result<(Vec<u8>, &[u8]), FactorError> {
    const MARKER: &[u8] = b",\"expression\":";
    let marker = payload
        .windows(MARKER.len())
        .position(|window| window == MARKER)
        .ok_or_else(|| contract_error("factor release expression field is absent"))?;
    let start = marker
        .checked_add(MARKER.len())
        .ok_or_else(|| contract_error("factor expression offset overflow"))?;
    let opening = *payload
        .get(start)
        .ok_or_else(|| contract_error("factor release expression is absent"))?;
    if opening != b'{' && opening != b'[' {
        return Err(contract_error(
            "factor release expression must be an object or event array",
        ));
    }
    let mut depth = 0_usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut end = None;
    for (offset, byte) in payload[start..].iter().copied().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'\"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'\"' => in_string = true,
            b'{' | b'[' => {
                depth = depth
                    .checked_add(1)
                    .ok_or_else(|| contract_error("factor expression nesting overflow"))?;
            }
            b'}' | b']' => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| contract_error("factor expression delimiters are unbalanced"))?;
                if depth == 0 {
                    end = Some(
                        start
                            .checked_add(offset + 1)
                            .ok_or_else(|| contract_error("factor expression offset overflow"))?,
                    );
                    break;
                }
            }
            _ => {}
        }
    }
    let end = end.ok_or_else(|| contract_error("unterminated factor release expression"))?;
    if payload.get(end) != Some(&b',') {
        return Err(contract_error(
            "factor release expression is not in canonical field position",
        ));
    }
    let sanitized_len = payload
        .len()
        .checked_sub(end - start)
        .and_then(|value| value.checked_add(4))
        .ok_or_else(|| contract_error("factor release shallow payload size overflow"))?;
    let mut shallow = Vec::new();
    shallow
        .try_reserve_exact(sanitized_len)
        .map_err(|_| contract_error("factor release shallow payload allocation failed"))?;
    shallow.extend_from_slice(&payload[..start]);
    shallow.extend_from_slice(b"null");
    shallow.extend_from_slice(&payload[end..]);
    Ok((shallow, &payload[start..end]))
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorRevisionEntry {
    pub sequence: u64,
    pub reason: RevisionReason,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorRevisionChain {
    pub entries: Vec<FactorRevisionEntry>,
    pub deterministic_fingerprint: String,
}

impl FactorReleaseInput {
    pub const MAX_CANONICAL_BYTES: u64 = MAX_RELEASE_ENVELOPE_BYTES as u64;

    /// Historical raw carrier version. New production publication uses
    /// `CheckedFactorReleaseInput::FORMAT_VERSION`.
    pub const FORMAT_VERSION: u16 = REPLAY_FORMAT_VERSION;

    pub fn validate(&self, operators: &OperatorRegistry) -> Result<(), FactorError> {
        let codec = CodecVersion::for_input(self)?;
        validate_contract_canonical(&self.contract)?;
        self.contract.expression.admit()?;
        if let Some(pipeline) = &self.contract.cs_pipeline {
            CsPipeline::new().validate(pipeline)?;
        }
        self.definition.validate(&self.contract, operators)?;
        self.release.validate(&self.definition, &self.contract)?;
        if self.definition.id != self.release.definition_id
            || self.definition.output_frequency != self.contract.output_freq
            || self.release.market_params != self.contract.market_params
        {
            return Err(contract_error("factor release input owner join mismatch"));
        }
        self.definition
            .verify_committed_expression(&self.contract.expression)?;
        if codec.canonicalization_version() != self.definition.canonicalization_version {
            return Err(contract_error(
                "factor release input version tuple mismatch",
            ));
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, FactorError> {
        let codec = CodecVersion::for_input(self)?;
        self.contract.expression.admit()?;
        self.definition
            .verify_committed_expression(&self.contract.expression)?;
        let expression = match codec {
            CodecVersion::V1 => raw_json(expr_to_v1_bytes(&self.contract.expression)?)?,
            CodecVersion::V2 | CodecVersion::V3 => {
                let events = expr_to_v2_events(&self.contract.expression)?;
                raw_json(serde_json::to_vec(&events).map_err(|error| {
                    contract_error(format!("factor v2 expression encoding failed: {error}"))
                })?)?
            }
        };
        let wire = ReleaseInputWire {
            format_version: codec.format_version(),
            contract: ContractWire::from_contract(
                &self.contract,
                &self.definition.canonical_expression,
                expression,
            )?,
            definition: DefinitionWire::from_definition(&self.definition)?,
            release: ReleaseWire::from_release(&self.release)?,
        };
        let encoded = serde_json::to_vec(&wire)
            .map_err(|error| contract_error(format!("factor release encoding failed: {error}")))?;
        ensure_envelope_limit(encoded.len())?;
        Ok(encoded)
    }

    pub fn canonical_len(&self) -> Result<u64, FactorError> {
        u64::try_from(self.encode_canonical()?.len())
            .map_err(|_| contract_error("factor release encoding length overflow"))
    }

    pub fn research_scope_id(
        &self,
        operators: &OperatorRegistry,
    ) -> Result<FactorResearchScopeId, FactorError> {
        self.validate(operators)?;
        derive_research_scope_id(
            &self.release.market_params,
            &self.release.universe,
            self.definition.output_frequency,
        )
    }

    pub fn decode_committed_canonical(
        payload: &[u8],
        operators: &OperatorRegistry,
    ) -> Result<Self, FactorError> {
        ensure_envelope_limit(payload.len())?;
        let (shallow_payload, expression_payload) = split_expression_payload(payload)?;
        let wire: ReleaseInputWireRaw = serde_json::from_slice(&shallow_payload)
            .map_err(|error| contract_error(format!("factor release decode failed: {error}")))?;
        let codec = CodecVersion::select(
            wire.format_version,
            wire.definition.format_version,
            wire.release.format_version,
            &wire.definition.canonicalization_version,
            wire.definition.construction_version.as_deref(),
        )?;
        let expression = match codec {
            CodecVersion::V1 => expr_from_v1_bytes(expression_payload)?,
            CodecVersion::V2 | CodecVersion::V3 => {
                let events: Vec<ExprEventV2> =
                    serde_json::from_slice(expression_payload).map_err(|error| {
                        contract_error(format!("factor v2 expression decode failed: {error}"))
                    })?;
                expr_from_v2_events(events)?
            }
        };
        expression.admit()?;
        let contract =
            wire.contract
                .into_contract(expression, codec.canonicalization_version(), operators)?;
        let definition = wire.definition.into_definition()?;
        let release = wire.release.into_release()?;
        let input = FactorReleaseInput {
            contract,
            definition,
            release,
        };
        input.validate(operators)?;
        let canonical = input.encode_canonical()?;
        if canonical != payload {
            return Err(contract_error(
                "factor release payload is not the canonical byte representation",
            ));
        }
        Ok(input)
    }
}

impl CheckedFactorReleaseInput {
    pub const FORMAT_VERSION: u16 = FORMAT_VERSION;
    pub const CONSTRUCTION_VERSION: &'static str = CONSTRUCTION_VERSION;

    #[allow(clippy::too_many_arguments)]
    pub fn derive(
        contract: CheckedFactorContract,
        universe: UniverseSelectionDecl,
        direction: FactorDirection,
        dependencies: Vec<FactorReleaseDependency>,
        evidence: GateEvidence,
        revision: u64,
        supersedes: Option<FactorReleaseId>,
        revision_reason: Option<RevisionReason>,
        operators: &OperatorRegistry,
    ) -> Result<Self, FactorError> {
        contract.expression().exact_matches_registry(operators)?;
        contract.expression().require_executable(operators)?;
        let definition =
            FactorDefinition::derive_with_codec(contract.raw(), operators, CodecVersion::V3)?;
        let release = FactorRelease::derive_with_codec(
            &definition,
            contract.raw(),
            universe,
            direction,
            dependencies,
            evidence,
            revision,
            supersedes,
            revision_reason,
            CodecVersion::V3,
        )?;
        let checked = Self {
            contract,
            definition,
            release,
        };
        checked.validate(operators)?;
        Ok(checked)
    }

    pub fn validate(&self, operators: &OperatorRegistry) -> Result<(), FactorError> {
        self.contract
            .expression()
            .exact_matches_registry(operators)?;
        self.contract.expression().require_executable(operators)?;
        if CodecVersion::for_definition(&self.definition)? != CodecVersion::V3
            || self.release.format_version != FORMAT_VERSION
        {
            return Err(contract_error(
                "checked factor release requires the exact format-3 construction tuple",
            ));
        }
        let recomputed =
            FactorDefinition::derive_with_codec(self.contract.raw(), operators, CodecVersion::V3)?;
        if self.definition != recomputed {
            return Err(contract_error(
                "checked FactorDefinition construction identity mismatch",
            ));
        }
        self.release
            .validate(&self.definition, self.contract.raw())?;
        if self.definition.id != self.release.definition_id
            || self.definition.output_frequency != self.contract.raw().output_freq
            || self.release.market_params != self.contract.raw().market_params
        {
            return Err(contract_error("checked factor release owner join mismatch"));
        }
        Ok(())
    }

    pub fn encode_canonical(&self, operators: &OperatorRegistry) -> Result<Vec<u8>, FactorError> {
        self.validate(operators)?;
        FactorReleaseInput {
            contract: self.contract.raw().clone(),
            definition: self.definition.clone(),
            release: self.release.clone(),
        }
        .encode_canonical()
    }

    pub fn decode_canonical(
        payload: &[u8],
        operators: &OperatorRegistry,
    ) -> Result<Self, FactorError> {
        let raw = FactorReleaseInput::decode_committed_canonical(payload, operators)?;
        if raw.definition.format_version != FORMAT_VERSION
            || raw.release.format_version != FORMAT_VERSION
            || raw.definition.construction_version.as_deref() != Some(CONSTRUCTION_VERSION)
        {
            return Err(contract_error(
                "public checked factor release decoder accepts format 3 only",
            ));
        }
        let contract = CheckedFactorContract::check(raw.contract, operators)?;
        let checked = Self {
            contract,
            definition: raw.definition,
            release: raw.release,
        };
        checked.validate(operators)?;
        if checked.encode_canonical(operators)? != payload {
            return Err(contract_error(
                "checked factor release payload is not canonical",
            ));
        }
        Ok(checked)
    }

    pub fn contract(&self) -> &CheckedFactorContract {
        &self.contract
    }

    pub fn definition(&self) -> &FactorDefinition {
        &self.definition
    }

    pub fn release(&self) -> &FactorRelease {
        &self.release
    }

    pub fn research_scope_id(
        &self,
        operators: &OperatorRegistry,
    ) -> Result<FactorResearchScopeId, FactorError> {
        self.validate(operators)?;
        derive_research_scope_id(
            &self.release.market_params,
            &self.release.universe,
            self.definition.output_frequency,
        )
    }

    pub fn into_raw(self) -> FactorReleaseInput {
        FactorReleaseInput {
            contract: self.contract.into_raw(),
            definition: self.definition,
            release: self.release,
        }
    }
}

impl CheckedFactorReservationInput {
    pub fn new(
        release: CheckedFactorReleaseInput,
        candidate: FactorCandidate,
        operators: &OperatorRegistry,
    ) -> Result<Self, FactorError> {
        release.validate(operators)?;
        candidate.validate()?;
        if candidate.release_id != release.release.id {
            return Err(contract_error(
                "checked factor reservation candidate release mismatch",
            ));
        }
        Ok(Self { release, candidate })
    }

    pub fn release(&self) -> &CheckedFactorReleaseInput {
        &self.release
    }

    pub fn candidate(&self) -> &FactorCandidate {
        &self.candidate
    }

    pub fn into_raw(self) -> FactorReservationInput {
        FactorReservationInput {
            release: self.release.into_raw(),
            candidate: self.candidate,
        }
    }
}

impl<E: Serialize> ContractWire<E> {
    fn from_contract(
        contract: &FactorContract,
        canonical_expression: &str,
        expression: E,
    ) -> Result<Self, FactorError> {
        Ok(Self {
            canonical_expression: canonical_expression.to_string(),
            expression,
            output_frequency: frequency_tag(contract.output_freq),
            market_params: market_to_wire(&contract.market_params)?,
            coverage: coverage_to_wire(&contract.coverage)?,
            premise: premise_to_wire(&contract.premise)?,
            cs_pipeline: contract.cs_pipeline.as_ref().map(cs_to_wire).transpose()?,
            operator_refs: contract
                .operator_refs
                .iter()
                .map(|operator| operator.0.clone())
                .collect(),
        })
    }
}

impl ContractWireRaw {
    fn into_contract(
        self,
        expression: Expr,
        canonicalization_version: &str,
        operators: &OperatorRegistry,
    ) -> Result<FactorContract, FactorError> {
        if expression.canonical_for_version(canonicalization_version)? != self.canonical_expression
        {
            return Err(contract_error("factor expression is not canonical"));
        }
        let output_freq = frequency_from_tag(self.output_frequency)?;
        if expression.output_freq() != output_freq {
            return Err(contract_error("factor expression frequency mismatch"));
        }
        let expected_refs = expression.operators();
        let operator_refs = self
            .operator_refs
            .into_iter()
            .map(OperatorId)
            .collect::<Vec<_>>();
        if operator_refs != expected_refs {
            return Err(contract_error(
                "factor operator references are not canonical",
            ));
        }
        for operator in &operator_refs {
            if operators.get(operator).is_none() {
                return Err(FactorError::UnknownOperator {
                    name: operator.0.clone(),
                });
            }
        }
        Ok(FactorContract {
            id: super::registry::FactorId::unassigned(),
            expression,
            output_freq,
            market_params: market_from_wire(self.market_params)?,
            coverage: coverage_from_wire(self.coverage)?,
            premise: premise_from_wire(self.premise)?,
            dependencies: Vec::new(),
            cs_pipeline: self.cs_pipeline.map(cs_from_wire).transpose()?,
            operator_refs,
        })
    }
}

impl DefinitionWire {
    fn from_definition(definition: &FactorDefinition) -> Result<Self, FactorError> {
        Ok(Self {
            format_version: definition.format_version,
            id: definition.id.as_str().to_string(),
            canonical_expression: definition.canonical_expression.clone(),
            canonicalization_version: definition.canonicalization_version.clone(),
            construction_version: definition.construction_version.clone(),
            operator_closure: definition
                .operator_closure
                .iter()
                .map(|entry| OperatorClosureWire {
                    operator_id: entry.operator_id.0.clone(),
                    operator_version: entry.operator_version.0,
                    contract_fingerprint: entry.contract_fingerprint.clone(),
                    construction_schema_version: entry.construction_schema_version,
                    construction_fingerprint: entry.construction_fingerprint.clone(),
                })
                .collect(),
            output_frequency: frequency_tag(definition.output_frequency),
            cs_pipeline: definition
                .cs_pipeline
                .as_ref()
                .map(cs_to_wire)
                .transpose()?,
            dependency_fields: definition
                .dependency_fields
                .iter()
                .map(|field| field.0.clone())
                .collect(),
        })
    }

    fn into_definition(self) -> Result<FactorDefinition, FactorError> {
        Ok(FactorDefinition {
            format_version: self.format_version,
            id: FactorDefinitionId::parse(self.id)?,
            canonical_expression: self.canonical_expression,
            canonicalization_version: self.canonicalization_version,
            construction_version: self.construction_version,
            operator_closure: self
                .operator_closure
                .into_iter()
                .map(|entry| OperatorContractFingerprint {
                    operator_id: OperatorId(entry.operator_id),
                    operator_version: OperatorVersion(entry.operator_version),
                    contract_fingerprint: entry.contract_fingerprint,
                    construction_schema_version: entry.construction_schema_version,
                    construction_fingerprint: entry.construction_fingerprint,
                })
                .collect(),
            output_frequency: frequency_from_tag(self.output_frequency)?,
            cs_pipeline: self.cs_pipeline.map(cs_from_wire).transpose()?,
            dependency_fields: self
                .dependency_fields
                .into_iter()
                .map(FieldName::new)
                .collect(),
        })
    }
}

impl ReleaseWire {
    fn from_release(release: &FactorRelease) -> Result<Self, FactorError> {
        Ok(Self {
            format_version: release.format_version,
            id: release.id.as_str().to_string(),
            definition_id: release.definition_id.as_str().to_string(),
            evaluation_id: release.evaluation_id.as_str().to_string(),
            market_params: market_to_wire(&release.market_params)?,
            universe: universe_to_wire(&release.universe),
            direction: direction_tag(release.direction),
            dependencies: release
                .dependencies
                .iter()
                .map(|dependency| ReleaseDependencyWire {
                    role: match dependency.role {
                        FactorDependencyRole::InputFactor => 1,
                        FactorDependencyRole::BaseFactor => 2,
                    },
                    release_id: dependency.release_id.as_str().to_string(),
                })
                .collect(),
            coverage: coverage_to_wire(&release.coverage)?,
            premise: premise_to_wire(&release.premise)?,
            evidence: gate_to_wire(&release.evidence)?,
            revision: release.revision,
            supersedes: release
                .supersedes
                .as_ref()
                .map(|id| id.as_str().to_string()),
            revision_reason: release.revision_reason.map(revision_reason_tag),
        })
    }

    fn into_release(self) -> Result<FactorRelease, FactorError> {
        Ok(FactorRelease {
            format_version: self.format_version,
            id: FactorReleaseId::parse(self.id)?,
            definition_id: FactorDefinitionId::parse(self.definition_id)?,
            evaluation_id: FactorEvaluationId::parse(self.evaluation_id)?,
            market_params: market_from_wire(self.market_params)?,
            universe: universe_from_wire(self.universe)?,
            direction: direction_from_tag(self.direction)?,
            dependencies: self
                .dependencies
                .into_iter()
                .map(|dependency| {
                    Ok(FactorReleaseDependency {
                        role: match dependency.role {
                            1 => FactorDependencyRole::InputFactor,
                            2 => FactorDependencyRole::BaseFactor,
                            _ => return Err(contract_error("unknown factor dependency role")),
                        },
                        release_id: FactorReleaseId::parse(dependency.release_id)?,
                    })
                })
                .collect::<Result<Vec<_>, FactorError>>()?,
            coverage: coverage_from_wire(self.coverage)?,
            premise: premise_from_wire(self.premise)?,
            evidence: gate_from_wire(self.evidence)?,
            revision: self.revision,
            supersedes: self.supersedes.map(FactorReleaseId::parse).transpose()?,
            revision_reason: self
                .revision_reason
                .map(revision_reason_from_tag)
                .transpose()?,
        })
    }
}

impl FactorDefinition {
    pub fn encode_canonical(&self) -> Result<Vec<u8>, FactorError> {
        serde_json::to_vec(&DefinitionWire::from_definition(self)?)
            .map_err(|error| contract_error(format!("factor definition encoding failed: {error}")))
    }

    pub fn canonical_len(&self) -> Result<u64, FactorError> {
        struct CountingWriter(u64);

        impl std::io::Write for CountingWriter {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0 = self
                    .0
                    .checked_add(u64::try_from(bytes.len()).map_err(|_| {
                        std::io::Error::other("factor definition encoding length overflow")
                    })?)
                    .ok_or_else(|| {
                        std::io::Error::other("factor definition encoding length overflow")
                    })?;
                Ok(bytes.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let mut writer = CountingWriter(0);
        serde_json::to_writer(&mut writer, &DefinitionWire::from_definition(self)?)
            .map_err(|error| contract_error(format!("factor definition sizing failed: {error}")))?;
        Ok(writer.0)
    }

    pub fn derive(
        contract: &FactorContract,
        operators: &OperatorRegistry,
    ) -> Result<Self, FactorError> {
        Self::derive_with_codec(contract, operators, CodecVersion::V2)
    }

    pub fn derive_checked(
        contract: &CheckedFactorContract,
        operators: &OperatorRegistry,
    ) -> Result<Self, FactorError> {
        contract.expression().exact_matches_registry(operators)?;
        contract.expression().require_executable(operators)?;
        Self::derive_with_codec(contract.raw(), operators, CodecVersion::V3)
    }

    fn derive_with_codec(
        contract: &FactorContract,
        operators: &OperatorRegistry,
        codec: CodecVersion,
    ) -> Result<Self, FactorError> {
        contract.expression.admit()?;
        let canonical_expression = contract
            .expression
            .canonical_for_version(codec.canonicalization_version())?;
        let mut operator_closure = operator_closure(&contract.expression.operators(), operators)?;
        if codec == CodecVersion::V3 {
            for fingerprint in &mut operator_closure {
                let descriptor = operators
                    .descriptor(&fingerprint.operator_id.0)
                    .ok_or_else(|| FactorError::UnknownOperator {
                        name: fingerprint.operator_id.0.clone(),
                    })?;
                fingerprint.construction_schema_version =
                    Some(descriptor.construction_schema_version());
                fingerprint.construction_fingerprint =
                    Some(descriptor.construction_fingerprint().to_string());
            }
        }
        let mut dependency_fields = contract.expression.inputs();
        for fingerprint in &operator_closure {
            let operator = operators.get(&fingerprint.operator_id).ok_or_else(|| {
                FactorError::UnknownOperator {
                    name: fingerprint.operator_id.0.clone(),
                }
            })?;
            for dependency in &operator.dependencies {
                if let OperatorDepKind::Field(field) = &dependency.kind {
                    dependency_fields.push(field.clone());
                }
            }
        }
        dependency_fields.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
        dependency_fields.dedup_by(|left, right| left.0 == right.0);

        let mut identity = Canonical::domain(b"alfars.factor-definition\0");
        identity.string(&canonical_expression);
        identity.string(codec.canonicalization_version());
        if let Some(version) = codec.construction_version() {
            identity.string(version);
        }
        identity.len(operator_closure.len())?;
        for fingerprint in &operator_closure {
            identity.string(&fingerprint.operator_id.0);
            identity.u32(fingerprint.operator_version.0);
            identity.string(&fingerprint.contract_fingerprint);
            if codec == CodecVersion::V3 {
                identity.u16(fingerprint.construction_schema_version.ok_or_else(|| {
                    contract_error("format-3 operator construction schema is absent")
                })?);
                identity.string(fingerprint.construction_fingerprint.as_deref().ok_or_else(
                    || contract_error("format-3 operator construction fingerprint is absent"),
                )?);
            }
        }
        encode_frequency(contract.output_freq, &mut identity);
        encode_cs_pipeline(contract.cs_pipeline.as_ref(), &mut identity)?;
        identity.len(dependency_fields.len())?;
        for field in &dependency_fields {
            identity.string(&field.0);
        }
        let id = FactorDefinitionId::from_digest(identity.as_bytes());
        Ok(Self {
            id,
            canonical_expression,
            canonicalization_version: codec.canonicalization_version().to_string(),
            construction_version: codec.construction_version().map(str::to_string),
            operator_closure,
            output_frequency: contract.output_freq,
            cs_pipeline: contract.cs_pipeline.clone(),
            dependency_fields,
            format_version: codec.format_version(),
        })
    }

    pub fn verify_committed_expression(&self, expression: &Expr) -> Result<(), FactorError> {
        let codec = CodecVersion::for_definition(self)?;
        expression.admit()?;
        let canonical = expression.canonical_for_version(codec.canonicalization_version())?;
        if canonical != self.canonical_expression {
            return Err(contract_error(
                "FactorDefinition committed expression mismatch",
            ));
        }
        Ok(())
    }

    pub fn validate(
        &self,
        contract: &FactorContract,
        operators: &OperatorRegistry,
    ) -> Result<(), FactorError> {
        let recomputed =
            Self::derive_with_codec(contract, operators, CodecVersion::for_definition(self)?)?;
        if self != &recomputed {
            return Err(contract_error("FactorDefinition owner identity mismatch"));
        }
        Ok(())
    }
}

impl FactorRelease {
    #[allow(clippy::too_many_arguments)]
    pub fn derive(
        definition: &FactorDefinition,
        contract: &FactorContract,
        universe: UniverseSelectionDecl,
        direction: FactorDirection,
        dependencies: Vec<FactorReleaseDependency>,
        evidence: GateEvidence,
        revision: u64,
        supersedes: Option<FactorReleaseId>,
        revision_reason: Option<RevisionReason>,
    ) -> Result<Self, FactorError> {
        if CodecVersion::for_definition(definition)? != CodecVersion::V2 {
            return Err(contract_error(
                "new factor releases require the current definition format",
            ));
        }
        Self::derive_with_codec(
            definition,
            contract,
            universe,
            direction,
            dependencies,
            evidence,
            revision,
            supersedes,
            revision_reason,
            CodecVersion::V2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn derive_with_codec(
        definition: &FactorDefinition,
        contract: &FactorContract,
        universe: UniverseSelectionDecl,
        direction: FactorDirection,
        mut dependencies: Vec<FactorReleaseDependency>,
        evidence: GateEvidence,
        revision: u64,
        supersedes: Option<FactorReleaseId>,
        revision_reason: Option<RevisionReason>,
        codec: CodecVersion,
    ) -> Result<Self, FactorError> {
        if definition.output_frequency != contract.output_freq || revision == 0 {
            return Err(contract_error(
                "release definition frequency must match and revision must be positive",
            ));
        }
        let evidence = canonicalize_gate_evidence(evidence)?;
        let premise = canonicalize_premise(&contract.premise)?;
        match (&supersedes, revision, revision_reason) {
            (None, 1, None | Some(RevisionReason::Initial)) => {}
            (Some(_), value, Some(reason)) if value > 1 && reason != RevisionReason::Initial => {}
            _ => {
                return Err(contract_error(
                    "initial release is revision 1; superseding release requires a non-Initial reason",
                ));
            }
        }
        dependencies.sort_by(|left, right| {
            left.role
                .cmp(&right.role)
                .then_with(|| left.release_id.cmp(&right.release_id))
        });
        if dependencies.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(contract_error("duplicate factor release dependency"));
        }

        let mut evaluation = Canonical::domain(b"alfars.factor-evaluation\0");
        evaluation.string(definition.id.as_str());
        encode_market_params(&contract.market_params, &mut evaluation)?;
        encode_frequency(contract.output_freq, &mut evaluation);
        universe.encode(&mut evaluation)?;
        evaluation.u16(direction_tag(direction));
        evaluation.len(dependencies.len())?;
        for dependency in &dependencies {
            evaluation.u16(match dependency.role {
                FactorDependencyRole::InputFactor => 1,
                FactorDependencyRole::BaseFactor => 2,
            });
            evaluation.string(dependency.release_id.as_str());
        }
        let evaluation_id = FactorEvaluationId::from_digest(evaluation.as_bytes());

        let mut release = Canonical::domain(b"alfars.factor-release\0");
        release.string(evaluation_id.as_str());
        encode_coverage(&contract.coverage, &mut release)?;
        encode_premise(&premise, &mut release)?;
        encode_gate(&evidence, &mut release)?;
        release.u64(revision);
        release.option(supersedes.as_ref(), |out, id| out.string(id.as_str()));
        release.option(revision_reason.as_ref(), |out, reason| {
            out.u16(revision_reason_tag(*reason));
        });
        let id = FactorReleaseId::from_digest(release.as_bytes());

        Ok(Self {
            id,
            definition_id: definition.id.clone(),
            evaluation_id,
            market_params: contract.market_params.clone(),
            universe,
            direction,
            dependencies,
            coverage: contract.coverage.clone(),
            premise,
            evidence,
            revision,
            supersedes,
            revision_reason,
            format_version: codec.format_version(),
        })
    }

    pub fn with_evidence(mut self, evidence: GateEvidence) -> Result<Self, FactorError> {
        let evidence = canonicalize_gate_evidence(evidence)?;
        let mut release = Canonical::domain(b"alfars.factor-release\0");
        release.string(self.evaluation_id.as_str());
        encode_coverage(&self.coverage, &mut release)?;
        encode_premise(&self.premise, &mut release)?;
        encode_gate(&evidence, &mut release)?;
        release.u64(self.revision);
        release.option(self.supersedes.as_ref(), |out, id| out.string(id.as_str()));
        release.option(self.revision_reason.as_ref(), |out, reason| {
            out.u16(revision_reason_tag(*reason));
        });
        self.id = FactorReleaseId::from_digest(release.as_bytes());
        self.evidence = evidence;
        Ok(self)
    }

    pub fn validate(
        &self,
        definition: &FactorDefinition,
        contract: &FactorContract,
    ) -> Result<(), FactorError> {
        let codec = CodecVersion::select(
            definition.format_version,
            definition.format_version,
            self.format_version,
            &definition.canonicalization_version,
            definition.construction_version.as_deref(),
        )?;
        let recomputed = Self::derive_with_codec(
            definition,
            contract,
            self.universe.clone(),
            self.direction,
            self.dependencies.clone(),
            self.evidence.clone(),
            self.revision,
            self.supersedes.clone(),
            self.revision_reason,
            codec,
        )?;
        if self != &recomputed {
            return Err(contract_error("FactorRelease owner identity mismatch"));
        }
        Ok(())
    }
}

impl FactorCandidate {
    pub fn derive(
        release_id: FactorReleaseId,
        name: impl Into<String>,
        tags: impl IntoIterator<Item = String>,
    ) -> Result<Self, FactorError> {
        let canonical_name = canonical_text(name.into(), "factor candidate name", true)?;
        let mut sorted_tags = tags
            .into_iter()
            .map(|tag| canonical_text(tag, "factor candidate tag", true))
            .collect::<Result<Vec<_>, _>>()?;
        sorted_tags.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
        sorted_tags.dedup();
        let mut identity = Canonical::domain(b"alfars.factor-candidate\0");
        identity.string(release_id.as_str());
        identity.string(&canonical_name);
        identity.len(sorted_tags.len())?;
        for tag in &sorted_tags {
            identity.string(tag);
        }
        let id = FactorCandidateId::from_digest(identity.as_bytes());
        Ok(Self {
            format_version: LEGACY_FORMAT_VERSION,
            id,
            release_id,
            canonical_name,
            sorted_tags,
        })
    }

    pub fn validate(&self) -> Result<(), FactorError> {
        let recomputed = Self::derive(
            self.release_id.clone(),
            self.canonical_name.clone(),
            self.sorted_tags.clone(),
        )?;
        if self != &recomputed {
            return Err(contract_error("FactorCandidate owner identity mismatch"));
        }
        Ok(())
    }
}

pub fn project_candidate_aliases(
    release_id: &FactorReleaseId,
    aliases: &[(u64, FactorCandidate)],
) -> Result<FactorAliasProjection, FactorError> {
    if aliases.is_empty() {
        return Err(contract_error("factor alias projection is empty"));
    }
    let mut ordered = aliases.to_vec();
    ordered.sort_unstable_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| left.1.id.cmp(&right.1.id))
    });
    let mut ids = std::collections::BTreeSet::new();
    let mut tags = std::collections::BTreeSet::new();
    for (cohort_sequence, candidate) in &ordered {
        candidate.validate()?;
        if *cohort_sequence == 0
            || &candidate.release_id != release_id
            || !ids.insert(candidate.id.clone())
        {
            return Err(contract_error(
                "factor alias projection contains a foreign or duplicate candidate",
            ));
        }
        tags.extend(candidate.sorted_tags.iter().cloned());
    }
    let display = ordered
        .last()
        .map(|entry| &entry.1)
        .ok_or_else(|| contract_error("factor alias projection is empty"))?;
    let mut fingerprint = Canonical::domain(b"alfars.factor-alias-projection\0");
    fingerprint.string(release_id.as_str());
    fingerprint.len(ordered.len())?;
    for (cohort_sequence, candidate) in &ordered {
        fingerprint.u64(*cohort_sequence);
        fingerprint.string(candidate.id.as_str());
    }
    let sorted_tags = tags.into_iter().collect::<Vec<_>>();
    fingerprint.len(sorted_tags.len())?;
    for tag in &sorted_tags {
        fingerprint.string(tag);
    }
    Ok(FactorAliasProjection {
        release_id: release_id.clone(),
        alias_count: u64::try_from(ordered.len())
            .map_err(|_| contract_error("factor alias count overflow"))?,
        display_candidate_id: display.id.clone(),
        display_name: display.canonical_name.clone(),
        sorted_tags,
        deterministic_fingerprint: hex_sha256(fingerprint.as_bytes()),
    })
}

impl FactorRevisionChain {
    pub fn from_version(version: &FactorVersion) -> Result<Self, FactorError> {
        let mut reverse = Vec::new();
        let mut cursor = Some(version);
        while let Some(current) = cursor {
            reverse.push(FactorRevisionEntry {
                sequence: u64::try_from(current.seq)
                    .map_err(|_| contract_error("factor revision sequence overflow"))?,
                reason: current.reason,
            });
            cursor = current.supersedes.as_deref();
        }
        reverse.reverse();
        Self::from_entries(reverse)
    }

    pub fn validate(&self) -> Result<(), FactorError> {
        let recomputed = Self::from_entries(self.entries.clone())?;
        if self != &recomputed {
            return Err(contract_error("factor revision chain fingerprint mismatch"));
        }
        Ok(())
    }

    fn from_entries(entries: Vec<FactorRevisionEntry>) -> Result<Self, FactorError> {
        if entries.is_empty() {
            return Err(contract_error("factor revision chain must be nonempty"));
        }
        for (index, entry) in entries.iter().enumerate() {
            let expected = u64::try_from(index + 1)
                .map_err(|_| contract_error("factor revision sequence overflow"))?;
            if entry.sequence != expected {
                return Err(contract_error("factor revision chain must be contiguous"));
            }
            if (expected == 1) != (entry.reason == RevisionReason::Initial) {
                return Err(contract_error(
                    "only the first factor revision may use Initial reason",
                ));
            }
        }
        let mut canonical = Canonical::domain(b"alfars.factor-revision-chain\0");
        canonical.len(entries.len())?;
        for entry in &entries {
            canonical.u64(entry.sequence);
            canonical.u16(revision_reason_tag(entry.reason));
        }
        Ok(Self {
            entries,
            deterministic_fingerprint: hex_sha256(canonical.as_bytes()),
        })
    }
}

fn validate_contract_canonical(contract: &FactorContract) -> Result<(), FactorError> {
    if contract.id != super::registry::FactorId::unassigned() {
        return Err(contract_error(
            "stable factor input must not persist a process-local FactorId",
        ));
    }
    let canonical_operators = contract.expression.operators();
    if contract.operator_refs != canonical_operators {
        return Err(contract_error("factor operator refs must be canonical"));
    }
    if !contract.dependencies.is_empty() {
        return Err(contract_error(
            "legacy numeric dependency graph is not serializable; use stable release pins",
        ));
    }
    for pair in contract.market_params.markets.windows(2) {
        if pair[0].market.as_bytes() >= pair[1].market.as_bytes() {
            return Err(contract_error(
                "market declarations must be byte-sorted and unique",
            ));
        }
    }
    for market in &contract.market_params.markets {
        for pair in market.params.windows(2) {
            if pair[0].0.as_bytes() >= pair[1].0.as_bytes() {
                return Err(contract_error(
                    "market parameters must be byte-sorted and unique",
                ));
            }
        }
    }
    Ok(())
}

fn expr_to_v2_events(expr: &Expr) -> Result<Vec<ExprEventV2>, FactorError> {
    enum Task<'a> {
        Visit(&'a Expr),
        Activate { pointer: usize, slot: u32 },
        Deactivate { pointer: usize, slot: u32 },
    }

    expr.admit()?;
    let mut events = Vec::new();
    let mut tasks = vec![Task::Visit(expr)];
    let mut active = BTreeMap::<usize, Vec<u32>>::new();
    let mut next_slot = 1_u32;
    while let Some(task) = tasks.pop() {
        match task {
            Task::Activate { pointer, slot } => {
                active.entry(pointer).or_default().push(slot);
            }
            Task::Deactivate { pointer, slot } => {
                let slots = active
                    .get_mut(&pointer)
                    .ok_or_else(|| contract_error("inactive factor binding scope"))?;
                if slots.pop() != Some(slot) {
                    return Err(contract_error("malformed factor binding scope"));
                }
                if slots.is_empty() {
                    active.remove(&pointer);
                }
            }
            Task::Visit(current) => {
                let pointer = current as *const Expr as usize;
                if let Some(slot) = active.get(&pointer).and_then(|slots| slots.last()).copied() {
                    events.push(ExprEventV2::BindingRef { slot });
                    continue;
                }
                match current {
                    Expr::Literal(Literal::Boolean(value)) => events.push(ExprEventV2::Literal {
                        tag: 1,
                        bits: u64::from(*value),
                    }),
                    Expr::Literal(Literal::Integer(value)) => events.push(ExprEventV2::Literal {
                        tag: 2,
                        bits: u64::from_be_bytes(value.to_be_bytes()),
                    }),
                    Expr::Literal(Literal::Float(value)) => {
                        if !value.is_finite() {
                            return Err(contract_error("factor float literal must be finite"));
                        }
                        events.push(ExprEventV2::Literal {
                            tag: 3,
                            bits: value.to_bits(),
                        });
                    }
                    Expr::Literal(Literal::Null) => {
                        events.push(ExprEventV2::Literal { tag: 4, bits: 0 });
                    }
                    Expr::Column(value) => events.push(ExprEventV2::Column(canonical_text(
                        value.clone(),
                        "column",
                        true,
                    )?)),
                    Expr::VectorInput(value) => events.push(ExprEventV2::VectorInput(
                        canonical_text(value.clone(), "vector input", true)?,
                    )),
                    Expr::VectorReduce { expr, op } => {
                        events.push(ExprEventV2::VectorReduce {
                            op: vector_reduce_tag(*op),
                        });
                        tasks.push(Task::Visit(expr));
                    }
                    Expr::VectorIndex { expr, index } => {
                        events.push(ExprEventV2::VectorIndex {
                            index: u64::try_from(*index)
                                .map_err(|_| contract_error("vector index overflow"))?,
                        });
                        tasks.push(Task::Visit(expr));
                    }
                    Expr::Binary { left, op, right } => {
                        events.push(ExprEventV2::Binary {
                            op: canonical_text(op.clone(), "binary operator", true)?,
                        });
                        tasks.push(Task::Visit(right));
                        tasks.push(Task::Visit(left));
                    }
                    Expr::Unary { op, expr } => {
                        events.push(ExprEventV2::Unary {
                            op: canonical_text(op.clone(), "unary operator", true)?,
                        });
                        tasks.push(Task::Visit(expr));
                    }
                    Expr::Call { name, args } => {
                        events.push(ExprEventV2::Call {
                            name: canonical_text(name.clone(), "call operator", true)?,
                            argc: u32::try_from(args.len())
                                .map_err(|_| contract_error("call argument count overflow"))?,
                        });
                        for argument in args.iter().rev() {
                            tasks.push(Task::Visit(argument));
                        }
                    }
                    Expr::Let {
                        name,
                        binding,
                        body,
                    } => {
                        let slot = next_slot;
                        next_slot = next_slot
                            .checked_add(1)
                            .ok_or_else(|| contract_error("factor binding slot overflow"))?;
                        events.push(ExprEventV2::Let {
                            slot,
                            name: canonical_text(name.clone(), "binding name", true)?,
                        });
                        let binding_pointer = Arc::as_ptr(binding) as usize;
                        tasks.push(Task::Deactivate {
                            pointer: binding_pointer,
                            slot,
                        });
                        tasks.push(Task::Visit(body));
                        tasks.push(Task::Activate {
                            pointer: binding_pointer,
                            slot,
                        });
                        tasks.push(Task::Visit(binding));
                    }
                    Expr::Align { expr, rule, target } => {
                        events.push(ExprEventV2::Align {
                            rule: resample_rule_tag(*rule),
                            target: frequency_tag(*target),
                        });
                        tasks.push(Task::Visit(expr));
                    }
                    Expr::GroupBy { expr, keys } => {
                        events.push(ExprEventV2::GroupBy {
                            keys: group_keys_to_wire(keys),
                        });
                        tasks.push(Task::Visit(expr));
                    }
                    Expr::Conditional {
                        condition,
                        then_expr,
                        else_expr,
                    } => {
                        events.push(ExprEventV2::Conditional);
                        tasks.push(Task::Visit(else_expr));
                        tasks.push(Task::Visit(then_expr));
                        tasks.push(Task::Visit(condition));
                    }
                }
            }
        }
    }
    Ok(events)
}

fn group_keys_to_wire(keys: &[GroupKeyDecl]) -> Vec<GroupKeyWire> {
    keys.iter()
        .map(|key| match key {
            GroupKeyDecl::Field(field) => GroupKeyWire::Field(field.0.clone()),
            GroupKeyDecl::Frequency(frequency) => {
                GroupKeyWire::Frequency(frequency_tag(*frequency))
            }
        })
        .collect()
}

enum V2BuildKind {
    VectorReduce(VecReduceOp),
    VectorIndex(usize),
    Binary(String),
    Unary(String),
    Call(String),
    Let { slot: u32, name: String },
    Align(ResampleRule, Frequency),
    GroupBy(Vec<GroupKeyDecl>),
    Conditional,
}

struct V2BuildFrame {
    kind: V2BuildKind,
    arity: usize,
    children: Vec<Arc<Expr>>,
}

fn expr_from_v2_events(events: Vec<ExprEventV2>) -> Result<Expr, FactorError> {
    let max_events = super::ast::MAX_PROGRAM_NODES
        .checked_add(super::ast::MAX_PROGRAM_EDGES)
        .ok_or_else(|| resource_error("factor event limit overflow"))?;
    if events.is_empty() {
        return Err(contract_error("factor expression event tape is empty"));
    }
    if events.len() > max_events {
        return Err(resource_error("factor expression event limit exceeded"));
    }
    let mut frames = Vec::<V2BuildFrame>::new();
    let mut active = BTreeMap::<u32, Arc<Expr>>::new();
    let mut root = None;
    let mut next_slot = 1_u32;
    let mut unique_nodes = 0_usize;
    let mut edges = 0_usize;

    for event in events {
        if root.is_some() {
            return Err(contract_error("trailing factor expression events"));
        }
        let arity = v2_event_arity(&event)?;
        let depth = frames
            .len()
            .checked_add(1)
            .ok_or_else(|| resource_error("factor expression depth counter overflow"))?;
        if depth > super::ast::MAX_PROGRAM_DEPTH {
            return Err(resource_error("factor expression depth limit exceeded"));
        }
        edges = edges
            .checked_add(arity)
            .ok_or_else(|| resource_error("factor expression edge counter overflow"))?;
        if edges > super::ast::MAX_PROGRAM_EDGES {
            return Err(resource_error("factor expression edge limit exceeded"));
        }
        if !matches!(&event, ExprEventV2::BindingRef { .. }) {
            unique_nodes = unique_nodes
                .checked_add(1)
                .ok_or_else(|| resource_error("factor expression node counter overflow"))?;
            if unique_nodes > super::ast::MAX_PROGRAM_NODES {
                return Err(resource_error("factor expression node limit exceeded"));
            }
        }
        let completed = match event {
            ExprEventV2::Literal { tag: 1, bits: 0 } => {
                Some(Arc::new(Expr::Literal(Literal::Boolean(false))))
            }
            ExprEventV2::Literal { tag: 1, bits: 1 } => {
                Some(Arc::new(Expr::Literal(Literal::Boolean(true))))
            }
            ExprEventV2::Literal { tag: 2, bits } => Some(Arc::new(Expr::Literal(
                Literal::Integer(i64::from_be_bytes(bits.to_be_bytes())),
            ))),
            ExprEventV2::Literal { tag: 3, bits } => {
                let value = f64::from_bits(bits);
                if !value.is_finite() {
                    return Err(contract_error("factor float literal must be finite"));
                }
                Some(Arc::new(Expr::Literal(Literal::Float(value))))
            }
            ExprEventV2::Literal { tag: 4, bits: 0 } => {
                Some(Arc::new(Expr::Literal(Literal::Null)))
            }
            ExprEventV2::Literal { .. } => {
                return Err(contract_error("malformed factor literal"));
            }
            ExprEventV2::Column(value) => Some(Arc::new(Expr::Column(canonical_text(
                value, "column", true,
            )?))),
            ExprEventV2::VectorInput(value) => Some(Arc::new(Expr::VectorInput(canonical_text(
                value,
                "vector input",
                true,
            )?))),
            ExprEventV2::BindingRef { slot } => Some(
                active
                    .get(&slot)
                    .cloned()
                    .ok_or_else(|| contract_error("inactive factor binding reference"))?,
            ),
            ExprEventV2::VectorReduce { op } => {
                frames.push(new_v2_frame(
                    V2BuildKind::VectorReduce(vector_reduce_from_tag(op)?),
                    1,
                )?);
                None
            }
            ExprEventV2::VectorIndex { index } => {
                frames.push(new_v2_frame(
                    V2BuildKind::VectorIndex(
                        usize::try_from(index)
                            .map_err(|_| contract_error("vector index overflow"))?,
                    ),
                    1,
                )?);
                None
            }
            ExprEventV2::Binary { op } => {
                frames.push(new_v2_frame(
                    V2BuildKind::Binary(canonical_text(op, "binary operator", true)?),
                    2,
                )?);
                None
            }
            ExprEventV2::Unary { op } => {
                frames.push(new_v2_frame(
                    V2BuildKind::Unary(canonical_text(op, "unary operator", true)?),
                    1,
                )?);
                None
            }
            ExprEventV2::Call { name, argc } => {
                let arity = usize::try_from(argc)
                    .map_err(|_| contract_error("call argument count overflow"))?;
                if arity == 0 {
                    Some(Arc::new(Expr::Call {
                        name: canonical_text(name, "call operator", true)?,
                        args: Vec::new(),
                    }))
                } else {
                    frames.push(new_v2_frame(
                        V2BuildKind::Call(canonical_text(name, "call operator", true)?),
                        arity,
                    )?);
                    None
                }
            }
            ExprEventV2::Let { slot, name } => {
                if slot == 0 || slot != next_slot || active.contains_key(&slot) {
                    return Err(contract_error("malformed factor binding slot"));
                }
                next_slot = next_slot
                    .checked_add(1)
                    .ok_or_else(|| contract_error("factor binding slot overflow"))?;
                frames.push(new_v2_frame(
                    V2BuildKind::Let {
                        slot,
                        name: canonical_text(name, "binding name", true)?,
                    },
                    2,
                )?);
                None
            }
            ExprEventV2::Align { rule, target } => {
                frames.push(new_v2_frame(
                    V2BuildKind::Align(resample_rule_from_tag(rule)?, frequency_from_tag(target)?),
                    1,
                )?);
                None
            }
            ExprEventV2::GroupBy { keys } => {
                frames.push(new_v2_frame(
                    V2BuildKind::GroupBy(group_keys_from_wire(keys)?),
                    1,
                )?);
                None
            }
            ExprEventV2::Conditional => {
                frames.push(new_v2_frame(V2BuildKind::Conditional, 3)?);
                None
            }
        };
        if let Some(node) = completed {
            complete_v2_node(node, &mut frames, &mut active, &mut root)?;
        }
    }
    if !frames.is_empty() {
        return Err(contract_error("incomplete factor expression event tape"));
    }
    let root = root.ok_or_else(|| contract_error("empty factor expression event tape"))?;
    let expression = Arc::into_inner(root)
        .ok_or_else(|| contract_error("factor expression root has unexpected owners"))?;
    expression.admit()?;
    Ok(expression)
}

fn v2_event_arity(event: &ExprEventV2) -> Result<usize, FactorError> {
    match event {
        ExprEventV2::Literal { .. }
        | ExprEventV2::Column(_)
        | ExprEventV2::VectorInput(_)
        | ExprEventV2::BindingRef { .. } => Ok(0),
        ExprEventV2::VectorReduce { .. }
        | ExprEventV2::VectorIndex { .. }
        | ExprEventV2::Unary { .. }
        | ExprEventV2::Align { .. }
        | ExprEventV2::GroupBy { .. } => Ok(1),
        ExprEventV2::Binary { .. } | ExprEventV2::Let { .. } => Ok(2),
        ExprEventV2::Conditional => Ok(3),
        ExprEventV2::Call { argc, .. } => {
            usize::try_from(*argc).map_err(|_| resource_error("factor call arity counter overflow"))
        }
    }
}

fn new_v2_frame(kind: V2BuildKind, arity: usize) -> Result<V2BuildFrame, FactorError> {
    let mut children = Vec::new();
    children
        .try_reserve_exact(arity)
        .map_err(|_| contract_error("factor expression frame allocation failed"))?;
    Ok(V2BuildFrame {
        kind,
        arity,
        children,
    })
}

fn complete_v2_node(
    mut node: Arc<Expr>,
    frames: &mut Vec<V2BuildFrame>,
    active: &mut BTreeMap<u32, Arc<Expr>>,
    root: &mut Option<Arc<Expr>>,
) -> Result<(), FactorError> {
    loop {
        let Some(frame) = frames.last_mut() else {
            if root.replace(node).is_some() {
                return Err(contract_error("multiple factor expression roots"));
            }
            return Ok(());
        };
        frame.children.push(node);
        if let V2BuildKind::Let { slot, .. } = &frame.kind
            && frame.children.len() == 1
            && active
                .insert(*slot, Arc::clone(&frame.children[0]))
                .is_some()
        {
            return Err(contract_error("duplicate active factor binding slot"));
        }
        if frame.children.len() < frame.arity {
            return Ok(());
        }
        let frame = frames
            .pop()
            .ok_or_else(|| contract_error("factor expression frame underflow"))?;
        if let V2BuildKind::Let { slot, .. } = &frame.kind {
            let binding = frame
                .children
                .first()
                .ok_or_else(|| contract_error("missing factor binding"))?;
            let removed = active
                .remove(slot)
                .ok_or_else(|| contract_error("inactive factor binding slot"))?;
            if !Arc::ptr_eq(binding, &removed) {
                return Err(contract_error("factor binding identity mismatch"));
            }
        }
        node = Arc::new(v2_frame_into_expr(frame)?);
    }
}

fn v2_frame_into_expr(frame: V2BuildFrame) -> Result<Expr, FactorError> {
    let mut children = frame.children.into_iter();
    Ok(match frame.kind {
        V2BuildKind::VectorReduce(op) => Expr::VectorReduce {
            expr: next_v2_child(&mut children)?,
            op,
        },
        V2BuildKind::VectorIndex(index) => Expr::VectorIndex {
            expr: next_v2_child(&mut children)?,
            index,
        },
        V2BuildKind::Binary(op) => Expr::Binary {
            left: next_v2_child(&mut children)?,
            op,
            right: next_v2_child(&mut children)?,
        },
        V2BuildKind::Unary(op) => Expr::Unary {
            op,
            expr: next_v2_child(&mut children)?,
        },
        V2BuildKind::Call(name) => Expr::Call {
            name,
            args: children.collect(),
        },
        V2BuildKind::Let { name, .. } => Expr::Let {
            name,
            binding: next_v2_child(&mut children)?,
            body: next_v2_child(&mut children)?,
        },
        V2BuildKind::Align(rule, target) => Expr::Align {
            expr: next_v2_child(&mut children)?,
            rule,
            target,
        },
        V2BuildKind::GroupBy(keys) => Expr::GroupBy {
            expr: next_v2_child(&mut children)?,
            keys,
        },
        V2BuildKind::Conditional => Expr::Conditional {
            condition: next_v2_child(&mut children)?,
            then_expr: next_v2_child(&mut children)?,
            else_expr: next_v2_child(&mut children)?,
        },
    })
}

fn next_v2_child(children: &mut impl Iterator<Item = Arc<Expr>>) -> Result<Arc<Expr>, FactorError> {
    children
        .next()
        .ok_or_else(|| contract_error("missing factor expression child"))
}

fn group_keys_from_wire(keys: Vec<GroupKeyWire>) -> Result<Vec<GroupKeyDecl>, FactorError> {
    keys.into_iter()
        .map(|key| match key {
            GroupKeyWire::Field(field) => Ok(GroupKeyDecl::Field(FieldName::new(field))),
            GroupKeyWire::Frequency(frequency) => {
                Ok(GroupKeyDecl::Frequency(frequency_from_tag(frequency)?))
            }
        })
        .collect()
}

struct CappedJsonWriter {
    bytes: Vec<u8>,
}

impl CappedJsonWriter {
    fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    fn push(&mut self, bytes: &[u8]) -> Result<(), FactorError> {
        let next = self
            .bytes
            .len()
            .checked_add(bytes.len())
            .ok_or_else(|| resource_error("factor expression byte count overflow"))?;
        if next > MAX_RELEASE_ENVELOPE_BYTES {
            return Err(resource_error("factor expression byte limit exceeded"));
        }
        self.bytes
            .try_reserve(bytes.len())
            .map_err(|_| resource_error("factor expression encoding allocation failed"))?;
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }
}

impl std::io::Write for CappedJsonWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.push(bytes)
            .map_err(|_| std::io::Error::other("factor expression byte limit exceeded"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn expr_to_v1_bytes(expr: &Expr) -> Result<Vec<u8>, FactorError> {
    enum Task<'a> {
        Expr(&'a Expr),
        Bytes(&'static [u8]),
        String(&'a str),
        U64(u64),
        GroupKey(&'a GroupKeyDecl),
    }

    expr.admit()?;
    let mut writer = CappedJsonWriter::new();
    let mut tasks = vec![Task::Expr(expr)];
    while let Some(task) = tasks.pop() {
        match task {
            Task::Bytes(bytes) => writer.push(bytes)?,
            Task::String(value) => serde_json::to_writer(&mut writer, value).map_err(|error| {
                contract_error(format!("factor v1 string encoding failed: {error}"))
            })?,
            Task::U64(value) => serde_json::to_writer(&mut writer, &value).map_err(|error| {
                contract_error(format!("factor v1 integer encoding failed: {error}"))
            })?,
            Task::GroupKey(key) => match key {
                GroupKeyDecl::Field(field) => {
                    tasks.push(Task::Bytes(b"}"));
                    tasks.push(Task::String(&field.0));
                    tasks.push(Task::Bytes(b"{\"kind\":\"Field\",\"payload\":"));
                }
                GroupKeyDecl::Frequency(frequency) => {
                    tasks.push(Task::Bytes(b"}"));
                    tasks.push(Task::U64(u64::from(frequency_tag(*frequency))));
                    tasks.push(Task::Bytes(b"{\"kind\":\"Frequency\",\"payload\":"));
                }
            },
            Task::Expr(current) => match current {
                Expr::Literal(value) => {
                    let (tag, bits) = match value {
                        Literal::Boolean(value) => (1, u64::from(*value)),
                        Literal::Integer(value) => (2, u64::from_be_bytes(value.to_be_bytes())),
                        Literal::Float(value) if value.is_finite() => (3, value.to_bits()),
                        Literal::Float(_) => {
                            return Err(contract_error("factor float literal must be finite"));
                        }
                        Literal::Null => (4, 0),
                    };
                    tasks.push(Task::Bytes(b"}}"));
                    tasks.push(Task::U64(bits));
                    tasks.push(Task::Bytes(b",\"bits\":"));
                    tasks.push(Task::U64(tag));
                    tasks.push(Task::Bytes(b"{\"kind\":\"Literal\",\"payload\":{\"tag\":"));
                }
                Expr::Column(value) => {
                    require_canonical_expr_text(value, "column")?;
                    tasks.push(Task::Bytes(b"}"));
                    tasks.push(Task::String(value));
                    tasks.push(Task::Bytes(b"{\"kind\":\"Column\",\"payload\":"));
                }
                Expr::VectorInput(value) => {
                    require_canonical_expr_text(value, "vector input")?;
                    tasks.push(Task::Bytes(b"}"));
                    tasks.push(Task::String(value));
                    tasks.push(Task::Bytes(b"{\"kind\":\"VectorInput\",\"payload\":"));
                }
                Expr::VectorReduce { expr, op } => {
                    tasks.push(Task::Bytes(b"}}"));
                    tasks.push(Task::U64(u64::from(vector_reduce_tag(*op))));
                    tasks.push(Task::Bytes(b",\"op\":"));
                    tasks.push(Task::Expr(expr));
                    tasks.push(Task::Bytes(
                        b"{\"kind\":\"VectorReduce\",\"payload\":{\"expr\":",
                    ));
                }
                Expr::VectorIndex { expr, index } => {
                    tasks.push(Task::Bytes(b"}}"));
                    tasks.push(Task::U64(
                        u64::try_from(*index)
                            .map_err(|_| contract_error("vector index overflow"))?,
                    ));
                    tasks.push(Task::Bytes(b",\"index\":"));
                    tasks.push(Task::Expr(expr));
                    tasks.push(Task::Bytes(
                        b"{\"kind\":\"VectorIndex\",\"payload\":{\"expr\":",
                    ));
                }
                Expr::Binary { left, op, right } => {
                    require_canonical_expr_text(op, "binary operator")?;
                    tasks.push(Task::Bytes(b"}}"));
                    tasks.push(Task::Expr(right));
                    tasks.push(Task::Bytes(b",\"right\":"));
                    tasks.push(Task::String(op));
                    tasks.push(Task::Bytes(b",\"op\":"));
                    tasks.push(Task::Expr(left));
                    tasks.push(Task::Bytes(b"{\"kind\":\"Binary\",\"payload\":{\"left\":"));
                }
                Expr::Unary { op, expr } => {
                    require_canonical_expr_text(op, "unary operator")?;
                    tasks.push(Task::Bytes(b"}}"));
                    tasks.push(Task::Expr(expr));
                    tasks.push(Task::Bytes(b",\"expr\":"));
                    tasks.push(Task::String(op));
                    tasks.push(Task::Bytes(b"{\"kind\":\"Unary\",\"payload\":{\"op\":"));
                }
                Expr::Call { name, args } => {
                    require_canonical_expr_text(name, "call operator")?;
                    tasks.push(Task::Bytes(b"]}}"));
                    for (index, argument) in args.iter().enumerate().rev() {
                        tasks.push(Task::Expr(argument));
                        if index != 0 {
                            tasks.push(Task::Bytes(b","));
                        }
                    }
                    tasks.push(Task::Bytes(b",\"args\":["));
                    tasks.push(Task::String(name));
                    tasks.push(Task::Bytes(b"{\"kind\":\"Call\",\"payload\":{\"name\":"));
                }
                Expr::Let {
                    name,
                    binding,
                    body,
                } => {
                    require_canonical_expr_text(name, "binding name")?;
                    tasks.push(Task::Bytes(b"}}"));
                    tasks.push(Task::Expr(body));
                    tasks.push(Task::Bytes(b",\"body\":"));
                    tasks.push(Task::Expr(binding));
                    tasks.push(Task::Bytes(b",\"binding\":"));
                    tasks.push(Task::String(name));
                    tasks.push(Task::Bytes(b"{\"kind\":\"Let\",\"payload\":{\"name\":"));
                }
                Expr::Align { expr, rule, target } => {
                    tasks.push(Task::Bytes(b"}}"));
                    tasks.push(Task::U64(u64::from(frequency_tag(*target))));
                    tasks.push(Task::Bytes(b",\"target\":"));
                    tasks.push(Task::U64(u64::from(resample_rule_tag(*rule))));
                    tasks.push(Task::Bytes(b",\"rule\":"));
                    tasks.push(Task::Expr(expr));
                    tasks.push(Task::Bytes(b"{\"kind\":\"Align\",\"payload\":{\"expr\":"));
                }
                Expr::GroupBy { expr, keys } => {
                    tasks.push(Task::Bytes(b"]}}"));
                    for (index, key) in keys.iter().enumerate().rev() {
                        tasks.push(Task::GroupKey(key));
                        if index != 0 {
                            tasks.push(Task::Bytes(b","));
                        }
                    }
                    tasks.push(Task::Bytes(b",\"keys\":["));
                    tasks.push(Task::Expr(expr));
                    tasks.push(Task::Bytes(b"{\"kind\":\"GroupBy\",\"payload\":{\"expr\":"));
                }
                Expr::Conditional {
                    condition,
                    then_expr,
                    else_expr,
                } => {
                    tasks.push(Task::Bytes(b"}}"));
                    tasks.push(Task::Expr(else_expr));
                    tasks.push(Task::Bytes(b",\"else_expr\":"));
                    tasks.push(Task::Expr(then_expr));
                    tasks.push(Task::Bytes(b",\"then_expr\":"));
                    tasks.push(Task::Expr(condition));
                    tasks.push(Task::Bytes(
                        b"{\"kind\":\"Conditional\",\"payload\":{\"condition\":",
                    ));
                }
            },
        }
    }
    Ok(writer.bytes)
}

fn require_canonical_expr_text(value: &str, field: &'static str) -> Result<(), FactorError> {
    if canonical_text(value.to_string(), field, true)? != value {
        return Err(contract_error(format!("factor {field} is not canonical")));
    }
    Ok(())
}

struct V1JsonCursor<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> V1JsonCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn expect(&mut self, expected: &[u8]) -> Result<(), FactorError> {
        let end = self
            .position
            .checked_add(expected.len())
            .ok_or_else(|| contract_error("factor v1 cursor overflow"))?;
        if self.bytes.get(self.position..end) != Some(expected) {
            return Err(contract_error("malformed canonical factor v1 expression"));
        }
        self.position = end;
        Ok(())
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.position).copied()
    }

    fn string(&mut self) -> Result<String, FactorError> {
        if self.peek() != Some(b'\"') {
            return Err(contract_error("expected factor v1 JSON string"));
        }
        let start = self.position;
        self.position += 1;
        let mut escaped = false;
        while let Some(byte) = self.bytes.get(self.position).copied() {
            self.position += 1;
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'\"' {
                return serde_json::from_slice(&self.bytes[start..self.position]).map_err(
                    |error| contract_error(format!("factor v1 string decode failed: {error}")),
                );
            }
        }
        Err(contract_error("unterminated factor v1 JSON string"))
    }

    fn u64(&mut self) -> Result<u64, FactorError> {
        let start = self.position;
        while self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
            self.position += 1;
        }
        if self.position == start {
            return Err(contract_error("expected factor v1 unsigned integer"));
        }
        let text = std::str::from_utf8(&self.bytes[start..self.position])
            .map_err(|_| contract_error("factor v1 integer is not UTF-8"))?;
        text.parse::<u64>()
            .map_err(|_| contract_error("factor v1 integer overflow"))
    }

    fn is_done(&self) -> bool {
        self.position == self.bytes.len()
    }
}

enum V1ParseTask {
    Expr,
    VectorReduceAfterChild(usize),
    VectorIndexAfterChild(usize),
    BinaryAfterLeft(usize),
    BinaryAfterRight,
    UnaryAfterChild,
    CallArgs { event: usize, count: u32 },
    LetAfterBinding(usize),
    LetAfterBody,
    AlignAfterChild(usize),
    GroupByAfterChild(usize),
    ConditionalAfterCondition,
    ConditionalAfterThen,
    ConditionalAfterElse,
}

fn expr_from_v1_bytes(bytes: &[u8]) -> Result<Expr, FactorError> {
    ensure_envelope_limit(bytes.len())?;
    let mut cursor = V1JsonCursor::new(bytes);
    let mut tasks = vec![V1ParseTask::Expr];
    let mut events = Vec::<ExprEventV2>::new();
    let mut next_slot = 1_u32;
    while let Some(task) = tasks.pop() {
        match task {
            V1ParseTask::Expr => {
                cursor.expect(b"{\"kind\":")?;
                let kind = cursor.string()?;
                cursor.expect(b",\"payload\":")?;
                let event_index = events.len();
                match kind.as_str() {
                    "Literal" => {
                        cursor.expect(b"{\"tag\":")?;
                        let tag = u16::try_from(cursor.u64()?)
                            .map_err(|_| contract_error("factor v1 literal tag overflow"))?;
                        cursor.expect(b",\"bits\":")?;
                        let bits = cursor.u64()?;
                        cursor.expect(b"}}")?;
                        events.push(ExprEventV2::Literal { tag, bits });
                    }
                    "Column" => {
                        events.push(ExprEventV2::Column(cursor.string()?));
                        cursor.expect(b"}")?;
                    }
                    "VectorInput" => {
                        events.push(ExprEventV2::VectorInput(cursor.string()?));
                        cursor.expect(b"}")?;
                    }
                    "VectorReduce" => {
                        cursor.expect(b"{\"expr\":")?;
                        events.push(ExprEventV2::VectorReduce { op: 0 });
                        tasks.push(V1ParseTask::VectorReduceAfterChild(event_index));
                        tasks.push(V1ParseTask::Expr);
                    }
                    "VectorIndex" => {
                        cursor.expect(b"{\"expr\":")?;
                        events.push(ExprEventV2::VectorIndex { index: 0 });
                        tasks.push(V1ParseTask::VectorIndexAfterChild(event_index));
                        tasks.push(V1ParseTask::Expr);
                    }
                    "Binary" => {
                        cursor.expect(b"{\"left\":")?;
                        events.push(ExprEventV2::Binary { op: String::new() });
                        tasks.push(V1ParseTask::BinaryAfterLeft(event_index));
                        tasks.push(V1ParseTask::Expr);
                    }
                    "Unary" => {
                        cursor.expect(b"{\"op\":")?;
                        let op = cursor.string()?;
                        cursor.expect(b",\"expr\":")?;
                        events.push(ExprEventV2::Unary { op });
                        tasks.push(V1ParseTask::UnaryAfterChild);
                        tasks.push(V1ParseTask::Expr);
                    }
                    "Call" => {
                        cursor.expect(b"{\"name\":")?;
                        let name = cursor.string()?;
                        cursor.expect(b",\"args\":[")?;
                        events.push(ExprEventV2::Call { name, argc: 0 });
                        tasks.push(V1ParseTask::CallArgs {
                            event: event_index,
                            count: 0,
                        });
                    }
                    "Let" => {
                        cursor.expect(b"{\"name\":")?;
                        let name = cursor.string()?;
                        cursor.expect(b",\"binding\":")?;
                        let slot = next_slot;
                        next_slot = next_slot
                            .checked_add(1)
                            .ok_or_else(|| contract_error("factor v1 binding slot overflow"))?;
                        events.push(ExprEventV2::Let { slot, name });
                        tasks.push(V1ParseTask::LetAfterBinding(event_index));
                        tasks.push(V1ParseTask::Expr);
                    }
                    "Align" => {
                        cursor.expect(b"{\"expr\":")?;
                        events.push(ExprEventV2::Align { rule: 0, target: 0 });
                        tasks.push(V1ParseTask::AlignAfterChild(event_index));
                        tasks.push(V1ParseTask::Expr);
                    }
                    "GroupBy" => {
                        cursor.expect(b"{\"expr\":")?;
                        events.push(ExprEventV2::GroupBy { keys: Vec::new() });
                        tasks.push(V1ParseTask::GroupByAfterChild(event_index));
                        tasks.push(V1ParseTask::Expr);
                    }
                    "Conditional" => {
                        cursor.expect(b"{\"condition\":")?;
                        events.push(ExprEventV2::Conditional);
                        tasks.push(V1ParseTask::ConditionalAfterCondition);
                        tasks.push(V1ParseTask::Expr);
                    }
                    _ => return Err(contract_error("unknown factor v1 expression kind")),
                }
            }
            V1ParseTask::VectorReduceAfterChild(event) => {
                cursor.expect(b",\"op\":")?;
                let op = u16::try_from(cursor.u64()?)
                    .map_err(|_| contract_error("factor v1 vector operation overflow"))?;
                cursor.expect(b"}}")?;
                match events.get_mut(event) {
                    Some(ExprEventV2::VectorReduce { op: target }) => *target = op,
                    _ => return Err(contract_error("factor v1 event frame mismatch")),
                }
            }
            V1ParseTask::VectorIndexAfterChild(event) => {
                cursor.expect(b",\"index\":")?;
                let index = cursor.u64()?;
                cursor.expect(b"}}")?;
                match events.get_mut(event) {
                    Some(ExprEventV2::VectorIndex { index: target }) => *target = index,
                    _ => return Err(contract_error("factor v1 event frame mismatch")),
                }
            }
            V1ParseTask::BinaryAfterLeft(event) => {
                cursor.expect(b",\"op\":")?;
                let op = cursor.string()?;
                cursor.expect(b",\"right\":")?;
                match events.get_mut(event) {
                    Some(ExprEventV2::Binary { op: target }) => *target = op,
                    _ => return Err(contract_error("factor v1 event frame mismatch")),
                }
                tasks.push(V1ParseTask::BinaryAfterRight);
                tasks.push(V1ParseTask::Expr);
            }
            V1ParseTask::BinaryAfterRight
            | V1ParseTask::UnaryAfterChild
            | V1ParseTask::LetAfterBody
            | V1ParseTask::ConditionalAfterElse => cursor.expect(b"}}")?,
            V1ParseTask::CallArgs { event, count } => {
                if cursor.peek() == Some(b']') {
                    cursor.expect(b"]}}")?;
                    match events.get_mut(event) {
                        Some(ExprEventV2::Call { argc, .. }) => *argc = count,
                        _ => return Err(contract_error("factor v1 event frame mismatch")),
                    }
                } else {
                    if count != 0 {
                        cursor.expect(b",")?;
                    }
                    let next = count
                        .checked_add(1)
                        .ok_or_else(|| contract_error("factor v1 call arity overflow"))?;
                    tasks.push(V1ParseTask::CallArgs { event, count: next });
                    tasks.push(V1ParseTask::Expr);
                }
            }
            V1ParseTask::LetAfterBinding(_event) => {
                cursor.expect(b",\"body\":")?;
                tasks.push(V1ParseTask::LetAfterBody);
                tasks.push(V1ParseTask::Expr);
            }
            V1ParseTask::AlignAfterChild(event) => {
                cursor.expect(b",\"rule\":")?;
                let rule = u16::try_from(cursor.u64()?)
                    .map_err(|_| contract_error("factor v1 align rule overflow"))?;
                cursor.expect(b",\"target\":")?;
                let target = u16::try_from(cursor.u64()?)
                    .map_err(|_| contract_error("factor v1 frequency overflow"))?;
                cursor.expect(b"}}")?;
                match events.get_mut(event) {
                    Some(ExprEventV2::Align {
                        rule: event_rule,
                        target: event_target,
                    }) => {
                        *event_rule = rule;
                        *event_target = target;
                    }
                    _ => return Err(contract_error("factor v1 event frame mismatch")),
                }
            }
            V1ParseTask::GroupByAfterChild(event) => {
                cursor.expect(b",\"keys\":[")?;
                let mut keys = Vec::new();
                while cursor.peek() != Some(b']') {
                    if !keys.is_empty() {
                        cursor.expect(b",")?;
                    }
                    cursor.expect(b"{\"kind\":")?;
                    let kind = cursor.string()?;
                    cursor.expect(b",\"payload\":")?;
                    let key = match kind.as_str() {
                        "Field" => GroupKeyWire::Field(cursor.string()?),
                        "Frequency" => GroupKeyWire::Frequency(
                            u16::try_from(cursor.u64()?)
                                .map_err(|_| contract_error("factor v1 frequency overflow"))?,
                        ),
                        _ => return Err(contract_error("unknown factor v1 group key")),
                    };
                    cursor.expect(b"}")?;
                    keys.push(key);
                }
                cursor.expect(b"]}}")?;
                match events.get_mut(event) {
                    Some(ExprEventV2::GroupBy { keys: target }) => *target = keys,
                    _ => return Err(contract_error("factor v1 event frame mismatch")),
                }
            }
            V1ParseTask::ConditionalAfterCondition => {
                cursor.expect(b",\"then_expr\":")?;
                tasks.push(V1ParseTask::ConditionalAfterThen);
                tasks.push(V1ParseTask::Expr);
            }
            V1ParseTask::ConditionalAfterThen => {
                cursor.expect(b",\"else_expr\":")?;
                tasks.push(V1ParseTask::ConditionalAfterElse);
                tasks.push(V1ParseTask::Expr);
            }
        }
        let max_events = super::ast::MAX_PROGRAM_NODES
            .checked_add(super::ast::MAX_PROGRAM_EDGES)
            .ok_or_else(|| resource_error("factor v1 event limit overflow"))?;
        if events.len() > max_events || tasks.len() > max_events {
            return Err(resource_error(
                "factor v1 expression resource limit exceeded",
            ));
        }
    }
    if !cursor.is_done() {
        return Err(contract_error("trailing factor v1 expression bytes"));
    }
    expr_from_v2_events(events)
}

fn vector_reduce_tag(op: VecReduceOp) -> u16 {
    match op {
        VecReduceOp::Std => 1,
        VecReduceOp::Mean => 2,
        VecReduceOp::Sum => 3,
        VecReduceOp::Min => 4,
        VecReduceOp::Max => 5,
        VecReduceOp::Count => 6,
    }
}

fn vector_reduce_from_tag(tag: u16) -> Result<VecReduceOp, FactorError> {
    match tag {
        1 => Ok(VecReduceOp::Std),
        2 => Ok(VecReduceOp::Mean),
        3 => Ok(VecReduceOp::Sum),
        4 => Ok(VecReduceOp::Min),
        5 => Ok(VecReduceOp::Max),
        6 => Ok(VecReduceOp::Count),
        _ => Err(contract_error("unknown vector-reduce operation")),
    }
}

fn resample_rule_tag(rule: ResampleRule) -> u16 {
    match rule {
        ResampleRule::DownFirst => 1,
        ResampleRule::DownLast => 2,
        ResampleRule::DownMean => 3,
        ResampleRule::DownSum => 4,
        ResampleRule::UpForwardFill => 5,
        ResampleRule::UpForbidden => 6,
        ResampleRule::AsofPrevQuarterV1 => 7,
    }
}

fn resample_rule_from_tag(tag: u16) -> Result<ResampleRule, FactorError> {
    match tag {
        1 => Ok(ResampleRule::DownFirst),
        2 => Ok(ResampleRule::DownLast),
        3 => Ok(ResampleRule::DownMean),
        4 => Ok(ResampleRule::DownSum),
        5 => Ok(ResampleRule::UpForwardFill),
        6 => Ok(ResampleRule::UpForbidden),
        7 => Ok(ResampleRule::AsofPrevQuarterV1),
        _ => Err(contract_error("unknown resample rule")),
    }
}

fn market_to_wire(params: &MarketParamsDecl) -> Result<Vec<MarketWire>, FactorError> {
    params
        .markets
        .iter()
        .map(|market| {
            Ok(MarketWire {
                market: canonical_text(market.market.clone(), "market", true)?,
                params: market
                    .params
                    .iter()
                    .map(|(key, value)| {
                        if !value.is_finite() {
                            return Err(contract_error("market parameter must be finite"));
                        }
                        Ok((
                            canonical_text(key.clone(), "market parameter key", true)?,
                            value.to_bits(),
                        ))
                    })
                    .collect::<Result<Vec<_>, FactorError>>()?,
                version: canonical_text(market.version.clone(), "market parameter version", true)?,
            })
        })
        .collect()
}

fn market_from_wire(markets: Vec<MarketWire>) -> Result<MarketParamsDecl, FactorError> {
    Ok(MarketParamsDecl {
        markets: markets
            .into_iter()
            .map(|market| {
                Ok(super::registry::MarketParams {
                    market: canonical_text(market.market, "market", true)?,
                    params: market
                        .params
                        .into_iter()
                        .map(|(key, bits)| {
                            let value = f64::from_bits(bits);
                            if !value.is_finite() {
                                return Err(contract_error("market parameter must be finite"));
                            }
                            Ok((canonical_text(key, "market parameter key", true)?, value))
                        })
                        .collect::<Result<Vec<_>, FactorError>>()?,
                    version: canonical_text(market.version, "market parameter version", true)?,
                })
            })
            .collect::<Result<Vec<_>, FactorError>>()?,
    })
}

fn coverage_to_wire(coverage: &CoverageDecl) -> Result<CoverageWire, FactorError> {
    if !coverage.min_coverage.is_finite() || !coverage.expected_missing_ratio.is_finite() {
        return Err(contract_error("coverage ratios must be finite"));
    }
    Ok(CoverageWire {
        covered_range: coverage
            .covered_range
            .map(|range| (range.start().days(), range.end().days())),
        min_coverage_bits: coverage.min_coverage.to_bits(),
        expected_missing_ratio_bits: coverage.expected_missing_ratio.to_bits(),
        changes_watch: coverage.changes_watch,
    })
}

fn coverage_from_wire(wire: CoverageWire) -> Result<CoverageDecl, FactorError> {
    let min_coverage = f64::from_bits(wire.min_coverage_bits);
    let expected_missing_ratio = f64::from_bits(wire.expected_missing_ratio_bits);
    if !min_coverage.is_finite() || !expected_missing_ratio.is_finite() {
        return Err(contract_error("coverage ratios must be finite"));
    }
    let covered_range = match wire.covered_range {
        Some((start, end)) => Some(
            DateRange::new(Date::from_days(start), Date::from_days(end))
                .ok_or_else(|| contract_error("coverage range is reversed"))?,
        ),
        None => None,
    };
    Ok(CoverageDecl {
        covered_range,
        min_coverage,
        expected_missing_ratio,
        changes_watch: wire.changes_watch,
    })
}

fn premise_to_wire(premise: &PremiseDecl) -> Result<Vec<PremiseWire>, FactorError> {
    canonicalize_premise(premise)?
        .premises
        .iter()
        .map(|entry| {
            Ok(PremiseWire {
                kind: canonical_text(entry.kind.clone(), "premise kind", true)?,
                description: canonical_text(
                    entry.description.clone(),
                    "premise description",
                    true,
                )?,
                watch: entry.watch.clone(),
            })
        })
        .collect()
}

fn premise_from_wire(premises: Vec<PremiseWire>) -> Result<PremiseDecl, FactorError> {
    Ok(PremiseDecl {
        premises: premises
            .into_iter()
            .map(|entry| {
                Ok(super::registry::Premise {
                    kind: canonical_text(entry.kind, "premise kind", true)?,
                    description: canonical_text(entry.description, "premise description", true)?,
                    watch: entry
                        .watch
                        .into_iter()
                        .map(|value| canonical_text(value, "premise watch", true))
                        .collect::<Result<Vec<_>, FactorError>>()?,
                })
            })
            .collect::<Result<Vec<_>, FactorError>>()?,
    })
}

fn gate_to_wire(evidence: &GateEvidence) -> Result<GateWire, FactorError> {
    let evidence = canonicalize_gate_evidence(evidence.clone())?;
    Ok(GateWire {
        definition_doc: evidence.definition_doc,
        inspection_report: evidence.inspection_report,
        code_id: evidence.code_id,
        dependency_data: evidence
            .dependency_data
            .into_iter()
            .map(|handle| handle.0)
            .collect(),
        version: evidence.version,
        author: evidence.author,
    })
}

fn gate_from_wire(wire: GateWire) -> Result<GateEvidence, FactorError> {
    let evidence = GateEvidence {
        definition_doc: wire.definition_doc,
        inspection_report: wire.inspection_report,
        code_id: wire.code_id,
        dependency_data: wire
            .dependency_data
            .into_iter()
            .map(DatasetHandle::new)
            .collect(),
        version: wire.version,
        author: wire.author,
    };
    validate_gate_evidence(&evidence)?;
    Ok(evidence)
}

fn universe_to_wire(universe: &UniverseSelectionDecl) -> UniverseWire {
    if let Some((resolved_base, sorted_excludes)) = universe.named_pit() {
        UniverseWire {
            kind: 1,
            resolved_base: Some(resolved_base.to_string()),
            sorted_excludes: sorted_excludes.to_vec(),
            contract_fingerprint: None,
        }
    } else {
        UniverseWire {
            kind: 2,
            resolved_base: None,
            sorted_excludes: Vec::new(),
            contract_fingerprint: universe.explicit_contract_fingerprint().map(str::to_string),
        }
    }
}

fn universe_from_wire(wire: UniverseWire) -> Result<UniverseSelectionDecl, FactorError> {
    match wire.kind {
        1 if wire.contract_fingerprint.is_none() => {
            UniverseSelectionDecl::from_persisted_named_pit(
                wire.resolved_base
                    .ok_or_else(|| contract_error("named universe base is absent"))?,
                wire.sorted_excludes,
            )
        }
        2 if wire.resolved_base.is_none() && wire.sorted_excludes.is_empty() => {
            UniverseSelectionDecl::from_persisted_explicit_fingerprint(
                wire.contract_fingerprint
                    .ok_or_else(|| contract_error("explicit universe fingerprint is absent"))?,
            )
        }
        _ => Err(contract_error("unknown or malformed universe declaration")),
    }
}

fn cs_to_wire(pipeline: &CsPipelineDecl) -> Result<CsPipelineWire, FactorError> {
    CsPipeline::new().validate(pipeline)?;
    Ok(CsPipelineWire {
        winsorize: pipeline
            .winsorize
            .as_ref()
            .map(|winsor| {
                let (method, first, second) = match winsor.method {
                    WinsorMethod::Sigma(value) => (1, value, 0.0),
                    WinsorMethod::Quantile(left, right) => (2, left, right),
                };
                for value in [first, second, winsor.bounds.0, winsor.bounds.1] {
                    if !value.is_finite() {
                        return Err(contract_error("winsor values must be finite"));
                    }
                }
                Ok(WinsorWire {
                    method,
                    first_bits: first.to_bits(),
                    second_bits: second.to_bits(),
                    lower_bound_bits: winsor.bounds.0.to_bits(),
                    upper_bound_bits: winsor.bounds.1.to_bits(),
                })
            })
            .transpose()?,
        standardize: pipeline
            .standardize
            .as_ref()
            .map(|standardize| match standardize.method {
                StdMethod::ZScore => 1,
                StdMethod::Rank => 2,
            }),
        neutralize: pipeline.neutralize.as_ref().map(|neutralize| {
            neutralize
                .factors
                .iter()
                .map(|factor| NeutralizeWire {
                    field: factor.field.0.clone(),
                    version: factor.version.as_ref().map(data_version_to_wire),
                })
                .collect()
        }),
        missing: pipeline
            .missing
            .mapping
            .iter()
            .map(|(reason, action)| (missing_reason_tag(reason), missing_action_tag(action)))
            .collect(),
        statistics_window_kind: match pipeline.statistics_window.kind {
            StatsWindowKind::Rolling => 1,
            StatsWindowKind::Expanding => 2,
        },
        statistics_window_length: u64::try_from(pipeline.statistics_window.length)
            .map_err(|_| contract_error("statistics window length overflow"))?,
    })
}

fn cs_from_wire(wire: CsPipelineWire) -> Result<CsPipelineDecl, FactorError> {
    let pipeline = CsPipelineDecl {
        winsorize: wire
            .winsorize
            .map(|winsor| {
                let first = f64::from_bits(winsor.first_bits);
                let second = f64::from_bits(winsor.second_bits);
                let lower = f64::from_bits(winsor.lower_bound_bits);
                let upper = f64::from_bits(winsor.upper_bound_bits);
                if [first, second, lower, upper]
                    .into_iter()
                    .any(|value| !value.is_finite())
                {
                    return Err(contract_error("winsor values must be finite"));
                }
                Ok(WinsorDecl {
                    method: match winsor.method {
                        1 => WinsorMethod::Sigma(first),
                        2 => WinsorMethod::Quantile(first, second),
                        _ => return Err(contract_error("unknown winsor method")),
                    },
                    bounds: (lower, upper),
                })
            })
            .transpose()?,
        standardize: wire
            .standardize
            .map(|method| {
                Ok(StdDecl {
                    method: match method {
                        1 => StdMethod::ZScore,
                        2 => StdMethod::Rank,
                        _ => return Err(contract_error("unknown standardize method")),
                    },
                })
            })
            .transpose()?,
        neutralize: wire.neutralize.map(|factors| NeutralizeDecl {
            factors: factors
                .into_iter()
                .map(|factor| NeutralizeFactor {
                    field: FieldName::new(factor.field),
                    version: factor.version.map(data_version_from_wire),
                })
                .collect(),
        }),
        missing: MissingHandlingDecl {
            mapping: wire
                .missing
                .into_iter()
                .map(|(reason, action)| {
                    Ok((
                        missing_reason_from_tag(reason)?,
                        missing_action_from_tag(action)?,
                    ))
                })
                .collect::<Result<Vec<_>, FactorError>>()?,
        },
        statistics_window: StatsWindow {
            kind: match wire.statistics_window_kind {
                1 => StatsWindowKind::Rolling,
                2 => StatsWindowKind::Expanding,
                _ => return Err(contract_error("unknown statistics-window kind")),
            },
            length: usize::try_from(wire.statistics_window_length)
                .map_err(|_| contract_error("statistics window length overflow"))?,
        },
    };
    CsPipeline::new().validate(&pipeline)?;
    Ok(pipeline)
}

fn data_version_to_wire(version: &DataVersion) -> DataVersionWire {
    DataVersionWire {
        dataset: version.dataset.0,
        schema_major: version.schema.major,
        schema_minor: version.schema.minor,
        fingerprint: version.fingerprint.clone(),
        created_at_micros: version.created_at.micros(),
        supersedes: version
            .supersedes
            .as_deref()
            .map(data_version_to_wire)
            .map(Box::new),
    }
}

fn data_version_from_wire(wire: DataVersionWire) -> DataVersion {
    DataVersion {
        dataset: DatasetHandle::new(wire.dataset),
        schema: SchemaVersion {
            major: wire.schema_major,
            minor: wire.schema_minor,
        },
        fingerprint: wire.fingerprint,
        created_at: Timestamp::from_micros(wire.created_at_micros),
        supersedes: wire
            .supersedes
            .map(|prior| Box::new(data_version_from_wire(*prior))),
    }
}

fn missing_reason_tag(reason: &alfars_contracts::market::missing::MissingReason) -> u16 {
    match reason {
        alfars_contracts::market::missing::MissingReason::Missing => 1,
        alfars_contracts::market::missing::MissingReason::NotTradable => 2,
        alfars_contracts::market::missing::MissingReason::Zero => 3,
        alfars_contracts::market::missing::MissingReason::NotInUniverse => 4,
    }
}

fn missing_reason_from_tag(
    tag: u16,
) -> Result<alfars_contracts::market::missing::MissingReason, FactorError> {
    match tag {
        1 => Ok(alfars_contracts::market::missing::MissingReason::Missing),
        2 => Ok(alfars_contracts::market::missing::MissingReason::NotTradable),
        3 => Ok(alfars_contracts::market::missing::MissingReason::Zero),
        4 => Ok(alfars_contracts::market::missing::MissingReason::NotInUniverse),
        _ => Err(contract_error("unknown missing reason")),
    }
}

fn missing_action_tag(action: &MissingAction) -> u16 {
    match action {
        MissingAction::Leave => 1,
        MissingAction::FillForward => 2,
        MissingAction::Zero => 3,
        MissingAction::Mark => 4,
    }
}

fn missing_action_from_tag(tag: u16) -> Result<MissingAction, FactorError> {
    match tag {
        1 => Ok(MissingAction::Leave),
        2 => Ok(MissingAction::FillForward),
        3 => Ok(MissingAction::Zero),
        4 => Ok(MissingAction::Mark),
        _ => Err(contract_error("unknown missing action")),
    }
}

fn frequency_tag(frequency: Frequency) -> u16 {
    match frequency {
        Frequency::M1 => 1,
        Frequency::M5 => 2,
        Frequency::M15 => 3,
        Frequency::M30 => 4,
        Frequency::H1 => 5,
        Frequency::D1 => 6,
        Frequency::W1 => 7,
        Frequency::MN1 => 8,
        Frequency::Q1 => 9,
        Frequency::H8 => 10,
    }
}

fn frequency_from_tag(tag: u16) -> Result<Frequency, FactorError> {
    match tag {
        1 => Ok(Frequency::M1),
        2 => Ok(Frequency::M5),
        3 => Ok(Frequency::M15),
        4 => Ok(Frequency::M30),
        5 => Ok(Frequency::H1),
        6 => Ok(Frequency::D1),
        7 => Ok(Frequency::W1),
        8 => Ok(Frequency::MN1),
        9 => Ok(Frequency::Q1),
        10 => Ok(Frequency::H8),
        _ => Err(contract_error("unknown frequency")),
    }
}

fn direction_from_tag(tag: u16) -> Result<FactorDirection, FactorError> {
    match tag {
        1 => Ok(FactorDirection::Long),
        2 => Ok(FactorDirection::Reverse),
        _ => Err(contract_error("unknown factor direction")),
    }
}

fn revision_reason_from_tag(tag: u16) -> Result<RevisionReason, FactorError> {
    match tag {
        1 => Ok(RevisionReason::Initial),
        2 => Ok(RevisionReason::ImplementationChange),
        3 => Ok(RevisionReason::UpstreamDataChange),
        4 => Ok(RevisionReason::ParameterChange),
        5 => Ok(RevisionReason::MarketReparameterized),
        _ => Err(contract_error("unknown revision reason")),
    }
}

fn operator_closure(
    roots: &[OperatorId],
    registry: &OperatorRegistry,
) -> Result<Vec<OperatorContractFingerprint>, FactorError> {
    fn visit(
        id: &OperatorId,
        registry: &OperatorRegistry,
        visiting: &mut BTreeSet<String>,
        finished: &mut BTreeMap<String, OperatorContractFingerprint>,
    ) -> Result<(), FactorError> {
        if finished.contains_key(&id.0) {
            return Ok(());
        }
        if !visiting.insert(id.0.clone()) {
            return Err(contract_error(format!(
                "operator dependency cycle at '{}'",
                id.0
            )));
        }
        let contract = registry
            .get(id)
            .ok_or_else(|| FactorError::UnknownOperator { name: id.0.clone() })?;
        let mut dependencies = contract
            .dependencies
            .iter()
            .filter_map(|dependency| match &dependency.kind {
                OperatorDepKind::Operator(operator) => Some(operator.clone()),
                OperatorDepKind::Field(_) => None,
            })
            .collect::<Vec<_>>();
        dependencies.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
        dependencies.dedup_by(|left, right| left.0 == right.0);
        for dependency in dependencies {
            visit(&dependency, registry, visiting, finished)?;
        }
        visiting.remove(&id.0);
        finished.insert(
            id.0.clone(),
            OperatorContractFingerprint {
                operator_id: id.clone(),
                operator_version: contract.version,
                contract_fingerprint: operator_contract_fingerprint(contract)?,
                construction_schema_version: None,
                construction_fingerprint: None,
            },
        );
        Ok(())
    }

    let mut roots = roots.to_vec();
    roots.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
    roots.dedup_by(|left, right| left.0 == right.0);
    let mut visiting = BTreeSet::new();
    let mut finished = BTreeMap::new();
    for root in roots {
        visit(&root, registry, &mut visiting, &mut finished)?;
    }
    Ok(finished.into_values().collect())
}

fn operator_contract_fingerprint(contract: &OperatorContract) -> Result<String, FactorError> {
    let mut out = Canonical::domain(b"alfars.operator-contract\0");
    out.string(&contract.id.0);
    out.u32(contract.version.0);
    let mut aliases = contract.aliases.clone();
    aliases.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    aliases.dedup();
    out.len(aliases.len())?;
    for alias in aliases {
        out.string(&alias);
    }
    out.len(contract.input_schema.len())?;
    for input in &contract.input_schema {
        out.string(&input.name);
        out.u16(value_type_tag(input.dtype));
        out.boolean(input.is_parameter);
        out.boolean(input.optional);
    }
    out.u16(value_type_tag(contract.output_schema.dtype));
    out.u16(match contract.output_schema.value_domain {
        ValueDomain::Numeric => 1,
        ValueDomain::Boolean => 2,
    });
    let mut dependencies = contract.dependencies.clone();
    dependencies.sort_by_key(operator_dependency_key);
    out.len(dependencies.len())?;
    for dependency in dependencies {
        match dependency.kind {
            OperatorDepKind::Field(field) => {
                out.u16(1);
                out.string(&field.0);
            }
            OperatorDepKind::Operator(operator) => {
                out.u16(2);
                out.string(&operator.0);
            }
        }
        out.string(&dependency.reference);
    }
    match contract.boundary.window_fill {
        WindowFill::NaN => out.u16(1),
        WindowFill::Partial { min_periods } => {
            out.u16(2);
            out.u64(
                u64::try_from(min_periods).map_err(|_| contract_error("min_periods overflow"))?,
            );
        }
        WindowFill::Reject => out.u16(3),
    }
    out.u16(match contract.boundary.empty_input {
        EmptyInput::NaN => 1,
        EmptyInput::Reject => 2,
    });
    out.u16(match contract.boundary.all_missing {
        AllMissing::NaN => 1,
        AllMissing::Reject => 2,
        AllMissing::Zero => 3,
        AllMissing::One => 4,
    });
    out.u16(match contract.domain.zero_division {
        ZeroDivision::NaN => 1,
        ZeroDivision::Reject => 2,
    });
    out.u16(match contract.domain.negative_value {
        NegativeValue::Allow => 1,
        NegativeValue::SignSensitive => 2,
    });
    out.u16(match contract.rank_semantics.tie_rule {
        TieRule::Average => 1,
        TieRule::Competition => 2,
        TieRule::StableBreak => 3,
    });
    out.u16(match contract.rank_semantics.rank_stability {
        RankStability::Stable => 1,
        RankStability::Unstable => 2,
    });
    Ok(hex_sha256(out.as_bytes()))
}

fn operator_dependency_key(dependency: &super::operator::OperatorDep) -> (u16, String, String) {
    match &dependency.kind {
        OperatorDepKind::Field(field) => (1, field.0.clone(), dependency.reference.clone()),
        OperatorDepKind::Operator(operator) => {
            (2, operator.0.clone(), dependency.reference.clone())
        }
    }
}

fn encode_cs_pipeline(
    pipeline: Option<&CsPipelineDecl>,
    out: &mut Canonical,
) -> Result<(), FactorError> {
    out.try_option(pipeline, |out, pipeline| {
        out.try_option(pipeline.winsorize.as_ref(), |out, winsor| {
            match winsor.method {
                WinsorMethod::Sigma(value) => {
                    out.u16(1);
                    out.finite_f64(value)?;
                }
                WinsorMethod::Quantile(left, right) => {
                    out.u16(2);
                    out.finite_f64(left)?;
                    out.finite_f64(right)?;
                }
            }
            out.finite_f64(winsor.bounds.0)?;
            out.finite_f64(winsor.bounds.1)?;
            Ok(())
        })?;
        out.option(pipeline.standardize.as_ref(), |out, standardize| {
            out.u16(match standardize.method {
                StdMethod::ZScore => 1,
                StdMethod::Rank => 2,
            });
        });
        out.try_option(pipeline.neutralize.as_ref(), |out, neutralize| {
            out.len(neutralize.factors.len())?;
            for factor in &neutralize.factors {
                out.string(&factor.field.0);
                out.option(factor.version.as_ref(), encode_data_version);
            }
            Ok(())
        })?;
        out.len(pipeline.missing.mapping.len())?;
        for (reason, action) in &pipeline.missing.mapping {
            out.u16(match reason {
                alfars_contracts::market::missing::MissingReason::Missing => 1,
                alfars_contracts::market::missing::MissingReason::NotTradable => 2,
                alfars_contracts::market::missing::MissingReason::Zero => 3,
                alfars_contracts::market::missing::MissingReason::NotInUniverse => 4,
            });
            out.u16(match action {
                MissingAction::Leave => 1,
                MissingAction::FillForward => 2,
                MissingAction::Zero => 3,
                MissingAction::Mark => 4,
            });
        }
        out.u16(match pipeline.statistics_window.kind {
            StatsWindowKind::Rolling => 1,
            StatsWindowKind::Expanding => 2,
        });
        out.u64(
            u64::try_from(pipeline.statistics_window.length)
                .map_err(|_| contract_error("statistics window length overflow"))?,
        );
        Ok(())
    })
}

fn encode_data_version(out: &mut Canonical, version: &DataVersion) {
    out.u64(version.dataset.0);
    out.u32(version.schema.major);
    out.u32(version.schema.minor);
    out.string(&version.fingerprint);
    out.u64(version.created_at.0);
    out.option(version.supersedes.as_deref(), encode_data_version);
}

fn encode_market_params(params: &MarketParamsDecl, out: &mut Canonical) -> Result<(), FactorError> {
    let mut markets = params.markets.iter().collect::<Vec<_>>();
    markets.sort_by(|left, right| left.market.as_bytes().cmp(right.market.as_bytes()));
    if markets
        .windows(2)
        .any(|pair| pair[0].market == pair[1].market)
    {
        return Err(contract_error("duplicate market parameter declaration"));
    }
    out.len(markets.len())?;
    for market in markets {
        let name = canonical_text(market.market.clone(), "market", true)?;
        let version = canonical_text(market.version.clone(), "market parameter version", true)?;
        out.string(&name);
        out.string(&version);
        let mut values = market.params.iter().collect::<Vec<_>>();
        values.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
        if values.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(contract_error("duplicate market parameter key"));
        }
        out.len(values.len())?;
        for (key, value) in values {
            out.string(&canonical_text(key.clone(), "market parameter key", true)?);
            out.finite_f64(*value)?;
        }
    }
    Ok(())
}

fn encode_coverage(coverage: &CoverageDecl, out: &mut Canonical) -> Result<(), FactorError> {
    out.option(coverage.covered_range.as_ref(), |out, range| {
        out.u32(range.start().days());
        out.u32(range.end().days());
    });
    out.finite_f64(coverage.min_coverage)?;
    out.finite_f64(coverage.expected_missing_ratio)?;
    out.boolean(coverage.changes_watch);
    Ok(())
}

fn encode_premise(premise: &PremiseDecl, out: &mut Canonical) -> Result<(), FactorError> {
    out.len(premise.premises.len())?;
    for entry in &premise.premises {
        out.string(&canonical_text(entry.kind.clone(), "premise kind", true)?);
        out.string(&canonical_text(
            entry.description.clone(),
            "premise description",
            true,
        )?);
        let mut watch = entry.watch.clone();
        watch.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
        watch.dedup();
        out.len(watch.len())?;
        for value in watch {
            out.string(&canonical_text(value, "premise watch", true)?);
        }
    }
    Ok(())
}

fn validate_gate_evidence(evidence: &GateEvidence) -> Result<(), FactorError> {
    if evidence.dependency_data.is_empty() {
        return Err(FactorError::GateRejected {
            reason: "factor evidence requires at least one dependency dataset".to_string(),
        });
    }
    for (value, name) in [
        (&evidence.definition_doc, "definition_doc"),
        (&evidence.inspection_report, "inspection_report"),
        (&evidence.code_id, "code_id"),
        (&evidence.version, "version"),
        (&evidence.author, "author"),
    ] {
        canonical_text(value.clone(), name, true)?;
    }
    Ok(())
}

fn canonicalize_gate_evidence(mut evidence: GateEvidence) -> Result<GateEvidence, FactorError> {
    validate_gate_evidence(&evidence)?;
    evidence.definition_doc = canonical_text(evidence.definition_doc, "definition_doc", true)?;
    evidence.inspection_report =
        canonical_text(evidence.inspection_report, "inspection_report", true)?;
    evidence.code_id = canonical_text(evidence.code_id, "code_id", true)?;
    evidence.version = canonical_text(evidence.version, "version", true)?;
    evidence.author = canonical_text(evidence.author, "author", true)?;
    evidence.dependency_data.sort_by_key(|handle| handle.0);
    evidence.dependency_data.dedup_by_key(|handle| handle.0);
    Ok(evidence)
}

fn canonicalize_premise(premise: &PremiseDecl) -> Result<PremiseDecl, FactorError> {
    let premises = premise
        .premises
        .iter()
        .map(|entry| {
            let mut watch = entry
                .watch
                .iter()
                .cloned()
                .map(|value| canonical_text(value, "premise watch", true))
                .collect::<Result<Vec<_>, FactorError>>()?;
            watch.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
            watch.dedup();
            Ok(super::registry::Premise {
                kind: canonical_text(entry.kind.clone(), "premise kind", true)?,
                description: canonical_text(
                    entry.description.clone(),
                    "premise description",
                    true,
                )?,
                watch,
            })
        })
        .collect::<Result<Vec<_>, FactorError>>()?;
    Ok(PremiseDecl { premises })
}

fn encode_gate(evidence: &GateEvidence, out: &mut Canonical) -> Result<(), FactorError> {
    validate_gate_evidence(evidence)?;
    out.string(&evidence.definition_doc);
    out.string(&evidence.inspection_report);
    out.string(&evidence.code_id);
    let mut data = evidence.dependency_data.clone();
    data.sort_by_key(|handle| handle.0);
    data.dedup_by_key(|handle| handle.0);
    out.len(data.len())?;
    for handle in data {
        out.u64(handle.0);
    }
    out.string(&evidence.version);
    out.string(&evidence.author);
    Ok(())
}

fn encode_frequency(frequency: Frequency, out: &mut Canonical) {
    out.u16(frequency_tag(frequency));
}

fn direction_tag(direction: FactorDirection) -> u16 {
    match direction {
        FactorDirection::Long => 1,
        FactorDirection::Reverse => 2,
    }
}

fn revision_reason_tag(reason: RevisionReason) -> u16 {
    match reason {
        RevisionReason::Initial => 1,
        RevisionReason::ImplementationChange => 2,
        RevisionReason::UpstreamDataChange => 3,
        RevisionReason::ParameterChange => 4,
        RevisionReason::MarketReparameterized => 5,
    }
}

fn value_type_tag(value: ValueType) -> u16 {
    match value {
        ValueType::Scalar => 1,
        ValueType::Vector => 2,
    }
}

fn canonical_text(value: String, field: &str, required: bool) -> Result<String, FactorError> {
    let trimmed = value.trim();
    if required && trimmed.is_empty() {
        return Err(contract_error(format!("{field} must be nonempty")));
    }
    if trimmed
        .chars()
        .any(|value| value == '\0' || value.is_control())
    {
        return Err(contract_error(format!("{field} contains a control scalar")));
    }
    Ok(trimmed.to_string())
}

fn validate_sha256_hex(value: &str, field: &str) -> Result<(), FactorError> {
    if value.len() != 64
        || !value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
    {
        return Err(contract_error(format!(
            "{field} must be canonical lowercase SHA-256 hex"
        )));
    }
    Ok(())
}

fn contract_error(detail: impl Into<String>) -> FactorError {
    FactorError::ContractViolation {
        detail: detail.into(),
    }
}

fn resource_error(detail: impl Into<String>) -> FactorError {
    FactorError::ResourceLimit {
        detail: detail.into(),
    }
}

fn hex_sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

struct Canonical(Vec<u8>);

impl Canonical {
    fn domain(domain: &[u8]) -> Self {
        Self(domain.to_vec())
    }

    fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    fn u16(&mut self, value: u16) {
        self.0.extend_from_slice(&value.to_be_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.0.extend_from_slice(&value.to_be_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_be_bytes());
    }

    fn boolean(&mut self, value: bool) {
        self.0.push(u8::from(value));
    }

    fn finite_f64(&mut self, value: f64) -> Result<(), FactorError> {
        if !value.is_finite() {
            return Err(contract_error("canonical required float must be finite"));
        }
        self.u64(value.to_bits());
        Ok(())
    }

    fn len(&mut self, value: usize) -> Result<(), FactorError> {
        self.u64(u64::try_from(value).map_err(|_| contract_error("canonical length overflow"))?);
        Ok(())
    }

    fn string(&mut self, value: &str) {
        self.u64(value.len() as u64);
        self.0.extend_from_slice(value.as_bytes());
    }

    fn option<T>(&mut self, value: Option<&T>, encode: impl FnOnce(&mut Self, &T)) {
        match value {
            Some(value) => {
                self.0.push(1);
                encode(self, value);
            }
            None => self.0.push(0),
        }
    }

    fn try_option<T>(
        &mut self,
        value: Option<&T>,
        encode: impl FnOnce(&mut Self, &T) -> Result<(), FactorError>,
    ) -> Result<(), FactorError> {
        match value {
            Some(value) => {
                self.0.push(1);
                encode(self, value)
            }
            None => {
                self.0.push(0);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CheckedFactorContract, CoverageDecl, FactorContract, FactorId, GateEvidence, MarketParams,
        MarketParamsDecl, PremiseDecl, parse_expression,
    };
    use alfars_core::ids::DatasetHandle;
    use alfars_data::{Archive, DatasetRegistry, Master, Pool, Store};

    fn evidence() -> GateEvidence {
        GateEvidence {
            definition_doc: "definition".to_string(),
            inspection_report: "inspection".to_string(),
            code_id: "code-sha".to_string(),
            dependency_data: vec![DatasetHandle::new(7)],
            version: "premise-v1".to_string(),
            author: "research".to_string(),
        }
    }

    fn explicit_selection(
        contract: &alfars_data::PoolContract,
    ) -> ResolvedExplicitUniverseSelection {
        let store = Store::new();
        let registry = DatasetRegistry::new();
        let archive = Arc::new(Archive::new(&store));
        let master = Master::new(&archive, &registry);
        Pool::new(archive, &master, &registry)
            .resolve_explicit_selection(contract)
            .unwrap()
    }

    fn contract(expression: &str, market_value: f64) -> (FactorContract, OperatorRegistry) {
        let operators = OperatorRegistry::platform();
        let expression = parse_expression(expression, &operators).expect("valid factor expression");
        let operator_refs = expression.operators();
        (
            FactorContract {
                id: FactorId::unassigned(),
                output_freq: expression.output_freq(),
                expression,
                market_params: MarketParamsDecl {
                    markets: vec![MarketParams {
                        market: "CN".to_string(),
                        params: vec![("lot_size".to_string(), market_value)],
                        version: "cn-equity-v1".to_string(),
                    }],
                },
                coverage: CoverageDecl {
                    covered_range: None,
                    min_coverage: 0.8,
                    expected_missing_ratio: 0.1,
                    changes_watch: true,
                },
                premise: PremiseDecl {
                    premises: Vec::new(),
                },
                dependencies: Vec::new(),
                cs_pipeline: None,
                operator_refs,
            },
            operators,
        )
    }

    fn release(
        contract: &FactorContract,
        operators: &OperatorRegistry,
        direction: FactorDirection,
        dependencies: Vec<FactorReleaseDependency>,
    ) -> FactorRelease {
        let definition = FactorDefinition::derive(contract, operators).expect("definition");
        FactorRelease::derive(
            &definition,
            contract,
            UniverseSelectionDecl::from_test_named_pit(
                "all_listed",
                ["st".to_string(), "suspended".to_string()],
            )
            .expect("universe"),
            direction,
            dependencies,
            evidence(),
            1,
            None,
            None,
        )
        .expect("release")
    }

    fn release_input() -> (FactorReleaseInput, OperatorRegistry) {
        let (contract, operators) = contract("1d:close", 100.0);
        let definition = FactorDefinition::derive(&contract, &operators).unwrap();
        let release = release(&contract, &operators, FactorDirection::Long, Vec::new());
        (
            FactorReleaseInput {
                contract,
                definition,
                release,
            },
            operators,
        )
    }

    fn legacy_release_input() -> (FactorReleaseInput, OperatorRegistry) {
        let (contract, operators) = contract("1d:close", 100.0);
        let definition =
            FactorDefinition::derive_with_codec(&contract, &operators, CodecVersion::V1).unwrap();
        let release = FactorRelease::derive_with_codec(
            &definition,
            &contract,
            UniverseSelectionDecl::from_test_named_pit(
                "all_listed",
                ["st".to_string(), "suspended".to_string()],
            )
            .unwrap(),
            FactorDirection::Long,
            Vec::new(),
            evidence(),
            1,
            None,
            None,
            CodecVersion::V1,
        )
        .unwrap();
        (
            FactorReleaseInput {
                contract,
                definition,
                release,
            },
            operators,
        )
    }

    #[test]
    fn factor_release_input_canonical_roundtrip() {
        let (input, operators) = release_input();
        input.validate(&operators).unwrap();
        let encoded = input.encode_canonical().unwrap();
        let decoded = FactorReleaseInput::decode_committed_canonical(&encoded, &operators).unwrap();
        assert_eq!(decoded.encode_canonical().unwrap(), encoded);
        assert_eq!(decoded.release.id, input.release.id);
        assert_eq!(decoded.definition.id, input.definition.id);
        assert_eq!(
            decoded.contract.expression.canonical(),
            input.contract.expression.canonical()
        );
    }

    #[test]
    fn expr_construction_versioned_replay() {
        let (raw, operators) = contract("ts_mean(1d:close, 5)", 100.0);
        let historical_definition_id = FactorDefinition::derive(&raw, &operators).unwrap().id;
        let historical_key = raw.expression.key();
        let historical_canonical = raw.expression.canonical();

        let checked_contract = CheckedFactorContract::check(raw, &operators).unwrap();
        let checked = CheckedFactorReleaseInput::derive(
            checked_contract,
            UniverseSelectionDecl::from_test_named_pit(
                "all_listed",
                ["st".to_string(), "suspended".to_string()],
            )
            .unwrap(),
            FactorDirection::Long,
            Vec::new(),
            evidence(),
            1,
            None,
            None,
            &operators,
        )
        .unwrap();
        assert_eq!(checked.definition().format_version, FORMAT_VERSION);
        assert_eq!(checked.release().format_version, FORMAT_VERSION);
        assert_eq!(
            checked.definition().construction_version.as_deref(),
            Some(CONSTRUCTION_VERSION)
        );
        assert_ne!(checked.definition().id, historical_definition_id);
        assert_eq!(checked.contract().expression().key(), &historical_key);
        assert_eq!(
            checked.contract().expression().canonical(),
            historical_canonical
        );
        assert!(
            checked
                .definition()
                .operator_closure
                .iter()
                .all(|entry| entry.construction_schema_version.is_some()
                    && entry.construction_fingerprint.is_some())
        );

        let bytes = checked.encode_canonical(&operators).unwrap();
        let restored = CheckedFactorReleaseInput::decode_canonical(&bytes, &operators).unwrap();
        assert_eq!(restored.encode_canonical(&operators).unwrap(), bytes);
        assert_eq!(restored.definition(), checked.definition());
        assert_eq!(restored.release(), checked.release());
        assert_eq!(
            restored.contract().expression().canonical(),
            checked.contract().expression().canonical()
        );
        assert_eq!(
            restored.contract().expression().key(),
            checked.contract().expression().key()
        );

        let (historical, historical_registry) = release_input();
        let historical_bytes = historical.encode_canonical().unwrap();
        let historical_restored =
            FactorReleaseInput::decode_committed_canonical(&historical_bytes, &historical_registry)
                .unwrap();
        assert_eq!(
            historical_restored.encode_canonical().unwrap(),
            historical_bytes
        );
        assert!(
            CheckedFactorReleaseInput::decode_canonical(&historical_bytes, &historical_registry,)
                .is_err()
        );

        let mut crossed: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        crossed["definition"]["construction_version"] =
            serde_json::Value::from("expr-construction-v0");
        assert!(
            CheckedFactorReleaseInput::decode_canonical(
                &serde_json::to_vec(&crossed).unwrap(),
                &operators,
            )
            .is_err()
        );
    }

    #[test]
    fn expr_canonical_v1_v2_wire_compatibility() {
        let (legacy, operators) = legacy_release_input();
        let legacy_bytes = legacy.encode_canonical().unwrap();
        assert_eq!(
            hex_sha256(&legacy_bytes),
            "3247800b206108968e3da9c19cc405aa321565ffea55bf5f8009032a2ea5fbb1"
        );
        let restored =
            FactorReleaseInput::decode_committed_canonical(&legacy_bytes, &operators).unwrap();
        assert_eq!(restored.encode_canonical().unwrap(), legacy_bytes);
        assert_eq!(restored.definition.id, legacy.definition.id);
        assert_eq!(restored.release.id, legacy.release.id);
        assert_eq!(restored.definition.format_version, LEGACY_FORMAT_VERSION);
        assert_eq!(
            restored.definition.canonicalization_version,
            LEGACY_CANONICALIZATION_VERSION
        );

        let (mut v2_contract, operators) = contract("1d:close", 100.0);
        v2_contract.expression =
            crate::parse_program("x = 1d:close; ts_cov(x, x, 5)", &operators).unwrap();
        v2_contract.output_freq = v2_contract.expression.output_freq();
        v2_contract.operator_refs = v2_contract.expression.operators();
        let definition = FactorDefinition::derive(&v2_contract, &operators).unwrap();
        let v2_release = release(&v2_contract, &operators, FactorDirection::Long, Vec::new());
        let input = FactorReleaseInput {
            contract: v2_contract,
            definition,
            release: v2_release,
        };
        let v2_bytes = input.encode_canonical().unwrap();
        let v2 = FactorReleaseInput::decode_committed_canonical(&v2_bytes, &operators).unwrap();
        let Expr::Let { binding, body, .. } = &v2.contract.expression else {
            panic!("expected restored Let expression");
        };
        let Expr::Call { args, .. } = body.as_ref() else {
            panic!("expected restored call body");
        };
        assert!(Arc::ptr_eq(binding, &args[0]));
        assert!(Arc::ptr_eq(binding, &args[1]));
        assert_eq!(v2.definition.format_version, REPLAY_FORMAT_VERSION);
        assert_eq!(v2.release.format_version, REPLAY_FORMAT_VERSION);
        assert_eq!(
            v2.definition.canonicalization_version,
            CANONICALIZATION_VERSION
        );

        let (mut distinct_contract, distinct_operators) = contract("1d:close", 100.0);
        distinct_contract.expression =
            crate::parse_program("x = 1d:close; 1d:close", &distinct_operators).unwrap();
        distinct_contract.output_freq = distinct_contract.expression.output_freq();
        distinct_contract.operator_refs = distinct_contract.expression.operators();
        let distinct_definition =
            FactorDefinition::derive(&distinct_contract, &distinct_operators).unwrap();
        let distinct_release = release(
            &distinct_contract,
            &distinct_operators,
            FactorDirection::Long,
            Vec::new(),
        );
        let distinct = FactorReleaseInput::decode_committed_canonical(
            &FactorReleaseInput {
                contract: distinct_contract,
                definition: distinct_definition,
                release: distinct_release,
            }
            .encode_canonical()
            .unwrap(),
            &distinct_operators,
        )
        .unwrap();
        let Expr::Let { binding, body, .. } = &distinct.contract.expression else {
            panic!("expected restored distinct Let expression");
        };
        assert!(!Arc::ptr_eq(binding, body));

        let (mut alias_contract, alias_operators) = contract("1d:close", 100.0);
        alias_contract.expression =
            crate::parse_program("x = 1d:close; y = x; y", &alias_operators).unwrap();
        assert_eq!(
            alias_contract.expression.canonical(),
            "let(%1,col(1d:close),let(%2,ref(%1),ref(%2)))"
        );
        alias_contract.output_freq = alias_contract.expression.output_freq();
        alias_contract.operator_refs = alias_contract.expression.operators();
        let alias_definition = FactorDefinition::derive(&alias_contract, &alias_operators).unwrap();
        let alias_release = release(
            &alias_contract,
            &alias_operators,
            FactorDirection::Long,
            Vec::new(),
        );
        let alias = FactorReleaseInput::decode_committed_canonical(
            &FactorReleaseInput {
                contract: alias_contract,
                definition: alias_definition,
                release: alias_release,
            }
            .encode_canonical()
            .unwrap(),
            &alias_operators,
        )
        .unwrap();
        let Expr::Let {
            binding: outer_binding,
            body: outer_body,
            ..
        } = &alias.contract.expression
        else {
            panic!("expected restored outer alias Let");
        };
        let Expr::Let {
            binding: inner_binding,
            body: inner_body,
            ..
        } = outer_body.as_ref()
        else {
            panic!("expected restored inner alias Let");
        };
        assert!(Arc::ptr_eq(outer_binding, inner_binding));
        assert!(Arc::ptr_eq(inner_binding, inner_body));

        let binding_nodes = super::super::ast::MAX_PROGRAM_NODES - 2;
        let reference_edges = super::super::ast::MAX_PROGRAM_EDGES - binding_nodes - 1;
        let mut near_binding = Arc::new(Expr::Column("1d:close".to_string()));
        for _ in 1..binding_nodes {
            near_binding = Arc::new(Expr::Unary {
                op: "abs".to_string(),
                expr: near_binding,
            });
        }
        let near_limit = Expr::Let {
            name: "near_limit".to_string(),
            binding: Arc::clone(&near_binding),
            body: Arc::new(Expr::Call {
                name: "fanout".to_string(),
                args: std::iter::repeat_with(|| Arc::clone(&near_binding))
                    .take(reference_edges)
                    .collect(),
            }),
        };
        let expected_stats = near_limit.admit().unwrap();
        assert_eq!(
            expected_stats.unique_nodes,
            super::super::ast::MAX_PROGRAM_NODES
        );
        assert_eq!(expected_stats.edges, super::super::ast::MAX_PROGRAM_EDGES);
        let expected_key = near_limit.key();
        let expected_canonical = near_limit.canonical();
        let near_events = expr_to_v2_events(&near_limit).unwrap();
        assert_eq!(near_events.len(), super::super::ast::MAX_PROGRAM_EDGES + 1);
        assert_eq!(
            near_events
                .iter()
                .filter(|event| matches!(event, ExprEventV2::BindingRef { slot: 1 }))
                .count(),
            reference_edges
        );
        let near_restored = expr_from_v2_events(near_events).unwrap();
        assert_eq!(near_restored.admit().unwrap(), expected_stats);
        assert_eq!(near_restored.key(), expected_key);
        assert_eq!(near_restored.canonical(), expected_canonical);
        let Expr::Let {
            binding: restored_binding,
            body: restored_body,
            ..
        } = &near_restored
        else {
            panic!("near-limit v2 DAG must restore a Let owner");
        };
        let Expr::Call {
            args: restored_args,
            ..
        } = restored_body.as_ref()
        else {
            panic!("near-limit v2 DAG must restore its fanout body");
        };
        assert_eq!(restored_args.len(), reference_edges);
        assert!(
            restored_args
                .iter()
                .all(|argument| Arc::ptr_eq(argument, restored_binding))
        );

        let mut crossed: serde_json::Value = serde_json::from_slice(&v2_bytes).unwrap();
        crossed["release"]["format_version"] = serde_json::Value::from(LEGACY_FORMAT_VERSION);
        assert!(
            FactorReleaseInput::decode_committed_canonical(
                &serde_json::to_vec(&crossed).unwrap(),
                &operators,
            )
            .is_err()
        );
    }

    #[test]
    fn expr_wire_resource_limits_fail_closed() {
        let (input, operators) = release_input();
        let encoded = input.encode_canonical().unwrap();
        assert!(ensure_envelope_limit(MAX_RELEASE_ENVELOPE_BYTES).is_ok());
        assert!(matches!(
            ensure_envelope_limit(MAX_RELEASE_ENVELOPE_BYTES + 1),
            Err(FactorError::ResourceLimit { .. })
        ));
        let mut oversized = encoded.clone();
        oversized.resize(MAX_RELEASE_ENVELOPE_BYTES + 1, b' ');
        assert!(FactorReleaseInput::decode_committed_canonical(&oversized, &operators).is_err());

        assert!(expr_from_v2_events(vec![ExprEventV2::BindingRef { slot: 0 }]).is_err());
        assert!(expr_from_v2_events(vec![ExprEventV2::BindingRef { slot: 1 }]).is_err());
        assert!(expr_from_v2_events(vec![ExprEventV2::BindingRef { slot: 99 }]).is_err());
        assert!(
            expr_from_v2_events(vec![ExprEventV2::Let {
                slot: 0,
                name: "x".to_string(),
            }])
            .is_err()
        );
        assert!(
            expr_from_v2_events(vec![
                ExprEventV2::Let {
                    slot: 1,
                    name: "self_ref".to_string(),
                },
                ExprEventV2::BindingRef { slot: 1 },
                ExprEventV2::Literal { tag: 4, bits: 0 },
            ])
            .is_err()
        );
        assert!(
            expr_from_v2_events(vec![
                ExprEventV2::Call {
                    name: "two".to_string(),
                    argc: 2,
                },
                ExprEventV2::Let {
                    slot: 1,
                    name: "x".to_string(),
                },
                ExprEventV2::Literal { tag: 4, bits: 0 },
                ExprEventV2::BindingRef { slot: 1 },
                ExprEventV2::BindingRef { slot: 1 },
            ])
            .is_err()
        );
        assert!(
            expr_from_v2_events(vec![
                ExprEventV2::Call {
                    name: "two".to_string(),
                    argc: 2,
                },
                ExprEventV2::Let {
                    slot: 1,
                    name: "x".to_string(),
                },
                ExprEventV2::Literal { tag: 4, bits: 0 },
                ExprEventV2::BindingRef { slot: 1 },
                ExprEventV2::Let {
                    slot: 1,
                    name: "duplicate".to_string(),
                },
            ])
            .is_err()
        );
        assert!(
            expr_from_v2_events(vec![
                ExprEventV2::Literal { tag: 4, bits: 0 },
                ExprEventV2::Literal { tag: 4, bits: 0 },
            ])
            .is_err()
        );
        assert!(
            expr_from_v2_events(vec![ExprEventV2::Unary {
                op: "not".to_string(),
            }])
            .is_err()
        );

        let flat = |children: usize| {
            let mut events = vec![ExprEventV2::Call {
                name: "identity".to_string(),
                argc: u32::try_from(children).unwrap(),
            }];
            events.extend((0..children).map(|_| ExprEventV2::Literal { tag: 4, bits: 0 }));
            events
        };
        let near_node_tape = flat(super::super::ast::MAX_PROGRAM_NODES - 1);
        let near_node_expression = expr_from_v2_events(near_node_tape.clone()).unwrap();
        assert_eq!(
            serde_json::to_vec(&expr_to_v2_events(&near_node_expression).unwrap()).unwrap(),
            serde_json::to_vec(&near_node_tape).unwrap()
        );
        assert!(expr_from_v2_events(flat(super::super::ast::MAX_PROGRAM_NODES)).is_err());

        let deep = |depth: usize| {
            let mut events = (1..depth)
                .map(|_| ExprEventV2::Unary {
                    op: "not".to_string(),
                })
                .collect::<Vec<_>>();
            events.push(ExprEventV2::Literal { tag: 1, bits: 1 });
            events
        };
        let deep_expression =
            expr_from_v2_events(deep(super::super::ast::MAX_PROGRAM_DEPTH)).unwrap();
        let deep_v1 = expr_to_v1_bytes(&deep_expression).unwrap();
        let deep_v1_restored = expr_from_v1_bytes(&deep_v1).unwrap();
        assert_eq!(expr_to_v1_bytes(&deep_v1_restored).unwrap(), deep_v1);
        assert!(expr_from_v2_events(deep(super::super::ast::MAX_PROGRAM_DEPTH + 1)).is_err());

        let fanout = |references: usize| {
            let mut events = vec![
                ExprEventV2::Let {
                    slot: 1,
                    name: "x".to_string(),
                },
                ExprEventV2::Column("1d:close".to_string()),
                ExprEventV2::Call {
                    name: "fanout".to_string(),
                    argc: u32::try_from(references).unwrap(),
                },
            ];
            events.extend((0..references).map(|_| ExprEventV2::BindingRef { slot: 1 }));
            events
        };
        assert!(expr_from_v2_events(fanout(super::super::ast::MAX_PROGRAM_EDGES - 2)).is_ok());
        assert!(expr_from_v2_events(fanout(super::super::ast::MAX_PROGRAM_EDGES - 1)).is_err());
    }

    #[test]
    fn expr_factor_wire_has_no_recursive_runtime_carrier() {
        let source = include_str!("factor_warehouse.rs");
        let retired_wire = ["enum ", "Expr", "Wire"].concat();
        let recursive_event = ["Box<", "ExprEventV2", ">"].concat();
        assert!(!source.contains(&retired_wire));
        assert!(!source.contains(&recursive_event));
        assert!(source.contains("enum ExprEventV2"));
    }

    #[test]
    fn all_missing_fingerprint_tags_append_only() {
        assert_eq!(
            [
                AllMissing::NaN as u8,
                AllMissing::Reject as u8,
                AllMissing::Zero as u8,
                AllMissing::One as u8,
            ],
            [0, 1, 2, 3]
        );

        let operators = OperatorRegistry::platform();
        let base = operators.resolve("abs").unwrap().clone();
        let fingerprints = [
            AllMissing::NaN,
            AllMissing::Reject,
            AllMissing::Zero,
            AllMissing::One,
        ]
        .map(|all_missing| {
            let mut contract = base.clone();
            contract.version = OperatorVersion(1);
            // Reconstruct the historical contract pinned below. The later
            // ts_abs alias belongs to the current operator-roster fingerprint,
            // not this append-only AllMissing encoding regression.
            contract.aliases.clear();
            contract.boundary.all_missing = all_missing;
            operator_contract_fingerprint(&contract).unwrap()
        });
        assert_eq!(
            fingerprints.each_ref().map(String::as_str),
            [
                "833729a0ab4d6c77aff4b9ee17dde3590b7c2756053ed0509cba4c717357bb55",
                "1ec44e66114801db8f76a4d8c36e88ae7827d88eb45cd16f842fcfceba8eba55",
                "6cdea4e26ab6e8db25efa57b4c2fe9bc41545d4aee84f0c1590bfc6fb56efa05",
                "9f36b1db97d442f3cf4f34890b74b297493029a6ba0b6afe9d61ce3e93a7a938",
            ]
        );
        assert_eq!(fingerprints.iter().collect::<BTreeSet<_>>().len(), 4);

        let affected = [
            ("gt", AllMissing::Zero),
            ("ge", AllMissing::Zero),
            ("lt", AllMissing::Zero),
            ("le", AllMissing::Zero),
            ("eq", AllMissing::Zero),
            ("not", AllMissing::Zero),
            ("ts_count", AllMissing::Zero),
            ("vec_count", AllMissing::Zero),
            ("ne", AllMissing::One),
            ("and", AllMissing::One),
            ("or", AllMissing::One),
        ];
        for (name, all_missing) in affected {
            let current = operators.resolve(name).unwrap();
            assert_eq!(current.version, OperatorVersion(2), "{name}");
            assert_eq!(current.boundary.all_missing, all_missing, "{name}");
            let mut historical = current.clone();
            historical.version = OperatorVersion(1);
            historical.boundary.all_missing = AllMissing::NaN;
            assert_ne!(
                operator_contract_fingerprint(current).unwrap(),
                operator_contract_fingerprint(&historical).unwrap(),
                "{name} v2 fingerprint must not alias its historical v1 metadata"
            );
        }

        for (source, name) in [("gt(1d:close, 0)", "gt"), ("ne(1d:close, 0)", "ne")] {
            let (contract, _) = contract(source, 100.0);
            let mut historical_operators = OperatorRegistry::empty_for_tests();
            let mut historical_contract = operators.resolve(name).unwrap().clone();
            historical_contract.version = OperatorVersion(1);
            historical_contract.boundary.all_missing = AllMissing::NaN;
            historical_operators.register(historical_contract).unwrap();

            let definition = FactorDefinition::derive_with_codec(
                &contract,
                &historical_operators,
                CodecVersion::V2,
            )
            .unwrap();
            let release = FactorRelease::derive_with_codec(
                &definition,
                &contract,
                UniverseSelectionDecl::from_test_named_pit(
                    "all_listed",
                    ["st".to_string(), "suspended".to_string()],
                )
                .unwrap(),
                FactorDirection::Long,
                Vec::new(),
                evidence(),
                1,
                None,
                None,
                CodecVersion::V2,
            )
            .unwrap();
            let historical_payload = FactorReleaseInput {
                contract,
                definition,
                release,
            }
            .encode_canonical()
            .unwrap();
            assert!(matches!(
                FactorReleaseInput::decode_committed_canonical(&historical_payload, &operators,),
                Err(FactorError::ContractViolation { .. })
            ));
        }
    }

    #[test]
    fn lag_boundary_fingerprint_version_isolation() {
        let operators = OperatorRegistry::platform();
        for (source, name) in [
            ("ts_delta(1d:close, 2)", "ts_delta"),
            ("ts_delay(1d:close, 2)", "ts_delay"),
        ] {
            let current = operators.resolve(name).unwrap();
            assert_eq!(current.version, OperatorVersion(2), "{name}");
            assert_eq!(current.boundary.window_fill, WindowFill::NaN, "{name}");
            let mut historical = current.clone();
            historical.version = OperatorVersion(1);
            historical.boundary.window_fill = WindowFill::Partial { min_periods: 1 };
            assert_ne!(
                operator_contract_fingerprint(current).unwrap(),
                operator_contract_fingerprint(&historical).unwrap(),
                "{name} v2 must not alias its historical v1 descriptor"
            );

            let (contract, _) = contract(source, 100.0);
            let current_definition =
                FactorDefinition::derive_with_codec(&contract, &operators, CodecVersion::V3)
                    .unwrap();
            let mut historical_operators = OperatorRegistry::empty_for_tests();
            historical_operators.register(historical).unwrap();
            let historical_definition = FactorDefinition::derive_with_codec(
                &contract,
                &historical_operators,
                CodecVersion::V3,
            )
            .unwrap();
            assert_ne!(current_definition.id, historical_definition.id, "{name}");

            let historical_release = FactorRelease::derive_with_codec(
                &historical_definition,
                &contract,
                UniverseSelectionDecl::from_test_named_pit(
                    "all_listed",
                    ["st".to_string(), "suspended".to_string()],
                )
                .unwrap(),
                FactorDirection::Long,
                Vec::new(),
                evidence(),
                1,
                None,
                None,
                CodecVersion::V3,
            )
            .unwrap();
            let payload = FactorReleaseInput {
                contract,
                definition: historical_definition,
                release: historical_release,
            }
            .encode_canonical()
            .unwrap();
            assert!(matches!(
                FactorReleaseInput::decode_committed_canonical(&payload, &operators),
                Err(FactorError::ContractViolation { .. })
            ));
        }
    }

    #[test]
    fn factor_release_input_unknown_format_and_trailing_bytes_rejected() {
        let (input, operators) = release_input();
        let encoded = input.encode_canonical().unwrap();
        let mut value: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
        value["format_version"] = serde_json::Value::from(3);
        assert!(
            FactorReleaseInput::decode_committed_canonical(
                &serde_json::to_vec(&value).unwrap(),
                &operators,
            )
            .is_err()
        );
        let mut trailing = encoded;
        trailing.push(b' ');
        assert!(FactorReleaseInput::decode_committed_canonical(&trailing, &operators).is_err());
    }

    #[test]
    fn factor_release_input_universe_direction_dependency_tamper_rejected() {
        let (input, operators) = release_input();
        let encoded = input.encode_canonical().unwrap();
        let mut value: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
        value["release"]["direction"] = serde_json::Value::from(2);
        assert!(
            FactorReleaseInput::decode_committed_canonical(
                &serde_json::to_vec(&value).unwrap(),
                &operators,
            )
            .is_err()
        );

        let mut value: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
        value["release"]["universe"]["resolved_base"] = serde_json::Value::from("another_universe");
        assert!(
            FactorReleaseInput::decode_committed_canonical(
                &serde_json::to_vec(&value).unwrap(),
                &operators,
            )
            .is_err()
        );
    }

    #[test]
    fn factor_warehouse_definition_id_canonical_and_operator_closed() {
        let (left, operators) = contract("1d:close + 1d:volume", 100.0);
        let (right, _) = contract("1d:close+1d:volume", 200.0);
        let a = FactorDefinition::derive(&left, &operators).unwrap();
        let b = FactorDefinition::derive(&right, &operators).unwrap();
        assert_eq!(a.id, b.id, "market parameters do not enter definition id");
        assert_eq!(a.canonical_expression, b.canonical_expression);
        assert!(!a.operator_closure.is_empty());
        assert!(
            a.operator_closure
                .windows(2)
                .all(|pair| pair[0].operator_id.0 < pair[1].operator_id.0)
        );
        a.validate(&left, &operators).unwrap();
    }

    #[test]
    fn factor_warehouse_release_id_market_direction_dependency_closed() {
        let (base, operators) = contract("1d:close", 100.0);
        let long = release(&base, &operators, FactorDirection::Long, Vec::new());
        let definition = FactorDefinition::derive(&base, &operators).unwrap();
        long.validate(&definition, &base).unwrap();
        let reverse = release(&base, &operators, FactorDirection::Reverse, Vec::new());
        assert_ne!(long.evaluation_id, reverse.evaluation_id);
        assert_ne!(long.id, reverse.id);

        let dependency = FactorReleaseDependency {
            role: FactorDependencyRole::InputFactor,
            release_id: FactorReleaseId::parse("a".repeat(64)).unwrap(),
        };
        let with_dependency = release(&base, &operators, FactorDirection::Long, vec![dependency]);
        assert_ne!(long.evaluation_id, with_dependency.evaluation_id);

        let (other_market, _) = contract("1d:close", 200.0);
        let market_release = release(&other_market, &operators, FactorDirection::Long, Vec::new());
        assert_ne!(long.evaluation_id, market_release.evaluation_id);
    }

    #[test]
    fn factor_warehouse_universe_named_pit_owner_resolved() {
        let left = UniverseSelectionDecl::from_test_named_pit(
            "all_listed",
            ["suspended".to_string(), "st".to_string(), "st".to_string()],
        )
        .unwrap();
        let right = UniverseSelectionDecl::from_test_named_pit(
            " all_listed ",
            ["st".to_string(), "suspended".to_string()],
        )
        .unwrap();
        assert_eq!(left, right);
        assert!(UniverseSelectionDecl::from_test_named_pit(" ", Vec::<String>::new()).is_err());
    }

    #[test]
    fn factor_warehouse_universe_explicit_contract_owner_resolved() {
        let first = alfars_data::PoolContract {
            base: alfars_data::PoolBase::Explicit(vec![
                alfars_core::ids::InstrumentId::new(2),
                alfars_core::ids::InstrumentId::new(1),
                alfars_core::ids::InstrumentId::new(1),
            ]),
            include_delisted: false,
            permission_floor: alfars_data::Permission::Full,
            mask_fingerprint: None,
        };
        let reordered = alfars_data::PoolContract {
            base: alfars_data::PoolBase::Explicit(vec![
                alfars_core::ids::InstrumentId::new(1),
                alfars_core::ids::InstrumentId::new(2),
            ]),
            ..first.clone()
        };
        let left =
            UniverseSelectionDecl::from_explicit_selection(&explicit_selection(&first)).unwrap();
        let right = UniverseSelectionDecl::from_explicit_selection(&explicit_selection(&reordered))
            .unwrap();
        assert_eq!(left, right);
        assert_eq!(left.explicit_contract_fingerprint().unwrap().len(), 64);

        let changed = alfars_data::PoolContract {
            include_delisted: true,
            ..first
        };
        assert_ne!(
            UniverseSelectionDecl::from_explicit_selection(&explicit_selection(&changed)).unwrap(),
            right
        );
    }

    #[test]
    fn factor_warehouse_scope_construction_requires_data_owner() {
        let contract = alfars_data::PoolContract {
            base: alfars_data::PoolBase::Explicit(vec![alfars_core::ids::InstrumentId::new(1)]),
            include_delisted: false,
            permission_floor: alfars_data::Permission::Full,
            mask_fingerprint: None,
        };
        let capability = explicit_selection(&contract);
        let declaration = UniverseSelectionDecl::from_explicit_selection(&capability).unwrap();
        assert_eq!(
            declaration.explicit_contract_fingerprint(),
            Some(capability.contract_fingerprint())
        );
    }

    #[test]
    fn factor_warehouse_explicit_scope_requires_data_capability() {
        factor_warehouse_scope_construction_requires_data_owner();
    }

    #[test]
    fn factor_warehouse_uncommitted_universe_wire_decode_unavailable() {
        // Construction from a persisted wire is module-private; the public
        // surface accepts only Data-owned capabilities.
        let contract = alfars_data::PoolContract {
            base: alfars_data::PoolBase::Explicit(vec![alfars_core::ids::InstrumentId::new(1)]),
            include_delisted: false,
            permission_floor: alfars_data::Permission::Full,
            mask_fingerprint: None,
        };
        let declaration =
            UniverseSelectionDecl::from_explicit_selection(&explicit_selection(&contract)).unwrap();
        assert_eq!(universe_to_wire(&declaration).kind, 2);
    }

    #[test]
    fn factor_warehouse_superseding_release_revision_chain_exact() {
        let initial = FactorVersion::new(1, RevisionReason::Initial);
        let second = FactorVersion {
            seq: 2,
            reason: RevisionReason::ImplementationChange,
            supersedes: Some(Box::new(initial.clone())),
        };
        let chain = FactorRevisionChain::from_version(&second).unwrap();
        assert_eq!(chain.entries.len(), 2);
        assert_eq!(chain.entries[0].sequence, 1);
        let broken = FactorVersion {
            seq: 3,
            reason: RevisionReason::ImplementationChange,
            supersedes: Some(Box::new(initial)),
        };
        assert!(FactorRevisionChain::from_version(&broken).is_err());
    }

    #[test]
    fn factor_warehouse_release_codec_canonical_gate_and_premise_sets() {
        let (mut left_contract, operators) = contract("1d:close", 100.0);
        left_contract.premise = PremiseDecl {
            premises: vec![super::super::registry::Premise {
                kind: " economic ".into(),
                description: " stable relation ".into(),
                watch: vec!["b".into(), "a".into(), "a".into()],
            }],
        };
        let mut right_contract = left_contract.clone();
        right_contract.premise.premises[0].watch = vec!["a".into(), "b".into()];
        let definition = FactorDefinition::derive(&left_contract, &operators).unwrap();
        let universe =
            UniverseSelectionDecl::from_test_named_pit("top4000", Vec::<String>::new()).unwrap();
        let mut left_evidence = evidence();
        left_evidence.definition_doc = " definition ".into();
        left_evidence.dependency_data = vec![
            DatasetHandle::new(9),
            DatasetHandle::new(7),
            DatasetHandle::new(9),
        ];
        let mut right_evidence = evidence();
        right_evidence.dependency_data = vec![DatasetHandle::new(7), DatasetHandle::new(9)];
        let left = FactorRelease::derive(
            &definition,
            &left_contract,
            universe.clone(),
            FactorDirection::Long,
            Vec::new(),
            left_evidence,
            1,
            None,
            None,
        )
        .unwrap();
        let right = FactorRelease::derive(
            &definition,
            &right_contract,
            universe,
            FactorDirection::Long,
            Vec::new(),
            right_evidence,
            1,
            None,
            None,
        )
        .unwrap();
        assert_eq!(left.id, right.id);
        assert_eq!(left.premise, right.premise);
        assert_eq!(left.evidence, right.evidence);
        let left_input = FactorReleaseInput {
            contract: left_contract,
            definition: definition.clone(),
            release: left,
        };
        let right_input = FactorReleaseInput {
            contract: right_contract,
            definition,
            release: right,
        };
        assert_eq!(
            left_input.encode_canonical().unwrap(),
            right_input.encode_canonical().unwrap()
        );
    }

    #[test]
    fn factor_warehouse_dependency_change_closure_stable_ids() {
        let (base, operators) = contract("1d:close", 100.0);
        let a = FactorReleaseDependency {
            role: FactorDependencyRole::InputFactor,
            release_id: FactorReleaseId::parse("a".repeat(64)).unwrap(),
        };
        let b = FactorReleaseDependency {
            role: FactorDependencyRole::BaseFactor,
            release_id: FactorReleaseId::parse("b".repeat(64)).unwrap(),
        };
        let left = release(
            &base,
            &operators,
            FactorDirection::Long,
            vec![a.clone(), b.clone()],
        );
        let reordered = release(&base, &operators, FactorDirection::Long, vec![b.clone(), a]);
        assert_eq!(left.evaluation_id, reordered.evaluation_id);
        let role_changed = release(
            &base,
            &operators,
            FactorDirection::Long,
            vec![
                FactorReleaseDependency {
                    role: FactorDependencyRole::BaseFactor,
                    release_id: FactorReleaseId::parse("a".repeat(64)).unwrap(),
                },
                b,
            ],
        );
        assert_ne!(left.evaluation_id, role_changed.evaluation_id);
    }

    #[test]
    fn factor_warehouse_candidate_alias_identity_excludes_presentation_metadata() {
        let release = FactorReleaseId::parse("c".repeat(64)).unwrap();
        let a = FactorCandidate::derive(
            release.clone(),
            "alpha",
            ["value".to_string(), "quality".to_string()],
        )
        .unwrap();
        let reordered = FactorCandidate::derive(
            release.clone(),
            " alpha ",
            [
                "quality".to_string(),
                "value".to_string(),
                "value".to_string(),
            ],
        )
        .unwrap();
        let alias =
            FactorCandidate::derive(release, "alpha-renamed", Vec::<String>::new()).unwrap();
        assert_eq!(a.id, reordered.id);
        assert_ne!(a.id, alias.id);
        assert_eq!(a.release_id, alias.release_id);
        a.validate().unwrap();
    }

    #[test]
    fn frequency_tags_preserve_legacy_and_support_h8() {
        let cases = [
            (Frequency::M1, 1_u16),
            (Frequency::M5, 2_u16),
            (Frequency::M15, 3_u16),
            (Frequency::M30, 4_u16),
            (Frequency::H1, 5_u16),
            (Frequency::D1, 6_u16),
            (Frequency::W1, 7_u16),
            (Frequency::MN1, 8_u16),
            (Frequency::Q1, 9_u16),
            (Frequency::H8, 10_u16),
        ];
        for (freq, expected_tag) in cases {
            assert_eq!(frequency_tag(freq), expected_tag);
            assert_eq!(frequency_from_tag(expected_tag), Ok(freq));
            let mut canonical = Canonical::new();
            encode_frequency(freq, &mut canonical);
            assert_eq!(canonical.as_bytes(), &expected_tag.to_be_bytes());
        }
        assert!(frequency_from_tag(0).is_err());
        assert!(frequency_from_tag(11).is_err());
    }
}
