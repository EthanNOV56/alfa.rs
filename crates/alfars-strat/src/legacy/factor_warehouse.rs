//! Policy-quarantined CR-082 owner carriers and compatibility adapters for multi-factor synthesis.
//!
//! Zero L1 dependencies (`alfars-data`, `alfars-persistence`), zero direct `sha2`, and mandatory
//! delegation to core `alfars-strat` compute primitives (`lgbm::booster`, `alfars-expr`).

use std::collections::BTreeSet;
use std::io::Write;

use alfars_contracts::alpha::signal::{SignalArtifactRef, SignalMapping, SignalValues};
use alfars_contracts::domain_ids::audit::{ApprovalId, DecisionEventId};
use alfars_contracts::domain_ids::expr::{
    FactorEvaluationId, FactorId, FactorReleaseId, FactorResearchScopeId,
};
use alfars_contracts::domain_ids::strat_risk::SamplingSemantics;
use alfars_contracts::domain_ids::warehouse::{
    FactorValueContentId, FactorValueId, PerformanceSnapshotId,
};
use alfars_contracts::market::missing::MissingReason;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::{InstrumentId, Sha256Hex};
use alfars_core::time::{DateRange, Timestamp, TradingDate};
use alfars_expr::kernels::cs::{CsStandardizeMode, standardize_row_in_place};
use serde::{Deserialize, Serialize};

use crate::error::{StratError, StratStage};
use crate::lgbm::booster::{fit_native_lightgbm, predict_booster_bytes};
use crate::lgbm::params::LgbmTrainingDecl;
use crate::preprocess::FactorPanelView;
use crate::schedule::DateWalkForwardChunk;

pub const STRAT_FORMAT_VERSION: u16 = 1;
pub const NATIVE_LGBM_MODEL_ID: &str = "lightgbm-native-c-api";
const STRAT_LOGICAL_STRUCTURAL_BYTES: usize = 64 * 1024;
const STRAT_REFERENCE_FACTOR_CELL_BYTES: usize = 96;
const STRAT_REFERENCE_LABEL_CELL_BASE_BYTES: usize = 128;
const STRAT_REFERENCE_LABEL_RELEASE_BYTES: usize = 16;
const LIGHTGBM_TREE_WORKSPACE_BYTES_PER_LEAF_ITERATION: usize = 256;

fn hash<T: Serialize>(domain: &[u8], value: &T) -> Result<String, StratError> {
    let bytes = serde_json::to_vec(value).map_err(|error| StratError::Internal {
        detail: format!("Strat canonical encoding failed: {error}"),
    })?;
    let mut sink = Sha256Sink::new();
    sink.write_all(domain)
        .map_err(|error| StratError::Internal {
            detail: format!("Strat hash write failed: {error}"),
        })?;
    sink.write_all(&(bytes.len() as u64).to_be_bytes())
        .map_err(|error| StratError::Internal {
            detail: format!("Strat hash write failed: {error}"),
        })?;
    sink.write_all(&bytes)
        .map_err(|error| StratError::Internal {
            detail: format!("Strat hash write failed: {error}"),
        })?;
    let (_, digest) = sink.finish();
    Ok(Sha256Hex::<()>::from_bytes(digest).into_inner())
}

fn validate_hash(value: &str, label: &str) -> Result<(), StratError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(StratError::OwnerMismatch {
            detail: format!("{label} must be lowercase SHA-256"),
        });
    }
    Ok(())
}

fn checked_mul(left: usize, right: usize, stage: StratStage) -> Result<usize, StratError> {
    left.checked_mul(right).ok_or(StratError::ResourceLimit {
        requested: u64::MAX,
        limit: u64::MAX - 1,
        stage,
    })
}

fn selected_date_rows(dates: &[TradingDate], window: DateRange) -> Vec<usize> {
    dates
        .iter()
        .enumerate()
        .filter_map(|(row, day)| {
            (*day >= TradingDate::from(window.start()) && *day <= TradingDate::from(window.end()))
                .then_some(row)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Declarative contract, method, model identity, and weight/version DTOs
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MissingAction {
    Carry,
    Flat,
    Error,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MissingHandling {
    pub on_not_tradable: MissingAction,
    pub on_missing: MissingAction,
    pub on_zero: MissingAction,
}

impl MissingHandling {
    pub fn new(
        on_not_tradable: MissingAction,
        on_missing: MissingAction,
        on_zero: MissingAction,
    ) -> Self {
        Self {
            on_not_tradable,
            on_missing,
            on_zero,
        }
    }
}

/// Frozen model identity (version-agnostic).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelId(pub String);

impl ModelId {
    pub fn new(id: &str) -> Self {
        Self(id.to_string())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

pub fn native_lightgbm_model_id() -> ModelId {
    ModelId::new(NATIVE_LGBM_MODEL_ID)
}

/// Two-track synthesis declaration: closed builtin set | open model reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SynthesisMethod {
    Builtin(BuiltinMethod),
    Model(ModelId),
}

/// Closed builtin synthesis method set (4 active variants, ADR-011 / CR-082).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuiltinMethod {
    EqualWeight,
    RankAverage,
    ICWeighted {
        #[serde(default)]
        lookback_days: Option<usize>,
    },
    InverseVolatility {
        lookback_days: usize,
        min_observations: usize,
        volatility_floor: f64,
    },
}

#[derive(Serialize)]
struct FingerprintView<'a> {
    name: &'a str,
    version: u32,
    synthesis: &'a SynthesisMethod,
    mapping: &'a SignalMapping,
    sampling: &'a SamplingSemantics,
    missing: &'a MissingHandling,
}

/// Pure-function legacy declaration carrier; frozen at registration (B45).
#[derive(Debug, Clone, PartialEq)]
pub struct LegacyStratContract {
    name: String,
    version: u32,
    synthesis: SynthesisMethod,
    mapping: SignalMapping,
    sampling: SamplingSemantics,
    missing: MissingHandling,
    frozen_at: Timestamp,
}

impl LegacyStratContract {
    pub fn new(
        synthesis: SynthesisMethod,
        mapping: SignalMapping,
        sampling: SamplingSemantics,
        missing: MissingHandling,
        name: &str,
    ) -> Self {
        Self {
            name: name.to_string(),
            version: 0,
            synthesis,
            mapping,
            sampling,
            missing,
            frozen_at: Timestamp::from_micros(0),
        }
    }

    pub fn fingerprint(&self) -> String {
        serde_json::to_string(&FingerprintView {
            name: &self.name,
            version: self.version,
            synthesis: &self.synthesis,
            mapping: &self.mapping,
            sampling: &self.sampling,
            missing: &self.missing,
        })
        .unwrap_or_default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SynthesisParamVersionId(pub String);

impl SynthesisParamVersionId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdjustmentTrigger {
    Scheduled,
    Event,
    Manual,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightAdjustmentRecord {
    pub trigger: AdjustmentTrigger,
    pub basis: String,
    pub approval: ApprovalId,
    pub applied_at: Timestamp,
    pub supersedes: Option<SynthesisParamVersionId>,
}

impl WeightAdjustmentRecord {
    pub fn new(
        trigger: AdjustmentTrigger,
        basis: &str,
        approval: &ApprovalId,
        applied_at: Timestamp,
        supersedes: Option<SynthesisParamVersionId>,
    ) -> Self {
        Self {
            trigger,
            basis: basis.to_string(),
            approval: approval.clone(),
            applied_at,
            supersedes,
        }
    }
}

/// Extra fitted parameters retained for wire-format compatibility of `WeightVersion`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BuiltinPayload {
    StateAware {
        centroids: Vec<Vec<f64>>,
        state_ic: Vec<Vec<f64>>,
    },
}

fn version_fingerprint(
    id: &SynthesisParamVersionId,
    weights: &[(FactorId, f64)],
    record: &SynthesisVersionGovernance,
    payload: &Option<BuiltinPayload>,
) -> String {
    serde_json::to_string(&(id, weights, record, payload)).unwrap_or_default()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightVersion {
    pub id: SynthesisParamVersionId,
    pub weights: Vec<(FactorId, f64)>,
    pub fingerprint: String,
    pub record: SynthesisVersionGovernance,
    pub builtin_payload: Option<BuiltinPayload>,
}

impl WeightVersion {
    pub fn new(
        id: SynthesisParamVersionId,
        weights: Vec<(FactorId, f64)>,
        record: WeightAdjustmentRecord,
    ) -> Self {
        let record = SynthesisVersionGovernance::Adjustment(record);
        let fingerprint = version_fingerprint(&id, &weights, &record, &None);
        Self {
            id,
            weights,
            fingerprint,
            record,
            builtin_payload: None,
        }
    }

    fn new_owner_synthesis(
        id: SynthesisParamVersionId,
        weights: Vec<(FactorId, f64)>,
        governance: StratOwnerSynthesisRecord,
    ) -> Result<Self, StratError> {
        governance.validate()?;
        if weights.len() < 2 || weights.iter().any(|(_, value)| !value.is_finite()) {
            return Err(StratError::OwnerMismatch {
                detail: "owner synthesis weights must be finite and contain every factor".into(),
            });
        }
        let record = SynthesisVersionGovernance::OwnerSynthesis(governance);
        let fingerprint = version_fingerprint(&id, &weights, &record, &None);
        Ok(Self {
            id,
            weights,
            fingerprint,
            record,
            builtin_payload: None,
        })
    }
}

/// Opaque hyperparameter container (canonical JSON payload).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelHyperparams(pub serde_json::Value);

impl Default for ModelHyperparams {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelHyperparams {
    pub fn new() -> Self {
        Self(serde_json::json!({}))
    }

    pub fn insert(&mut self, key: &str, value: serde_json::Value) {
        if let Some(map) = self.0.as_object_mut() {
            map.insert(key.to_string(), value);
        }
    }

    pub fn get(&self, key: &str) -> Option<&serde_json::Value> {
        self.0.get(key)
    }
}

/// Opaque fitted-parameter container (canonical JSON payload).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelParams(pub serde_json::Value);

impl Default for ModelParams {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelParams {
    pub fn new() -> Self {
        Self(serde_json::json!({}))
    }

    pub fn insert(&mut self, key: &str, value: serde_json::Value) {
        if let Some(map) = self.0.as_object_mut() {
            map.insert(key.to_string(), value);
        }
    }

    pub fn get(&self, key: &str) -> Option<&serde_json::Value> {
        self.0.get(key)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSnapshot {
    pub code_commit: String,
    pub data_window: DateRange,
    pub hyperparams: ModelHyperparams,
    pub seed: u64,
    pub framework_version: String,
    pub params: ModelParams,
}

impl ModelSnapshot {
    pub fn new(
        code_commit: &str,
        data_window: DateRange,
        hyperparams: ModelHyperparams,
        seed: u64,
        framework_version: &str,
        params: ModelParams,
    ) -> Self {
        Self {
            code_commit: code_commit.to_string(),
            data_window,
            hyperparams,
            seed,
            framework_version: framework_version.to_string(),
            params,
        }
    }

    /// B4 fingerprint: canonical JSON over all six fields.
    pub fn fingerprint(&self) -> String {
        serde_json::to_string(&(
            &self.code_commit,
            &self.data_window,
            &self.hyperparams,
            self.seed,
            &self.framework_version,
            &self.params,
        ))
        .unwrap_or_default()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelVersion {
    pub id: SynthesisParamVersionId,
    pub model: ModelId,
    pub snapshot: ModelSnapshot,
    pub record: SynthesisVersionGovernance,
}

impl ModelVersion {
    pub fn from_native_artifact(
        model: ModelId,
        snapshot: ModelSnapshot,
        governance: StratOwnerSynthesisRecord,
    ) -> Result<Self, StratError> {
        governance.validate()?;
        let id =
            SynthesisParamVersionId::new(format!("{}#{}", model.as_str(), snapshot.fingerprint()));
        Ok(Self {
            id,
            model,
            snapshot,
            record: SynthesisVersionGovernance::OwnerSynthesis(governance),
        })
    }
}

// ---------------------------------------------------------------------------
// CR-082 request, snapshot, label, resource plan, artifact & record carriers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratBenchmarkDecl {
    pub inverse_volatility_lookback_days: usize,
    pub inverse_volatility_min_observations: usize,
    pub inverse_volatility_floor: f64,
    pub minimum_pairs_per_date: usize,
}

impl StratBenchmarkDecl {
    pub fn validate(&self) -> Result<(), StratError> {
        if self.inverse_volatility_lookback_days < self.inverse_volatility_min_observations
            || self.inverse_volatility_min_observations < 2
            || !self.inverse_volatility_floor.is_finite()
            || self.inverse_volatility_floor <= 0.0
            || self.minimum_pairs_per_date < 2
        {
            return Err(StratError::InvalidRequest {
                detail: "benchmark declaration is outside the closed CR-082 bounds".into(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratRunRequest {
    pub release_ids: Vec<FactorReleaseId>,
    pub method: SynthesisMethod,
    pub lgbm: Option<LgbmTrainingDecl>,
    pub fit_window: DateRange,
    pub inference_window: DateRange,
    pub mapping: SignalMapping,
    pub benchmark: StratBenchmarkDecl,
    pub max_task_allocation_bytes: usize,
}

impl StratRunRequest {
    pub fn validate(&self) -> Result<(), StratError> {
        if self.release_ids.len() < 2 || self.max_task_allocation_bytes == 0 {
            return Err(StratError::InvalidRequest {
                detail: "Strat requires at least two releases and a positive allocation cap".into(),
            });
        }
        let mut seen = BTreeSet::new();
        if self
            .release_ids
            .iter()
            .any(|release| !seen.insert(release.as_str()))
        {
            return Err(StratError::InvalidRequest {
                detail: "release ids must be duplicate-free in caller order".into(),
            });
        }
        match (&self.method, &self.lgbm) {
            (
                SynthesisMethod::Builtin(
                    BuiltinMethod::EqualWeight
                    | BuiltinMethod::ICWeighted { .. }
                    | BuiltinMethod::InverseVolatility { .. },
                ),
                None,
            ) => {}
            (SynthesisMethod::Model(id), Some(decl)) if id.as_str() == NATIVE_LGBM_MODEL_ID => {
                decl.validate()?;
            }
            _ => {
                return Err(StratError::InvalidRequest {
                    detail: "builtin iff no trainer; model iff the named LightGBM trainer".into(),
                });
            }
        }
        self.benchmark.validate()
    }

    pub fn deterministic_fingerprint(&self) -> Result<String, StratError> {
        self.validate()?;
        hash(b"alfars.strat-run-request\0", self)
    }

    pub fn validate_submission(&self) -> Result<(), StratError> {
        self.validate()?;
        if let Some(training) = &self.lgbm {
            training.validate_submission()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratFactorInput {
    pub release_id: FactorReleaseId,
    pub evaluation_id: FactorEvaluationId,
    pub value_id: FactorValueId,
    pub value_content_id: FactorValueContentId,
    pub performance_id: PerformanceSnapshotId,
    pub factor_value_fingerprint: String,
    pub strict_binding_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratInputSnapshot {
    pub format_version: u16,
    pub request: StratRunRequest,
    pub research_scope_id: FactorResearchScopeId,
    pub inputs: Vec<StratFactorInput>,
    pub common_label_fingerprint: String,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub calendar_fingerprint: String,
    pub deterministic_fingerprint: String,
}

impl StratInputSnapshot {
    pub fn seal(mut self) -> Result<Self, StratError> {
        self.format_version = STRAT_FORMAT_VERSION;
        self.request.validate()?;
        if self.inputs.len() != self.request.release_ids.len()
            || self.dates.is_empty()
            || self.instruments.is_empty()
        {
            return Err(StratError::OwnerMismatch {
                detail: "Strat input owner roster/axes mismatch".into(),
            });
        }
        validate_hash(&self.common_label_fingerprint, "common label fingerprint")?;
        validate_hash(&self.calendar_fingerprint, "calendar fingerprint")?;
        for (expected, input) in self.request.release_ids.iter().zip(&self.inputs) {
            if expected != &input.release_id {
                return Err(StratError::OwnerMismatch {
                    detail: "Strat factor input order differs from the request".into(),
                });
            }
            validate_hash(&input.factor_value_fingerprint, "factor value fingerprint")?;
            validate_hash(
                &input.strict_binding_fingerprint,
                "strict binding fingerprint",
            )?;
        }
        self.deterministic_fingerprint = hash(
            b"alfars.strat-input-snapshot\0",
            &(
                self.format_version,
                &self.request,
                &self.research_scope_id,
                &self.inputs,
                &self.common_label_fingerprint,
                &self.dates,
                &self.instruments,
                &self.calendar_fingerprint,
            ),
        )?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), StratError> {
        if self.format_version != STRAT_FORMAT_VERSION {
            return Err(StratError::UnsupportedFormat {
                found: self.format_version,
            });
        }
        let expected = self.clone().seal()?;
        if &expected != self {
            return Err(StratError::OwnerMismatch {
                detail: "Strat input snapshot fingerprint mismatch".into(),
            });
        }
        Ok(())
    }
}

/// Zero-copy, L1-independent borrowed view of one strict factor label owner passed to
/// [`StratCommonLabel::derive`].
#[derive(Debug, Clone, Copy)]
pub struct StratLabelEvidenceView<'a> {
    /// Canonical lowercase 64-char SHA-256 fingerprint of the underlying `StablePanelVersion`.
    pub panel_version_fingerprint: &'a str,
    pub dates: &'a [TradingDate],
    pub instruments: &'a [InstrumentId],
    pub values: &'a [Option<f64>],
    /// Canonical serde variant name of `LabelMissingReason` or `None` when value is present.
    pub missing_reason_tags: &'a [Option<&'a str>],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum StratCommonLabelMissingReason {
    BindingIntersection {
        missing_binding_ordinals: Vec<u32>,
        ordered_source_reason_fingerprint: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratCommonLabel {
    pub format_version: u16,
    pub ordered_binding_fingerprints: Vec<String>,
    pub label_panel_version_fingerprint: String,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub values: Vec<Option<f64>>,
    pub missing: Vec<Option<StratCommonLabelMissingReason>>,
    pub deterministic_fingerprint: String,
}

impl StratCommonLabel {
    pub fn derive(
        ordered_binding_fingerprints: Vec<String>,
        labels: &[StratLabelEvidenceView<'_>],
    ) -> Result<Self, StratError> {
        if labels.len() < 2 || labels.len() != ordered_binding_fingerprints.len() {
            return Err(StratError::OwnerMismatch {
                detail: "common label requires every ordered strict binding".into(),
            });
        }
        let first = &labels[0];
        validate_hash(
            first.panel_version_fingerprint,
            "label panel version fingerprint",
        )?;
        let cells = checked_mul(
            first.dates.len(),
            first.instruments.len(),
            StratStage::InputMaterialization,
        )?;
        let mut values = Vec::new();
        let mut missing = Vec::new();
        values
            .try_reserve_exact(cells)
            .map_err(|_| StratError::ResourceLimit {
                requested: cells as u64,
                limit: cells.saturating_sub(1) as u64,
                stage: StratStage::InputMaterialization,
            })?;
        missing
            .try_reserve_exact(cells)
            .map_err(|_| StratError::ResourceLimit {
                requested: cells as u64,
                limit: cells.saturating_sub(1) as u64,
                stage: StratStage::InputMaterialization,
            })?;
        for label in labels {
            if label.dates != first.dates
                || label.instruments != first.instruments
                || label.panel_version_fingerprint != first.panel_version_fingerprint
            {
                return Err(StratError::OwnerMismatch {
                    detail: "strict labels do not share axes/panel version".into(),
                });
            }
            if label.values.len() != cells
                || label.missing_reason_tags.len() != cells
                || label
                    .values
                    .iter()
                    .zip(label.missing_reason_tags)
                    .any(|(value, reason)| {
                        matches!((value, reason), (Some(_), Some(_)) | (None, None))
                    })
            {
                return Err(StratError::OwnerMismatch {
                    detail: "strict label view shape/missingness is invalid".into(),
                });
            }
        }
        for cell in 0..cells {
            let present = labels
                .iter()
                .enumerate()
                .filter_map(|(ordinal, label)| label.values[cell].map(|value| (ordinal, value)))
                .collect::<Vec<_>>();
            if present.len() == labels.len() {
                let bits = present[0].1.to_bits();
                if present.iter().any(|(_, value)| value.to_bits() != bits) {
                    return Err(StratError::OwnerMismatch {
                        detail: format!("strict label values disagree at cell {cell}"),
                    });
                }
                values.push(Some(present[0].1));
                missing.push(None);
            } else {
                let missing_binding_ordinals = labels
                    .iter()
                    .enumerate()
                    .filter_map(|(ordinal, label)| {
                        label.values[cell].is_none().then_some(ordinal as u32)
                    })
                    .collect::<Vec<_>>();
                let source = labels
                    .iter()
                    .enumerate()
                    .map(|(ordinal, label)| {
                        (
                            &ordered_binding_fingerprints[ordinal],
                            label.missing_reason_tags[cell],
                        )
                    })
                    .collect::<Vec<_>>();
                values.push(None);
                missing.push(Some(StratCommonLabelMissingReason::BindingIntersection {
                    missing_binding_ordinals,
                    ordered_source_reason_fingerprint: hash(
                        b"alfars.strat-common-label-missing\0",
                        &source,
                    )?,
                }));
            }
        }
        let mut owner = Self {
            format_version: STRAT_FORMAT_VERSION,
            ordered_binding_fingerprints,
            label_panel_version_fingerprint: first.panel_version_fingerprint.to_string(),
            dates: first.dates.to_vec(),
            instruments: first.instruments.to_vec(),
            values,
            missing,
            deterministic_fingerprint: String::new(),
        };
        owner.deterministic_fingerprint = owner.computed_fingerprint()?;
        Ok(owner)
    }

    fn computed_fingerprint(&self) -> Result<String, StratError> {
        hash(
            b"alfars.strat-common-label\0",
            &(
                self.format_version,
                &self.ordered_binding_fingerprints,
                &self.label_panel_version_fingerprint,
                &self.dates,
                &self.instruments,
                &self.values,
                &self.missing,
            ),
        )
    }

    pub fn validate(&self) -> Result<(), StratError> {
        if self.format_version != STRAT_FORMAT_VERSION {
            return Err(StratError::UnsupportedFormat {
                found: self.format_version,
            });
        }
        validate_hash(
            &self.label_panel_version_fingerprint,
            "label panel version fingerprint",
        )?;
        let cells = checked_mul(
            self.dates.len(),
            self.instruments.len(),
            StratStage::OwnerReplay,
        )?;
        if self.ordered_binding_fingerprints.len() < 2
            || self.values.len() != cells
            || self.missing.len() != cells
            || self
                .values
                .iter()
                .zip(&self.missing)
                .any(|(value, reason)| matches!((value, reason), (Some(_), Some(_)) | (None, None)))
            || self.computed_fingerprint()? != self.deterministic_fingerprint
        {
            return Err(StratError::OwnerMismatch {
                detail: "common label owner is malformed".into(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StratTrainingLayout {
    FactorDateInstrumentC,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratStageAllocation {
    pub stage: StratStage,
    pub maximum_live_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratResourcePlan {
    pub format_version: u16,
    pub release_count: u64,
    pub date_count: u64,
    pub instrument_count: u64,
    pub factor_cell_count: u64,
    pub label_cell_count: u64,
    pub maximum_fit_rows: u64,
    pub maximum_inference_rows: u64,
    pub window_count: u64,
    pub max_model_bytes_per_window: u64,
    pub max_artifact_series_bytes: u64,
    pub maximum_reference_bytes: u64,
    pub native_training_reservation_bytes: u64,
    pub stage_peaks: Vec<StratStageAllocation>,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StratResourceDimensions {
    pub release_count: usize,
    pub date_count: usize,
    pub instrument_count: usize,
    pub fit_rows: usize,
    pub inference_rows: usize,
    pub window_count: usize,
}

impl StratResourcePlan {
    pub fn derive(
        dimensions: StratResourceDimensions,
        training: Option<&LgbmTrainingDecl>,
        cap: usize,
    ) -> Result<Self, StratError> {
        let StratResourceDimensions {
            release_count,
            date_count,
            instrument_count,
            fit_rows,
            inference_rows,
            window_count,
        } = dimensions;
        let factor_cells = checked_mul(
            checked_mul(release_count, date_count, StratStage::InputMaterialization)?,
            instrument_count,
            StratStage::InputMaterialization,
        )?;
        let label_cells = checked_mul(
            date_count,
            instrument_count,
            StratStage::InputMaterialization,
        )?;
        let inference_cells =
            checked_mul(inference_rows, instrument_count, StratStage::SignalAssembly)?;
        let factor_bytes = factor_cells
            .checked_mul(
                std::mem::size_of::<Option<f64>>() + std::mem::size_of::<Option<MissingReason>>(),
            )
            .ok_or(StratError::ResourceLimit {
                requested: u64::MAX,
                limit: cap as u64,
                stage: StratStage::InputMaterialization,
            })?;
        let label_bytes = label_cells
            .checked_mul(
                std::mem::size_of::<Option<f64>>()
                    + std::mem::size_of::<Option<StratCommonLabelMissingReason>>(),
            )
            .ok_or(StratError::ResourceLimit {
                requested: u64::MAX,
                limit: cap as u64,
                stage: StratStage::InputMaterialization,
            })?;
        let signal_bytes = inference_cells
            .checked_mul(std::mem::size_of::<f64>() + std::mem::size_of::<Option<MissingReason>>())
            .ok_or(StratError::ResourceLimit {
                requested: u64::MAX,
                limit: cap as u64,
                stage: StratStage::SignalAssembly,
            })?;
        let owner_replay_bytes = factor_bytes
            .checked_add(label_bytes)
            .and_then(|value| value.checked_add(signal_bytes.checked_mul(4)?))
            .and_then(|value| value.checked_add(STRAT_LOGICAL_STRUCTURAL_BYTES))
            .ok_or(StratError::ResourceLimit {
                requested: u64::MAX,
                limit: cap as u64,
                stage: StratStage::OwnerEncoding,
            })?;
        let reference_label_cell_bytes = STRAT_REFERENCE_LABEL_CELL_BASE_BYTES
            .checked_add(
                release_count
                    .checked_mul(STRAT_REFERENCE_LABEL_RELEASE_BYTES)
                    .ok_or(StratError::ResourceLimit {
                        requested: u64::MAX,
                        limit: cap as u64,
                        stage: StratStage::InputMaterialization,
                    })?,
            )
            .ok_or(StratError::ResourceLimit {
                requested: u64::MAX,
                limit: cap as u64,
                stage: StratStage::InputMaterialization,
            })?;
        let reference_bytes = factor_cells
            .checked_mul(STRAT_REFERENCE_FACTOR_CELL_BYTES)
            .and_then(|value| {
                label_cells
                    .checked_mul(reference_label_cell_bytes)
                    .and_then(|labels| value.checked_add(labels))
            })
            .and_then(|value| value.checked_add(date_count.checked_mul(32)?))
            .and_then(|value| value.checked_add(instrument_count.checked_mul(32)?))
            .and_then(|value| value.checked_add(release_count.checked_mul(96)?))
            .and_then(|value| value.checked_add(STRAT_LOGICAL_STRUCTURAL_BYTES))
            .ok_or(StratError::ResourceLimit {
                requested: u64::MAX,
                limit: cap as u64,
                stage: StratStage::InputMaterialization,
            })?;
        let (max_model, max_series, reference_bytes, native_reservation) = match training {
            Some(training) => {
                training.validate()?;
                let fit_samples =
                    checked_mul(fit_rows, instrument_count, StratStage::NativeTraining)?;
                let fit_matrix = checked_mul(
                    checked_mul(fit_samples, release_count, StratStage::NativeTraining)?,
                    std::mem::size_of::<f64>(),
                    StratStage::NativeTraining,
                )?;
                let fit_labels = checked_mul(
                    fit_samples,
                    std::mem::size_of::<f32>(),
                    StratStage::NativeTraining,
                )?;
                let inference_matrix = checked_mul(
                    checked_mul(inference_cells, release_count, StratStage::NativeTraining)?,
                    std::mem::size_of::<f64>(),
                    StratStage::NativeTraining,
                )?;
                let inference_predictions = checked_mul(
                    inference_cells,
                    std::mem::size_of::<f64>() + std::mem::size_of::<Option<f64>>(),
                    StratStage::NativeTraining,
                )?;
                let histogram_pool = training
                    .histogram_pool_size_mb
                    .checked_mul(1024 * 1024)
                    .ok_or(StratError::ResourceLimit {
                        requested: u64::MAX,
                        limit: cap as u64,
                        stage: StratStage::NativeTraining,
                    })?;
                let iterations = training
                    .parameters
                    .get("n_estimators")
                    .and_then(|value| value.parse::<usize>().ok())
                    .ok_or_else(|| StratError::InvalidRequest {
                        detail: "LightGBM n_estimators must be usize".into(),
                    })?;
                let leaves = training
                    .parameters
                    .get("num_leaves")
                    .and_then(|value| value.parse::<usize>().ok())
                    .ok_or_else(|| StratError::InvalidRequest {
                        detail: "LightGBM num_leaves must be usize".into(),
                    })?;
                let tree_workspace = checked_mul(
                    checked_mul(iterations, leaves, StratStage::NativeTraining)?,
                    LIGHTGBM_TREE_WORKSPACE_BYTES_PER_LEAF_ITERATION,
                    StratStage::NativeTraining,
                )?;
                let native_reservation = fit_matrix
                    .checked_add(fit_labels)
                    .and_then(|value| value.checked_add(inference_matrix))
                    .and_then(|value| value.checked_add(inference_predictions))
                    .and_then(|value| value.checked_add(histogram_pool))
                    .and_then(|value| value.checked_add(tree_workspace))
                    .and_then(|value| value.checked_add(training.max_model_bytes_per_window))
                    .ok_or(StratError::ResourceLimit {
                        requested: u64::MAX,
                        limit: cap as u64,
                        stage: StratStage::NativeTraining,
                    })?;
                (
                    training.max_model_bytes_per_window,
                    training.max_artifact_series_bytes,
                    reference_bytes,
                    native_reservation,
                )
            }
            None => (0, 0, 0, 0),
        };
        let preparation_peak = owner_replay_bytes
            .checked_add(
                reference_bytes
                    .checked_mul(2)
                    .ok_or(StratError::ResourceLimit {
                        requested: u64::MAX,
                        limit: cap as u64,
                        stage: StratStage::InputMaterialization,
                    })?,
            )
            .ok_or(StratError::ResourceLimit {
                requested: u64::MAX,
                limit: cap as u64,
                stage: StratStage::InputMaterialization,
            })?;
        let native_peak = owner_replay_bytes
            .checked_add(reference_bytes)
            .and_then(|value| value.checked_add(native_reservation))
            .and_then(|value| value.checked_add(max_series))
            .ok_or(StratError::ResourceLimit {
                requested: u64::MAX,
                limit: cap as u64,
                stage: StratStage::NativeTraining,
            })?;
        let persistence_peak = owner_replay_bytes
            .checked_add(reference_bytes)
            .and_then(|value| value.checked_add(max_series.checked_mul(2)?))
            .ok_or(StratError::ResourceLimit {
                requested: u64::MAX,
                limit: cap as u64,
                stage: StratStage::ModelPersistence,
            })?;
        let peaks = [
            (StratStage::OwnerReplay, owner_replay_bytes),
            (StratStage::InputMaterialization, preparation_peak),
            (StratStage::BuiltinFit, owner_replay_bytes),
            (StratStage::NativeTraining, native_peak),
            (StratStage::ModelPersistence, persistence_peak),
            (StratStage::SignalAssembly, owner_replay_bytes),
            (StratStage::OwnerEncoding, owner_replay_bytes),
            (StratStage::DiagComparison, owner_replay_bytes),
        ];
        if let Some((stage, requested)) = peaks.iter().find(|(_, value)| *value > cap) {
            return Err(StratError::ResourceLimit {
                requested: *requested as u64,
                limit: cap as u64,
                stage: *stage,
            });
        }
        let mut plan = Self {
            format_version: STRAT_FORMAT_VERSION,
            release_count: release_count as u64,
            date_count: date_count as u64,
            instrument_count: instrument_count as u64,
            factor_cell_count: factor_cells as u64,
            label_cell_count: label_cells as u64,
            maximum_fit_rows: checked_mul(fit_rows, instrument_count, StratStage::BuiltinFit)?
                as u64,
            maximum_inference_rows: inference_cells as u64,
            window_count: window_count as u64,
            max_model_bytes_per_window: max_model as u64,
            max_artifact_series_bytes: max_series as u64,
            maximum_reference_bytes: reference_bytes as u64,
            native_training_reservation_bytes: native_reservation as u64,
            stage_peaks: peaks
                .into_iter()
                .map(|(stage, maximum_live_bytes)| StratStageAllocation {
                    stage,
                    maximum_live_bytes: maximum_live_bytes as u64,
                })
                .collect(),
            deterministic_fingerprint: String::new(),
        };
        plan.deterministic_fingerprint = hash(
            b"alfars.strat-resource-plan\0",
            &(
                plan.format_version,
                plan.release_count,
                plan.date_count,
                plan.instrument_count,
                plan.factor_cell_count,
                plan.label_cell_count,
                plan.maximum_fit_rows,
                plan.maximum_inference_rows,
                plan.window_count,
                plan.max_model_bytes_per_window,
                plan.max_artifact_series_bytes,
                plan.maximum_reference_bytes,
                plan.native_training_reservation_bytes,
                &plan.stage_peaks,
            ),
        )?;
        Ok(plan)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratTrainingBatch {
    pub format_version: u16,
    pub preparation_id: String,
    pub feature_release_ids: Vec<FactorReleaseId>,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub layout: StratTrainingLayout,
    pub factor_values: Vec<Option<f64>>,
    pub factor_missing: Vec<Option<MissingReason>>,
    pub labels: Vec<Option<f64>>,
    pub label_missing: Vec<Option<StratCommonLabelMissingReason>>,
    pub fit_window: DateRange,
    pub inference_window: DateRange,
    pub training: LgbmTrainingDecl,
    pub resource_plan: StratResourcePlan,
    pub deterministic_fingerprint: String,
}

impl StratTrainingBatch {
    pub fn seal(mut self) -> Result<Self, StratError> {
        self.format_version = STRAT_FORMAT_VERSION;
        self.deterministic_fingerprint = hash(
            b"alfars.strat-training-batch\0",
            &(
                self.format_version,
                &self.preparation_id,
                &self.feature_release_ids,
                &self.dates,
                &self.instruments,
                self.layout,
                &self.factor_values,
                &self.factor_missing,
                &self.labels,
                &self.label_missing,
                self.fit_window,
                self.inference_window,
                &self.training,
                &self.resource_plan,
            ),
        )?;
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), StratError> {
        if self.format_version != STRAT_FORMAT_VERSION
            || self.layout != StratTrainingLayout::FactorDateInstrumentC
            || self.feature_release_ids.len() < 2
        {
            return Err(StratError::ArtifactMismatch {
                detail: "training batch header is invalid".into(),
            });
        }
        self.training.validate()?;
        let cells = checked_mul(
            self.dates.len(),
            self.instruments.len(),
            StratStage::NativeTraining,
        )?;
        let factor_cells = checked_mul(
            cells,
            self.feature_release_ids.len(),
            StratStage::NativeTraining,
        )?;
        if self.factor_values.len() != factor_cells
            || self.factor_missing.len() != factor_cells
            || self.labels.len() != cells
            || self.label_missing.len() != cells
            || self
                .factor_values
                .iter()
                .zip(&self.factor_missing)
                .any(|(value, reason)| matches!((value, reason), (Some(_), Some(_)) | (None, None)))
            || self
                .labels
                .iter()
                .zip(&self.label_missing)
                .any(|(value, reason)| matches!((value, reason), (Some(_), Some(_)) | (None, None)))
        {
            return Err(StratError::ArtifactMismatch {
                detail: "training batch plane shape/value semantics mismatch".into(),
            });
        }
        let expected = hash(
            b"alfars.strat-training-batch\0",
            &(
                self.format_version,
                &self.preparation_id,
                &self.feature_release_ids,
                &self.dates,
                &self.instruments,
                self.layout,
                &self.factor_values,
                &self.factor_missing,
                &self.labels,
                &self.label_missing,
                self.fit_window,
                self.inference_window,
                &self.training,
                &self.resource_plan,
            ),
        )?;
        if expected != self.deterministic_fingerprint {
            return Err(StratError::ArtifactMismatch {
                detail: "training batch fingerprint mismatch".into(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratPreparation {
    pub preparation_id: String,
    pub request_fingerprint: String,
    pub reference_batch: Option<StratTrainingBatch>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LgbmWindowArtifact {
    pub ordinal: usize,
    pub training_window: DateRange,
    pub inference_window: DateRange,
    pub model_bytes: Vec<u8>,
    pub predictions: Vec<Option<f64>>,
    pub feature_importance: Vec<f64>,
    pub deterministic_fingerprint: String,
}

impl LgbmWindowArtifact {
    fn computed_fingerprint(&self) -> Result<String, StratError> {
        hash(
            b"alfars.lgbm-window-artifact\0",
            &(
                self.ordinal,
                self.training_window,
                self.inference_window,
                &self.model_bytes,
                &self.predictions,
                &self.feature_importance,
            ),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LgbmArtifactSeries {
    pub format_version: u16,
    pub preparation_id: String,
    pub package_version: String,
    pub producer_code_hash: String,
    pub windows: Vec<LgbmWindowArtifact>,
    pub deterministic_fingerprint: String,
}

impl LgbmArtifactSeries {
    pub fn seal(mut self) -> Result<Self, StratError> {
        self.format_version = STRAT_FORMAT_VERSION;
        for (ordinal, window) in self.windows.iter_mut().enumerate() {
            window.ordinal = ordinal;
            window.deterministic_fingerprint = window.computed_fingerprint()?;
        }
        self.deterministic_fingerprint = hash(
            b"alfars.lgbm-artifact-series\0",
            &(
                self.format_version,
                &self.preparation_id,
                &self.package_version,
                &self.producer_code_hash,
                &self.windows,
            ),
        )?;
        self.validate_identity()?;
        Ok(self)
    }

    fn validate_identity(&self) -> Result<(), StratError> {
        if self.format_version != STRAT_FORMAT_VERSION
            || self.preparation_id.is_empty()
            || self.package_version.is_empty()
            || self.producer_code_hash.is_empty()
            || self.windows.is_empty()
        {
            return Err(StratError::ArtifactMismatch {
                detail: "LightGBM series identity header is invalid".into(),
            });
        }
        for (ordinal, window) in self.windows.iter().enumerate() {
            if window.ordinal != ordinal
                || window.model_bytes.is_empty()
                || window.computed_fingerprint()? != window.deterministic_fingerprint
            {
                return Err(StratError::ArtifactMismatch {
                    detail: format!("LightGBM series window {ordinal} identity mismatch"),
                });
            }
        }
        let expected = hash(
            b"alfars.lgbm-artifact-series\0",
            &(
                self.format_version,
                &self.preparation_id,
                &self.package_version,
                &self.producer_code_hash,
                &self.windows,
            ),
        )?;
        if expected != self.deterministic_fingerprint {
            return Err(StratError::ArtifactMismatch {
                detail: "LightGBM series fingerprint mismatch".into(),
            });
        }
        Ok(())
    }

    pub fn validate(
        &self,
        preparation_id: &str,
        training: &LgbmTrainingDecl,
        feature_count: usize,
        instruments: usize,
        expected_windows: &[DateWalkForwardChunk],
    ) -> Result<(), StratError> {
        if self.format_version != STRAT_FORMAT_VERSION
            || self.preparation_id != preparation_id
            || self.package_version != training.package_version
            || self.producer_code_hash != training.producer_code_hash
            || self.windows.len() != expected_windows.len()
            || self.windows.is_empty()
        {
            return Err(StratError::ArtifactMismatch {
                detail: "LightGBM series header/window roster mismatch".into(),
            });
        }
        for (ordinal, (window, expected)) in self.windows.iter().zip(expected_windows).enumerate() {
            let predictions = checked_mul(
                expected.inference_rows,
                instruments,
                StratStage::ModelPersistence,
            )?;
            if window.ordinal != ordinal
                || window.training_window != expected.training_window
                || window.inference_window != expected.inference_window
                || window.model_bytes.len() > training.max_model_bytes_per_window
                || window.predictions.len() != predictions
                || window.feature_importance.len() != feature_count
                || window
                    .feature_importance
                    .iter()
                    .any(|value| !value.is_finite())
                || window
                    .predictions
                    .iter()
                    .flatten()
                    .any(|value| !value.is_finite())
                || window.computed_fingerprint()? != window.deterministic_fingerprint
            {
                return Err(StratError::ArtifactMismatch {
                    detail: format!("LightGBM window {ordinal} is not owner-complete"),
                });
            }
        }
        self.validate_identity()?;
        let encoded = serde_json::to_vec(self).map_err(|error| StratError::ArtifactMismatch {
            detail: format!("LightGBM series encoding failed: {error}"),
        })?;
        if encoded.len() > training.max_artifact_series_bytes {
            return Err(StratError::ResourceLimit {
                requested: encoded.len() as u64,
                limit: training.max_artifact_series_bytes as u64,
                stage: StratStage::ModelPersistence,
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratOwnerSynthesisRecord {
    pub input_snapshot_fingerprint: String,
    pub ordered_release_decision_event_ids: Vec<DecisionEventId>,
    pub effective_date: TradingDate,
    pub supersedes: Option<SynthesisParamVersionId>,
    pub deterministic_fingerprint: String,
}

impl StratOwnerSynthesisRecord {
    pub fn seal(mut self) -> Result<Self, StratError> {
        validate_hash(
            &self.input_snapshot_fingerprint,
            "input snapshot fingerprint",
        )?;
        if self.ordered_release_decision_event_ids.len() < 2 {
            return Err(StratError::OwnerMismatch {
                detail: "owner synthesis requires every release decision".into(),
            });
        }
        let mut seen = BTreeSet::new();
        if self
            .ordered_release_decision_event_ids
            .iter()
            .any(|value| !seen.insert(value.as_str()))
        {
            return Err(StratError::OwnerMismatch {
                detail: "release decisions must be unique and ordered".into(),
            });
        }
        self.deterministic_fingerprint = hash(
            b"alfars.strat-owner-synthesis\0",
            &(
                &self.input_snapshot_fingerprint,
                &self.ordered_release_decision_event_ids,
                self.effective_date,
                &self.supersedes,
            ),
        )?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), StratError> {
        if &self.clone().seal()? != self {
            return Err(StratError::OwnerMismatch {
                detail: "owner synthesis record fingerprint mismatch".into(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum SynthesisVersionGovernance {
    Adjustment(WeightAdjustmentRecord),
    OwnerSynthesis(StratOwnerSynthesisRecord),
}

impl SynthesisVersionGovernance {
    pub fn supersedes(&self) -> Option<&SynthesisParamVersionId> {
        match self {
            Self::Adjustment(record) => record.supersedes.as_ref(),
            Self::OwnerSynthesis(record) => record.supersedes.as_ref(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratRecord {
    pub format_version: u16,
    pub preparation_id: String,
    pub request: StratRunRequest,
    pub research_scope_id: FactorResearchScopeId,
    pub inputs: Vec<StratFactorInput>,
    pub parameter_version: Option<WeightVersion>,
    pub model_versions: Vec<ModelVersion>,
    #[serde(default)]
    pub model_artifact_fingerprint: Option<String>,
    pub signal: SignalValues,
    pub benchmark_comparison_fingerprint: String,
    pub deterministic_fingerprint: String,
}

impl StratRecord {
    pub fn as_signal_artifact_ref(&self) -> SignalArtifactRef<'_> {
        SignalArtifactRef {
            deterministic_fingerprint: &self.deterministic_fingerprint,
            signal: &self.signal,
        }
    }

    fn computed_fingerprint(&self) -> Result<String, StratError> {
        hash(
            b"alfars.strat-record\0",
            &(
                self.format_version,
                &self.preparation_id,
                &self.request,
                &self.research_scope_id,
                &self.inputs,
                &self.parameter_version,
                &self.model_versions,
                &self.model_artifact_fingerprint,
                &self.signal,
                &self.benchmark_comparison_fingerprint,
            ),
        )
    }

    pub fn seal(mut self) -> Result<Self, StratError> {
        self.format_version = STRAT_FORMAT_VERSION;
        self.request.validate()?;
        validate_hash(
            &self.benchmark_comparison_fingerprint,
            "benchmark comparison fingerprint",
        )?;
        match &self.request.method {
            SynthesisMethod::Builtin(_) => {
                if self.parameter_version.is_none()
                    || !self.model_versions.is_empty()
                    || self.model_artifact_fingerprint.is_some()
                {
                    return Err(StratError::OwnerMismatch {
                        detail: "builtin Strat record carries model state".into(),
                    });
                }
            }
            SynthesisMethod::Model(_) => {
                if self.parameter_version.is_some()
                    || self.model_versions.is_empty()
                    || self.model_artifact_fingerprint.is_none()
                {
                    return Err(StratError::OwnerMismatch {
                        detail: "model Strat record lacks its artifact/version chain".into(),
                    });
                }
            }
        }
        self.deterministic_fingerprint = self.computed_fingerprint()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), StratError> {
        if self.format_version != STRAT_FORMAT_VERSION {
            return Err(if self.format_version == 0 {
                StratError::LegacyStratRecord
            } else {
                StratError::UnsupportedFormat {
                    found: self.format_version,
                }
            });
        }
        if self.computed_fingerprint()? != self.deterministic_fingerprint {
            return Err(StratError::OwnerMismatch {
                detail: "Strat record fingerprint mismatch".into(),
            });
        }
        Ok(())
    }
}

/// Exact value-plane projection used internally by Lab after committed owner replay.
#[derive(Debug, Clone, PartialEq)]
pub struct OwnerFactorPanel {
    pub release_id: FactorReleaseId,
    pub local_factor_id: FactorId,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub values: Vec<Option<f64>>,
    pub missing: Vec<Option<MissingReason>>,
}

// ---------------------------------------------------------------------------
// Pure delegating CR-082 adapters (delegating strictly to core compute)
// ---------------------------------------------------------------------------

fn zscore_rows(values: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = values.to_vec();
    if rows == 0 || cols == 0 {
        return out;
    }
    let mode = CsStandardizeMode::ZScore {
        relative_floor: None,
        singleton_zero: false,
    };
    for row in out.chunks_exact_mut(cols).take(rows) {
        standardize_row_in_place(row, mode, None);
    }
    out
}

fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return f64::NAN;
    }
    let mx = x.iter().sum::<f64>() / n as f64;
    let my = y.iter().sum::<f64>() / n as f64;
    let mut cov = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for i in 0..n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    if vx <= 0.0 || vy <= 0.0 {
        f64::NAN
    } else {
        cov / (vx * vy).sqrt()
    }
}

fn daily_ic(factor_row: &[f64], return_row: &[f64]) -> f64 {
    let mut fx = Vec::new();
    let mut ry = Vec::new();
    for a in 0..factor_row.len().min(return_row.len()) {
        let f = factor_row[a];
        let r = return_row[a];
        if f.is_finite() && r.is_finite() {
            fx.push(f);
            ry.push(r);
        }
    }
    pearson(&fx, &ry)
}

/// CR-082 owner route consuming committed lagged value planes directly.
pub fn synthesize_owner_builtin(
    method: &BuiltinMethod,
    panels: &[OwnerFactorPanel],
    label: &StratCommonLabel,
    fit_window: DateRange,
    inference_window: DateRange,
    governance: StratOwnerSynthesisRecord,
) -> Result<(WeightVersion, SignalValues), StratError> {
    label.validate()?;
    if panels.len() < 2 {
        return Err(StratError::OwnerMismatch {
            detail: "owner synthesis requires at least two factor panels".into(),
        });
    }
    let dates = &panels[0].dates;
    let instruments = &panels[0].instruments;
    let n_rows = dates.len();
    let n_cols = instruments.len();
    let cells = checked_mul(n_rows, n_cols, StratStage::BuiltinFit)?;
    if label.dates != *dates || label.instruments != *instruments {
        return Err(StratError::OwnerMismatch {
            detail: "factor and common-label axes differ".into(),
        });
    }
    for panel in panels {
        if panel.dates != *dates
            || panel.instruments != *instruments
            || panel.values.len() != cells
            || panel.missing.len() != cells
            || panel
                .values
                .iter()
                .zip(&panel.missing)
                .any(|(value, reason)| matches!((value, reason), (Some(_), Some(_)) | (None, None)))
        {
            return Err(StratError::OwnerMismatch {
                detail: "factor value planes are not exactly aligned".into(),
            });
        }
    }
    let fit_rows = selected_date_rows(dates, fit_window);
    let inference_rows = selected_date_rows(dates, inference_window);
    if fit_rows.is_empty() || inference_rows.is_empty() || fit_rows.last() >= inference_rows.first()
    {
        return Err(StratError::InvalidRequest {
            detail: "fit and inference owner rows are empty or overlap".into(),
        });
    }
    let matrices: Vec<Vec<f64>> = panels
        .iter()
        .map(|panel| {
            panel
                .values
                .iter()
                .map(|value| value.unwrap_or(f64::NAN))
                .collect()
        })
        .collect();
    let z: Vec<Vec<f64>> = matrices
        .iter()
        .map(|mat| zscore_rows(mat, n_rows, n_cols))
        .collect();
    let label_matrix: Vec<f64> = label
        .values
        .iter()
        .map(|value| value.unwrap_or(f64::NAN))
        .collect();

    let raw_weights = match method {
        BuiltinMethod::EqualWeight => vec![1.0; panels.len()],
        BuiltinMethod::ICWeighted { lookback_days } => {
            let selected = if let Some(limit) = lookback_days {
                &fit_rows[fit_rows.len().saturating_sub(*limit)..]
            } else {
                fit_rows.as_slice()
            };
            panels
                .iter()
                .enumerate()
                .map(|(factor, _)| {
                    let values = selected
                        .iter()
                        .filter_map(|&row| {
                            let start = row * n_cols;
                            let end = start + n_cols;
                            let value =
                                daily_ic(&matrices[factor][start..end], &label_matrix[start..end]);
                            value.is_finite().then_some(value)
                        })
                        .collect::<Vec<_>>();
                    if values.is_empty() {
                        0.0
                    } else {
                        values.iter().sum::<f64>() / values.len() as f64
                    }
                })
                .collect()
        }
        BuiltinMethod::InverseVolatility {
            lookback_days,
            min_observations,
            volatility_floor,
        } => {
            if lookback_days < min_observations
                || *min_observations < 2
                || !volatility_floor.is_finite()
                || *volatility_floor <= 0.0
            {
                return Err(StratError::FitInput {
                    detail: "invalid inverse-volatility declaration".into(),
                });
            }
            let mut inverse = Vec::new();
            inverse
                .try_reserve_exact(panels.len())
                .map_err(|_| StratError::ResourceLimit {
                    requested: panels.len() as u64,
                    limit: panels.len().saturating_sub(1) as u64,
                    stage: StratStage::BuiltinFit,
                })?;
            for factor_values in &z {
                let mut returns = Vec::new();
                returns
                    .try_reserve_exact((*lookback_days).min(fit_rows.len()))
                    .map_err(|_| StratError::ResourceLimit {
                        requested: *lookback_days as u64,
                        limit: lookback_days.saturating_sub(1) as u64,
                        stage: StratStage::BuiltinFit,
                    })?;
                for &row in &fit_rows {
                    let base = row * n_cols;
                    let mut numerator = 0.0;
                    let mut denominator = 0.0;
                    let mut pairs = 0_usize;
                    for asset in 0..n_cols {
                        let x = factor_values[base + asset];
                        let y = label_matrix[base + asset];
                        if x.is_finite() && y.is_finite() {
                            numerator += x * y;
                            denominator += x.abs();
                            pairs += 1;
                        }
                    }
                    if pairs >= 2 && denominator > 0.0 {
                        returns.push(numerator / denominator);
                        if returns.len() > *lookback_days {
                            returns.remove(0);
                        }
                    }
                }
                if returns.len() < *min_observations {
                    return Err(StratError::FitInput {
                        detail: format!(
                            "inverse-volatility factor has {} measured dates, requires {}",
                            returns.len(),
                            min_observations
                        ),
                    });
                }
                let mean = returns.iter().sum::<f64>() / returns.len() as f64;
                let variance = returns
                    .iter()
                    .map(|value| (value - mean).powi(2))
                    .sum::<f64>()
                    / (returns.len() - 1) as f64;
                inverse.push(variance.sqrt().max(*volatility_floor).recip());
            }
            inverse
        }
        BuiltinMethod::RankAverage => {
            return Err(StratError::InvalidRequest {
                detail:
                    "CR-082 owner synthesis admits equal_weight, ic_weighted or inverse_volatility"
                        .into(),
            });
        }
    };
    let clipped = raw_weights
        .iter()
        .map(|weight| weight.max(0.0))
        .collect::<Vec<_>>();
    let sum = clipped.iter().sum::<f64>();
    let numeric_weights = if sum > 1e-12 {
        clipped
            .iter()
            .map(|weight| weight / sum)
            .collect::<Vec<_>>()
    } else {
        vec![1.0 / panels.len() as f64; panels.len()]
    };
    let weights = panels
        .iter()
        .zip(&numeric_weights)
        .map(|(panel, weight)| (panel.local_factor_id.clone(), *weight))
        .collect::<Vec<_>>();
    let payload_bytes = serde_json::to_vec(&(&governance, method, &weights)).map_err(|error| {
        StratError::Internal {
            detail: format!("owner weight identity failed: {error}"),
        }
    })?;
    let mut sink = Sha256Sink::new();
    sink.write_all(b"alfars.strat-owner-weight-version\0")
        .map_err(|error| StratError::Internal {
            detail: format!("owner weight identity failed: {error}"),
        })?;
    sink.write_all(&payload_bytes)
        .map_err(|error| StratError::Internal {
            detail: format!("owner weight identity failed: {error}"),
        })?;
    let (_, digest) = sink.finish();
    let version = WeightVersion::new_owner_synthesis(
        SynthesisParamVersionId::new(Sha256Hex::<()>::from_bytes(digest).into_inner()),
        weights,
        governance,
    )?;
    let mut output_values = Vec::new();
    let mut output_missing = Vec::new();
    let output_cells = checked_mul(inference_rows.len(), n_cols, StratStage::SignalAssembly)?;
    output_values
        .try_reserve_exact(output_cells)
        .map_err(|_| StratError::ResourceLimit {
            requested: output_cells as u64,
            limit: output_cells.saturating_sub(1) as u64,
            stage: StratStage::SignalAssembly,
        })?;
    output_missing
        .try_reserve_exact(output_cells)
        .map_err(|_| StratError::ResourceLimit {
            requested: output_cells as u64,
            limit: output_cells.saturating_sub(1) as u64,
            stage: StratStage::SignalAssembly,
        })?;
    for &row in &inference_rows {
        let base = row * n_cols;
        for asset in 0..n_cols {
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            for factor in 0..panels.len() {
                let value = match method {
                    BuiltinMethod::EqualWeight => matrices[factor][base + asset],
                    _ => z[factor][base + asset],
                };
                if value.is_finite() {
                    numerator += value * numeric_weights[factor];
                    denominator += numeric_weights[factor];
                }
            }
            if denominator > 0.0 {
                output_values.push(numerator / denominator);
                output_missing.push(None);
            } else {
                output_values.push(0.0);
                output_missing.push(Some(MissingReason::Missing));
            }
        }
    }
    let output_dates = inference_rows.iter().map(|row| dates[*row]).collect();
    let signal = SignalValues::new(
        output_dates,
        instruments.clone(),
        output_values,
        output_missing,
    )?;
    Ok((version, signal))
}

fn training_matrix(
    batch: &StratTrainingBatch,
    window: DateRange,
) -> Result<(Vec<f64>, Vec<f32>), StratError> {
    let feature_count = batch.feature_release_ids.len();
    let instrument_count = batch.instruments.len();
    let cell_count = checked_mul(
        batch.dates.len(),
        instrument_count,
        StratStage::InputMaterialization,
    )?;
    let rows = selected_date_rows(&batch.dates, window);
    let maximum_samples = checked_mul(
        rows.len(),
        instrument_count,
        StratStage::InputMaterialization,
    )?;
    let mut features = Vec::new();
    let mut labels = Vec::new();
    features
        .try_reserve_exact(maximum_samples.saturating_mul(feature_count))
        .map_err(|_| StratError::ResourceLimit {
            requested: maximum_samples.saturating_mul(feature_count) as u64,
            limit: batch.resource_plan.native_training_reservation_bytes,
            stage: StratStage::InputMaterialization,
        })?;
    labels
        .try_reserve_exact(maximum_samples)
        .map_err(|_| StratError::ResourceLimit {
            requested: maximum_samples as u64,
            limit: batch.resource_plan.native_training_reservation_bytes,
            stage: StratStage::InputMaterialization,
        })?;

    for date_row in rows {
        for instrument in 0..instrument_count {
            let cell = date_row * instrument_count + instrument;
            let Some(label) = batch.labels[cell].filter(|value| value.is_finite()) else {
                continue;
            };
            let finite_feature = (0..feature_count).any(|feature| {
                batch.factor_values[feature * cell_count + cell].is_some_and(f64::is_finite)
            });
            if !finite_feature {
                continue;
            }
            let label = label as f32;
            if !label.is_finite() {
                return Err(StratError::InvalidRequest {
                    detail: "LightGBM label is outside finite f32 range".into(),
                });
            }
            for feature in 0..feature_count {
                features.push(
                    batch.factor_values[feature * cell_count + cell]
                        .filter(|value| value.is_finite())
                        .unwrap_or(f64::NAN),
                );
            }
            labels.push(label);
        }
    }
    if labels.is_empty() {
        return Err(StratError::InvalidRequest {
            detail: "LightGBM window has no measured training rows".into(),
        });
    }
    Ok((features, labels))
}

fn inference_matrix(
    batch: &StratTrainingBatch,
    window: DateRange,
) -> Result<(Vec<f64>, Vec<bool>), StratError> {
    let feature_count = batch.feature_release_ids.len();
    let instrument_count = batch.instruments.len();
    let cell_count = checked_mul(
        batch.dates.len(),
        instrument_count,
        StratStage::InputMaterialization,
    )?;
    let rows = selected_date_rows(&batch.dates, window);
    let cells = checked_mul(
        checked_mul(rows.len(), instrument_count, StratStage::SignalAssembly)?,
        feature_count,
        StratStage::SignalAssembly,
    )?;
    let mut features = Vec::new();
    let mut eligible = Vec::new();
    features
        .try_reserve_exact(cells)
        .map_err(|_| StratError::ResourceLimit {
            requested: cells as u64,
            limit: batch.resource_plan.native_training_reservation_bytes,
            stage: StratStage::SignalAssembly,
        })?;
    eligible
        .try_reserve_exact(rows.len().saturating_mul(instrument_count))
        .map_err(|_| StratError::ResourceLimit {
            requested: rows.len().saturating_mul(instrument_count) as u64,
            limit: batch.resource_plan.native_training_reservation_bytes,
            stage: StratStage::SignalAssembly,
        })?;
    for date_row in rows {
        for instrument in 0..instrument_count {
            let cell = date_row * instrument_count + instrument;
            let start = features.len();
            for feature in 0..feature_count {
                features.push(
                    batch.factor_values[feature * cell_count + cell]
                        .filter(|value| value.is_finite())
                        .unwrap_or(f64::NAN),
                );
            }
            eligible.push(features[start..].iter().any(|value| value.is_finite()));
        }
    }
    Ok((features, eligible))
}

/// Train a CR-082 walk-forward `LgbmArtifactSeries` by delegating each window to
/// core [`fit_native_lightgbm`] and enforcing `max_artifact_series_bytes`.
pub fn train_native_lightgbm_series(
    batch: &StratTrainingBatch,
    windows: &[DateWalkForwardChunk],
) -> Result<LgbmArtifactSeries, StratError> {
    batch.validate()?;
    let feature_count = batch.feature_release_ids.len();
    let mut artifacts = Vec::new();
    artifacts
        .try_reserve_exact(windows.len())
        .map_err(|_| StratError::ResourceLimit {
            requested: windows.len() as u64,
            limit: batch.resource_plan.window_count,
            stage: StratStage::BuiltinFit,
        })?;

    for (
        ordinal,
        &DateWalkForwardChunk {
            training_window,
            inference_window,
            inference_rows: expected_rows,
        },
    ) in windows.iter().enumerate()
    {
        let (training_features, labels) = training_matrix(batch, training_window)?;
        let (inference_features, inference_eligible) = inference_matrix(batch, inference_window)?;
        let fitted = fit_native_lightgbm(
            &batch.training,
            &training_features,
            &labels,
            &inference_features,
            feature_count,
        )?;
        let expected_predictions = checked_mul(
            expected_rows,
            batch.instruments.len(),
            StratStage::SignalAssembly,
        )?;
        if fitted.predictions.len() != expected_predictions
            || inference_eligible.len() != expected_predictions
        {
            return Err(StratError::Model {
                detail: format!("native LightGBM window {ordinal} prediction shape is invalid"),
            });
        }
        artifacts.push(LgbmWindowArtifact {
            ordinal,
            training_window,
            inference_window,
            model_bytes: fitted.model_bytes,
            predictions: fitted
                .predictions
                .into_iter()
                .zip(inference_eligible)
                .map(|(value, eligible)| eligible.then_some(value))
                .collect(),
            feature_importance: fitted.feature_importance,
            deterministic_fingerprint: String::new(),
        });
    }

    let series = LgbmArtifactSeries {
        format_version: STRAT_FORMAT_VERSION,
        preparation_id: batch.preparation_id.clone(),
        package_version: batch.training.package_version.clone(),
        producer_code_hash: batch.training.producer_code_hash.clone(),
        windows: artifacts,
        deterministic_fingerprint: String::new(),
    }
    .seal()?;
    let encoded = serde_json::to_vec(&series).map_err(|error| StratError::Internal {
        detail: format!("native LightGBM series encoding failed: {error}"),
    })?;
    if encoded.len() > batch.training.max_artifact_series_bytes {
        return Err(StratError::ResourceLimit {
            requested: encoded.len() as u64,
            limit: batch.training.max_artifact_series_bytes as u64,
            stage: StratStage::ModelPersistence,
        });
    }
    Ok(series)
}

/// Pure, value-returning LightGBM window serving adapter replacing `ModelRegistry` /
/// `NativeLightgbmModel::predict`.
///
/// Validates series/version lineage, extracts inference cells from zero-copy
/// `FactorPanelView` slices, delegates prediction directly to core
/// [`predict_booster_bytes`], and enforces bit-exact parity against stored artifact
/// predictions before assembling `SignalValues`.
pub fn predict_lgbm_window(
    series: &LgbmArtifactSeries,
    version: &ModelVersion,
    feature_panels: &[FactorPanelView<'_>],
    window: DateRange,
) -> Result<SignalValues, StratError> {
    let series_fingerprint = version
        .snapshot
        .params
        .get("series_fingerprint")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| StratError::ArtifactMismatch {
            detail: "model version lacks series fingerprint".into(),
        })?;
    let ordinal = version
        .snapshot
        .params
        .get("window_ordinal")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| StratError::ArtifactMismatch {
            detail: "model version lacks window ordinal".into(),
        })?;
    series.validate_identity()?;
    if series.deterministic_fingerprint != series_fingerprint {
        return Err(StratError::ArtifactMismatch {
            detail: "stored model series key/owner mismatch".into(),
        });
    }
    let artifact = series
        .windows
        .get(ordinal)
        .ok_or_else(|| StratError::ArtifactMismatch {
            detail: "model window ordinal is absent".into(),
        })?;
    if artifact.inference_window != window {
        return Err(StratError::ArtifactMismatch {
            detail: "model version and prediction window differ".into(),
        });
    }
    let first = feature_panels
        .first()
        .ok_or_else(|| StratError::ArtifactMismatch {
            detail: "prediction feature panels are empty".into(),
        })?;
    first.validate()?;
    for panel in feature_panels.iter().skip(1) {
        panel.validate()?;
        if panel.dates != first.dates || panel.instruments != first.instruments {
            return Err(StratError::ArtifactMismatch {
                detail: "prediction feature panel axes differ".into(),
            });
        }
    }
    let rows = selected_date_rows(first.dates, window);
    let n_instruments = first.instruments.len();
    let cells = checked_mul(rows.len(), n_instruments, StratStage::SignalAssembly)?;
    if artifact.predictions.len() != cells {
        return Err(StratError::ArtifactMismatch {
            detail: "stored prediction plane does not match inference features".into(),
        });
    }
    let feature_count = feature_panels.len();
    let total_entries = checked_mul(cells, feature_count, StratStage::SignalAssembly)?;
    let mut row_major = Vec::new();
    row_major
        .try_reserve_exact(total_entries)
        .map_err(|_| StratError::ResourceLimit {
            requested: total_entries as u64,
            limit: total_entries.saturating_sub(1) as u64,
            stage: StratStage::SignalAssembly,
        })?;
    for &date_row in &rows {
        let base = date_row * n_instruments;
        for instrument in 0..n_instruments {
            let cell = base + instrument;
            for panel in feature_panels {
                row_major.push(
                    panel.values[cell]
                        .filter(|v| v.is_finite())
                        .unwrap_or(f64::NAN),
                );
            }
        }
    }
    let recomputed = predict_booster_bytes(&artifact.model_bytes, &row_major, feature_count)?;
    if recomputed.len() != artifact.predictions.len()
        || recomputed
            .iter()
            .zip(&artifact.predictions)
            .any(|(actual, expected)| {
                expected.is_some_and(|expected| actual.to_bits() != expected.to_bits())
            })
    {
        return Err(StratError::ArtifactMismatch {
            detail: "native LightGBM stored predictions differ from model replay".into(),
        });
    }
    let values = recomputed
        .into_iter()
        .zip(&artifact.predictions)
        .map(|(value, expected)| expected.map_or(0.0, |_| value))
        .collect();
    let missing = artifact
        .predictions
        .iter()
        .map(|value| value.is_none().then_some(MissingReason::Missing))
        .collect();
    let output_dates = rows.iter().map(|&row| first.dates[row]).collect();
    Ok(SignalValues::new(
        output_dates,
        first.instruments.to_vec(),
        values,
        missing,
    )?)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::lgbm::params::NATIVE_LGBM_PACKAGE_VERSION;
    use alfars_core::time::Date;

    #[test]
    fn strat_owner_synthesis_roundtrip_preserves_fields() {
        let record = StratOwnerSynthesisRecord {
            input_snapshot_fingerprint: "a".repeat(64),
            ordered_release_decision_event_ids: vec![
                DecisionEventId::parse("b".repeat(64)).expect("decision id"),
                DecisionEventId::parse("c".repeat(64)).expect("decision id"),
            ],
            effective_date: TradingDate::from_days(1),
            supersedes: None,
            deterministic_fingerprint: "d".repeat(64),
        };
        let bytes = serde_json::to_vec(&record).expect("owner synthesis wire");
        let decoded: StratOwnerSynthesisRecord =
            alfars_core::codec::json::deserialize_json_bounded(
                &bytes,
                alfars_core::codec::json::JsonLimits::new(bytes.len(), 16),
            )
            .expect("owner synthesis bounded json");
        assert_eq!(decoded, record);
        assert!(
            alfars_core::codec::json::deserialize_json_bounded::<StratOwnerSynthesisRecord>(
                &bytes,
                alfars_core::codec::json::JsonLimits::new(bytes.len() - 1, 16),
            )
            .is_err()
        );
    }

    fn regression_owners() -> (
        Vec<OwnerFactorPanel>,
        StratCommonLabel,
        DateRange,
        DateRange,
    ) {
        let dates = (0..5).map(TradingDate::from_days).collect::<Vec<_>>();
        let instruments = (1..=3).map(InstrumentId::new).collect::<Vec<_>>();
        let values = [
            vec![
                1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 2.0, 3.0, 4.0,
            ],
            vec![
                1.0, 3.0, 2.0, 1.0, 3.0, 2.0, 1.0, 3.0, 2.0, 1.0, 3.0, 2.0, 3.0, 2.0, 4.0,
            ],
        ];
        let panels = values
            .into_iter()
            .enumerate()
            .map(|(ordinal, values)| OwnerFactorPanel {
                release_id: FactorReleaseId::parse(format!("{}", ordinal + 1).repeat(64)).unwrap(),
                local_factor_id: FactorId::new((ordinal + 1) as u64),
                dates: dates.clone(),
                instruments: instruments.clone(),
                values: values.into_iter().map(Some).collect(),
                missing: vec![None; 15],
            })
            .collect();
        let label_vals = vec![
            Some(0.0),
            Some(1.0),
            Some(2.0),
            Some(2.0),
            Some(1.0),
            Some(0.0),
            Some(0.0),
            Some(2.0),
            Some(1.0),
            Some(1.0),
            Some(0.0),
            Some(2.0),
            Some(0.0),
            Some(1.0),
            Some(2.0),
        ];
        let missing_tags = vec![None; 15];
        let panel_fp = "d".repeat(64);
        let views = [
            StratLabelEvidenceView {
                panel_version_fingerprint: &panel_fp,
                dates: &dates,
                instruments: &instruments,
                values: &label_vals,
                missing_reason_tags: &missing_tags,
            },
            StratLabelEvidenceView {
                panel_version_fingerprint: &panel_fp,
                dates: &dates,
                instruments: &instruments,
                values: &label_vals,
                missing_reason_tags: &missing_tags,
            },
        ];
        let label = StratCommonLabel::derive(vec!["a".repeat(64), "b".repeat(64)], &views).unwrap();
        (
            panels,
            label,
            DateRange::new(Date::from_days(0), Date::from_days(3)).unwrap(),
            DateRange::new(Date::from_days(4), Date::from_days(4)).unwrap(),
        )
    }

    fn governance() -> StratOwnerSynthesisRecord {
        StratOwnerSynthesisRecord {
            input_snapshot_fingerprint: "e".repeat(64),
            ordered_release_decision_event_ids: vec![
                DecisionEventId::parse("1".repeat(64)).unwrap(),
                DecisionEventId::parse("2".repeat(64)).unwrap(),
            ],
            effective_date: TradingDate::from_days(4),
            supersedes: None,
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .unwrap()
    }

    #[test]
    fn strat_equal_weight_real_owner_parity() {
        let (panels, label, fit, inference) = regression_owners();
        let (version, signal) = synthesize_owner_builtin(
            &BuiltinMethod::EqualWeight,
            &panels,
            &label,
            fit,
            inference,
            governance(),
        )
        .unwrap();
        assert_eq!(
            version.weights,
            vec![(FactorId::new(1), 0.5), (FactorId::new(2), 0.5)]
        );
        assert_eq!(signal.values, vec![2.5, 2.5, 4.0]);
    }

    #[test]
    fn strat_ic_weighted_real_owner_parity() {
        let (panels, label, fit, inference) = regression_owners();
        let (version, signal) = synthesize_owner_builtin(
            &BuiltinMethod::ICWeighted {
                lookback_days: None,
            },
            &panels,
            &label,
            fit,
            inference,
            governance(),
        )
        .unwrap();
        assert!(
            (version
                .weights
                .iter()
                .map(|(_, weight)| weight)
                .sum::<f64>()
                - 1.0)
                .abs()
                < 1e-12
        );
        assert_eq!(signal.values.len(), 3);
        assert!(signal.values.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn strat_inverse_volatility_hand_recomputed() {
        let (panels, label, fit, inference) = regression_owners();
        let (version, signal) = synthesize_owner_builtin(
            &BuiltinMethod::InverseVolatility {
                lookback_days: 4,
                min_observations: 4,
                volatility_floor: 1e-6,
            },
            &panels,
            &label,
            fit,
            inference,
            governance(),
        )
        .unwrap();
        let sum = version
            .weights
            .iter()
            .map(|(_, weight)| weight)
            .sum::<f64>();
        assert!((sum - 1.0).abs() < 1e-12);
        assert_eq!(signal.values.len(), 3);
    }

    #[test]
    fn strat_inverse_volatility_floor_and_short_history() {
        let (panels, label, fit, inference) = regression_owners();
        let error = synthesize_owner_builtin(
            &BuiltinMethod::InverseVolatility {
                lookback_days: 5,
                min_observations: 5,
                volatility_floor: 1e-6,
            },
            &panels,
            &label,
            fit,
            inference,
            governance(),
        )
        .unwrap_err();
        assert!(matches!(error, StratError::FitInput { .. }));
    }

    #[test]
    fn strat_common_label_intersection_owner_exact() {
        let (_, label, _, _) = regression_owners();
        label.validate().unwrap();
        let mut changed = label.clone();
        changed.values[0] = Some(9.0);
        assert!(changed.validate().is_err());

        // Intersection with one missing cell preserves missing_binding_ordinals & deterministic tag hash.
        let dates = vec![TradingDate::from_days(0)];
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let fp = "d".repeat(64);
        let v0 = [Some(1.0), None];
        let m0 = [None, Some("CloseMissing")];
        let v1 = [Some(1.0), Some(2.0)];
        let m1 = [None, None];
        let derived = StratCommonLabel::derive(
            vec!["a".repeat(64), "b".repeat(64)],
            &[
                StratLabelEvidenceView {
                    panel_version_fingerprint: &fp,
                    dates: &dates,
                    instruments: &instruments,
                    values: &v0,
                    missing_reason_tags: &m0,
                },
                StratLabelEvidenceView {
                    panel_version_fingerprint: &fp,
                    dates: &dates,
                    instruments: &instruments,
                    values: &v1,
                    missing_reason_tags: &m1,
                },
            ],
        )
        .unwrap();
        derived.validate().unwrap();
        assert_eq!(derived.values, vec![Some(1.0), None]);
        assert!(matches!(
            &derived.missing[1],
            Some(StratCommonLabelMissingReason::BindingIntersection {
                missing_binding_ordinals,
                ..
            }) if missing_binding_ordinals == &[0]
        ));
    }

    fn training_decl() -> LgbmTrainingDecl {
        LgbmTrainingDecl {
            cadence_days: 1,
            parameters: BTreeMap::from([
                ("objective".into(), "regression".into()),
                ("metric".into(), "l2".into()),
                ("boosting_type".into(), "gbdt".into()),
                ("num_leaves".into(), "7".into()),
                ("max_depth".into(), "3".into()),
                ("learning_rate".into(), "0.05".into()),
                ("n_estimators".into(), "2".into()),
                ("min_data_in_leaf".into(), "20".into()),
                ("feature_fraction".into(), "1.0".into()),
                ("bagging_fraction".into(), "1.0".into()),
                ("bagging_freq".into(), "0".into()),
                ("lambda_l1".into(), "0".into()),
                ("lambda_l2".into(), "0".into()),
                ("max_bin".into(), "255".into()),
                ("deterministic".into(), "true".into()),
                ("force_col_wise".into(), "true".into()),
            ]),
            seed: 7,
            num_threads: 1,
            histogram_pool_size_mb: 8,
            package_version: NATIVE_LGBM_PACKAGE_VERSION.into(),
            producer_code_hash: "test-build".into(),
            max_model_bytes_per_window: 1024,
            max_artifact_series_bytes: 65536,
        }
    }

    #[test]
    fn strat_lgbm_external_layout_shape_exact() {
        let training = training_decl();
        let windows = vec![DateWalkForwardChunk {
            training_window: DateRange::new(Date::from_days(0), Date::from_days(1)).unwrap(),
            inference_window: DateRange::new(Date::from_days(2), Date::from_days(2)).unwrap(),
            inference_rows: 1,
        }];
        let series = LgbmArtifactSeries {
            format_version: 1,
            preparation_id: "p".into(),
            package_version: NATIVE_LGBM_PACKAGE_VERSION.into(),
            producer_code_hash: "test-build".into(),
            windows: vec![LgbmWindowArtifact {
                ordinal: 0,
                training_window: windows[0].training_window,
                inference_window: windows[0].inference_window,
                model_bytes: vec![1, 2, 3],
                predictions: vec![Some(0.1), Some(0.2)],
                feature_importance: vec![1.0, 2.0],
                deterministic_fingerprint: String::new(),
            }],
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .unwrap();
        series.validate("p", &training, 2, 2, &windows).unwrap();
    }

    #[test]
    fn strat_lgbm_bundle_nested_tamper_rejected() {
        let training = training_decl();
        let windows = vec![DateWalkForwardChunk {
            training_window: DateRange::new(Date::from_days(0), Date::from_days(1)).unwrap(),
            inference_window: DateRange::new(Date::from_days(2), Date::from_days(2)).unwrap(),
            inference_rows: 1,
        }];
        let mut series = LgbmArtifactSeries {
            format_version: 1,
            preparation_id: "p".into(),
            package_version: NATIVE_LGBM_PACKAGE_VERSION.into(),
            producer_code_hash: "test-build".into(),
            windows: vec![LgbmWindowArtifact {
                ordinal: 0,
                training_window: windows[0].training_window,
                inference_window: windows[0].inference_window,
                model_bytes: vec![1],
                predictions: vec![Some(0.1), Some(0.2)],
                feature_importance: vec![1.0, 2.0],
                deterministic_fingerprint: String::new(),
            }],
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .unwrap();
        series.windows[0].predictions[0] = Some(0.9);
        assert!(series.validate("p", &training, 2, 2, &windows).is_err());
    }

    #[test]
    fn strat_resource_cap_rejects_before_allocation() {
        let training = training_decl();
        let dimensions = StratResourceDimensions {
            release_count: 2,
            date_count: 10,
            instrument_count: 20,
            fit_rows: 5,
            inference_rows: 5,
            window_count: 5,
        };
        let factor_cells = 2usize * 10 * 20;
        let label_cells = 10usize * 20;
        let inference_cells = 5usize * 20;
        let factor_bytes = factor_cells
            * (std::mem::size_of::<Option<f64>>() + std::mem::size_of::<Option<MissingReason>>());
        let label_bytes = label_cells
            * (std::mem::size_of::<Option<f64>>()
                + std::mem::size_of::<Option<StratCommonLabelMissingReason>>());
        let signal_bytes = inference_cells
            * (std::mem::size_of::<f64>() + std::mem::size_of::<Option<MissingReason>>());
        let owner_replay =
            factor_bytes + label_bytes + 4 * signal_bytes + STRAT_LOGICAL_STRUCTURAL_BYTES;
        let reference = factor_cells * STRAT_REFERENCE_FACTOR_CELL_BYTES
            + label_cells
                * (STRAT_REFERENCE_LABEL_CELL_BASE_BYTES + 2 * STRAT_REFERENCE_LABEL_RELEASE_BYTES)
            + 10 * 32
            + 20 * 32
            + 2 * 96
            + STRAT_LOGICAL_STRUCTURAL_BYTES;
        let fit_samples = 5usize * 20;
        let native = fit_samples * 2 * std::mem::size_of::<f64>()
            + fit_samples * std::mem::size_of::<f32>()
            + inference_cells * 2 * std::mem::size_of::<f64>()
            + inference_cells * (std::mem::size_of::<f64>() + std::mem::size_of::<Option<f64>>())
            + 8 * 1024 * 1024
            + 2 * 7 * LIGHTGBM_TREE_WORKSPACE_BYTES_PER_LEAF_ITERATION
            + 1024;
        let preparation_peak = owner_replay + 2 * reference;
        let native_peak = owner_replay + reference + native + 65536;
        let persistence_peak = owner_replay + reference + 2 * 65536;
        let exact_peak = preparation_peak.max(native_peak).max(persistence_peak);

        assert!(matches!(
            StratResourcePlan::derive(dimensions, Some(&training), exact_peak - 1),
            Err(StratError::ResourceLimit { .. })
        ));
        let plan = StratResourcePlan::derive(dimensions, Some(&training), exact_peak).unwrap();
        assert_eq!(plan.maximum_reference_bytes as usize, reference);
        assert_eq!(plan.native_training_reservation_bytes as usize, native);
        assert_eq!(
            plan.stage_peaks
                .iter()
                .map(|stage| stage.maximum_live_bytes)
                .max()
                .unwrap() as usize,
            exact_peak
        );
    }

    #[test]
    fn strat_legacy_record_recompute_required() {
        let legacy = serde_json::json!({
            "fingerprint": "legacy",
            "release_ids": ["1".repeat(64), "2".repeat(64)]
        });
        assert!(serde_json::from_value::<StratRecord>(legacy).is_err());
        assert!(matches!(
            StratRecord {
                format_version: 0,
                preparation_id: String::new(),
                request: StratRunRequest {
                    release_ids: Vec::new(),
                    method: SynthesisMethod::Builtin(BuiltinMethod::EqualWeight),
                    lgbm: None,
                    fit_window: DateRange::new(Date::from_days(0), Date::from_days(0)).unwrap(),
                    inference_window: DateRange::new(Date::from_days(1), Date::from_days(1))
                        .unwrap(),
                    mapping: SignalMapping::new(
                        alfars_contracts::alpha::signal::MappingShape::ZScore,
                        None,
                        alfars_contracts::alpha::signal::SignConvention::AsIs,
                    ),
                    benchmark: StratBenchmarkDecl {
                        inverse_volatility_lookback_days: 2,
                        inverse_volatility_min_observations: 2,
                        inverse_volatility_floor: 1e-6,
                        minimum_pairs_per_date: 2,
                    },
                    max_task_allocation_bytes: 1,
                },
                research_scope_id: FactorResearchScopeId::parse("f".repeat(64)).unwrap(),
                inputs: Vec::new(),
                parameter_version: None,
                model_versions: Vec::new(),
                model_artifact_fingerprint: None,
                signal: SignalValues::new(Vec::new(), Vec::new(), Vec::new(), Vec::new()).unwrap(),
                benchmark_comparison_fingerprint: String::new(),
                deterministic_fingerprint: String::new(),
            }
            .validate(),
            Err(StratError::LegacyStratRecord)
        ));
    }

    fn trained_series_in_memory() -> LgbmArtifactSeries {
        let mut decl = training_decl();
        decl.parameters.insert("n_estimators".into(), "3".into());
        decl.parameters.insert("num_leaves".into(), "4".into());
        decl.parameters.insert("learning_rate".into(), "0.1".into());
        decl.max_model_bytes_per_window = 1024 * 1024;
        decl.max_artifact_series_bytes = 2 * 1024 * 1024;
        let training_features = (0..80)
            .flat_map(|row| [row as f64 / 80.0, (row % 7) as f64])
            .collect::<Vec<_>>();
        let labels = (0..80)
            .map(|row| (row as f32 / 80.0) + (row % 7) as f32 * 0.05)
            .collect::<Vec<_>>();
        let inference = vec![1.0; 8];
        let fit = fit_native_lightgbm(&decl, &training_features, &labels, &inference, 2).unwrap();
        LgbmArtifactSeries {
            format_version: STRAT_FORMAT_VERSION,
            preparation_id: "preparation".into(),
            package_version: NATIVE_LGBM_PACKAGE_VERSION.into(),
            producer_code_hash: "test-build".into(),
            windows: vec![LgbmWindowArtifact {
                ordinal: 0,
                training_window: DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap(),
                inference_window: DateRange::new(Date::from_days(3), Date::from_days(4)).unwrap(),
                model_bytes: fit.model_bytes,
                predictions: fit.predictions.into_iter().map(Some).collect(),
                feature_importance: fit.feature_importance,
                deterministic_fingerprint: String::new(),
            }],
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .unwrap()
    }

    fn model_version_for(
        series: &LgbmArtifactSeries,
        supersedes: Option<SynthesisParamVersionId>,
        seed: u64,
    ) -> ModelVersion {
        let mut params = ModelParams::new();
        params.insert(
            "series_fingerprint",
            series.deterministic_fingerprint.clone().into(),
        );
        params.insert("window_ordinal", 0_u64.into());
        let governance = StratOwnerSynthesisRecord {
            input_snapshot_fingerprint: "a".repeat(64),
            ordered_release_decision_event_ids: vec![
                DecisionEventId::parse("b".repeat(64)).unwrap(),
                DecisionEventId::parse("c".repeat(64)).unwrap(),
            ],
            effective_date: TradingDate::from_days(3),
            supersedes,
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .unwrap();
        ModelVersion::from_native_artifact(
            native_lightgbm_model_id(),
            ModelSnapshot::new(
                "test-build",
                DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap(),
                ModelHyperparams::new(),
                seed,
                NATIVE_LGBM_PACKAGE_VERSION,
                params,
            ),
            governance,
        )
        .unwrap()
    }

    #[test]
    fn strat_lgbm_imported_predictions_bitwise_served() {
        let series = trained_series_in_memory();
        let dates = vec![TradingDate::from_days(3), TradingDate::from_days(4)];
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let values = vec![Some(1.0); 4];
        let missing = vec![None::<MissingReason>; 4];
        let view = FactorPanelView {
            dates: &dates,
            instruments: &instruments,
            values: &values,
            missing: &missing,
        };
        let predicted = predict_lgbm_window(
            &series,
            &model_version_for(&series, None, 7),
            &[view, view],
            series.windows[0].inference_window,
        )
        .unwrap();
        assert_eq!(
            predicted
                .values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            series.windows[0]
                .predictions
                .iter()
                .flatten()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert!(predicted.missing.iter().all(Option::is_none));
    }

    #[test]
    fn strat_native_lightgbm_fit_predict_restart_exact() {
        let series = trained_series_in_memory();
        let wire = serde_json::to_vec(&series).unwrap();
        let restarted: LgbmArtifactSeries = serde_json::from_slice(&wire).unwrap();
        let dates = vec![TradingDate::from_days(3), TradingDate::from_days(4)];
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let values = vec![Some(1.0); 4];
        let missing = vec![None::<MissingReason>; 4];
        let view = FactorPanelView {
            dates: &dates,
            instruments: &instruments,
            values: &values,
            missing: &missing,
        };
        let v = model_version_for(&restarted, None, 7);
        let predicted = predict_lgbm_window(
            &restarted,
            &v,
            &[view, view],
            restarted.windows[0].inference_window,
        )
        .unwrap();
        let direct =
            predict_booster_bytes(&restarted.windows[0].model_bytes, &[1.0; 8], 2).unwrap();
        assert_eq!(
            predicted
                .values
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            direct.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn strat_native_lightgbm_all_feature_missing_signal_exact() {
        let mut series = trained_series_in_memory();
        series.windows[0].predictions[0] = None;
        series = series.seal().unwrap();
        let dates = vec![TradingDate::from_days(3), TradingDate::from_days(4)];
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let values = vec![None, Some(1.0), Some(1.0), Some(1.0)];
        let missing = vec![Some(MissingReason::Missing), None, None, None];
        let view = FactorPanelView {
            dates: &dates,
            instruments: &instruments,
            values: &values,
            missing: &missing,
        };
        let predicted = predict_lgbm_window(
            &series,
            &model_version_for(&series, None, 7),
            &[view, view],
            series.windows[0].inference_window,
        )
        .unwrap();
        assert_eq!(predicted.values[0], 0.0);
        assert_eq!(predicted.missing[0], Some(MissingReason::Missing));
        assert!(predicted.missing[1..].iter().all(Option::is_none));
    }

    #[test]
    fn strat_owner_synthesis_version_chain_exact() {
        let series = trained_series_in_memory();
        let first = model_version_for(&series, None, 7);
        let second = model_version_for(&series, Some(first.id.clone()), 8);
        assert_eq!(first.record.supersedes(), None);
        assert_eq!(second.record.supersedes(), Some(&first.id));
        assert_ne!(first.id, second.id);
        let roundtrip: ModelVersion =
            serde_json::from_slice(&serde_json::to_vec(&second).unwrap()).unwrap();
        assert_eq!(roundtrip, second);
    }
}
