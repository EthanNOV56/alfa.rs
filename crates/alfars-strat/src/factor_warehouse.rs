//! CR-082 owner carriers for real multi-factor synthesis.
//!
//! Rust owns request validation, stable identity, native model fitting,
//! artifact persistence and serving.

use std::collections::{BTreeMap, BTreeSet};

use serde::de::{DeserializeSeed, Error as DeError, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    ModelId, ModelVersion, SignalMapping, SignalValues, SynthesisMethod, SynthesisParamVersionId,
    WeightAdjustmentRecord, WeightVersion,
};
use alfars_core::contracts::audit_ids::DecisionEventId;
use alfars_core::contracts::warehouse_ids::{
    FactorValueContentId, FactorValueId, PerformanceSnapshotId,
};
use alfars_core::temporal::{DateRange, TradingDate};
use alfars_data::{InstrumentId, MissingReason, StablePanelVersion};
use alfars_expr::{FactorEvaluationId, FactorReleaseId, FactorResearchScopeId};

use super::StratError;

struct BoundedStringSeed;

impl<'de> DeserializeSeed<'de> for BoundedStringSeed {
    type Value = String;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        alfars_core::resource::deserialize_string(deserializer)
    }
}

fn deserialize_string_map<'de, D>(deserializer: D) -> Result<BTreeMap<String, String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct StringMapVisitor;

    impl<'de> Visitor<'de> for StringMapVisitor {
        type Value = BTreeMap<String, String>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a duplicate-free string map")
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            // The bounded JSON deserializer charges/probes the fixed BTreeMap
            // nodes before entering this visitor. Keys and values are moved
            // from its proxy through the fallible String seed.
            let mut output = BTreeMap::new();
            while let Some(key) = map.next_key_seed(BoundedStringSeed)? {
                let value = map.next_value_seed(BoundedStringSeed)?;
                if output.insert(key, value).is_some() {
                    return Err(A::Error::custom("duplicate string-map key"));
                }
            }
            Ok(output)
        }
    }

    deserializer.deserialize_map(StringMapVisitor)
}

pub const STRAT_FORMAT_VERSION: u16 = 1;
pub const NATIVE_LGBM_MODEL_ID: &str = "lightgbm-native-c-api";
pub const NATIVE_LGBM_PACKAGE_VERSION: &str = "lightgbm3-1.0.10/lightgbm3-sys-1.0.8/lightgbm-4.6.0";
pub const NATIVE_LGBM_REGISTRY_MEMORY_FLOOR_BYTES: usize = 64 * 1024;
const STRAT_LOGICAL_STRUCTURAL_BYTES: usize = 64 * 1024;
const STRAT_REFERENCE_FACTOR_CELL_BYTES: usize = 96;
const STRAT_REFERENCE_LABEL_CELL_BASE_BYTES: usize = 128;
const STRAT_REFERENCE_LABEL_RELEASE_BYTES: usize = 16;
const LIGHTGBM_TREE_WORKSPACE_BYTES_PER_LEAF_ITERATION: usize = 256;

pub fn native_lgbm_producer_code_hash() -> &'static str {
    alfars_core::build_info::git_hash()
}

fn hash<T: Serialize>(domain: &[u8], value: &T) -> Result<String, StratError> {
    let bytes = serde_json::to_vec(value).map_err(|error| StratError::Internal {
        detail: format!("Strat canonical encoding failed: {error}"),
    })?;
    let mut digest = Sha256::new();
    digest.update(domain);
    digest.update((bytes.len() as u64).to_be_bytes());
    digest.update(bytes);
    Ok(format!("{:x}", digest.finalize()))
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LgbmTrainingDecl {
    pub cadence_days: usize,
    #[serde(deserialize_with = "deserialize_string_map")]
    pub parameters: BTreeMap<String, String>,
    pub seed: u64,
    pub num_threads: usize,
    pub histogram_pool_size_mb: usize,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub package_version: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub producer_code_hash: String,
    pub max_model_bytes_per_window: usize,
    pub max_artifact_series_bytes: usize,
}

impl LgbmTrainingDecl {
    /// Constructs the supported native LightGBM declaration while deriving
    /// package and producer provenance from this alfars build.
    pub fn new(
        cadence_days: usize,
        parameters: BTreeMap<String, String>,
        seed: u64,
        num_threads: usize,
        histogram_pool_size_mb: usize,
        max_model_bytes_per_window: usize,
        max_artifact_series_bytes: usize,
    ) -> Result<Self, StratError> {
        let declaration = Self {
            cadence_days,
            parameters,
            seed,
            num_threads,
            histogram_pool_size_mb,
            package_version: NATIVE_LGBM_PACKAGE_VERSION.into(),
            producer_code_hash: native_lgbm_producer_code_hash().into(),
            max_model_bytes_per_window,
            max_artifact_series_bytes,
        };
        declaration.validate_submission()?;
        Ok(declaration)
    }

    pub fn validate(&self) -> Result<(), StratError> {
        const KEYS: &[&str] = &[
            "objective",
            "metric",
            "boosting_type",
            "num_leaves",
            "max_depth",
            "learning_rate",
            "n_estimators",
            "min_data_in_leaf",
            "feature_fraction",
            "bagging_fraction",
            "bagging_freq",
            "lambda_l1",
            "lambda_l2",
            "max_bin",
            "deterministic",
            "force_col_wise",
        ];
        if self.cadence_days == 0
            || self.num_threads != 1
            || self.histogram_pool_size_mb == 0
            || self.package_version != NATIVE_LGBM_PACKAGE_VERSION
            || self.producer_code_hash.trim().is_empty()
            || self.max_model_bytes_per_window == 0
            || self.max_artifact_series_bytes == 0
        {
            return Err(StratError::InvalidRequest {
                detail: "LightGBM typed declaration is incomplete".into(),
            });
        }
        for key in self.parameters.keys() {
            if !KEYS.contains(&key.as_str()) {
                return Err(StratError::InvalidRequest {
                    detail: format!("unknown LightGBM parameter {key:?}"),
                });
            }
        }
        for forbidden in [
            "seed",
            "num_threads",
            "histogram_pool_size",
            "force_row_wise",
        ] {
            if self.parameters.contains_key(forbidden) {
                return Err(StratError::InvalidRequest {
                    detail: format!("LightGBM parameter {forbidden:?} is typed elsewhere"),
                });
            }
        }
        for (key, required) in [
            ("objective", "regression"),
            ("metric", "l2"),
            ("boosting_type", "gbdt"),
            ("deterministic", "true"),
            ("force_col_wise", "true"),
        ] {
            if self.parameters.get(key).map(String::as_str) != Some(required) {
                return Err(StratError::InvalidRequest {
                    detail: format!("LightGBM {key} must be exactly {required}"),
                });
            }
        }
        let parse_usize = |key: &str| -> Result<usize, StratError> {
            self.parameters
                .get(key)
                .and_then(|value| value.parse::<usize>().ok())
                .ok_or_else(|| StratError::InvalidRequest {
                    detail: format!("LightGBM {key} must be usize"),
                })
        };
        let parse_f64 = |key: &str| -> Result<f64, StratError> {
            self.parameters
                .get(key)
                .and_then(|value| value.parse::<f64>().ok())
                .filter(|value| value.is_finite())
                .ok_or_else(|| StratError::InvalidRequest {
                    detail: format!("LightGBM {key} must be finite f64"),
                })
        };
        let num_leaves = parse_usize("num_leaves")?;
        let max_depth = parse_usize("max_depth")?;
        let iterations = parse_usize("n_estimators")?;
        let min_data = parse_usize("min_data_in_leaf")?;
        let max_bin = parse_usize("max_bin")?;
        let learning_rate = parse_f64("learning_rate")?;
        let lambda_l1 = parse_f64("lambda_l1")?;
        let lambda_l2 = parse_f64("lambda_l2")?;
        if !(2..=131_072).contains(&num_leaves)
            || !(1..=64).contains(&max_depth)
            || !(1..=10_000).contains(&iterations)
            || min_data < 20
            || max_bin != 255
            || !(0.0 < learning_rate && learning_rate <= 1.0)
            || lambda_l1 < 0.0
            || lambda_l2 < 0.0
            || self.parameters.get("feature_fraction").map(String::as_str) != Some("1.0")
            || self.parameters.get("bagging_fraction").map(String::as_str) != Some("1.0")
            || self.parameters.get("bagging_freq").map(String::as_str) != Some("0")
        {
            return Err(StratError::InvalidRequest {
                detail: "LightGBM parameters are outside the native safe-profile bounds".into(),
            });
        }
        Ok(())
    }

    pub fn validate_submission(&self) -> Result<(), StratError> {
        self.validate()?;
        if self.producer_code_hash != native_lgbm_producer_code_hash() {
            return Err(StratError::OwnerMismatch {
                detail: "LightGBM producer code identity is not the current build authority".into(),
            });
        }
        Ok(())
    }

    pub fn producer_code_hash(&self) -> &str {
        &self.producer_code_hash
    }
}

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
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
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
                    crate::BuiltinMethod::EqualWeight
                    | crate::BuiltinMethod::ICWeighted { .. }
                    | crate::BuiltinMethod::InverseVolatility { .. },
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
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub factor_value_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub strict_binding_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratInputSnapshot {
    pub format_version: u16,
    pub request: StratRunRequest,
    pub research_scope_id: FactorResearchScopeId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub inputs: Vec<StratFactorInput>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub common_label_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub dates: Vec<TradingDate>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub instruments: Vec<InstrumentId>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub calendar_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum StratCommonLabelMissingReason {
    BindingIntersection {
        #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
        missing_binding_ordinals: Vec<u32>,
        #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
        ordered_source_reason_fingerprint: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratCommonLabel {
    pub format_version: u16,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec_string")]
    pub ordered_binding_fingerprints: Vec<String>,
    pub label_panel_version: StablePanelVersion,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub dates: Vec<TradingDate>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub instruments: Vec<InstrumentId>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub values: Vec<Option<f64>>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub missing: Vec<Option<StratCommonLabelMissingReason>>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub deterministic_fingerprint: String,
}

impl StratCommonLabel {
    pub fn derive(
        ordered_binding_fingerprints: Vec<String>,
        labels: &[alfars_data::FactorLabelEvidence],
    ) -> Result<Self, StratError> {
        if labels.len() < 2 || labels.len() != ordered_binding_fingerprints.len() {
            return Err(StratError::OwnerMismatch {
                detail: "common label requires every ordered strict binding".into(),
            });
        }
        let first = &labels[0];
        first.validate().map_err(|_| StratError::OwnerMismatch {
            detail: "first strict label owner is invalid".into(),
        })?;
        let cells = checked_mul(
            first.panel.dates.len(),
            first.panel.instruments.len(),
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
            label.validate().map_err(|_| StratError::OwnerMismatch {
                detail: "strict label owner is invalid".into(),
            })?;
            if label.panel.dates != first.panel.dates
                || label.panel.instruments != first.panel.instruments
                || label.source_input_version != first.source_input_version
            {
                return Err(StratError::OwnerMismatch {
                    detail: "strict labels do not share axes/panel version".into(),
                });
            }
        }
        for cell in 0..cells {
            let present = labels
                .iter()
                .enumerate()
                .filter_map(|(ordinal, label)| {
                    label.panel.values[cell].map(|value| (ordinal, value))
                })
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
                        label.panel.values[cell].is_none().then_some(ordinal as u32)
                    })
                    .collect::<Vec<_>>();
                let source = labels
                    .iter()
                    .enumerate()
                    .map(|(ordinal, label)| {
                        (
                            &ordered_binding_fingerprints[ordinal],
                            label.panel.missing[cell].as_ref(),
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
            label_panel_version: first.source_input_version.clone(),
            dates: first.panel.dates.clone(),
            instruments: first.panel.instruments.clone(),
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
                &self.label_panel_version,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StratStage {
    OwnerReplay,
    InputMaterialization,
    BuiltinFit,
    NativeTraining,
    ModelPersistence,
    SignalAssembly,
    OwnerEncoding,
    DiagComparison,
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
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub stage_peaks: Vec<StratStageAllocation>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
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
        // Completion keeps three benchmark signals and the selected subject
        // alive together for the one Diag comparison.
        let owner_replay_bytes = factor_bytes
            .checked_add(label_bytes)
            .and_then(|value| value.checked_add(signal_bytes.checked_mul(4)?))
            .and_then(|value| value.checked_add(STRAT_LOGICAL_STRUCTURAL_BYTES))
            .ok_or(StratError::ResourceLimit {
                requested: u64::MAX,
                limit: cap as u64,
                stage: StratStage::OwnerEncoding,
            })?;
        // This is an explicit logical upper bound for both the live typed
        // reference carrier and its JSON payload. Missing-label evidence can
        // name every release, so its per-cell allowance grows with F.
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
                let iterations = training.parameters["n_estimators"]
                    .parse::<usize>()
                    .expect("validated LightGBM iterations");
                let leaves = training.parameters["num_leaves"]
                    .parse::<usize>()
                    .expect("validated LightGBM leaves");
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
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub preparation_id: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub feature_release_ids: Vec<FactorReleaseId>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub dates: Vec<TradingDate>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub instruments: Vec<InstrumentId>,
    pub layout: StratTrainingLayout,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub factor_values: Vec<Option<f64>>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub factor_missing: Vec<Option<MissingReason>>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub labels: Vec<Option<f64>>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub label_missing: Vec<Option<StratCommonLabelMissingReason>>,
    pub fit_window: DateRange,
    pub inference_window: DateRange,
    pub training: LgbmTrainingDecl,
    pub resource_plan: StratResourcePlan,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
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
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub model_bytes: Vec<u8>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub predictions: Vec<Option<f64>>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub feature_importance: Vec<f64>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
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
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub preparation_id: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub package_version: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub producer_code_hash: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub windows: Vec<LgbmWindowArtifact>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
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
    pub fn validate_identity(&self) -> Result<(), StratError> {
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
        expected_windows: &[(DateRange, DateRange, usize)],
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
            let predictions = checked_mul(expected.2, instruments, StratStage::ModelPersistence)?;
            if window.ordinal != ordinal
                || window.training_window != expected.0
                || window.inference_window != expected.1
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
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub input_snapshot_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub ordered_release_decision_event_ids: Vec<DecisionEventId>,
    pub effective_date: TradingDate,
    pub supersedes: Option<SynthesisParamVersionId>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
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
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub preparation_id: String,
    pub request: StratRunRequest,
    pub research_scope_id: FactorResearchScopeId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub inputs: Vec<StratFactorInput>,
    pub parameter_version: Option<WeightVersion>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub model_versions: Vec<ModelVersion>,
    #[serde(
        default,
        deserialize_with = "alfars_core::resource::deserialize_option_string"
    )]
    pub model_artifact_fingerprint: Option<String>,
    pub signal: SignalValues,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub benchmark_comparison_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub deterministic_fingerprint: String,
}

impl StratRecord {
    pub fn as_signal_artifact_ref(&self) -> crate::SignalArtifactRef<'_> {
        crate::SignalArtifactRef {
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

/// Exact value-plane projection used internally by Lab after committed owner
/// replay. It deliberately carries no method-specific transformation.
#[derive(Debug, Clone, PartialEq)]
pub struct OwnerFactorPanel {
    pub release_id: FactorReleaseId,
    pub local_factor_id: alfars_expr::FactorId,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub values: Vec<Option<f64>>,
    pub missing: Vec<Option<MissingReason>>,
}

pub fn native_lightgbm_model_id() -> ModelId {
    ModelId::new(NATIVE_LGBM_MODEL_ID)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BuiltinMethod, synthesize_owner_builtin};
    use alfars_core::temporal::{Date, DateRange, TradingDate};
    use alfars_data::{StableCalendarVersion, StablePriceBasis};
    use alfars_expr::{FactorId, FactorReleaseId};

    #[test]
    fn strat_owner_synthesis_final_vec_reservation_is_fallible() {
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
        alfars_core::resource::fail_next_owner_reservation_for_test();
        let error = serde_json::from_slice::<StratOwnerSynthesisRecord>(&bytes)
            .expect_err("injected owner synthesis reservation must reject");
        assert!(error.to_string().contains("resource limit:"));
    }

    fn regression_owners() -> (
        Vec<OwnerFactorPanel>,
        StratCommonLabel,
        DateRange,
        DateRange,
    ) {
        let dates = (0..5).map(TradingDate::from_u64).collect::<Vec<_>>();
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
        let mut label = StratCommonLabel {
            format_version: STRAT_FORMAT_VERSION,
            ordered_binding_fingerprints: vec!["a".repeat(64), "b".repeat(64)],
            label_panel_version: StablePanelVersion {
                security_code_history: None,
                schema_version: "panel-version.v1".into(),
                market: "CN".into(),
                frequency_code: "1d".into(),
                fields: vec!["close".into(), "prev_close".into()],
                dates: dates.clone(),
                instruments: instruments.clone(),
                inputs: Vec::new(),
                as_of_micros: 0,
                calendar: StableCalendarVersion {
                    source_name: "published-cn-calendar".into(),
                    market: "CN".into(),
                    calendar_kind: "trading".into(),
                    version_code: "official".into(),
                    published_at_micros: 0,
                    rule_schema: "sse".into(),
                    content_fingerprint: "c".repeat(64),
                },
                universe: None,
                participation_fingerprint: None,
                price_basis: StablePriceBasis::Raw,
                methodology_version: None,
                fingerprint: "d".repeat(64),
            },
            dates,
            instruments,
            values: vec![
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
            ],
            missing: vec![None; 15],
            deterministic_fingerprint: String::new(),
        };
        label.deterministic_fingerprint = label.computed_fingerprint().unwrap();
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
            effective_date: TradingDate::from_u64(4),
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
        let windows = vec![(
            DateRange::new(Date::from_days(0), Date::from_days(1)).unwrap(),
            DateRange::new(Date::from_days(2), Date::from_days(2)).unwrap(),
            1,
        )];
        let series = LgbmArtifactSeries {
            format_version: 1,
            preparation_id: "p".into(),
            package_version: NATIVE_LGBM_PACKAGE_VERSION.into(),
            producer_code_hash: "test-build".into(),
            windows: vec![LgbmWindowArtifact {
                ordinal: 0,
                training_window: windows[0].0,
                inference_window: windows[0].1,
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
    fn strat_native_lightgbm_wire_producer_injection_rejected() {
        let mut wire = serde_json::to_value(training_decl()).unwrap();
        wire["producer_code_hash"] = serde_json::Value::String("caller-forged".into());
        let injected: LgbmTrainingDecl = serde_json::from_value(wire).unwrap();
        assert!(matches!(
            injected.validate_submission(),
            Err(StratError::OwnerMismatch { .. })
        ));
    }

    #[test]
    fn strat_lgbm_bundle_nested_tamper_rejected() {
        let training = training_decl();
        let windows = vec![(
            DateRange::new(Date::from_days(0), Date::from_days(1)).unwrap(),
            DateRange::new(Date::from_days(2), Date::from_days(2)).unwrap(),
            1,
        )];
        let mut series = LgbmArtifactSeries {
            format_version: 1,
            preparation_id: "p".into(),
            package_version: NATIVE_LGBM_PACKAGE_VERSION.into(),
            producer_code_hash: "test-build".into(),
            windows: vec![LgbmWindowArtifact {
                ordinal: 0,
                training_window: windows[0].0,
                inference_window: windows[0].1,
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
                        crate::MappingShape::ZScore,
                        None,
                        crate::SignConvention::AsIs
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
}
