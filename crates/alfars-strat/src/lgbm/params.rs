//! Native LightGBM training declarations, research hyperparameter overrides,
//! and typed JSON parameter builders (zero C-API / CR-082 warehouse deps).

use std::collections::BTreeMap;

use serde::de::{DeserializeSeed, Error as DeError, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Number, Value};

use crate::error::StratError;

pub const NATIVE_LGBM_PACKAGE_VERSION: &str = "lightgbm3-1.0.10/lightgbm3-sys-1.0.8/lightgbm-4.6.0";

fn native_lgbm_producer_code_hash() -> &'static str {
    alfars_core::provenance::git_hash()
}

fn invalid(detail: impl Into<String>) -> StratError {
    StratError::InvalidRequest {
        detail: detail.into(),
    }
}

struct BoundedStringSeed;

impl<'de> DeserializeSeed<'de> for BoundedStringSeed {
    type Value = String;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        String::deserialize(deserializer)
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LgbmTrainingDecl {
    pub cadence_days: usize,
    #[serde(deserialize_with = "deserialize_string_map")]
    pub parameters: BTreeMap<String, String>,
    pub seed: u64,
    pub num_threads: usize,
    pub histogram_pool_size_mb: usize,
    pub package_version: String,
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
            return Err(invalid("LightGBM typed declaration is incomplete"));
        }
        for key in self.parameters.keys() {
            if !KEYS.contains(&key.as_str()) {
                return Err(invalid(format!("unknown LightGBM parameter {key:?}")));
            }
        }
        for forbidden in [
            "seed",
            "num_threads",
            "histogram_pool_size",
            "force_row_wise",
        ] {
            if self.parameters.contains_key(forbidden) {
                return Err(invalid(format!(
                    "LightGBM parameter {forbidden:?} is typed elsewhere"
                )));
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
                return Err(invalid(format!(
                    "LightGBM {key} must be exactly {required}"
                )));
            }
        }
        let parse_usize = |key: &str| -> Result<usize, StratError> {
            self.parameters
                .get(key)
                .and_then(|value| value.parse::<usize>().ok())
                .ok_or_else(|| invalid(format!("LightGBM {key} must be usize")))
        };
        let parse_f64 = |key: &str| -> Result<f64, StratError> {
            self.parameters
                .get(key)
                .and_then(|value| value.parse::<f64>().ok())
                .filter(|value| value.is_finite())
                .ok_or_else(|| invalid(format!("LightGBM {key} must be finite f64")))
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
            return Err(invalid(
                "LightGBM parameters are outside the native safe-profile bounds",
            ));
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

fn typed_parameter(value: &str) -> Value {
    match value {
        "true" => Value::Bool(true),
        "false" => Value::Bool(false),
        _ => value
            .parse::<i64>()
            .map(Number::from)
            .map(Value::Number)
            .or_else(|_| {
                value
                    .parse::<f64>()
                    .ok()
                    .and_then(Number::from_f64)
                    .map(Value::Number)
                    .ok_or(())
            })
            .unwrap_or_else(|()| Value::String(value.to_string())),
    }
}

pub fn native_lightgbm_parameters(declaration: &LgbmTrainingDecl) -> Result<Value, StratError> {
    declaration.validate()?;
    if declaration.package_version != NATIVE_LGBM_PACKAGE_VERSION {
        return Err(invalid(format!(
            "native LightGBM package tuple must be {NATIVE_LGBM_PACKAGE_VERSION}"
        )));
    }
    // `lightgbm3::Dataset::from_slice` constructs the Dataset with LightGBM's
    // default bin mapper. Keeping max_bin at the official default avoids a
    // train-time Dataset/Booster parameter mismatch without using unsafe FFI.
    if declaration.parameters.get("max_bin").map(String::as_str) != Some("255") {
        return Err(invalid(
            "the safe lightgbm3 Dataset path requires max_bin=255",
        ));
    }
    let minimum_leaf = declaration
        .parameters
        .get("min_data_in_leaf")
        .and_then(|value| value.parse::<usize>().ok())
        .ok_or_else(|| invalid("min_data_in_leaf must be usize"))?;
    if minimum_leaf < 20 {
        return Err(invalid(
            "the safe lightgbm3 Dataset path requires min_data_in_leaf>=20",
        ));
    }

    let mut parameters = Map::new();
    for (key, value) in &declaration.parameters {
        let native_key = if key == "n_estimators" {
            "num_iterations"
        } else {
            key
        };
        parameters.insert(native_key.to_string(), typed_parameter(value));
    }
    parameters.insert("seed".into(), declaration.seed.into());
    parameters.insert(
        "num_threads".into(),
        (declaration.num_threads as u64).into(),
    );
    parameters.insert(
        "histogram_pool_size".into(),
        (declaration.histogram_pool_size_mb as u64).into(),
    );
    parameters.insert("verbosity".into(), (-1_i64).into());
    parameters.insert("device_type".into(), "cpu".into());
    parameters.insert("feature_pre_filter".into(), false.into());
    Ok(Value::Object(parameters))
}

/// Returns `true` when `objective` is a LightGBM multiclass objective requiring `num_class >= 3`.
pub(super) fn is_multiclass_objective(objective: &str) -> bool {
    matches!(objective, "multiclass" | "multiclassova")
}

/// Returns `true` when a normalized LightGBM objective or metric token selects a ranking mode
/// (`lambdarank`, `rank_xendcg` and aliases, `ndcg`, `map`, `mean_average_precision`), stripping
/// any `@k` cutoff suffix.
///
/// In LightGBM 4.6.0 (`lightgbm3-sys-1.0.8`), `LambdarankNDCG::Init` and `NDCGMetric::NDCGMetric`
/// unconditionally call `DCGCalculator::Init`, mutating unsynchronized process-global
/// `static std::vector<double>` buffers (`label_gain_`, `discount_`). Concurrent walk-forward
/// window training across Rayon threads (`window_workers > 1`) would trigger C++ data-race UB /
/// heap corruption; moreover, `alfars-strat` never passes query groups.
fn is_banned_ranking_token(raw: &str) -> bool {
    let head = raw.trim().split('@').next().unwrap_or("").trim();
    matches!(
        head.to_ascii_lowercase().as_str(),
        "lambdarank"
            | "rank_xendcg"
            | "xendcg"
            | "xe_ndcg"
            | "xe_ndcg_mart"
            | "xendcg_mart"
            | "ndcg"
            | "map"
            | "mean_average_precision"
    )
}

/// Configurable research-mode LightGBM parameters (AF-017 / AF-019).
/// Preserves exact `LgbmTrainingDecl` defaults when no overrides are given,
/// while supporting regularization/subsampling/learning-rate tuning and
/// skipping redundant model-string reload/re-prediction on research runs.
#[derive(Debug, Clone)]
pub struct ResearchLgbmParams {
    pub objective: String,
    pub metric: String,
    pub boosting_type: String,
    pub num_leaves: usize,
    pub max_depth: i32,
    pub learning_rate: f64,
    pub n_estimators: usize,
    pub min_data_in_leaf: usize,
    pub feature_fraction: f64,
    pub bagging_fraction: f64,
    pub bagging_freq: usize,
    pub lambda_l1: f64,
    pub lambda_l2: f64,
    pub max_bin: usize,
    pub deterministic: bool,
    pub force_col_wise: bool,
    pub seed: u64,
    pub num_threads: usize,
    pub histogram_pool_size_mb: usize,
    pub include_model_text: bool,
    /// AF-133: Number of classes (`>= 3`), required when `objective` is `"multiclass"` or `"multiclassova"`.
    pub num_class: Option<usize>,
    /// AF-133: Per-feature monotonicity constraints (`-1`, `0`, or `+1`), length must match `feature_count`.
    pub monotone_constraints: Option<Vec<i8>>,
}

impl ResearchLgbmParams {
    pub fn defaults(n_estimators: usize) -> Self {
        Self {
            objective: "regression".into(),
            metric: "l2".into(),
            boosting_type: "gbdt".into(),
            num_leaves: 7,
            max_depth: 3,
            learning_rate: 0.05,
            n_estimators,
            min_data_in_leaf: 20,
            feature_fraction: 1.0,
            bagging_fraction: 1.0,
            bagging_freq: 0,
            lambda_l1: 0.0,
            lambda_l2: 0.0,
            max_bin: 255,
            deterministic: true,
            force_col_wise: true,
            seed: 17,
            num_threads: 1,
            histogram_pool_size_mb: 32,
            include_model_text: false,
            num_class: None,
            monotone_constraints: None,
        }
    }

    pub fn apply_overrides(
        &mut self,
        overrides: &BTreeMap<String, String>,
    ) -> Result<(), StratError> {
        let mut bagging_freq_explicit = false;
        let mut metric_explicit = false;
        for (raw_key, val) in overrides {
            let key = match raw_key.as_str() {
                "min_child_samples" => "min_data_in_leaf",
                "colsample_bytree" => "feature_fraction",
                "subsample" => "bagging_fraction",
                "subsample_freq" => "bagging_freq",
                "reg_alpha" => "lambda_l1",
                "reg_lambda" => "lambda_l2",
                "random_state" => "seed",
                "num_iterations" => "n_estimators",
                other => other,
            };
            match key {
                "objective" => self.objective = val.clone(),
                "metric" => {
                    self.metric = val.clone();
                    metric_explicit = true;
                }
                "boosting_type" => self.boosting_type = val.clone(),
                "num_leaves" => {
                    self.num_leaves = val
                        .parse::<usize>()
                        .map_err(|_| invalid(format!("num_leaves must be usize (got {val:?})")))?;
                }
                "max_depth" => {
                    self.max_depth = val
                        .parse::<i32>()
                        .map_err(|_| invalid(format!("max_depth must be i32 (got {val:?})")))?;
                }
                "learning_rate" => {
                    self.learning_rate = val
                        .parse::<f64>()
                        .map_err(|_| invalid(format!("learning_rate must be f64 (got {val:?})")))?;
                }
                "n_estimators" => {
                    self.n_estimators = val.parse::<usize>().map_err(|_| {
                        invalid(format!("n_estimators must be usize (got {val:?})"))
                    })?;
                }
                "min_data_in_leaf" => {
                    self.min_data_in_leaf = val.parse::<usize>().map_err(|_| {
                        invalid(format!("min_data_in_leaf must be usize (got {val:?})"))
                    })?;
                }
                "feature_fraction" => {
                    self.feature_fraction = val.parse::<f64>().map_err(|_| {
                        invalid(format!("feature_fraction must be f64 (got {val:?})"))
                    })?;
                }
                "bagging_fraction" => {
                    self.bagging_fraction = val.parse::<f64>().map_err(|_| {
                        invalid(format!("bagging_fraction must be f64 (got {val:?})"))
                    })?;
                }
                "bagging_freq" => {
                    self.bagging_freq = val.parse::<usize>().map_err(|_| {
                        invalid(format!("bagging_freq must be usize (got {val:?})"))
                    })?;
                    bagging_freq_explicit = true;
                }
                "lambda_l1" => {
                    self.lambda_l1 = val
                        .parse::<f64>()
                        .map_err(|_| invalid(format!("lambda_l1 must be f64 (got {val:?})")))?;
                }
                "lambda_l2" => {
                    self.lambda_l2 = val
                        .parse::<f64>()
                        .map_err(|_| invalid(format!("lambda_l2 must be f64 (got {val:?})")))?;
                }
                "max_bin" => {
                    self.max_bin = val
                        .parse::<usize>()
                        .map_err(|_| invalid(format!("max_bin must be usize (got {val:?})")))?;
                }
                "deterministic" => {
                    self.deterministic = match val.as_str() {
                        "true" | "True" | "1" => true,
                        "false" | "False" | "0" => false,
                        _ => {
                            return Err(invalid(format!(
                                "deterministic must be bool (got {val:?})"
                            )));
                        }
                    };
                }
                "force_col_wise" => {
                    self.force_col_wise = match val.as_str() {
                        "true" | "True" | "1" => true,
                        "false" | "False" | "0" => false,
                        _ => {
                            return Err(invalid(format!(
                                "force_col_wise must be bool (got {val:?})"
                            )));
                        }
                    };
                }
                "seed" => {
                    self.seed = val
                        .parse::<u64>()
                        .map_err(|_| invalid(format!("seed must be u64 (got {val:?})")))?;
                }
                "num_threads" => {
                    self.num_threads = val
                        .parse::<usize>()
                        .map_err(|_| invalid(format!("num_threads must be usize (got {val:?})")))?;
                }
                "histogram_pool_size" => {
                    self.histogram_pool_size_mb = val.parse::<usize>().map_err(|_| {
                        invalid(format!("histogram_pool_size must be usize (got {val:?})"))
                    })?;
                }
                "num_class" => {
                    let k = val
                        .parse::<usize>()
                        .map_err(|_| invalid(format!("num_class must be usize (got {val:?})")))?;
                    self.num_class = Some(k);
                }
                "monotone_constraints" => {
                    let trimmed = val
                        .trim()
                        .trim_start_matches('[')
                        .trim_end_matches(']')
                        .trim();
                    if trimmed.is_empty() {
                        self.monotone_constraints = None;
                    } else {
                        let mut parsed = Vec::new();
                        for tok in trimmed.split(',') {
                            let t = tok.trim();
                            let v = t.parse::<i8>().map_err(|_| {
                                invalid(format!(
                                    "monotone_constraints entries must be -1, 0, or 1 (got {t:?})"
                                ))
                            })?;
                            parsed.push(v);
                        }
                        self.monotone_constraints = Some(parsed);
                    }
                }
                other => {
                    return Err(invalid(format!("unsupported LightGBM parameter {other:?}")));
                }
            }
        }
        // AF-133: Multiclass objectives default to `multi_logloss` when metric is not explicitly set.
        if !metric_explicit && is_multiclass_objective(&self.objective) && self.metric == "l2" {
            self.metric = "multi_logloss".into();
        }
        self.validate()?;
        // AF-105: LightGBM silently ignores `bagging_fraction < 1.0` when `bagging_freq == 0`.
        // Automatically enable bagging every iteration (`bagging_freq = 1`) unless the caller
        // explicitly provided `bagging_freq` / `subsample_freq` (or `bagging_freq` is already > 0).
        if !bagging_freq_explicit && self.bagging_freq == 0 && self.bagging_fraction < 1.0 {
            self.bagging_freq = 1;
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), StratError> {
        if !matches!(self.boosting_type.as_str(), "gbdt" | "dart" | "goss" | "rf") {
            return Err(invalid(format!(
                "LightGBM boosting_type {:?} is unsupported (expected 'gbdt', 'dart', 'goss', or 'rf')",
                self.boosting_type
            )));
        }
        if self.objective.is_empty()
            || !self
                .objective
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err(invalid(format!(
                "LightGBM objective {:?} must be non-empty and contain only [A-Za-z0-9_]",
                self.objective
            )));
        }
        if is_banned_ranking_token(&self.objective) {
            return Err(invalid(format!(
                "LightGBM ranking objective {:?} is unsupported (no query groups and LightGBM C++ DCGCalculator global state is not thread-safe)",
                self.objective
            )));
        }
        if self.metric.is_empty()
            || !self
                .metric
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b',')
            || self.metric.split(',').any(str::is_empty)
        {
            return Err(invalid(format!(
                "LightGBM metric {:?} must be non-empty comma-separated [A-Za-z0-9_] tokens",
                self.metric
            )));
        }
        for token in self.metric.split(',') {
            if is_banned_ranking_token(token) {
                return Err(invalid(format!(
                    "LightGBM ranking metric token {token:?} in {:?} is unsupported (no query groups and LightGBM C++ DCGCalculator global state is not thread-safe)",
                    self.metric
                )));
            }
        }
        if !(2..=131_072).contains(&self.num_leaves) {
            return Err(invalid(format!(
                "LightGBM num_leaves must be in [2, 131072] (got {})",
                self.num_leaves
            )));
        }
        if self.max_depth < -1 || self.max_depth == 0 || self.max_depth > 64 {
            return Err(invalid(format!(
                "LightGBM max_depth must be -1 or in [1, 64] (got {})",
                self.max_depth
            )));
        }
        if !self.learning_rate.is_finite()
            || !(0.0 < self.learning_rate && self.learning_rate <= 1.0)
        {
            return Err(invalid(format!(
                "LightGBM learning_rate must be in (0, 1] (got {})",
                self.learning_rate
            )));
        }
        if !(1..=10_000).contains(&self.n_estimators) {
            return Err(invalid(format!(
                "LightGBM n_estimators must be in [1, 10000] (got {})",
                self.n_estimators
            )));
        }
        if self.min_data_in_leaf == 0 {
            return Err(invalid("LightGBM min_data_in_leaf must be >= 1"));
        }
        if !self.feature_fraction.is_finite()
            || !(0.0 < self.feature_fraction && self.feature_fraction <= 1.0)
        {
            return Err(invalid(format!(
                "LightGBM feature_fraction must be in (0, 1] (got {})",
                self.feature_fraction
            )));
        }
        if !self.bagging_fraction.is_finite()
            || !(0.0 < self.bagging_fraction && self.bagging_fraction <= 1.0)
        {
            return Err(invalid(format!(
                "LightGBM bagging_fraction must be in (0, 1] (got {})",
                self.bagging_fraction
            )));
        }
        if !self.lambda_l1.is_finite() || self.lambda_l1 < 0.0 {
            return Err(invalid("LightGBM lambda_l1 must be finite and >= 0"));
        }
        if !self.lambda_l2.is_finite() || self.lambda_l2 < 0.0 {
            return Err(invalid("LightGBM lambda_l2 must be finite and >= 0"));
        }
        if self.max_bin != 255 {
            return Err(invalid(
                "the safe lightgbm3 Dataset path requires max_bin=255",
            ));
        }
        if self.num_threads == 0 || self.num_threads > i32::MAX as usize {
            return Err(invalid(format!(
                "LightGBM num_threads must be in [1, {}] (got {})",
                i32::MAX,
                self.num_threads
            )));
        }
        if is_multiclass_objective(&self.objective) {
            match self.num_class {
                Some(k) if k >= 3 => {}
                Some(k) => {
                    return Err(invalid(format!(
                        "LightGBM num_class must be >= 3 for objective {:?} (got {k})",
                        self.objective
                    )));
                }
                None => {
                    return Err(invalid(format!(
                        "LightGBM objective {:?} requires num_class >= 3",
                        self.objective
                    )));
                }
            }
        } else if let Some(k) = self.num_class {
            if k < 3 {
                return Err(invalid(format!(
                    "LightGBM num_class must be >= 3 (got {k})"
                )));
            }
            return Err(invalid(format!(
                "LightGBM num_class is only supported for multiclass/multiclassova objectives (got objective {:?})",
                self.objective
            )));
        }
        if let Some(ref mc) = self.monotone_constraints {
            if mc.is_empty() {
                return Err(invalid(
                    "LightGBM monotone_constraints must not be empty when specified",
                ));
            }
            for (idx, &v) in mc.iter().enumerate() {
                if !(-1..=1).contains(&v) {
                    return Err(invalid(format!(
                        "LightGBM monotone_constraints[{idx}] must be in {{-1, 0, 1}} (got {v})"
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn to_json(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("objective".into(), serde_json::json!(self.objective));
        obj.insert("metric".into(), serde_json::json!(self.metric));
        obj.insert(
            "boosting_type".into(),
            serde_json::json!(self.boosting_type),
        );
        obj.insert("num_leaves".into(), serde_json::json!(self.num_leaves));
        obj.insert("max_depth".into(), serde_json::json!(self.max_depth));
        obj.insert(
            "learning_rate".into(),
            serde_json::json!(self.learning_rate),
        );
        obj.insert(
            "num_iterations".into(),
            serde_json::json!(self.n_estimators),
        );
        obj.insert(
            "min_data_in_leaf".into(),
            serde_json::json!(self.min_data_in_leaf),
        );
        obj.insert(
            "feature_fraction".into(),
            serde_json::json!(self.feature_fraction),
        );
        obj.insert(
            "bagging_fraction".into(),
            serde_json::json!(self.bagging_fraction),
        );
        obj.insert("bagging_freq".into(), serde_json::json!(self.bagging_freq));
        obj.insert("lambda_l1".into(), serde_json::json!(self.lambda_l1));
        obj.insert("lambda_l2".into(), serde_json::json!(self.lambda_l2));
        obj.insert("max_bin".into(), serde_json::json!(self.max_bin));
        obj.insert(
            "deterministic".into(),
            serde_json::json!(self.deterministic),
        );
        obj.insert(
            "force_col_wise".into(),
            serde_json::json!(self.force_col_wise),
        );
        obj.insert("seed".into(), serde_json::json!(self.seed));
        obj.insert("num_threads".into(), serde_json::json!(self.num_threads));
        obj.insert(
            "histogram_pool_size".into(),
            serde_json::json!(self.histogram_pool_size_mb),
        );
        obj.insert("verbosity".into(), serde_json::json!(-1));
        obj.insert("device_type".into(), serde_json::json!("cpu"));
        obj.insert("feature_pre_filter".into(), serde_json::json!(false));
        if let Some(k) = self.num_class {
            obj.insert("num_class".into(), serde_json::json!(k));
        }
        if let Some(ref mc) = self.monotone_constraints {
            obj.insert("monotone_constraints".into(), serde_json::json!(mc));
        }
        Value::Object(obj)
    }

    /// Build the parameter object passed to `lightgbm3::Booster::train`.
    ///
    /// Note: `lightgbm3` formats each key/value as `format!("{k}={v}")`, so a JSON array
    /// `[1,-1]` would pass literal brackets `[1,-1]` to LightGBM C++ (`StringToArray<int8_t>`),
    /// which only strips quotation symbols and splits on `,`. Emitting `"1,-1"` ensures
    /// LightGBM C++ parses and strictly enforces `monotone_constraints`.
    pub(super) fn to_booster_json(&self) -> Value {
        let mut json = self.to_json();
        if let Some(ref mc) = self.monotone_constraints
            && let Some(obj) = json.as_object_mut()
        {
            let csv = mc
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(",");
            obj.insert("monotone_constraints".into(), Value::String(csv));
        }
        json
    }
}

/// Parsed representation of `monotone_constraints` from declarative JSON or Python inputs (`AF-133`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedMonotoneConstraints {
    Positional(Vec<i8>),
    Named(BTreeMap<String, i8>),
}

/// Resolve positional or named monotone constraints against ordered `feature_names`.
///
/// Rejects specifying both `positional` and `named`, rejects empty constraints, validates
/// every sign in `{-1, 0, 1}`, checks positional length == `feature_names.len()`, rejects
/// unknown named feature keys (defaulting unspecified features to `0`), and returns
/// `Ok(None)` when no non-zero constraint is active.
pub fn resolve_lgbm_monotone_constraints(
    feature_names: &[String],
    positional: Option<&[i8]>,
    named: Option<&BTreeMap<String, i8>>,
) -> Result<Option<Vec<i8>>, StratError> {
    if positional.is_some() && named.is_some() {
        return Err(invalid(
            "pass monotone_constraints either via ResearchLgbmOptions.monotone_constraints or lgbm_params['monotone_constraints'], not both",
        ));
    }
    if let Some(map) = named {
        if map.is_empty() {
            return Err(invalid(
                "LightGBM monotone_constraints map must not be empty when specified",
            ));
        }
        let mut resolved = vec![0_i8; feature_names.len()];
        for (name, &dir) in map {
            if !(-1..=1).contains(&dir) {
                return Err(invalid(format!(
                    "LightGBM monotone_constraints[{name:?}] must be in {{-1, 0, 1}} (got {dir})"
                )));
            }
            let mut matched = false;
            for (idx, fname) in feature_names.iter().enumerate() {
                if fname == name {
                    resolved[idx] = dir;
                    matched = true;
                }
            }
            if !matched {
                return Err(invalid(format!(
                    "LightGBM monotone_constraints references unknown feature {name:?} (available: {feature_names:?})"
                )));
            }
        }
        return Ok(resolved.iter().any(|&v| v != 0).then_some(resolved));
    }
    if let Some(pos) = positional {
        if pos.is_empty() {
            return Err(invalid(
                "LightGBM monotone_constraints must not be empty when specified",
            ));
        }
        if pos.len() != feature_names.len() {
            return Err(invalid(format!(
                "LightGBM monotone_constraints length {} != feature count {}",
                pos.len(),
                feature_names.len()
            )));
        }
        for (idx, &dir) in pos.iter().enumerate() {
            if !(-1..=1).contains(&dir) {
                return Err(invalid(format!(
                    "LightGBM monotone_constraints[{idx}] must be in {{-1, 0, 1}} (got {dir})"
                )));
            }
        }
        return Ok(pos.iter().any(|&v| v != 0).then_some(pos.to_vec()));
    }
    Ok(None)
}

/// Parse monotone constraints from a JSON `Value` (mapping, array, CSV string, or null).
pub fn parse_monotone_from_json_value(
    value: &Value,
) -> Result<Option<ParsedMonotoneConstraints>, StratError> {
    match value {
        Value::Null => Ok(None),
        Value::Object(obj) => {
            let mut map = BTreeMap::new();
            for (k, v) in obj {
                let raw = v.as_i64().ok_or_else(|| {
                    invalid(format!(
                        "monotone_constraints[{k:?}] must be an integer in {{-1, 0, 1}} (got {v})"
                    ))
                })?;
                if raw != -1 && raw != 0 && raw != 1 {
                    return Err(invalid(format!(
                        "monotone_constraints[{k:?}] must be -1, 0, or 1 (got {raw})"
                    )));
                }
                map.insert(k.clone(), raw as i8);
            }
            Ok(Some(ParsedMonotoneConstraints::Named(map)))
        }
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for (i, v) in arr.iter().enumerate() {
                let raw = v.as_i64().ok_or_else(|| {
                    invalid(format!(
                        "monotone_constraints[{i}] must be an integer in {{-1, 0, 1}} (got {v})"
                    ))
                })?;
                if raw != -1 && raw != 0 && raw != 1 {
                    return Err(invalid(format!(
                        "monotone_constraints[{i}] must be -1, 0, or 1 (got {raw})"
                    )));
                }
                out.push(raw as i8);
            }
            Ok(Some(ParsedMonotoneConstraints::Positional(out)))
        }
        Value::String(s) => {
            let trimmed = s
                .trim()
                .trim_start_matches(['[', '('])
                .trim_end_matches([']', ')'])
                .trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            let mut out = Vec::new();
            for part in trimmed.split(',') {
                let raw: i64 = part.trim().parse().map_err(|_| {
                    invalid(format!(
                        "monotone_constraints string entry {part:?} must be -1, 0, or 1"
                    ))
                })?;
                if raw != -1 && raw != 0 && raw != 1 {
                    return Err(invalid(format!(
                        "monotone_constraints value must be -1, 0, or 1 (got {raw})"
                    )));
                }
                out.push(raw as i8);
            }
            Ok(Some(ParsedMonotoneConstraints::Positional(out)))
        }
        other => Err(invalid(format!(
            "monotone_constraints must be a mapping or sequence of -1/0/1 (got {other})"
        ))),
    }
}

/// Canonicalize [`ParsedMonotoneConstraints`] back into a JSON `Value` (object or array).
pub fn monotone_to_json_value(constraints: &ParsedMonotoneConstraints) -> Value {
    match constraints {
        ParsedMonotoneConstraints::Named(map) => {
            let mut obj = Map::new();
            for (k, &v) in map {
                obj.insert(k.clone(), Value::Number(i64::from(v).into()));
            }
            Value::Object(obj)
        }
        ParsedMonotoneConstraints::Positional(vec) => Value::Array(
            vec.iter()
                .map(|&v| Value::Number(i64::from(v).into()))
                .collect(),
        ),
    }
}

/// Convert JSON `lgbm_params` entries into the string-keyed parameter map consumed by
/// [`ResearchLgbmParams::apply_overrides`].
///
/// Formats `monotone_constraints` arrays as CSV (`"1,0,-1"`), skips `Value::Null` entries,
/// and rejects nested JSON objects.
pub fn json_lgbm_params_to_string_map(
    params: &BTreeMap<String, Value>,
) -> Result<BTreeMap<String, String>, StratError> {
    let mut out = BTreeMap::new();
    for (k, v) in params {
        match v {
            Value::Null => {}
            Value::Bool(b) => {
                out.insert(k.clone(), if *b { "true" } else { "false" }.to_string());
            }
            Value::Number(n) => {
                out.insert(k.clone(), n.to_string());
            }
            Value::String(s) => {
                out.insert(k.clone(), s.clone());
            }
            Value::Array(arr) => {
                if k == "monotone_constraints" {
                    if let Some(ParsedMonotoneConstraints::Positional(vec)) =
                        parse_monotone_from_json_value(v)?
                    {
                        let csv = vec.iter().map(i8::to_string).collect::<Vec<_>>().join(",");
                        out.insert(k.clone(), csv);
                    }
                } else {
                    let mut parts = Vec::with_capacity(arr.len());
                    for (idx, item) in arr.iter().enumerate() {
                        match item {
                            Value::Bool(b) => parts.push(if *b { "true" } else { "false" }.into()),
                            Value::Number(n) => parts.push(n.to_string()),
                            Value::String(s) => parts.push(s.clone()),
                            other => {
                                return Err(invalid(format!(
                                    "LightGBM parameter {k:?}[{idx}] must be a scalar JSON value (got {other})"
                                )));
                            }
                        }
                    }
                    out.insert(k.clone(), parts.join(","));
                }
            }
            Value::Object(_) => {
                return Err(invalid(format!(
                    "LightGBM parameter {k:?} cannot be a nested JSON object"
                )));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn declaration() -> LgbmTrainingDecl {
        LgbmTrainingDecl {
            cadence_days: 5,
            parameters: BTreeMap::from([
                ("objective".into(), "regression".into()),
                ("metric".into(), "l2".into()),
                ("boosting_type".into(), "gbdt".into()),
                ("num_leaves".into(), "7".into()),
                ("max_depth".into(), "3".into()),
                ("learning_rate".into(), "0.05".into()),
                ("n_estimators".into(), "4".into()),
                ("min_data_in_leaf".into(), "20".into()),
                ("feature_fraction".into(), "1.0".into()),
                ("bagging_fraction".into(), "1.0".into()),
                ("bagging_freq".into(), "0".into()),
                ("lambda_l1".into(), "0.0".into()),
                ("lambda_l2".into(), "0.0".into()),
                ("max_bin".into(), "255".into()),
                ("deterministic".into(), "true".into()),
                ("force_col_wise".into(), "true".into()),
            ]),
            seed: 17,
            num_threads: 1,
            histogram_pool_size_mb: 32,
            package_version: NATIVE_LGBM_PACKAGE_VERSION.into(),
            producer_code_hash: "native-test-build".into(),
            max_model_bytes_per_window: 4 * 1024 * 1024,
            max_artifact_series_bytes: 32 * 1024 * 1024,
        }
    }

    #[test]
    fn strat_lightgbm3_dependency_tuple_exact() {
        let manifest = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.toml"));
        let lock = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.lock"));
        assert!(
            manifest.contains("lightgbm3 = { version = \"=1.0.10\", default-features = false }")
        );
        assert!(lock.contains("name = \"lightgbm3\"\nversion = \"1.0.10\""));
        assert!(lock.contains("name = \"lightgbm3-sys\"\nversion = \"1.0.8\""));
        assert!(
            manifest.contains("lightgbm3-sys = { version = \"=1.0.8\", default-features = false }")
        );
        assert_eq!(
            NATIVE_LGBM_PACKAGE_VERSION,
            "lightgbm3-1.0.10/lightgbm3-sys-1.0.8/lightgbm-4.6.0"
        );
    }

    #[test]
    fn strat_native_lightgbm_parameter_allowlist_exact() {
        let valid = declaration();
        valid.validate().unwrap();
        let mut unknown = valid.clone();
        unknown.parameters.insert("device".into(), "gpu".into());
        assert!(unknown.validate().is_err());
        let mut unsafe_bins = valid.clone();
        unsafe_bins.parameters.insert("max_bin".into(), "63".into());
        assert!(unsafe_bins.validate().is_err());
    }

    #[test]
    fn strat_native_lightgbm_wire_producer_injection_rejected() {
        let mut wire = serde_json::to_value(declaration()).unwrap();
        wire["producer_code_hash"] = Value::String("caller-forged".into());
        let injected: LgbmTrainingDecl = serde_json::from_value(wire).unwrap();
        assert!(matches!(
            injected.validate_submission(),
            Err(StratError::OwnerMismatch { .. })
        ));
    }

    #[test]
    fn strat_native_lightgbm_single_task_thread_exact() {
        let parameters = native_lightgbm_parameters(&declaration()).unwrap();
        assert_eq!(parameters["num_threads"], 1);
        assert_eq!(parameters["deterministic"], true);
        assert_eq!(parameters["force_col_wise"], true);
        assert_eq!(parameters["device_type"], "cpu");
    }

    #[test]
    fn af105_subsample_auto_enables_bagging_freq_unless_explicit() {
        let mut p1 = ResearchLgbmParams::defaults(20);
        p1.apply_overrides(&BTreeMap::from([("subsample".into(), "0.8".into())]))
            .unwrap();
        assert_eq!(p1.bagging_fraction, 0.8);
        assert_eq!(p1.bagging_freq, 1);
        assert_eq!(p1.to_json()["bagging_fraction"], 0.8);
        assert_eq!(p1.to_json()["bagging_freq"], 1);

        let mut p1b = ResearchLgbmParams::defaults(20);
        p1b.apply_overrides(&BTreeMap::from([(
            "bagging_fraction".into(),
            "0.75".into(),
        )]))
        .unwrap();
        assert_eq!(p1b.bagging_fraction, 0.75);
        assert_eq!(p1b.bagging_freq, 1);

        let mut p2 = ResearchLgbmParams::defaults(20);
        p2.apply_overrides(&BTreeMap::from([
            ("bagging_fraction".into(), "0.7".into()),
            ("bagging_freq".into(), "5".into()),
        ]))
        .unwrap();
        assert_eq!(p2.bagging_fraction, 0.7);
        assert_eq!(p2.bagging_freq, 5);

        let mut p3 = ResearchLgbmParams::defaults(20);
        p3.apply_overrides(&BTreeMap::from([
            ("subsample".into(), "0.8".into()),
            ("subsample_freq".into(), "0".into()),
        ]))
        .unwrap();
        assert_eq!(p3.bagging_fraction, 0.8);
        assert_eq!(p3.bagging_freq, 0);

        let mut p3b = ResearchLgbmParams::defaults(20);
        p3b.apply_overrides(&BTreeMap::from([
            ("bagging_fraction".into(), "0.8".into()),
            ("bagging_freq".into(), "0".into()),
        ]))
        .unwrap();
        assert_eq!(p3b.bagging_fraction, 0.8);
        assert_eq!(p3b.bagging_freq, 0);

        let mut p4 = ResearchLgbmParams::defaults(20);
        p4.apply_overrides(&BTreeMap::from([("subsample".into(), "1.0".into())]))
            .unwrap();
        assert_eq!(p4.bagging_fraction, 1.0);
        assert_eq!(p4.bagging_freq, 0);

        let mut p4b = ResearchLgbmParams::defaults(20);
        p4b.apply_overrides(&BTreeMap::new()).unwrap();
        assert_eq!(p4b.bagging_fraction, 1.0);
        assert_eq!(p4b.bagging_freq, 0);

        let mut p_invalid = ResearchLgbmParams::defaults(20);
        assert!(matches!(
            p_invalid.apply_overrides(&BTreeMap::from([("subsample".into(), "0.0".into())])),
            Err(StratError::InvalidRequest { .. })
        ));
    }

    #[test]
    fn dcg_calculator_ranking_objectives_and_metrics_rejected_fail_closed() {
        // Ranking objectives (including case variants and LightGBM 4.6.0 aliases) must fail closed.
        for bad_obj in [
            "lambdarank",
            "LambdaRank",
            "rank_xendcg",
            "xendcg",
            "xe_ndcg",
            "xe_ndcg_mart",
            "xendcg_mart",
            "ndcg",
            "map",
        ] {
            let mut p = ResearchLgbmParams::defaults(10);
            p.objective = bad_obj.into();
            assert!(
                matches!(p.validate(), Err(StratError::InvalidRequest { .. })),
                "expected ranking objective {bad_obj:?} to be rejected"
            );
            let mut p_override = ResearchLgbmParams::defaults(10);
            assert!(
                matches!(
                    p_override
                        .apply_overrides(&BTreeMap::from([("objective".into(), bad_obj.into())])),
                    Err(StratError::InvalidRequest { .. })
                ),
                "expected ranking objective override {bad_obj:?} to be rejected"
            );
        }

        // Single-token, @k-suffixed, and multi-token ranking metrics must fail closed.
        for bad_metric in [
            "ndcg",
            "NDCG",
            "ndcg@5",
            "ndcg@1,3,5",
            "rmse,ndcg",
            "l2, ndcg@5",
            "l2 ndcg@10",
            "map",
            "MAP@10",
            "rmse,map@5",
            "mean_average_precision",
            "rmse, mean_average_precision@5",
            "lambdarank",
            "rank_xendcg",
            "xendcg",
            "xe_ndcg_mart",
        ] {
            let mut p = ResearchLgbmParams::defaults(10);
            p.metric = bad_metric.into();
            assert!(
                matches!(p.validate(), Err(StratError::InvalidRequest { .. })),
                "expected ranking metric {bad_metric:?} to be rejected"
            );
        }

        // Strict production LgbmTrainingDecl also rejects ranking objective/metric.
        let mut decl_obj = declaration();
        decl_obj
            .parameters
            .insert("objective".into(), "lambdarank".into());
        assert!(matches!(
            decl_obj.validate(),
            Err(StratError::InvalidRequest { .. })
        ));
        let mut decl_metric = declaration();
        decl_metric
            .parameters
            .insert("metric".into(), "ndcg".into());
        assert!(matches!(
            decl_metric.validate(),
            Err(StratError::InvalidRequest { .. })
        ));

        // Valid regression, binary, and multiclass objectives & metrics continue to pass
        // (including `mape`, which shares the `map` prefix but is a regression metric).
        for (obj, metric, num_class) in [
            ("regression", "l2", None),
            ("regression", "rmse", None),
            ("regression", "rmse,mae", None),
            ("huber", "l2", None),
            ("l1", "mae", None),
            ("mape", "mape", None),
            ("binary", "binary_logloss", None),
            ("multiclass", "multi_logloss", Some(3)),
            ("multiclassova", "multi_error", Some(4)),
        ] {
            let mut p = ResearchLgbmParams::defaults(10);
            p.objective = obj.into();
            p.metric = metric.into();
            p.num_class = num_class;
            assert!(
                p.validate().is_ok(),
                "expected valid ({obj:?}, {metric:?}, {num_class:?}) to pass, got {:?}",
                p.validate()
            );
        }
    }

    #[test]
    fn monotone_and_json_lgbm_param_resolvers_exact() {
        let features = vec![
            "f_pos".to_string(),
            "f_zero".to_string(),
            "f_neg".to_string(),
        ];

        // Named resolution: unspecified features default to 0
        let named = BTreeMap::from([("f_pos".to_string(), 1_i8), ("f_neg".to_string(), -1_i8)]);
        assert_eq!(
            resolve_lgbm_monotone_constraints(&features, None, Some(&named)).unwrap(),
            Some(vec![1, 0, -1])
        );
        // All-zero constraints normalize to None
        let all_zero = BTreeMap::from([("f_pos".to_string(), 0_i8)]);
        assert_eq!(
            resolve_lgbm_monotone_constraints(&features, None, Some(&all_zero)).unwrap(),
            None
        );
        // Positional resolution
        assert_eq!(
            resolve_lgbm_monotone_constraints(&features, Some(&[1, 0, -1]), None).unwrap(),
            Some(vec![1, 0, -1])
        );
        // Reject specifying both, unknown feature, wrong length, out-of-range, empty
        assert!(
            resolve_lgbm_monotone_constraints(&features, Some(&[1, 0, -1]), Some(&named)).is_err()
        );
        let bad_key = BTreeMap::from([("missing".to_string(), 1_i8)]);
        assert!(resolve_lgbm_monotone_constraints(&features, None, Some(&bad_key)).is_err());
        assert!(resolve_lgbm_monotone_constraints(&features, Some(&[1, -1]), None).is_err());
        assert!(resolve_lgbm_monotone_constraints(&features, Some(&[2, 0, 0]), None).is_err());
        assert!(resolve_lgbm_monotone_constraints(&features, Some(&[]), None).is_err());

        // JSON parse + canonical roundtrip
        let parsed_obj =
            parse_monotone_from_json_value(&serde_json::json!({"f_pos": 1, "f_neg": -1}))
                .unwrap()
                .unwrap();
        assert_eq!(parsed_obj, ParsedMonotoneConstraints::Named(named));
        assert_eq!(
            monotone_to_json_value(&parsed_obj),
            serde_json::json!({"f_pos": 1, "f_neg": -1})
        );

        let parsed_arr = parse_monotone_from_json_value(&serde_json::json!([1, 0, -1]))
            .unwrap()
            .unwrap();
        assert_eq!(
            parsed_arr,
            ParsedMonotoneConstraints::Positional(vec![1, 0, -1])
        );
        assert_eq!(
            monotone_to_json_value(&parsed_arr),
            serde_json::json!([1, 0, -1])
        );

        assert_eq!(
            parse_monotone_from_json_value(&serde_json::json!("(1, 0, -1)")).unwrap(),
            Some(ParsedMonotoneConstraints::Positional(vec![1, 0, -1]))
        );
        assert_eq!(parse_monotone_from_json_value(&Value::Null).unwrap(), None);
        assert_eq!(
            parse_monotone_from_json_value(&serde_json::json!("   ")).unwrap(),
            None
        );
        assert!(parse_monotone_from_json_value(&serde_json::json!([true])).is_err());
        assert!(parse_monotone_from_json_value(&serde_json::json!([1.5])).is_err());
        assert!(parse_monotone_from_json_value(&serde_json::json!([2])).is_err());

        // JSON params -> string map
        let raw_params = BTreeMap::from([
            ("num_leaves".to_string(), serde_json::json!(15)),
            ("learning_rate".to_string(), serde_json::json!(0.03)),
            ("deterministic".to_string(), serde_json::json!(true)),
            ("ignored_null".to_string(), Value::Null),
            (
                "monotone_constraints".to_string(),
                serde_json::json!([1, 0, -1]),
            ),
        ]);
        let str_map = json_lgbm_params_to_string_map(&raw_params).unwrap();
        assert_eq!(str_map.get("num_leaves").map(String::as_str), Some("15"));
        assert_eq!(
            str_map.get("learning_rate").map(String::as_str),
            Some("0.03")
        );
        assert_eq!(
            str_map.get("deterministic").map(String::as_str),
            Some("true")
        );
        assert!(!str_map.contains_key("ignored_null"));
        assert_eq!(
            str_map.get("monotone_constraints").map(String::as_str),
            Some("1,0,-1")
        );

        // Nested object rejected
        let bad_nested = BTreeMap::from([("bad".to_string(), serde_json::json!({"a": 1}))]);
        assert!(json_lgbm_params_to_string_map(&bad_nested).is_err());
    }

    #[test]
    fn research_params_reject_parameter_injection_and_nul_bytes() {
        for valid_bt in ["gbdt", "dart", "goss", "rf"] {
            let mut p = ResearchLgbmParams::defaults(10);
            p.apply_overrides(&BTreeMap::from([("boosting_type".into(), valid_bt.into())]))
                .unwrap();
            assert_eq!(p.boosting_type, valid_bt);
        }

        for bad_bt in [
            "gbdt objective=lambdarank",
            "gbdt\0",
            "gbdt metric=ndcg",
            "unknown",
            "",
        ] {
            let mut p = ResearchLgbmParams::defaults(10);
            assert!(
                matches!(
                    p.apply_overrides(&BTreeMap::from([("boosting_type".into(), bad_bt.into())])),
                    Err(StratError::InvalidRequest { .. })
                ),
                "expected boosting_type {bad_bt:?} to be rejected"
            );
        }

        for bad_obj in [
            "",
            "regression\0",
            "regression metric=ndcg",
            "regression=1",
            "\"regression\"",
            "regression;foo",
        ] {
            let mut p = ResearchLgbmParams::defaults(10);
            p.objective = bad_obj.into();
            assert!(
                matches!(p.validate(), Err(StratError::InvalidRequest { .. })),
                "expected objective {bad_obj:?} to be rejected"
            );
        }

        for bad_metric in [
            "",
            "l2\0",
            "l2 objective=lambdarank",
            "l2=1",
            "l2,",
            ",l2",
            "l2,,rmse",
            "\"l2\"",
        ] {
            let mut p = ResearchLgbmParams::defaults(10);
            p.metric = bad_metric.into();
            assert!(
                matches!(p.validate(), Err(StratError::InvalidRequest { .. })),
                "expected metric {bad_metric:?} to be rejected"
            );
        }
    }
}
