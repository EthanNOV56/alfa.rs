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
pub fn is_multiclass_objective(objective: &str) -> bool {
    matches!(objective, "multiclass" | "multiclassova")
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
        if self.num_threads == 0 {
            return Err(invalid("LightGBM num_threads must be >= 1"));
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
    }
}
