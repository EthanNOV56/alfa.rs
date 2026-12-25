//! Pure-Rust ArborSum `0.2.1` GBDT training declarations, research hyperparameter overrides,
//! and typed parameter builders (zero C-API / zero `unsafe` / zero domain deps).

use std::collections::BTreeMap;

use arborsum_core::{
    BinningConfig, BoostingConfig, BoostingType, DeterminismConfig, GossConfig, GradHessPrecision,
    ObjectiveSpec, ParallelMode, ParallelismConfig, RegularizationConfig, TreeGrowthConfig,
};
use serde::de::{DeserializeSeed, Error as DeError, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Number, Value};

use crate::error::LearnError;

pub const NATIVE_LGBM_PACKAGE_VERSION: &str = "arborsum-core-0.2.1/arborsum-gbdt-0.2.1";

fn native_lgbm_producer_code_hash() -> &'static str {
    alfars_core::provenance::git_hash()
}

fn invalid(detail: impl Into<String>) -> LearnError {
    LearnError::invalid(detail)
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
    ) -> Result<Self, LearnError> {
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

    pub fn validate(&self) -> Result<(), LearnError> {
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
        let parse_usize = |key: &str| -> Result<usize, LearnError> {
            self.parameters
                .get(key)
                .and_then(|value| value.parse::<usize>().ok())
                .ok_or_else(|| invalid(format!("LightGBM {key} must be usize")))
        };
        let parse_f64 = |key: &str| -> Result<f64, LearnError> {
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

    pub fn validate_submission(&self) -> Result<(), LearnError> {
        self.validate()?;
        if self.producer_code_hash != native_lgbm_producer_code_hash() {
            return Err(invalid(
                "LightGBM producer code identity is not the current build authority",
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn producer_code_hash(&self) -> &str {
        &self.producer_code_hash
    }

    pub(super) fn to_boosting_config(&self) -> Result<BoostingConfig, LearnError> {
        self.validate()?;
        let parse_usize = |key: &str| -> Result<usize, LearnError> {
            self.parameters
                .get(key)
                .and_then(|value| value.parse::<usize>().ok())
                .ok_or_else(|| invalid(format!("LightGBM {key} must be usize")))
        };
        let parse_f64 = |key: &str| -> Result<f64, LearnError> {
            self.parameters
                .get(key)
                .and_then(|value| value.parse::<f64>().ok())
                .filter(|value| value.is_finite())
                .ok_or_else(|| invalid(format!("LightGBM {key} must be finite f64")))
        };
        let num_leaves = u32::try_from(parse_usize("num_leaves")?)
            .map_err(|_| invalid("num_leaves exceeds u32::MAX"))?;
        let max_depth = u32::try_from(parse_usize("max_depth")?)
            .map_err(|_| invalid("max_depth exceeds u32::MAX"))?;
        let n_estimators = u32::try_from(parse_usize("n_estimators")?)
            .map_err(|_| invalid("n_estimators exceeds u32::MAX"))?;
        let min_child_samples = u32::try_from(parse_usize("min_data_in_leaf")?)
            .map_err(|_| invalid("min_data_in_leaf exceeds u32::MAX"))?;
        let max_bin = u16::try_from(parse_usize("max_bin")?)
            .map_err(|_| invalid("max_bin exceeds u16::MAX"))?;
        let learning_rate = parse_f64("learning_rate")?;
        let reg_alpha = parse_f64("lambda_l1")?;
        let reg_lambda = parse_f64("lambda_l2")?;

        let cfg = BoostingConfig {
            objective: ObjectiveSpec::L2,
            n_estimators,
            learning_rate,
            subsample: 1.0,
            colsample_bytree: 1.0,
            colsample_bynode: 1.0,
            binning: BinningConfig::new().with_max_bin(max_bin),
            growth: TreeGrowthConfig::new()
                .with_leaf_wise(num_leaves, Some(max_depth))
                .with_min_child_samples(min_child_samples),
            regularization: RegularizationConfig::new()
                .with_reg_alpha(reg_alpha)
                .with_reg_lambda(reg_lambda),
            parallelism: ParallelismConfig::new()
                .with_threads(self.num_threads)
                .with_mode(ParallelMode::ForceColWise),
            determinism: DeterminismConfig::new()
                .with_seed(self.seed)
                .with_deterministic(true),
            goss: None,
            monotone_constraints: None,
            interaction_constraints: None,
            early_stopping_rounds: None,
            boosting: BoostingType::Gbdt,
            grad_hess_precision: GradHessPrecision::F32,
        };
        cfg.validate()
            .map_err(|err| invalid(format!("invalid ArborSum GBDT config: {err}")))?;
        Ok(cfg)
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

pub fn native_lightgbm_parameters(declaration: &LgbmTrainingDecl) -> Result<Value, LearnError> {
    declaration.validate()?;
    if declaration.package_version != NATIVE_LGBM_PACKAGE_VERSION {
        return Err(invalid(format!(
            "native LightGBM package tuple must be {NATIVE_LGBM_PACKAGE_VERSION}"
        )));
    }
    if declaration.parameters.get("max_bin").map(String::as_str) != Some("255") {
        return Err(invalid(
            "the native GBDT production profile requires max_bin=255",
        ));
    }
    let minimum_leaf = declaration
        .parameters
        .get("min_data_in_leaf")
        .and_then(|value| value.parse::<usize>().ok())
        .ok_or_else(|| invalid("min_data_in_leaf must be usize"))?;
    if minimum_leaf < 20 {
        return Err(invalid(
            "the native GBDT production profile requires min_data_in_leaf>=20",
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

/// Returns `true` when `objective` is a multiclass softmax objective requiring `num_class >= 3`.
pub(super) fn is_multiclass_objective(objective: &str) -> bool {
    matches!(
        objective.to_ascii_lowercase().as_str(),
        "multiclass" | "softmax"
    )
}

/// Returns `true` when `objective` is an ArborSum `0.2.1` listwise/pairwise ranking objective
/// (`lambdarank` or `rank_xendcg` / `xendcg` / `xe_ndcg`).
#[must_use]
pub fn is_ranking_objective(objective: &str) -> bool {
    matches!(
        objective.to_ascii_lowercase().as_str(),
        "lambdarank" | "rank_xendcg" | "xendcg" | "xe_ndcg"
    )
}

/// Maps a LightGBM-compatible objective name + optional `num_class` / `ndcg_truncation`
/// onto an ArborSum `0.2.1` [`ObjectiveSpec`], rejecting unsupported objectives fail-closed.
pub(super) fn parse_objective_spec(
    objective: &str,
    num_class: Option<usize>,
    ndcg_truncation: Option<u32>,
) -> Result<ObjectiveSpec, LearnError> {
    match objective.to_ascii_lowercase().as_str() {
        "regression"
        | "regression_l2"
        | "l2"
        | "mean_squared_error"
        | "mse"
        | "l2_root"
        | "root_mean_squared_error"
        | "rmse" => Ok(ObjectiveSpec::L2),
        "regression_l1" | "l1" | "mean_absolute_error" | "mae" => Ok(ObjectiveSpec::L1),
        "huber" => Ok(ObjectiveSpec::Huber { delta: 1.0 }),
        "quantile" => Ok(ObjectiveSpec::Quantile { alpha: 0.5 }),
        "poisson" => Ok(ObjectiveSpec::Poisson {
            max_delta_step: 0.7,
        }),
        "tweedie" => Ok(ObjectiveSpec::Tweedie {
            variance_power: 1.5,
        }),
        "binary" | "binary_logloss" => Ok(ObjectiveSpec::BinaryLogLoss),
        "multiclass" | "softmax" => {
            let k = num_class.ok_or_else(|| {
                invalid(format!(
                    "LightGBM objective {objective:?} requires num_class >= 3"
                ))
            })?;
            let k_u32 = u32::try_from(k)
                .map_err(|_| invalid(format!("LightGBM num_class {k} exceeds u32::MAX")))?;
            if k_u32 < 3 {
                return Err(invalid(format!(
                    "LightGBM num_class must be >= 3 for objective {objective:?} (got {k})"
                )));
            }
            Ok(ObjectiveSpec::MulticlassSoftmax { num_classes: k_u32 })
        }
        "lambdarank" => {
            let k = ndcg_truncation.unwrap_or(10);
            if k == 0 {
                return Err(invalid(
                    "LightGBM lambdarank ndcg_truncation must be >= 1 (got 0)",
                ));
            }
            Ok(ObjectiveSpec::LambdaRank { ndcg_truncation: k })
        }
        "rank_xendcg" | "xendcg" | "xe_ndcg" => {
            if let Some(0) = ndcg_truncation {
                return Err(invalid(
                    "LightGBM rank_xendcg ndcg_truncation must be >= 1 when specified (got 0)",
                ));
            }
            Ok(ObjectiveSpec::XeNdcg { ndcg_truncation })
        }
        _ => Err(invalid(format!(
            "LightGBM objective {objective:?} is unsupported by pure-Rust ArborSum backend \
             (supported: regression/l2/mse/rmse, regression_l1/l1/mae, huber, quantile, \
             poisson, tweedie, binary/binary_logloss, multiclass/softmax, lambdarank, rank_xendcg/xendcg)"
        ))),
    }
}

fn is_ranking_metric_token(raw: &str) -> bool {
    let head = raw.trim().split('@').next().unwrap_or("").trim();
    matches!(
        head.to_ascii_lowercase().as_str(),
        "ndcg" | "map" | "mean_average_precision" | "lambdarank" | "rank_xendcg" | "xendcg"
    )
}

/// Configurable research-mode GBDT parameters backed by ArborSum `0.2.1`.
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
    /// Number of classes (`>= 3`), required when `objective` is `"multiclass"` / `"softmax"`.
    pub num_class: Option<usize>,
    /// Per-feature monotonicity constraints (`-1`, `0`, or `+1`), length must match `feature_count`.
    pub monotone_constraints: Option<Vec<i8>>,
    /// Optional validation early-stopping patience rounds (requires `eval_set` in `fit_predict_research_ext`).
    pub early_stopping_rounds: Option<u32>,
    /// Relative improvement tolerance (`>= 0.0`, finite, default `0.0`) for early stopping.
    pub early_stopping_rtol: f64,
    /// Optional NDCG truncation depth (`>= 1`) for `LambdaRank` (default `10`) and `XeNdcg`.
    pub ndcg_truncation: Option<u32>,
    /// Training subsampling stride (`>= 1`, default `1`; strides query groups for ranking or rows otherwise).
    pub train_stride: usize,
}

impl ResearchLgbmParams {
    #[must_use]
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
            early_stopping_rounds: None,
            early_stopping_rtol: 0.0,
            ndcg_truncation: None,
            train_stride: 1,
        }
    }

    pub fn apply_overrides(
        &mut self,
        overrides: &BTreeMap<String, String>,
    ) -> Result<(), LearnError> {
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
                "early_stopping_round" => "early_stopping_rounds",
                "lambdarank_truncation_level" | "ndcg_eval_at" => "ndcg_truncation",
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
                "early_stopping_rounds" => {
                    let rounds = val.parse::<u32>().map_err(|_| {
                        invalid(format!("early_stopping_rounds must be u32 (got {val:?})"))
                    })?;
                    self.early_stopping_rounds = (rounds > 0).then_some(rounds);
                }
                "early_stopping_rtol" => {
                    self.early_stopping_rtol = val.parse::<f64>().map_err(|_| {
                        invalid(format!("early_stopping_rtol must be f64 (got {val:?})"))
                    })?;
                }
                "ndcg_truncation" => {
                    let k = val.parse::<u32>().map_err(|_| {
                        invalid(format!("ndcg_truncation must be u32 (got {val:?})"))
                    })?;
                    self.ndcg_truncation = Some(k);
                }
                "train_stride" => {
                    self.train_stride = val.parse::<usize>().map_err(|_| {
                        invalid(format!("train_stride must be usize (got {val:?})"))
                    })?;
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
        if !metric_explicit && is_multiclass_objective(&self.objective) && self.metric == "l2" {
            self.metric = "multi_logloss".into();
        }
        if !metric_explicit && is_ranking_objective(&self.objective) && self.metric == "l2" {
            self.metric = "ndcg".into();
        }
        if !bagging_freq_explicit && self.bagging_freq == 0 && self.bagging_fraction < 1.0 {
            self.bagging_freq = 1;
        }
        self.validate()?;
        Ok(())
    }

    pub fn validate(&self) -> Result<(), LearnError> {
        if !matches!(self.boosting_type.as_str(), "gbdt" | "goss") {
            return Err(invalid(format!(
                "LightGBM boosting_type {:?} is unsupported by pure-Rust ArborSum backend (expected 'gbdt' or 'goss')",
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
        let is_rank = is_ranking_objective(&self.objective);
        if self.metric.is_empty()
            || !self.metric.bytes().all(|b| {
                b.is_ascii_alphanumeric() || b == b'_' || b == b',' || (is_rank && b == b'@')
            })
            || self.metric.split(',').any(str::is_empty)
        {
            return Err(invalid(format!(
                "LightGBM metric {:?} must be non-empty comma-separated metric tokens",
                self.metric
            )));
        }
        if !is_rank {
            for token in self.metric.split(',') {
                if is_ranking_metric_token(token) {
                    return Err(invalid(format!(
                        "LightGBM ranking metric token {token:?} in {:?} requires a ranking objective ('lambdarank' or 'rank_xendcg')",
                        self.metric
                    )));
                }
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
        if self.boosting_type == "goss" && self.bagging_freq > 0 && self.bagging_fraction < 1.0 {
            return Err(invalid(
                "LightGBM boosting_type 'goss' cannot be combined with active row subsampling (bagging_fraction < 1.0 with bagging_freq > 0)",
            ));
        }
        if !self.lambda_l1.is_finite() || self.lambda_l1 < 0.0 {
            return Err(invalid("LightGBM lambda_l1 must be finite and >= 0"));
        }
        if !self.lambda_l2.is_finite() || self.lambda_l2 < 0.0 {
            return Err(invalid("LightGBM lambda_l2 must be finite and >= 0"));
        }
        if !(2..=usize::from(u16::MAX)).contains(&self.max_bin) {
            return Err(invalid(format!(
                "LightGBM max_bin must be in [2, {}] (got {})",
                u16::MAX,
                self.max_bin
            )));
        }
        if self.num_threads == 0 || self.num_threads > i32::MAX as usize {
            return Err(invalid(format!(
                "LightGBM num_threads must be in [1, {}] (got {})",
                i32::MAX,
                self.num_threads
            )));
        }
        if !self.early_stopping_rtol.is_finite() || self.early_stopping_rtol < 0.0 {
            return Err(invalid(
                "LightGBM early_stopping_rtol must be finite and >= 0.0",
            ));
        }
        if let Some(0) = self.early_stopping_rounds {
            return Err(invalid(
                "LightGBM early_stopping_rounds must be >= 1 when specified",
            ));
        }
        if self.train_stride == 0 {
            return Err(invalid("LightGBM train_stride must be >= 1"));
        }
        let _ = parse_objective_spec(&self.objective, self.num_class, self.ndcg_truncation)?;
        if !is_multiclass_objective(&self.objective)
            && let Some(k) = self.num_class
        {
            if k < 3 {
                return Err(invalid(format!(
                    "LightGBM num_class must be >= 3 (got {k})"
                )));
            }
            return Err(invalid(format!(
                "LightGBM num_class is only supported for multiclass/softmax objectives (got objective {:?})",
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

    #[must_use]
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
        if let Some(esr) = self.early_stopping_rounds {
            obj.insert("early_stopping_rounds".into(), serde_json::json!(esr));
        }
        if let Some(trunc) = self.ndcg_truncation {
            obj.insert("ndcg_truncation".into(), serde_json::json!(trunc));
        }
        if self.train_stride > 1 {
            obj.insert("train_stride".into(), serde_json::json!(self.train_stride));
        }
        Value::Object(obj)
    }

    /// Convert validated research parameters into a pure-Rust ArborSum `0.2.1` [`BoostingConfig`].
    pub(super) fn to_boosting_config(
        &self,
        has_eval_set: bool,
    ) -> Result<BoostingConfig, LearnError> {
        self.validate()?;
        if self.early_stopping_rounds.is_some() && !has_eval_set {
            return Err(invalid(
                "early_stopping_rounds requires a validation eval_set (cannot silently ignore early stopping)",
            ));
        }
        let objective =
            parse_objective_spec(&self.objective, self.num_class, self.ndcg_truncation)?;
        let num_leaves =
            u32::try_from(self.num_leaves).map_err(|_| invalid("num_leaves exceeds u32::MAX"))?;
        let max_depth = if self.max_depth < 0 {
            None
        } else {
            Some(u32::try_from(self.max_depth).map_err(|_| invalid("max_depth exceeds u32::MAX"))?)
        };
        let n_estimators = u32::try_from(self.n_estimators)
            .map_err(|_| invalid("n_estimators exceeds u32::MAX"))?;
        let min_child_samples = u32::try_from(self.min_data_in_leaf)
            .map_err(|_| invalid("min_data_in_leaf exceeds u32::MAX"))?;
        let max_bin =
            u16::try_from(self.max_bin).map_err(|_| invalid("max_bin exceeds u16::MAX"))?;
        let subsample = if self.bagging_freq > 0 {
            self.bagging_fraction
        } else {
            1.0
        };
        let goss = (self.boosting_type == "goss").then(GossConfig::default);
        let cfg = BoostingConfig {
            objective,
            n_estimators,
            learning_rate: self.learning_rate,
            subsample,
            colsample_bytree: self.feature_fraction,
            colsample_bynode: 1.0,
            binning: BinningConfig::new().with_max_bin(max_bin),
            growth: TreeGrowthConfig::new()
                .with_leaf_wise(num_leaves, max_depth)
                .with_min_child_samples(min_child_samples),
            regularization: RegularizationConfig::new()
                .with_reg_alpha(self.lambda_l1)
                .with_reg_lambda(self.lambda_l2),
            parallelism: ParallelismConfig::new()
                .with_threads(self.num_threads)
                .with_mode(if self.force_col_wise {
                    ParallelMode::ForceColWise
                } else {
                    ParallelMode::Auto
                }),
            determinism: DeterminismConfig::new()
                .with_seed(self.seed)
                .with_deterministic(self.deterministic),
            goss,
            monotone_constraints: self.monotone_constraints.clone(),
            interaction_constraints: None,
            early_stopping_rounds: self.early_stopping_rounds,
            boosting: BoostingType::Gbdt,
            grad_hess_precision: GradHessPrecision::F32,
        };
        cfg.validate()
            .map_err(|err| invalid(format!("invalid ArborSum GBDT config: {err}")))?;
        Ok(cfg)
    }
}

/// Parsed representation of `monotone_constraints` from declarative JSON or Python inputs (`AF-133`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedMonotoneConstraints {
    Positional(Vec<i8>),
    Named(BTreeMap<String, i8>),
}

/// Resolve positional or named monotone constraints against ordered `feature_names`.
pub fn resolve_lgbm_monotone_constraints(
    feature_names: &[String],
    positional: Option<&[i8]>,
    named: Option<&BTreeMap<String, i8>>,
) -> Result<Option<Vec<i8>>, LearnError> {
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
) -> Result<Option<ParsedMonotoneConstraints>, LearnError> {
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
#[must_use]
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
pub fn json_lgbm_params_to_string_map(
    params: &BTreeMap<String, Value>,
) -> Result<BTreeMap<String, String>, LearnError> {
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
    fn arborsum_dependency_tuple_exact() {
        let manifest = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.toml"));
        let lock = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.lock"));
        assert!(manifest.contains("arborsum-core = \"0.2.1\""));
        assert!(manifest.contains("arborsum-gbdt = \"0.2.1\""));
        assert!(!manifest.contains("lightgbm3"));
        assert!(lock.contains("name = \"arborsum-core\"\nversion = \"0.2.1\""));
        assert!(lock.contains("name = \"arborsum-gbdt\"\nversion = \"0.2.1\""));
        assert_eq!(
            NATIVE_LGBM_PACKAGE_VERSION,
            "arborsum-core-0.2.1/arborsum-gbdt-0.2.1"
        );
    }

    #[test]
    fn ranking_objectives_and_early_stopping_params_validate_cleanly() {
        for (obj, trunc, expected_metric) in [
            ("lambdarank", Some(5), "ndcg"),
            ("rank_xendcg", None, "ndcg"),
            ("xendcg", Some(10), "ndcg"),
        ] {
            let mut p = ResearchLgbmParams::defaults(20);
            let mut ov = BTreeMap::from([("objective".into(), obj.into())]);
            if let Some(k) = trunc {
                ov.insert("ndcg_truncation".into(), k.to_string());
            }
            p.apply_overrides(&ov).unwrap();
            assert_eq!(p.metric, expected_metric);
            assert!(is_ranking_objective(&p.objective));
            assert!(p.to_boosting_config(false).is_ok());
        }

        // Strict production LgbmTrainingDecl still rejects ranking objectives
        let mut decl = declaration();
        decl.parameters
            .insert("objective".into(), "lambdarank".into());
        assert!(decl.validate().is_err());

        // Non-ranking objective rejects ranking metric
        let mut bad_m = ResearchLgbmParams::defaults(10);
        bad_m.metric = "ndcg@5".into();
        assert!(bad_m.validate().is_err());

        // Early stopping requires eval_set (fail-closed)
        let mut es = ResearchLgbmParams::defaults(20);
        es.apply_overrides(&BTreeMap::from([(
            "early_stopping_rounds".into(),
            "5".into(),
        )]))
        .unwrap();
        assert!(es.to_boosting_config(false).is_err());
        assert!(es.to_boosting_config(true).is_ok());
    }

    #[test]
    fn native_lightgbm_wire_producer_injection_rejected() {
        let mut wire = serde_json::to_value(declaration()).unwrap();
        wire["producer_code_hash"] = Value::String("caller-forged".into());
        let injected: LgbmTrainingDecl = serde_json::from_value(wire).unwrap();
        assert!(matches!(
            injected.validate_submission(),
            Err(LearnError::InvalidInput { .. })
        ));
    }

    #[test]
    fn monotone_and_json_lgbm_param_resolvers_exact() {
        let features = vec![
            "f_pos".to_string(),
            "f_zero".to_string(),
            "f_neg".to_string(),
        ];
        let named = BTreeMap::from([("f_pos".to_string(), 1_i8), ("f_neg".to_string(), -1_i8)]);
        assert_eq!(
            resolve_lgbm_monotone_constraints(&features, None, Some(&named)).unwrap(),
            Some(vec![1, 0, -1])
        );
        let parsed_obj =
            parse_monotone_from_json_value(&serde_json::json!({"f_pos": 1, "f_neg": -1}))
                .unwrap()
                .unwrap();
        assert_eq!(parsed_obj, ParsedMonotoneConstraints::Named(named));
        assert_eq!(
            monotone_to_json_value(&parsed_obj),
            serde_json::json!({"f_pos": 1, "f_neg": -1})
        );
    }
}
