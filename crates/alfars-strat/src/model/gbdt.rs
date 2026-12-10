//! Rust-owned native LightGBM training and prediction.
//!
//! The runtime crosses one in-process C boundary through `lightgbm3`; Python
//! LightGBM is only an external-provenance test oracle.

use lightgbm3::{Booster, Dataset, ImportanceType};
use serde_json::{Map, Number, Value};

use crate::{
    LgbmArtifactSeries, LgbmTrainingDecl, LgbmWindowArtifact, NATIVE_LGBM_PACKAGE_VERSION,
    StratError, StratStage, StratTrainingBatch,
};
use alfars_core::time::{DateRange, TradingDate};

fn invalid(detail: impl Into<String>) -> StratError {
    StratError::InvalidRequest {
        detail: detail.into(),
    }
}

fn model_error(context: &str, error: impl std::fmt::Display) -> StratError {
    StratError::Model {
        detail: format!("native LightGBM {context} failed: {error}"),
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

pub fn native_parameters(declaration: &LgbmTrainingDecl) -> Result<Value, StratError> {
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

fn checked_cells(batch: &StratTrainingBatch) -> Result<usize, StratError> {
    batch
        .dates
        .len()
        .checked_mul(batch.instruments.len())
        .ok_or(StratError::ResourceLimit {
            requested: u64::MAX,
            limit: u64::MAX - 1,
            stage: StratStage::InputMaterialization,
        })
}

fn training_matrix(
    batch: &StratTrainingBatch,
    window: DateRange,
) -> Result<(Vec<f64>, Vec<f32>), StratError> {
    let feature_count = batch.feature_release_ids.len();
    let instrument_count = batch.instruments.len();
    let cell_count = checked_cells(batch)?;
    let rows = selected_date_rows(&batch.dates, window);
    let maximum_samples =
        rows.len()
            .checked_mul(instrument_count)
            .ok_or(StratError::ResourceLimit {
                requested: u64::MAX,
                limit: u64::MAX - 1,
                stage: StratStage::InputMaterialization,
            })?;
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
                return Err(invalid("LightGBM label is outside finite f32 range"));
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
        return Err(invalid("LightGBM window has no measured training rows"));
    }
    Ok((features, labels))
}

fn inference_matrix(
    batch: &StratTrainingBatch,
    window: DateRange,
) -> Result<(Vec<f64>, Vec<bool>), StratError> {
    let feature_count = batch.feature_release_ids.len();
    let instrument_count = batch.instruments.len();
    let cell_count = checked_cells(batch)?;
    let rows = selected_date_rows(&batch.dates, window);
    let cells = rows
        .len()
        .checked_mul(instrument_count)
        .and_then(|value| value.checked_mul(feature_count))
        .ok_or(StratError::ResourceLimit {
            requested: u64::MAX,
            limit: u64::MAX - 1,
            stage: StratStage::SignalAssembly,
        })?;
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

pub fn predict_model(
    model_bytes: &[u8],
    row_major_features: &[f64],
    feature_count: usize,
) -> Result<Vec<f64>, StratError> {
    let description = std::str::from_utf8(model_bytes)
        .map_err(|error| model_error("model UTF-8 decode", error))?;
    let booster =
        Booster::from_string(description).map_err(|error| model_error("model restore", error))?;
    if booster.num_features() != i32::try_from(feature_count).unwrap_or(i32::MAX) {
        return Err(StratError::ArtifactMismatch {
            detail: "native LightGBM model feature count mismatch".into(),
        });
    }
    booster
        .predict_with_params(
            row_major_features,
            i32::try_from(feature_count).map_err(|_| invalid("feature count exceeds i32"))?,
            true,
            "num_threads=1",
        )
        .map_err(|error| model_error("prediction", error))
}

/// Restored once for bounded, read-only fitted-period prediction blocks.
pub struct FittedLgbmPredictor {
    booster: Booster,
    features: usize,
}

impl FittedLgbmPredictor {
    pub fn model_text(&self) -> Result<String, StratError> {
        self.booster
            .save_string()
            .map_err(|error| model_error("model serialization", error))
    }
    pub fn new(model_bytes: &[u8], features: usize) -> Result<Self, StratError> {
        let description = std::str::from_utf8(model_bytes)
            .map_err(|error| model_error("model UTF-8 decode", error))?;
        let booster = Booster::from_string(description)
            .map_err(|error| model_error("model restore", error))?;
        if features == 0 || usize::try_from(booster.num_features()).ok() != Some(features) {
            return Err(invalid("fitted model feature count mismatch"));
        }
        Ok(Self { booster, features })
    }

    pub fn predict(&self, values: &[f64]) -> Result<Vec<f64>, StratError> {
        if values.is_empty() || !values.len().is_multiple_of(self.features) {
            return Err(invalid("fitted prediction block shape is invalid"));
        }
        let n_rows = values.len() / self.features;
        let predictions = self
            .booster
            .predict_with_params(
                values,
                i32::try_from(self.features).map_err(|_| invalid("feature count exceeds i32"))?,
                true,
                "num_threads=1",
            )
            .map_err(|error| model_error("fitted prediction", error))?;
        if predictions.len() == n_rows {
            if predictions.iter().any(|value| !value.is_finite()) {
                return Err(invalid("fitted predictions have non-finite values"));
            }
            return Ok(predictions);
        }
        if n_rows > 0 && predictions.len().is_multiple_of(n_rows) {
            let k = predictions.len() / n_rows;
            if k >= 3 {
                return reduce_multiclass_probs(&predictions, n_rows, k);
            }
        }
        Err(invalid("fitted predictions have invalid shape or values"))
    }
}

/// Returns `true` when `objective` is a LightGBM multiclass objective requiring `num_class >= 3`.
pub fn is_multiclass_objective(objective: &str) -> bool {
    matches!(objective, "multiclass" | "multiclassova")
}

fn reduce_multiclass_probs(
    raw: &[f64],
    n_rows: usize,
    num_class: usize,
) -> Result<Vec<f64>, StratError> {
    if num_class < 3 {
        return Err(invalid("multiclass reduction requires num_class >= 3"));
    }
    let expected = n_rows
        .checked_mul(num_class)
        .ok_or_else(|| invalid("multiclass prediction size overflow"))?;
    if raw.len() != expected || raw.iter().any(|value| !value.is_finite()) {
        return Err(StratError::Model {
            detail: format!(
                "native LightGBM multiclass predictions are invalid (len={}, expected={expected})",
                raw.len()
            ),
        });
    }
    let denom = (num_class - 1) as f64;
    let class_scores: Vec<f64> = (0..num_class)
        .map(|c| -1.0 + 2.0 * (c as f64) / denom)
        .collect();
    let mut out = Vec::with_capacity(n_rows);
    for row in raw.chunks_exact(num_class) {
        let mut scalar = 0.0;
        for (&p, &s) in row.iter().zip(&class_scores) {
            scalar += s * p;
        }
        out.push(scalar);
    }
    Ok(out)
}

fn prepare_multiclass_labels(labels: &[f32], num_class: usize) -> Result<Vec<f32>, StratError> {
    if num_class < 3 {
        return Err(invalid(format!(
            "LightGBM multiclass requires num_class >= 3 (got {num_class})"
        )));
    }
    let mut ints = Vec::with_capacity(labels.len());
    for (idx, &v) in labels.iter().enumerate() {
        if !v.is_finite() {
            return Err(invalid(format!(
                "LightGBM multiclass label[{idx}] is not finite (got {v})"
            )));
        }
        let rounded = v.round();
        if (v - rounded).abs() > 1e-5 {
            return Err(invalid(format!(
                "LightGBM multiclass label[{idx}] must be an integer (got {v})"
            )));
        }
        ints.push(rounded as i64);
    }
    let max_cls = (num_class as i64) - 1;
    if ints.iter().all(|&c| (0..=max_cls).contains(&c)) {
        return Ok(ints.into_iter().map(|c| c as f32).collect());
    }
    if num_class == 3 && ints.iter().all(|&c| (-1..=1).contains(&c)) {
        return Ok(ints.into_iter().map(|c| (c + 1) as f32).collect());
    }
    Err(invalid(format!(
        "LightGBM multiclass labels must be integers in 0..={max_cls}{}",
        if num_class == 3 {
            " (or {-1, 0, 1} for num_class=3)"
        } else {
            ""
        }
    )))
}

/// Shared numerical primitive; it creates no production owner or release identity.
pub struct NativeLgbmFit {
    pub model_bytes: Vec<u8>,
    pub predictions: Vec<f64>,
    pub feature_importance: Vec<f64>,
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
        overrides: &std::collections::BTreeMap<String, String>,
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
    fn to_booster_json(&self) -> Value {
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

pub struct ResearchLgbmFit {
    pub predictions: Vec<f64>,
    pub fitted_predictions: Option<Vec<f64>>,
    pub model_text: String,
    pub feature_importance: Vec<f64>,
}

/// Fast research LightGBM fit + predict without redundant save/reload/re-predict.
pub fn fit_predict_research(
    params: &ResearchLgbmParams,
    training_features: &[f64],
    labels: &[f32],
    inference_features: &[f64],
    fitted_features: Option<&[f64]>,
    feature_count: usize,
) -> Result<ResearchLgbmFit, StratError> {
    params.validate()?;
    if feature_count == 0
        || labels.is_empty()
        || labels.len().checked_mul(feature_count) != Some(training_features.len())
        || !inference_features.len().is_multiple_of(feature_count)
        || inference_features.is_empty()
    {
        return Err(invalid(
            "native LightGBM training/prediction shape is invalid",
        ));
    }
    if let Some(ref mc) = params.monotone_constraints
        && mc.len() != feature_count
    {
        return Err(invalid(format!(
            "LightGBM monotone_constraints length {} does not match feature_count {feature_count}",
            mc.len()
        )));
    }
    let multiclass_k = if is_multiclass_objective(&params.objective) {
        Some(
            params
                .num_class
                .ok_or_else(|| invalid("LightGBM multiclass objective requires num_class >= 3"))?,
        )
    } else {
        None
    };
    let mapped_labels: Option<Vec<f32>> = if let Some(k) = multiclass_k {
        Some(prepare_multiclass_labels(labels, k)?)
    } else {
        None
    };
    let train_labels = mapped_labels.as_deref().unwrap_or(labels);

    let width = i32::try_from(feature_count).map_err(|_| invalid("feature count exceeds i32"))?;
    let dataset = Dataset::from_slice(training_features, train_labels, width, true)
        .map_err(|error| model_error("Dataset construction", error))?;
    let json = params.to_booster_json();
    let booster = Booster::train(dataset, &json).map_err(|error| model_error("training", error))?;
    let pred_params = format!("num_threads={}", params.num_threads);
    let raw_predictions = booster
        .predict_with_params(inference_features, width, true, &pred_params)
        .map_err(|error| model_error("prediction", error))?;
    let n_inf_rows = inference_features.len() / feature_count;
    let predictions = if let Some(k) = multiclass_k {
        reduce_multiclass_probs(&raw_predictions, n_inf_rows, k)?
    } else {
        if raw_predictions.len() != n_inf_rows
            || raw_predictions.iter().any(|value| !value.is_finite())
        {
            return Err(StratError::Model {
                detail: "native LightGBM predictions are invalid".into(),
            });
        }
        raw_predictions
    };
    let fitted_predictions = if let Some(fit_x) = fitted_features {
        if fit_x.is_empty() {
            Some(Vec::new())
        } else {
            if !fit_x.len().is_multiple_of(feature_count) {
                return Err(invalid("native LightGBM fitted_features shape is invalid"));
            }
            let raw_fp = booster
                .predict_with_params(fit_x, width, true, &pred_params)
                .map_err(|error| model_error("fitted prediction", error))?;
            let n_fit_rows = fit_x.len() / feature_count;
            let fp = if let Some(k) = multiclass_k {
                reduce_multiclass_probs(&raw_fp, n_fit_rows, k)?
            } else {
                raw_fp
            };
            Some(fp)
        }
    } else {
        None
    };
    let model_text = if params.include_model_text {
        booster
            .save_string()
            .map_err(|error| model_error("model serialization", error))?
    } else {
        String::new()
    };
    let feature_importance = booster
        .feature_importance(ImportanceType::Gain)
        .map_err(|error| model_error("feature importance", error))?;
    if feature_importance.len() != feature_count
        || feature_importance.iter().any(|value| !value.is_finite())
    {
        return Err(StratError::Model {
            detail: "native LightGBM importance shape is invalid".into(),
        });
    }
    Ok(ResearchLgbmFit {
        predictions,
        fitted_predictions,
        model_text,
        feature_importance,
    })
}

pub fn fit_predict(
    declaration: &LgbmTrainingDecl,
    training_features: &[f64],
    labels: &[f32],
    inference_features: &[f64],
    feature_count: usize,
) -> Result<NativeLgbmFit, StratError> {
    let parameters = native_parameters(declaration)?;
    if feature_count == 0
        || labels.is_empty()
        || labels.len().checked_mul(feature_count) != Some(training_features.len())
        || !inference_features.len().is_multiple_of(feature_count)
        || inference_features.is_empty()
    {
        return Err(invalid(
            "native LightGBM training/prediction shape is invalid",
        ));
    }
    let width = i32::try_from(feature_count).map_err(|_| invalid("feature count exceeds i32"))?;
    let dataset = Dataset::from_slice(training_features, labels, width, true)
        .map_err(|error| model_error("Dataset construction", error))?;
    let booster =
        Booster::train(dataset, &parameters).map_err(|error| model_error("training", error))?;
    let predictions = booster
        .predict_with_params(inference_features, width, true, "num_threads=1")
        .map_err(|error| model_error("prediction", error))?;
    if predictions.len() != inference_features.len() / feature_count
        || predictions.iter().any(|value| !value.is_finite())
    {
        return Err(StratError::Model {
            detail: "native LightGBM predictions are invalid".into(),
        });
    }
    let model_bytes = booster
        .save_string()
        .map_err(|error| model_error("model serialization", error))?
        .into_bytes();
    if model_bytes.len() > declaration.max_model_bytes_per_window {
        return Err(StratError::ResourceLimit {
            requested: model_bytes.len() as u64,
            limit: declaration.max_model_bytes_per_window as u64,
            stage: StratStage::ModelPersistence,
        });
    }
    let restored = predict_model(&model_bytes, inference_features, feature_count)?;
    if restored.len() != predictions.len()
        || restored
            .iter()
            .zip(&predictions)
            .any(|(left, right)| left.to_bits() != right.to_bits())
    {
        return Err(StratError::ArtifactMismatch {
            detail: "native LightGBM model/prediction restart mismatch".into(),
        });
    }
    let feature_importance = booster
        .feature_importance(ImportanceType::Gain)
        .map_err(|error| model_error("feature importance", error))?;
    if feature_importance.len() != feature_count
        || feature_importance.iter().any(|value| !value.is_finite())
    {
        return Err(StratError::Model {
            detail: "native LightGBM importance shape is invalid".into(),
        });
    }
    Ok(NativeLgbmFit {
        model_bytes,
        predictions,
        feature_importance,
    })
}

pub fn train_series(
    batch: &StratTrainingBatch,
    windows: &[(DateRange, DateRange, usize)],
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

    for (ordinal, (training_window, inference_window, expected_rows)) in windows.iter().enumerate()
    {
        let (training_features, labels) = training_matrix(batch, *training_window)?;
        let (inference_features, inference_eligible) = inference_matrix(batch, *inference_window)?;
        let fitted = fit_predict(
            &batch.training,
            &training_features,
            &labels,
            &inference_features,
            feature_count,
        )?;
        let expected_predictions = expected_rows.checked_mul(batch.instruments.len()).ok_or(
            StratError::ResourceLimit {
                requested: u64::MAX,
                limit: u64::MAX - 1,
                stage: StratStage::SignalAssembly,
            },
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
            training_window: *training_window,
            inference_window: *inference_window,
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
        format_version: 1,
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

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
    fn strat_native_lightgbm_single_task_thread_exact() {
        let parameters = native_parameters(&declaration()).unwrap();
        assert_eq!(parameters["num_threads"], 1);
        assert_eq!(parameters["deterministic"], true);
        assert_eq!(parameters["force_col_wise"], true);
        assert_eq!(parameters["device_type"], "cpu");
    }

    #[test]
    fn strat_native_lightgbm_missing_route_exact() {
        let features = (0..80)
            .flat_map(|row| [row as f64 / 80.0, (row % 5) as f64])
            .collect::<Vec<_>>();
        let labels = (0..80).map(|row| row as f32 / 80.0).collect::<Vec<_>>();
        let dataset = Dataset::from_slice(&features, &labels, 2, true).unwrap();
        let booster = Booster::train(dataset, &native_parameters(&declaration()).unwrap()).unwrap();
        let predictions = booster
            .predict_with_params(
                &[f64::NAN, f64::NAN, 0.5, f64::NAN],
                2,
                true,
                "num_threads=1",
            )
            .unwrap();
        assert_eq!(predictions.len(), 2);
        assert!(predictions.iter().all(|value| value.is_finite()));
        let eligible = [f64::NAN, f64::NAN, 0.5, f64::NAN]
            .chunks_exact(2)
            .map(|row| row.iter().any(|value| value.is_finite()))
            .collect::<Vec<_>>();
        let stored = predictions
            .into_iter()
            .zip(eligible)
            .map(|(value, eligible)| eligible.then_some(value))
            .collect::<Vec<_>>();
        assert_eq!(stored[0], None);
        assert!(stored[1].is_some());
    }

    #[test]
    fn af105_subsample_auto_enables_bagging_freq_unless_explicit() {
        // 1. subsample < 1.0 without bagging_freq -> auto-set bagging_freq = 1
        let mut p1 = ResearchLgbmParams::defaults(20);
        p1.apply_overrides(&BTreeMap::from([("subsample".into(), "0.8".into())]))
            .unwrap();
        assert_eq!(p1.bagging_fraction, 0.8);
        assert_eq!(p1.bagging_freq, 1);
        assert_eq!(p1.to_json()["bagging_fraction"], 0.8);
        assert_eq!(p1.to_json()["bagging_freq"], 1);

        // 1b. Canonical bagging_fraction < 1.0 without bagging_freq -> auto-set bagging_freq = 1
        let mut p1b = ResearchLgbmParams::defaults(20);
        p1b.apply_overrides(&BTreeMap::from([(
            "bagging_fraction".into(),
            "0.75".into(),
        )]))
        .unwrap();
        assert_eq!(p1b.bagging_fraction, 0.75);
        assert_eq!(p1b.bagging_freq, 1);

        // 2. bagging_fraction < 1.0 with explicit bagging_freq = 5 -> respect 5
        let mut p2 = ResearchLgbmParams::defaults(20);
        p2.apply_overrides(&BTreeMap::from([
            ("bagging_fraction".into(), "0.7".into()),
            ("bagging_freq".into(), "5".into()),
        ]))
        .unwrap();
        assert_eq!(p2.bagging_fraction, 0.7);
        assert_eq!(p2.bagging_freq, 5);

        // 3. subsample < 1.0 with explicit subsample_freq = 0 -> respect 0
        let mut p3 = ResearchLgbmParams::defaults(20);
        p3.apply_overrides(&BTreeMap::from([
            ("subsample".into(), "0.8".into()),
            ("subsample_freq".into(), "0".into()),
        ]))
        .unwrap();
        assert_eq!(p3.bagging_fraction, 0.8);
        assert_eq!(p3.bagging_freq, 0);

        // 3b. bagging_fraction < 1.0 with explicit bagging_freq = 0 -> respect 0
        let mut p3b = ResearchLgbmParams::defaults(20);
        p3b.apply_overrides(&BTreeMap::from([
            ("bagging_fraction".into(), "0.8".into()),
            ("bagging_freq".into(), "0".into()),
        ]))
        .unwrap();
        assert_eq!(p3b.bagging_fraction, 0.8);
        assert_eq!(p3b.bagging_freq, 0);

        // 4. subsample == 1.0 without bagging_freq -> keep bagging_freq = 0
        let mut p4 = ResearchLgbmParams::defaults(20);
        p4.apply_overrides(&BTreeMap::from([("subsample".into(), "1.0".into())]))
            .unwrap();
        assert_eq!(p4.bagging_fraction, 1.0);
        assert_eq!(p4.bagging_freq, 0);

        // 4b. Unset overrides -> keep bagging_fraction = 1.0 and bagging_freq = 0
        let mut p4b = ResearchLgbmParams::defaults(20);
        p4b.apply_overrides(&BTreeMap::new()).unwrap();
        assert_eq!(p4b.bagging_fraction, 1.0);
        assert_eq!(p4b.bagging_freq, 0);
    }

    #[test]
    fn af133_multiclass_three_class_training_prediction_and_label_mapping() {
        // Synthetic 3-class separable dataset: x0 < -0.5 -> class 0 (-1), |x0| <= 0.5 -> class 1 (0), x0 > 0.5 -> class 2 (+1)
        let n_train = 180;
        let mut train_x = Vec::with_capacity(n_train * 2);
        let mut labels_012 = Vec::with_capacity(n_train);
        let mut labels_m101 = Vec::with_capacity(n_train);
        for i in 0..n_train {
            let x0 = -1.5 + 3.0 * (i as f64) / ((n_train - 1) as f64);
            let x1 = ((i * 7) % 13) as f64 / 13.0;
            train_x.push(x0);
            train_x.push(x1);
            let cls = if x0 < -0.5 {
                0_i32
            } else if x0 <= 0.5 {
                1_i32
            } else {
                2_i32
            };
            labels_012.push(cls as f32);
            labels_m101.push((cls - 1) as f32);
        }
        let inf_x = [-1.2, 0.5, 0.0, 0.5, 1.2, 0.5];

        let mut params = ResearchLgbmParams::defaults(25);
        params.include_model_text = true;
        params
            .apply_overrides(&BTreeMap::from([
                ("objective".into(), "multiclass".into()),
                ("num_class".into(), "3".into()),
                ("learning_rate".into(), "0.1".into()),
                ("min_data_in_leaf".into(), "10".into()),
            ]))
            .unwrap();
        // Default metric auto-switches to multi_logloss
        assert_eq!(params.metric, "multi_logloss");
        assert_eq!(params.num_class, Some(3));
        assert_eq!(params.to_json()["num_class"], 3);

        let fit_012 =
            fit_predict_research(&params, &train_x, &labels_012, &inf_x, Some(&inf_x), 2).unwrap();
        let fit_m101 =
            fit_predict_research(&params, &train_x, &labels_m101, &inf_x, Some(&inf_x), 2).unwrap();

        assert_eq!(fit_012.predictions.len(), 3);
        assert_eq!(fit_m101.predictions.len(), 3);
        // {-1, 0, +1} mapping must produce bit-identical predictions to {0, 1, 2}!
        for i in 0..3 {
            assert_eq!(
                fit_012.predictions[i].to_bits(),
                fit_m101.predictions[i].to_bits()
            );
            assert!(
                (-1.0..=1.0).contains(&fit_012.predictions[i]),
                "reduced scalar P(2)-P(0) must be in [-1, 1], got {}",
                fit_012.predictions[i]
            );
        }
        // Strong negative score for class 0, near 0 for class 1, strong positive for class 2
        assert!(
            fit_012.predictions[0] < -0.5,
            "class 0 score should be < -0.5, got {}",
            fit_012.predictions[0]
        );
        assert!(
            fit_012.predictions[1].abs() < 0.4,
            "class 1 score should be near 0, got {}",
            fit_012.predictions[1]
        );
        assert!(
            fit_012.predictions[2] > 0.5,
            "class 2 score should be > 0.5, got {}",
            fit_012.predictions[2]
        );
        // Fitted predictor reload parity
        let restored = FittedLgbmPredictor::new(fit_012.model_text.as_bytes(), 2).unwrap();
        let restored_preds = restored.predict(&inf_x).unwrap();
        for i in 0..3 {
            assert_eq!(
                restored_preds[i].to_bits(),
                fit_012.predictions[i].to_bits()
            );
        }

        // Validation guards: non-integer labels and missing/small num_class rejected
        let bad_labels = vec![0.5_f32; n_train];
        assert!(fit_predict_research(&params, &train_x, &bad_labels, &inf_x, None, 2).is_err());

        let mut missing_k = ResearchLgbmParams::defaults(10);
        assert!(
            missing_k
                .apply_overrides(&BTreeMap::from([("objective".into(), "multiclass".into())]))
                .is_err()
        );
        let mut small_k = ResearchLgbmParams::defaults(10);
        assert!(
            small_k
                .apply_overrides(&BTreeMap::from([
                    ("objective".into(), "multiclass".into()),
                    ("num_class".into(), "2".into()),
                ]))
                .is_err()
        );
    }

    #[test]
    fn af133_monotone_constraints_enforced_strictly() {
        // Non-monotone noisy target y = sin(3 * x0) + 0.5 * x0 - 0.4 * x1
        // With monotone_constraints = [+1, -1]:
        //   - Increasing x0 (at fixed x1) MUST NEVER decrease prediction!
        //   - Increasing x1 (at fixed x0) MUST NEVER increase prediction!
        let n_train = 240;
        let mut train_x = Vec::with_capacity(n_train * 2);
        let mut labels = Vec::with_capacity(n_train);
        for i in 0..n_train {
            let x0 = -2.0 + 4.0 * ((i % 24) as f64) / 23.0;
            let x1 = -2.0 + 4.0 * ((i / 24) as f64) / 9.0;
            // Deliberately non-monotonic oscillation in x0 and x1 so unconstrained trees would violate monotonicity
            let y = (3.0 * x0).sin() + 0.5 * x0 + (2.5 * x1).cos() - 0.4 * x1;
            train_x.push(x0);
            train_x.push(x1);
            labels.push(y as f32);
        }

        // Sweep x0 at fixed x1 = 0.0 (41 grid points), then sweep x1 at fixed x0 = 0.0 (41 grid points)
        let n_grid = 41usize;
        let mut sweep_x0 = Vec::with_capacity(n_grid * 2);
        let mut sweep_x1 = Vec::with_capacity(n_grid * 2);
        for g in 0..n_grid {
            let v = -2.0 + 4.0 * (g as f64) / ((n_grid - 1) as f64);
            sweep_x0.push(v);
            sweep_x0.push(0.0);
            sweep_x1.push(0.0);
            sweep_x1.push(v);
        }

        let mut params = ResearchLgbmParams::defaults(40);
        params
            .apply_overrides(&BTreeMap::from([
                ("learning_rate".into(), "0.1".into()),
                ("min_data_in_leaf".into(), "10".into()),
                ("monotone_constraints".into(), "1,-1".into()),
            ]))
            .unwrap();
        assert_eq!(params.monotone_constraints, Some(vec![1, -1]));
        assert_eq!(
            params.to_json()["monotone_constraints"],
            serde_json::json!([1, -1])
        );

        let fit0 = fit_predict_research(&params, &train_x, &labels, &sweep_x0, Some(&sweep_x1), 2)
            .unwrap();
        let preds_x0 = &fit0.predictions;
        let preds_x1 = fit0.fitted_predictions.as_ref().unwrap();

        // Check non-decreasing along +1 constrained x0
        for g in 0..(n_grid - 1) {
            assert!(
                preds_x0[g + 1] >= preds_x0[g] - 1e-12,
                "monotone +1 violated at step {g}: {} -> {}",
                preds_x0[g],
                preds_x0[g + 1]
            );
        }
        // Ensure model actually learned a non-trivial upward slope
        assert!(preds_x0[n_grid - 1] > preds_x0[0] + 0.1);

        // Check non-increasing along -1 constrained x1
        for g in 0..(n_grid - 1) {
            assert!(
                preds_x1[g + 1] <= preds_x1[g] + 1e-12,
                "monotone -1 violated at step {g}: {} -> {}",
                preds_x1[g],
                preds_x1[g + 1]
            );
        }
        assert!(preds_x1[n_grid - 1] < preds_x1[0] - 0.1);

        // Mismatched feature_count length rejected
        assert!(
            fit_predict_research(
                &params,
                &train_x[..n_train],
                &labels,
                &sweep_x0[..n_grid],
                None,
                1
            )
            .is_err()
        );
        // Invalid constraint value (2) rejected
        let mut bad_mc = ResearchLgbmParams::defaults(10);
        assert!(
            bad_mc
                .apply_overrides(&BTreeMap::from([(
                    "monotone_constraints".into(),
                    "2,0".into()
                )]))
                .is_err()
        );
    }
}
