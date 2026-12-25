//! Pure safe Rust ArborSum `0.2.1` GBDT booster training, 2-pass streaming quantization,
//! ranking (`LambdaRank`/`XeNdcg` + query groups + query-uniform weights), `EvalSet` early
//! stopping, `train_stride`, and LightGBM `.txt` serialization/prediction (`L2a`).

use std::ops::Range;

use arborsum_core::{
    FeatureKind, FloatSlice, LAMBDARANK_MAX_RELEVANCE, RowBlockView, RowMajorView,
    StreamingRowBlockBuilder, ThreadPool, TreeEnsemble, validate_lambdarank_query_weights_slice,
    validate_lambdarank_targets_and_groups_slice,
};
use arborsum_gbdt::{EvalSet, FitOptions, GbdtBooster};

use super::FeatureColumnSource;
use super::params::{
    LgbmTrainingDecl, ResearchLgbmParams, is_multiclass_objective, is_ranking_objective,
    native_lightgbm_parameters,
};
use crate::error::LearnError;

/// Row block size used for bounded 2-pass streaming quantization and block prediction.
pub const FEATURE_BLOCK_ROWS: usize = 4096;

fn invalid(detail: impl Into<String>) -> LearnError {
    LearnError::invalid(detail)
}

fn model_error(context: &str, error: impl std::fmt::Display) -> LearnError {
    LearnError::Model {
        detail: format!("pure-Rust GBDT {context} failed: {error}"),
    }
}

fn validate_predict_shape(
    n_rows: usize,
    n_classes: usize,
    context: &str,
) -> Result<usize, LearnError> {
    if n_rows == 0 || n_rows > i32::MAX as usize {
        return Err(invalid(format!(
            "{context} row count {n_rows} must be in 1..={}",
            i32::MAX
        )));
    }
    if n_classes == 0 {
        return Err(invalid(format!(
            "{context} class count {n_classes} must be > 0"
        )));
    }
    let total = n_rows
        .checked_mul(n_classes)
        .ok_or_else(|| invalid(format!("{context} output size overflow")))?;
    if total > i64::MAX as usize {
        return Err(invalid(format!("{context} output size exceeds i64::MAX")));
    }
    Ok(n_classes)
}

/// Conservative checked memory budget estimate (in logical bytes) for bounded 2-pass
/// streaming GBDT training over `rows x features` with a histogram workspace hint.
#[must_use]
pub fn training_allocation(rows: usize, features: usize, histogram_mb: usize) -> Option<usize> {
    if rows > i32::MAX as usize || features == 0 || features > i32::MAX as usize {
        return None;
    }
    let bins = rows.checked_mul(features)?.checked_mul(4)?;
    let sample = rows
        .min(200_000)
        .checked_mul(features)?
        .checked_mul(12)?
        .checked_add(features.checked_mul(80)?)?
        .checked_add(rows.min(200_000).checked_mul(12)?)?;
    let blocks = FEATURE_BLOCK_ROWS
        .checked_mul(features)?
        .checked_mul(8)?
        .checked_add(FEATURE_BLOCK_ROWS * 32 + 64 * 1024)?;
    let learner = rows
        .checked_mul(128)?
        .checked_add(histogram_mb.checked_mul(1024 * 1024)?)?;
    bins.checked_add(sample.max(blocks).max(learner))?
        .checked_add(rows.checked_mul(12)?)
        .and_then(|owned| owned.checked_add(features.checked_mul(8)?))
}

/// Restored once from LightGBM v4 `.txt` model bytes for bounded, read-only prediction blocks.
pub struct FittedLgbmPredictor {
    ensemble: TreeEnsemble,
    features: usize,
}

impl FittedLgbmPredictor {
    pub fn model_text(&self) -> Result<String, LearnError> {
        self.ensemble
            .to_lightgbm_text()
            .map_err(|error| model_error("model serialization", error))
    }

    pub fn new(model_bytes: &[u8], features: usize) -> Result<Self, LearnError> {
        if model_bytes.contains(&0) {
            return Err(invalid("model text contains embedded NUL byte"));
        }
        let description = std::str::from_utf8(model_bytes)
            .map_err(|error| model_error("model UTF-8 decode", error))?;
        let ensemble = TreeEnsemble::from_lightgbm_text(description)
            .map_err(|error| model_error("model restore", error))?;
        if features == 0 || ensemble.n_features() != features {
            return Err(invalid("fitted model feature count mismatch"));
        }
        Ok(Self { ensemble, features })
    }

    pub fn predict(&self, values: &[f64]) -> Result<Vec<f64>, LearnError> {
        if values.is_empty() || !values.len().is_multiple_of(self.features) {
            return Err(invalid("fitted prediction block shape is invalid"));
        }
        let n_rows = values.len() / self.features;
        let n_outputs =
            validate_predict_shape(n_rows, self.ensemble.num_outputs(), "fitted prediction")?;
        let view = RowMajorView::try_new(values, n_rows, self.features)
            .map_err(|error| model_error("fitted prediction view", error))?;
        let pool = ThreadPool::new(1).map_err(|error| model_error("thread pool", error))?;
        let mut predictions = vec![0.0_f64; n_rows * n_outputs];
        self.ensemble
            .predict_row_major_f64_into(view, false, &mut predictions, &pool)
            .map_err(|error| model_error("fitted prediction", error))?;
        if n_outputs == 1 {
            if predictions.iter().any(|value| !value.is_finite()) {
                return Err(invalid("fitted predictions have non-finite values"));
            }
            return Ok(predictions);
        }
        if n_outputs >= 3 {
            return reduce_multiclass_probs(&predictions, n_rows, n_outputs);
        }
        Err(invalid("fitted predictions have invalid shape or values"))
    }
}

fn reduce_multiclass_probs(
    raw: &[f64],
    n_rows: usize,
    num_class: usize,
) -> Result<Vec<f64>, LearnError> {
    if num_class < 3 {
        return Err(invalid("multiclass reduction requires num_class >= 3"));
    }
    let expected = n_rows
        .checked_mul(num_class)
        .ok_or_else(|| invalid("multiclass prediction size overflow"))?;
    if raw.len() != expected || raw.iter().any(|value| !value.is_finite()) {
        return Err(LearnError::Model {
            detail: format!(
                "pure-Rust GBDT multiclass predictions are invalid (len={}, expected={expected})",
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

fn prepare_multiclass_labels(labels: &[f32], num_class: usize) -> Result<Vec<f32>, LearnError> {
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

fn validate_sample_weights(
    weights: &[f64],
    expected_len: usize,
    ctx: &str,
) -> Result<(), LearnError> {
    if weights.len() != expected_len {
        return Err(invalid(format!(
            "{ctx} sample_weights length ({}) != expected ({expected_len})",
            weights.len()
        )));
    }
    let mut has_pos = false;
    for (idx, &w) in weights.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(invalid(format!(
                "{ctx} sample_weights[{idx}] must be finite and >= 0.0 (got {w})"
            )));
        }
        if w > 0.0 {
            has_pos = true;
        }
    }
    if !has_pos {
        return Err(invalid(format!(
            "{ctx} sample_weights must contain at least one strictly positive entry"
        )));
    }
    Ok(())
}

fn validate_ranking_inputs(
    labels: &[f32],
    groups: &[u32],
    sample_weights: Option<&[f64]>,
    ctx: &str,
) -> Result<(), LearnError> {
    validate_lambdarank_targets_and_groups_slice(FloatSlice::F32(labels), groups, labels.len())
        .map_err(|err| {
            invalid(format!(
                "{ctx} ranking target/group validation failed (labels must be integers in 0..={LAMBDARANK_MAX_RELEVANCE}, groups positive and summing to n_rows): {err}"
            ))
        })?;
    if let Some(w) = sample_weights {
        validate_sample_weights(w, labels.len(), ctx)?;
        validate_lambdarank_query_weights_slice(FloatSlice::F64(w), groups, labels.len()).map_err(
            |err| {
                invalid(format!(
                    "{ctx} ranking sample_weights must be constant within each query group: {err}"
                ))
            },
        )?;
    }
    Ok(())
}

/// Shared numerical primitive; it creates no production owner or release identity.
pub struct NativeLgbmFit {
    pub model_bytes: Vec<u8>,
    pub predictions: Vec<f64>,
    pub feature_importance: Vec<f64>,
}

/// Result of a research GBDT fit + predict pass.
pub struct ResearchLgbmFit {
    pub predictions: Vec<f64>,
    pub fitted_predictions: Option<Vec<f64>>,
    pub model_text: String,
    pub feature_importance: Vec<f64>,
    pub best_iteration: Option<usize>,
    pub best_score: Option<f64>,
}

/// Extended input for [`fit_predict_research_ext`] unlocking ArborSum `0.2.1`
/// sample weights, `LambdaRank`/`XeNdcg` query groups, `EvalSet` early stopping,
/// and deterministic `train_stride` subsampling.
#[derive(Debug, Clone, Copy)]
pub struct ResearchLgbmFitInput<'a> {
    pub training_features: &'a [f64],
    pub labels: &'a [f32],
    pub inference_features: &'a [f64],
    pub fitted_features: Option<&'a [f64]>,
    pub feature_count: usize,
    pub sample_weights: Option<&'a [f64]>,
    pub groups: Option<&'a [u32]>,
    pub eval_features: Option<&'a [f64]>,
    pub eval_labels: Option<&'a [f32]>,
    pub eval_sample_weights: Option<&'a [f64]>,
    pub eval_groups: Option<&'a [u32]>,
    pub train_stride: usize,
}

struct StridedTrainData {
    features: Vec<f64>,
    labels: Vec<f32>,
    weights: Option<Vec<f64>>,
    groups: Option<Vec<u32>>,
}

fn apply_train_stride(
    features: &[f64],
    labels: &[f32],
    weights: Option<&[f64]>,
    groups: Option<&[u32]>,
    feature_count: usize,
    stride: usize,
) -> Result<StridedTrainData, LearnError> {
    if stride == 0 {
        return Err(invalid("train_stride must be >= 1"));
    }
    if let Some(grps) = groups {
        let mut out_x = Vec::new();
        let mut out_y = Vec::new();
        let mut out_w = weights.map(|_| Vec::new());
        let mut out_g = Vec::new();
        let mut offset = 0usize;
        for (g_idx, &g_len) in grps.iter().enumerate() {
            let g_usize = g_len as usize;
            let end = offset + g_usize;
            if g_idx % stride == 0 {
                out_x.extend_from_slice(&features[offset * feature_count..end * feature_count]);
                out_y.extend_from_slice(&labels[offset..end]);
                if let (Some(src_w), Some(dst_w)) = (weights, out_w.as_mut()) {
                    dst_w.extend_from_slice(&src_w[offset..end]);
                }
                out_g.push(g_len);
            }
            offset = end;
        }
        if out_y.is_empty() {
            return Err(invalid("train_stride eliminated all training groups"));
        }
        Ok(StridedTrainData {
            features: out_x,
            labels: out_y,
            weights: out_w,
            groups: Some(out_g),
        })
    } else {
        let mut out_x = Vec::new();
        let mut out_y = Vec::new();
        let mut out_w = weights.map(|_| Vec::new());
        for row in (0..labels.len()).step_by(stride) {
            out_x.extend_from_slice(&features[row * feature_count..(row + 1) * feature_count]);
            out_y.push(labels[row]);
            if let (Some(src_w), Some(dst_w)) = (weights, out_w.as_mut()) {
                dst_w.push(src_w[row]);
            }
        }
        if out_y.is_empty() {
            return Err(invalid("train_stride eliminated all training rows"));
        }
        Ok(StridedTrainData {
            features: out_x,
            labels: out_y,
            weights: out_w,
            groups: None,
        })
    }
}

/// Fast research GBDT fit + predict backed by pure-Rust `arborsum-gbdt 0.2.1`
/// (preserves exact 0-ULP `1T == NT` determinism).
pub fn fit_predict_research(
    params: &ResearchLgbmParams,
    training_features: &[f64],
    labels: &[f32],
    inference_features: &[f64],
    fitted_features: Option<&[f64]>,
    feature_count: usize,
) -> Result<ResearchLgbmFit, LearnError> {
    let input = ResearchLgbmFitInput {
        training_features,
        labels,
        inference_features,
        fitted_features,
        feature_count,
        sample_weights: None,
        groups: None,
        eval_features: None,
        eval_labels: None,
        eval_sample_weights: None,
        eval_groups: None,
        train_stride: params.train_stride,
    };
    fit_predict_research_ext(params, &input)
}

/// Extended research GBDT fit + predict unlocking ArborSum `0.2.1` sample weights,
/// `LambdaRank`/`XeNdcg` query groups, `EvalSet` early stopping, and `train_stride`.
pub fn fit_predict_research_ext(
    params: &ResearchLgbmParams,
    input: &ResearchLgbmFitInput<'_>,
) -> Result<ResearchLgbmFit, LearnError> {
    params.validate()?;
    let feature_count = input.feature_count;
    let labels = input.labels;
    let training_features = input.training_features;
    let inference_features = input.inference_features;
    let fitted_features = input.fitted_features;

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
    if input.train_stride == 0 {
        return Err(invalid("LightGBM train_stride must be >= 1"));
    }
    if !labels.iter().all(|v| v.is_finite()) {
        return Err(invalid("LightGBM training labels must be finite"));
    }
    if labels.len() > i32::MAX as usize {
        return Err(invalid("LightGBM training row count exceeds i32"));
    }
    let n_inf_rows = inference_features.len() / feature_count;
    if n_inf_rows > i32::MAX as usize {
        return Err(invalid("LightGBM inference row count exceeds i32"));
    }
    if let Some(fit_x) = fitted_features
        && !fit_x.is_empty()
    {
        if !fit_x.len().is_multiple_of(feature_count) {
            return Err(invalid("native LightGBM fitted_features shape is invalid"));
        }
        if fit_x.len() / feature_count > i32::MAX as usize {
            return Err(invalid("LightGBM fitted row count exceeds i32"));
        }
    }
    if let Some(ref mc) = params.monotone_constraints
        && mc.len() != feature_count
    {
        return Err(invalid(format!(
            "LightGBM monotone_constraints length {} does not match feature_count {feature_count}",
            mc.len()
        )));
    }

    let is_ranking = is_ranking_objective(&params.objective);
    if is_ranking {
        let groups = input.groups.ok_or_else(|| {
            invalid(format!(
                "LightGBM ranking objective {:?} requires per-query groups",
                params.objective
            ))
        })?;
        validate_ranking_inputs(labels, groups, input.sample_weights, "training")?;
    } else {
        if input.groups.is_some() {
            return Err(invalid(format!(
                "LightGBM non-ranking objective {:?} does not accept query groups",
                params.objective
            )));
        }
        if let Some(w) = input.sample_weights {
            validate_sample_weights(w, labels.len(), "training")?;
        }
    }

    let has_eval_set = match (input.eval_features, input.eval_labels) {
        (Some(ex), Some(ey)) => {
            if ey.is_empty() || ey.len().checked_mul(feature_count) != Some(ex.len()) {
                return Err(invalid(
                    "LightGBM eval_set features/labels shape is invalid",
                ));
            }
            if !ey.iter().all(|v| v.is_finite()) {
                return Err(invalid("LightGBM eval_set labels must be finite"));
            }
            if is_ranking {
                let eg = input
                    .eval_groups
                    .ok_or_else(|| invalid("LightGBM ranking eval_set requires eval_groups"))?;
                validate_ranking_inputs(ey, eg, input.eval_sample_weights, "eval_set")?;
            } else {
                if input.eval_groups.is_some() {
                    return Err(invalid(
                        "LightGBM non-ranking eval_set does not accept eval_groups",
                    ));
                }
                if let Some(ew) = input.eval_sample_weights {
                    validate_sample_weights(ew, ey.len(), "eval_set")?;
                }
            }
            true
        }
        (None, None) => {
            if input.eval_sample_weights.is_some() || input.eval_groups.is_some() {
                return Err(invalid(
                    "eval_sample_weights / eval_groups provided without eval_features and eval_labels",
                ));
            }
            false
        }
        _ => {
            return Err(invalid(
                "eval_features and eval_labels must both be Some or both be None",
            ));
        }
    };

    let multiclass_k = if is_multiclass_objective(&params.objective) {
        Some(
            params
                .num_class
                .ok_or_else(|| invalid("LightGBM multiclass objective requires num_class >= 3"))?,
        )
    } else {
        None
    };
    let mapped_train_labels: Option<Vec<f32>> = if let Some(k) = multiclass_k {
        Some(prepare_multiclass_labels(labels, k)?)
    } else {
        None
    };
    let base_train_labels = mapped_train_labels.as_deref().unwrap_or(labels);

    let mapped_eval_labels: Option<Vec<f32>> =
        if let (Some(k), Some(ey)) = (multiclass_k, input.eval_labels) {
            Some(prepare_multiclass_labels(ey, k)?)
        } else {
            None
        };

    let strided: Option<StridedTrainData> = if input.train_stride > 1 {
        Some(apply_train_stride(
            training_features,
            base_train_labels,
            input.sample_weights,
            input.groups,
            feature_count,
            input.train_stride,
        )?)
    } else {
        None
    };

    let (eff_x, eff_y, eff_w, eff_g) = match strided.as_ref() {
        Some(s) => (
            s.features.as_slice(),
            s.labels.as_slice(),
            s.weights.as_deref(),
            s.groups.as_deref(),
        ),
        None => (
            training_features,
            base_train_labels,
            input.sample_weights,
            input.groups,
        ),
    };

    let cfg = params.to_boosting_config(has_eval_set)?;
    let pool = ThreadPool::from_config(&cfg.parallelism)
        .map_err(|error| model_error("thread pool", error))?;
    let booster = GbdtBooster::new(cfg).map_err(|error| model_error("configuration", error))?;
    let train_view = RowMajorView::try_new(eff_x, eff_y.len(), feature_count)
        .map_err(|error| model_error("training view", error))?;

    let mut fit_opts = FitOptions::new().with_early_stopping_rtol(params.early_stopping_rtol);
    if let Some(w) = eff_w {
        fit_opts = fit_opts.with_sample_weight_f64(w);
    }
    if let Some(g) = eff_g {
        fit_opts = fit_opts.with_groups(g);
    }
    if has_eval_set {
        let ex = input
            .eval_features
            .ok_or_else(|| invalid("missing eval_features"))?;
        let ey = mapped_eval_labels
            .as_deref()
            .or(input.eval_labels)
            .ok_or_else(|| invalid("missing eval_labels"))?;
        let eval_view = RowMajorView::try_new(ex, ey.len(), feature_count)
            .map_err(|error| model_error("eval view", error))?;
        let mut eval_set = EvalSet::from_block(RowBlockView::from(eval_view), ey);
        if let Some(ew) = input.eval_sample_weights {
            eval_set = eval_set.with_sample_weight_f64(ew);
        }
        if let Some(eg) = input.eval_groups {
            eval_set = eval_set.with_groups(eg);
        }
        fit_opts = fit_opts.with_eval_set(eval_set);
    }

    let model = booster
        .fit_block_with_pool(RowBlockView::from(train_view), eff_y, fit_opts, &pool)
        .map_err(|error| model_error("training", error))?;

    let n_outputs =
        validate_predict_shape(n_inf_rows, model.num_outputs(), "inference prediction")?;
    let inf_view = RowMajorView::try_new(inference_features, n_inf_rows, feature_count)
        .map_err(|error| model_error("inference view", error))?;
    let mut raw_predictions = vec![0.0_f64; n_inf_rows * n_outputs];
    model
        .predict_row_major_f64_into(inf_view, &mut raw_predictions, &pool)
        .map_err(|error| model_error("prediction", error))?;
    let predictions = if let Some(k) = multiclass_k {
        reduce_multiclass_probs(&raw_predictions, n_inf_rows, k)?
    } else {
        if raw_predictions.len() != n_inf_rows
            || raw_predictions.iter().any(|value| !value.is_finite())
        {
            return Err(LearnError::Model {
                detail: "pure-Rust GBDT predictions are invalid".into(),
            });
        }
        raw_predictions
    };

    let fitted_predictions = if let Some(fit_x) = fitted_features {
        if fit_x.is_empty() {
            Some(Vec::new())
        } else {
            let n_fit_rows = fit_x.len() / feature_count;
            let fit_outputs =
                validate_predict_shape(n_fit_rows, model.num_outputs(), "fitted prediction")?;
            let fit_view = RowMajorView::try_new(fit_x, n_fit_rows, feature_count)
                .map_err(|error| model_error("fitted view", error))?;
            let mut raw_fp = vec![0.0_f64; n_fit_rows * fit_outputs];
            model
                .predict_row_major_f64_into(fit_view, &mut raw_fp, &pool)
                .map_err(|error| model_error("fitted prediction", error))?;
            let fp = if let Some(k) = multiclass_k {
                reduce_multiclass_probs(&raw_fp, n_fit_rows, k)?
            } else {
                if raw_fp.len() != n_fit_rows || !raw_fp.iter().all(|value| value.is_finite()) {
                    return Err(LearnError::Model {
                        detail: "pure-Rust GBDT fitted predictions are invalid".into(),
                    });
                }
                raw_fp
            };
            Some(fp)
        }
    } else {
        None
    };

    let model_text = if params.include_model_text {
        let text = model
            .to_lightgbm_text()
            .map_err(|error| model_error("model serialization", error))?;
        if text.as_bytes().contains(&0) {
            return Err(LearnError::Model {
                detail: "pure-Rust GBDT serialized model contains embedded NUL".into(),
            });
        }
        text
    } else {
        String::new()
    };

    let feature_importance = model.feature_importance_gain().to_vec();
    if feature_importance.len() != feature_count
        || feature_importance.iter().any(|value| !value.is_finite())
    {
        return Err(LearnError::Model {
            detail: "pure-Rust GBDT importance shape is invalid".into(),
        });
    }

    Ok(ResearchLgbmFit {
        predictions,
        fitted_predictions,
        model_text,
        feature_importance,
        best_iteration: model.best_iteration(),
        best_score: model.best_score(),
    })
}

fn read_checked_block(
    columns: &dyn FeatureColumnSource,
    chunk: &[usize],
    features: usize,
) -> Result<Vec<f64>, LearnError> {
    let expected = chunk
        .len()
        .checked_mul(features)
        .ok_or_else(|| LearnError::Model {
            detail: "bounded pure-Rust GBDT: block size overflow".into(),
        })?;
    let block = columns.read_rows(chunk)?;
    if block.len() != expected {
        return Err(LearnError::Model {
            detail: format!(
                "bounded pure-Rust GBDT: read_rows returned {} values, expected {expected}",
                block.len()
            ),
        });
    }
    Ok(block)
}

/// Bounded 2-pass streaming GBDT training + restart-verified block prediction over
/// `FeatureColumnSource` using pure-Rust `arborsum-core` and `arborsum-gbdt 0.2.1`.
pub fn fit_native_columns(
    declaration: &LgbmTrainingDecl,
    columns: &dyn FeatureColumnSource,
    rows: &[usize],
    labels: &[f32],
    inference: Range<usize>,
) -> Result<NativeLgbmFit, LearnError> {
    columns.validate()?;
    native_lightgbm_parameters(declaration)?;
    let cfg = declaration.to_boosting_config()?;
    let features = columns.features();
    if features == 0 {
        return Err(LearnError::Model {
            detail: "bounded pure-Rust GBDT: feature count must be > 0".into(),
        });
    }
    let total_rows = columns.rows();
    if rows.is_empty()
        || rows.len() > i32::MAX as usize
        || labels.len() != rows.len()
        || labels.iter().any(|v| !v.is_finite())
        || rows.last().is_some_and(|row| *row >= total_rows)
        || rows.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(LearnError::Model {
            detail: "bounded pure-Rust GBDT: training row/label shape, order or values are invalid"
                .into(),
        });
    }
    if inference.is_empty() || inference.end > total_rows {
        return Err(LearnError::Model {
            detail: "bounded pure-Rust GBDT: empty or out-of-bounds inference range".into(),
        });
    }

    let pool = ThreadPool::from_config(&cfg.parallelism)
        .map_err(|error| model_error("thread pool", error))?;
    let mut builder = StreamingRowBlockBuilder::try_new(
        vec![FeatureKind::Numerical; features],
        cfg.binning,
        cfg.determinism,
    )
    .map_err(|error| model_error("streaming pass-1 init", error))?;

    for chunk in rows.chunks(FEATURE_BLOCK_ROWS) {
        let block = read_checked_block(columns, chunk, features)?;
        let view = RowMajorView::try_new(&block, chunk.len(), features)
            .map_err(|error| model_error("streaming pass-1 view", error))?;
        builder
            .push_pass1(RowBlockView::from(view), &pool)
            .map_err(|error| model_error("streaming pass-1 push", error))?;
    }

    let mut quantizer = builder
        .finish_pass1(&pool)
        .map_err(|error| model_error("streaming pass-1 finish", error))?;

    for chunk in rows.chunks(FEATURE_BLOCK_ROWS) {
        let block = read_checked_block(columns, chunk, features)?;
        let view = RowMajorView::try_new(&block, chunk.len(), features)
            .map_err(|error| model_error("streaming pass-2 view", error))?;
        quantizer
            .push_pass2(RowBlockView::from(view), &pool)
            .map_err(|error| model_error("streaming pass-2 push", error))?;
    }

    let (dataset, mappers) = quantizer
        .finish()
        .map_err(|error| model_error("streaming pass-2 finish", error))?;

    let booster = GbdtBooster::new(cfg).map_err(|error| model_error("configuration", error))?;
    let model = booster
        .fit_quantized_with_pool(&dataset, &mappers, labels, FitOptions::default(), &pool)
        .map_err(|error| model_error("training", error))?;
    drop(dataset);
    drop(mappers);

    if model.n_features() != features {
        return Err(LearnError::Model {
            detail: "bounded pure-Rust GBDT: trained model feature count mismatch".into(),
        });
    }
    let model_text = model
        .to_lightgbm_text()
        .map_err(|error| model_error("model serialization", error))?;
    if model_text.is_empty() {
        return Err(LearnError::Model {
            detail: "bounded pure-Rust GBDT: empty serialized model".into(),
        });
    }
    if model_text.len() > declaration.max_model_bytes_per_window {
        return Err(LearnError::ResourceLimit {
            requested: model_text.len() as u64,
            limit: declaration.max_model_bytes_per_window as u64,
        });
    }
    let model_bytes = model_text.into_bytes();
    if model_bytes.contains(&0) {
        return Err(LearnError::Model {
            detail: "bounded pure-Rust GBDT: embedded model terminator".into(),
        });
    }
    let feature_importance = model.feature_importance_gain().to_vec();
    if feature_importance.len() != features
        || feature_importance.iter().any(|value| !value.is_finite())
    {
        return Err(LearnError::Model {
            detail: "bounded pure-Rust GBDT: trained model importance is nonfinite".into(),
        });
    }
    drop(model);

    let predictor = FittedLgbmPredictor::new(&model_bytes, features)?;
    let serialized = predictor.model_text()?;
    let restored = FittedLgbmPredictor::new(serialized.as_bytes(), features)?;
    let mut predictions = Vec::new();
    predictions
        .try_reserve_exact(inference.len())
        .map_err(|error| LearnError::Model {
            detail: format!("bounded pure-Rust GBDT: {error}"),
        })?;
    for begin in (inference.start..inference.end).step_by(FEATURE_BLOCK_ROWS) {
        let block_rows: Vec<_> = (begin..(begin + FEATURE_BLOCK_ROWS).min(inference.end)).collect();
        let block = read_checked_block(columns, &block_rows, features)?;
        let result = predictor.predict(&block)?;
        let again = restored.predict(&block)?;
        if result
            .iter()
            .zip(again)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(LearnError::Model {
                detail: "bounded pure-Rust GBDT: model/prediction restart mismatch".into(),
            });
        }
        predictions.extend(result);
    }
    columns.validate()?;
    Ok(NativeLgbmFit {
        model_bytes,
        predictions,
        feature_importance,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::gbdt::params::NATIVE_LGBM_PACKAGE_VERSION;

    struct MemoryColumns {
        cols: Vec<Vec<f64>>,
        rows: usize,
    }

    impl FeatureColumnSource for MemoryColumns {
        fn features(&self) -> usize {
            self.cols.len()
        }

        fn rows(&self) -> usize {
            self.rows
        }

        fn validate(&self) -> Result<(), LearnError> {
            Ok(())
        }

        fn gather_column(
            &self,
            feature: usize,
            rows: &[usize],
            consume: &mut dyn FnMut(usize, f64),
        ) -> Result<(), LearnError> {
            let col = self
                .cols
                .get(feature)
                .ok_or_else(|| invalid("feature oob"))?;
            for (pos, &row) in rows.iter().enumerate() {
                let value = *col.get(row).ok_or_else(|| invalid("row oob"))?;
                consume(pos, value);
            }
            Ok(())
        }

        fn read_rows(&self, rows: &[usize]) -> Result<Vec<f64>, LearnError> {
            let mut out = Vec::with_capacity(rows.len() * self.cols.len());
            for &row in rows {
                for col in &self.cols {
                    out.push(*col.get(row).ok_or_else(|| invalid("row oob"))?);
                }
            }
            Ok(out)
        }
    }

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
    fn arborsum_deterministic_1t_equals_4t_regression_and_lambdarank() {
        let n_days = 16usize;
        let per_day = 12usize;
        let n = n_days * per_day;
        let mut train_x = Vec::with_capacity(n * 3);
        let mut y_reg = Vec::with_capacity(n);
        let mut y_rel = Vec::with_capacity(n);
        let mut groups = Vec::with_capacity(n_days);
        let mut query_weights = Vec::with_capacity(n);

        for d in 0..n_days {
            groups.push(per_day as u32);
            let qw = 0.5 + (d as f64) * 0.1;
            for i in 0..per_day {
                let x0 = (i as f64) / (per_day as f64) - 0.5 + 0.02 * (d as f64);
                let x1 = ((d * 5 + i * 3) % 11) as f64 / 11.0 - 0.5;
                let x2 = ((i * 7) % 13) as f64 / 13.0;
                train_x.extend_from_slice(&[x0, x1, x2]);
                y_reg.push((1.8 * x0 - 0.7 * x1) as f32);
                let rel = ((i * 5) / per_day).min(4) as f32;
                y_rel.push(rel);
                query_weights.push(qw);
            }
        }

        // Regression 1T == 4T 0-ULP determinism
        let mut p1 = ResearchLgbmParams::defaults(15);
        p1.num_threads = 1;
        p1.deterministic = true;
        p1.include_model_text = true;
        let mut p4 = p1.clone();
        p4.num_threads = 4;
        let fit1 = fit_predict_research(&p1, &train_x, &y_reg, &train_x, None, 3).unwrap();
        let fit4 = fit_predict_research(&p4, &train_x, &y_reg, &train_x, None, 3).unwrap();
        assert_eq!(fit1.model_text, fit4.model_text);
        for (a, b) in fit1.predictions.iter().zip(&fit4.predictions) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // LambdaRank + query-uniform weights + 1T == 4T 0-ULP determinism
        for obj in ["lambdarank", "rank_xendcg"] {
            let mut r1 = ResearchLgbmParams::defaults(12);
            r1.apply_overrides(&BTreeMap::from([
                ("objective".into(), obj.into()),
                ("learning_rate".into(), "0.1".into()),
                ("min_data_in_leaf".into(), "5".into()),
                ("ndcg_truncation".into(), "5".into()),
            ]))
            .unwrap();
            r1.num_threads = 1;
            r1.include_model_text = true;
            let mut r4 = r1.clone();
            r4.num_threads = 4;

            let inp = ResearchLgbmFitInput {
                training_features: &train_x,
                labels: &y_rel,
                inference_features: &train_x[..per_day * 3],
                fitted_features: None,
                feature_count: 3,
                sample_weights: Some(&query_weights),
                groups: Some(&groups),
                eval_features: None,
                eval_labels: None,
                eval_sample_weights: None,
                eval_groups: None,
                train_stride: 1,
            };
            let rf1 = fit_predict_research_ext(&r1, &inp).unwrap();
            let rf4 = fit_predict_research_ext(&r4, &inp).unwrap();
            assert_eq!(rf1.model_text, rf4.model_text);
            for (a, b) in rf1.predictions.iter().zip(&rf4.predictions) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            // Ranking scores should rank higher-relevance items above lower-relevance items
            assert!(rf1.predictions[per_day - 1] > rf1.predictions[0]);
        }

        // Reject heterogeneous intra-query weights on LambdaRank fail-closed
        let mut bad_w = query_weights.clone();
        bad_w[1] += 0.25;
        let mut r_bad = ResearchLgbmParams::defaults(6);
        r_bad
            .apply_overrides(&BTreeMap::from([
                ("objective".into(), "lambdarank".into()),
                ("min_data_in_leaf".into(), "5".into()),
            ]))
            .unwrap();
        let bad_w_inp = ResearchLgbmFitInput {
            training_features: &train_x,
            labels: &y_rel,
            inference_features: &train_x[..per_day * 3],
            fitted_features: None,
            feature_count: 3,
            sample_weights: Some(&bad_w),
            groups: Some(&groups),
            eval_features: None,
            eval_labels: None,
            eval_sample_weights: None,
            eval_groups: None,
            train_stride: 1,
        };
        assert!(matches!(
            fit_predict_research_ext(&r_bad, &bad_w_inp),
            Err(LearnError::InvalidInput { .. })
        ));

        // Reject out-of-range relevance label (> 30) on LambdaRank fail-closed
        let mut bad_rel = y_rel.clone();
        bad_rel[0] = 31.0;
        let bad_rel_inp = ResearchLgbmFitInput {
            training_features: &train_x,
            labels: &bad_rel,
            inference_features: &train_x[..per_day * 3],
            fitted_features: None,
            feature_count: 3,
            sample_weights: None,
            groups: Some(&groups),
            eval_features: None,
            eval_labels: None,
            eval_sample_weights: None,
            eval_groups: None,
            train_stride: 1,
        };
        assert!(matches!(
            fit_predict_research_ext(&r_bad, &bad_rel_inp),
            Err(LearnError::InvalidInput { .. })
        ));
    }

    #[test]
    fn eval_set_early_stopping_sample_weights_and_train_stride_work() {
        let n = 160usize;
        let mut x = Vec::with_capacity(n * 2);
        let mut y = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            let x0 = -1.5 + 3.0 * (i as f64) / ((n - 1) as f64);
            let x1 = ((i * 7) % 19) as f64 / 19.0 - 0.5;
            x.extend_from_slice(&[x0, x1]);
            y.push((2.0 * x0 - 0.5 * x1) as f32);
            w.push(0.5 + (i as f64) / (n as f64));
        }
        let split = 120usize;
        let mut p = ResearchLgbmParams::defaults(60);
        p.apply_overrides(&BTreeMap::from([
            ("learning_rate".into(), "0.15".into()),
            ("min_data_in_leaf".into(), "8".into()),
            ("early_stopping_rounds".into(), "5".into()),
        ]))
        .unwrap();

        let inp = ResearchLgbmFitInput {
            training_features: &x[..split * 2],
            labels: &y[..split],
            inference_features: &x[split * 2..],
            fitted_features: None,
            feature_count: 2,
            sample_weights: Some(&w[..split]),
            groups: None,
            eval_features: Some(&x[split * 2..]),
            eval_labels: Some(&y[split..]),
            eval_sample_weights: Some(&w[split..]),
            eval_groups: None,
            train_stride: 2,
        };
        let fit = fit_predict_research_ext(&p, &inp).unwrap();
        assert_eq!(fit.predictions.len(), n - split);
        assert!(fit.predictions.iter().all(|v| v.is_finite()));
        assert!(fit.best_iteration.is_some());
        assert!(fit.best_score.is_some_and(f64::is_finite));
    }

    #[test]
    fn fit_native_columns_matches_dense_bit_exact_offline() {
        let n = 120usize;
        let col0: Vec<f64> = (0..n).map(|r| r as f64 / n as f64).collect();
        let col1: Vec<f64> = (0..n).map(|r| (r % 9) as f64 * 0.25).collect();
        let dense_x: Vec<f64> = (0..n).flat_map(|r| [col0[r], col1[r]]).collect();
        let labels: Vec<f32> = (0..n)
            .map(|r| (col0[r] * 1.5 - col1[r] * 0.3) as f32)
            .collect();
        let cols = MemoryColumns {
            cols: vec![col0, col1],
            rows: n,
        };
        let decl = declaration();
        let rows: Vec<usize> = (0..n).collect();
        let bounded = fit_native_columns(&decl, &cols, &rows, &labels, 0..n).unwrap();
        let mut research_params = ResearchLgbmParams::defaults(4);
        research_params.include_model_text = true;
        let research =
            fit_predict_research(&research_params, &dense_x, &labels, &dense_x, None, 2).unwrap();
        assert_eq!(
            research.model_text.as_bytes(),
            bounded.model_bytes.as_slice()
        );
        for (a, b) in research.predictions.iter().zip(&bounded.predictions) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
