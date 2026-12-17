//! Pure safe Rust ArborSum GBDT booster training, 2-pass streaming quantization, and
//! LightGBM `.txt` serialization/prediction over row-major slices and `FeatureColumnSource`
//! (100% `#![forbid(unsafe_code)]`, zero C/C++ FFI, zero CR-082 warehouse deps).

use std::ops::Range;

use arborsum_core::{
    FeatureKind, RowBlockView, RowMajorView, StreamingRowBlockBuilder, ThreadPool, TreeEnsemble,
};
use arborsum_gbdt::{FitOptions, GbdtBooster};

use super::FeatureColumnSource;
use super::params::{
    LgbmTrainingDecl, ResearchLgbmParams, is_multiclass_objective, native_lightgbm_parameters,
};
use crate::error::{StratError, StratStage};

/// Row block size used for bounded 2-pass streaming quantization and block prediction.
pub const FEATURE_BLOCK_ROWS: usize = 4096;

fn invalid(detail: impl Into<String>) -> StratError {
    StratError::InvalidRequest {
        detail: detail.into(),
    }
}

fn model_error(context: &str, error: impl std::fmt::Display) -> StratError {
    StratError::Model {
        detail: format!("pure-Rust GBDT {context} failed: {error}"),
    }
}

fn validate_predict_shape(
    n_rows: usize,
    n_classes: usize,
    context: &str,
) -> Result<usize, StratError> {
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
    pub fn model_text(&self) -> Result<String, StratError> {
        self.ensemble
            .to_lightgbm_text()
            .map_err(|error| model_error("model serialization", error))
    }

    pub fn new(model_bytes: &[u8], features: usize) -> Result<Self, StratError> {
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

    pub fn predict(&self, values: &[f64]) -> Result<Vec<f64>, StratError> {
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

pub struct ResearchLgbmFit {
    pub predictions: Vec<f64>,
    pub fitted_predictions: Option<Vec<f64>>,
    pub model_text: String,
    pub feature_importance: Vec<f64>,
}

/// Fast research GBDT fit + predict backed by pure-Rust `arborsum-gbdt` without redundant
/// save/reload/re-predict.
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

    let cfg = params.to_boosting_config()?;
    let pool = ThreadPool::from_config(&cfg.parallelism)
        .map_err(|error| model_error("thread pool", error))?;
    let booster = GbdtBooster::new(cfg).map_err(|error| model_error("configuration", error))?;
    let train_view = RowMajorView::try_new(training_features, train_labels.len(), feature_count)
        .map_err(|error| model_error("training view", error))?;
    let model = booster
        .fit_block_with_pool(
            RowBlockView::from(train_view),
            train_labels,
            FitOptions::default(),
            &pool,
        )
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
            return Err(StratError::Model {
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
                    return Err(StratError::Model {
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
            return Err(StratError::Model {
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
        return Err(StratError::Model {
            detail: "pure-Rust GBDT importance shape is invalid".into(),
        });
    }

    Ok(ResearchLgbmFit {
        predictions,
        fitted_predictions,
        model_text,
        feature_importance,
    })
}

fn read_checked_block(
    columns: &dyn FeatureColumnSource,
    chunk: &[usize],
    features: usize,
) -> Result<Vec<f64>, StratError> {
    let expected = chunk
        .len()
        .checked_mul(features)
        .ok_or_else(|| StratError::Model {
            detail: "bounded pure-Rust GBDT: block size overflow".into(),
        })?;
    let block = columns.read_rows(chunk)?;
    if block.len() != expected {
        return Err(StratError::Model {
            detail: format!(
                "bounded pure-Rust GBDT: read_rows returned {} values, expected {expected}",
                block.len()
            ),
        });
    }
    Ok(block)
}

/// Bounded 2-pass streaming GBDT training + restart-verified block prediction over
/// `FeatureColumnSource` using pure-Rust `arborsum-core` (`StreamingRowBlockBuilder` /
/// `StreamingQuantizer`) and `arborsum-gbdt` (`GbdtBooster`).
pub fn fit_native_columns(
    declaration: &LgbmTrainingDecl,
    columns: &dyn FeatureColumnSource,
    rows: &[usize],
    labels: &[f32],
    inference: Range<usize>,
) -> Result<NativeLgbmFit, StratError> {
    columns.validate()?;
    native_lightgbm_parameters(declaration)?;
    let cfg = declaration.to_boosting_config()?;
    let features = columns.features();
    if features == 0 {
        return Err(StratError::Model {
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
        return Err(StratError::Model {
            detail: "bounded pure-Rust GBDT: training row/label shape, order or values are invalid"
                .into(),
        });
    }
    if inference.is_empty() || inference.end > total_rows {
        return Err(StratError::Model {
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
        return Err(StratError::Model {
            detail: "bounded pure-Rust GBDT: trained model feature count mismatch".into(),
        });
    }
    let model_text = model
        .to_lightgbm_text()
        .map_err(|error| model_error("model serialization", error))?;
    if model_text.is_empty() {
        return Err(StratError::Model {
            detail: "bounded pure-Rust GBDT: empty serialized model".into(),
        });
    }
    if model_text.len() > declaration.max_model_bytes_per_window {
        return Err(StratError::ResourceLimit {
            requested: model_text.len() as u64,
            limit: declaration.max_model_bytes_per_window as u64,
            stage: StratStage::ModelPersistence,
        });
    }
    let model_bytes = model_text.into_bytes();
    if model_bytes.contains(&0) {
        return Err(StratError::Model {
            detail: "bounded pure-Rust GBDT: embedded model terminator".into(),
        });
    }
    let feature_importance = model.feature_importance_gain().to_vec();
    if feature_importance.len() != features
        || feature_importance.iter().any(|value| !value.is_finite())
    {
        return Err(StratError::Model {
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
        .map_err(|error| StratError::Model {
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
            return Err(StratError::Model {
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
    use crate::lgbm::params::NATIVE_LGBM_PACKAGE_VERSION;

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

        fn validate(&self) -> Result<(), StratError> {
            Ok(())
        }

        fn gather_column(
            &self,
            feature: usize,
            rows: &[usize],
            consume: &mut dyn FnMut(usize, f64),
        ) -> Result<(), StratError> {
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

        fn read_rows(&self, rows: &[usize]) -> Result<Vec<f64>, StratError> {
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
    fn strat_native_lightgbm_missing_route_exact() {
        let features = (0..80)
            .flat_map(|row| [row as f64 / 80.0, (row % 5) as f64])
            .collect::<Vec<_>>();
        let labels = (0..80).map(|row| row as f32 / 80.0).collect::<Vec<_>>();
        let mut params = ResearchLgbmParams::defaults(4);
        params.include_model_text = true;
        let query = [f64::NAN, f64::NAN, 0.5, f64::NAN];
        let fit = fit_predict_research(&params, &features, &labels, &query, None, 2).unwrap();
        assert_eq!(fit.predictions.len(), 2);
        assert!(fit.predictions.iter().all(|value| value.is_finite()));
        let restored = FittedLgbmPredictor::new(fit.model_text.as_bytes(), 2).unwrap();
        let restored_preds = restored.predict(&query).unwrap();
        for (a, b) in fit.predictions.iter().zip(&restored_preds) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let eligible = query
            .chunks_exact(2)
            .map(|row| row.iter().any(|value| value.is_finite()))
            .collect::<Vec<_>>();
        let stored = fit
            .predictions
            .into_iter()
            .zip(eligible)
            .map(|(value, eligible)| eligible.then_some(value))
            .collect::<Vec<_>>();
        assert_eq!(stored[0], None);
        assert!(stored[1].is_some());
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
        let predictor = FittedLgbmPredictor::new(&bounded.model_bytes, 2).unwrap();
        let replayed = predictor.predict(&dense_x).unwrap();
        assert_eq!(bounded.predictions.len(), replayed.len());
        for (a, b) in bounded.predictions.iter().zip(&replayed) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let mut research_params = ResearchLgbmParams::defaults(4);
        research_params.include_model_text = true;
        let research =
            fit_predict_research(&research_params, &dense_x, &labels, &dense_x, None, 2).unwrap();
        assert_eq!(
            research.model_text.as_bytes(),
            bounded.model_bytes.as_slice()
        );
        assert_eq!(research.feature_importance, bounded.feature_importance);
        for (a, b) in research.predictions.iter().zip(&bounded.predictions) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn arborsum_deterministic_1t_equals_4t_and_supports_goss_huber_l1_binary() {
        let n = 200usize;
        let mut train_x = Vec::with_capacity(n * 3);
        let mut y_reg = Vec::with_capacity(n);
        let mut y_bin = Vec::with_capacity(n);
        for i in 0..n {
            let x0 = -2.0 + 4.0 * (i as f64) / ((n - 1) as f64);
            let x1 = ((i * 11) % 23) as f64 / 23.0 - 0.5;
            let x2 = if i % 13 == 0 {
                f64::NAN
            } else {
                ((i * 7) % 17) as f64 / 17.0
            };
            train_x.extend_from_slice(&[x0, x1, x2]);
            let signal = 1.8 * x0 - 0.9 * x1;
            y_reg.push(signal as f32);
            y_bin.push(if signal > 0.0 { 1.0 } else { 0.0 });
        }

        // Bit-exact 1T == 4T determinism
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

        // GOSS, Huber, L1, and Binary objectives round-trip cleanly via LightGBM .txt
        for (bt, obj, labels) in [
            ("goss", "regression", &y_reg),
            ("gbdt", "huber", &y_reg),
            ("gbdt", "l1", &y_reg),
            ("gbdt", "binary", &y_bin),
        ] {
            let mut p = ResearchLgbmParams::defaults(12);
            p.include_model_text = true;
            p.apply_overrides(&BTreeMap::from([
                ("boosting_type".into(), bt.into()),
                ("objective".into(), obj.into()),
                ("learning_rate".into(), "0.1".into()),
                ("min_data_in_leaf".into(), "10".into()),
            ]))
            .unwrap();
            let fit = fit_predict_research(&p, &train_x, labels, &train_x, None, 3).unwrap();
            assert_eq!(fit.predictions.len(), n);
            assert!(fit.predictions.iter().all(|v| v.is_finite()));
            if obj == "binary" {
                assert!(fit.predictions.iter().all(|v| (0.0..=1.0).contains(v)));
            }
            let restored = FittedLgbmPredictor::new(fit.model_text.as_bytes(), 3).unwrap();
            let replayed = restored.predict(&train_x).unwrap();
            for (a, b) in fit.predictions.iter().zip(&replayed) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[test]
    fn af133_multiclass_three_class_training_prediction_and_label_mapping() {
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
        assert_eq!(params.metric, "multi_logloss");
        assert_eq!(params.num_class, Some(3));
        assert_eq!(params.to_json()["num_class"], 3);

        let fit_012 =
            fit_predict_research(&params, &train_x, &labels_012, &inf_x, Some(&inf_x), 2).unwrap();
        let fit_m101 =
            fit_predict_research(&params, &train_x, &labels_m101, &inf_x, Some(&inf_x), 2).unwrap();

        assert_eq!(fit_012.predictions.len(), 3);
        assert_eq!(fit_m101.predictions.len(), 3);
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
        assert!(fit_012.predictions[0] < -0.5);
        assert!(fit_012.predictions[1].abs() < 0.4);
        assert!(fit_012.predictions[2] > 0.5);
        let restored = FittedLgbmPredictor::new(fit_012.model_text.as_bytes(), 2).unwrap();
        let restored_preds = restored.predict(&inf_x).unwrap();
        for i in 0..3 {
            assert_eq!(
                restored_preds[i].to_bits(),
                fit_012.predictions[i].to_bits()
            );
        }

        // Explicit metric override is preserved.
        let mut custom_metric = ResearchLgbmParams::defaults(10);
        custom_metric
            .apply_overrides(&BTreeMap::from([
                ("objective".into(), "multiclass".into()),
                ("num_class".into(), "3".into()),
                ("metric".into(), "multi_error".into()),
            ]))
            .unwrap();
        assert_eq!(custom_metric.metric, "multi_error");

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
        let n_train = 240;
        let mut train_x = Vec::with_capacity(n_train * 2);
        let mut labels = Vec::with_capacity(n_train);
        for i in 0..n_train {
            let x0 = -2.0 + 4.0 * ((i % 24) as f64) / 23.0;
            let x1 = -2.0 + 4.0 * ((i / 24) as f64) / 9.0;
            let y = (3.0 * x0).sin() + 0.5 * x0 + (2.5 * x1).cos() - 0.4 * x1;
            train_x.push(x0);
            train_x.push(x1);
            labels.push(y as f32);
        }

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

        for g in 0..(n_grid - 1) {
            assert!(
                preds_x0[g + 1] >= preds_x0[g] - 1e-12,
                "monotone +1 violated at step {g}: {} -> {}",
                preds_x0[g],
                preds_x0[g + 1]
            );
        }
        assert!(preds_x0[n_grid - 1] > preds_x0[0] + 0.1);

        for g in 0..(n_grid - 1) {
            assert!(
                preds_x1[g + 1] <= preds_x1[g] + 1e-12,
                "monotone -1 violated at step {g}: {} -> {}",
                preds_x1[g],
                preds_x1[g + 1]
            );
        }
        assert!(preds_x1[n_grid - 1] < preds_x1[0] - 0.1);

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

    #[derive(Clone, Copy)]
    enum FaultyMode {
        ZeroFeatures,
        ShortReadRows,
    }

    struct FaultyColumns {
        mode: FaultyMode,
        rows: usize,
    }

    impl FeatureColumnSource for FaultyColumns {
        fn features(&self) -> usize {
            match self.mode {
                FaultyMode::ZeroFeatures => 0,
                FaultyMode::ShortReadRows => 2,
            }
        }

        fn rows(&self) -> usize {
            self.rows
        }

        fn validate(&self) -> Result<(), StratError> {
            Ok(())
        }

        fn gather_column(
            &self,
            _feature: usize,
            rows: &[usize],
            consume: &mut dyn FnMut(usize, f64),
        ) -> Result<(), StratError> {
            for (pos, &row) in rows.iter().enumerate() {
                consume(pos, row as f64 / self.rows as f64);
            }
            Ok(())
        }

        fn read_rows(&self, rows: &[usize]) -> Result<Vec<f64>, StratError> {
            match self.mode {
                FaultyMode::ShortReadRows => Ok(vec![0.0; rows.len()]),
                FaultyMode::ZeroFeatures => Ok(Vec::new()),
            }
        }
    }

    #[test]
    fn booster_rejects_embedded_nul_non_finite_labels_shape_overflow_and_faulty_sources() {
        assert!(matches!(
            FittedLgbmPredictor::new(b"tree\0corrupt", 2),
            Err(StratError::InvalidRequest { .. })
        ));

        let params = ResearchLgbmParams::defaults(4);
        let train_x = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let inf_x = vec![0.1, 0.2];
        for bad_labels in [
            vec![0.1_f32, f32::NAN, 0.3],
            vec![0.1_f32, f32::INFINITY, 0.3],
            vec![f32::NEG_INFINITY, 0.2, 0.3],
        ] {
            assert!(matches!(
                fit_predict_research(&params, &train_x, &bad_labels, &inf_x, None, 2),
                Err(StratError::InvalidRequest { .. })
            ));
        }

        assert!(validate_predict_shape(0, 1, "test").is_err());
        assert!(validate_predict_shape(i32::MAX as usize + 1, 1, "test").is_err());
        assert!(validate_predict_shape(10, 0, "test").is_err());
        assert_eq!(validate_predict_shape(10, 3, "test").unwrap(), 3);

        assert!(training_allocation(128, 2, 32).is_some());
        assert!(training_allocation(usize::MAX, 2, 32).is_none());
        assert!(training_allocation(128, 0, 32).is_none());

        let rows: Vec<usize> = (0..64).collect();
        let labels: Vec<f32> = (0..64).map(|i| i as f32 / 64.0).collect();
        let decl = declaration();
        for (mode, expected_substr) in [
            (FaultyMode::ZeroFeatures, "feature count must be > 0"),
            (FaultyMode::ShortReadRows, "read_rows returned"),
        ] {
            let src = FaultyColumns { mode, rows: 64 };
            let err = fit_native_columns(&decl, &src, &rows, &labels, 0..64)
                .err()
                .expect("malformed FeatureColumnSource must be rejected cleanly");
            assert!(
                err.to_string().contains(expected_substr),
                "expected error containing {expected_substr:?}, got {err}"
            );
        }

        // Model persistence limit enforcement
        let cols = MemoryColumns {
            cols: vec![
                (0..64).map(|r| r as f64 / 64.0).collect(),
                (0..64).map(|r| (r % 7) as f64).collect(),
            ],
            rows: 64,
        };
        let mut tiny_limit = decl;
        tiny_limit.max_model_bytes_per_window = 16;
        assert!(matches!(
            fit_native_columns(&tiny_limit, &cols, &rows, &labels, 0..64),
            Err(StratError::ResourceLimit {
                stage: StratStage::ModelPersistence,
                ..
            })
        ));
    }
}
