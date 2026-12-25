//! Financial domain adapters and explicit re-exports over L2a `alfars-learn::linear`.
//!
//! Keeps only `MissingReason` and `FeatureTransformKind` / `ImputePolicy` adapters here;
//! all Gram Ridge/Lasso/ElasticNet math lives strictly in `alfars-learn::linear`.

use alfars_contracts::market::missing::MissingReason;

pub use alfars_learn::linear::{
    GramStats, LinearModelKind, LinearWfConfig, LinearWindowFit, PrefixGrams, fit_linear_window,
};

use crate::error::StratError;
use crate::preprocess::{
    FeatureTransformKind, ImputePolicy, transform_and_impute_cs_row, transform_cs_row_in_place,
};

fn invalid(detail: impl Into<String>) -> StratError {
    StratError::InvalidRequest {
        detail: detail.into(),
    }
}

/// Financial adapter converting `missing: &[Option<MissingReason>]` to a pure boolean
/// `active_mask` (`missing[cell].is_none()`) and delegating to `alfars_learn::linear::accumulate_per_date_grams`.
pub fn accumulate_per_date_grams(
    feature_matrix: &[f64],
    missing: &[Option<MissingReason>],
    label_plane: &[f64],
    n_dates: usize,
    n_assets: usize,
    n_features: usize,
) -> Result<Vec<GramStats>, StratError> {
    let active_mask: Vec<bool> = missing.iter().map(Option::is_none).collect();
    alfars_learn::linear::accumulate_per_date_grams(
        feature_matrix,
        &active_mask,
        label_plane,
        n_dates,
        n_assets,
        n_features,
    )
    .map_err(StratError::from)
}

/// Score a single unlagged bar-`as_of` cross-section using fitted `(weights, intercept)`.
///
/// Applies [`transform_and_impute_cs_row`] per feature, evaluates `intercept + sum_k w_k * x_k`,
/// and optionally applies cross-sectional Z-score standardization (`post_zscore`).
#[allow(
    clippy::too_many_arguments,
    reason = "single-row linear inference takes explicit raw features, mask, weights, intercept, transform, impute, and post_zscore"
)]
pub fn score_linear_live_row(
    raw_features: &[&[f64]],
    mask: Option<&[bool]>,
    weights: &[f64],
    intercept: f64,
    transform: FeatureTransformKind,
    impute: ImputePolicy,
    post_zscore: bool,
) -> Result<Vec<f64>, StratError> {
    let Some(first_feat) = raw_features.first() else {
        return Err(invalid(
            "score_linear_live_row: feature count mismatch with weights",
        ));
    };
    if raw_features.len() != weights.len() {
        return Err(invalid(format!(
            "score_linear_live_row: feature count {} != weights length {}",
            raw_features.len(),
            weights.len()
        )));
    }
    let n = first_feat.len();
    for (idx, row) in raw_features.iter().enumerate() {
        if row.len() != n {
            return Err(invalid(format!(
                "score_linear_live_row: raw_features[{idx}] length {} != expected {n}",
                row.len()
            )));
        }
    }
    if let Some(m) = mask
        && m.len() != n
    {
        return Err(invalid(format!(
            "score_linear_live_row: mask length {} != expected {n}",
            m.len()
        )));
    }
    let transformed: Vec<Vec<f64>> = raw_features
        .iter()
        .map(|f| transform_and_impute_cs_row(f, mask, transform, impute))
        .collect();
    let mut out = vec![f64::NAN; n];
    for (i, out_slot) in out.iter_mut().enumerate().take(n) {
        if !mask.is_none_or(|m| m.get(i).copied().unwrap_or(false)) {
            continue;
        }
        let mut acc = intercept;
        let mut ok = true;
        for (tr_row, &coef) in transformed.iter().zip(weights) {
            let v = tr_row.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                ok = false;
                break;
            }
            acc += v * coef;
        }
        if ok && acc.is_finite() {
            *out_slot = acc;
        }
    }
    if post_zscore {
        transform_cs_row_in_place(&mut out, FeatureTransformKind::CsZScore);
    }
    Ok(out)
}

/// Apply daily cross-sectional Z-score standardization to an OOS prediction plane `[T, N]`.
pub fn post_zscore_plane(values: &mut [f64], n_dates: usize, n_assets: usize) {
    if n_assets == 0 {
        return;
    }
    for row in values.chunks_exact_mut(n_assets).take(n_dates) {
        transform_cs_row_in_place(row, FeatureTransformKind::CsZScore);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocess::{FactorPanelView, prepare_feature_matrix};
    use alfars_core::ids::InstrumentId;
    use alfars_core::time::TradingDate;

    #[test]
    fn post_zscore_plane_and_missing_reason_gram_adapter_match_parity() {
        let mut plane = vec![1.0, 2.0, 3.0, 10.0, f64::NAN, 20.0];
        post_zscore_plane(&mut plane, 2, 3);
        let exp0 = transform_and_impute_cs_row(
            &[1.0, 2.0, 3.0],
            None,
            FeatureTransformKind::CsZScore,
            ImputePolicy::Drop,
        );
        for (a, e) in plane[0..3].iter().zip(&exp0) {
            assert_eq!(a.to_bits(), e.to_bits());
        }

        let dates: Vec<TradingDate> = (0..2).map(|i| TradingDate::from_days(19_800 + i)).collect();
        let instruments: Vec<InstrumentId> = (1..=3).map(InstrumentId).collect();
        let vals = vec![
            Some(1.0),
            Some(2.0),
            Some(3.0),
            Some(4.0),
            Some(5.0),
            Some(6.0),
        ];
        let miss = vec![
            None,
            Some(MissingReason::NotTradable),
            None,
            None,
            None,
            None,
        ];
        let panel = FactorPanelView {
            dates: &dates,
            instruments: &instruments,
            values: &vals,
            missing: &miss,
        };
        let (x, cell_missing) = prepare_feature_matrix(
            &[panel],
            None,
            FeatureTransformKind::CsRank,
            Some(ImputePolicy::Median),
        )
        .unwrap();
        let labels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let grams = accumulate_per_date_grams(&x, &cell_missing, &labels, 2, 3, 1).unwrap();
        assert_eq!(grams[0].n(), 2);
        assert_eq!(grams[1].n(), 3);
    }
}
