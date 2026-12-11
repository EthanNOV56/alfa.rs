//! Information coefficient & centered asymptotic Newey-West/Bartlett HAC inference (ADR-016).
//!
//! Stage 1 owns the core zero-`statrs` Newey-West/Bartlett HAC inference kernel backed by
//! `multiple_testing::two_sided_normal_p` (→ L0 `alfars_finmath::norm_cdf`). Stage 2
//! vertically absorbs streaming multi-horizon Rank IC and rank autocorrelation from `alfars-lab`.

use serde::{Deserialize, Serialize};

use crate::multiple_testing::two_sided_normal_p;

/// Failure reason when centered asymptotic Newey-West/Bartlett HAC cannot be evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HacFailureReason {
    /// Fewer than `2` observations, `lag >= values.len()`, or non-finite input present.
    InsufficientObservations,
    /// Non-finite variance/tolerance internal failure.
    InvalidInput,
    /// Long-run variance fell below `-64 * (lag + 1) * f64::EPSILON * scale`.
    MaterialNegativeLongRunVariance,
    /// Computed standard error equals `0.0` (constant series).
    ZeroStandardError,
}

/// Core output of centered asymptotic Newey-West/Bartlett HAC inference.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HacInferenceResult {
    pub effect: f64,
    pub standard_error: f64,
    pub statistic: f64,
    pub observation_count: usize,
    pub raw_two_sided_p_value: f64,
}

fn normalized_long_run_variance(lrv: f64, tolerance: f64) -> Result<f64, HacFailureReason> {
    if !lrv.is_finite() || !tolerance.is_finite() || tolerance < 0.0 {
        return Err(HacFailureReason::InvalidInput);
    }
    if lrv < -tolerance {
        return Err(HacFailureReason::MaterialNegativeLongRunVariance);
    }
    Ok(if lrv < 0.0 { 0.0 } else { lrv })
}

/// Centered asymptotic Newey-West/Bartlett HAC inference over already-measured
/// observations (`newey-west-centered.v1`, matching `sandwich::NeweyWest(..., prewhite=FALSE,
/// adjust=FALSE)`).
///
/// Uses `1 / n` autocovariance normalization, Bartlett kernel `w_k = 1 - k / (lag + 1)`,
/// scale-aware roundoff guard `tol = 64 * (lag + 1) * f64::EPSILON * scale` (clamping
/// `[-tol, 0)` to `0.0` and failing closed on `< -tol`), and
/// [`two_sided_normal_p`] (zero `statrs`).
pub fn hac_inference(values: &[f64], lag: usize) -> Result<HacInferenceResult, HacFailureReason> {
    if values.len() < 2 || lag >= values.len() || values.iter().any(|value| !value.is_finite()) {
        return Err(HacFailureReason::InsufficientObservations);
    }
    let n = values.len();
    let n_f = n as f64;
    let mean = values.iter().sum::<f64>() / n_f;
    let centered: Vec<f64> = values.iter().map(|value| value - mean).collect();
    let gamma0 = centered.iter().map(|value| value * value).sum::<f64>() / n_f;
    let mut lrv = gamma0;
    let mut scale = gamma0.abs();
    for k in 1..=lag {
        let gamma = (k..n).map(|t| centered[t] * centered[t - k]).sum::<f64>() / n_f;
        let weight = 1.0 - k as f64 / (lag + 1) as f64;
        lrv += 2.0 * weight * gamma;
        scale += 2.0 * (weight * gamma).abs();
    }
    let tolerance = 64.0 * (lag + 1) as f64 * f64::EPSILON * scale;
    lrv = normalized_long_run_variance(lrv, tolerance)?;
    let standard_error = (lrv / n_f).sqrt();
    if standard_error == 0.0 {
        return Err(HacFailureReason::ZeroStandardError);
    }
    let statistic = mean / standard_error;
    let raw_two_sided_p_value = two_sided_normal_p(statistic);
    Ok(HacInferenceResult {
        effect: mean,
        standard_error,
        statistic,
        observation_count: n,
        raw_two_sided_p_value,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Closed-form rational reference for Newey-West/Bartlett (lag=1, prewhite=FALSE, adjust=FALSE)
    /// on the 14-point binary series `[1, 1, -1, 1, 1, 1, -1, 1, 1, 1, 1, -1, 1, -1]`:
    /// - mean   = 3 / 7
    /// - gamma0 = 40 / 49, gamma1 = -92 / 343 => lrv = 188 / 343
    /// - se     = sqrt(94) / 49
    /// - z      = 21 / sqrt(94)
    /// - p      = 2 * Phi(-|z|) = erfc(21 / sqrt(188))
    #[test]
    fn hac_inference_matches_exact_closed_form_rational_bartlett() {
        let series = [
            1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0,
        ];
        let res = hac_inference(&series, 1).expect("evaluated HAC");
        let exp_effect = 3.0 / 7.0;
        let exp_se = 94.0_f64.sqrt() / 49.0;
        let exp_z = 21.0 / 94.0_f64.sqrt();
        let exp_p = 0.030_312_362_447_326_924;

        assert_eq!(res.observation_count, 14);
        assert!((res.effect - exp_effect).abs() < 1e-15);
        assert!((res.standard_error - exp_se).abs() < 1e-15);
        assert!((res.statistic - exp_z).abs() < 1e-14);
        assert!((res.raw_two_sided_p_value - exp_p).abs() < 1e-14);
    }

    #[test]
    fn hac_inference_rejects_degenerate_and_negative_lrv_cases() {
        assert_eq!(
            hac_inference(&[0.5], 0),
            Err(HacFailureReason::InsufficientObservations)
        );
        assert_eq!(
            hac_inference(&[0.1, 0.2], 2),
            Err(HacFailureReason::InsufficientObservations)
        );
        assert_eq!(
            hac_inference(&[0.1, f64::NAN, 0.2], 1),
            Err(HacFailureReason::InsufficientObservations)
        );
        assert_eq!(
            hac_inference(&[0.05, 0.05, 0.05, 0.05], 1),
            Err(HacFailureReason::ZeroStandardError)
        );

        let tol = 1.0e-12;
        assert_eq!(
            normalized_long_run_variance(-2.0 * tol, tol),
            Err(HacFailureReason::MaterialNegativeLongRunVariance)
        );
        assert_eq!(normalized_long_run_variance(-0.5 * tol, tol), Ok(0.0));
        assert_eq!(
            normalized_long_run_variance(f64::NAN, tol),
            Err(HacFailureReason::InvalidInput)
        );
    }
}
