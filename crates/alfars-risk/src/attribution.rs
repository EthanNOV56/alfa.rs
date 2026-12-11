//! Ex-ante portfolio risk attribution (`attribution`; ADR-012).
//!
//! Pure, zero-`nalgebra`, ex-ante risk decomposition over dense row-major `n x n` covariance
//! slices and length-`n` portfolio weight vectors. Depends strictly on `crate::error::RiskError`.

use crate::error::RiskError;

const NON_PSD_NEG_TOL: f64 = -1e-12;
const ZERO_VAR_GUARD: f64 = 1e-300;

fn validate_cov_and_weights(cov: &[f64], weights: &[f64], op: &str) -> Result<usize, RiskError> {
    let n = weights.len();
    let expected = n
        .checked_mul(n)
        .ok_or_else(|| RiskError::InvalidInput(format!("{op} dimension overflow: n={n}")))?;
    if cov.len() != expected {
        return Err(RiskError::InvalidInput(format!(
            "{op} covariance length {} != n*n ({expected})",
            cov.len()
        )));
    }
    if cov.iter().any(|v| !v.is_finite()) {
        return Err(RiskError::InvalidInput(format!(
            "{op} covariance contains non-finite entries"
        )));
    }
    if weights.iter().any(|v| !v.is_finite()) {
        return Err(RiskError::InvalidInput(format!(
            "{op} weights contain non-finite entries"
        )));
    }
    Ok(n)
}

fn sigma_w_and_variance(
    cov: &[f64],
    weights: &[f64],
    op: &str,
) -> Result<(Vec<f64>, f64), RiskError> {
    let n = validate_cov_and_weights(cov, weights, op)?;
    if n == 0 {
        return Ok((Vec::new(), 0.0));
    }
    let mut sigma_w = Vec::with_capacity(n);
    let mut var = 0.0_f64;
    for (row, &wi) in cov.chunks_exact(n).zip(weights) {
        let mut gi = 0.0_f64;
        for (&cij, &wj) in row.iter().zip(weights) {
            gi += cij * wj;
        }
        if !gi.is_finite() {
            return Err(RiskError::ComputationFailed(format!(
                "{op} produced non-finite covariance-weight product"
            )));
        }
        var += wi * gi;
        sigma_w.push(gi);
    }
    if !var.is_finite() {
        return Err(RiskError::ComputationFailed(format!(
            "{op} produced non-finite portfolio variance"
        )));
    }
    Ok((sigma_w, var))
}

/// Ex-ante portfolio variance `w^T Sigma w`.
pub fn portfolio_variance(cov: &[f64], weights: &[f64]) -> Result<f64, RiskError> {
    let n = validate_cov_and_weights(cov, weights, "portfolio_variance")?;
    if n == 0 {
        return Ok(0.0);
    }
    let mut var = 0.0_f64;
    for (row, &wi) in cov.chunks_exact(n).zip(weights) {
        let mut gi = 0.0_f64;
        for (&cij, &wj) in row.iter().zip(weights) {
            gi += cij * wj;
        }
        if !gi.is_finite() {
            return Err(RiskError::ComputationFailed(
                "portfolio_variance produced non-finite covariance-weight product".into(),
            ));
        }
        var += wi * gi;
    }
    if !var.is_finite() {
        return Err(RiskError::ComputationFailed(
            "portfolio_variance produced non-finite variance".into(),
        ));
    }
    Ok(var)
}

/// Ex-ante portfolio volatility `sqrt(w^T Sigma w)`.
///
/// Clamps floating-point roundoff in `[-1e-12, 0.0)` to `0.0`; rejects materially negative
/// variance (`< -1e-12`) with `RiskError::ComputationFailed`.
pub fn portfolio_vol(cov: &[f64], weights: &[f64]) -> Result<f64, RiskError> {
    let var = portfolio_variance(cov, weights)?;
    if var < NON_PSD_NEG_TOL {
        return Err(RiskError::ComputationFailed(format!(
            "portfolio_vol encountered materially negative variance {var} (non-PSD covariance)"
        )));
    }
    if var <= 0.0 {
        return Ok(0.0);
    }
    Ok(var.sqrt())
}

/// Ex-ante marginal risk contribution vector: `MRC_i = (Sigma w)_i / sigma_p` for `i = 0..n`.
///
/// Returns `vec![0.0; n]` when portfolio variance is zero (`var <= 1e-300`), clamps tiny
/// roundoff in `[-1e-12, 0.0)` to zero, and rejects materially negative variance (`< -1e-12`).
pub fn marginal_risk_contribution(cov: &[f64], weights: &[f64]) -> Result<Vec<f64>, RiskError> {
    let (sigma_w, var) = sigma_w_and_variance(cov, weights, "marginal_risk_contribution")?;
    let n = sigma_w.len();
    if var < NON_PSD_NEG_TOL {
        return Err(RiskError::ComputationFailed(format!(
            "marginal_risk_contribution encountered materially negative variance {var} (non-PSD covariance)"
        )));
    }
    if var <= ZERO_VAR_GUARD {
        return Ok(vec![0.0; n]);
    }
    let vol = var.sqrt();
    if vol < ZERO_VAR_GUARD {
        return Ok(vec![0.0; n]);
    }
    let mut mrc = Vec::with_capacity(n);
    for gi in sigma_w {
        let val = gi / vol;
        if !val.is_finite() {
            return Err(RiskError::ComputationFailed(
                "marginal_risk_contribution produced non-finite entry".into(),
            ));
        }
        mrc.push(val);
    }
    Ok(mrc)
}

/// Ex-ante fractional (relative) portfolio risk contributions:
/// `RC_i = w_i * (Sigma w)_i / (w^T Sigma w)` for `i = 0..n` (summing to `1.0` when `w^T Sigma w > 0`).
///
/// Returns `vec![0.0; n]` when portfolio variance is zero (`var <= 1e-300`), clamps tiny
/// roundoff in `[-1e-12, 0.0)` to zero, and rejects materially negative variance (`< -1e-12`).
pub fn risk_contributions(cov: &[f64], weights: &[f64]) -> Result<Vec<f64>, RiskError> {
    let (sigma_w, var) = sigma_w_and_variance(cov, weights, "risk_contributions")?;
    let n = sigma_w.len();
    if var < NON_PSD_NEG_TOL {
        return Err(RiskError::ComputationFailed(format!(
            "risk_contributions encountered materially negative variance {var} (non-PSD covariance)"
        )));
    }
    if var <= ZERO_VAR_GUARD {
        return Ok(vec![0.0; n]);
    }
    let mut rc = Vec::with_capacity(n);
    for (&wi, gi) in weights.iter().zip(sigma_w) {
        let val = (wi * gi) / var;
        if !val.is_finite() {
            return Err(RiskError::ComputationFailed(
                "risk_contributions produced non-finite entry".into(),
            ));
        }
        rc.push(val);
    }
    Ok(rc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euler_decomposition_conservation_and_scale_invariance() {
        let cov = [
            0.040, 0.012, -0.004, //
            0.012, 0.090, 0.015, //
            -0.004, 0.015, 0.025, //
        ];

        // Both long-only and long-short hedged books satisfy Euler identities.
        for weights in [[0.5, 0.3, 0.2], [0.8, -0.5, 0.7], [0.6, 0.0, 0.4]] {
            let var = portfolio_variance(&cov, &weights).unwrap();
            let vol = portfolio_vol(&cov, &weights).unwrap();
            let mrc = marginal_risk_contribution(&cov, &weights).unwrap();
            let rc = risk_contributions(&cov, &weights).unwrap();

            assert!(var > 0.0);
            assert!((vol * vol - var).abs() <= 1e-14);

            // Euler volatility decomposition: sum_i w_i * MRC_i == sigma_p.
            let euler_vol: f64 = weights.iter().zip(&mrc).map(|(w, m)| w * m).sum();
            assert!((euler_vol - vol).abs() <= 1e-14);

            // Fractional risk share conservation: sum_i RC_i == 1.0.
            let rc_sum: f64 = rc.iter().sum();
            assert!((rc_sum - 1.0).abs() <= 1e-14);

            // Component-to-share equivalence: w_i * MRC_i == vol * RC_i.
            for i in 0..3 {
                assert!((weights[i] * mrc[i] - vol * rc[i]).abs() <= 1e-14);
            }

            // Positive scale invariance of MRC and RC; linear scaling of vol.
            let scaled: Vec<f64> = weights.iter().map(|w| 3.5 * w).collect();
            assert!((portfolio_vol(&cov, &scaled).unwrap() - 3.5 * vol).abs() <= 1e-13);
            let mrc_s = marginal_risk_contribution(&cov, &scaled).unwrap();
            let rc_s = risk_contributions(&cov, &scaled).unwrap();
            for i in 0..3 {
                assert!((mrc_s[i] - mrc[i]).abs() <= 1e-14);
                assert!((rc_s[i] - rc[i]).abs() <= 1e-14);
            }
        }
    }

    #[test]
    fn empty_zero_variance_roundoff_and_non_psd_guards() {
        // Empty universe.
        assert_eq!(portfolio_variance(&[], &[]).unwrap(), 0.0);
        assert_eq!(portfolio_vol(&[], &[]).unwrap(), 0.0);
        assert!(marginal_risk_contribution(&[], &[]).unwrap().is_empty());
        assert!(risk_contributions(&[], &[]).unwrap().is_empty());

        // Zero weights and zero covariance -> zero vectors, never NaN.
        let cov = [0.04, 0.01, 0.01, 0.09];
        assert_eq!(portfolio_variance(&cov, &[0.0, 0.0]).unwrap(), 0.0);
        assert_eq!(portfolio_vol(&cov, &[0.0, 0.0]).unwrap(), 0.0);
        assert_eq!(
            marginal_risk_contribution(&cov, &[0.0, 0.0]).unwrap(),
            vec![0.0, 0.0]
        );
        assert_eq!(
            risk_contributions(&cov, &[0.0, 0.0]).unwrap(),
            vec![0.0, 0.0]
        );

        // Tiny negative roundoff in [-1e-12, 0.0) clamped to 0.0 by vol/MRC/RC.
        let tiny_neg = [-5e-13, 0.0, 0.0, 0.0];
        let w = [1.0, 0.0];
        assert_eq!(portfolio_variance(&tiny_neg, &w).unwrap(), -5e-13);
        assert_eq!(portfolio_vol(&tiny_neg, &w).unwrap(), 0.0);
        assert_eq!(
            marginal_risk_contribution(&tiny_neg, &w).unwrap(),
            vec![0.0, 0.0]
        );
        assert_eq!(risk_contributions(&tiny_neg, &w).unwrap(), vec![0.0, 0.0]);

        // Materially negative variance (< -1e-12) rejected by vol/MRC/RC.
        let bad_cov = [-0.01, 0.0, 0.0, 0.04];
        assert_eq!(portfolio_variance(&bad_cov, &w).unwrap(), -0.01);
        assert!(matches!(
            portfolio_vol(&bad_cov, &w),
            Err(RiskError::ComputationFailed(_))
        ));
        assert!(matches!(
            marginal_risk_contribution(&bad_cov, &w),
            Err(RiskError::ComputationFailed(_))
        ));
        assert!(matches!(
            risk_contributions(&bad_cov, &w),
            Err(RiskError::ComputationFailed(_))
        ));

        // Invalid dimensions or non-finite inputs rejected.
        assert!(portfolio_variance(&[1.0, 0.0, 0.0], &[0.5, 0.5]).is_err());
        assert!(portfolio_variance(&cov, &[f64::NAN, 0.5]).is_err());
        assert!(portfolio_vol(&[1.0, f64::INFINITY, 0.0, 1.0], &[0.5, 0.5]).is_err());
    }
}
