//! Parameterized cross-sectional structural factor-covariance estimator (`factor_model`).
//!
//! Estimates an ex-ante low-rank-plus-diagonal covariance matrix
//! $\Sigma = B F B^\top + \operatorname{diag}(D)$ over a trailing `(t_rows, n_assets)` return
//! window from arbitrary continuous style exposures, categorical group memberships, and an
//! optional market intercept:
//! - Per-date cross-sectional weighted Ridge regression delegated to `so_reg::RidgeModel::fit`.
//! - Diagonal shrinkage + positive ridge nugget on sample factor covariance $F$ (`ddof = 1`),
//!   factorized via `so_linalg::SymEigSolver` into exact row-major `(K, N)`
//!   [`LowRankCovariance`] factors $\tilde{B} = L_F^\top B^\top$ (`Sigma = diag(D) + B_tilde^T B_tilde`).
//! - NaN-aware per-asset residual variance (`ddof = 1`) with median fallback for sparse assets,
//!   optional quantile winsorization, and hard `[idio_var_floor, idio_var_ceil]` clamping.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use so_linalg::{Mat, Par, SymEigSolver, mat_ref_row_major};
use so_reg::RidgeModel;

use crate::cov::LowRankCovariance;
use crate::error::RiskError;

#[inline]
fn canonicalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// R7 linear interpolation quantile over a non-empty ascending-sorted slice (`q in [0, 1]`).
fn linear_quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 || q <= 0.0 {
        return sorted[0];
    }
    if q >= 1.0 {
        return sorted[n - 1];
    }
    let h = q * ((n - 1) as f64);
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let frac = h - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Declarative configuration for [`estimate_structural_factor_risk`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuralFactorRiskConfig {
    /// Minimum number of valid cross-sectional return dates required (`>= 2`).
    pub min_obs: usize,
    /// Minimum number of finite asset returns required on a date to estimate factor returns (`>= 2`).
    pub min_cs_obs: usize,
    /// Minimum member count for a non-negative `group_id` to emit an indicator column (`>= 1`).
    pub min_group_members: usize,
    /// Whether to append a unit market-intercept column $\mathbf{1}_N$ to loading matrix $B$.
    pub include_intercept: bool,
    /// Positive $L_2$ Ridge penalty $\lambda_{\text{cs}} > 0$ on cross-sectional factor returns.
    pub ridge_lambda: f64,
    /// Positive return-variance annualization multiplier (e.g. `252.0` for daily, `1.0` for unscaled).
    pub annualization: f64,
    /// Diagonal shrinkage intensity $\delta_F \in [0.0, 1.0]$ applied to raw factor covariance $\hat{F}$.
    pub factor_cov_shrinkage: f64,
    /// Non-negative isotropic ridge nugget $\epsilon_F \ge 0.0$ added to the diagonal of $F$.
    pub factor_cov_ridge: f64,
    /// Optional `(q_lo, q_hi)` quantile winsorization bounds in `[0.0, 1.0]` on idiosyncratic variances.
    pub idio_winsor_quantiles: Option<(f64, f64)>,
    /// Strictly positive lower floor on annualized idiosyncratic variance (`> 0.0`).
    pub idio_var_floor: f64,
    /// Upper ceiling on annualized idiosyncratic variance (`>= idio_var_floor`).
    pub idio_var_ceil: f64,
}

impl Default for StructuralFactorRiskConfig {
    fn default() -> Self {
        Self {
            min_obs: 20,
            min_cs_obs: 5,
            min_group_members: 3,
            include_intercept: true,
            ridge_lambda: 1e-2,
            annualization: 252.0,
            factor_cov_shrinkage: 0.15,
            factor_cov_ridge: 1e-5,
            idio_winsor_quantiles: None,
            idio_var_floor: 0.01,
            idio_var_ceil: 0.81,
        }
    }
}

impl StructuralFactorRiskConfig {
    /// Validate all structural factor risk configuration invariants fail-closed.
    pub fn validate(&self) -> Result<(), RiskError> {
        if self.min_obs < 2 {
            return Err(RiskError::InvalidInput(format!(
                "StructuralFactorRiskConfig requires min_obs >= 2, got {}",
                self.min_obs
            )));
        }
        if self.min_cs_obs < 2 {
            return Err(RiskError::InvalidInput(format!(
                "StructuralFactorRiskConfig requires min_cs_obs >= 2, got {}",
                self.min_cs_obs
            )));
        }
        if self.min_group_members == 0 {
            return Err(RiskError::InvalidInput(
                "StructuralFactorRiskConfig requires min_group_members >= 1".into(),
            ));
        }
        if !self.ridge_lambda.is_finite() || self.ridge_lambda <= 0.0 {
            return Err(RiskError::InvalidInput(format!(
                "StructuralFactorRiskConfig requires finite ridge_lambda > 0.0, got {}",
                self.ridge_lambda
            )));
        }
        if !self.annualization.is_finite() || self.annualization <= 0.0 {
            return Err(RiskError::InvalidInput(format!(
                "StructuralFactorRiskConfig requires finite annualization > 0.0, got {}",
                self.annualization
            )));
        }
        if !self.factor_cov_shrinkage.is_finite()
            || !(0.0..=1.0).contains(&self.factor_cov_shrinkage)
        {
            return Err(RiskError::InvalidInput(format!(
                "StructuralFactorRiskConfig requires factor_cov_shrinkage in [0.0, 1.0], got {}",
                self.factor_cov_shrinkage
            )));
        }
        if !self.factor_cov_ridge.is_finite() || self.factor_cov_ridge < 0.0 {
            return Err(RiskError::InvalidInput(format!(
                "StructuralFactorRiskConfig requires finite factor_cov_ridge >= 0.0, got {}",
                self.factor_cov_ridge
            )));
        }
        if let Some((q_lo, q_hi)) = self.idio_winsor_quantiles
            && (!q_lo.is_finite() || !q_hi.is_finite() || q_lo < 0.0 || q_lo > q_hi || q_hi > 1.0)
        {
            return Err(RiskError::InvalidInput(format!(
                "StructuralFactorRiskConfig requires 0.0 <= q_lo <= q_hi <= 1.0, got ({q_lo}, {q_hi})"
            )));
        }
        if !self.idio_var_floor.is_finite()
            || !self.idio_var_ceil.is_finite()
            || self.idio_var_floor <= 0.0
            || self.idio_var_floor > self.idio_var_ceil
        {
            return Err(RiskError::InvalidInput(format!(
                "StructuralFactorRiskConfig requires 0.0 < idio_var_floor <= idio_var_ceil, got [{}, {}]",
                self.idio_var_floor, self.idio_var_ceil
            )));
        }
        Ok(())
    }
}

/// Fitted structural factor covariance decomposition $\Sigma = B F B^\top + \operatorname{diag}(D)$.
#[derive(Debug, Clone, PartialEq)]
pub struct StructuralFactorRiskEstimate {
    /// Zero-copy low-rank-plus-diagonal covariance (`diag = D`, `factors_k_by_n = L_F^T B^T`
    /// row-major `(n_factors, n_assets)` so `Sigma = diag(D) + factors^T factors`).
    pub low_rank: LowRankCovariance,
    /// Row-major `(n_assets, n_factors)` structural loading matrix $B$.
    pub loadings: Vec<f64>,
    /// Row-major `(n_factors, n_factors)` shrunk symmetric PSD factor covariance $F$.
    pub factor_cov: Vec<f64>,
    /// Per-asset clamped/winsorized idiosyncratic variances $D$ (length `n_assets`).
    pub idio_var: Vec<f64>,
    /// Row-major `(n_valid_dates, n_factors)` estimated cross-sectional factor return series.
    pub factor_returns: Vec<f64>,
    /// Sorted ascending non-negative group IDs retained as indicator columns in $B$.
    pub active_group_ids: Vec<i64>,
    /// Number of continuous style columns $K_s$.
    pub n_styles: usize,
    /// Number of retained categorical group indicator columns $K_{\text{grp}}$.
    pub n_groups: usize,
    /// Whether $B$ ends with a unit market-intercept column $\mathbf{1}_N$.
    pub has_intercept: bool,
    /// Total factor count $K = K_s + K_{\text{grp}} + \mathbf{1}_{\text{int}}$.
    pub n_factors: usize,
    /// Number of valid cross-sectional dates used to estimate $F$ and $D$.
    pub n_valid_dates: usize,
}

/// Estimate an ex-ante structural factor risk model over a causal trailing `(t_rows, n_assets)`
/// return window.
///
/// - **Fail-closed**: rejects invalid config parameters, shape mismatches, non-finite `styles`,
///   `±Inf` entries in `returns` (`NaN` denotes missing/unlisted in masked windows), non-positive
///   or non-finite `regression_weights`, zero total factors ($K = 0$), or fewer than `cfg.min_obs`
///   valid cross-sectional dates.
/// - **Cross-sectional Ridge**: normalizes positive `regression_weights` to mean `1.0` on each
///   date's active asset set $S_t$ (`|S_t| >= cfg.min_cs_obs`) so `cfg.ridge_lambda` is
///   scale-invariant, and delegates each date's solve to `so_reg::RidgeModel::fit`.
/// - **Transpose layout invariant**: `low_rank.factors_k_by_n` has shape `(n_factors, n_assets)`
///   storing $\tilde{B} = L_F^\top B^\top$, guaranteeing `low_rank.to_dense()` equals
///   $B F B^\top + \operatorname{diag}(D)$ to machine precision.
#[allow(
    clippy::too_many_arguments,
    reason = "Stateless L2 kernel takes flat row-major return/style/group/weight slices alongside dimensions and config"
)]
pub fn estimate_structural_factor_risk(
    returns: &[f64],
    t_rows: usize,
    n_assets: usize,
    styles: Option<&[f64]>,
    n_styles: usize,
    group_ids: Option<&[i64]>,
    regression_weights: Option<&[f64]>,
    cfg: &StructuralFactorRiskConfig,
) -> Result<StructuralFactorRiskEstimate, RiskError> {
    cfg.validate()?;
    if n_assets < cfg.min_cs_obs {
        return Err(RiskError::InvalidInput(format!(
            "estimate_structural_factor_risk requires n_assets >= min_cs_obs ({}), got {n_assets}",
            cfg.min_cs_obs
        )));
    }
    if t_rows < cfg.min_obs {
        return Err(RiskError::InvalidInput(format!(
            "estimate_structural_factor_risk requires t_rows >= min_obs ({}), got {t_rows}",
            cfg.min_obs
        )));
    }
    let expected_ret = t_rows.checked_mul(n_assets).ok_or_else(|| {
        RiskError::InvalidInput("estimate_structural_factor_risk return matrix overflow".into())
    })?;
    if returns.len() != expected_ret {
        return Err(RiskError::InvalidInput(format!(
            "estimate_structural_factor_risk returns length {} != t_rows*n_assets ({expected_ret})",
            returns.len()
        )));
    }
    if returns.iter().any(|v| v.is_infinite()) {
        return Err(RiskError::InvalidInput(
            "estimate_structural_factor_risk returns contains infinite entries".into(),
        ));
    }

    let style_slice: &[f64] = if n_styles == 0 {
        if let Some(s) = styles
            && !s.is_empty()
        {
            return Err(RiskError::InvalidInput(format!(
                "estimate_structural_factor_risk styles slice must be empty when n_styles == 0, got len {}",
                s.len()
            )));
        }
        &[]
    } else {
        let Some(s) = styles else {
            return Err(RiskError::InvalidInput(format!(
                "estimate_structural_factor_risk missing styles slice for n_styles={n_styles}"
            )));
        };
        let expected_styles = n_assets.checked_mul(n_styles).ok_or_else(|| {
            RiskError::InvalidInput("estimate_structural_factor_risk styles overflow".into())
        })?;
        if s.len() != expected_styles {
            return Err(RiskError::InvalidInput(format!(
                "estimate_structural_factor_risk styles length {} != n_assets*n_styles ({expected_styles})",
                s.len()
            )));
        }
        if s.iter().any(|v| !v.is_finite()) {
            return Err(RiskError::InvalidInput(
                "estimate_structural_factor_risk styles contains non-finite entries".into(),
            ));
        }
        s
    };

    if let Some(gids) = group_ids
        && gids.len() != n_assets
    {
        return Err(RiskError::InvalidInput(format!(
            "estimate_structural_factor_risk group_ids length {} != n_assets ({n_assets})",
            gids.len()
        )));
    }
    if let Some(weights) = regression_weights {
        if weights.len() != n_assets {
            return Err(RiskError::InvalidInput(format!(
                "estimate_structural_factor_risk regression_weights length {} != n_assets ({n_assets})",
                weights.len()
            )));
        }
        if weights.iter().any(|w| !w.is_finite() || *w <= 0.0) {
            return Err(RiskError::InvalidInput(
                "estimate_structural_factor_risk regression_weights must be finite and > 0.0"
                    .into(),
            ));
        }
    }

    // 1. Assemble loading matrix B in R^{N x K}: [styles | active group dummies | optional intercept].
    let mut active_group_ids = Vec::new();
    if let Some(gids) = group_ids {
        let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
        for &gid in gids {
            if gid >= 0 {
                *counts.entry(gid).or_insert(0) += 1;
            }
        }
        for (gid, count) in counts {
            if count >= cfg.min_group_members {
                active_group_ids.push(gid);
            }
        }
    }
    let n_groups = active_group_ids.len();
    let n_factors = n_styles
        .checked_add(n_groups)
        .and_then(|v| v.checked_add(usize::from(cfg.include_intercept)))
        .ok_or_else(|| {
            RiskError::InvalidInput("estimate_structural_factor_risk factor count overflow".into())
        })?;
    if n_factors == 0 {
        return Err(RiskError::InvalidInput(
            "estimate_structural_factor_risk produced 0 factors; supply styles, qualifying groups, or include_intercept=true"
                .into(),
        ));
    }

    let b_len = n_assets.checked_mul(n_factors).ok_or_else(|| {
        RiskError::InvalidInput("estimate_structural_factor_risk loading matrix overflow".into())
    })?;
    let mut loadings = vec![0.0_f64; b_len];
    for i in 0..n_assets {
        let b_row = &mut loadings[i * n_factors..(i + 1) * n_factors];
        if n_styles > 0 {
            b_row[..n_styles].copy_from_slice(&style_slice[i * n_styles..(i + 1) * n_styles]);
        }
        if let Some(gids) = group_ids {
            let gid = gids[i];
            if gid >= 0
                && let Ok(pos) = active_group_ids.binary_search(&gid)
            {
                b_row[n_styles + pos] = 1.0;
            }
        }
        if cfg.include_intercept {
            b_row[n_factors - 1] = 1.0;
        }
    }

    // 2. Per-date cross-sectional weighted Ridge factor returns via `so_reg::RidgeModel::fit`.
    let mut factor_returns = Vec::with_capacity(
        t_rows
            .checked_mul(n_factors)
            .ok_or_else(|| RiskError::InvalidInput("factor_returns capacity overflow".into()))?,
    );
    let mut asset_residuals: Vec<Vec<f64>> =
        (0..n_assets).map(|_| Vec::with_capacity(t_rows)).collect();
    let mut active_idx = Vec::with_capacity(n_assets);
    let mut sqrt_q_buf = Vec::with_capacity(n_assets);
    let mut y_buf = Vec::with_capacity(n_assets);
    let mut n_valid_dates = 0_usize;

    let all_complete = returns.iter().all(|v| v.is_finite());
    let complete_x_opt: Option<(Mat<f64>, Vec<f64>)> = if all_complete {
        let sqrt_q: Vec<f64> = if let Some(q) = regression_weights {
            let q_mean = q.iter().sum::<f64>() / (n_assets as f64);
            if !q_mean.is_finite() || q_mean <= 0.0 {
                return Err(RiskError::ComputationFailed(
                    "estimate_structural_factor_risk regression_weights mean overflowed".into(),
                ));
            }
            q.iter().map(|&qi| (qi / q_mean).sqrt()).collect()
        } else {
            vec![1.0_f64; n_assets]
        };
        let x_mat = Mat::from_fn(n_assets, n_factors, |i, j| {
            sqrt_q[i] * loadings[i * n_factors + j]
        });
        Some((x_mat, sqrt_q))
    } else {
        None
    };

    for (t, ret_row) in returns.chunks_exact(n_assets).enumerate() {
        if let Some((ref x_full, ref sqrt_q_full)) = complete_x_opt {
            y_buf.clear();
            for i in 0..n_assets {
                y_buf.push(sqrt_q_full[i] * ret_row[i]);
            }
            let fit = RidgeModel::fit(x_full.as_ref(), &y_buf, cfg.ridge_lambda, false).map_err(
                |err| {
                    RiskError::ComputationFailed(format!(
                        "cross-sectional Ridge failed on date {t}: {err}"
                    ))
                },
            )?;
            if fit.coefficients.iter().any(|v| !v.is_finite()) {
                return Err(RiskError::ComputationFailed(format!(
                    "cross-sectional Ridge produced non-finite factor returns on date {t}"
                )));
            }
            for i in 0..n_assets {
                let b_row = &loadings[i * n_factors..(i + 1) * n_factors];
                let mut fitted = 0.0_f64;
                for j in 0..n_factors {
                    fitted += b_row[j] * fit.coefficients[j];
                }
                let resid = ret_row[i] - fitted;
                if !resid.is_finite() {
                    return Err(RiskError::ComputationFailed(format!(
                        "cross-sectional residual non-finite on date {t}, asset {i}"
                    )));
                }
                asset_residuals[i].push(resid);
            }
            factor_returns.extend_from_slice(&fit.coefficients);
            n_valid_dates += 1;
        } else {
            active_idx.clear();
            for (i, &r_ti) in ret_row.iter().enumerate() {
                if r_ti.is_finite() {
                    active_idx.push(i);
                }
            }
            let m_t = active_idx.len();
            if m_t < cfg.min_cs_obs {
                continue;
            }
            sqrt_q_buf.clear();
            if let Some(q) = regression_weights {
                let q_sum: f64 = active_idx.iter().map(|&i| q[i]).sum();
                let q_mean = q_sum / (m_t as f64);
                if !q_mean.is_finite() || q_mean <= 0.0 {
                    return Err(RiskError::ComputationFailed(format!(
                        "cross-sectional regression_weights mean non-finite on date {t}"
                    )));
                }
                for &i in &active_idx {
                    sqrt_q_buf.push((q[i] / q_mean).sqrt());
                }
            } else {
                sqrt_q_buf.resize(m_t, 1.0);
            }
            y_buf.clear();
            for (a, &i) in active_idx.iter().enumerate() {
                y_buf.push(sqrt_q_buf[a] * ret_row[i]);
            }
            let x_sub = Mat::from_fn(m_t, n_factors, |a, j| {
                sqrt_q_buf[a] * loadings[active_idx[a] * n_factors + j]
            });
            let fit = RidgeModel::fit(x_sub.as_ref(), &y_buf, cfg.ridge_lambda, false).map_err(
                |err| {
                    RiskError::ComputationFailed(format!(
                        "masked cross-sectional Ridge failed on date {t}: {err}"
                    ))
                },
            )?;
            if fit.coefficients.iter().any(|v| !v.is_finite()) {
                return Err(RiskError::ComputationFailed(format!(
                    "masked cross-sectional Ridge produced non-finite factor returns on date {t}"
                )));
            }
            for &i in &active_idx {
                let b_row = &loadings[i * n_factors..(i + 1) * n_factors];
                let mut fitted = 0.0_f64;
                for j in 0..n_factors {
                    fitted += b_row[j] * fit.coefficients[j];
                }
                let resid = ret_row[i] - fitted;
                if !resid.is_finite() {
                    return Err(RiskError::ComputationFailed(format!(
                        "masked cross-sectional residual non-finite on date {t}, asset {i}"
                    )));
                }
                asset_residuals[i].push(resid);
            }
            factor_returns.extend_from_slice(&fit.coefficients);
            n_valid_dates += 1;
        }
    }

    if n_valid_dates < cfg.min_obs {
        return Err(RiskError::InvalidInput(format!(
            "estimate_structural_factor_risk found only {n_valid_dates} valid dates (< min_obs={})",
            cfg.min_obs
        )));
    }

    // 3. PSD-guaranteed factor covariance shrinkage & L_F^T B^T factorization.
    let mut factor_cov = vec![0.0_f64; n_factors * n_factors];
    if n_factors == 1 {
        let raw_var = so_stats::variance(&factor_returns, 1).map_err(|err| {
            RiskError::ComputationFailed(format!("factor variance failed: {err}"))
        })?;
        let f00 = raw_var.max(0.0) * cfg.annualization + cfg.factor_cov_ridge;
        if !f00.is_finite() {
            return Err(RiskError::ComputationFailed(
                "factor covariance overflowed finite f64".into(),
            ));
        }
        factor_cov[0] = canonicalize_zero(f00);
    } else {
        let f_view = mat_ref_row_major(&factor_returns, n_valid_dates, n_factors).map_err(|e| {
            RiskError::ComputationFailed(format!("factor_returns view failed: {e}"))
        })?;
        let raw_cov = so_stats::cov_matrix(f_view, 1).map_err(|err| {
            RiskError::ComputationFailed(format!("factor cov_matrix failed: {err}"))
        })?;
        let off_scale = 1.0 - cfg.factor_cov_shrinkage;
        for j in 0..n_factors {
            let d_jj = (raw_cov[(j, j)].max(0.0)) * cfg.annualization + cfg.factor_cov_ridge;
            if !d_jj.is_finite() {
                return Err(RiskError::ComputationFailed(
                    "factor covariance diagonal overflowed finite f64".into(),
                ));
            }
            factor_cov[j * n_factors + j] = canonicalize_zero(d_jj);
            for l in (j + 1)..n_factors {
                let sym = 0.5 * (raw_cov[(j, l)] + raw_cov[(l, j)]) * cfg.annualization;
                let shrunk = if cfg.factor_cov_shrinkage == 1.0 {
                    0.0
                } else {
                    canonicalize_zero(off_scale * sym)
                };
                if !shrunk.is_finite() {
                    return Err(RiskError::ComputationFailed(
                        "factor covariance off-diagonal overflowed finite f64".into(),
                    ));
                }
                factor_cov[j * n_factors + l] = shrunk;
                factor_cov[l * n_factors + j] = shrunk;
            }
        }
    }

    // Factor F = L_F L_F^T via symmetric eigendecomposition and form row-major (K, N)
    // factors_k_by_n[r * N + i] = sum_j (L_F)_{j, r} * B_{i, j}.
    let mut factors_k_by_n = vec![0.0_f64; b_len];
    if n_factors == 1 {
        let root = factor_cov[0].max(0.0).sqrt();
        for i in 0..n_assets {
            factors_k_by_n[i] = canonicalize_zero(root * loadings[i]);
        }
    } else {
        let f_mat = Mat::from_fn(n_factors, n_factors, |r, c| factor_cov[r * n_factors + c]);
        let eig = SymEigSolver::factor_with_par(f_mat.as_ref(), Par::Seq).map_err(|err| {
            RiskError::ComputationFailed(format!(
                "factor covariance eigendecomposition failed: {err}"
            ))
        })?;
        let evals = eig.eigenvalues();
        let evecs = eig.eigenvectors();
        let mut l_f_col = vec![0.0_f64; n_factors];
        for r in 0..n_factors {
            let lam = evals[r];
            if !lam.is_finite() {
                return Err(RiskError::ComputationFailed(
                    "factor covariance produced non-finite eigenvalue".into(),
                ));
            }
            let root = lam.max(0.0).sqrt();
            if root == 0.0 {
                continue;
            }
            for (j, slot) in l_f_col.iter_mut().enumerate() {
                *slot = evecs[(j, r)] * root;
            }
            let dst_row = &mut factors_k_by_n[r * n_assets..(r + 1) * n_assets];
            for (i, dst) in dst_row.iter_mut().enumerate() {
                let b_row = &loadings[i * n_factors..(i + 1) * n_factors];
                let mut acc = 0.0_f64;
                for j in 0..n_factors {
                    acc += l_f_col[j] * b_row[j];
                }
                if !acc.is_finite() {
                    return Err(RiskError::ComputationFailed(
                        "low-rank factor loading overflowed finite f64".into(),
                    ));
                }
                *dst = canonicalize_zero(acc);
            }
        }
    }

    // 4. Idiosyncratic variance estimation (`ddof = 1`), sparse-asset median fallback,
    //    optional quantile winsorization, and hard `[idio_var_floor, idio_var_ceil]` clamp.
    let mut raw_vars: Vec<Option<f64>> = Vec::with_capacity(n_assets);
    let mut valid_vars: Vec<f64> = Vec::with_capacity(n_assets);
    for (i, res_i) in asset_residuals.iter().enumerate() {
        if res_i.len() >= 2 {
            let v = so_stats::variance(res_i, 1).map_err(|err| {
                RiskError::ComputationFailed(format!(
                    "idiosyncratic variance failed for asset {i}: {err}"
                ))
            })?;
            let scaled = v.max(0.0) * cfg.annualization;
            if !scaled.is_finite() {
                return Err(RiskError::ComputationFailed(format!(
                    "idiosyncratic variance overflowed for asset {i}"
                )));
            }
            raw_vars.push(Some(scaled));
            valid_vars.push(scaled);
        } else {
            raw_vars.push(None);
        }
    }
    if valid_vars.is_empty() {
        return Err(RiskError::InvalidInput(
            "estimate_structural_factor_risk requires at least one asset with >= 2 finite residuals"
                .into(),
        ));
    }
    valid_vars.sort_by(f64::total_cmp);
    let median_var = linear_quantile_sorted(&valid_vars, 0.5);

    let mut idio_var: Vec<f64> = raw_vars
        .into_iter()
        .map(|opt| opt.unwrap_or(median_var))
        .collect();

    if let Some((q_lo, q_hi)) = cfg.idio_winsor_quantiles {
        let mut sorted_d = idio_var.clone();
        sorted_d.sort_by(f64::total_cmp);
        let lo_val = linear_quantile_sorted(&sorted_d, q_lo);
        let hi_val = linear_quantile_sorted(&sorted_d, q_hi).max(lo_val);
        for d in &mut idio_var {
            *d = d.clamp(lo_val, hi_val);
        }
    }
    for d in &mut idio_var {
        *d = canonicalize_zero(d.clamp(cfg.idio_var_floor, cfg.idio_var_ceil));
    }

    let low_rank = LowRankCovariance {
        diag: idio_var.clone(),
        factors_k_by_n,
        n_factors,
        n_assets,
    };

    Ok(StructuralFactorRiskEstimate {
        low_rank,
        loadings,
        factor_cov,
        idio_var,
        factor_returns,
        active_group_ids,
        n_styles,
        n_groups,
        has_intercept: cfg.include_intercept,
        n_factors,
        n_valid_dates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use so_linalg::CholeskySolver;

    fn lcg_next(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64) / ((1_u64 << 53) as f64)
    }

    #[test]
    fn structural_factor_risk_matches_independent_normal_eq_oracle_and_to_dense_parity() {
        let w_dates = 45_usize;
        let n_assets = 20_usize;
        let n_styles = 3_usize;
        let mut seed = 0x51A0_2026_u64;

        let styles: Vec<f64> = (0..(n_assets * n_styles))
            .map(|_| (lcg_next(&mut seed) - 0.5) * 2.4)
            .collect();
        // Groups 10, 20, 30 have >= 3 members; group 99 has 1 member (< 3); -1 is unmapped.
        let mut group_ids = Vec::with_capacity(n_assets);
        for i in 0..n_assets {
            let gid = if i == 0 {
                -1
            } else if i == 1 {
                99
            } else {
                [10_i64, 20, 30][i % 3]
            };
            group_ids.push(gid);
        }
        let reg_weights: Vec<f64> = (0..n_assets)
            .map(|i| 0.5 + 3.5 * lcg_next(&mut seed) + (i as f64) * 0.1)
            .collect();
        let returns: Vec<f64> = (0..(w_dates * n_assets))
            .map(|_| (lcg_next(&mut seed) - 0.5) * 0.04)
            .collect();

        let cfg = StructuralFactorRiskConfig {
            min_obs: 10,
            min_cs_obs: 5,
            min_group_members: 3,
            include_intercept: true,
            ridge_lambda: 2.5e-2,
            annualization: 250.0,
            factor_cov_shrinkage: 0.20,
            factor_cov_ridge: 2e-5,
            idio_winsor_quantiles: Some((0.05, 0.95)),
            idio_var_floor: 0.005,
            idio_var_ceil: 0.75,
        };

        let est = estimate_structural_factor_risk(
            &returns,
            w_dates,
            n_assets,
            Some(&styles),
            n_styles,
            Some(&group_ids),
            Some(&reg_weights),
            &cfg,
        )
        .unwrap();

        assert_eq!(est.active_group_ids, vec![10, 20, 30]);
        assert_eq!(est.n_styles, 3);
        assert_eq!(est.n_groups, 3);
        assert!(est.has_intercept);
        let k = 7_usize;
        assert_eq!(est.n_factors, k);
        assert_eq!(est.n_valid_dates, w_dates);

        // Independent reference oracle via explicit weighted normal equations (B^T Q_tilde B + lam I) f_t = B^T Q_tilde r_t.
        let q_mean = reg_weights.iter().sum::<f64>() / (n_assets as f64);
        let q_tilde: Vec<f64> = reg_weights.iter().map(|&q| q / q_mean).collect();
        let b = &est.loadings;
        let mut lhs = Mat::<f64>::zeros(k, k);
        for r in 0..k {
            for c in 0..k {
                let mut s = if r == c { cfg.ridge_lambda } else { 0.0 };
                for i in 0..n_assets {
                    s += b[i * k + r] * q_tilde[i] * b[i * k + c];
                }
                lhs[(r, c)] = s;
            }
        }
        let chol = CholeskySolver::factor_with_par(lhs.as_ref(), Par::Seq).unwrap();

        let mut ref_f = vec![0.0_f64; w_dates * k];
        let mut ref_e = vec![0.0_f64; w_dates * n_assets];
        for t in 0..w_dates {
            let mut rhs = vec![0.0_f64; k];
            for r in 0..k {
                for i in 0..n_assets {
                    rhs[r] += b[i * k + r] * q_tilde[i] * returns[t * n_assets + i];
                }
            }
            let sol = chol.solve(so_linalg::col_ref_from_slice(&rhs)).unwrap();
            for r in 0..k {
                ref_f[t * k + r] = sol[r];
                assert!(
                    (est.factor_returns[t * k + r] - sol[r]).abs() < 1e-12,
                    "factor return mismatch at ({t}, {r})"
                );
            }
            for i in 0..n_assets {
                let mut fit_i = 0.0_f64;
                for r in 0..k {
                    fit_i += b[i * k + r] * sol[r];
                }
                ref_e[t * n_assets + i] = returns[t * n_assets + i] - fit_i;
            }
        }

        // Independent sample factor cov (ddof = 1) + shrinkage + ridge nugget.
        let mut f_means = [0.0_f64; 7];
        for t in 0..w_dates {
            for r in 0..k {
                f_means[r] += ref_f[t * k + r] / (w_dates as f64);
            }
        }
        let mut ref_fcov = vec![0.0_f64; k * k];
        for r in 0..k {
            for c in 0..k {
                let mut acc = 0.0_f64;
                for t in 0..w_dates {
                    acc += (ref_f[t * k + r] - f_means[r]) * (ref_f[t * k + c] - f_means[c]);
                }
                let raw = (acc / ((w_dates - 1) as f64)) * cfg.annualization;
                ref_fcov[r * k + c] = if r == c {
                    raw + cfg.factor_cov_ridge
                } else {
                    (1.0 - cfg.factor_cov_shrinkage) * raw
                };
                assert!(
                    (est.factor_cov[r * k + c] - ref_fcov[r * k + c]).abs() < 1e-12,
                    "factor_cov mismatch at ({r}, {c})"
                );
            }
        }

        // Independent dense reconstruction B F B^T + diag(D) vs LowRankCovariance::to_dense().
        let dense_lr = est.low_rank.to_dense().unwrap();
        let mut max_dense_err = 0.0_f64;
        for i in 0..n_assets {
            for j in 0..n_assets {
                let mut bfbt = 0.0_f64;
                for r in 0..k {
                    for c in 0..k {
                        bfbt += b[i * k + r] * ref_fcov[r * k + c] * b[j * k + c];
                    }
                }
                if i == j {
                    bfbt += est.idio_var[i];
                }
                max_dense_err = max_dense_err.max((dense_lr[i * n_assets + j] - bfbt).abs());
            }
        }
        assert!(
            max_dense_err < 1e-12,
            "LowRankCovariance::to_dense() vs B F B^T + diag(D) err={max_dense_err:.3e} >= 1e-11"
        );

        // Regression weight scale invariance: scaling q -> 1e6 * q leaves normalized WLS
        // Ridge factor returns, factor_cov, idio_var, and to_dense() invariant to < 1e-12!
        let scaled_q: Vec<f64> = reg_weights.iter().map(|&q| q * 1e6).collect();
        let est_q_scaled = estimate_structural_factor_risk(
            &returns,
            w_dates,
            n_assets,
            Some(&styles),
            n_styles,
            Some(&group_ids),
            Some(&scaled_q),
            &cfg,
        )
        .unwrap();
        let dense_q_scaled = est_q_scaled.low_rank.to_dense().unwrap();
        for (a, b_val) in dense_lr.iter().zip(&dense_q_scaled) {
            assert!((a - b_val).abs() < 1e-12);
        }
    }

    #[test]
    fn exhaustive_group_dummies_plus_intercept_and_wide_k_preserve_psd_parity() {
        // Exhaustive groups (sum of group indicators == intercept 1_N) -> exact rank deficiency,
        // AND W = 8 < K = 9 (more factors than dates!).
        let w_dates = 8_usize;
        let n_assets = 12_usize;
        let n_styles = 5_usize;
        let mut seed = 0xDEAD_BEEF_u64;
        let styles: Vec<f64> = (0..(n_assets * n_styles))
            .map(|_| lcg_next(&mut seed) - 0.5)
            .collect();
        let group_ids: Vec<i64> = (0..n_assets).map(|i| (i % 3) as i64).collect();
        let returns: Vec<f64> = (0..(w_dates * n_assets))
            .map(|_| (lcg_next(&mut seed) - 0.5) * 0.03)
            .collect();

        let cfg = StructuralFactorRiskConfig {
            min_obs: 6,
            min_cs_obs: 4,
            min_group_members: 3,
            include_intercept: true,
            ..StructuralFactorRiskConfig::default()
        };
        let est = estimate_structural_factor_risk(
            &returns,
            w_dates,
            n_assets,
            Some(&styles),
            n_styles,
            Some(&group_ids),
            None,
            &cfg,
        )
        .unwrap();
        assert_eq!(est.n_factors, 9);
        let dense = est.low_rank.to_dense().unwrap();
        let k = est.n_factors;
        for i in 0..n_assets {
            for j in 0..n_assets {
                let mut ref_ij = if i == j { est.idio_var[i] } else { 0.0 };
                for r in 0..k {
                    for c in 0..k {
                        ref_ij += est.loadings[i * k + r]
                            * est.factor_cov[r * k + c]
                            * est.loadings[j * k + c];
                    }
                }
                assert!(
                    (dense[i * n_assets + j] - ref_ij).abs() < 1e-12,
                    "rank-deficient/wide-K parity error at ({i}, {j})"
                );
            }
        }
    }

    #[test]
    fn masked_nan_panel_skips_sparse_dates_and_imputes_median_idio_variance() {
        let w_dates = 12_usize;
        let n_assets = 8_usize;
        let mut seed = 0x7777_u64;
        let mut returns: Vec<f64> = (0..(w_dates * n_assets))
            .map(|_| (lcg_next(&mut seed) - 0.5) * 0.05)
            .collect();

        // Date 0 has only 2 finite assets (< min_cs_obs = 4) -> skipped.
        returns[2..n_assets].fill(f64::NAN);
        // Asset 7 is newly listed: finite ONLY on the last date (< 2 residuals -> median fallback).
        for t in 0..(w_dates - 1) {
            returns[t * n_assets + 7] = f64::NAN;
        }

        let cfg = StructuralFactorRiskConfig {
            min_obs: 8,
            min_cs_obs: 4,
            include_intercept: true,
            idio_var_floor: 1e-6,
            idio_var_ceil: 10.0,
            ..StructuralFactorRiskConfig::default()
        };
        let est =
            estimate_structural_factor_risk(&returns, w_dates, n_assets, None, 0, None, None, &cfg)
                .unwrap();
        assert_eq!(est.n_factors, 1);
        assert_eq!(est.n_valid_dates, w_dates - 1);

        let mut other_vars: Vec<f64> = est.idio_var[..7].to_vec();
        other_vars.sort_by(f64::total_cmp);
        let expected_median = other_vars[3];
        assert!(
            (est.idio_var[7] - expected_median).abs() < 1e-13,
            "sparse asset should receive median variance: got {}, expected {expected_median}",
            est.idio_var[7]
        );
        let dense = est.low_rank.to_dense().unwrap();
        assert!(dense.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn validation_fails_closed_on_invalid_inputs() {
        let base_cfg = StructuralFactorRiskConfig {
            min_obs: 4,
            min_cs_obs: 2,
            ..StructuralFactorRiskConfig::default()
        };
        let ret = [0.01_f64; 16]; // 4 x 4

        // 0 factors when no styles, no groups, no intercept.
        assert!(
            estimate_structural_factor_risk(
                &ret,
                4,
                4,
                None,
                0,
                None,
                None,
                &StructuralFactorRiskConfig {
                    include_intercept: false,
                    ..base_cfg.clone()
                },
            )
            .is_err()
        );
        // Non-finite styles rejected.
        assert!(
            estimate_structural_factor_risk(
                &ret,
                4,
                4,
                Some(&[1.0, f64::NAN, 0.5, -0.5]),
                1,
                None,
                None,
                &base_cfg,
            )
            .is_err()
        );
        // Infinite return rejected.
        let mut inf_ret = ret;
        inf_ret[3] = f64::INFINITY;
        assert!(
            estimate_structural_factor_risk(&inf_ret, 4, 4, None, 0, None, None, &base_cfg)
                .is_err()
        );
        // Non-positive regression weights rejected.
        assert!(
            estimate_structural_factor_risk(
                &ret,
                4,
                4,
                None,
                0,
                None,
                Some(&[1.0, 0.0, 1.0, 1.0]),
                &base_cfg,
            )
            .is_err()
        );
        // Invalid config bounds rejected.
        assert!(
            StructuralFactorRiskConfig {
                ridge_lambda: 0.0,
                ..base_cfg.clone()
            }
            .validate()
            .is_err()
        );
        assert!(
            StructuralFactorRiskConfig {
                factor_cov_shrinkage: 1.2,
                ..base_cfg.clone()
            }
            .validate()
            .is_err()
        );
        assert!(
            StructuralFactorRiskConfig {
                idio_var_floor: 0.5,
                idio_var_ceil: 0.1,
                ..base_cfg
            }
            .validate()
            .is_err()
        );
    }
}
