//! Ex-post econometric attribution, out-of-sample $R^2$, within-group fixed-effects OLS,
//! quantile-binned log-log power-law regression, and long/short + hedge leg decomposition.
//!
//! Delegates core linear regression, Bartlett Newey-West HAC covariance, and absorbed
//! within-group fixed-effects OLS directly to `StatOxide 0.7.0` (`so-reg::OlsModel`,
//! `so-reg::VcovRequest`, `so-panel::FeOlsModel`), keeping `alfars-diag` strictly a pure
//! L0-only workspace sink with `#![forbid(unsafe_code)]`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use so_core::{HacKernel, VcovKind};
use so_linalg::Mat;
use so_panel::{FeOlsConfig, FeOlsModel};
use so_reg::{OlsModel, VcovRequest};
use so_stats::std_dev;

use crate::error::DiagError;
use crate::multiple_testing::two_sided_normal_p;
use crate::stats::linear_quantile_sorted;

/// Single factor slope estimate with homoskedastic OLS and Bartlett Newey-West HAC inference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactorAttributionTerm {
    pub name: String,
    pub beta: f64,
    pub se_ols: f64,
    pub t_stat_ols: f64,
    pub p_value_ols: f64,
    pub se_hac: f64,
    pub t_stat_hac: f64,
    pub p_value_hac: f64,
}

/// Multivariate OLS factor attribution report with homoskedastic OLS and small-sample-adjusted
/// Bartlett Newey-West HAC standard errors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactorAttributionReport {
    pub n_obs: usize,
    pub n_factors: usize,
    pub hac_lags: usize,
    pub alpha: f64,
    pub alpha_se_ols: f64,
    pub alpha_t_stat_ols: f64,
    pub alpha_p_value_ols: f64,
    pub alpha_se_hac: f64,
    pub alpha_t_stat_hac: f64,
    pub alpha_p_value_hac: f64,
    pub alpha_annualized: f64,
    pub r_squared: f64,
    pub adj_r_squared: f64,
    pub residual_std: f64,
    pub factors: Vec<FactorAttributionTerm>,
}

fn guard_t_p_ols(coef: f64, se: f64, param_scale: f64, t_val: f64, p_val: f64) -> (f64, f64) {
    if !se.is_finite() || se <= 1e-15 * coef.abs().max(param_scale) {
        (0.0, 1.0)
    } else {
        (t_val, p_val)
    }
}

fn guard_t_p_hac(coef: f64, se: f64, param_scale: f64) -> (f64, f64) {
    if !se.is_finite() || se <= 1e-15 * coef.abs().max(param_scale) {
        (0.0, 1.0)
    } else {
        let t = coef / se;
        (t, two_sided_normal_p(t))
    }
}

/// Evaluate multivariate OLS factor attribution `returns = alpha + sum_j beta_j * factor_j + u`
/// with both homoskedastic OLS and Bartlett Newey-West HAC inference.
///
/// - **NaN / Contiguity Policy**: trims leading and trailing rows containing `NaN`. Rejects any
///   `±Inf` fail-closed. If an interior row contains `NaN`, rejects with
///   [`DiagError::InvalidParameter`] when `hac_lags > 0` (broken lag spacing) or drops
///   complete-case when `hac_lags == 0`.
/// - **Full-Rank Enforcement**: delegates OLS and HAC meat to `so_reg::OlsModel::fit` and
///   `LinearFit::with_vcov`, enforcing `fit.rank == 1 + factor_names.len()`.
/// - **HAC Small-Sample Convention**: applies the `sqrt(n_obs / df_resid)` finite-sample factor
///   and two-sided standard normal p-values (`two_sided_normal_p`), matching
///   `statsmodels.OLS.fit(cov_type='HAC', cov_kwds={'maxlags': L, 'use_correction': True})`.
pub fn evaluate_factor_attribution(
    returns: &[f64],
    factor_returns: &[f64],
    factor_names: &[String],
    hac_lags: usize,
    annualization_factor: f64,
) -> Result<FactorAttributionReport, DiagError> {
    if !annualization_factor.is_finite() || annualization_factor <= 0.0 {
        return Err(DiagError::InvalidParameter(format!(
            "evaluate_factor_attribution requires finite annualization_factor > 0.0, got {annualization_factor}"
        )));
    }
    let t_raw = returns.len();
    let k_factors = factor_names.len();
    let expected_factors = t_raw.checked_mul(k_factors).ok_or_else(|| {
        DiagError::InvalidParameter(format!(
            "evaluate_factor_attribution dimension overflow: n_obs={t_raw}, n_factors={k_factors}"
        ))
    })?;
    if factor_returns.len() != expected_factors {
        return Err(DiagError::InvalidParameter(format!(
            "evaluate_factor_attribution factor_returns length {} != n_obs*n_factors ({expected_factors})",
            factor_returns.len()
        )));
    }
    if returns.iter().any(|v| v.is_infinite()) || factor_returns.iter().any(|v| v.is_infinite()) {
        return Err(DiagError::InvalidParameter(
            "evaluate_factor_attribution input contains infinite entries".into(),
        ));
    }

    let is_row_valid = |t: usize| -> bool {
        if !returns[t].is_finite() {
            return false;
        }
        let base = t * k_factors;
        factor_returns[base..base + k_factors]
            .iter()
            .all(|v| v.is_finite())
    };

    let Some(first_valid) = (0..t_raw).find(|&t| is_row_valid(t)) else {
        return Err(DiagError::InvalidParameter(
            "evaluate_factor_attribution has no valid finite rows".into(),
        ));
    };
    let last_valid = (0..t_raw)
        .rev()
        .find(|&t| is_row_valid(t))
        .unwrap_or(first_valid);

    let mut valid_rows = Vec::with_capacity(last_valid - first_valid + 1);
    for t in first_valid..=last_valid {
        if is_row_valid(t) {
            valid_rows.push(t);
        } else if hac_lags > 0 {
            return Err(DiagError::InvalidParameter(
                "interior NaN breaks contiguous HAC lag spacing".into(),
            ));
        }
    }

    let n_obs = valid_rows.len();
    let k_design = 1 + k_factors;
    if n_obs <= k_design {
        return Err(DiagError::InvalidParameter(format!(
            "evaluate_factor_attribution requires n_obs > 1 + n_factors ({k_design}), got {n_obs}"
        )));
    }

    let y: Vec<f64> = valid_rows.iter().map(|&t| returns[t]).collect();
    let x = Mat::from_fn(n_obs, k_design, |r, c| {
        if c == 0 {
            1.0
        } else {
            factor_returns[valid_rows[r] * k_factors + (c - 1)]
        }
    });

    let ols_fit = OlsModel::fit(x.as_ref(), &y, None).map_err(|err| {
        DiagError::InvalidParameter(format!("factor attribution OLS failed: {err}"))
    })?;

    if ols_fit.rank != k_design {
        return Err(DiagError::InvalidParameter(format!(
            "rank-deficient factor design matrix in evaluate_factor_attribution: rank={} < {k_design}",
            ols_fit.rank
        )));
    }
    if !ols_fit.df_resid.is_finite() || ols_fit.df_resid < 1.0 {
        return Err(DiagError::InvalidParameter(format!(
            "evaluate_factor_attribution requires positive df_resid, got {}",
            ols_fit.df_resid
        )));
    }

    let l_eff = hac_lags.min(n_obs - 1);
    let hac_req = VcovRequest::new(
        VcovKind::HAC {
            kernel: HacKernel::Bartlett,
            lags: Some(l_eff),
        },
        ols_fit.df_resid,
    );
    let hac_fit = ols_fit.with_vcov(x.as_ref(), &hac_req).map_err(|err| {
        DiagError::InvalidParameter(format!("factor attribution HAC covariance failed: {err}"))
    })?;

    // Small-sample correction sqrt(n_obs / df_resid) matching statsmodels `use_correction=True`.
    let hac_ssc = ((n_obs as f64) / ols_fit.df_resid).sqrt();
    let y_scale = y.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let y_first = y[0];
    let y_max_diff = y
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max((v - y_first).abs()));
    let has_y_spread = y_max_diff > 16.0 * f64::EPSILON * y_scale;

    let alpha = ols_fit.coefficients[0];
    let alpha_se_ols = ols_fit.std_errors[0];
    let (alpha_t_stat_ols, alpha_p_value_ols) = guard_t_p_ols(
        alpha,
        alpha_se_ols,
        y_scale,
        ols_fit.t_values[0],
        ols_fit.p_values[0],
    );
    let alpha_se_hac = hac_fit.std_errors[0] * hac_ssc;
    let (alpha_t_stat_hac, alpha_p_value_hac) = guard_t_p_hac(alpha, alpha_se_hac, y_scale);

    let r_squared = if has_y_spread && ols_fit.tss > 0.0 && ols_fit.r_squared.is_finite() {
        ols_fit.r_squared
    } else {
        0.0
    };
    let adj_r_squared = 1.0 - (1.0 - r_squared) * ((n_obs - 1) as f64) / ols_fit.df_resid;

    let mut factors = Vec::with_capacity(k_factors);
    for (j, name) in factor_names.iter().enumerate() {
        let idx = j + 1;
        let x_col_scale = (0..n_obs).fold(0.0_f64, |acc, r| acc.max(x[(r, idx)].abs()));
        let beta_scale = if x_col_scale > 0.0 {
            y_scale / x_col_scale
        } else {
            y_scale
        };
        let beta = ols_fit.coefficients[idx];
        let se_ols = ols_fit.std_errors[idx];
        let (t_stat_ols, p_value_ols) = guard_t_p_ols(
            beta,
            se_ols,
            beta_scale,
            ols_fit.t_values[idx],
            ols_fit.p_values[idx],
        );
        let se_hac = hac_fit.std_errors[idx] * hac_ssc;
        let (t_stat_hac, p_value_hac) = guard_t_p_hac(beta, se_hac, beta_scale);
        factors.push(FactorAttributionTerm {
            name: name.clone(),
            beta,
            se_ols,
            t_stat_ols,
            p_value_ols,
            se_hac,
            t_stat_hac,
            p_value_hac,
        });
    }

    Ok(FactorAttributionReport {
        n_obs,
        n_factors: k_factors,
        hac_lags: l_eff,
        alpha,
        alpha_se_ols,
        alpha_t_stat_ols,
        alpha_p_value_ols,
        alpha_se_hac,
        alpha_t_stat_hac,
        alpha_p_value_hac,
        alpha_annualized: alpha * annualization_factor,
        r_squared,
        adj_r_squared,
        residual_std: ols_fit.sigma,
        factors,
    })
}

// UPSTREAM-CANDIDATE(StatOxide): Tracked in StatOxide#17 (`so-stats::r2_oos`).
/// Out-of-sample $R^2_{\text{OOS}} = 1 - \text{SS}_{\text{res}} / \text{SS}_{\text{bench}}$.
///
/// - When `zero_benchmark == true` (Campbell–Thompson): $\text{SS}_{\text{bench}} = \sum y_k^2$.
/// - When `zero_benchmark == false`: $\text{SS}_{\text{bench}} = \sum (y_k - \bar{y})^2$.
/// - Rejects length mismatch, `±Inf`, fewer than `2` jointly finite pairs, or degenerate
///   benchmark denominator `SS_bench <= (1e-12 * max(1.0, max |y_k|))^2`.
pub fn r2_oos(y_true: &[f64], y_pred: &[f64], zero_benchmark: bool) -> Result<f64, DiagError> {
    if y_true.len() != y_pred.len() {
        return Err(DiagError::InvalidParameter(format!(
            "r2_oos length mismatch: y_true={} != y_pred={}",
            y_true.len(),
            y_pred.len()
        )));
    }
    if y_true.iter().any(|v| v.is_infinite()) || y_pred.iter().any(|v| v.is_infinite()) {
        return Err(DiagError::InvalidParameter(
            "r2_oos input contains infinite entries".into(),
        ));
    }

    let mut count = 0_usize;
    let mut sum_y = 0.0_f64;
    let mut max_abs_y = 0.0_f64;
    let mut ss_res = 0.0_f64;
    let mut ss_zero = 0.0_f64;

    for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
        if yt.is_finite() && yp.is_finite() {
            count += 1;
            sum_y += yt;
            max_abs_y = max_abs_y.max(yt.abs());
            let err = yt - yp;
            ss_res += err * err;
            ss_zero += yt * yt;
        }
    }
    if count < 2 {
        return Err(DiagError::InvalidParameter(format!(
            "r2_oos requires at least 2 jointly finite pairs, got {count}"
        )));
    }

    let ss_bench = if zero_benchmark {
        ss_zero
    } else {
        let y_bar = sum_y / (count as f64);
        let mut acc = 0.0_f64;
        for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
            if yt.is_finite() && yp.is_finite() {
                let d = yt - y_bar;
                acc += d * d;
            }
        }
        acc
    };

    let scale = 1e-12 * max_abs_y.max(1.0);
    if !ss_bench.is_finite() || ss_bench <= scale * scale {
        return Err(DiagError::InvalidParameter(
            "degenerate zero-variance benchmark in r2_oos".into(),
        ));
    }
    let out = 1.0 - ss_res / ss_bench;
    if !out.is_finite() {
        return Err(DiagError::InvalidParameter(
            "non-finite result in r2_oos".into(),
        ));
    }
    Ok(out)
}

/// Within-group fixed-effects OLS report with exact `df_within = n_obs - n_groups - 1` inference.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WithinFeOlsReport {
    pub beta: f64,
    pub se: f64,
    pub t_stat: f64,
    pub p_value: f64,
    pub r2_within: f64,
    pub n_obs: usize,
    pub n_groups: usize,
}

/// Estimate one-way within-group fixed-effects OLS `y_{g,i} = alpha_g + beta * x_{g,i} + u_{g,i}`
/// with exact `df_within = n_obs - n_groups - 1` standard errors and Student-$t$ p-values.
///
/// Filters pairwise-finite rows, drops groups with fewer than `max(min_obs, 2)` observations,
/// compacts surviving `group_ids` deterministically into `0..G`, and delegates estimation directly
/// to `so_panel::FeOlsModel::fit`.
pub fn within_group_fe_ols(
    x: &[f64],
    y: &[f64],
    group_ids: &[u64],
    min_obs: usize,
) -> Result<WithinFeOlsReport, DiagError> {
    if x.len() != y.len() || x.len() != group_ids.len() {
        return Err(DiagError::InvalidParameter(format!(
            "within_group_fe_ols length mismatch: x={}, y={}, group_ids={}",
            x.len(),
            y.len(),
            group_ids.len()
        )));
    }
    if x.iter().any(|v| v.is_infinite()) || y.iter().any(|v| v.is_infinite()) {
        return Err(DiagError::InvalidParameter(
            "within_group_fe_ols input contains infinite entries".into(),
        ));
    }

    let eff_min_obs = min_obs.max(2);
    let mut grouped: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for i in 0..x.len() {
        if x[i].is_finite() && y[i].is_finite() {
            grouped.entry(group_ids[i]).or_default().push(i);
        }
    }
    grouped.retain(|_, rows| rows.len() >= eff_min_obs);

    let n_groups = grouped.len();
    let n_obs: usize = grouped.values().map(Vec::len).sum();
    if n_groups == 0 || n_obs <= n_groups + 1 {
        return Err(DiagError::InvalidParameter(format!(
            "within_group_fe_ols requires n_groups >= 1 and df_within = n_obs - n_groups - 1 >= 1, got n_obs={n_obs}, n_groups={n_groups}"
        )));
    }

    // Per-group anchor-shifting by `(first_x, first_y)` is FWL-invariant under `FeOlsModel::fit`,
    // preserves exact FE shift invariance (`x_{g,i} -> x_{g,i} + c_g` even at `c_g ~ 1e13`),
    // eliminates single-pass `hdfe` rounding dust on constant groups (e.g. `[0.7, 0.7, 0.7]`),
    // and enables scale-free within-group identifiability checking.
    let mut x_shifted = Vec::with_capacity(n_obs);
    let mut y_shifted = Vec::with_capacity(n_obs);
    let mut compact_groups = Vec::with_capacity(n_obs);
    let mut s_xx = 0.0_f64;
    let mut s_yy = 0.0_f64;
    let mut max_abs_tx = 0.0_f64;
    let mut max_abs_ty = 0.0_f64;
    let mut has_identifiable_x = false;
    let mut has_y_spread = false;

    for (gid_compact, rows) in grouped.values().enumerate() {
        let ng = rows.len() as f64;
        let first_x = x[rows[0]];
        let first_y = y[rows[0]];
        let mut group_max_abs_x = 0.0_f64;
        let mut group_max_diff_x = 0.0_f64;
        let mut group_max_abs_y = 0.0_f64;
        let mut group_max_diff_y = 0.0_f64;

        let start = x_shifted.len();
        let mut sum_dx0 = 0.0_f64;
        let mut sum_dy0 = 0.0_f64;
        for &i in rows {
            let xi = x[i];
            let yi = y[i];
            let dx0 = xi - first_x;
            let dy0 = yi - first_y;
            group_max_abs_x = group_max_abs_x.max(xi.abs());
            group_max_diff_x = group_max_diff_x.max(dx0.abs());
            group_max_abs_y = group_max_abs_y.max(yi.abs());
            group_max_diff_y = group_max_diff_y.max(dy0.abs());
            sum_dx0 += dx0;
            sum_dy0 += dy0;
            x_shifted.push(dx0);
            y_shifted.push(dy0);
            compact_groups.push(gid_compact);
        }

        if group_max_diff_x > 16.0 * f64::EPSILON * group_max_abs_x {
            has_identifiable_x = true;
        }
        if group_max_diff_y > 16.0 * f64::EPSILON * group_max_abs_y {
            has_y_spread = true;
        }

        let dx_slice = &x_shifted[start..];
        let dy_slice = &y_shifted[start..];
        let mx0 = sum_dx0 / ng;
        let mx = mx0 + dx_slice.iter().map(|&v| v - mx0).sum::<f64>() / ng;
        let my0 = sum_dy0 / ng;
        let my = my0 + dy_slice.iter().map(|&v| v - my0).sum::<f64>() / ng;
        for (&dx0, &dy0) in dx_slice.iter().zip(dy_slice.iter()) {
            let tx = dx0 - mx;
            let ty = dy0 - my;
            max_abs_tx = max_abs_tx.max(tx.abs());
            max_abs_ty = max_abs_ty.max(ty.abs());
            s_xx += tx * tx;
            s_yy += ty * ty;
        }
    }

    if !has_identifiable_x || !s_xx.is_finite() || s_xx <= 0.0 {
        return Err(DiagError::InvalidParameter(
            "degenerate zero within-group x variance in within_group_fe_ols".into(),
        ));
    }

    let x_mat = Mat::from_fn(n_obs, 1, |i, _| x_shifted[i]);
    let cfg = FeOlsConfig {
        drop_singletons: false,
        ..Default::default()
    };
    let fe_fit =
        FeOlsModel::fit(&y_shifted, x_mat.as_ref(), &[&compact_groups], &cfg).map_err(|err| {
            DiagError::InvalidParameter(format!(
                "within_group_fe_ols FeOlsModel::fit failed: {err}"
            ))
        })?;
    if fe_fit.rank != 1 {
        return Err(DiagError::InvalidParameter(
            "within_group_fe_ols regressor is rank-deficient after demeaning".into(),
        ));
    }

    let beta = fe_fit.coefficients[0];
    let se = fe_fit.std_errors[0];
    let param_scale = max_abs_ty / max_abs_tx.max(f64::MIN_POSITIVE);
    let (t_stat, p_value) = guard_t_p_ols(
        beta,
        se,
        param_scale,
        fe_fit.t_values[0],
        fe_fit.p_values[0],
    );
    let r2_within = if has_y_spread && s_yy > 0.0 && fe_fit.within_r2.is_finite() {
        fe_fit.within_r2
    } else {
        0.0
    };

    Ok(WithinFeOlsReport {
        beta,
        se,
        t_stat,
        p_value,
        r2_within,
        n_obs: fe_fit.n_obs,
        n_groups,
    })
}

/// Quantile-binned log-log power-law fit report (`ln(y_mean) = intercept + exponent * ln(x_median)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BinnedPowerLawReport {
    pub exponent: f64,
    pub exponent_se: f64,
    pub intercept: f64,
    pub r_squared: f64,
    pub n_bins_used: usize,
    pub bin_x_median: Vec<f64>,
    pub bin_y_mean: Vec<f64>,
    pub bin_counts: Vec<usize>,
}

// UPSTREAM-CANDIDATE(StatOxide): Tracked in StatOxide#17 (`so-stats::binned_power_law_fit`).
/// Fit a quantile-binned power law `y ~ c * x^exponent` via log-log OLS on per-bin `(median(x), mean(y))`.
///
/// - Filters pairs with finite `x > 0.0` and `y >= 0.0` (rejects `±Inf` fail-closed).
/// - Partitions `x` using `n_bins + 1` R7 quantile edges (`[e_b, e_{b+1})` for `b < n_bins - 1`,
///   `[e_{n_bins - 1}, e_{n_bins}]` for the top bin), skipping empty tie-collapsed bins and
///   bins with non-positive `y_mean`.
/// - Requires at least `3` retained bins and delegates inner log-log OLS to `so_reg::OlsModel::fit`.
pub fn binned_power_law_fit(
    x: &[f64],
    y: &[f64],
    n_bins: usize,
) -> Result<BinnedPowerLawReport, DiagError> {
    if x.len() != y.len() {
        return Err(DiagError::InvalidParameter(format!(
            "binned_power_law_fit length mismatch: x={} != y={}",
            x.len(),
            y.len()
        )));
    }
    if n_bins < 3 {
        return Err(DiagError::InvalidParameter(format!(
            "binned_power_law_fit requires n_bins >= 3, got {n_bins}"
        )));
    }
    if x.iter().any(|v| v.is_infinite()) || y.iter().any(|v| v.is_infinite()) {
        return Err(DiagError::InvalidParameter(
            "binned_power_law_fit input contains infinite entries".into(),
        ));
    }

    let mut valid_pairs = Vec::with_capacity(x.len());
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        if xi.is_finite() && yi.is_finite() && xi > 0.0 && yi >= 0.0 {
            valid_pairs.push((xi, yi));
        }
    }
    if valid_pairs.len() < n_bins {
        return Err(DiagError::InvalidParameter(format!(
            "binned_power_law_fit requires at least n_bins ({n_bins}) valid pairs with x > 0 and y >= 0, got {}",
            valid_pairs.len()
        )));
    }

    let mut x_sorted: Vec<f64> = valid_pairs.iter().map(|&(xi, _)| xi).collect();
    x_sorted.sort_by(f64::total_cmp);

    let edges: Vec<f64> = (0..=n_bins)
        .map(|k| linear_quantile_sorted(&x_sorted, (k as f64) / (n_bins as f64)))
        .collect();

    let mut bin_xs: Vec<Vec<f64>> = vec![Vec::new(); n_bins];
    let mut bin_y_sum: Vec<f64> = vec![0.0; n_bins];
    for &(xi, yi) in &valid_pairs {
        // Monotonic edges[1..n_bins]: partition_point(|&e| e <= xi) maps [e_b, e_{b+1}) to b for
        // b < n_bins - 1, skips tie-collapsed empty bins where e_b == e_{b+1}, and maps the
        // closed top bin [e_{n_bins-1}, e_{n_bins}] to n_bins - 1.
        let b = edges[1..n_bins].partition_point(|&edge| edge <= xi);
        bin_xs[b].push(xi);
        bin_y_sum[b] += yi;
    }

    let mut bin_x_median = Vec::with_capacity(n_bins);
    let mut bin_y_mean = Vec::with_capacity(n_bins);
    let mut bin_counts = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        let cnt = bin_xs[b].len();
        if cnt == 0 {
            continue;
        }
        bin_xs[b].sort_by(f64::total_cmp);
        let x_med = linear_quantile_sorted(&bin_xs[b], 0.5);
        let y_mean = bin_y_sum[b] / (cnt as f64);
        if x_med.is_finite() && x_med > 0.0 && y_mean.is_finite() && y_mean > 0.0 {
            bin_x_median.push(x_med);
            bin_y_mean.push(y_mean);
            bin_counts.push(cnt);
        }
    }

    let n_bins_used = bin_x_median.len();
    if n_bins_used < 3 {
        return Err(DiagError::InvalidParameter(format!(
            "binned_power_law_fit requires at least 3 positive non-empty bins, got {n_bins_used}"
        )));
    }

    let u: Vec<f64> = bin_x_median.iter().map(|&v| v.ln()).collect();
    let v: Vec<f64> = bin_y_mean.iter().map(|&val| val.ln()).collect();

    let u_bar = u.iter().sum::<f64>() / (n_bins_used as f64);
    let s_uu: f64 = u.iter().map(|&ui| (ui - u_bar).powi(2)).sum();
    let max_u2 = u.iter().fold(0.0_f64, |acc, &ui| acc.max(ui * ui));
    if !s_uu.is_finite() || s_uu <= 1e-24 * max_u2.max(1.0) {
        return Err(DiagError::InvalidParameter(
            "degenerate x spread across bins in binned_power_law_fit".into(),
        ));
    }

    let design = Mat::from_fn(n_bins_used, 2, |r, c| if c == 0 { 1.0 } else { u[r] });
    let fit = OlsModel::fit(design.as_ref(), &v, None).map_err(|err| {
        DiagError::InvalidParameter(format!("binned_power_law_fit OLS failed: {err}"))
    })?;
    if fit.rank != 2 {
        return Err(DiagError::InvalidParameter(
            "rank-deficient log-log design in binned_power_law_fit".into(),
        ));
    }

    let r_squared = if fit.tss > 1e-30 && fit.r_squared.is_finite() {
        fit.r_squared
    } else {
        0.0
    };

    Ok(BinnedPowerLawReport {
        exponent: fit.coefficients[1],
        exponent_se: fit.std_errors[1],
        intercept: fit.coefficients[0],
        r_squared,
        n_bins_used,
        bin_x_median,
        bin_y_mean,
        bin_counts,
    })
}

/// Long/short leg attribution and optional hedge-basis decomposition report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LongShortDecomposition {
    pub n_obs: usize,
    pub long_total_return: f64,
    pub short_total_return: f64,
    pub combined_total_return: f64,
    pub long_ann_return: f64,
    pub short_ann_return: f64,
    pub combined_ann_return: f64,
    pub long_sharpe: f64,
    pub short_sharpe: f64,
    pub combined_sharpe: f64,
    pub long_return_share: f64,
    pub short_return_share: f64,
    pub hedge_basis_total_return: Option<f64>,
    pub hedged_net_total_return: Option<f64>,
    pub hedged_net_sharpe: Option<f64>,
}

fn compound_total_return(series: &[f64]) -> f64 {
    series
        .iter()
        .fold(1.0_f64, |nav, &r| nav * (1.0 + r).max(0.0))
        - 1.0
}

fn arithmetic_mean(series: &[f64]) -> f64 {
    series.iter().sum::<f64>() / (series.len() as f64)
}

fn annualized_sharpe(series: &[f64], annualization_factor: f64) -> f64 {
    let sd = std_dev(series, 1).unwrap_or(0.0);
    if sd.is_finite() && sd > 1e-12 {
        arithmetic_mean(series) / sd * annualization_factor.sqrt()
    } else {
        0.0
    }
}

/// Decompose a long/short strategy into additive and compounded long-leg, short-leg, and
/// optional hedge-basis return/Sharpe contributions.
///
/// Sign convention: `long_returns` (`r_L`) and `short_returns` (`r_S`) are returns of `+1`
/// invested in the long and shorted baskets respectively, so:
/// - `r_L_leg = long_weight * r_L`
/// - `r_S_leg = -short_weight * r_S`
/// - `r_comb = r_L_leg + r_S_leg`
/// - When `hedge_returns = Some(r_H)`: `r_hedged = long_weight * r_L - hedge_ratio * r_H` and
///   `r_basis = short_weight * r_S - hedge_ratio * r_H` (`r_hedged == r_comb + r_basis`).
pub fn decompose_long_short_legs(
    long_returns: &[f64],
    short_returns: &[f64],
    long_weight: f64,
    short_weight: f64,
    hedge_returns: Option<&[f64]>,
    hedge_ratio: f64,
    annualization_factor: f64,
) -> Result<LongShortDecomposition, DiagError> {
    if long_returns.len() != short_returns.len() {
        return Err(DiagError::InvalidParameter(format!(
            "decompose_long_short_legs length mismatch: long={} != short={}",
            long_returns.len(),
            short_returns.len()
        )));
    }
    if let Some(hedge) = hedge_returns
        && hedge.len() != long_returns.len()
    {
        return Err(DiagError::InvalidParameter(format!(
            "decompose_long_short_legs hedge length {} != long length {}",
            hedge.len(),
            long_returns.len()
        )));
    }
    if !long_weight.is_finite()
        || long_weight < 0.0
        || !short_weight.is_finite()
        || short_weight < 0.0
        || (long_weight + short_weight) <= 0.0
    {
        return Err(DiagError::InvalidParameter(format!(
            "decompose_long_short_legs requires finite non-negative weights with positive sum, got long={long_weight}, short={short_weight}"
        )));
    }
    if !hedge_ratio.is_finite() || hedge_ratio < 0.0 {
        return Err(DiagError::InvalidParameter(format!(
            "decompose_long_short_legs requires finite hedge_ratio >= 0.0, got {hedge_ratio}"
        )));
    }
    if !annualization_factor.is_finite() || annualization_factor <= 0.0 {
        return Err(DiagError::InvalidParameter(format!(
            "decompose_long_short_legs requires finite annualization_factor > 0.0, got {annualization_factor}"
        )));
    }
    if long_returns.iter().any(|v| v.is_infinite())
        || short_returns.iter().any(|v| v.is_infinite())
        || hedge_returns.is_some_and(|h| h.iter().any(|v| v.is_infinite()))
    {
        return Err(DiagError::InvalidParameter(
            "decompose_long_short_legs input contains infinite entries".into(),
        ));
    }

    let n_raw = long_returns.len();
    let mut long_leg = Vec::with_capacity(n_raw);
    let mut short_leg = Vec::with_capacity(n_raw);
    let mut combined = Vec::with_capacity(n_raw);
    let mut basis = Vec::with_capacity(if hedge_returns.is_some() { n_raw } else { 0 });
    let mut hedged = Vec::with_capacity(if hedge_returns.is_some() { n_raw } else { 0 });

    for t in 0..n_raw {
        let rl = long_returns[t];
        let rs = short_returns[t];
        if !rl.is_finite() || !rs.is_finite() {
            continue;
        }
        if let Some(h) = hedge_returns {
            let rh = h[t];
            if !rh.is_finite() {
                continue;
            }
            let rl_w = long_weight * rl;
            let rs_w = -short_weight * rs;
            long_leg.push(rl_w);
            short_leg.push(rs_w);
            combined.push(rl_w + rs_w);
            basis.push(short_weight * rs - hedge_ratio * rh);
            hedged.push(rl_w - hedge_ratio * rh);
        } else {
            let rl_w = long_weight * rl;
            let rs_w = -short_weight * rs;
            long_leg.push(rl_w);
            short_leg.push(rs_w);
            combined.push(rl_w + rs_w);
        }
    }

    let n_obs = combined.len();
    if n_obs < 2 {
        return Err(DiagError::InvalidParameter(format!(
            "decompose_long_short_legs requires at least 2 jointly finite observations, got {n_obs}"
        )));
    }

    let long_total_return = compound_total_return(&long_leg);
    let short_total_return = compound_total_return(&short_leg);
    let combined_total_return = compound_total_return(&combined);

    let long_ann_return = arithmetic_mean(&long_leg) * annualization_factor;
    let short_ann_return = arithmetic_mean(&short_leg) * annualization_factor;
    let combined_ann_return = arithmetic_mean(&combined) * annualization_factor;

    let long_sharpe = annualized_sharpe(&long_leg, annualization_factor);
    let short_sharpe = annualized_sharpe(&short_leg, annualization_factor);
    let combined_sharpe = annualized_sharpe(&combined, annualization_factor);

    let (long_return_share, short_return_share) = if combined_ann_return.abs() > 1e-12 {
        (
            long_ann_return / combined_ann_return,
            short_ann_return / combined_ann_return,
        )
    } else {
        (f64::NAN, f64::NAN)
    };

    let (hedge_basis_total_return, hedged_net_total_return, hedged_net_sharpe) =
        if hedge_returns.is_some() {
            (
                Some(compound_total_return(&basis)),
                Some(compound_total_return(&hedged)),
                Some(annualized_sharpe(&hedged, annualization_factor)),
            )
        } else {
            (None, None, None)
        };

    Ok(LongShortDecomposition {
        n_obs,
        long_total_return,
        short_total_return,
        combined_total_return,
        long_ann_return,
        short_ann_return,
        combined_ann_return,
        long_sharpe,
        short_sharpe,
        combined_sharpe,
        long_return_share,
        short_return_share,
        hedge_basis_total_return,
        hedged_net_total_return,
        hedged_net_sharpe,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluate_factor_attribution_exact_ols_and_hac_edge_cases() {
        // Construct a synthetic 30-row 2-factor series with known alpha, betas, and autocorrelated residuals.
        let n = 30_usize;
        let mut f_ret = vec![0.0_f64; n * 2];
        let mut ret = vec![0.0_f64; n];
        let mut e_prev = 0.0_f64;
        for t in 0..n {
            let tf = t as f64;
            let f1 = 0.01 * (0.4 * tf + 0.1).sin() + 0.003 * ((t % 4) as f64 - 1.5);
            let f2 = 0.008 * (0.7 * tf + 0.5).cos() - 0.002 * ((t % 3) as f64 - 1.0);
            let eps = 0.6 * e_prev + 0.002 * (1.3 * tf).sin();
            e_prev = eps;
            f_ret[t * 2] = f1;
            f_ret[t * 2 + 1] = f2;
            ret[t] = 0.001 + 1.2 * f1 - 0.5 * f2 + eps;
        }
        let names = vec!["F1".to_string(), "F2".to_string()];

        // Pad leading and trailing NaNs to verify edge trimming.
        let mut ret_padded = vec![f64::NAN];
        ret_padded.extend_from_slice(&ret);
        ret_padded.push(f64::NAN);
        let mut f_padded = vec![0.0, f64::NAN];
        f_padded.extend_from_slice(&f_ret);
        f_padded.extend_from_slice(&[f64::NAN, 0.0]);

        let rep = evaluate_factor_attribution(&ret_padded, &f_padded, &names, 3, 252.0)
            .expect("factor attribution");
        assert_eq!(rep.n_obs, n);
        assert_eq!(rep.n_factors, 2);
        assert_eq!(rep.hac_lags, 3);
        assert!((rep.alpha_annualized - rep.alpha * 252.0).abs() < 1e-14);
        assert!(rep.r_squared > 0.8 && rep.r_squared <= 1.0);
        assert!(rep.alpha_se_hac > 0.0 && rep.alpha_se_ols > 0.0);
        assert!((rep.alpha_t_stat_hac - rep.alpha / rep.alpha_se_hac).abs() < 1e-12);
        assert!((rep.alpha_p_value_hac - two_sided_normal_p(rep.alpha_t_stat_hac)).abs() < 1e-14);
        assert_eq!(rep.factors.len(), 2);
        assert_eq!(rep.factors[0].name, "F1");
        assert_eq!(rep.factors[1].name, "F2");

        // Interior NaN fails closed when hac_lags > 0, but drops complete-case when hac_lags == 0.
        let mut ret_hole = ret.clone();
        ret_hole[10] = f64::NAN;
        assert!(matches!(
            evaluate_factor_attribution(&ret_hole, &f_ret, &names, 2, 252.0),
            Err(DiagError::InvalidParameter(_))
        ));
        let rep_hc1 = evaluate_factor_attribution(&ret_hole, &f_ret, &names, 0, 252.0)
            .expect("hac_lags=0 drops interior NaN");
        assert_eq!(rep_hc1.n_obs, n - 1);

        // Collinear factor matrix fails closed.
        let mut f_collinear = f_ret.clone();
        for t in 0..n {
            f_collinear[t * 2 + 1] = 2.0 * f_collinear[t * 2];
        }
        assert!(matches!(
            evaluate_factor_attribution(&ret, &f_collinear, &names, 2, 252.0),
            Err(DiagError::InvalidParameter(_))
        ));

        // Infinite entry fails closed.
        let mut ret_inf = ret.clone();
        ret_inf[0] = f64::INFINITY;
        assert!(matches!(
            evaluate_factor_attribution(&ret_inf, &f_ret, &names, 2, 252.0),
            Err(DiagError::InvalidParameter(_))
        ));
    }

    #[test]
    fn r2_oos_zero_and_mean_benchmark_and_edge_cases() {
        let y_true = [1.0, 2.0, f64::NAN, 3.0, 4.0];
        let y_pred = [1.1, 1.9, 99.0, 3.2, 3.8];
        // Valid pairs: (1, 1.1), (2, 1.9), (3, 3.2), (4, 3.8)
        // ss_res = 0.01 + 0.01 + 0.04 + 0.04 = 0.10
        // ss_zero = 1 + 4 + 9 + 16 = 30.0 => r2_zero = 1 - 0.1/30
        // mean = 2.5, ss_mean = 2.25 + 0.25 + 0.25 + 2.25 = 5.0 => r2_mean = 1 - 0.1/5 = 0.98
        let r_zero = r2_oos(&y_true, &y_pred, true).expect("zero bench");
        let r_mean = r2_oos(&y_true, &y_pred, false).expect("mean bench");
        assert!((r_zero - (1.0 - 0.1 / 30.0)).abs() < 1e-14);
        assert!((r_mean - 0.98).abs() < 1e-14);

        // Constant y fails mean benchmark, succeeds zero benchmark.
        assert!(matches!(
            r2_oos(&[2.0, 2.0, 2.0], &[2.0, 2.1, 1.9], false),
            Err(DiagError::InvalidParameter(_))
        ));
        assert!(r2_oos(&[2.0, 2.0, 2.0], &[2.0, 2.1, 1.9], true).is_ok());

        // Infinite input rejected.
        assert!(matches!(
            r2_oos(&[1.0, f64::INFINITY], &[1.0, 2.0], true),
            Err(DiagError::InvalidParameter(_))
        ));
    }

    #[test]
    fn within_group_fe_ols_exact_within_dof_and_singleton_drop() {
        // 3 groups of 3 obs each + 1 singleton group (dropped since min_obs=2).
        // True model: y = alpha_g + 2.5 * x + u
        // Group 10: alpha=10, x=[-1, 0, 1], u=[ 0.1, -0.2,  0.1]
        // Group 20: alpha=-5, x=[-1, 0, 1], u=[-0.1,  0.2, -0.1]
        // Group 30: alpha= 3, x=[-2, 0, 2], u=[ 0.2, -0.4,  0.2]
        // Singleton group 99: x=[100], y=[-500] (must be dropped)
        // Notice within each group, sum(dx * u) == 0 so exact beta_hat == 2.5!
        // s_xx = 2 + 2 + 8 = 12; ss_res = 0.06 + 0.06 + 0.24 = 0.36;
        // df_within = 9 - 3 - 1 = 5 (NOT 9 - 2 = 7!).
        // exact se = sqrt((0.36 / 5.0) / 12.0) = sqrt(0.006).
        let group_ids = [10, 10, 10, 20, 20, 20, 30, 30, 30, 99];
        let x = [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -2.0, 0.0, 2.0, 100.0];
        let y = [
            10.0 - 2.5 + 0.1,
            10.0 - 0.2,
            10.0 + 2.5 + 0.1,
            -5.0 - 2.5 - 0.1,
            -5.0 + 0.2,
            -5.0 + 2.5 - 0.1,
            3.0 - 5.0 + 0.2,
            3.0 - 0.4,
            3.0 + 5.0 + 0.2,
            -500.0,
        ];
        let rep = within_group_fe_ols(&x, &y, &group_ids, 2).expect("within FE OLS");
        assert_eq!(rep.n_obs, 9);
        assert_eq!(rep.n_groups, 3);
        assert!((rep.beta - 2.5).abs() < 1e-13);
        let expected_se = ((0.36 / 5.0) / 12.0_f64).sqrt();
        assert!((rep.se - expected_se).abs() < 1e-13);
        assert!((rep.t_stat - 2.5 / expected_se).abs() < 1e-12);
        let s_yy = 2.5_f64.powi(2) * 12.0 + 0.36;
        assert!((rep.r2_within - (1.0 - 0.36 / s_yy)).abs() < 1e-13);

        // Zero within-group x variance fails closed (including `[0.7, 0.7, 0.7]` rounding-dust trap).
        assert!(matches!(
            within_group_fe_ols(
                &[1.0, 1.0, 2.0, 2.0],
                &[1.0, 2.0, 3.0, 4.0],
                &[1, 1, 2, 2],
                2
            ),
            Err(DiagError::InvalidParameter(_))
        ));
        assert!(matches!(
            within_group_fe_ols(
                &[0.7, 0.7, 0.7, 0.3, 0.3, 0.3],
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                &[1, 1, 1, 2, 2, 2],
                2
            ),
            Err(DiagError::InvalidParameter(_))
        ));

        // FE shift invariance under large per-group constants c_g = {+1e13, +2e13, -1e13}.
        let mut x_shifted = x;
        for (idx, &gid) in group_ids.iter().enumerate() {
            x_shifted[idx] += match gid {
                10 => 1.0e13,
                20 => 2.0e13,
                30 => -1.0e13,
                _ => 0.0,
            };
        }
        let rep_shift = within_group_fe_ols(&x_shifted, &y, &group_ids, 2)
            .expect("within FE OLS large group shift invariance");
        assert!((rep_shift.beta - rep.beta).abs() < 1e-12);
        assert!((rep_shift.se - rep.se).abs() < 1e-12);
        assert!((rep_shift.t_stat - rep.t_stat).abs() < 1e-11);
        assert!((rep_shift.p_value - rep.p_value).abs() < 1e-12);
        assert!((rep_shift.r2_within - rep.r2_within).abs() < 1e-12);

        // Scale equivariance at 1e-13 scale (no hardcoded 1.0 floor in identifiability or t-guard).
        let x_tiny: Vec<f64> = x.iter().map(|&v| v * 1e-13).collect();
        let y_tiny: Vec<f64> = y.iter().map(|&v| v * 1e-13).collect();
        let rep_tiny = within_group_fe_ols(&x_tiny, &y_tiny, &group_ids, 2)
            .expect("within FE OLS 1e-13 scale equivariance");
        assert!((rep_tiny.beta - rep.beta).abs() < 1e-12);
        assert!((rep_tiny.se - rep.se).abs() < 1e-12);
        assert!((rep_tiny.t_stat - rep.t_stat).abs() < 1e-11);
        assert!((rep_tiny.p_value - rep.p_value).abs() < 1e-12);
        assert!((rep_tiny.r2_within - rep.r2_within).abs() < 1e-12);
    }

    #[test]
    fn binned_power_law_fit_exact_square_root_law_and_tie_collapse() {
        // Exact noiseless y = 3.0 * x^0.5 across 40 points in 4 bins => exponent = 0.5, intercept = ln(3).
        // Use per-bin constant x inside each bin so median(x) and mean(y) satisfy y_mean = 3 * x_med^0.5 exactly!
        let mut x = Vec::new();
        let mut y = Vec::new();
        for &xv in &[1.0_f64, 4.0, 9.0, 16.0] {
            for _ in 0..10 {
                x.push(xv);
                y.push(3.0 * xv.sqrt());
            }
        }
        let rep = binned_power_law_fit(&x, &y, 4).expect("exact power law");
        assert_eq!(rep.n_bins_used, 4);
        assert!((rep.exponent - 0.5).abs() < 1e-12);
        assert!((rep.intercept - 3.0_f64.ln()).abs() < 1e-12);
        assert!(rep.exponent_se < 1e-12);
        assert!((rep.r_squared - 1.0).abs() < 1e-12);
        assert_eq!(rep.bin_counts, vec![10, 10, 10, 10]);

        // Fewer than 3 bins rejected.
        assert!(matches!(
            binned_power_law_fit(&x, &y, 2),
            Err(DiagError::InvalidParameter(_))
        ));
    }

    #[test]
    fn decompose_long_short_legs_exact_identities_and_hedge_basis() {
        let r_l = [0.02, -0.01, 0.03, 0.01, f64::NAN];
        let r_s = [-0.01, 0.005, -0.02, 0.005, 0.01];
        let r_h = [0.005, 0.002, -0.01, 0.003, 0.0];

        let rep = decompose_long_short_legs(&r_l, &r_s, 1.0, 0.5, Some(&r_h), 0.5, 252.0)
            .expect("long-short decomposition");
        assert_eq!(rep.n_obs, 4);
        // Exact additive annualized return identity.
        assert!(
            (rep.combined_ann_return - (rep.long_ann_return + rep.short_ann_return)).abs() < 1e-14
        );
        assert!((rep.long_return_share + rep.short_return_share - 1.0).abs() < 1e-14);
        assert!(rep.hedge_basis_total_return.is_some());
        assert!(rep.hedged_net_total_return.is_some());
        assert!(rep.hedged_net_sharpe.is_some());

        // Without hedge: hedge fields are None.
        let rep_no_h = decompose_long_short_legs(&r_l, &r_s, 1.0, 1.0, None, 0.0, 252.0)
            .expect("no hedge decomposition");
        assert_eq!(rep_no_h.hedge_basis_total_return, None);
        assert_eq!(rep_no_h.hedged_net_total_return, None);
        assert_eq!(rep_no_h.hedged_net_sharpe, None);

        // Zero combined mean => NaN return shares.
        let flat =
            decompose_long_short_legs(&[0.01, -0.01], &[0.01, -0.01], 1.0, 1.0, None, 0.0, 252.0)
                .expect("zero combined");
        assert!(flat.long_return_share.is_nan());
        assert!(flat.short_return_share.is_nan());
    }

    #[test]
    fn regression_primitives_match_numpy_scipy_oracles_within_spec_tolerances() {
        let assert_close = |got: f64, want: f64, atol: f64, rtol: f64, label: &str| {
            let tol = atol.max(rtol * want.abs());
            assert!(
                (got - want).abs() <= tol,
                "{label}: got={got:.16e}, want={want:.16e}, diff={:.3e} > tol={tol:.3e}",
                (got - want).abs()
            );
        };

        // 1. 3-factor OLS + Bartlett Newey-West HAC (L = 4, statsmodels use_correction=True, use_t=False)
        let n = 30_usize;
        let mut f_ret = vec![0.0_f64; n * 3];
        let mut y = vec![0.0_f64; n];
        let mut e_prev = 0.0_f64;
        for t in 0..n {
            let tf = t as f64;
            let f1 = 0.01 * (0.4 * tf + 0.1).sin() + 0.003 * ((t % 4) as f64 - 1.5);
            let f2 = 0.008 * (0.7 * tf + 0.5).cos() - 0.002 * ((t % 3) as f64 - 1.0);
            let f3 = 0.006 * (1.1 * tf - 0.3).sin() + 0.0015 * ((t % 5) as f64 - 2.0);
            let eps = 0.6 * e_prev + 0.002 * (1.3 * tf).sin();
            e_prev = eps;
            f_ret[t * 3] = f1;
            f_ret[t * 3 + 1] = f2;
            f_ret[t * 3 + 2] = f3;
            y[t] = 0.001 + 1.2 * f1 - 0.5 * f2 + 0.35 * f3 + eps;
        }
        let names = vec!["F1".into(), "F2".into(), "F3".into()];
        let rep =
            evaluate_factor_attribution(&y, &f_ret, &names, 4, 252.0).expect("3-factor oracle");

        let ref_theta = [
            0.001_049_551_632_099_062_9,
            1.225_609_257_415_087_2,
            -0.476_645_814_084_874_16,
            0.266_656_093_061_423_2,
        ];
        let ref_se_ols = [
            0.000_257_897_987_479_913_1,
            0.032_636_590_301_369_53,
            0.044_252_090_694_158_225,
            0.049_233_640_506_499_664,
        ];
        let ref_t_ols = [
            4.069_638_706_198_936,
            37.553_226_182_566_53,
            -10.771_147_907_545_005,
            5.416_136_006_156_606,
        ];
        let ref_p_ols = [
            0.000_389_784_586_594_208_33,
            3.504_639_853_819_177_5e-24,
            4.415_479_001_125_651e-11,
            1.124_420_685_581_018_7e-5,
        ];
        let ref_se_hac = [
            0.000_133_660_559_381_831_54,
            0.032_687_616_751_360_28,
            0.048_735_932_504_928_844,
            0.058_387_843_232_713_71,
        ];
        let ref_t_hac = [
            7.852_366_000_510_157,
            37.494_604_355_457_76,
            -9.780_172_238_146_243,
            4.566_979_670_727_422,
        ];
        let ref_p_hac = [
            4.082_609_923_848_375e-15,
            1.127_775_621_659_113_5e-307,
            1.369_772_435_435_070_5e-22,
            4.948_019_773_040_837e-6,
        ];

        assert_close(rep.alpha, ref_theta[0], 1e-11, 1e-10, "alpha");
        assert_close(
            rep.alpha_se_ols,
            ref_se_ols[0],
            1e-11,
            1e-10,
            "alpha_se_ols",
        );
        assert_close(
            rep.alpha_t_stat_ols,
            ref_t_ols[0],
            1e-11,
            1e-10,
            "alpha_t_ols",
        );
        assert_close(
            rep.alpha_p_value_ols,
            ref_p_ols[0],
            0.0,
            1e-10,
            "alpha_p_ols",
        );
        assert_close(
            rep.alpha_se_hac,
            ref_se_hac[0],
            1e-11,
            1e-10,
            "alpha_se_hac",
        );
        assert_close(
            rep.alpha_t_stat_hac,
            ref_t_hac[0],
            1e-11,
            1e-10,
            "alpha_t_hac",
        );
        assert_close(
            rep.alpha_p_value_hac,
            ref_p_hac[0],
            0.0,
            1e-10,
            "alpha_p_hac",
        );
        assert_close(rep.r_squared, 0.985_389_569_511_841_1, 1e-11, 1e-10, "r2");
        assert_close(
            rep.adj_r_squared,
            0.983_703_750_609_361_2,
            1e-11,
            1e-10,
            "adj_r2",
        );
        assert_close(
            rep.residual_std,
            0.001_411_464_885_574_333_1,
            1e-11,
            1e-10,
            "sigma",
        );

        // Scale invariance of OLS/HAC t-stats, p-values, and R^2 under tiny y -> 1e-16 * y.
        let y_tiny: Vec<f64> = y.iter().map(|&v| v * 1e-16).collect();
        let rep_tiny = evaluate_factor_attribution(&y_tiny, &f_ret, &names, 4, 252.0)
            .expect("tiny-y scale invariance");
        assert_close(
            rep_tiny.alpha_t_stat_ols,
            rep.alpha_t_stat_ols,
            1e-10,
            1e-10,
            "tiny alpha_t_ols",
        );
        assert_close(
            rep_tiny.alpha_p_value_ols,
            rep.alpha_p_value_ols,
            0.0,
            1e-10,
            "tiny alpha_p_ols",
        );
        assert_close(
            rep_tiny.alpha_t_stat_hac,
            rep.alpha_t_stat_hac,
            1e-10,
            1e-10,
            "tiny alpha_t_hac",
        );
        assert_close(
            rep_tiny.alpha_p_value_hac,
            rep.alpha_p_value_hac,
            0.0,
            1e-10,
            "tiny alpha_p_hac",
        );
        assert_close(rep_tiny.r_squared, rep.r_squared, 1e-11, 1e-10, "tiny r2");

        for j in 0..3 {
            let term = &rep.factors[j];
            assert_close(term.beta, ref_theta[j + 1], 1e-11, 1e-10, "beta");
            assert_close(term.se_ols, ref_se_ols[j + 1], 1e-11, 1e-10, "se_ols");
            assert_close(term.t_stat_ols, ref_t_ols[j + 1], 1e-11, 1e-10, "t_ols");
            assert_close(term.p_value_ols, ref_p_ols[j + 1], 0.0, 1e-10, "p_ols");
            assert_close(term.se_hac, ref_se_hac[j + 1], 1e-11, 1e-10, "se_hac");
            assert_close(term.t_stat_hac, ref_t_hac[j + 1], 1e-11, 1e-10, "t_hac");
            assert_close(term.p_value_hac, ref_p_hac[j + 1], 0.0, 1e-10, "p_hac");
        }

        // 2. Unbalanced within-group FE OLS vs NumPy/SciPy LSDV oracle (4 groups + 1 dropped singleton)
        let gids = [10, 10, 10, 20, 20, 20, 20, 30, 30, 40, 40, 40, 40, 40, 99];
        let x_fe = [
            1.2, 2.5, 0.8, -0.5, 0.3, 1.7, 2.1, 3.0, 4.5, -1.0, 0.0, 0.5, 1.5, 2.5, 50.0,
        ];
        let y_fe = [
            5.1, 7.9, 4.0, 1.2, 2.9, 5.4, 6.8, 9.2, 12.8, -2.3, -0.1, 1.4, 3.2, 5.9, 999.0,
        ];
        let fe = within_group_fe_ols(&x_fe, &y_fe, &gids, 2).expect("LSDV oracle");
        assert_eq!(fe.n_obs, 14);
        assert_eq!(fe.n_groups, 4);
        assert_close(fe.beta, 2.236_029_156_542_868, 1e-11, 1e-10, "fe_beta");
        assert_close(fe.se, 0.065_703_298_256_312_96, 1e-11, 1e-10, "fe_se");
        assert_close(fe.t_stat, 34.032_220_845_595_425, 1e-11, 1e-10, "fe_t");
        assert_close(fe.p_value, 8.055_729_795_223_927e-11, 0.0, 1e-10, "fe_p");
        assert_close(fe.r2_within, 0.992_289_186_722_805, 1e-11, 1e-10, "fe_r2_w");

        // 3. Noisy quantile-binned power-law fit vs NumPy R7 quantile + log-log OLS oracle
        let x_pl: Vec<f64> = (0..25)
            .map(|i| 0.5 + 0.35 * (i as f64) + 0.07 * (i as f64).sin())
            .collect();
        let y_pl: Vec<f64> = (0..25)
            .map(|i| 2.4 * x_pl[i].powf(0.62) * (1.0 + 0.05 * (1.7 * (i as f64)).cos()))
            .collect();
        let pl = binned_power_law_fit(&x_pl, &y_pl, 5).expect("power-law oracle");
        assert_eq!(pl.n_bins_used, 5);
        assert_eq!(pl.bin_counts, vec![5, 5, 5, 5, 5]);
        assert_close(pl.exponent, 0.639_402_757_406_813, 1e-11, 1e-10, "pl_exp");
        assert_close(
            pl.exponent_se,
            0.009_277_080_830_704_935,
            1e-11,
            1e-10,
            "pl_se",
        );
        assert_close(
            pl.intercept,
            0.839_015_000_377_195_8,
            1e-11,
            1e-10,
            "pl_int",
        );
        assert_close(pl.r_squared, 0.999_368_867_212_807_8, 1e-11, 1e-10, "pl_r2");
    }
}
