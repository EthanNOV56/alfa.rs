//! Pure causal multi-day cross-impact regularized regression (`L2a`).
//!
//! Operates strictly on contiguous bar-panel slices and disjoint `session_ranges: &[(usize, usize)]`
//! (zero financial domain contracts). Delegates 100% of Ridge and Lasso Gram solves directly to
//! `so-reg 0.7.0` (`solve_ridge_gram_path` / `solve_ridge_gram`) and `so-optim 0.7.0`
//! (`GramSufficientStats`, `compute_gram_lambda_max`, `log_lambda_grid`, `solve_elastic_net_gram_cd`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_linalg::Mat;
use so_optim::{
    CoordinateDescentConfig, GramSufficientStats, compute_gram_lambda_max, log_lambda_grid,
    solve_elastic_net_gram_cd,
};

use crate::error::LearnError;

const STD_EPS: f64 = 1e-8;
const ZERO_VAR_REL_TOL: f64 = 1e-12;
const LASSO_TIE_L2: f64 = 1e-12;

fn invalid(detail: impl Into<String>) -> LearnError {
    LearnError::invalid(detail)
}

/// Regularization solver family for cross-impact estimation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrossImpactPenalty {
    /// RidgeCV over an unnormalized alpha grid solving `(Z^T Z + alpha I) w = Z^T y_c`.
    Ridge { alphas: Vec<f64> },
    /// LassoCV minimizing `(1 / (2n)) ||y_c - Z w||_2^2 + l1 ||w||_1 + 0.5 * 1e-12 ||w||_2^2`.
    Lasso {
        alphas: Option<Vec<f64>>,
        n_alphas: usize,
        tol: f64,
        max_iter: usize,
    },
}

impl Default for CrossImpactPenalty {
    fn default() -> Self {
        Self::Ridge {
            alphas: vec![1e-1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0],
        }
    }
}

/// Configuration for causal intra-session cross-impact estimation and walk-forward evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrossImpactConfig {
    pub penalty: CrossImpactPenalty,
    /// Prediction horizon in bars (`0` = contemporaneous `r_{t,i}`; `>= 1` = sum of `h` forward bars).
    pub horizon_bars: usize,
    /// Execution/observation latency in bars (`Delta >= 0`, applied when `horizon_bars >= 1`).
    pub latency_bars: usize,
    /// Trailing chronological fraction of training samples held out for internal horizon-purged CV.
    pub val_frac: f64,
    /// Number of trailing training days used for each out-of-sample day in walk-forward mode.
    pub train_days: usize,
    /// Lag `L` (in OOS days) for cross-impact matrix stability correlation; defaults to `train_days`
    /// so compared training windows `[d - L, d)` and `[d, d + L)` have zero overlap.
    pub stability_lag_days: Option<usize>,
    /// Leading asset-specific self-feature count `M_self` preceding the `N` cross-asset features.
    pub self_feature_count: usize,
}

impl Default for CrossImpactConfig {
    fn default() -> Self {
        Self {
            penalty: CrossImpactPenalty::default(),
            horizon_bars: 1,
            latency_bars: 0,
            val_frac: 0.25,
            train_days: 5,
            stability_lag_days: None,
            self_feature_count: 0,
        }
    }
}

impl CrossImpactConfig {
    pub fn validate(&self) -> Result<(), LearnError> {
        if !self.val_frac.is_finite() || !(0.0 < self.val_frac && self.val_frac <= 0.5) {
            return Err(invalid(format!(
                "cross_impact val_frac must be finite in (0, 0.5] (got {})",
                self.val_frac
            )));
        }
        if self.train_days == 0 {
            return Err(invalid("cross_impact train_days must be >= 1"));
        }
        if let Some(0) = self.stability_lag_days {
            return Err(invalid(
                "cross_impact stability_lag_days must be >= 1 when specified",
            ));
        }
        match &self.penalty {
            CrossImpactPenalty::Ridge { alphas } => {
                if alphas.is_empty() {
                    return Err(invalid("cross_impact Ridge alphas grid must be non-empty"));
                }
                for &a in alphas {
                    if !a.is_finite() || a < 0.0 {
                        return Err(invalid(format!(
                            "cross_impact Ridge alpha must be finite and >= 0 (got {a})"
                        )));
                    }
                }
            }
            CrossImpactPenalty::Lasso {
                alphas,
                n_alphas,
                tol,
                max_iter,
            } => {
                if let Some(grid) = alphas {
                    if grid.is_empty() {
                        return Err(invalid("cross_impact Lasso alphas grid must be non-empty"));
                    }
                    for &a in grid {
                        if !a.is_finite() || a < 0.0 {
                            return Err(invalid(format!(
                                "cross_impact Lasso alpha must be finite and >= 0 (got {a})"
                            )));
                        }
                    }
                } else if *n_alphas == 0 {
                    return Err(invalid(
                        "cross_impact Lasso n_alphas must be >= 1 when alphas is None",
                    ));
                }
                if !tol.is_finite() || *tol <= 0.0 {
                    return Err(invalid("cross_impact Lasso tol must be finite and > 0"));
                }
                if *max_iter == 0 {
                    return Err(invalid("cross_impact Lasso max_iter must be >= 1"));
                }
            }
        }
        Ok(())
    }
}

/// Pure borrowed slice view of a single day's session-segmented bar panel (`L2a`).
///
/// - `features`: row-major `(n_bars, n_assets, n_features)`
/// - `targets`: row-major `(n_bars, n_assets)` single-bar returns `r_{t, i}`
/// - `session_ranges`: disjoint half-open continuous sessions `(seg_start, seg_end)` within `0..n_bars`
#[derive(Debug, Clone, Copy)]
pub struct CrossImpactSlicePanel<'a> {
    pub session_ranges: &'a [(usize, usize)],
    pub features: &'a [f64],
    pub targets: &'a [f64],
    pub n_bars: usize,
    pub n_assets: usize,
    pub n_features: usize,
}

impl CrossImpactSlicePanel<'_> {
    pub fn validate(&self) -> Result<(), LearnError> {
        if self.n_bars == 0 || self.n_assets == 0 || self.n_features == 0 {
            return Err(invalid(
                "CrossImpactSlicePanel requires n_bars >= 1, n_assets >= 1, n_features >= 1",
            ));
        }
        let target_len = self
            .n_bars
            .checked_mul(self.n_assets)
            .ok_or_else(|| invalid("CrossImpactSlicePanel n_bars * n_assets overflows"))?;
        let feat_len = target_len
            .checked_mul(self.n_features)
            .ok_or_else(|| invalid("CrossImpactSlicePanel feature dimensions overflow"))?;
        if self.targets.len() != target_len {
            return Err(invalid(format!(
                "CrossImpactSlicePanel targets length ({}) != expected ({target_len})",
                self.targets.len()
            )));
        }
        if self.features.len() != feat_len {
            return Err(invalid(format!(
                "CrossImpactSlicePanel features length ({}) != expected ({feat_len})",
                self.features.len()
            )));
        }
        if self.session_ranges.is_empty() {
            return Err(invalid(
                "CrossImpactSlicePanel requires at least one session range",
            ));
        }
        let mut prev_end = 0usize;
        for (idx, &(s, e)) in self.session_ranges.iter().enumerate() {
            if s >= e || e > self.n_bars {
                return Err(invalid(format!(
                    "CrossImpactSlicePanel session_ranges[{idx}] = ({s}, {e}) is invalid for n_bars = {}",
                    self.n_bars
                )));
            }
            if idx > 0 && s < prev_end {
                return Err(invalid(format!(
                    "CrossImpactSlicePanel session_ranges[{idx}] ({s}..{e}) overlaps prior end {prev_end}"
                )));
            }
            prev_end = e;
        }
        Ok(())
    }
}

/// Fitted cross-impact model and OOS predictions for a single test day.
#[derive(Debug, Clone)]
pub struct CrossImpactDayFit {
    /// Row-major `(n_test_bars, n_assets)` OOS predictions (`NaN` on excluded boundary bars).
    pub predictions: Vec<f64>,
    /// Row-major `(n_test_bars, n_assets)` aligned OOS targets (`NaN` on excluded boundary bars).
    pub targets: Vec<f64>,
    /// Row-major `(n_assets, n_features)` standardized coefficients per target asset.
    pub coefficients: Vec<f64>,
    /// Per-asset training target means (`intercept = y_bar_tr`).
    pub intercepts: Vec<f64>,
    /// Selected regularization strength per target asset.
    pub selected_alphas: Vec<f64>,
    /// Row-major `(n_assets, n_assets)` cross-impact coefficient matrix `C^{(d)}` extracted from
    /// `coefficients[:, self_feature_count .. self_feature_count + n_assets]` when available.
    pub cross_matrix: Vec<f64>,
    pub n_train_bars: usize,
    pub n_test_bars: usize,
}

/// Aggregated walk-forward cross-impact result across `D_oos = n_days - train_days` OOS days.
#[derive(Debug, Clone)]
pub struct CrossImpactWalkForwardResult {
    pub day_fits: Vec<CrossImpactDayFit>,
    /// Mean Pearson correlation between flattened `C^{(d)}` and `C^{(d + L)}` across OOS days.
    pub lag_l_stability_corr: Option<f64>,
    pub stability_pairs_used: usize,
    /// Pooled OOS `R^2` over all finite `(prediction, target)` pairs.
    pub oos_r2: Option<f64>,
}

/// Enumerate strictly intra-session valid formation bar indices and forward targets for one asset.
fn collect_day_samples_for_asset(
    panel: &CrossImpactSlicePanel<'_>,
    asset: usize,
    horizon_bars: usize,
    latency_bars: usize,
) -> Vec<(usize, f64)> {
    let n_assets = panel.n_assets;
    let n_features = panel.n_features;
    let mut out = Vec::new();
    for &(seg_start, seg_end) in panel.session_ranges {
        let seg_len = seg_end - seg_start;
        if horizon_bars == 0 {
            for t in seg_start..seg_end {
                let y = panel.targets[t * n_assets + asset];
                if !y.is_finite() {
                    continue;
                }
                let x_off = (t * n_assets + asset) * n_features;
                let x_slice = &panel.features[x_off..x_off + n_features];
                if x_slice.iter().all(|v| v.is_finite()) {
                    out.push((t, y));
                }
            }
        } else {
            let min_len = 1usize
                .saturating_add(latency_bars)
                .saturating_add(horizon_bars);
            if seg_len <= min_len {
                continue;
            }
            let t_begin = seg_start + 1;
            let t_end = seg_end - latency_bars - horizon_bars;
            for t in t_begin..t_end {
                let x_off = (t * n_assets + asset) * n_features;
                let x_slice = &panel.features[x_off..x_off + n_features];
                if !x_slice.iter().all(|v| v.is_finite()) {
                    continue;
                }
                let mut y_sum = 0.0;
                let mut valid = true;
                for m in 1..=horizon_bars {
                    let r = panel.targets[(t + latency_bars + m) * n_assets + asset];
                    if !r.is_finite() {
                        valid = false;
                        break;
                    }
                    y_sum += r;
                }
                if valid && y_sum.is_finite() {
                    out.push((t, y_sum));
                }
            }
        }
    }
    out
}

struct StandardizedFold {
    mean_x: Vec<f64>,
    inv_scale: Vec<f64>,
    zero_col: Vec<bool>,
    mean_y: f64,
    gram: Mat<f64>,
    xty: Vec<f64>,
    n: usize,
}

fn standardize_and_build_gram(
    x_rows: &[f64],
    y_rows: &[f64],
    n_obs: usize,
    p: usize,
) -> Result<StandardizedFold, LearnError> {
    if n_obs == 0 {
        return Err(invalid("cross_impact fold has zero observations"));
    }
    let nf = n_obs as f64;
    let m0_y = y_rows.iter().sum::<f64>() / nf;
    let mean_y = m0_y + y_rows.iter().map(|&v| v - m0_y).sum::<f64>() / nf;
    let mut mean_x = vec![0.0; p];
    for r in 0..n_obs {
        let row = &x_rows[r * p..(r + 1) * p];
        for j in 0..p {
            mean_x[j] += row[j];
        }
    }
    for m in &mut mean_x {
        *m /= nf;
    }
    let mut corr_x = vec![0.0; p];
    for r in 0..n_obs {
        let row = &x_rows[r * p..(r + 1) * p];
        for j in 0..p {
            corr_x[j] += row[j] - mean_x[j];
        }
    }
    for j in 0..p {
        mean_x[j] += corr_x[j] / nf;
    }

    let mut var_x = vec![0.0; p];
    for r in 0..n_obs {
        let row = &x_rows[r * p..(r + 1) * p];
        for j in 0..p {
            let d = row[j] - mean_x[j];
            var_x[j] += d * d;
        }
    }

    let mut inv_scale = vec![0.0; p];
    let mut zero_col = vec![false; p];
    for j in 0..p {
        let std_j = (var_x[j] / nf).sqrt();
        if std_j <= ZERO_VAR_REL_TOL * mean_x[j].abs().max(1.0) {
            zero_col[j] = true;
            inv_scale[j] = 0.0;
        } else {
            inv_scale[j] = 1.0 / (std_j + STD_EPS);
        }
    }

    let mut gram = Mat::<f64>::zeros(p, p);
    let mut xty = vec![0.0; p];
    let mut z_row = vec![0.0; p];
    for r in 0..n_obs {
        let row = &x_rows[r * p..(r + 1) * p];
        let yc = y_rows[r] - mean_y;
        for j in 0..p {
            z_row[j] = if zero_col[j] {
                0.0
            } else {
                (row[j] - mean_x[j]) * inv_scale[j]
            };
        }
        for i in 0..p {
            let zi = z_row[i];
            if zi == 0.0 {
                continue;
            }
            xty[i] += zi * yc;
            for j in i..p {
                let zj = z_row[j];
                if zj != 0.0 {
                    gram[(i, j)] += zi * zj;
                }
            }
        }
    }
    for i in 0..p {
        for j in (i + 1)..p {
            gram[(j, i)] = gram[(i, j)];
        }
    }

    Ok(StandardizedFold {
        mean_x,
        inv_scale,
        zero_col,
        mean_y,
        gram,
        xty,
        n: n_obs,
    })
}

fn eval_val_mse(
    fold: &StandardizedFold,
    w: &[f64],
    val_x: &[f64],
    val_y: &[f64],
    n_val: usize,
    p: usize,
) -> f64 {
    if n_val == 0 {
        return f64::INFINITY;
    }
    let mut sse = 0.0;
    for r in 0..n_val {
        let row = &val_x[r * p..(r + 1) * p];
        let mut pred = fold.mean_y;
        for j in 0..p {
            if !fold.zero_col[j] && w[j] != 0.0 {
                pred += ((row[j] - fold.mean_x[j]) * fold.inv_scale[j]) * w[j];
            }
        }
        let err = val_y[r] - pred;
        sse += err * err;
    }
    sse / (n_val as f64)
}

fn solve_ridge_alpha(fold: &StandardizedFold, alpha: f64) -> Result<Vec<f64>, LearnError> {
    let eff_alpha = if alpha == 0.0 {
        1e-10 * (fold.n as f64)
    } else {
        alpha
    };
    let so_gram = GramSufficientStats {
        xtx: fold.gram.as_ref(),
        xty: &fold.xty,
        n: fold.n,
        x_mean: None,
        y_mean: None,
    };
    let fit =
        so_reg::solve_ridge_gram(&so_gram, eff_alpha, false).map_err(|err| LearnError::Model {
            detail: format!("cross_impact so_reg::solve_ridge_gram failed: {err}"),
        })?;
    let mut w = fit.coefficients;
    for (j, &zc) in fold.zero_col.iter().enumerate() {
        if zc || !w[j].is_finite() {
            w[j] = 0.0;
        }
    }
    Ok(w)
}

fn build_lasso_grid(
    fold: &StandardizedFold,
    alphas: Option<&[f64]>,
    n_alphas: usize,
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, LearnError> {
    if let Some(grid) = alphas {
        let mut sorted = grid.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        return Ok(sorted);
    }
    let so_gram = GramSufficientStats {
        xtx: fold.gram.as_ref(),
        xty: &fold.xty,
        n: fold.n,
        x_mean: None,
        y_mean: None,
    };
    let cfg = CoordinateDescentConfig {
        alpha: 1.0,
        fit_intercept: false,
        non_negative: false,
        max_iter,
        tol,
        penalty_factors: None,
    };
    let lam_max = compute_gram_lambda_max(&so_gram, &cfg)
        .unwrap_or(1e-4)
        .max(1e-6);
    if n_alphas == 1 {
        return Ok(vec![lam_max * 0.1]);
    }
    let lam_min = (lam_max * 1e-3).max(1e-9);
    let mut grid =
        log_lambda_grid(lam_min, lam_max, n_alphas).map_err(|err| LearnError::Model {
            detail: format!("cross_impact so_optim::log_lambda_grid failed: {err}"),
        })?;
    grid.sort_by(|a, b| b.total_cmp(a));
    Ok(grid)
}

fn solve_lasso_single(
    fold: &StandardizedFold,
    l1: f64,
    w_warm: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, LearnError> {
    let so_gram = GramSufficientStats {
        xtx: fold.gram.as_ref(),
        xty: &fold.xty,
        n: fold.n,
        x_mean: None,
        y_mean: None,
    };
    let lambda_tot = l1 + LASSO_TIE_L2;
    let alpha = if lambda_tot > 0.0 {
        (l1 / lambda_tot).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cd_cfg = CoordinateDescentConfig {
        alpha,
        fit_intercept: false,
        non_negative: false,
        max_iter,
        tol,
        penalty_factors: None,
    };
    let res = solve_elastic_net_gram_cd(&so_gram, lambda_tot, w_warm, &cd_cfg).map_err(|err| {
        LearnError::Model {
            detail: format!("cross_impact so_optim::solve_elastic_net_gram_cd failed: {err}"),
        }
    })?;
    let mut w = res.coef;
    for (j, &zc) in fold.zero_col.iter().enumerate() {
        if zc || !w[j].is_finite() {
            w[j] = 0.0;
        }
    }
    Ok(w)
}

struct AssetFitOutput {
    asset: usize,
    coef: Vec<f64>,
    intercept: f64,
    selected_alpha: f64,
    test_preds: Vec<(usize, f64, f64)>,
    n_train: usize,
}

fn fit_single_asset(
    asset: usize,
    train_days: &[CrossImpactSlicePanel<'_>],
    test_day: &CrossImpactSlicePanel<'_>,
    cfg: &CrossImpactConfig,
) -> Result<AssetFitOutput, LearnError> {
    let p = test_day.n_features;
    let n_assets = test_day.n_assets;

    let mut x_tr = Vec::new();
    let mut y_tr = Vec::new();
    for day in train_days {
        let samples = collect_day_samples_for_asset(day, asset, cfg.horizon_bars, cfg.latency_bars);
        for (t, y) in samples {
            let x_off = (t * n_assets + asset) * p;
            x_tr.extend_from_slice(&day.features[x_off..x_off + p]);
            y_tr.push(y);
        }
    }
    let n_tr = y_tr.len();
    if n_tr < 2 {
        return Err(invalid(format!(
            "cross_impact asset {asset} has insufficient training samples ({n_tr} < 2)"
        )));
    }

    let full_fold = standardize_and_build_gram(&x_tr, &y_tr, n_tr, p)?;

    let val_start = ((1.0 - cfg.val_frac) * (n_tr as f64)).floor() as usize;
    let sub_tr_end = val_start.saturating_sub(cfg.horizon_bars);
    let has_cv = sub_tr_end >= 2 && val_start < n_tr;

    let (selected_alpha, coef) = match &cfg.penalty {
        CrossImpactPenalty::Ridge { alphas } => {
            let mut grid = alphas.clone();
            grid.sort_by(f64::total_cmp);
            let best_alpha = if has_cv && grid.len() > 1 {
                let sub_fold = standardize_and_build_gram(
                    &x_tr[..sub_tr_end * p],
                    &y_tr[..sub_tr_end],
                    sub_tr_end,
                    p,
                )?;
                let eff_grid: Vec<f64> = grid
                    .iter()
                    .map(|&a| {
                        if a == 0.0 {
                            1e-10 * (sub_fold.n as f64)
                        } else {
                            a
                        }
                    })
                    .collect();
                let so_gram = GramSufficientStats {
                    xtx: sub_fold.gram.as_ref(),
                    xty: &sub_fold.xty,
                    n: sub_fold.n,
                    x_mean: None,
                    y_mean: None,
                };
                let val_x = &x_tr[val_start * p..];
                let val_y = &y_tr[val_start..];
                let n_val = n_tr - val_start;
                let mut best_a = grid[0];
                let mut best_mse = f64::INFINITY;
                if let Ok(path) = so_reg::solve_ridge_gram_path(&so_gram, &eff_grid, false) {
                    for (idx, fit) in path.iter().enumerate() {
                        let mut w = fit.coefficients.clone();
                        for (j, &zc) in sub_fold.zero_col.iter().enumerate() {
                            if zc || !w[j].is_finite() {
                                w[j] = 0.0;
                            }
                        }
                        let mse = eval_val_mse(&sub_fold, &w, val_x, val_y, n_val, p);
                        if mse < best_mse {
                            best_mse = mse;
                            best_a = grid[idx];
                        }
                    }
                } else {
                    for &a in &grid {
                        if let Ok(w) = solve_ridge_alpha(&sub_fold, a) {
                            let mse = eval_val_mse(&sub_fold, &w, val_x, val_y, n_val, p);
                            if mse < best_mse {
                                best_mse = mse;
                                best_a = a;
                            }
                        }
                    }
                }
                best_a
            } else {
                grid[grid.len() / 2]
            };
            let w = solve_ridge_alpha(&full_fold, best_alpha)?;
            (best_alpha, w)
        }
        CrossImpactPenalty::Lasso {
            alphas,
            n_alphas,
            tol,
            max_iter,
        } => {
            let best_alpha = if has_cv {
                let sub_fold = standardize_and_build_gram(
                    &x_tr[..sub_tr_end * p],
                    &y_tr[..sub_tr_end],
                    sub_tr_end,
                    p,
                )?;
                let grid =
                    build_lasso_grid(&sub_fold, alphas.as_deref(), *n_alphas, *tol, *max_iter)?;
                let val_x = &x_tr[val_start * p..];
                let val_y = &y_tr[val_start..];
                let n_val = n_tr - val_start;
                let mut best_a = grid[0];
                let mut best_mse = f64::INFINITY;
                let mut w_warm = vec![0.0; p];
                for &l1 in &grid {
                    if let Ok(w) = solve_lasso_single(&sub_fold, l1, Some(&w_warm), *tol, *max_iter)
                    {
                        w_warm.copy_from_slice(&w);
                        let mse = eval_val_mse(&sub_fold, &w, val_x, val_y, n_val, p);
                        if mse < best_mse {
                            best_mse = mse;
                            best_a = l1;
                        }
                    }
                }
                best_a
            } else {
                let grid =
                    build_lasso_grid(&full_fold, alphas.as_deref(), *n_alphas, *tol, *max_iter)?;
                grid[grid.len() / 2]
            };
            let w = solve_lasso_single(&full_fold, best_alpha, None, *tol, *max_iter)?;
            (best_alpha, w)
        }
    };

    let test_samples =
        collect_day_samples_for_asset(test_day, asset, cfg.horizon_bars, cfg.latency_bars);
    let mut test_preds = Vec::with_capacity(test_samples.len());
    for (t, y_true) in test_samples {
        let x_off = (t * n_assets + asset) * p;
        let row = &test_day.features[x_off..x_off + p];
        let mut pred = full_fold.mean_y;
        for j in 0..p {
            if !full_fold.zero_col[j] && coef[j] != 0.0 {
                pred += ((row[j] - full_fold.mean_x[j]) * full_fold.inv_scale[j]) * coef[j];
            }
        }
        test_preds.push((t, pred, y_true));
    }

    Ok(AssetFitOutput {
        asset,
        coef,
        intercept: full_fold.mean_y,
        selected_alpha,
        test_preds,
        n_train: n_tr,
    })
}

/// Fit causal cross-impact models on `train_days` and predict strictly intra-session on `test_day`.
pub fn fit_predict_cross_impact_day(
    train_days: &[CrossImpactSlicePanel<'_>],
    test_day: &CrossImpactSlicePanel<'_>,
    cfg: &CrossImpactConfig,
) -> Result<CrossImpactDayFit, LearnError> {
    cfg.validate()?;
    if train_days.is_empty() {
        return Err(invalid(
            "fit_predict_cross_impact_day requires at least one training day",
        ));
    }
    test_day.validate()?;
    let n_assets = test_day.n_assets;
    let n_features = test_day.n_features;
    for (idx, day) in train_days.iter().enumerate() {
        day.validate()?;
        if day.n_assets != n_assets || day.n_features != n_features {
            return Err(invalid(format!(
                "train_days[{idx}] shape (n_assets={}, n_features={}) != test_day ({n_assets}, {n_features})",
                day.n_assets, day.n_features
            )));
        }
    }

    let results: Result<Vec<AssetFitOutput>, LearnError> = (0..n_assets)
        .into_par_iter()
        .map(|asset| fit_single_asset(asset, train_days, test_day, cfg))
        .collect();
    let asset_fits = results?;

    let mut predictions = vec![f64::NAN; test_day.n_bars * n_assets];
    let mut targets = vec![f64::NAN; test_day.n_bars * n_assets];
    let mut coefficients = vec![0.0; n_assets * n_features];
    let mut intercepts = vec![0.0; n_assets];
    let mut selected_alphas = vec![0.0; n_assets];
    let mut n_train_bars = 0usize;

    for af in asset_fits {
        let i = af.asset;
        n_train_bars = n_train_bars.max(af.n_train);
        intercepts[i] = af.intercept;
        selected_alphas[i] = af.selected_alpha;
        coefficients[i * n_features..(i + 1) * n_features].copy_from_slice(&af.coef);
        for (t, pred, y_true) in af.test_preds {
            predictions[t * n_assets + i] = pred;
            targets[t * n_assets + i] = y_true;
        }
    }

    let cross_matrix = if cfg.self_feature_count + n_assets <= n_features {
        let mut c_mat = Vec::with_capacity(n_assets * n_assets);
        for i in 0..n_assets {
            let start = i * n_features + cfg.self_feature_count;
            c_mat.extend_from_slice(&coefficients[start..start + n_assets]);
        }
        c_mat
    } else {
        Vec::new()
    };

    Ok(CrossImpactDayFit {
        predictions,
        targets,
        coefficients,
        intercepts,
        selected_alphas,
        cross_matrix,
        n_train_bars,
        n_test_bars: test_day.n_bars,
    })
}

fn dispersion_guarded_pearson(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.len() != b.len() || a.len() < 2 {
        return None;
    }
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut da = 0.0;
    let mut db = 0.0;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        if !xa.is_finite() || !xb.is_finite() {
            return None;
        }
        let va = xa - ma;
        let vb = xb - mb;
        num += va * vb;
        da += va * va;
        db += vb * vb;
    }
    let denom = (da * db).sqrt();
    if denom <= 1e-15 {
        return None;
    }
    Some((num / denom).clamp(-1.0, 1.0))
}

/// Run rolling multi-day walk-forward cross-impact estimation across `days`, computing
/// lag-`L` cross-impact matrix stability correlation and pooled OOS `R^2`.
pub fn run_cross_impact_walkforward(
    days: &[CrossImpactSlicePanel<'_>],
    cfg: &CrossImpactConfig,
) -> Result<CrossImpactWalkForwardResult, LearnError> {
    cfg.validate()?;
    if days.len() <= cfg.train_days {
        return Err(invalid(format!(
            "run_cross_impact_walkforward requires days.len() ({}) > train_days ({})",
            days.len(),
            cfg.train_days
        )));
    }
    let mut day_fits = Vec::with_capacity(days.len() - cfg.train_days);
    for d in cfg.train_days..days.len() {
        let train_slice = &days[d - cfg.train_days..d];
        let fit = fit_predict_cross_impact_day(train_slice, &days[d], cfg)?;
        day_fits.push(fit);
    }

    let lag_l = cfg.stability_lag_days.unwrap_or(cfg.train_days);
    let mut stab_sum = 0.0;
    let mut stab_cnt = 0usize;
    if day_fits.len() > lag_l {
        for d in 0..(day_fits.len() - lag_l) {
            let ca = &day_fits[d].cross_matrix;
            let cb = &day_fits[d + lag_l].cross_matrix;
            if !ca.is_empty()
                && ca.len() == cb.len()
                && let Some(r) = dispersion_guarded_pearson(ca, cb)
            {
                stab_sum += r;
                stab_cnt += 1;
            }
        }
    }
    let lag_l_stability_corr = (stab_cnt > 0).then(|| stab_sum / (stab_cnt as f64));

    let mut ss_res = 0.0;
    let mut y_vals = Vec::new();
    for fit in &day_fits {
        for (&p, &y) in fit.predictions.iter().zip(&fit.targets) {
            if p.is_finite() && y.is_finite() {
                let err = y - p;
                ss_res += err * err;
                y_vals.push(y);
            }
        }
    }
    let oos_r2 = if y_vals.len() >= 2 {
        let y_bar = y_vals.iter().sum::<f64>() / (y_vals.len() as f64);
        let ss_tot: f64 = y_vals.iter().map(|&y| (y - y_bar) * (y - y_bar)).sum();
        if ss_tot > 1e-24 {
            Some(1.0 - ss_res / ss_tot)
        } else {
            None
        }
    } else {
        None
    };

    Ok(CrossImpactWalkForwardResult {
        day_fits,
        lag_l_stability_corr,
        stability_pairs_used: stab_cnt,
        oos_r2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct OwnedDay {
        session_ranges: Vec<(usize, usize)>,
        features: Vec<f64>,
        targets: Vec<f64>,
        n_bars: usize,
        n_assets: usize,
        n_features: usize,
    }

    impl OwnedDay {
        fn as_view(&self) -> CrossImpactSlicePanel<'_> {
            CrossImpactSlicePanel {
                session_ranges: &self.session_ranges,
                features: &self.features,
                targets: &self.targets,
                n_bars: self.n_bars,
                n_assets: self.n_assets,
                n_features: self.n_features,
            }
        }
    }

    fn make_synthetic_days(n_days: usize, n_bars: usize, n_assets: usize) -> Vec<OwnedDay> {
        let sessions = vec![(0, n_bars / 2), (n_bars / 2, n_bars)];
        let mut days = Vec::with_capacity(n_days);
        // True cross-impact matrix C: asset i responds strongly to own IOFI and weakly to neighbor
        let c_true = [[0.6, 0.25, -0.15], [0.2, 0.55, 0.1], [-0.1, 0.15, 0.65]];
        for d in 0..n_days {
            let mut features = vec![0.0; n_bars * n_assets * n_assets];
            let mut targets = vec![0.0; n_bars * n_assets];
            let mut iofi = vec![0.0; n_bars * n_assets];
            for t in 0..n_bars {
                for a in 0..n_assets {
                    let phase = ((d * 97 + t * 13 + a * 29) % 101) as f64 / 50.0 - 1.0;
                    let wave = ((t as f64) * 0.23 + (a as f64) * 1.1 + (d as f64) * 0.3).sin();
                    iofi[t * n_assets + a] = 0.7 * phase + 0.5 * wave;
                }
            }
            for t in 0..n_bars {
                for i in 0..n_assets {
                    let x_off = (t * n_assets + i) * n_assets;
                    for j in 0..n_assets {
                        features[x_off + j] = iofi[t * n_assets + j];
                    }
                }
            }
            // Generate next-bar returns strictly inside each session so horizon=1 captures signal
            for &(s, e) in &sessions {
                for t in s..e.saturating_sub(1) {
                    for i in 0..n_assets {
                        let mut r = 0.001 * ((i as f64) - 1.0);
                        for j in 0..n_assets {
                            r += c_true[i][j] * iofi[t * n_assets + j];
                        }
                        let noise = 0.01 * (((d * 31 + t * 17 + i * 7) % 19) as f64 / 9.5 - 1.0);
                        targets[(t + 1) * n_assets + i] = r + noise;
                    }
                }
            }
            days.push(OwnedDay {
                session_ranges: sessions.clone(),
                features,
                targets,
                n_bars,
                n_assets,
                n_features: n_assets,
            });
        }
        days
    }

    #[test]
    fn cross_impact_respects_session_boundaries_and_zero_var_guard() {
        let days = make_synthetic_days(4, 24, 3);
        let views: Vec<_> = days.iter().map(OwnedDay::as_view).collect();
        let cfg = CrossImpactConfig {
            penalty: CrossImpactPenalty::Ridge {
                alphas: vec![1e-3, 1e-1, 1.0, 10.0],
            },
            horizon_bars: 2,
            latency_bars: 1,
            val_frac: 0.25,
            train_days: 2,
            stability_lag_days: Some(1),
            self_feature_count: 0,
        };
        let fit = fit_predict_cross_impact_day(&views[0..2], &views[2], &cfg).unwrap();
        // Session 0 = [0, 12), valid t for h=2, latency=1 is [1, 9) => 0, 9, 10, 11 MUST be NaN
        // Session 1 = [12, 24), valid t is [13, 21) => 12, 21, 22, 23 MUST be NaN
        for excluded_t in [0, 9, 10, 11, 12, 21, 22, 23] {
            for a in 0..3 {
                assert!(
                    fit.predictions[excluded_t * 3 + a].is_nan(),
                    "boundary bar {excluded_t} asset {a} must be NaN"
                );
            }
        }
        for valid_t in [1, 5, 8, 13, 17, 20] {
            for a in 0..3 {
                assert!(fit.predictions[valid_t * 3 + a].is_finite());
            }
        }

        // Zero-variance feature column gets exact 0.0 weight
        let mut const_days = make_synthetic_days(3, 24, 3);
        for d in &mut const_days {
            for t in 0..d.n_bars {
                for i in 0..d.n_assets {
                    d.features[(t * d.n_assets + i) * 3 + 2] = 42.0;
                }
            }
        }
        let c_views: Vec<_> = const_days.iter().map(OwnedDay::as_view).collect();
        let c_fit = fit_predict_cross_impact_day(&c_views[0..2], &c_views[2], &cfg).unwrap();
        for i in 0..3 {
            assert_eq!(c_fit.coefficients[i * 3 + 2], 0.0);
        }
    }

    #[test]
    fn cross_impact_walkforward_ridge_and_lasso_recover_high_stability_and_r2() {
        let days = make_synthetic_days(8, 32, 3);
        let views: Vec<_> = days.iter().map(OwnedDay::as_view).collect();

        let ridge_cfg = CrossImpactConfig {
            penalty: CrossImpactPenalty::Ridge {
                alphas: vec![1e-4, 1e-2, 1.0, 10.0],
            },
            horizon_bars: 1,
            latency_bars: 0,
            val_frac: 0.25,
            train_days: 2,
            stability_lag_days: None, // defaults to train_days = 2 (zero overlap)
            self_feature_count: 0,
        };
        let ridge_res = run_cross_impact_walkforward(&views, &ridge_cfg).unwrap();
        assert_eq!(ridge_res.day_fits.len(), 6);
        assert_eq!(ridge_res.stability_pairs_used, 4);
        assert!(
            ridge_res.lag_l_stability_corr.unwrap() > 0.98,
            "expected high lag-L stability, got {:?}",
            ridge_res.lag_l_stability_corr
        );
        assert!(
            ridge_res.oos_r2.unwrap() > 0.95,
            "expected high OOS R^2, got {:?}",
            ridge_res.oos_r2
        );

        let lasso_cfg = CrossImpactConfig {
            penalty: CrossImpactPenalty::Lasso {
                alphas: None,
                n_alphas: 12,
                tol: 1e-8,
                max_iter: 2000,
            },
            horizon_bars: 1,
            latency_bars: 0,
            val_frac: 0.25,
            train_days: 2,
            stability_lag_days: Some(2),
            self_feature_count: 0,
        };
        let lasso_res = run_cross_impact_walkforward(&views, &lasso_cfg).unwrap();
        assert_eq!(lasso_res.day_fits.len(), 6);
        assert!(lasso_res.lag_l_stability_corr.unwrap() > 0.95);
        assert!(lasso_res.oos_r2.unwrap() > 0.90);
    }
}
