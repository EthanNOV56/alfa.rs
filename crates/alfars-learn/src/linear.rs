//! Pure numerical walk-forward regularized linear models (OLS, Ridge, RidgeCV, Lasso,
//! LassoCV, ElasticNet, ElasticNetCV, EqualWeight) delegating 100% of Gram Ridge and
//! ElasticNet/Lasso coordinate descent directly to `so-reg 0.7.0` and `so-optim 0.7.0` (`L2a`).
//!
//! Zero financial domain contracts: operates purely on contiguous slices and boolean `active_mask`.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_linalg::Mat;
use so_optim::{
    CoordinateDescentConfig, GramSufficientStats, solve_elastic_net_gram_cd,
    solve_elastic_net_gram_path,
};

use crate::error::LearnError;

fn invalid(detail: impl Into<String>) -> LearnError {
    LearnError::invalid(detail)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearModelKind {
    Ols,
    Ridge,
    RidgeCv,
    Lasso,
    LassoCv,
    ElasticNet,
    ElasticNetCv,
    EqualWeight,
}

impl LinearModelKind {
    pub fn parse(name: &str) -> Result<Self, LearnError> {
        match name {
            "ols" => Ok(Self::Ols),
            "ridge" => Ok(Self::Ridge),
            "ridge_cv" => Ok(Self::RidgeCv),
            "lasso" => Ok(Self::Lasso),
            "lasso_cv" => Ok(Self::LassoCv),
            "elastic_net" => Ok(Self::ElasticNet),
            "elastic_net_cv" => Ok(Self::ElasticNetCv),
            "equal_weight" => Ok(Self::EqualWeight),
            other => Err(invalid(format!(
                "unknown linear model {other:?}; expected one of \
                 'ols', 'ridge', 'ridge_cv', 'lasso', 'lasso_cv', 'elastic_net', 'elastic_net_cv', 'equal_weight'"
            ))),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ols => "ols",
            Self::Ridge => "ridge",
            Self::RidgeCv => "ridge_cv",
            Self::Lasso => "lasso",
            Self::LassoCv => "lasso_cv",
            Self::ElasticNet => "elastic_net",
            Self::ElasticNetCv => "elastic_net_cv",
            Self::EqualWeight => "equal_weight",
        }
    }

    /// Returns true if this model kind requires no target labels `y` or Gram fitting.
    #[must_use]
    pub const fn is_label_free(self) -> bool {
        matches!(self, Self::EqualWeight)
    }
}

#[derive(Debug, Clone)]
pub struct LinearWfConfig {
    pub model: LinearModelKind,
    pub alpha: Option<f64>,
    pub alphas: Option<Vec<f64>>,
    pub l1_ratio: f64,
    pub cv_folds: usize,
    pub positive: bool,
    pub fit_intercept: bool,
    pub l1_normalize: bool,
    /// Optional prior/fixed feature weights (bypasses target fitting when set; AF-047).
    pub fixed_weights: Option<Vec<f64>>,
    /// Optional per-feature lower weight bound (AF-056).
    pub min_feature_weight: Option<f64>,
    /// Optional per-feature upper weight bound (AF-056).
    pub max_feature_weight: Option<f64>,
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for LinearWfConfig {
    fn default() -> Self {
        Self {
            model: LinearModelKind::LassoCv,
            alpha: None,
            alphas: None,
            l1_ratio: 0.5,
            cv_folds: 5,
            positive: false,
            fit_intercept: false,
            l1_normalize: false,
            fixed_weights: None,
            min_feature_weight: None,
            max_feature_weight: None,
            tol: 1e-7,
            max_iter: 2000,
        }
    }
}

impl LinearWfConfig {
    pub fn validate(&self) -> Result<(), LearnError> {
        if let Some(a) = self.alpha
            && (!a.is_finite() || a < 0.0)
        {
            return Err(invalid(format!("alpha must be finite and >= 0 (got {a})")));
        }
        if let Some(ref grid) = self.alphas {
            if grid.is_empty() {
                return Err(invalid("alphas grid must be non-empty"));
            }
            for &a in grid {
                if !a.is_finite() || a < 0.0 {
                    return Err(invalid(format!(
                        "alphas entries must be finite and >= 0 (got {a})"
                    )));
                }
            }
        }
        if !self.l1_ratio.is_finite() || !(0.0..=1.0).contains(&self.l1_ratio) {
            return Err(invalid(format!(
                "l1_ratio must be finite in [0, 1] (got {})",
                self.l1_ratio
            )));
        }
        if matches!(
            self.model,
            LinearModelKind::LassoCv | LinearModelKind::RidgeCv | LinearModelKind::ElasticNetCv
        ) && self.cv_folds < 2
        {
            return Err(invalid(format!(
                "cv_folds must be >= 2 for CV models (got {})",
                self.cv_folds
            )));
        }
        if let Some(ref fw) = self.fixed_weights {
            if fw.is_empty() {
                return Err(invalid("fixed_weights must be non-empty"));
            }
            for (idx, &v) in fw.iter().enumerate() {
                if !v.is_finite() {
                    return Err(invalid(format!(
                        "fixed_weights[{idx}] must be finite (got {v})"
                    )));
                }
            }
        }
        if let Some(min_w) = self.min_feature_weight
            && !min_w.is_finite()
        {
            return Err(invalid(format!(
                "min_feature_weight must be finite (got {min_w})"
            )));
        }
        if let Some(max_w) = self.max_feature_weight
            && !max_w.is_finite()
        {
            return Err(invalid(format!(
                "max_feature_weight must be finite (got {max_w})"
            )));
        }
        if let (Some(min_w), Some(max_w)) = (self.min_feature_weight, self.max_feature_weight)
            && min_w > max_w + 1e-12
        {
            return Err(invalid(format!(
                "min_feature_weight ({min_w}) must be <= max_feature_weight ({max_w})"
            )));
        }
        if self.positive {
            let eff_min_w = self.min_feature_weight.unwrap_or(0.0).max(0.0);
            if let Some(max_w) = self.max_feature_weight
                && eff_min_w > max_w + 1e-12
            {
                return Err(invalid(format!(
                    "effective min_feature_weight ({eff_min_w}) with positive=true must be <= max_feature_weight ({max_w})"
                )));
            }
        }
        if self.l1_normalize {
            if let Some(min_w) = self.min_feature_weight
                && min_w < 0.0
            {
                return Err(invalid(format!(
                    "min_feature_weight must be >= 0 when l1_normalize=true (got {min_w})"
                )));
            }
            if let Some(max_w) = self.max_feature_weight
                && max_w <= 0.0
            {
                return Err(invalid(format!(
                    "max_feature_weight must be > 0 when l1_normalize=true (got {max_w})"
                )));
            }
            let eff_min_w = self.min_feature_weight.unwrap_or(0.0).max(0.0);
            if eff_min_w > 1.0 + 1e-12 {
                return Err(invalid(format!(
                    "min_feature_weight ({eff_min_w}) exceeds 1.0 with l1_normalize=true"
                )));
            }
        }
        if let Some(ref fw) = self.fixed_weights {
            self.validate_for_features(fw.len())?;
        }
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(invalid("tol must be finite and positive"));
        }
        if self.max_iter == 0 {
            return Err(invalid("max_iter must be positive"));
        }
        Ok(())
    }

    /// Validate feature-count-dependent constraints (`fixed_weights` length and bounded-simplex feasibility).
    pub fn validate_for_features(&self, p: usize) -> Result<(), LearnError> {
        if p == 0 {
            return Err(invalid("linear model requires at least 1 feature"));
        }
        if let Some(ref fw) = self.fixed_weights
            && fw.len() != p
        {
            return Err(invalid(format!(
                "fixed_weights length ({}) must match feature count ({p})",
                fw.len()
            )));
        }
        if self.l1_normalize {
            let pf = p as f64;
            let eff_min_w = self.min_feature_weight.unwrap_or(0.0).max(0.0);
            if pf * eff_min_w > 1.0 + 1e-12 {
                return Err(invalid(format!(
                    "infeasible bounded simplex: p * min_feature_weight = {p} * {eff_min_w} = {} > 1.0",
                    pf * eff_min_w
                )));
            }
            if let Some(max_w) = self.max_feature_weight
                && pf * max_w < 1.0 - 1e-12
            {
                return Err(invalid(format!(
                    "infeasible bounded simplex: p * max_feature_weight = {p} * {max_w} = {} < 1.0",
                    pf * max_w
                )));
            }
        }
        Ok(())
    }
}

/// Exact per-date sufficient statistics `(n, sum_x, sum_y, sum_yy, X^T X, X^T y)`.
#[derive(Debug, Clone)]
pub struct GramStats {
    p: usize,
    n: usize,
    sx: Vec<f64>,
    sy: f64,
    syy: f64,
    xtx: Vec<f64>,
    xty: Vec<f64>,
}

impl GramStats {
    #[must_use]
    pub fn zeros(p: usize) -> Self {
        Self {
            p,
            n: 0,
            sx: vec![0.0; p],
            sy: 0.0,
            syy: 0.0,
            xtx: vec![0.0; p * p],
            xty: vec![0.0; p],
        }
    }

    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    fn add_row(&mut self, x: &[f64], y: f64) {
        let p = self.p;
        debug_assert_eq!(x.len(), p);
        self.n += 1;
        self.sy += y;
        self.syy += y * y;
        for i in 0..p {
            let xi = x[i];
            self.sx[i] += xi;
            self.xty[i] += xi * y;
            let row_off = i * p;
            for j in i..p {
                self.xtx[row_off + j] += xi * x[j];
            }
        }
    }

    fn symmetrize(&mut self) {
        let p = self.p;
        for i in 0..p {
            for j in (i + 1)..p {
                self.xtx[j * p + i] = self.xtx[i * p + j];
            }
        }
    }

    fn add_assign(&mut self, other: &Self) {
        self.n += other.n;
        self.sy += other.sy;
        self.syy += other.syy;
        for (a, &b) in self.sx.iter_mut().zip(&other.sx) {
            *a += b;
        }
        for (a, &b) in self.xtx.iter_mut().zip(&other.xtx) {
            *a += b;
        }
        for (a, &b) in self.xty.iter_mut().zip(&other.xty) {
            *a += b;
        }
    }

    fn diff(end: &Self, start: &Self) -> Self {
        let p = end.p;
        let mut sx = vec![0.0; p];
        let mut xtx = vec![0.0; p * p];
        let mut xty = vec![0.0; p];
        for i in 0..p {
            sx[i] = end.sx[i] - start.sx[i];
            xty[i] = end.xty[i] - start.xty[i];
        }
        for k in 0..(p * p) {
            xtx[k] = end.xtx[k] - start.xtx[k];
        }
        Self {
            p,
            n: end.n.saturating_sub(start.n),
            sx,
            sy: end.sy - start.sy,
            syy: end.syy - start.syy,
            xtx,
            xty,
        }
    }

    fn to_so_gram_buffers(
        &self,
        fit_intercept: bool,
    ) -> (Mat<f64>, Vec<f64>, Option<Vec<f64>>, Option<f64>) {
        let p = self.p;
        if fit_intercept {
            let nf = self.n as f64;
            let mx: Vec<f64> = self.sx.iter().map(|&s| s / nf).collect();
            let my = self.sy / nf;
            let mut g = Mat::<f64>::zeros(p, p);
            let mut zero_col = vec![false; p];
            for i in 0..p {
                let diag = self.xtx[i * p + i] - self.sx[i] * mx[i];
                if diag <= 0.0 {
                    zero_col[i] = true;
                } else {
                    g[(i, i)] = diag;
                }
            }
            for i in 0..p {
                if zero_col[i] {
                    continue;
                }
                for j in (i + 1)..p {
                    if zero_col[j] {
                        continue;
                    }
                    let raw = 0.5 * (self.xtx[i * p + j] + self.xtx[j * p + i]);
                    let val = raw - self.sx[i] * mx[j];
                    g[(i, j)] = val;
                    g[(j, i)] = val;
                }
            }
            let c: Vec<f64> = (0..p)
                .map(|i| {
                    if zero_col[i] {
                        0.0
                    } else {
                        self.xty[i] - self.sx[i] * my
                    }
                })
                .collect();
            (g, c, Some(mx), Some(my))
        } else {
            let mut g = Mat::<f64>::zeros(p, p);
            let mut zero_col = vec![false; p];
            for i in 0..p {
                let diag = self.xtx[i * p + i];
                if diag <= 0.0 {
                    zero_col[i] = true;
                } else {
                    g[(i, i)] = diag;
                }
            }
            for i in 0..p {
                if zero_col[i] {
                    continue;
                }
                for j in (i + 1)..p {
                    if zero_col[j] {
                        continue;
                    }
                    let avg = 0.5 * (self.xtx[i * p + j] + self.xtx[j * p + i]);
                    g[(i, j)] = avg;
                    g[(j, i)] = avg;
                }
            }
            let c: Vec<f64> = (0..p)
                .map(|i| if zero_col[i] { 0.0 } else { self.xty[i] })
                .collect();
            (g, c, None, None)
        }
    }

    fn centered_xty(&self) -> Vec<f64> {
        let my = self.sy / (self.n as f64);
        self.xty
            .iter()
            .zip(&self.sx)
            .map(|(&xy, &sx)| xy - sx * my)
            .collect()
    }

    fn mse(&self, w: &[f64], intercept: f64) -> f64 {
        if self.n == 0 {
            return f64::INFINITY;
        }
        let p = self.p;
        let mut w_g_w = 0.0;
        let mut w_b = 0.0;
        let mut w_sx = 0.0;
        for i in 0..p {
            let wi = w[i];
            if wi == 0.0 {
                continue;
            }
            w_b += wi * self.xty[i];
            w_sx += wi * self.sx[i];
            let row = i * p;
            let mut dot = 0.0;
            for j in 0..p {
                dot += self.xtx[row + j] * w[j];
            }
            w_g_w += wi * dot;
        }
        let nf = self.n as f64;
        let sse = self.syy + nf * intercept * intercept - 2.0 * intercept * self.sy
            + w_g_w
            + 2.0 * intercept * w_sx
            - 2.0 * w_b;
        (sse / nf).max(0.0)
    }
}

/// Prefix sums of per-date `GramStats` over `0..=T` for O(p^2) range queries.
pub struct PrefixGrams {
    prefix: Vec<GramStats>,
}

impl PrefixGrams {
    #[must_use]
    pub fn build(per_date: Vec<GramStats>, p: usize) -> Self {
        let mut prefix = Vec::with_capacity(per_date.len() + 1);
        let mut acc = GramStats::zeros(p);
        prefix.push(acc.clone());
        for mut day in per_date {
            day.symmetrize();
            acc.add_assign(&day);
            prefix.push(acc.clone());
        }
        Self { prefix }
    }

    fn range(&self, start: usize, end_incl: usize) -> GramStats {
        debug_assert!(start <= end_incl && end_incl + 1 < self.prefix.len());
        GramStats::diff(&self.prefix[end_incl + 1], &self.prefix[start])
    }

    fn num_features(&self) -> usize {
        self.prefix.first().map_or(0, |g| g.p)
    }
}

/// Purged date-grouped TimeSeriesSplit folds strictly enforcing
/// `tr_end + purge_gap < va_start`.
pub(crate) fn purged_date_tscv_splits(
    train_start: usize,
    train_end_incl: usize,
    cv_folds: usize,
    purge_gap: usize,
) -> Vec<(usize, usize, usize, usize)> {
    if train_start > train_end_incl || cv_folds < 2 {
        return Vec::new();
    }
    let m = train_end_incl - train_start + 1;
    let test_size = m / (cv_folds + 1);
    if test_size == 0 {
        return Vec::new();
    }
    let mut folds = Vec::with_capacity(cv_folds);
    for k in 0..cv_folds {
        let va_start = train_start + (m - (cv_folds - k) * test_size);
        let va_end = va_start + test_size - 1;
        let Some(tr_end) = va_start.checked_sub(1 + purge_gap) else {
            continue;
        };
        if tr_end >= train_start && tr_end + purge_gap < va_start {
            folds.push((train_start, tr_end, va_start, va_end));
        }
    }
    folds
}

fn solve_ridge_gram(
    gram: &GramStats,
    alpha: f64,
    fit_intercept: bool,
    positive: bool,
) -> Result<(Vec<f64>, f64), LearnError> {
    if gram.n == 0 {
        return Err(invalid("linear model has no measured training rows"));
    }
    let (g_mat, c_vec, mx_opt, my_opt) = gram.to_so_gram_buffers(fit_intercept);
    let so_gram = GramSufficientStats {
        xtx: g_mat.as_ref(),
        xty: &c_vec,
        n: gram.n,
        x_mean: mx_opt.as_deref(),
        y_mean: my_opt,
    };
    match so_reg::solve_ridge_gram(&so_gram, alpha, positive) {
        Ok(fit) => {
            let w: Vec<f64> = fit
                .coefficients
                .into_iter()
                .map(|v| if v.is_finite() { v } else { 0.0 })
                .collect();
            let intercept = if fit.intercept.is_finite() {
                fit.intercept
            } else {
                0.0
            };
            Ok((w, intercept))
        }
        Err(_) if positive => {
            let mut w = vec![0.0; gram.p];
            let nf = gram.n as f64;
            solve_cd_gram(
                gram,
                0.0,
                alpha / nf,
                fit_intercept,
                true,
                &mut w,
                1e-8,
                5000,
            )
        }
        Err(err) => Err(LearnError::Model {
            detail: format!("ridge gram solve failed: {err}"),
        }),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Gram-matrix coordinate descent takes explicit L1/L2 penalties, intercept/positivity flags, warm-start buffer, and convergence limits"
)]
fn solve_cd_gram(
    gram: &GramStats,
    l1: f64,
    l2: f64,
    fit_intercept: bool,
    positive: bool,
    w: &mut [f64],
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, f64), LearnError> {
    if gram.n == 0 {
        return Err(invalid("linear model has no measured training rows"));
    }
    debug_assert_eq!(w.len(), gram.p);
    let (g_mat, c_vec, mx_opt, my_opt) = gram.to_so_gram_buffers(fit_intercept);
    let so_gram = GramSufficientStats {
        xtx: g_mat.as_ref(),
        xty: &c_vec,
        n: gram.n,
        x_mean: mx_opt.as_deref(),
        y_mean: my_opt,
    };
    let lambda = l1 + l2;
    let alpha = if lambda > 0.0 {
        (l1 / lambda).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cd_cfg = CoordinateDescentConfig {
        alpha,
        fit_intercept,
        non_negative: positive,
        max_iter,
        tol,
        penalty_factors: None,
    };
    let res = solve_elastic_net_gram_cd(&so_gram, lambda, Some(w), &cd_cfg).map_err(|err| {
        LearnError::Model {
            detail: format!("elastic net gram CD solve failed: {err}"),
        }
    })?;
    w.copy_from_slice(&res.coef);
    Ok((res.coef, res.intercept))
}

#[derive(Debug, Clone)]
pub struct LinearWindowFit {
    pub alpha: f64,
    pub intercept: f64,
    pub coefficients: Vec<f64>,
    pub n_nonzero: usize,
    pub training_samples: usize,
}

fn default_lasso_alphas(gram: &GramStats, l1_ratio: f64, fit_intercept: bool) -> Vec<f64> {
    let inv_n = 1.0 / (gram.n.max(1) as f64);
    let c = if fit_intercept {
        gram.centered_xty()
    } else {
        gram.xty.clone()
    };
    let max_corr = c.iter().map(|&v| (v * inv_n).abs()).fold(0.0_f64, f64::max);
    let alpha_max = (max_corr / l1_ratio.max(1e-6)).max(1e-6);
    let eps = 1e-3;
    let n_alphas = 20usize;
    let log_hi = alpha_max.ln();
    let log_lo = (alpha_max * eps).ln();
    (0..n_alphas)
        .map(|i| {
            let frac = (i as f64) / ((n_alphas - 1) as f64);
            (log_hi + frac * (log_lo - log_hi)).exp()
        })
        .collect()
}

fn default_ridge_alphas() -> Vec<f64> {
    let n_alphas = 20usize;
    let log_lo = 1e-2_f64.ln();
    let log_hi = 1e4_f64.ln();
    (0..n_alphas)
        .map(|i| {
            let frac = (i as f64) / ((n_alphas - 1) as f64);
            (log_lo + frac * (log_hi - log_lo)).exp()
        })
        .collect()
}

/// Exact Euclidean projection onto the bounded simplex
/// `{v : lo <= v_j <= hi, sum_j v_j = 1}` via 1D monotone bisection on the
/// dual multiplier `tau` to `1e-13` precision (60 iterations).
pub(crate) fn project_bounded_simplex(w: &[f64], lo: f64, hi: f64) -> Vec<f64> {
    let p = w.len();
    if p == 0 {
        return Vec::new();
    }
    let pf = p as f64;
    let lo_eff = lo;
    let hi_eff = hi.min(1.0 - ((p - 1) as f64) * lo_eff).max(lo_eff);

    if pf * lo_eff >= 1.0 - 1e-12 {
        return vec![lo_eff; p];
    }
    if pf * hi_eff <= 1.0 + 1e-12 {
        return vec![hi_eff; p];
    }

    let mut w_min = f64::INFINITY;
    let mut w_max = f64::NEG_INFINITY;
    for &v in w {
        if v < w_min {
            w_min = v;
        }
        if v > w_max {
            w_max = v;
        }
    }

    let mut tau_lo = w_min - hi_eff - 1.0;
    let mut tau_hi = w_max - lo_eff + 1.0;
    let mut tau = 0.5 * (tau_lo + tau_hi);

    for _ in 0..60 {
        let mid = 0.5 * (tau_lo + tau_hi);
        let s: f64 = w.iter().map(|&v| (v - mid).clamp(lo_eff, hi_eff)).sum();
        let err = s - 1.0;
        tau = mid;
        if err.abs() <= 1e-13 {
            break;
        }
        if err > 0.0 {
            tau_lo = mid;
        } else {
            tau_hi = mid;
        }
    }

    w.iter().map(|&v| (v - tau).clamp(lo_eff, hi_eff)).collect()
}

fn apply_weight_postprocessing(weights: &mut Vec<f64>, intercept: &mut f64, cfg: &LinearWfConfig) {
    let p = weights.len();
    if p == 0 {
        return;
    }
    let has_bounds = cfg.min_feature_weight.is_some() || cfg.max_feature_weight.is_some();

    if cfg.l1_normalize && has_bounds {
        let hi = cfg.max_feature_weight.unwrap_or(f64::INFINITY);
        if cfg.positive || cfg.min_feature_weight.is_some_and(|m| m >= 0.0) {
            let lo = cfg.min_feature_weight.unwrap_or(0.0).max(0.0);
            let l1_sum: f64 = weights.iter().map(|v| v.abs()).sum();
            let base: Vec<f64> = if l1_sum > 1e-12 {
                *intercept /= l1_sum;
                weights.iter().map(|&v| v / l1_sum).collect()
            } else {
                vec![1.0 / (p as f64); p]
            };
            *weights = project_bounded_simplex(&base, lo, hi);
        } else {
            let lo = cfg.min_feature_weight.unwrap_or(0.0).max(0.0);
            let signs: Vec<f64> = weights
                .iter()
                .map(|&v| if v < 0.0 { -1.0 } else { 1.0 })
                .collect();
            let l1_sum: f64 = weights.iter().map(|v| v.abs()).sum();
            let mags: Vec<f64> = if l1_sum > 1e-12 {
                *intercept /= l1_sum;
                weights.iter().map(|&v| v.abs() / l1_sum).collect()
            } else {
                vec![1.0 / (p as f64); p]
            };
            let proj = project_bounded_simplex(&mags, lo, hi);
            for j in 0..p {
                weights[j] = signs[j] * proj[j];
            }
        }
    } else if cfg.l1_normalize {
        let l1_sum: f64 = weights.iter().map(|v| v.abs()).sum();
        if l1_sum > 1e-12 {
            for v in weights.iter_mut() {
                *v /= l1_sum;
            }
            *intercept /= l1_sum;
        }
    } else if has_bounds {
        let lo = if cfg.positive {
            cfg.min_feature_weight.unwrap_or(0.0).max(0.0)
        } else {
            cfg.min_feature_weight.unwrap_or(f64::NEG_INFINITY)
        };
        let hi = cfg.max_feature_weight.unwrap_or(f64::INFINITY);
        for v in weights.iter_mut() {
            *v = v.clamp(lo, hi);
        }
    }
}

/// Fit one walk-forward linear window using precomputed per-date prefix Grams.
pub fn fit_linear_window(
    prefix: &PrefixGrams,
    train_start: usize,
    train_end_incl: usize,
    purge_gap: usize,
    cfg: &LinearWfConfig,
) -> Result<LinearWindowFit, LearnError> {
    cfg.validate()?;
    let p = prefix.num_features();
    cfg.validate_for_features(p)?;

    if cfg.model.is_label_free() || cfg.fixed_weights.is_some() {
        let mut weights = match cfg.fixed_weights {
            Some(ref fw) => fw.clone(),
            None => vec![1.0 / (p as f64); p],
        };
        let mut intercept = 0.0;
        apply_weight_postprocessing(&mut weights, &mut intercept, cfg);
        intercept = 0.0;
        let n_nonzero = weights.iter().filter(|&&v| v.abs() > 1e-12).count();
        let training_samples =
            if train_start <= train_end_incl && train_end_incl + 1 < prefix.prefix.len() {
                prefix.range(train_start, train_end_incl).n
            } else {
                0
            };
        return Ok(LinearWindowFit {
            alpha: 0.0,
            intercept,
            coefficients: weights,
            n_nonzero,
            training_samples,
        });
    }

    let full = prefix.range(train_start, train_end_incl);
    if full.n == 0 {
        return Err(invalid("linear model window has no measured training rows"));
    }

    let (chosen_alpha, mut weights, mut intercept) = match cfg.model {
        LinearModelKind::EqualWeight => {
            return Err(LearnError::Internal {
                detail: "equal_weight linear model must be handled as label-free".into(),
            });
        }
        LinearModelKind::Ols => {
            let (w, b) = solve_ridge_gram(&full, 0.0, cfg.fit_intercept, cfg.positive)?;
            (0.0, w, b)
        }
        LinearModelKind::Ridge => {
            let alpha = cfg.alpha.unwrap_or(1.0);
            let (w, b) = solve_ridge_gram(&full, alpha, cfg.fit_intercept, cfg.positive)?;
            (alpha, w, b)
        }
        LinearModelKind::RidgeCv => {
            let mut grid = cfg.alphas.clone().unwrap_or_else(default_ridge_alphas);
            grid.sort_by(f64::total_cmp);
            let folds =
                purged_date_tscv_splits(train_start, train_end_incl, cfg.cv_folds, purge_gap);
            let valid_folds: Vec<(GramStats, GramStats)> = folds
                .into_iter()
                .filter_map(|(ts, te, vs, ve)| {
                    let tr = prefix.range(ts, te);
                    let va = prefix.range(vs, ve);
                    (tr.n > 0 && va.n > 0).then_some((tr, va))
                })
                .collect();
            let best_alpha = if valid_folds.is_empty() {
                grid[grid.len() / 2]
            } else {
                let mut mse_sum = vec![0.0; grid.len()];
                let mut mse_cnt = vec![0usize; grid.len()];
                for (tr, va) in &valid_folds {
                    let (g_mat, c_vec, mx_opt, my_opt) = tr.to_so_gram_buffers(cfg.fit_intercept);
                    let so_gram = GramSufficientStats {
                        xtx: g_mat.as_ref(),
                        xty: &c_vec,
                        n: tr.n,
                        x_mean: mx_opt.as_deref(),
                        y_mean: my_opt,
                    };
                    if let Ok(path) = so_reg::solve_ridge_gram_path(&so_gram, &grid, cfg.positive) {
                        for (idx, fit) in path.iter().enumerate() {
                            let mse = va.mse(&fit.coefficients, fit.intercept);
                            if mse.is_finite() {
                                mse_sum[idx] += mse;
                                mse_cnt[idx] += 1;
                            }
                        }
                    } else {
                        for (idx, &alpha) in grid.iter().enumerate() {
                            if let Ok((w, b)) =
                                solve_ridge_gram(tr, alpha, cfg.fit_intercept, cfg.positive)
                            {
                                let mse = va.mse(&w, b);
                                if mse.is_finite() {
                                    mse_sum[idx] += mse;
                                    mse_cnt[idx] += 1;
                                }
                            }
                        }
                    }
                }
                let mut best_a = grid[0];
                let mut best_mse = f64::INFINITY;
                for (idx, &alpha) in grid.iter().enumerate() {
                    if mse_cnt[idx] > 0 {
                        let mean_mse = mse_sum[idx] / (mse_cnt[idx] as f64);
                        if mean_mse < best_mse {
                            best_mse = mean_mse;
                            best_a = alpha;
                        }
                    }
                }
                best_a
            };
            let (w, b) = solve_ridge_gram(&full, best_alpha, cfg.fit_intercept, cfg.positive)?;
            (best_alpha, w, b)
        }
        LinearModelKind::Lasso | LinearModelKind::ElasticNet => {
            let alpha = cfg.alpha.unwrap_or(0.01);
            let l1_ratio = if cfg.model == LinearModelKind::Lasso {
                1.0
            } else {
                cfg.l1_ratio
            };
            let mut w = vec![0.0; p];
            let (w, b) = solve_cd_gram(
                &full,
                alpha * l1_ratio,
                alpha * (1.0 - l1_ratio),
                cfg.fit_intercept,
                cfg.positive,
                &mut w,
                cfg.tol,
                cfg.max_iter,
            )?;
            (alpha, w, b)
        }
        LinearModelKind::LassoCv | LinearModelKind::ElasticNetCv => {
            let l1_ratio = if cfg.model == LinearModelKind::LassoCv {
                1.0
            } else {
                cfg.l1_ratio
            };
            let mut grid = cfg
                .alphas
                .clone()
                .unwrap_or_else(|| default_lasso_alphas(&full, l1_ratio, cfg.fit_intercept));
            grid.sort_by(|a, b| b.total_cmp(a));
            let folds =
                purged_date_tscv_splits(train_start, train_end_incl, cfg.cv_folds, purge_gap);
            let valid_folds: Vec<(GramStats, GramStats)> = folds
                .into_iter()
                .filter_map(|(ts, te, vs, ve)| {
                    let tr = prefix.range(ts, te);
                    let va = prefix.range(vs, ve);
                    (tr.n > 0 && va.n > 0).then_some((tr, va))
                })
                .collect();
            let best_alpha = if valid_folds.is_empty() {
                grid[grid.len() / 2]
            } else {
                let mut mse_sum = vec![0.0; grid.len()];
                let mut mse_cnt = vec![0usize; grid.len()];
                let cd_cfg = CoordinateDescentConfig {
                    alpha: l1_ratio,
                    fit_intercept: cfg.fit_intercept,
                    non_negative: cfg.positive,
                    max_iter: cfg.max_iter,
                    tol: cfg.tol,
                    penalty_factors: None,
                };
                for (tr, va) in &valid_folds {
                    let (g_mat, c_vec, mx_opt, my_opt) = tr.to_so_gram_buffers(cfg.fit_intercept);
                    let so_gram = GramSufficientStats {
                        xtx: g_mat.as_ref(),
                        xty: &c_vec,
                        n: tr.n,
                        x_mean: mx_opt.as_deref(),
                        y_mean: my_opt,
                    };
                    if let Ok(path) = solve_elastic_net_gram_path(&so_gram, &grid, &cd_cfg) {
                        for (idx, res) in path.iter().enumerate() {
                            let mse = va.mse(&res.coef, res.intercept);
                            if mse.is_finite() {
                                mse_sum[idx] += mse;
                                mse_cnt[idx] += 1;
                            }
                        }
                    }
                }
                let mut best_a = grid[0];
                let mut best_mse = f64::INFINITY;
                for (idx, &alpha) in grid.iter().enumerate() {
                    if mse_cnt[idx] > 0 {
                        let mean_mse = mse_sum[idx] / (mse_cnt[idx] as f64);
                        if mean_mse < best_mse {
                            best_mse = mean_mse;
                            best_a = alpha;
                        }
                    }
                }
                best_a
            };
            let mut w = vec![0.0; p];
            let (w, b) = solve_cd_gram(
                &full,
                best_alpha * l1_ratio,
                best_alpha * (1.0 - l1_ratio),
                cfg.fit_intercept,
                cfg.positive,
                &mut w,
                cfg.tol,
                cfg.max_iter,
            )?;
            (best_alpha, w, b)
        }
    };

    apply_weight_postprocessing(&mut weights, &mut intercept, cfg);

    let n_nonzero = weights.iter().filter(|&&v| v.abs() > 1e-12).count();
    Ok(LinearWindowFit {
        alpha: chosen_alpha,
        intercept,
        coefficients: weights,
        n_nonzero,
        training_samples: full.n,
    })
}

/// Build daily [`GramStats`] over `0..n_dates` in parallel via `rayon`, honoring any
/// caller-installed `rayon::ThreadPool::install(...)` budget.
///
/// Accumulates only cells `(t, a)` where `active_mask[cell]` is `true`,
/// `label_plane[cell].is_finite()`, and every packed feature entry
/// `feature_matrix[cell * n_features + k]` is finite.
pub fn accumulate_per_date_grams(
    feature_matrix: &[f64],
    active_mask: &[bool],
    label_plane: &[f64],
    n_dates: usize,
    n_assets: usize,
    n_features: usize,
) -> Result<Vec<GramStats>, LearnError> {
    if n_features == 0 {
        return Err(invalid(
            "accumulate_per_date_grams requires at least 1 feature",
        ));
    }
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| invalid("accumulate_per_date_grams dimensions overflow"))?;
    let x_len = cells
        .checked_mul(n_features)
        .ok_or_else(|| invalid("accumulate_per_date_grams feature matrix overflow"))?;
    if feature_matrix.len() != x_len {
        return Err(invalid(format!(
            "accumulate_per_date_grams feature_matrix length {} != expected {x_len}",
            feature_matrix.len()
        )));
    }
    if active_mask.len() != cells {
        return Err(invalid(format!(
            "accumulate_per_date_grams active_mask length {} != expected {cells}",
            active_mask.len()
        )));
    }
    if label_plane.len() != cells {
        return Err(invalid(format!(
            "accumulate_per_date_grams label_plane length {} != expected {cells}",
            label_plane.len()
        )));
    }

    let per_date: Vec<GramStats> = (0..n_dates)
        .into_par_iter()
        .map(|d| {
            let mut g = GramStats::zeros(n_features);
            let base = d * n_assets;
            for a in 0..n_assets {
                let cell = base + a;
                if !active_mask[cell] {
                    continue;
                }
                let y = label_plane[cell];
                if !y.is_finite() {
                    continue;
                }
                let row = &feature_matrix[cell * n_features..(cell + 1) * n_features];
                if row.iter().all(|v| v.is_finite()) {
                    g.add_row(row, y);
                }
            }
            g
        })
        .collect();
    Ok(per_date)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn purged_tscv_enforces_strict_gap() {
        let folds = purged_date_tscv_splits(0, 99, 5, 5);
        assert_eq!(folds.len(), 5);
        for (ts, te, vs, ve) in folds {
            assert_eq!(ts, 0);
            assert!(te + 5 < vs);
            assert!(vs <= ve && ve <= 99);
        }
    }

    #[test]
    fn ridge_and_lasso_gram_match_closed_form() {
        let mut g = GramStats::zeros(2);
        let xs = [
            [1.0, 1.0],
            [-1.0, 1.0],
            [1.0, -1.0],
            [-1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
            [1.0, -1.0],
            [-1.0, -1.0],
        ];
        for x in xs {
            let y = 2.0 * x[0] - 0.5 * x[1] + 0.3;
            g.add_row(&x, y);
        }
        g.symmetrize();

        let (w_r, b_r) = solve_ridge_gram(&g, 2.0, true, false).unwrap();
        assert!((w_r[0] - 1.6).abs() < 1e-12);
        assert!((w_r[1] + 0.4).abs() < 1e-12);
        assert!((b_r - 0.3).abs() < 1e-12);

        let mut w_init = vec![0.0; 2];
        let (w_l, b_l) =
            solve_cd_gram(&g, 0.6, 0.0, true, false, &mut w_init, 1e-12, 1000).unwrap();
        assert!((w_l[0] - 1.4).abs() < 1e-10);
        assert!(w_l[1].abs() < 1e-10);
        assert!((b_l - 0.3).abs() < 1e-10);
    }

    #[test]
    fn accumulate_grams_with_bool_mask_and_ridge_cv() {
        let n_dates = 12usize;
        let n_assets = 4usize;
        let p = 2usize;
        let mut x = Vec::with_capacity(n_dates * n_assets * p);
        let mut mask = vec![true; n_dates * n_assets];
        let mut y = Vec::with_capacity(n_dates * n_assets);
        for d in 0..n_dates {
            for a in 0..n_assets {
                let f0 = (a as f64) - 1.5 + 0.05 * (d as f64);
                let f1 = if a % 2 == 0 { 1.0 } else { -1.0 };
                x.extend_from_slice(&[f0, f1]);
                y.push(1.5 * f0 - 0.4 * f1 + 0.1);
            }
        }
        mask[0] = false;
        let grams = accumulate_per_date_grams(&x, &mask, &y, n_dates, n_assets, p).unwrap();
        assert_eq!(grams[0].n(), 3);
        assert_eq!(grams[1].n(), 4);
        let prefix = PrefixGrams::build(grams, p);
        let cfg = LinearWfConfig {
            model: LinearModelKind::RidgeCv,
            fit_intercept: true,
            cv_folds: 3,
            ..Default::default()
        };
        let fit = fit_linear_window(&prefix, 0, n_dates - 1, 1, &cfg).unwrap();
        assert!((fit.coefficients[0] - 1.5).abs() < 0.05);
        assert!((fit.coefficients[1] + 0.4).abs() < 0.05);
        assert!((fit.intercept - 0.1).abs() < 0.05);
    }

    #[test]
    fn bounded_simplex_projection_satisfies_kkt() {
        let w = [0.90, 0.25, 0.05, -0.10, 0.02];
        let v = project_bounded_simplex(&w, 0.05, 0.35);
        assert!((v.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for &vj in &v {
            assert!((0.05 - 1e-12..=0.35 + 1e-12).contains(&vj));
        }
    }
}
