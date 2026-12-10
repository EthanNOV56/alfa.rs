//! Native walk-forward regularized linear models (OLS, Ridge, RidgeCV, Lasso,
//! LassoCV, ElasticNet, ElasticNetCV) with exact Gram-matrix coordinate descent
//! and strictly purged date-grouped TimeSeriesSplit CV (AF-017 / AF-019).

use alfars_contracts::market::missing::MissingReason;
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::StratError;
use crate::preprocess::{
    FeatureTransformKind, ImputePolicy, transform_and_impute_cs_row, transform_cs_row_in_place,
};

fn invalid(detail: impl Into<String>) -> StratError {
    StratError::InvalidRequest {
        detail: detail.into(),
    }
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
    pub fn parse(name: &str) -> Result<Self, StratError> {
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

    pub fn as_str(self) -> &'static str {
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
    pub fn is_label_free(&self) -> bool {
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
    pub fn validate(&self) -> Result<(), StratError> {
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
    pub fn validate_for_features(&self, p: usize) -> Result<(), StratError> {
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

    /// Exact difference `end - start` for prefix-sum range queries in O(p^2).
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

    /// Centered unnormalized `(X_c^T X_c, X_c^T y_c)` and means `(mx, my)`.
    fn centered_unnormalized(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
        let p = self.p;
        let nf = self.n as f64;
        let mx: Vec<f64> = self.sx.iter().map(|&s| s / nf).collect();
        let my = self.sy / nf;
        let mut g = vec![0.0; p * p];
        let mut c = vec![0.0; p];
        for i in 0..p {
            c[i] = self.xty[i] - self.sx[i] * my;
            for j in 0..p {
                let val = self.xtx[i * p + j] - self.sx[i] * mx[j];
                g[i * p + j] = if i == j { val.max(0.0) } else { val };
            }
        }
        (g, c, mx, my)
    }

    /// Validation mean squared error `(1/n) * sum_i (y_i - (x_i . w + intercept))^2` in O(p^2).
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

    /// Inclusive date range `[start, end_incl]`.
    fn range(&self, start: usize, end_incl: usize) -> GramStats {
        debug_assert!(start <= end_incl && end_incl + 1 < self.prefix.len());
        GramStats::diff(&self.prefix[end_incl + 1], &self.prefix[start])
    }

    /// Number of features `p` represented by this prefix Gram table.
    fn num_features(&self) -> usize {
        self.prefix.first().map_or(0, |g| g.p)
    }
}

/// Purged date-grouped TimeSeriesSplit folds strictly enforcing
/// `tr_end + purge_gap < va_start` (zero cross-instrument date leakage and
/// zero label-horizon overlap across train/val folds).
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

#[inline]
fn soft_threshold(z: f64, lambda: f64, positive: bool) -> f64 {
    if positive {
        (z - lambda).max(0.0)
    } else if z > lambda {
        z - lambda
    } else if z < -lambda {
        z + lambda
    } else {
        0.0
    }
}

/// Closed-form Ridge / OLS solver matching `sklearn.linear_model.Ridge(alpha=alpha)`.
///
/// Objective: `||y - X w - b||_2^2 + alpha * ||w||_2^2` (unnormalized `alpha`,
/// matching `sklearn.linear_model.Ridge`).
pub(crate) fn solve_ridge_gram(
    gram: &GramStats,
    alpha: f64,
    fit_intercept: bool,
    positive: bool,
) -> Result<(Vec<f64>, f64), StratError> {
    let p = gram.p;
    if gram.n == 0 {
        return Err(invalid("linear model has no measured training rows"));
    }
    if positive {
        let mut w = vec![0.0; p];
        let nf = gram.n as f64;
        return solve_cd_gram(
            gram,
            0.0,
            alpha / nf,
            fit_intercept,
            true,
            &mut w,
            1e-8,
            5000,
        );
    }
    let (mut g, c, mx, my) = if fit_intercept {
        gram.centered_unnormalized()
    } else {
        (gram.xtx.clone(), gram.xty.clone(), vec![0.0; p], 0.0)
    };
    for i in 0..p {
        g[i * p + i] += alpha;
    }
    let a = DMatrix::from_row_slice(p, p, &g);
    let b = DVector::from_column_slice(&c);
    let w_vec = if alpha > 0.0 {
        if let Some(chol) = a.clone().cholesky() {
            chol.solve(&b)
        } else {
            a.svd(true, true)
                .solve(&b, 1e-12)
                .map_err(|msg| StratError::FitInput {
                    detail: format!("ridge SVD solve failed: {msg}"),
                })?
        }
    } else {
        a.svd(true, true)
            .solve(&b, 1e-12)
            .map_err(|msg| StratError::FitInput {
                detail: format!("OLS SVD solve failed: {msg}"),
            })?
    };
    let w: Vec<f64> = w_vec
        .as_slice()
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    let intercept = if fit_intercept {
        my - mx.iter().zip(&w).map(|(&m, &wi)| m * wi).sum::<f64>()
    } else {
        0.0
    };
    Ok((w, intercept))
}

/// Exact Gram-matrix cyclic Coordinate Descent with active-set acceleration for
/// Lasso and ElasticNet, matching `sklearn.linear_model.Lasso` / `ElasticNet`:
///
/// Objective: `(1 / (2n)) ||y - X w - b||_2^2 + l1 * ||w||_1 + 0.5 * l2 * ||w||_2^2`.
#[allow(
    clippy::too_many_arguments,
    reason = "Gram-matrix coordinate descent takes explicit L1/L2 penalties, intercept/positivity flags, warm-start buffer, and convergence limits"
)]
pub(crate) fn solve_cd_gram(
    gram: &GramStats,
    l1: f64,
    l2: f64,
    fit_intercept: bool,
    positive: bool,
    w: &mut [f64],
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, f64), StratError> {
    let p = gram.p;
    if gram.n == 0 {
        return Err(invalid("linear model has no measured training rows"));
    }
    debug_assert_eq!(w.len(), p);
    let inv_n = 1.0 / (gram.n as f64);
    let (mut g, mut c, mx, my) = if fit_intercept {
        gram.centered_unnormalized()
    } else {
        (gram.xtx.clone(), gram.xty.clone(), vec![0.0; p], 0.0)
    };
    for v in &mut g {
        *v *= inv_n;
    }
    for v in &mut c {
        *v *= inv_n;
    }
    // Maintain residual correlation r = c - G w for O(p) incremental updates
    // whenever a coordinate changes, giving O(p * nnz) per sweep.
    let mut grad = c.clone();
    for (j, &wj) in w.iter().enumerate().take(p) {
        if wj != 0.0 {
            let col = j * p;
            for i in 0..p {
                grad[i] -= g[col + i] * wj;
            }
        }
    }

    let mut active = vec![true; p];
    let mut active_only = false;

    for _iter in 0..max_iter {
        let mut max_diff = 0.0_f64;
        let mut max_w = 0.0_f64;
        for j in 0..p {
            if active_only && !active[j] {
                continue;
            }
            let denom = g[j * p + j] + l2;
            if denom <= 1e-18 {
                if w[j] != 0.0 {
                    let old = w[j];
                    w[j] = 0.0;
                    let col = j * p;
                    for i in 0..p {
                        grad[i] += g[col + i] * old;
                    }
                    max_diff = max_diff.max(old.abs());
                }
                continue;
            }
            let old = w[j];
            let z = grad[j] + g[j * p + j] * old;
            let new_w = soft_threshold(z, l1, positive) / denom;
            let diff = new_w - old;
            if diff != 0.0 {
                w[j] = new_w;
                let col = j * p;
                for i in 0..p {
                    grad[i] -= g[col + i] * diff;
                }
                max_diff = max_diff.max(diff.abs());
            }
            max_w = max_w.max(new_w.abs());
        }
        let converged = max_diff <= tol * max_w.max(1.0);
        if converged {
            if active_only {
                // Verify KKT over all coordinates; switch back to full sweep if any inactive enters.
                active_only = false;
                let mut kkt_ok = true;
                for j in 0..p {
                    if active[j] {
                        continue;
                    }
                    let denom = g[j * p + j] + l2;
                    if denom <= 1e-18 {
                        continue;
                    }
                    let new_w = soft_threshold(grad[j], l1, positive) / denom;
                    if new_w.abs() > tol * max_w.max(1.0) {
                        active[j] = true;
                        kkt_ok = false;
                    }
                }
                if kkt_ok {
                    break;
                }
            } else {
                // Full sweep converged; done!
                break;
            }
        } else if !active_only {
            for j in 0..p {
                active[j] = w[j] != 0.0;
            }
            if active.iter().any(|&a| a) {
                active_only = true;
            }
        }
    }

    let intercept = if fit_intercept {
        my - mx.iter().zip(w.iter()).map(|(&m, &wi)| m * wi).sum::<f64>()
    } else {
        0.0
    };
    Ok((w.to_vec(), intercept))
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
        gram.centered_unnormalized().1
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
    // On the simplex {v >= lo, sum(v) = 1}, no coordinate can exceed 1 - (p - 1) * lo.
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

    // S(tau) = sum_j clamp(w_j - tau, lo_eff, hi_eff) is continuous and monotonically non-increasing.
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
            // Signed weights with l1_normalize: project |w| onto [lo.max(0.0), hi] preserving signs.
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
) -> Result<LinearWindowFit, StratError> {
    cfg.validate()?;
    let p = prefix.num_features();
    cfg.validate_for_features(p)?;

    // AF-047: label-free equal-weight or fixed prior weights bypass Gram fitting completely.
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
            return Err(StratError::Internal {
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
            grid.sort_by(|a, b| a.total_cmp(b));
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
                let mut best_a = grid[0];
                let mut best_mse = f64::INFINITY;
                for &alpha in &grid {
                    let mut sum_mse = 0.0;
                    let mut cnt = 0usize;
                    for (tr, va) in &valid_folds {
                        if let Ok((w, b)) =
                            solve_ridge_gram(tr, alpha, cfg.fit_intercept, cfg.positive)
                        {
                            let mse = va.mse(&w, b);
                            if mse.is_finite() {
                                sum_mse += mse;
                                cnt += 1;
                            }
                        }
                    }
                    if cnt > 0 {
                        let mean_mse = sum_mse / (cnt as f64);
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
            // Sort descending for warm-start coordinate descent along regularization path.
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
                for (tr, va) in &valid_folds {
                    let mut warm_w = vec![0.0; p];
                    for (idx, &alpha) in grid.iter().enumerate() {
                        if let Ok((w, b)) = solve_cd_gram(
                            tr,
                            alpha * l1_ratio,
                            alpha * (1.0 - l1_ratio),
                            cfg.fit_intercept,
                            cfg.positive,
                            &mut warm_w,
                            cfg.tol,
                            cfg.max_iter,
                        ) {
                            let mse = va.mse(&w, b);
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
/// Accumulates only cells `(t, a)` where `missing[cell].is_none()`, `label_plane[cell].is_finite()`,
/// and every packed feature entry `feature_matrix[cell * n_features + k]` is finite.
pub fn accumulate_per_date_grams(
    feature_matrix: &[f64],
    missing: &[Option<MissingReason>],
    label_plane: &[f64],
    n_dates: usize,
    n_assets: usize,
    n_features: usize,
) -> Result<Vec<GramStats>, StratError> {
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
    if missing.len() != cells {
        return Err(invalid(format!(
            "accumulate_per_date_grams missing length {} != expected {cells}",
            missing.len()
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
                if missing[cell].is_some() {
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

    #[test]
    fn purged_tscv_enforces_strict_gap() {
        let folds = purged_date_tscv_splits(0, 99, 5, 5);
        assert_eq!(folds.len(), 5);
        for (ts, te, vs, ve) in folds {
            assert_eq!(ts, 0);
            assert!(
                te + 5 < vs,
                "fold ({ts}..={te}) vs ({vs}..={ve}) violates purge gap"
            );
            assert!(vs <= ve && ve <= 99);
        }
    }

    #[test]
    fn ridge_and_lasso_gram_match_closed_form() {
        // Simple synthetic orthogonal design: X[:,0] = [1,-1,1,-1,...], X[:,1] = [1,1,-1,-1,...]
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

        // Ridge with alpha = 2.0, fit_intercept = true:
        // X_c^T X_c = 8*I, X_c^T y_c = [16, -4] => w = [16/10, -4/10] = [1.6, -0.4], b = 0.3
        let (w_r, b_r) = solve_ridge_gram(&g, 2.0, true, false).unwrap();
        assert!((w_r[0] - 1.6).abs() < 1e-12);
        assert!((w_r[1] + 0.4).abs() < 1e-12);
        assert!((b_r - 0.3).abs() < 1e-12);

        // Lasso with alpha = 0.6, fit_intercept = true:
        // (1/n) X_c^T X_c = I, (1/n) X_c^T y_c = [2.0, -0.5] => w = [2.0 - 0.6, 0.0] = [1.4, 0.0]
        let mut w_init = vec![0.0; 2];
        let (w_l, b_l) =
            solve_cd_gram(&g, 0.6, 0.0, true, false, &mut w_init, 1e-12, 1000).unwrap();
        assert!((w_l[0] - 1.4).abs() < 1e-10);
        assert!(w_l[1].abs() < 1e-10);
        assert!((b_l - 0.3).abs() < 1e-10);
    }

    #[test]
    fn af047_equal_weight_and_fixed_weights_are_label_free() {
        assert_eq!(
            LinearModelKind::parse("equal_weight").unwrap(),
            LinearModelKind::EqualWeight
        );
        assert_eq!(LinearModelKind::EqualWeight.as_str(), "equal_weight");
        assert!(LinearModelKind::EqualWeight.is_label_free());
        assert!(!LinearModelKind::LassoCv.is_label_free());
        assert!(!LinearModelKind::Ridge.is_label_free());
        let err = LinearModelKind::parse("bogus").unwrap_err().to_string();
        assert!(err.contains("equal_weight"), "err={err}");

        // Completely empty / zero-row Gram table (no y labels at all).
        let empty_prefix = PrefixGrams::build(vec![GramStats::zeros(4); 5], 4);
        let cfg_eq = LinearWfConfig {
            model: LinearModelKind::EqualWeight,
            l1_normalize: true,
            ..Default::default()
        };
        let fit_eq = fit_linear_window(&empty_prefix, 0, 4, 0, &cfg_eq).unwrap();
        assert_eq!(fit_eq.intercept, 0.0);
        assert_eq!(fit_eq.coefficients, vec![0.25; 4]);
        assert_eq!(fit_eq.n_nonzero, 4);
        assert_eq!(fit_eq.training_samples, 0);

        // Works even with a zero-date prefix table.
        let zero_date_prefix = PrefixGrams::build(Vec::new(), 3);
        let fit_zero = fit_linear_window(&zero_date_prefix, 0, 0, 0, &cfg_eq).unwrap();
        assert_eq!(fit_zero.coefficients.len(), 3);
        for &w in &fit_zero.coefficients {
            assert!((w - 1.0 / 3.0).abs() < 1e-12);
        }

        // Fixed prior weights with l1_normalize + max_feature_weight cap.
        let cfg_fixed = LinearWfConfig {
            model: LinearModelKind::Lasso,
            l1_normalize: true,
            positive: true,
            fixed_weights: Some(vec![0.8, 0.1, 0.05, 0.05]),
            max_feature_weight: Some(0.40),
            ..Default::default()
        };
        let fit_fixed = fit_linear_window(&empty_prefix, 0, 4, 0, &cfg_fixed).unwrap();
        assert_eq!(fit_fixed.intercept, 0.0);
        assert!((fit_fixed.coefficients.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((fit_fixed.coefficients[0] - 0.40).abs() < 1e-12);
        for &w in &fit_fixed.coefficients {
            assert!((0.0..=0.40 + 1e-12).contains(&w));
        }

        // Mismatched fixed_weights length must fail with InvalidRequest.
        let cfg_bad_len = LinearWfConfig {
            model: LinearModelKind::EqualWeight,
            fixed_weights: Some(vec![0.5, 0.5]),
            ..Default::default()
        };
        assert!(matches!(
            fit_linear_window(&empty_prefix, 0, 4, 0, &cfg_bad_len),
            Err(StratError::InvalidRequest { .. })
        ));
    }

    #[test]
    fn af056_bounded_simplex_projection_kkt_optimality_and_validation() {
        let w = [0.90, 0.25, 0.05, -0.10, 0.02];
        let lo = 0.05;
        let hi = 0.35;
        let v = project_bounded_simplex(&w, lo, hi);

        let sum_v: f64 = v.iter().sum();
        assert!((sum_v - 1.0).abs() < 1e-12, "sum_v={sum_v}");
        for &vj in &v {
            assert!(vj >= lo - 1e-12 && vj <= hi + 1e-12, "vj={vj}");
        }

        // Verify KKT stationarity: there exists a single tau such that
        // free coords have w_j - v_j == tau, upper-bound coords have w_j - v_j >= tau,
        // lower-bound coords have w_j - v_j <= tau.
        let free_taus: Vec<f64> = w
            .iter()
            .zip(&v)
            .filter_map(|(&wj, &vj)| (vj > lo + 1e-9 && vj < hi - 1e-9).then_some(wj - vj))
            .collect();
        assert!(!free_taus.is_empty());
        let tau = free_taus[0];
        for &t in &free_taus {
            assert!((t - tau).abs() < 1e-10, "t={t}, tau={tau}");
        }
        for (&wj, &vj) in w.iter().zip(&v) {
            if vj >= hi - 1e-9 {
                assert!(wj - vj >= tau - 1e-10);
            }
            if vj <= lo + 1e-9 {
                assert!(wj - vj <= tau + 1e-10);
            }
        }

        // Also test hi = +inf (lower bound only).
        let v_lo_only = project_bounded_simplex(&[0.95, 0.01, 0.01, 0.03], 0.10, f64::INFINITY);
        assert!((v_lo_only.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for &vj in &v_lo_only {
            assert!(vj >= 0.10 - 1e-12);
        }

        // Infeasible max_feature_weight * p < 1.0 must return InvalidRequest.
        let empty_prefix = PrefixGrams::build(vec![GramStats::zeros(4); 2], 4);
        let cfg_infeas = LinearWfConfig {
            model: LinearModelKind::EqualWeight,
            l1_normalize: true,
            max_feature_weight: Some(0.20), // 4 * 0.20 = 0.80 < 1.0
            ..Default::default()
        };
        assert!(matches!(
            fit_linear_window(&empty_prefix, 0, 1, 0, &cfg_infeas),
            Err(StratError::InvalidRequest { .. })
        ));

        // Infeasible min_feature_weight * p > 1.0 must return InvalidRequest.
        let cfg_infeas_min = LinearWfConfig {
            model: LinearModelKind::EqualWeight,
            l1_normalize: true,
            min_feature_weight: Some(0.30), // 4 * 0.30 = 1.20 > 1.0
            ..Default::default()
        };
        assert!(matches!(
            fit_linear_window(&empty_prefix, 0, 1, 0, &cfg_infeas_min),
            Err(StratError::InvalidRequest { .. })
        ));

        // Inverted bounds (min > max) must return InvalidRequest.
        let cfg_inverted = LinearWfConfig {
            model: LinearModelKind::EqualWeight,
            min_feature_weight: Some(0.50),
            max_feature_weight: Some(0.20),
            ..Default::default()
        };
        assert!(matches!(
            cfg_inverted.validate(),
            Err(StratError::InvalidRequest { .. })
        ));
    }

    #[test]
    fn af056_lasso_winner_take_all_capped_by_max_feature_weight() {
        // Construct a 5-feature orthogonal design where feature 0 strongly dominates y.
        let p = 5;
        let mut per_day = Vec::new();
        for d in 0..10 {
            let mut g = GramStats::zeros(p);
            for r in 0..16 {
                let mut x = [0.0_f64; 5];
                for j in 0..p {
                    x[j] = if ((r >> j) & 1) == 1 { 1.0 } else { -1.0 };
                }
                let y = 3.0 * x[0]
                    + 0.35 * x[1]
                    + 0.15 * x[2]
                    + 0.02 * x[3]
                    + 0.01 * x[4]
                    + (d as f64) * 1e-4;
                g.add_row(&x, y);
            }
            per_day.push(g);
        }
        let prefix = PrefixGrams::build(per_day, p);

        // Uncapped positive l1-normalized Lasso puts almost all weight (> 0.80) on feature 0.
        let cfg_uncapped = LinearWfConfig {
            model: LinearModelKind::Lasso,
            alpha: Some(0.05),
            positive: true,
            l1_normalize: true,
            ..Default::default()
        };
        let fit_uncapped = fit_linear_window(&prefix, 0, 9, 0, &cfg_uncapped).unwrap();
        assert!(
            fit_uncapped.coefficients[0] > 0.70,
            "expected winner-take-all on f0, got {:?}",
            fit_uncapped.coefficients
        );

        // Capped at max_feature_weight = 0.35 and min_feature_weight = 0.05.
        let cfg_capped = LinearWfConfig {
            model: LinearModelKind::Lasso,
            alpha: Some(0.05),
            positive: true,
            l1_normalize: true,
            min_feature_weight: Some(0.05),
            max_feature_weight: Some(0.35),
            ..Default::default()
        };
        let fit_capped = fit_linear_window(&prefix, 0, 9, 0, &cfg_capped).unwrap();
        let sum_w: f64 = fit_capped.coefficients.iter().sum();
        assert!((sum_w - 1.0).abs() < 1e-12, "sum_w={sum_w}");
        assert!(
            (fit_capped.coefficients[0] - 0.35).abs() < 1e-12,
            "f0 should be capped at 0.35, got {:?}",
            fit_capped.coefficients
        );
        for &wj in &fit_capped.coefficients {
            assert!((0.05 - 1e-12..=0.35 + 1e-12).contains(&wj), "wj={wj}");
        }
        // Ordering among features must remain preserved.
        assert!(fit_capped.coefficients[0] >= fit_capped.coefficients[1] - 1e-12);
        assert!(fit_capped.coefficients[1] >= fit_capped.coefficients[2] - 1e-12);

        // Signed weights with l1_normalize=true and positive=false: preserves signs and caps |w_j|.
        let cfg_signed = LinearWfConfig {
            model: LinearModelKind::EqualWeight,
            positive: false,
            l1_normalize: true,
            fixed_weights: Some(vec![-0.8, 0.1, -0.05, 0.03, 0.02]),
            max_feature_weight: Some(0.35),
            ..Default::default()
        };
        let fit_signed = fit_linear_window(&prefix, 0, 9, 0, &cfg_signed).unwrap();
        let l1_sum: f64 = fit_signed.coefficients.iter().map(|v| v.abs()).sum();
        assert!((l1_sum - 1.0).abs() < 1e-12, "l1_sum={l1_sum}");
        assert!(fit_signed.coefficients[0] < 0.0);
        assert!((fit_signed.coefficients[0].abs() - 0.35).abs() < 1e-12);
        assert!(fit_signed.coefficients[1] > 0.0);
        assert!(fit_signed.coefficients[2] < 0.0);

        // Non-normalized clamping mode.
        let cfg_clamp = LinearWfConfig {
            model: LinearModelKind::EqualWeight,
            positive: false,
            l1_normalize: false,
            fixed_weights: Some(vec![-0.8, 0.1, 0.5, 0.03, 0.02]),
            min_feature_weight: Some(-0.3),
            max_feature_weight: Some(0.3),
            ..Default::default()
        };
        let fit_clamp = fit_linear_window(&prefix, 0, 9, 0, &cfg_clamp).unwrap();
        assert_eq!(fit_clamp.coefficients, vec![-0.3, 0.1, 0.3, 0.03, 0.02]);

        // All-zero Lasso output (huge alpha) with bounded simplex falls back cleanly to uniform projection.
        let cfg_all_zero = LinearWfConfig {
            model: LinearModelKind::Lasso,
            alpha: Some(1000.0),
            positive: true,
            l1_normalize: true,
            min_feature_weight: Some(0.05),
            max_feature_weight: Some(0.35),
            ..Default::default()
        };
        let fit_zero = fit_linear_window(&prefix, 0, 9, 0, &cfg_all_zero).unwrap();
        assert!((fit_zero.coefficients.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for &wj in &fit_zero.coefficients {
            assert!((wj - 0.20).abs() < 1e-12, "expected uniform 0.20, got {wj}");
        }

        // Non-finite fixed_weights rejected.
        let cfg_nan = LinearWfConfig {
            model: LinearModelKind::EqualWeight,
            fixed_weights: Some(vec![0.5, f64::NAN, 0.5, 0.0, 0.0]),
            ..Default::default()
        };
        assert!(matches!(
            cfg_nan.validate(),
            Err(StratError::InvalidRequest { .. })
        ));
    }

    #[test]
    fn post_zscore_plane_matches_rowwise_cs_zscore_bit_exact() {
        let mut plane = vec![1.0, 2.0, 3.0, 10.0, f64::NAN, 20.0];
        post_zscore_plane(&mut plane, 2, 3);
        let exp0 = transform_and_impute_cs_row(
            &[1.0, 2.0, 3.0],
            None,
            FeatureTransformKind::CsZScore,
            ImputePolicy::Drop,
        );
        let exp1 = transform_and_impute_cs_row(
            &[10.0, f64::NAN, 20.0],
            None,
            FeatureTransformKind::CsZScore,
            ImputePolicy::Drop,
        );
        for (a, e) in plane[0..3].iter().zip(&exp0) {
            assert_eq!(a.to_bits(), e.to_bits());
        }
        for (a, e) in plane[3..6].iter().zip(&exp1) {
            if a.is_nan() && e.is_nan() {
                continue;
            }
            assert_eq!(a.to_bits(), e.to_bits());
        }
    }

    #[test]
    fn accumulate_per_date_grams_and_score_linear_live_row_batch_parity() {
        use crate::preprocess::{FactorPanelView, prepare_feature_matrix};
        use alfars_core::ids::InstrumentId;
        use alfars_core::time::TradingDate;

        let n_dates = 3;
        let n_assets = 4;
        let p = 2;
        let dates: Vec<TradingDate> = (0..n_dates)
            .map(|i| TradingDate::from_days(19_800 + i as u64))
            .collect();
        let instruments: Vec<InstrumentId> = (1..=n_assets as u64).map(InstrumentId).collect();
        let vals0 = vec![
            Some(1.0),
            Some(2.0),
            None,
            Some(4.0),
            Some(2.0),
            Some(5.0),
            Some(3.0),
            Some(1.0),
            Some(4.0),
            Some(1.0),
            Some(2.0),
            Some(3.0),
        ];
        let vals1 = vec![
            Some(10.0),
            Some(20.0),
            Some(30.0),
            Some(40.0),
            Some(5.0),
            Some(1.0),
            Some(2.0),
            Some(4.0),
            Some(3.0),
            Some(2.0),
            Some(1.0),
            Some(5.0),
        ];
        let miss = vec![None; n_dates * n_assets];
        let mask = vec![
            true, true, true, false, true, true, true, true, true, true, false, true,
        ];
        let panels = [
            FactorPanelView {
                dates: &dates,
                instruments: &instruments,
                values: &vals0,
                missing: &miss,
            },
            FactorPanelView {
                dates: &dates,
                instruments: &instruments,
                values: &vals1,
                missing: &miss,
            },
        ];
        let (x_all, cell_missing) = prepare_feature_matrix(
            &panels,
            Some(&mask),
            FeatureTransformKind::CsRank,
            Some(ImputePolicy::Median),
        )
        .unwrap();
        let labels = vec![
            0.1,
            0.2,
            f64::NAN,
            0.4,
            0.3,
            -0.1,
            0.2,
            0.5,
            -0.2,
            0.1,
            0.0,
            0.4,
        ];

        let grams = accumulate_per_date_grams(&x_all, &cell_missing, &labels, n_dates, n_assets, p)
            .unwrap();
        assert_eq!(grams.len(), n_dates);
        // Date 0: asset 2 has NaN label, asset 3 masked out -> 2 obs
        assert_eq!(grams[0].n, 2);
        // Date 1: all 4 obs valid
        assert_eq!(grams[1].n, 4);
        // Date 2: asset 2 masked out -> 3 obs
        assert_eq!(grams[2].n, 3);

        // Verify live row scoring matches batch dot-product + post_zscore bit-for-bit
        let w = [0.6, -0.4];
        let b = 0.05;
        let mut batch_scores = vec![f64::NAN; n_dates * n_assets];
        for cell in 0..(n_dates * n_assets) {
            if cell_missing[cell].is_none() {
                batch_scores[cell] = b + x_all[cell * p] * w[0] + x_all[cell * p + 1] * w[1];
            }
        }
        post_zscore_plane(&mut batch_scores, n_dates, n_assets);

        for d in 0..n_dates {
            let f0: Vec<f64> = (0..n_assets)
                .map(|a| vals0[d * n_assets + a].unwrap_or(f64::NAN))
                .collect();
            let f1: Vec<f64> = (0..n_assets)
                .map(|a| vals1[d * n_assets + a].unwrap_or(f64::NAN))
                .collect();
            let live = score_linear_live_row(
                &[&f0, &f1],
                Some(&mask[d * n_assets..(d + 1) * n_assets]),
                &w,
                b,
                FeatureTransformKind::CsRank,
                ImputePolicy::Median,
                true,
            )
            .unwrap();
            for a in 0..n_assets {
                assert_eq!(
                    live[a].to_bits(),
                    batch_scores[d * n_assets + a].to_bits(),
                    "date={d} asset={a}"
                );
            }
        }

        // Validation guards
        assert!(
            accumulate_per_date_grams(&x_all, &cell_missing, &labels, n_dates, n_assets, 0)
                .is_err()
        );
        assert!(
            score_linear_live_row(
                &[],
                None,
                &w,
                0.0,
                FeatureTransformKind::None,
                ImputePolicy::Zero,
                false
            )
            .is_err()
        );
    }
}
