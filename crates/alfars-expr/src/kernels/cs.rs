//! Pure cross-sectional numeric kernels (ADR-010; zero `alfars-data` coupling).
//!
//! Houses:
//! - Public caller-backed stateless cross-sectional row preprocessing kernels
//!   (`sorted_quantile`, `winsorize_row_in_place`, `standardize_row_in_place`,
//!   `FwlRowBasis`) and the authoritative exact `u128` 0-based quantile binning
//!   engine (`cs_qcut`).
//! - Crate-internal (`pub(crate)`) unified row-major DSL cross-sectional panel
//!   and row kernels (collapsing all 7 baseline `kernels` vs `fast_rolling` CS
//!   duplicates and eliminating `Vec<Vec<f64>>` full-panel transposes).

use ndarray::{Array2, ArrayView2};
use num_bigint::{BigInt, BigUint};
use num_traits::{Signed, Zero};

use crate::error::FactorError;
use crate::numerics::exact::{
    ExactDyadicBivariateMoments, finite_binary_integer, finite_moments, rounded_f64_from_big_ratio,
    rounded_f64_from_big_sqrt_ratio,
};

use super::contiguous_row_major;
use super::ts::{finite_product, nanmax, nanmean, nanmedian, nanmin, nanquantile, nanstd, nansum};

/// Normal-consistency scale factor for Median Absolute Deviation: 1 / Phi^{-1}(0.75).
pub const MAD_NORMAL_SCALE: f64 = 1.4826;

/// Linear-interpolated empirical quantile on a non-empty sorted finite slice.
/// Clamps `q` to `[0.0, 1.0]`; returns `f64::NAN` on an empty slice.
pub fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    let v_lo = sorted[lo];
    let v_hi = sorted[hi];
    if frac == 0.0 {
        v_lo
    } else if frac == 0.5 {
        let sum = v_lo + v_hi;
        if sum.is_finite() {
            0.5 * sum
        } else {
            v_lo + 0.5 * (v_hi - v_lo)
        }
    } else {
        v_lo + frac * (v_hi - v_lo)
    }
}

/// Cross-sectional winsorization mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CsWinsorizeMode {
    /// Clamp to `[median - k * 1.4826 * MAD, median + k * 1.4826 * MAD]` (no-op if MAD == 0).
    Mad(f64),
    /// Clamp to `[mean - k * std(ddof=1), mean + k * std(ddof=1)]`
    /// (no-op if `m <= 1` or `std <= 1e-12 * max(|x|)`).
    Sigma(f64),
    /// Clamp to empirical quantiles `[q_lo, q_hi]` via `sorted_quantile`.
    Quantile(f64, f64),
}

/// Winsorize a slice of finite active values in place (caller filters inactive/missing cells).
pub fn winsorize_row_in_place(vals: &mut [f64], mode: CsWinsorizeMode) {
    if vals.is_empty() {
        return;
    }
    match mode {
        CsWinsorizeMode::Mad(k) => {
            let mut sorted = vals.to_vec();
            sorted.sort_by(f64::total_cmp);
            let med = sorted_quantile(&sorted, 0.5);
            let mut abs_dev: Vec<f64> = vals.iter().map(|&x| (x - med).abs()).collect();
            abs_dev.sort_by(f64::total_cmp);
            let mad = sorted_quantile(&abs_dev, 0.5);
            if mad > 0.0 {
                let half = k * MAD_NORMAL_SCALE * mad;
                let lo = med - half;
                let hi = med + half;
                for v in vals.iter_mut() {
                    *v = v.clamp(lo, hi);
                }
            }
        }
        CsWinsorizeMode::Sigma(k) => {
            let m = vals.len();
            if m > 1 {
                let mean = vals.iter().sum::<f64>() / (m as f64);
                let var = vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / ((m - 1) as f64);
                let sd = var.sqrt();
                let w_scale = vals.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
                if w_scale > 0.0 && sd > 1e-12 * w_scale {
                    let lo = mean - k * sd;
                    let hi = mean + k * sd;
                    for v in vals.iter_mut() {
                        *v = v.clamp(lo, hi);
                    }
                }
            }
        }
        CsWinsorizeMode::Quantile(q_lo, q_hi) => {
            let mut sorted = vals.to_vec();
            sorted.sort_by(f64::total_cmp);
            let lo = sorted_quantile(&sorted, q_lo);
            let hi = sorted_quantile(&sorted, q_hi);
            for v in vals.iter_mut() {
                *v = v.clamp(lo, hi);
            }
        }
    }
}

/// Cross-sectional standardization mode covering all workspace row-transform callers
/// with bit-exact parity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CsStandardizeMode {
    /// Sample Z-score `(x - mean) / std(ddof=1)`.
    /// - `relative_floor = Some(tol)` uses `eps = tol * scale` (`scale = max(|x|)` or `scale_override`).
    /// - `relative_floor = None` uses absolute floor `std < 1e-15`.
    /// - `singleton_zero = true`: `m == 1` maps finite cell to `0.0`.
    /// - `singleton_zero = false`: `m < 2` maps finite cells to `f64::NAN`.
    ZScore {
        relative_floor: Option<f64>,
        singleton_zero: bool,
    },
    /// Average-tie rank mapped linearly onto `[lo, hi]`:
    /// `lo + (hi - lo) * (avg_rank_0based / (m - 1))`.
    /// When `m == 1`: emits `0.0` if `singleton_zero`, else `f64::NAN`.
    Rank {
        lo: f64,
        hi: f64,
        singleton_zero: bool,
    },
    /// Hazen / midpoint Rank-Gauss: `alfars_finmath::norm_inv_scalar(p.clamp(1e-15, 1.0 - 1e-15))`
    /// where `p = (avg_rank_0based + 0.5) / m`. When `m == 1`: emits `0.0` if `singleton_zero`, else `f64::NAN`.
    RankGauss { singleton_zero: bool },
    /// Van der Waerden / Weibull Rank-Gauss: `alfars_finmath::norm_inv_scalar(p.clamp(1e-12, 1.0 - 1e-12))`
    /// where `p = avg_rank_1based / (m + 1) = 0.5 * (i + 1 + j) / (m + 1)`.
    /// When `m == 1`: emits `0.0` if `singleton_zero`, else `f64::NAN`.
    RankGaussVanDerWaerden { singleton_zero: bool },
}

/// Apply cross-sectional standardization in place to a full row slice (non-finite cells
/// become `NaN` and never participate in moments or ranks).
/// `scale_override`: optional pre-projection `y_scale` used by `factor_postprocess` for
/// post-FWL degenerate dispersion guard `sd <= 1e-12 * y_scale`.
pub fn standardize_row_in_place(
    row: &mut [f64],
    mode: CsStandardizeMode,
    scale_override: Option<f64>,
) {
    match mode {
        CsStandardizeMode::ZScore {
            relative_floor,
            singleton_zero,
        } => {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for v in row.iter_mut() {
                if v.is_finite() {
                    sum += *v;
                    cnt += 1;
                } else {
                    *v = f64::NAN;
                }
            }
            if cnt == 0 {
                return;
            }
            if cnt == 1 {
                let target = if singleton_zero { 0.0 } else { f64::NAN };
                for v in row.iter_mut() {
                    if v.is_finite() {
                        *v = target;
                    }
                }
                return;
            }
            let mean = sum / (cnt as f64);
            let mut var_sum = 0.0;
            let mut scale = 0.0_f64;
            for &v in row.iter() {
                if v.is_finite() {
                    var_sum += (v - mean).powi(2);
                    scale = scale.max(v.abs());
                }
            }
            let sd = (var_sum / ((cnt - 1) as f64)).sqrt();
            if !mean.is_finite() || !sd.is_finite() {
                row.fill(f64::NAN);
                return;
            }
            let degenerate = match relative_floor {
                Some(tol) => {
                    let eff_scale = scale_override.unwrap_or(scale);
                    let eps = if eff_scale == 0.0 {
                        0.0
                    } else {
                        tol * eff_scale
                    };
                    sd <= eps
                }
                None => sd < 1e-15,
            };
            for v in row.iter_mut() {
                if v.is_finite() {
                    *v = if degenerate { 0.0 } else { (*v - mean) / sd };
                }
            }
        }
        CsStandardizeMode::Rank { singleton_zero, .. }
        | CsStandardizeMode::RankGauss { singleton_zero }
        | CsStandardizeMode::RankGaussVanDerWaerden { singleton_zero } => {
            let (rank_lo, rank_hi) = match mode {
                CsStandardizeMode::Rank { lo, hi, .. } => (lo, hi),
                _ => (0.0, 0.0),
            };
            let mut order: Vec<(f64, usize)> = Vec::new();
            for (idx, v) in row.iter_mut().enumerate() {
                if v.is_finite() {
                    order.push((if *v == 0.0 { 0.0 } else { *v }, idx));
                } else {
                    *v = f64::NAN;
                }
            }
            let m = order.len();
            if m == 0 {
                return;
            }
            if m == 1 {
                row[order[0].1] = if singleton_zero { 0.0 } else { f64::NAN };
                return;
            }
            // Post-FWL collinearity guard: when a pre-projection scale override is supplied,
            // collapse near-zero residual dispersion (`sd <= 1e-12 * y_scale`) to exact `0.0`
            // so Rank/RankGauss never amplify ~1e-16 projection rounding noise.
            if let Some(y_scale) = scale_override {
                let mean = order.iter().map(|&(x, _)| x).sum::<f64>() / (m as f64);
                let var =
                    order.iter().map(|&(x, _)| (x - mean).powi(2)).sum::<f64>() / ((m - 1) as f64);
                let sd = var.sqrt();
                let eps = if y_scale == 0.0 { 0.0 } else { 1e-12 * y_scale };
                if sd <= eps {
                    for &(_, idx) in &order {
                        row[idx] = 0.0;
                    }
                    return;
                }
            }
            order.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut i = 0usize;
            while i < m {
                let mut j = i + 1;
                while j < m && order[j].0.to_bits() == order[i].0.to_bits() {
                    j += 1;
                }
                let val = match mode {
                    CsStandardizeMode::RankGauss { .. } => {
                        let p = (0.5 * ((i + j) as f64)) / (m as f64);
                        alfars_finmath::norm_inv_scalar(p.clamp(1e-15, 1.0 - 1e-15))
                    }
                    CsStandardizeMode::RankGaussVanDerWaerden { .. } => {
                        let p = (0.5 * ((i + 1 + j) as f64)) / ((m + 1) as f64);
                        alfars_finmath::norm_inv_scalar(p.clamp(1e-12, 1.0 - 1e-12))
                    }
                    _ => {
                        let avg = 0.5 * ((i + j - 1) as f64);
                        let frac = avg / ((m - 1) as f64);
                        rank_lo + (rank_hi - rank_lo) * frac
                    }
                };
                for &(_, idx) in &order[i..j] {
                    row[idx] = val;
                }
                i = j;
            }
        }
    }
}

/// Precomputed per-date Frisch-Waugh-Lovell (FWL) weighted group + continuous-covariate
/// orthonormal projection basis.
///
/// Depends strictly on `(active_idx, group_ids, weights, covariates)` — never on factor
/// values — so multiple factors sharing an identical active mask reuse the exact
/// $O(N \cdot k^2)$ two-pass weighted Modified Gram-Schmidt basis with zero cross-factor
/// contamination.
#[derive(Debug, Clone)]
pub struct FwlRowBasis {
    dropped_assets: Vec<usize>,
    kept_positions: Vec<usize>,
    reg_assets: Vec<usize>,
    reg_g: Vec<usize>,
    reg_w: Vec<f64>,
    n_b: usize,
    sum_w: Vec<f64>,
    zero_dof: bool,
    ortho: Vec<(Vec<f64>, f64)>,
}

impl FwlRowBasis {
    /// Build a reusable FWL basis over `active_idx`:
    /// - `group_ids`: optional per-asset bucket ID (`Some(g)` with `g < n_buckets`, `None` drops asset);
    ///   when `drop_singleton_groups == true`, groups with `< 2` members are dropped into `dropped_assets`.
    /// - `weights`: optional per-asset positive weights (non-finite or `<= 0.0` drops asset; `None` = OLS `1.0`).
    /// - `covariates`: continuous regressor columns aligned to full asset axis (any non-finite drops asset).
    pub fn build(
        active_idx: &[usize],
        group_ids: Option<&[Option<usize>]>,
        n_buckets: usize,
        drop_singleton_groups: bool,
        weights: Option<&[f64]>,
        covariates: &[&[f64]],
    ) -> Self {
        let has_groups = group_ids.is_some();
        let total_buckets = if has_groups { n_buckets } else { 1 };
        let n_b = total_buckets.max(1);

        let mut dropped_assets: Vec<usize> = Vec::new();
        let mut cand_pos: Vec<usize> = Vec::with_capacity(active_idx.len());
        let mut cand_grp: Vec<usize> = Vec::with_capacity(active_idx.len());
        let mut cand_w: Vec<f64> = Vec::with_capacity(active_idx.len());
        let mut grp_counts = vec![0usize; n_b];

        for (pos, &asset_i) in active_idx.iter().enumerate() {
            let w_val = if let Some(w_row) = weights {
                let w = w_row.get(asset_i).copied().unwrap_or(f64::NAN);
                if !w.is_finite() || w <= 0.0 {
                    dropped_assets.push(asset_i);
                    continue;
                }
                w
            } else {
                1.0
            };

            if covariates
                .iter()
                .any(|row| !row.get(asset_i).copied().unwrap_or(f64::NAN).is_finite())
            {
                dropped_assets.push(asset_i);
                continue;
            }

            let grp = if let Some(g_row) = group_ids {
                match g_row.get(asset_i).copied().flatten() {
                    Some(g) if g < total_buckets => g,
                    _ => {
                        dropped_assets.push(asset_i);
                        continue;
                    }
                }
            } else {
                0
            };

            if let Some(cnt) = grp_counts.get_mut(grp) {
                *cnt += 1;
            }
            cand_pos.push(pos);
            cand_grp.push(grp);
            cand_w.push(w_val);
        }

        let drop_singletons = has_groups && drop_singleton_groups;

        let mut kept_positions: Vec<usize> = Vec::with_capacity(cand_pos.len());
        let mut reg_assets: Vec<usize> = Vec::with_capacity(cand_pos.len());
        let mut reg_g: Vec<usize> = Vec::with_capacity(cand_pos.len());
        let mut reg_w: Vec<f64> = Vec::with_capacity(cand_pos.len());
        let mut cont_cols: Vec<Vec<f64>> = (0..covariates.len())
            .map(|_| Vec::with_capacity(cand_pos.len()))
            .collect();

        for ((&pos, &g), &w) in cand_pos.iter().zip(cand_grp.iter()).zip(cand_w.iter()) {
            let Some(&asset_i) = active_idx.get(pos) else {
                continue;
            };
            if drop_singletons && grp_counts.get(g).copied().unwrap_or(0) < 2 {
                dropped_assets.push(asset_i);
                continue;
            }
            kept_positions.push(pos);
            reg_assets.push(asset_i);
            reg_g.push(g);
            reg_w.push(w);
            for (dst_col, cov_row) in cont_cols.iter_mut().zip(covariates.iter()) {
                if let Some(&cov_v) = cov_row.get(asset_i) {
                    dst_col.push(cov_v);
                }
            }
        }

        let m = reg_assets.len();
        if m == 0 {
            return Self {
                dropped_assets,
                kept_positions,
                reg_assets,
                reg_g,
                reg_w,
                n_b,
                sum_w: Vec::new(),
                zero_dof: true,
                ortho: Vec::new(),
            };
        }

        let active_buckets = if has_groups {
            let min_count = if drop_singletons { 2 } else { 1 };
            grp_counts.iter().filter(|&&c| c >= min_count).count()
        } else {
            1
        };
        let n_params = active_buckets.saturating_add(covariates.len());
        if m <= n_params {
            return Self {
                dropped_assets,
                kept_positions,
                reg_assets,
                reg_g,
                reg_w,
                n_b,
                sum_w: Vec::new(),
                zero_dof: true,
                ortho: Vec::new(),
            };
        }

        let mut sum_w = vec![0.0_f64; n_b];
        for (&g, &w) in reg_g.iter().zip(reg_w.iter()) {
            if let Some(slot) = sum_w.get_mut(g) {
                *slot += w;
            }
        }

        // FWL Step A: Weighted within-group demeaning over every continuous covariate.
        let mut x_tildes: Vec<Vec<f64>> = Vec::with_capacity(cont_cols.len());
        for col in &cont_cols {
            let mut sum_wx = vec![0.0_f64; n_b];
            for ((&g, &w), &x) in reg_g.iter().zip(reg_w.iter()).zip(col.iter()) {
                if let Some(slot) = sum_wx.get_mut(g) {
                    *slot += w * x;
                }
            }
            let xt: Vec<f64> = reg_g
                .iter()
                .zip(col.iter())
                .map(|(&g, &x)| {
                    let sw = sum_w.get(g).copied().unwrap_or(0.0);
                    let swx = sum_wx.get(g).copied().unwrap_or(0.0);
                    let inv_w = if sw > 0.0 { 1.0 / sw } else { 0.0 };
                    x - swx * inv_w
                })
                .collect();
            x_tildes.push(xt);
        }

        // FWL Step B: Two-pass Weighted Modified Gram-Schmidt for machine-precision orthogonality.
        let mut ortho: Vec<(Vec<f64>, f64)> = Vec::with_capacity(x_tildes.len());
        for mut xj in x_tildes {
            let orig_norm2: f64 = xj.iter().zip(&reg_w).map(|(&x, &w)| w * x * x).sum();
            if !(orig_norm2.is_finite() && orig_norm2 > 1e-18) {
                continue;
            }
            for _ in 0..2 {
                for (qk, qk_norm2) in &ortho {
                    let dot: f64 = xj
                        .iter()
                        .zip(qk)
                        .zip(&reg_w)
                        .map(|((&x, &q), &w)| w * x * q)
                        .sum();
                    let alpha = dot / *qk_norm2;
                    for (xj_k, &qk_k) in xj.iter_mut().zip(qk.iter()) {
                        *xj_k -= alpha * qk_k;
                    }
                }
            }
            let norm2: f64 = xj.iter().zip(&reg_w).map(|(&x, &w)| w * x * x).sum();
            if norm2.is_finite() && norm2 > 1e-18 * orig_norm2.max(1.0) {
                ortho.push((xj, norm2));
            }
        }

        Self {
            dropped_assets,
            kept_positions,
            reg_assets,
            reg_g,
            reg_w,
            n_b,
            sum_w,
            zero_dof: false,
            ortho,
        }
    }

    /// Asset indices dropped due to missing group, singleton group, invalid weight, or non-finite covariate.
    pub fn dropped_assets(&self) -> &[usize] {
        &self.dropped_assets
    }

    /// Surviving asset indices in regression order.
    pub fn reg_assets(&self) -> &[usize] {
        &self.reg_assets
    }

    /// True iff surviving rows `m <= active_buckets + covariates.len()` (zero degrees of freedom).
    pub fn zero_dof(&self) -> bool {
        self.zero_dof
    }

    /// Project active factor values `vals` (aligned 1:1 with `active_idx` passed to `build`)
    /// onto the orthogonal complement of group indicators and continuous covariates.
    /// Returns `(residuals, pre_projection_y_scale)`.
    pub fn project(&self, vals: &[f64]) -> (Vec<f64>, f64) {
        let m = self.reg_assets.len();
        let mut reg_y = Vec::with_capacity(m);
        for &pos in &self.kept_positions {
            if let Some(&v) = vals.get(pos) {
                reg_y.push(v);
            }
        }
        let y_scale = reg_y.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if self.zero_dof {
            return (vec![0.0_f64; m], y_scale);
        }
        let mut sum_wy = vec![0.0_f64; self.n_b];
        for ((&g, &w), &y) in self.reg_g.iter().zip(self.reg_w.iter()).zip(reg_y.iter()) {
            if let Some(slot) = sum_wy.get_mut(g) {
                *slot += w * y;
            }
        }
        let mut y_tilde: Vec<f64> = self
            .reg_g
            .iter()
            .zip(reg_y.iter())
            .map(|(&g, &y)| {
                let sw = self.sum_w.get(g).copied().unwrap_or(0.0);
                let swy = sum_wy.get(g).copied().unwrap_or(0.0);
                let inv_w = if sw > 0.0 { 1.0 / sw } else { 0.0 };
                y - swy * inv_w
            })
            .collect();
        for _ in 0..2 {
            for (qk, qk_norm2) in &self.ortho {
                let dot: f64 = qk
                    .iter()
                    .zip(&y_tilde)
                    .zip(&self.reg_w)
                    .map(|((&q, &y), &w)| w * q * y)
                    .sum();
                let beta = dot / *qk_norm2;
                for (yt_k, &qk_k) in y_tilde.iter_mut().zip(qk.iter()) {
                    *yt_k -= beta * qk_k;
                }
            }
        }
        (y_tilde, y_scale)
    }
}

fn qcut_vec<T>(capacity: usize, name: &str) -> Result<Vec<T>, FactorError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| FactorError::ResourceLimit {
            detail: format!("{name} allocation failed for {capacity} items"),
        })?;
    Ok(values)
}

/// Cross-sectional quantile bucket labels (algo expr-core A-32).
/// Valid values are ranked with average tie ranks; label =
/// floor((rank − 1) × bins / count), clipped to [0, bins−1]; missing values
/// yield None. An all-missing cross-section yields all None (not an error).
pub fn cs_qcut(x: &[Option<f64>], bins: usize) -> Result<Vec<Option<u64>>, FactorError> {
    if bins < 2 {
        return Err(FactorError::ContractViolation {
            detail: format!("cs_qcut bins must be >= 2, got {bins}"),
        });
    }
    let bins_u64 = u64::try_from(bins).map_err(|_| FactorError::ResourceLimit {
        detail: format!("cs_qcut bins={bins} cannot be represented by the u64 label carrier"),
    })?;
    if let Some((index, value)) = x.iter().enumerate().find_map(|(index, value)| {
        value
            .filter(|value| !value.is_finite())
            .map(|value| (index, value))
    }) {
        return Err(FactorError::Numerical {
            detail: format!("cs_qcut present value at index {index} is non-finite: {value}"),
        });
    }
    let count = x.iter().filter(|v| v.is_some()).count();
    if count == 0 {
        let mut out = qcut_vec(x.len(), "cs_qcut all-missing output")?;
        out.resize(x.len(), None);
        return Ok(out);
    }
    // Stable ascending sort of (value, original index).
    let mut indexed = qcut_vec(count, "cs_qcut sortable values")?;
    indexed.extend(x.iter().enumerate().filter_map(|(i, v)| v.map(|v| (v, i))));
    indexed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    // Average ranks (1-based) with tie grouping.  Keep the published
    // floor((rank-1)*bins/count) rule in integer-rational form: converting
    // `bins` through f64 loses label units above 2^53.
    let mut out = qcut_vec(x.len(), "cs_qcut output")?;
    out.resize(x.len(), None);
    let mut pos = 0usize;
    while pos < count {
        let mut end = pos + 1;
        while end < count && indexed[end].0 == indexed[pos].0 {
            end += 1;
        }
        // 2 * (average_rank - 1) = pos + end - 1 for the 0-based,
        // half-open tie group [pos, end).
        let rank_twice_minus_two = (pos as u128) + (end as u128) - 1;
        let denominator = 2u128 * (count as u128);
        let label = rank_twice_minus_two
            .checked_mul(bins as u128)
            .ok_or_else(|| FactorError::ResourceLimit {
                detail: "cs_qcut exact rank numerator overflow".to_string(),
            })?
            / denominator;
        let label = u64::try_from(label.min(u128::from(bins_u64 - 1))).map_err(|_| {
            FactorError::ResourceLimit {
                detail: "cs_qcut exact label exceeds u64".to_string(),
            }
        })?;
        for k in pos..end {
            out[indexed[k].1] = Some(label);
        }
        pos = end;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Crate-internal unified row-major DSL cross-sectional kernels (ADR-010)
// ---------------------------------------------------------------------------

#[inline]
fn shape_panel(n_rows: usize, n_instr: usize, out: Vec<f64>) -> Array2<f64> {
    Array2::from_shape_vec((n_rows, n_instr), out)
        .unwrap_or_else(|_| Array2::from_elem((n_rows, n_instr), f64::NAN))
}

fn normalized_centered(values: &[f64]) -> (Vec<f64>, f64, f64) {
    debug_assert!(!values.is_empty());
    let reference = values[0];
    let raw_differences: Vec<f64> = values.iter().map(|value| value - reference).collect();
    let (differences, coordinate_scale) = if raw_differences.iter().all(|value| value.is_finite()) {
        (raw_differences, 1.0)
    } else {
        let scale = values.iter().map(|value| value.abs()).fold(0.0, f64::max);
        if !scale.is_finite() || scale == 0.0 {
            return (vec![f64::NAN; values.len()], f64::NAN, f64::NAN);
        }
        let normalized_reference = reference / scale;
        (
            values
                .iter()
                .map(|value| value / scale - normalized_reference)
                .collect(),
            scale,
        )
    };
    let difference_scale = differences
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f64::max);
    if difference_scale == 0.0 {
        return (vec![0.0; values.len()], 0.0, coordinate_scale);
    }
    (
        differences
            .iter()
            .map(|value| value / difference_scale)
            .collect(),
        difference_scale,
        coordinate_scale,
    )
}

#[derive(Clone, Copy)]
pub(crate) enum CsOlsOutput {
    Slope,
    Intercept,
    Fitted,
    Residual,
}

/// Current paired OLS, rounding only the requested complete output (CR-108).
pub(crate) fn cs_paired_ols(
    y: &[f64],
    x: &[f64],
    selected: CsOlsOutput,
) -> Result<Vec<f64>, FactorError> {
    if y.len() != x.len() {
        return Err(FactorError::ContractViolation {
            detail: "paired OLS requires identical input lengths".to_string(),
        });
    }
    if y.iter().chain(x).any(|v| v.is_infinite()) {
        return Err(FactorError::Numerical {
            detail: "paired OLS private inputs must be finite or Missing".to_string(),
        });
    }
    let mut moments = ExactDyadicBivariateMoments::default();
    for (&y, &x) in y.iter().zip(x) {
        if y.is_finite() && x.is_finite() {
            moments.push(&finite_binary_integer(x), &finite_binary_integer(y));
        }
    }
    if moments.x.count < 2 {
        return Ok(vec![f64::NAN; y.len()]);
    }
    let denominator = moments.x.centered_numerator();
    if denominator.is_zero() {
        return Ok(vec![f64::NAN; y.len()]);
    }
    let cross = moments.cross_numerator();
    if matches!(selected, CsOlsOutput::Slope) {
        return Ok(vec![
            rounded_f64_from_big_ratio(&cross, &denominator, 0);
            y.len()
        ]);
    }
    let intercept_numerator =
        &moments.y.sum * BigInt::from(denominator.clone()) - &cross * &moments.x.sum;
    let count = BigUint::from(moments.x.count);
    let denominator = count * denominator;
    if matches!(selected, CsOlsOutput::Intercept) {
        return Ok(vec![
            rounded_f64_from_big_ratio(
                &intercept_numerator,
                &denominator,
                -1074
            );
            y.len()
        ]);
    }
    let slope_numerator = BigInt::from(moments.x.count) * cross;
    let response_multiplier = BigInt::from(denominator.clone());
    Ok(y.iter()
        .zip(x)
        .map(|(&y, &x)| {
            if !x.is_finite() || (matches!(selected, CsOlsOutput::Residual) && !y.is_finite()) {
                return f64::NAN;
            }
            let fitted_numerator =
                &intercept_numerator + &slope_numerator * finite_binary_integer(x);
            let numerator = if matches!(selected, CsOlsOutput::Residual) {
                &response_multiplier * finite_binary_integer(y) - fitted_numerator
            } else {
                fitted_numerator
            };
            rounded_f64_from_big_ratio(&numerator, &denominator, -1074)
        })
        .collect())
}

/// Per-date cross-sectional OLS residual with intercept over joint-finite rows
/// using centered two-pass Modified Gram-Schmidt (rank-deficiency fail-closed).
pub(crate) fn cs_regresi_f64(y: &[f64], xs: &[&[f64]], min_obs: Option<usize>) -> Vec<f64> {
    let n = y.len();
    let k = xs.len();
    let mut out = vec![f64::NAN; n];
    if k == 0 || n == 0 {
        return out;
    }
    let min_n = min_obs.unwrap_or(k + 2).max(k + 2);
    let eligible: Vec<usize> = (0..n)
        .filter(|&i| y[i].is_finite() && xs.iter().all(|x| x[i].is_finite()))
        .collect();
    let m = eligible.len();
    if m < min_n {
        return out;
    }
    let mf = m as f64;
    let y_mean = eligible.iter().map(|&i| y[i]).sum::<f64>() / mf;
    let mut yc: Vec<f64> = eligible.iter().map(|&i| y[i] - y_mean).collect();
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    for &x in xs {
        let xm = eligible.iter().map(|&i| x[i]).sum::<f64>() / mf;
        let col: Vec<f64> = eligible.iter().map(|&i| x[i] - xm).collect();
        cols.push(col);
    }
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(k);
    for mut v in cols {
        let orig_norm2: f64 = v.iter().map(|&a| a * a).sum();
        if !(orig_norm2.is_finite() && orig_norm2 > 1e-24) {
            return out;
        }
        for _ in 0..2 {
            for qj in &q {
                let dot: f64 = v.iter().zip(qj).map(|(&a, &b)| a * b).sum();
                for (a, &b) in v.iter_mut().zip(qj) {
                    *a -= dot * b;
                }
            }
        }
        let norm2: f64 = v.iter().map(|&a| a * a).sum();
        if !(norm2.is_finite() && norm2 > 1e-18 * orig_norm2) {
            return out;
        }
        let inv_norm = 1.0 / norm2.sqrt();
        for a in &mut v {
            *a *= inv_norm;
        }
        q.push(v);
    }
    for _ in 0..2 {
        for qj in &q {
            let dot: f64 = yc.iter().zip(qj).map(|(&a, &b)| a * b).sum();
            for (a, &b) in yc.iter_mut().zip(qj) {
                *a -= dot * b;
            }
        }
    }
    for (idx, &row) in eligible.iter().enumerate() {
        let r = yc[idx];
        if r.is_finite() {
            out[row] = r;
        }
    }
    out
}

/// Per-date cross-sectional multi-covariate OLS/FWL residual of `y` on `[1, x1, ..., xk]`.
/// Skips zero-variance / collinear covariates gracefully instead of failing the cross-section.
pub(crate) fn cs_neutralize_f64(y: &[f64], xs: &[&[f64]]) -> Vec<f64> {
    let n = y.len();
    let k = xs.len();
    let mut out = vec![f64::NAN; n];
    if k == 0 || n == 0 {
        return out;
    }
    let eligible: Vec<usize> = (0..n)
        .filter(|&i| y[i].is_finite() && xs.iter().all(|x| x[i].is_finite()))
        .collect();
    let m = eligible.len();
    if m < 2 {
        return out;
    }
    let mf = m as f64;
    let y_mean = eligible.iter().map(|&i| y[i]).sum::<f64>() / mf;
    let mut yc: Vec<f64> = eligible.iter().map(|&i| y[i] - y_mean).collect();
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(k);
    for &x in xs {
        let xm = eligible.iter().map(|&i| x[i]).sum::<f64>() / mf;
        let mut v: Vec<f64> = eligible.iter().map(|&i| x[i] - xm).collect();
        let orig_norm2: f64 = v.iter().map(|&a| a * a).sum();
        if !(orig_norm2.is_finite() && orig_norm2 > 1e-24) {
            continue;
        }
        for _ in 0..2 {
            for qj in &q {
                let dot: f64 = v.iter().zip(qj).map(|(&a, &b)| a * b).sum();
                for (a, &b) in v.iter_mut().zip(qj) {
                    *a -= dot * b;
                }
            }
        }
        let norm2: f64 = v.iter().map(|&a| a * a).sum();
        if !(norm2.is_finite() && norm2 > 1e-18 * orig_norm2.max(1.0)) {
            continue;
        }
        let inv_norm = 1.0 / norm2.sqrt();
        for a in &mut v {
            *a *= inv_norm;
        }
        q.push(v);
    }
    if m <= q.len() + 1 {
        for &row in &eligible {
            out[row] = 0.0;
        }
        return out;
    }
    for _ in 0..2 {
        for qj in &q {
            let dot: f64 = yc.iter().zip(qj).map(|(&a, &b)| a * b).sum();
            for (a, &b) in yc.iter_mut().zip(qj) {
                *a -= dot * b;
            }
        }
    }
    for (idx, &row) in eligible.iter().enumerate() {
        let r = yc[idx];
        if r.is_finite() {
            out[row] = r;
        }
    }
    out
}

/// Unified row-major O(N log N) `cs_rank` on `ArrayView2` (zero transpose).
pub(crate) fn panel_cs_rank(x: ArrayView2<'_, f64>) -> Array2<f64> {
    use rayon::prelude::*;

    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let rank_row = |row_in: &[f64], row_out: &mut [f64], ordered: &mut Vec<(f64, usize)>| {
        ordered.clear();
        for (i, &v) in row_in.iter().enumerate() {
            if !v.is_nan() {
                ordered.push((v, i));
            }
        }
        let n = ordered.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            row_out[ordered[0].1] = 0.5;
            return;
        }
        ordered.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or_else(|| a.0.total_cmp(&b.0)));
        let denom = (n - 1) as f64;
        let mut start = 0;
        while start < n {
            let mut end = start + 1;
            while end < n && ordered[end].0 == ordered[start].0 {
                end += 1;
            }
            let less = start as f64;
            let equal = (end - start) as f64;
            let avg = less + (equal + 1.0) / 2.0;
            let rank = (avg - 1.0) / denom;
            for &(_, col) in &ordered[start..end] {
                row_out[col] = rank;
            }
            start = end;
        }
    };
    if n_rows * n_instr >= 100_000 && n_rows >= 8 {
        let data_ref: &[f64] = &data;
        out.par_chunks_mut(n_instr).enumerate().for_each_init(
            || Vec::with_capacity(n_instr),
            |ordered, (r, row_out)| {
                let row_in = &data_ref[r * n_instr..(r + 1) * n_instr];
                rank_row(row_in, row_out, ordered);
            },
        );
    } else {
        let mut ordered = Vec::with_capacity(n_instr);
        for (row_in, row_out) in data
            .chunks_exact(n_instr)
            .zip(out.chunks_exact_mut(n_instr))
        {
            rank_row(row_in, row_out, &mut ordered);
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Unified row-major O(N log N) `cs_rank_pct` (`rank_avg / N in (0, 1]`).
pub(crate) fn panel_cs_rank_pct(x: ArrayView2<'_, f64>) -> Array2<f64> {
    use rayon::prelude::*;

    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let rank_row = |row_in: &[f64], row_out: &mut [f64], ordered: &mut Vec<(f64, usize)>| {
        ordered.clear();
        for (i, &v) in row_in.iter().enumerate() {
            if !v.is_nan() {
                ordered.push((v, i));
            }
        }
        let n = ordered.len();
        if n == 0 {
            return;
        }
        ordered.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or_else(|| a.0.total_cmp(&b.0)));
        let n_f64 = n as f64;
        let mut start = 0;
        while start < n {
            let mut end = start + 1;
            while end < n && ordered[end].0 == ordered[start].0 {
                end += 1;
            }
            let less = start as f64;
            let equal = (end - start) as f64;
            let avg = less + (equal + 1.0) / 2.0;
            let rank = avg / n_f64;
            for &(_, col) in &ordered[start..end] {
                row_out[col] = rank;
            }
            start = end;
        }
    };
    if n_rows * n_instr >= 100_000 && n_rows >= 8 {
        let data_ref: &[f64] = &data;
        out.par_chunks_mut(n_instr).enumerate().for_each_init(
            || Vec::with_capacity(n_instr),
            |ordered, (r, row_out)| {
                let row_in = &data_ref[r * n_instr..(r + 1) * n_instr];
                rank_row(row_in, row_out, ordered);
            },
        );
    } else {
        let mut ordered = Vec::with_capacity(n_instr);
        for (row_in, row_out) in data
            .chunks_exact(n_instr)
            .zip(out.chunks_exact_mut(n_instr))
        {
            rank_row(row_in, row_out, &mut ordered);
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Unified row-major O(N log N) `cs_rank_min_percentile` (CR-105).
pub(crate) fn panel_cs_rank_min_percentile(x: ArrayView2<'_, f64>) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut ordered: Vec<(f64, usize)> = Vec::with_capacity(n_instr);
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        ordered.clear();
        for (i, &v) in row_in.iter().enumerate() {
            if !v.is_nan() {
                ordered.push((v, i));
            }
        }
        let n = ordered.len();
        if n == 0 {
            continue;
        }
        ordered.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or_else(|| a.0.total_cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        let n_f64 = n as f64;
        let mut start = 0;
        while start < n {
            let mut end = start + 1;
            while end < n && ordered[end].0 == ordered[start].0 {
                end += 1;
            }
            let rank = ((start + 1) as f64) / n_f64;
            for &(_, col) in &ordered[start..end] {
                row_out[col] = rank;
            }
            start = end;
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Unified row-major O(N) `cs_count` (AF-145).
pub(crate) fn panel_cs_count(x: ArrayView2<'_, f64>) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        let count = row_in.iter().filter(|v| v.is_finite()).count();
        if count == 0 {
            continue;
        }
        let count_f64 = count as f64;
        for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
            if v.is_finite() {
                *dst = count_f64;
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Unified row-major O(N log N) `cs_rank_desc` (AF-145).
pub(crate) fn panel_cs_rank_desc(x: ArrayView2<'_, f64>) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut ordered: Vec<(f64, usize)> = Vec::with_capacity(n_instr);
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        ordered.clear();
        for (i, &v) in row_in.iter().enumerate() {
            if v.is_finite() {
                let canon = if v == 0.0 { 0.0 } else { v };
                ordered.push((canon, i));
            }
        }
        if ordered.is_empty() {
            continue;
        }
        ordered.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut start = 0usize;
        for group in ordered.chunk_by(|a, b| a.0 == b.0) {
            let rank = (start + 1) as f64;
            for &(_, col) in group {
                if let Some(slot) = row_out.get_mut(col) {
                    *slot = rank;
                }
            }
            start += group.len();
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Unified row-major O(N log N) `cs_rank_band` (AF-145).
pub(crate) fn panel_cs_rank_band(x: ArrayView2<'_, f64>, lo: usize, hi: usize) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if lo == 0 || lo > hi {
        return shape_panel(n_rows, n_instr, out);
    }
    let data = contiguous_row_major(x);
    let mut ordered: Vec<(f64, usize)> = Vec::with_capacity(n_instr);
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        ordered.clear();
        for (i, &v) in row_in.iter().enumerate() {
            if v.is_finite() {
                let canon = if v == 0.0 { 0.0 } else { v };
                ordered.push((canon, i));
            }
        }
        if ordered.is_empty() {
            continue;
        }
        ordered.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut start = 0usize;
        for group in ordered.chunk_by(|a, b| a.0 == b.0) {
            let rank = start + 1;
            let indicator = if rank >= lo && rank <= hi { 1.0 } else { 0.0 };
            for &(_, col) in group {
                if let Some(slot) = row_out.get_mut(col) {
                    *slot = indicator;
                }
            }
            start += group.len();
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Unified row-major O(N log N) `cs_top_k` (AF-145).
pub(crate) fn panel_cs_top_k(x: ArrayView2<'_, f64>, k: usize) -> Array2<f64> {
    panel_cs_rank_band(x, 1, k)
}

/// Row-major Van der Waerden / Blom Rank-Gauss: `ndtri((avg_rank - 0.5) / N)`.
pub(crate) fn panel_cs_rank_gauss(x: ArrayView2<'_, f64>) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut order: Vec<(f64, usize)> = Vec::with_capacity(n_instr);
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        order.clear();
        for (i, &v) in row_in.iter().enumerate() {
            if v.is_finite() {
                order.push((if v == 0.0 { 0.0 } else { v }, i));
            }
        }
        let m = order.len();
        if m == 0 {
            continue;
        }
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let denom = m as f64;
        let mut i = 0usize;
        while i < m {
            let mut j = i + 1;
            while j < m && order[j].0.to_bits() == order[i].0.to_bits() {
                j += 1;
            }
            let p = (0.5 * ((i + j) as f64)) / denom;
            let z = alfars_finmath::norm_inv_scalar(p.clamp(1e-15, 1.0 - 1e-15));
            for &(_, asset) in &order[i..j] {
                row_out[asset] = z;
            }
            i = j;
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major cross-sectional empirical quantile winsorization `[q(lo), q(hi)]`.
pub(crate) fn panel_cs_winsorize_q(x: ArrayView2<'_, f64>, lo_q: f64, hi_q: f64) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if !lo_q.is_finite()
        || !hi_q.is_finite()
        || !(0.0..=1.0).contains(&lo_q)
        || !(0.0..=1.0).contains(&hi_q)
        || lo_q >= hi_q
    {
        return shape_panel(n_rows, n_instr, out);
    }
    let data = contiguous_row_major(x);
    let mut valid: Vec<f64> = Vec::with_capacity(n_instr);
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        valid.clear();
        for &v in row_in {
            if v.is_finite() {
                valid.push(v);
            }
        }
        if valid.is_empty() {
            continue;
        }
        valid.sort_by(f64::total_cmp);
        let lo = sorted_quantile(&valid, lo_q);
        let hi = sorted_quantile(&valid, hi_q);
        for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
            if v.is_finite() {
                *dst = v.clamp(lo, hi);
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major cross-sectional scaled-MAD winsorization
/// `[median - k * 1.4826 * MAD, median + k * 1.4826 * MAD]`.
pub(crate) fn panel_cs_winsorize_mad(x: ArrayView2<'_, f64>, k: f64) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if !k.is_finite() || k < 0.0 {
        return shape_panel(n_rows, n_instr, out);
    }
    let data = contiguous_row_major(x);
    let mut valid: Vec<f64> = Vec::with_capacity(n_instr);
    let mut abs_dev: Vec<f64> = Vec::with_capacity(n_instr);
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        valid.clear();
        for &v in row_in {
            if v.is_finite() {
                valid.push(v);
            }
        }
        if valid.is_empty() {
            continue;
        }
        valid.sort_by(f64::total_cmp);
        let med = sorted_quantile(&valid, 0.5);
        abs_dev.clear();
        abs_dev.extend(valid.iter().map(|&v| (v - med).abs()));
        abs_dev.sort_by(f64::total_cmp);
        let mad = sorted_quantile(&abs_dev, 0.5);
        let half = k * MAD_NORMAL_SCALE * mad;
        let lo = med - half;
        let hi = med + half;
        for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
            if v.is_finite() {
                *dst = if mad > 0.0 { v.clamp(lo, hi) } else { v };
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major cross-sectional demeaning `x - cs_mean(x)`.
pub(crate) fn panel_cs_demean(x: ArrayView2<'_, f64>) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for &v in row_in {
            if v.is_finite() {
                sum += v;
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let mean = sum / (count as f64);
        for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
            if v.is_finite() {
                *dst = v - mean;
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major cross-sectional affine-invariant range scaling `(x - mean) / (max - min)`.
pub(crate) fn panel_cs_scale(x: ArrayView2<'_, f64>) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut valid: Vec<f64> = Vec::with_capacity(n_instr);
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        valid.clear();
        for &v in row_in {
            if !v.is_nan() {
                valid.push(v);
            }
        }
        if valid.is_empty() {
            continue;
        }
        let (normalized, difference_scale, _) = normalized_centered(&valid);
        let mean = normalized.iter().sum::<f64>() / normalized.len() as f64;
        let lo = normalized.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = normalized.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let range = hi - lo;
        let mut valid_index = 0;
        for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
            if v.is_nan() {
                continue;
            }
            *dst = if difference_scale == 0.0 || range == 0.0 {
                0.0
            } else {
                (normalized[valid_index] - mean) / range
            };
            valid_index += 1;
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major cross-sectional exact-moment Z-score (`ddof=1`).
pub(crate) fn panel_cs_zscore(x: ArrayView2<'_, f64>) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut valid: Vec<f64> = Vec::with_capacity(n_instr);
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        valid.clear();
        for &v in row_in {
            if !v.is_nan() {
                valid.push(v);
            }
        }
        if valid.len() < 2 {
            continue;
        }
        if valid.iter().all(|value| value.is_finite()) {
            let moments = finite_moments(&valid);
            let dispersion = moments.centered_numerator();
            if dispersion.is_zero() {
                continue;
            }
            let count = BigUint::from(valid.len());
            let denominator = &count * &dispersion;
            let count_integer = BigInt::from(valid.len());
            let mut valid_index = 0;
            for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
                if v.is_nan() {
                    continue;
                }
                let value = finite_binary_integer(valid[valid_index]);
                let centered = &count_integer * value - &moments.sum;
                if centered.is_zero() {
                    *dst = 0.0;
                } else {
                    let numerator = centered.magnitude()
                        * centered.magnitude()
                        * BigUint::from(valid.len() - 1);
                    *dst = rounded_f64_from_big_sqrt_ratio(
                        &numerator,
                        &denominator,
                        0,
                        centered.is_negative(),
                    );
                }
                valid_index += 1;
            }
            continue;
        }
        let (normalized, difference_scale, _) = normalized_centered(&valid);
        if difference_scale == 0.0 {
            continue;
        }
        let mean = normalized.iter().sum::<f64>() / normalized.len() as f64;
        let sd = nanstd(&normalized);
        if sd.is_nan() || sd == 0.0 {
            continue;
        }
        let mut valid_index = 0;
        for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
            if !v.is_nan() {
                *dst = (normalized[valid_index] - mean) / sd;
                valid_index += 1;
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major affine-equivariant sigma winsorization preserving unclamped inputs bit-for-bit.
pub(crate) fn panel_cs_winsor(x: ArrayView2<'_, f64>, n_sigma: f64) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if !n_sigma.is_finite() || n_sigma < 0.0 {
        return shape_panel(n_rows, n_instr, out);
    }
    let data = contiguous_row_major(x);
    let mut valid: Vec<f64> = Vec::with_capacity(n_instr);
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        valid.clear();
        for &v in row_in {
            if !v.is_nan() {
                valid.push(v);
            }
        }
        if valid.len() < 2 {
            continue;
        }
        let reference = valid[0];
        let (normalized, difference_scale, coordinate_scale) = normalized_centered(&valid);
        if normalized.iter().any(|value| !value.is_finite())
            || !difference_scale.is_finite()
            || !coordinate_scale.is_finite()
        {
            continue;
        }
        let mean = normalized.iter().sum::<f64>() / normalized.len() as f64;
        let sd = nanstd(&normalized);
        if sd.is_nan() {
            continue;
        }
        let lo = mean - n_sigma * sd;
        let hi = mean + n_sigma * sd;
        if lo.is_nan() || hi.is_nan() || lo > hi {
            continue;
        }
        let mut valid_index = 0;
        for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
            if v.is_nan() {
                continue;
            }
            let coordinate = normalized[valid_index];
            let clamped = coordinate.clamp(lo, hi);
            *dst = if clamped == coordinate || difference_scale == 0.0 {
                v
            } else if coordinate_scale == 1.0 {
                clamped.mul_add(difference_scale, reference)
            } else {
                clamped.mul_add(difference_scale, reference / coordinate_scale) * coordinate_scale
            };
            valid_index += 1;
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major log-cap cross-sectional OLS neutralization `x ~ 1 + ln(cap)`.
pub(crate) fn panel_cs_cap_neu(x: ArrayView2<'_, f64>, cap: ArrayView2<'_, f64>) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if cap.dim() != (n_rows, n_instr) {
        return shape_panel(n_rows, n_instr, out);
    }
    let data_x = contiguous_row_major(x);
    let data_cap = contiguous_row_major(cap);
    let mut lx: Vec<f64> = Vec::with_capacity(n_instr);
    let mut ly: Vec<f64> = Vec::with_capacity(n_instr);
    for ((row_x, row_cap), row_out) in data_x
        .chunks_exact(n_instr)
        .zip(data_cap.chunks_exact(n_instr))
        .zip(out.chunks_exact_mut(n_instr))
    {
        lx.clear();
        ly.clear();
        for (&xv, &cv) in row_x.iter().zip(row_cap.iter()) {
            if xv.is_finite() && cv.is_finite() && cv > 0.0 {
                lx.push(cv.ln());
                ly.push(xv);
            }
        }
        if ly.len() < 2 {
            continue;
        }
        let mx = lx.iter().sum::<f64>() / lx.len() as f64;
        let fit = |values: &[f64]| {
            let my = values.iter().sum::<f64>() / values.len() as f64;
            let mut sxy = 0.0;
            let mut sxx = 0.0;
            for (a, b) in lx.iter().zip(values) {
                sxy += (a - mx) * (b - my);
                sxx += (a - mx) * (a - mx);
            }
            let beta = if sxx == 0.0 { 0.0 } else { sxy / sxx };
            let alpha = my - beta * mx;
            (beta, alpha)
        };
        let (normalized, difference_scale, coordinate_scale) = normalized_centered(&ly);
        let (beta, alpha) = if difference_scale == 0.0 {
            (0.0, 0.0)
        } else {
            fit(&normalized)
        };
        let mut fit_index = 0;
        for (dst, (&xv, &cv)) in row_out.iter_mut().zip(row_x.iter().zip(row_cap.iter())) {
            if xv.is_finite() && cv.is_finite() && cv > 0.0 {
                let pred = alpha + beta * cv.ln();
                let residual = normalized[fit_index] - pred;
                *dst = if residual == 0.0 || difference_scale == 0.0 {
                    0.0
                } else {
                    finite_product(&[residual, difference_scale, coordinate_scale])
                };
                fit_index += 1;
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum CsAgg {
    Mean,
    Sum,
    Max,
    Min,
    Median,
    Quantile(f64),
}

/// Row-major cross-sectional scalar broadcast (`cs_mean/sum/max/min/median/quantile`).
pub(crate) fn panel_cs_aggregate(x: ArrayView2<'_, f64>, kind: CsAgg) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        let v = match kind {
            CsAgg::Mean => nanmean(row_in),
            CsAgg::Sum => nansum(row_in),
            CsAgg::Max => nanmax(row_in),
            CsAgg::Min => nanmin(row_in),
            CsAgg::Median => nanmedian(row_in),
            CsAgg::Quantile(q) => nanquantile(row_in, q),
        };
        row_out.fill(v);
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major static neighbor-graph weighted aggregation (`cs_neighbor_agg`).
pub(crate) fn panel_cs_neighbor_agg_weights(
    x: ArrayView2<'_, f64>,
    weights: &[(usize, usize, f64)],
) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut num = vec![0.0_f64; n_instr];
    let mut den = vec![0.0_f64; n_instr];
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        num.fill(0.0);
        den.fill(0.0);
        for &(src, j, w) in weights {
            if src >= n_instr || j >= n_instr || j == src {
                continue;
            }
            let v = row_in[j];
            if !v.is_nan() {
                num[src] += w * v;
                den[src] += w;
            }
        }
        for ((dst, &n_val), &d_val) in row_out.iter_mut().zip(num.iter()).zip(den.iter()) {
            if d_val > 0.0 {
                *dst = n_val / d_val;
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major daily cross-sectional standard deviation (`ddof` in `{0, 1}`), broadcast per row.
pub(crate) fn panel_cs_std(x: ArrayView2<'_, f64>, ddof: usize) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if ddof > 1 {
        return shape_panel(n_rows, n_instr, out);
    }
    let data = contiguous_row_major(x);
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for &v in row_in {
            if v.is_finite() {
                sum += v;
                cnt += 1;
            }
        }
        if cnt <= ddof {
            continue;
        }
        let mean = sum / (cnt as f64);
        let mut m2 = 0.0_f64;
        for &v in row_in {
            if v.is_finite() {
                let d = v - mean;
                m2 += d * d;
            }
        }
        let var = (m2 / ((cnt - ddof) as f64)).max(0.0);
        if var.is_finite() {
            row_out.fill(var.sqrt());
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major daily cross-sectional weighted mean over jointly finite pairs with `w > 0.0`.
pub(crate) fn panel_cs_wmean(x: ArrayView2<'_, f64>, w: ArrayView2<'_, f64>) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if w.dim() != (n_rows, n_instr) {
        return shape_panel(n_rows, n_instr, out);
    }
    let data_x = contiguous_row_major(x);
    let data_w = contiguous_row_major(w);
    for ((row_x, row_w), row_out) in data_x
        .chunks_exact(n_instr)
        .zip(data_w.chunks_exact(n_instr))
        .zip(out.chunks_exact_mut(n_instr))
    {
        let mut sum_w = 0.0_f64;
        let mut sum_wx = 0.0_f64;
        for (&xv, &wv) in row_x.iter().zip(row_w.iter()) {
            if xv.is_finite() && wv.is_finite() && wv > 0.0 {
                sum_w += wv;
                sum_wx += wv * xv;
            }
        }
        if sum_w > 0.0 && sum_w.is_finite() {
            let wm = sum_wx / sum_w;
            if wm.is_finite() {
                row_out.fill(wm);
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Row-major equal-frequency cross-sectional bucket assignment in `1.0 ..= k as f64` (`k >= 2`),
/// unified directly onto exact `u128` `cs_qcut` (+1 offset).
pub(crate) fn panel_cs_qbucket(x: ArrayView2<'_, f64>, k: usize) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if k < 2 {
        return shape_panel(n_rows, n_instr, out);
    }
    let data = contiguous_row_major(x);
    let mut row_opt: Vec<Option<f64>> = Vec::with_capacity(n_instr);
    for (row_in, row_out) in data
        .chunks_exact(n_instr)
        .zip(out.chunks_exact_mut(n_instr))
    {
        row_opt.clear();
        row_opt.extend(row_in.iter().map(|&v| v.is_finite().then_some(v)));
        if let Ok(labels) = cs_qcut(&row_opt, k) {
            for (dst, label) in row_out.iter_mut().zip(labels) {
                if let Some(b) = label {
                    *dst = (b + 1) as f64;
                }
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_panel_bits_eq(a: &Array2<f64>, b: &Array2<f64>, label: &str) {
        assert_eq!(a.dim(), b.dim(), "{label}: shape mismatch");
        for ((r, c), &va) in a.indexed_iter() {
            let vb = b[[r, c]];
            if va.is_nan() && vb.is_nan() {
                continue;
            }
            assert_eq!(
                va.to_bits(),
                vb.to_bits(),
                "{label} mismatch at ({r},{c}): {va:?} ({:#x}) vs {vb:?} ({:#x})",
                va.to_bits(),
                vb.to_bits()
            );
        }
    }

    #[test]
    fn panel_cs_rank_and_min_percentile_ties_signed_zero_and_strided_parity() {
        let rows_data = [
            [1.0, 2.0, 2.0, f64::NAN, -0.0, 0.0, 5.0],
            [
                f64::NAN,
                f64::NAN,
                3.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
            [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
            [-5.0, 1.0, -5.0, 2.0, 3.0, 2.0, 9.0],
            [f64::NAN; 7],
        ];
        let mut mat = Array2::zeros((5, 7));
        for r in 0..5 {
            for c in 0..7 {
                mat[[r, c]] = rows_data[r][c];
            }
        }
        let rk = panel_cs_rank(mat.view());
        let mp = panel_cs_rank_min_percentile(mat.view());
        let pct = panel_cs_rank_pct(mat.view());

        // Row 0 sorted non-NaN (6 values): -0.0, 0.0, 1.0, 2.0, 2.0, 5.0
        // Average 1-based ranks: 1.5, 1.5, 3, 4.5, 4.5, 6 -> (avg-1)/5
        assert_eq!(rk[[0, 4]], 0.1);
        assert_eq!(rk[[0, 5]], 0.1);
        assert_eq!(rk[[0, 0]], 0.4);
        assert_eq!(rk[[0, 1]], 0.7);
        assert_eq!(rk[[0, 2]], 0.7);
        assert_eq!(rk[[0, 6]], 1.0);
        assert!(rk[[0, 3]].is_nan());
        // Row 1 singleton -> 0.5 for cs_rank, 1.0 for cs_rank_pct & min_percentile
        assert_eq!(rk[[1, 2]], 0.5);
        assert_eq!(pct[[1, 2]], 1.0);
        assert_eq!(mp[[1, 2]], 1.0);
        // Row 2 all-tied -> 0.5 for cs_rank, 1/7 for min_percentile
        for c in 0..7 {
            assert_eq!(rk[[2, c]], 0.5);
            assert_eq!(mp[[2, c]].to_bits(), (1.0_f64 / 7.0).to_bits());
        }
        // Row 4 all-NaN -> all NaN
        for c in 0..7 {
            assert!(rk[[4, c]].is_nan());
            assert!(mp[[4, c]].is_nan());
        }

        // Strided (transposed-back) view produces bit-exact results.
        let mat_t = mat.t().as_standard_layout().to_owned();
        let strided = mat_t.t();
        assert!(strided.as_slice().is_none());
        assert_panel_bits_eq(&rk, &panel_cs_rank(strided), "cs_rank strided");
        assert_panel_bits_eq(&pct, &panel_cs_rank_pct(strided), "cs_rank_pct strided");
        assert_panel_bits_eq(
            &mp,
            &panel_cs_rank_min_percentile(strided),
            "cs_rank_min_percentile strided",
        );
    }

    #[test]
    fn af145_panel_cs_count_rank_desc_band_top_k_contiguous_and_strided() {
        let mat = Array2::from_shape_vec(
            (3, 5),
            vec![
                100.0,
                100.0,
                90.0,
                f64::NAN,
                80.0,
                -0.0,
                0.0,
                f64::NAN,
                f64::NAN,
                50.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
        )
        .unwrap();
        let cnt = panel_cs_count(mat.view());
        let desc = panel_cs_rank_desc(mat.view());
        let band = panel_cs_rank_band(mat.view(), 2, 3);
        let topk = panel_cs_top_k(mat.view(), 2);

        assert_eq!(cnt[[0, 0]], 4.0);
        assert!(cnt[[0, 3]].is_nan());
        assert_eq!(cnt[[1, 0]], 3.0);
        assert!(cnt[[2, 0]].is_nan());

        assert_eq!(desc[[0, 0]], 1.0);
        assert_eq!(desc[[0, 1]], 1.0);
        assert_eq!(desc[[0, 2]], 3.0);
        assert_eq!(desc[[0, 4]], 4.0);
        assert_eq!(desc[[1, 4]], 1.0);
        assert_eq!(desc[[1, 0]], 2.0);
        assert_eq!(desc[[1, 1]], 2.0);

        assert_eq!(band[[0, 0]], 0.0);
        assert_eq!(band[[0, 2]], 1.0);
        assert_eq!(band[[1, 0]], 1.0);
        assert_eq!(band[[1, 4]], 0.0);

        assert_eq!(topk[[0, 0]], 1.0);
        assert_eq!(topk[[0, 1]], 1.0);
        assert_eq!(topk[[0, 2]], 0.0);

        let mat_t = mat.t().as_standard_layout().to_owned();
        let strided = mat_t.t();
        assert!(strided.as_slice().is_none());
        assert_panel_bits_eq(&cnt, &panel_cs_count(strided), "cs_count strided");
        assert_panel_bits_eq(&desc, &panel_cs_rank_desc(strided), "cs_rank_desc strided");
        assert_panel_bits_eq(
            &band,
            &panel_cs_rank_band(strided, 2, 3),
            "cs_rank_band strided",
        );
        assert_panel_bits_eq(&topk, &panel_cs_top_k(strided, 2), "cs_top_k strided");
    }

    #[test]
    fn panel_cs_exact_moments_extremes_cap_neu_and_aggregates() {
        let zscore = panel_cs_zscore(
            Array2::from_shape_vec((1, 4), vec![-1.0, 0.0, 1.0, 4.0])
                .unwrap()
                .view(),
        );
        assert_eq!(zscore[[0, 0]].to_bits(), 0xbfed_a051_7950_1504);
        assert_eq!(zscore[[0, 1]].to_bits(), 0xbfdd_a051_7950_1504);

        let tiny = 1.0e-308_f64;
        let next_down = f64::from_bits(tiny.to_bits() - 1);

        let scaled = panel_cs_scale(
            Array2::from_shape_vec((1, 2), vec![-1.0e308, 1.0e308])
                .unwrap()
                .view(),
        );
        assert_eq!(scaled[[0, 0]], -0.5);
        assert_eq!(scaled[[0, 1]], 0.5);
        let tiny_scaled = panel_cs_scale(
            Array2::from_shape_vec((1, 2), vec![tiny, next_down])
                .unwrap()
                .view(),
        );
        assert_eq!(tiny_scaled[[0, 0]], 0.5);
        assert_eq!(tiny_scaled[[0, 1]], -0.5);

        let expected = 1.0 / 2.0_f64.sqrt();
        let max_z = panel_cs_zscore(
            Array2::from_shape_vec((1, 2), vec![f64::MAX, f64::MAX / 2.0])
                .unwrap()
                .view(),
        );
        assert!((max_z[[0, 0]] - expected).abs() <= 4.0 * f64::EPSILON);
        assert!((max_z[[0, 1]] + expected).abs() <= 4.0 * f64::EPSILON);
        let tiny_z = panel_cs_zscore(
            Array2::from_shape_vec((1, 2), vec![tiny, next_down])
                .unwrap()
                .view(),
        );
        assert!((tiny_z[[0, 0]] - expected).abs() <= 4.0 * f64::EPSILON);
        assert!((tiny_z[[0, 1]] + expected).abs() <= 4.0 * f64::EPSILON);

        let winsor = panel_cs_winsor(
            Array2::from_shape_vec((1, 2), vec![f64::MAX, f64::MAX])
                .unwrap()
                .view(),
            3.0,
        );
        assert_eq!(winsor[[0, 0]], f64::MAX);
        assert_eq!(winsor[[0, 1]], f64::MAX);
        let tiny_winsor = panel_cs_winsor(
            Array2::from_shape_vec((1, 2), vec![tiny, next_down])
                .unwrap()
                .view(),
            0.5,
        );
        assert_eq!(tiny_winsor[[0, 0]], tiny);
        assert_eq!(tiny_winsor[[0, 1]], next_down);

        let cap_panel = Array2::from_shape_vec((1, 2), vec![1.0, std::f64::consts::E]).unwrap();
        let res_max = panel_cs_cap_neu(
            Array2::from_shape_vec((1, 2), vec![f64::MAX, f64::MAX])
                .unwrap()
                .view(),
            cap_panel.view(),
        );
        assert_eq!(res_max[[0, 0]], 0.0);
        assert_eq!(res_max[[0, 1]], 0.0);
        let res_tiny = panel_cs_cap_neu(
            Array2::from_shape_vec((1, 2), vec![tiny, next_down])
                .unwrap()
                .view(),
            cap_panel.view(),
        );
        assert_eq!(res_tiny[[0, 0]], 0.0);
        assert_eq!(res_tiny[[0, 1]], 0.0);

        // Cap neutralization excludes non-positive/non-finite caps and non-finite inputs.
        let x_excl = Array2::from_shape_vec(
            (1, 9),
            vec![1.0, 3.0, 5.0, 7.0, 8.0, f64::INFINITY, f64::NAN, 9.0, 10.0],
        )
        .unwrap();
        let cap_excl = Array2::from_shape_vec(
            (1, 9),
            vec![2.0, 2.0, 2.0, 0.0, -1.0, 2.0, 2.0, f64::INFINITY, f64::NAN],
        )
        .unwrap();
        let resid = panel_cs_cap_neu(x_excl.view(), cap_excl.view());
        assert_eq!(resid[[0, 0]], -2.0);
        assert_eq!(resid[[0, 1]], 0.0);
        assert_eq!(resid[[0, 2]], 2.0);
        for c in 3..9 {
            assert!(resid[[0, c]].is_nan());
        }

        // Cross-section aggregates broadcast over missing cells.
        let agg_in = Array2::from_shape_vec(
            (2, 3),
            vec![1.0, f64::NAN, 3.0, f64::NAN, f64::NAN, f64::NAN],
        )
        .unwrap();
        for (kind, expected_v) in [
            (CsAgg::Mean, 2.0),
            (CsAgg::Sum, 4.0),
            (CsAgg::Max, 3.0),
            (CsAgg::Min, 1.0),
            (CsAgg::Median, 2.0),
            (CsAgg::Quantile(0.25), 1.5),
        ] {
            let agg = panel_cs_aggregate(agg_in.view(), kind);
            for c in 0..3 {
                assert_eq!(agg[[0, c]], expected_v);
                assert!(agg[[1, c]].is_nan());
            }
        }
    }

    #[test]
    fn af005_cs_regresi_f64_exact_quadratic_residual() {
        let y_cs = [1.0, 2.0, 5.0, 10.0, 17.0, f64::NAN];
        let x1 = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let x2 = [0.0, 1.0, 4.0, 9.0, 16.0, 25.0];
        let res = cs_regresi_f64(&y_cs, &[&x1, &x2], None);
        for r in &res[..5] {
            assert!(r.abs() < 1e-11, "exact quadratic fit residual={r}");
        }
        assert!(res[5].is_nan());
    }

    #[test]
    fn expr_kernel_cs_rank_ties_and_participation_hand_values() {
        let panel = Array2::from_shape_vec((1, 4), vec![1.0, 2.0, 2.0, 4.0]).unwrap();
        let ranked = panel_cs_rank(panel.view());
        assert_eq!(ranked[[0, 0]], 0.0);
        assert_eq!(ranked[[0, 1]], 0.5);
        assert_eq!(ranked[[0, 2]], 0.5);
        assert_eq!(ranked[[0, 3]], 1.0);

        let with_missing =
            Array2::from_shape_vec((1, 5), vec![1.0, f64::NAN, 2.0, 2.0, 4.0]).unwrap();
        let ranked = panel_cs_rank(with_missing.view());
        assert!(ranked[[0, 1]].is_nan());
        assert_eq!(ranked[[0, 0]], 0.0);
        assert_eq!(ranked[[0, 2]], 0.5);
        assert_eq!(ranked[[0, 3]], 0.5);
        assert_eq!(ranked[[0, 4]], 1.0);

        let single = Array2::from_shape_vec((1, 1), vec![9.0]).unwrap();
        assert_eq!(panel_cs_rank(single.view())[[0, 0]], 0.5);
    }

    #[test]
    fn expr_cs_qcut_alpha_parity() {
        // alpha.py parity (I-30): average ranks, missing removed, labels
        // floor((rank-1)*bins/count) clipped.
        let x = vec![Some(3.0), None, Some(1.0), Some(2.0), Some(3.0), None];
        // Values: 1,2,3,3 -> ranks (avg): 1, 2, 3.5, 3.5; count = 4.
        // labels: 1 -> floor(0*3/4)=0; 2 -> floor(1*3/4)=0; 3s -> floor(2.5*3/4)=floor(1.875)=1.
        let labels = cs_qcut(&x, 3).unwrap();
        assert_eq!(labels, vec![Some(1), None, Some(0), Some(0), Some(1), None]);
        // All-missing cross-section -> all None, not an error.
        assert_eq!(cs_qcut(&[None, None], 5).unwrap(), vec![None, None]);
        // bins < 2 -> Err.
        assert!(cs_qcut(&[Some(1.0)], 1).is_err());
        // Determinism: same input twice.
        assert_eq!(cs_qcut(&x, 3).unwrap(), cs_qcut(&x, 3).unwrap());
    }

    #[test]
    fn expr_cs_qcut_large_bin_formula_is_exact() {
        // Pure mathematical carrier.  `2^53 + 1` is the first integer that
        // cannot be represented exactly as f64; the frozen rank formula is
        // nevertheless an integer-rational definition and must not lose a
        // label unit through a floating-point bins conversion.
        let bins = (1usize << 53) + 1;
        assert_eq!(
            cs_qcut(&[Some(1.0), Some(2.0), Some(3.0)], bins).unwrap(),
            vec![
                Some(0),
                Some(3_002_399_751_580_331),
                Some(6_004_799_503_160_662),
            ]
        );
    }

    #[test]
    fn expr_cs_qcut_rejects_nonfinite_present_math_values() {
        // Pure mathematical input: present non-finite values are not missing
        // observations and must never acquire an order-dependent rank.
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                cs_qcut(&[Some(1.0), Some(value)], 2),
                Err(FactorError::Numerical { .. })
            ));
        }
    }

    #[test]
    fn rank_gauss_van_der_waerden_0_ulp_parity_with_ml_bundle() {
        // Exact 5-element symmetric case locked by `alfars-lab::ml_bundle`:
        // p_k = k / (m + 1) = {1/6, 2/6, 3/6, 4/6, 5/6}.
        let mut row = [1.0, 2.0, 3.0, 4.0, 5.0];
        standardize_row_in_place(
            &mut row,
            CsStandardizeMode::RankGaussVanDerWaerden {
                singleton_zero: true,
            },
            None,
        );
        for (idx, expected_p) in [1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0]
            .into_iter()
            .enumerate()
        {
            let expected = alfars_finmath::norm_inv_scalar(expected_p);
            assert_eq!(row[idx].to_bits(), expected.to_bits());
        }

        // Ties, -0.0 canonicalization, and non-finite exclusion:
        // finite values sorted: [-0.0 == 0.0, 0.0, 5.0] => m = 3
        // tie group i=0, j=2 => avg_rank_1based = 0.5 * (0 + 1 + 2) = 1.5 => p = 1.5 / 4.0 = 0.375
        // single i=2, j=3 => avg_rank_1based = 0.5 * (2 + 1 + 3) = 3.0 => p = 3.0 / 4.0 = 0.75
        let mut tied = [-0.0, f64::NAN, 5.0, 0.0, f64::INFINITY];
        standardize_row_in_place(
            &mut tied,
            CsStandardizeMode::RankGaussVanDerWaerden {
                singleton_zero: true,
            },
            None,
        );
        assert_eq!(
            tied[0].to_bits(),
            alfars_finmath::norm_inv_scalar(0.375).to_bits()
        );
        assert_eq!(tied[0].to_bits(), tied[3].to_bits());
        assert_eq!(
            tied[2].to_bits(),
            alfars_finmath::norm_inv_scalar(0.75).to_bits()
        );
        assert!(tied[1].is_nan());
        assert!(tied[4].is_nan());

        // Singleton behavior for both singleton_zero flags.
        let mut s_zero = [42.0, f64::NAN];
        standardize_row_in_place(
            &mut s_zero,
            CsStandardizeMode::RankGaussVanDerWaerden {
                singleton_zero: true,
            },
            None,
        );
        assert_eq!(s_zero[0].to_bits(), 0.0_f64.to_bits());
        assert!(s_zero[1].is_nan());

        let mut s_nan = [42.0];
        standardize_row_in_place(
            &mut s_nan,
            CsStandardizeMode::RankGaussVanDerWaerden {
                singleton_zero: false,
            },
            None,
        );
        assert!(s_nan[0].is_nan());
    }
}
