//! Pure cross-sectional numeric kernels (ADR-010; zero `alfars-data` coupling).
//!
//! Houses:
//! - Stateless cross-sectional row preprocessing kernels (`sorted_quantile`,
//!   `winsorize_row_in_place`, `standardize_row_in_place`, `FwlRowBasis`),
//!   unifying all workspace CS row transform stacks with bit-exact parity.
//! - The authoritative exact `u128` 0-based quantile binning engine (`cs_qcut`),
//!   consumed by DSL `cs_qbucket` (+1 offset), `legacy::qcut`, and external callers.

use crate::error::FactorError;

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
    /// Van der Waerden / Blom Rank-Gauss: `alfars_finmath::norm_inv_scalar(p.clamp(1e-15, 1.0 - 1e-15))`
    /// where `p = (avg_rank_0based + 0.5) / m`. When `m == 1`: emits `0.0` if `singleton_zero`, else `f64::NAN`.
    RankGauss { singleton_zero: bool },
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
        | CsStandardizeMode::RankGauss { singleton_zero } => {
            let is_rank_gauss = matches!(mode, CsStandardizeMode::RankGauss { .. });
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
                let val = if is_rank_gauss {
                    let p = (0.5 * ((i + j) as f64)) / (m as f64);
                    alfars_finmath::norm_inv_scalar(p.clamp(1e-15, 1.0 - 1e-15))
                } else {
                    let avg = 0.5 * ((i + j - 1) as f64);
                    let frac = avg / ((m - 1) as f64);
                    rank_lo + (rank_hi - rank_lo) * frac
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
