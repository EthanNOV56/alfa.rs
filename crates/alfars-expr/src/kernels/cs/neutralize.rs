//! Cross-sectional FWL OLS basis, paired/multi-factor regression, and market-cap neutralization.

use ndarray::{Array2, ArrayView2};
use num_bigint::{BigInt, BigUint};
use num_traits::Zero;

use crate::error::FactorError;
use crate::kernels::contiguous_row_major;
use crate::kernels::ts::finite_product;
use crate::numerics::exact::{
    ExactDyadicBivariateMoments, finite_binary_integer, rounded_f64_from_big_ratio,
};

use super::transform::{normalized_centered, shape_panel};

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

/// Per-date cross-sectional Frisch-Waugh-Lovell (FWL) orthogonalization of `y` against
/// categorical `group_key` indicators and arbitrary continuous covariates `xs` (`cs_orth`).
///
/// Reuses [`FwlRowBasis`] (exact two-pass weighted Modified Gram-Schmidt after within-group
/// demeaning), gracefully skipping zero-variance/collinear covariates and mapping assets with
/// non-finite `y`, `group_key`, or any covariate to `NaN`.
pub(crate) fn cs_orth_f64(y: &[f64], group_key: &[f64], covariates: &[&[f64]]) -> Vec<f64> {
    let n = y.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || group_key.len() != n || covariates.iter().any(|c| c.len() != n) {
        return out;
    }

    let mut active_idx: Vec<usize> = Vec::with_capacity(n);
    let mut active_vals: Vec<f64> = Vec::with_capacity(n);
    let mut group_map: std::collections::BTreeMap<u64, usize> = std::collections::BTreeMap::new();
    let mut group_ids: Vec<Option<usize>> = vec![None; n];

    for i in 0..n {
        let yi = y[i];
        if !yi.is_finite() {
            continue;
        }
        active_idx.push(i);
        active_vals.push(yi);
        let gi = group_key[i];
        if gi.is_finite() {
            // Canonicalize -0.0 -> +0.0 before bucketing by exact IEEE-754 bits.
            let bits = (if gi == 0.0 { 0.0_f64 } else { gi }).to_bits();
            let next_id = group_map.len();
            let bucket = *group_map.entry(bits).or_insert(next_id);
            group_ids[i] = Some(bucket);
        }
    }

    if active_idx.is_empty() || group_map.is_empty() {
        return out;
    }

    let basis = FwlRowBasis::build(
        &active_idx,
        Some(&group_ids),
        group_map.len(),
        false,
        None,
        covariates,
    );
    let (residuals, _) = basis.project(&active_vals);
    for (&asset_i, &res) in basis.reg_assets().iter().zip(residuals.iter()) {
        if res.is_finite() {
            out[asset_i] = res;
        }
    }
    out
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
