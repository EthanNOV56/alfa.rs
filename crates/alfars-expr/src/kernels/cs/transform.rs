//! Cross-sectional row transforms, winsorization, standardization, rank, and quantile transforms.

use ndarray::{Array2, ArrayView2};
use num_bigint::{BigInt, BigUint};
use num_traits::{Signed, Zero};

use crate::kernels::ts::nanstd;
use crate::kernels::{allow_inner_parallelism, contiguous_row_major};
use crate::numerics::dd::{DD_UNIT, Dd, SAFE_MAX, SAFE_MIN, certify_f64};
use crate::numerics::exact::{
    finite_binary_integer, finite_moments, rounded_f64_from_big_sqrt_ratio,
};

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
    let mut scratch = Vec::new();
    standardize_row_in_place_with_scratch(row, mode, scale_override, &mut scratch);
}

/// Apply cross-sectional standardization in place reusing caller-owned rank sort scratch
/// to eliminate per-row heap allocations in multi-date synthesis loops.
pub fn standardize_row_in_place_with_scratch(
    row: &mut [f64],
    mode: CsStandardizeMode,
    scale_override: Option<f64>,
    order: &mut Vec<(f64, usize)>,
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
            order.clear();
            if order.capacity() < row.len() {
                order.reserve(row.len() - order.capacity());
            }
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
                    for &(_, idx) in order.iter() {
                        row[idx] = 0.0;
                    }
                    return;
                }
            }
            order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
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

#[inline]
pub(super) fn shape_panel(n_rows: usize, n_instr: usize, out: Vec<f64>) -> Array2<f64> {
    Array2::from_shape_vec((n_rows, n_instr), out)
        .unwrap_or_else(|_| Array2::from_elem((n_rows, n_instr), f64::NAN))
}

pub(super) fn normalized_centered(values: &[f64]) -> (Vec<f64>, f64, f64) {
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
        ordered
            .sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or_else(|| a.0.total_cmp(&b.0)));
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
    if n_rows * n_instr >= 100_000 && n_rows >= 8 && allow_inner_parallelism() {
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
        ordered
            .sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or_else(|| a.0.total_cmp(&b.0)));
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
    if n_rows * n_instr >= 100_000 && n_rows >= 8 && allow_inner_parallelism() {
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
        ordered
            .sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or_else(|| a.0.total_cmp(&b.0)));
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

fn cs_zscore_row(row_in: &[f64], row_out: &mut [f64], valid_buf: &mut Vec<f64>) {
    let mut n = 0_usize;
    let mut all_finite = true;
    let mut sx = Dd::zero();
    let mut cum_ax = 0.0_f64;
    let mut first_val = 0.0_f64;
    let mut all_equal = true;

    for &v in row_in {
        if !v.is_nan() {
            if !v.is_finite() {
                all_finite = false;
            } else {
                if n == 0 {
                    first_val = v;
                } else if v != first_val {
                    all_equal = false;
                }
                sx = sx.add_f64(v);
                cum_ax += v.abs();
            }
            n += 1;
        }
    }
    if n < 2 {
        return;
    }
    if all_finite {
        if all_equal {
            // Exact dispersion == 0 -> all NaN (row_out is pre-filled with NaN).
            return;
        }
        let nf = n as f64;
        let n_unit = (nf + 1.0) * DD_UNIT;
        let mean_dd = sx.div_f64(nf);
        let err_mean = (cum_ax * n_unit + sx.hi.abs() * (2.0 * DD_UNIT)) / nf;
        let mean_ok = mean_dd.hi.is_finite()
            && mean_dd.lo.is_finite()
            && err_mean.is_finite()
            && mean_dd.hi.abs() <= SAFE_MAX;
        let mut certified_sd: Option<(Dd, f64)> = None;
        if mean_ok {
            let mut m2 = Dd::zero();
            let mut err_m2 = 0.0_f64;
            let mut m2_ok = true;
            for &v in row_in {
                if !v.is_nan() {
                    if v.abs() > SAFE_MAX {
                        m2_ok = false;
                        break;
                    }
                    let d = Dd::from_f64(v).sub(mean_dd);
                    let err_d = err_mean + (v.abs() + mean_dd.hi.abs()) * (4.0 * DD_UNIT);
                    let sq = d.mul(d);
                    m2 = m2.add(sq);
                    err_m2 +=
                        2.0 * d.hi.abs() * err_d + err_d * err_d + sq.hi.abs() * (8.0 * DD_UNIT);
                }
            }
            if m2_ok {
                err_m2 += m2.hi.abs() * (4.0 * n_unit);
                if m2.hi > err_m2 * 4.0 && m2.hi > SAFE_MIN && m2.hi < SAFE_MAX {
                    let denom = (n - 1) as f64;
                    let var = m2.div_f64(denom);
                    let err_var = (err_m2 + m2.hi * (2.0 * DD_UNIT)) / denom;
                    if var.hi > err_var * 4.0 && var.hi > SAFE_MIN && var.hi < SAFE_MAX {
                        let sd = var.sqrt();
                        let err_sd = err_var / (2.0 * sd.hi) + sd.hi * (4.0 * DD_UNIT);
                        if sd.hi.is_finite() && err_sd.is_finite() {
                            certified_sd = Some((sd, err_sd));
                        }
                    }
                }
            }
        }
        if let Some((sd, err_sd)) = certified_sd {
            let mut any_uncertified = false;
            for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
                if v.is_nan() {
                    continue;
                }
                let d = Dd::from_f64(v).sub(mean_dd);
                let err_d = err_mean + (v.abs() + mean_dd.hi.abs()) * (4.0 * DD_UNIT);
                let z = d.div(sd);
                let err_z = (err_d + z.hi.abs() * err_sd) / sd.hi + z.hi.abs() * (8.0 * DD_UNIT);
                if let Some(val) = certify_f64(z, err_z) {
                    *dst = val;
                } else {
                    any_uncertified = true;
                }
            }
            if !any_uncertified {
                return;
            }
            // Exact BigInt fallback ONLY for the rare uncertified cell(s) in this row.
            valid_buf.clear();
            for &v in row_in {
                if !v.is_nan() {
                    valid_buf.push(v);
                }
            }
            let moments = finite_moments(valid_buf);
            let dispersion = moments.centered_numerator();
            if dispersion.is_zero() {
                row_out.fill(f64::NAN);
                return;
            }
            let count = BigUint::from(valid_buf.len());
            let denominator = &count * &dispersion;
            let count_integer = BigInt::from(valid_buf.len());
            let n_minus_1 = BigUint::from(valid_buf.len() - 1);
            for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
                if v.is_nan() || !dst.is_nan() {
                    continue;
                }
                let value = finite_binary_integer(v);
                let centered = &count_integer * value - &moments.sum;
                if centered.is_zero() {
                    *dst = 0.0;
                } else {
                    let numerator = centered.magnitude() * centered.magnitude() * &n_minus_1;
                    *dst = rounded_f64_from_big_sqrt_ratio(
                        &numerator,
                        &denominator,
                        0,
                        centered.is_negative(),
                    );
                }
            }
            return;
        }
        // Full-row exact BigInt fallback when row variance/mean could not be DD-certified.
        valid_buf.clear();
        for &v in row_in {
            if !v.is_nan() {
                valid_buf.push(v);
            }
        }
        let moments = finite_moments(valid_buf);
        let dispersion = moments.centered_numerator();
        if dispersion.is_zero() {
            return;
        }
        let count = BigUint::from(valid_buf.len());
        let denominator = &count * &dispersion;
        let count_integer = BigInt::from(valid_buf.len());
        let n_minus_1 = BigUint::from(valid_buf.len() - 1);
        for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
            if v.is_nan() {
                continue;
            }
            let value = finite_binary_integer(v);
            let centered = &count_integer * value - &moments.sum;
            if centered.is_zero() {
                *dst = 0.0;
            } else {
                let numerator = centered.magnitude() * centered.magnitude() * &n_minus_1;
                *dst = rounded_f64_from_big_sqrt_ratio(
                    &numerator,
                    &denominator,
                    0,
                    centered.is_negative(),
                );
            }
        }
        return;
    }

    // Non-finite (Inf) fallback preserving exact existing semantics.
    valid_buf.clear();
    for &v in row_in {
        if !v.is_nan() {
            valid_buf.push(v);
        }
    }
    let (normalized, difference_scale, _) = normalized_centered(valid_buf);
    if difference_scale == 0.0 {
        return;
    }
    let mean = normalized.iter().sum::<f64>() / normalized.len() as f64;
    let sd = nanstd(&normalized);
    if sd.is_nan() || sd == 0.0 {
        return;
    }
    let mut valid_index = 0;
    for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
        if !v.is_nan() {
            *dst = (normalized[valid_index] - mean) / sd;
            valid_index += 1;
        }
    }
}

/// Row-major cross-sectional certified 106-bit DD Z-score (`ddof=1`) with exact BigInt fallback.
pub(crate) fn panel_cs_zscore(x: ArrayView2<'_, f64>) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if n_rows * n_instr >= 50_000 && n_rows >= 4 && allow_inner_parallelism() {
        use rayon::prelude::*;
        let data_ref: &[f64] = &data;
        out.par_chunks_exact_mut(n_instr)
            .zip(data_ref.par_chunks_exact(n_instr))
            .for_each_init(
                || Vec::with_capacity(n_instr),
                |valid_buf, (row_out, row_in)| {
                    cs_zscore_row(row_in, row_out, valid_buf);
                },
            );
    } else {
        let mut valid_buf: Vec<f64> = Vec::with_capacity(n_instr);
        for (row_in, row_out) in data
            .chunks_exact(n_instr)
            .zip(out.chunks_exact_mut(n_instr))
        {
            cs_zscore_row(row_in, row_out, &mut valid_buf);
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
