//! Foundational rolling window primitives, totals, min/max/quantile, delays, and cumulative series.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy rolling time-series window loops"
)]

use ndarray::{Array2, ArrayView2};
use num_bigint::BigUint;
use num_traits::Zero;

use crate::kernels::{allow_inner_parallelism, contiguous_row_major};
use crate::numerics::dd::{DD_UNIT, Dd, certify_f64, exact_window_total};
use crate::numerics::exact::{
    exact_finite_mean, exact_finite_sum, finite_moments, interpolate_finite,
    rounded_f64_from_big_sqrt_ratio, stable_numeric_sort,
};

#[inline]
pub(super) fn shape_panel(n_rows: usize, n_instr: usize, out: Vec<f64>) -> Array2<f64> {
    Array2::from_shape_vec((n_rows, n_instr), out)
        .unwrap_or_else(|_| Array2::from_elem((n_rows, n_instr), f64::NAN))
}

/// Rolling window helper: output[i] = f(window of up to w entries ending at i).
/// Window is considered filled with `w` entries; entries before the series
/// start are absent. `min_periods` = minimum count of non-NaN entries inside
/// the window for the kernel to run (otherwise NaN).
pub(super) fn windowed<F: Fn(&[f64]) -> f64>(
    x: &[f64],
    w: usize,
    min_periods: usize,
    f: F,
) -> Vec<f64> {
    let w = w.max(1);
    let n = x.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let start = i + 1 - w.min(i + 1);
        let window = &x[start..=i];
        let valid = window.iter().filter(|v| !v.is_nan()).count();
        if valid < min_periods {
            out.push(f64::NAN);
        } else {
            out.push(f(window));
        }
    }
    out
}

/// NaN-aware mean (numpy nanmean semantics); empty/all-NaN → NaN.
pub(crate) fn nanmean(x: &[f64]) -> f64 {
    let vals: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    if vals.is_empty() {
        f64::NAN
    } else if vals.iter().any(|value| !value.is_finite()) {
        vals.iter().sum::<f64>() / vals.len() as f64
    } else {
        exact_finite_mean(&vals)
    }
}

pub(crate) fn nansum(x: &[f64]) -> f64 {
    let vals: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    if vals.is_empty() {
        f64::NAN
    } else if vals.iter().any(|value| !value.is_finite()) {
        vals.iter().sum()
    } else {
        exact_finite_sum(&vals)
    }
}

pub(crate) fn nanmin(x: &[f64]) -> f64 {
    x.iter()
        .copied()
        .filter(|v| !v.is_nan())
        .fold(f64::NAN, |a, b| {
            if a.is_nan() || b < a || (a == 0.0 && b == 0.0) {
                b
            } else {
                a
            }
        })
}

pub(crate) fn nanmax(x: &[f64]) -> f64 {
    x.iter()
        .copied()
        .filter(|v| !v.is_nan())
        .fold(f64::NAN, |a, b| {
            if a.is_nan() || b > a || (a == 0.0 && b == 0.0) {
                b
            } else {
                a
            }
        })
}

/// Sample standard deviation (ddof=1); n<2 → NaN.
pub(crate) fn nanstd(x: &[f64]) -> f64 {
    let vals: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    let n = vals.len();
    if n < 2 {
        return f64::NAN;
    }
    let direct = |values: &[f64]| {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let ss = values
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>();
        (ss / (values.len() as f64 - 1.0)).sqrt()
    };
    if vals.iter().any(|value| !value.is_finite()) {
        return direct(&vals);
    }
    let moments = finite_moments(&vals);
    let centered = moments.centered_numerator();
    if centered.is_zero() {
        0.0
    } else {
        let count = BigUint::from(n);
        let denominator = &count * BigUint::from(n - 1);
        // sqrt(A / [n(n-1)]) * 2^-1074. The exponent is doubled because
        // rounded_f64_from_big_sqrt_ratio receives the radicand's scale.
        rounded_f64_from_big_sqrt_ratio(&centered, &denominator, -2148, false)
    }
}

pub(crate) fn nanmedian(x: &[f64]) -> f64 {
    let mut vals: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    if vals.is_empty() {
        return f64::NAN;
    }
    stable_numeric_sort(&mut vals);
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        interpolate_finite(vals[n / 2 - 1], vals[n / 2], 0.5)
    }
}

/// Linear-interpolation quantile (numpy default); q∈[0,1].
pub(crate) fn nanquantile(x: &[f64], q: f64) -> f64 {
    if !q.is_finite() || !(0.0..=1.0).contains(&q) {
        return f64::NAN;
    }
    let mut vals: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    if vals.is_empty() {
        return f64::NAN;
    }
    stable_numeric_sort(&mut vals);
    if vals.len() == 1 {
        return vals[0];
    }
    let pos = q * (vals.len() as f64 - 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        vals[lo]
    } else {
        let frac = pos - lo as f64;
        interpolate_finite(vals[lo], vals[hi], frac)
    }
}

/// Average rank within the window for `x[i]` (TieRule::Average).
#[cfg(test)]
pub(super) fn avg_rank_of_window(window: &[f64], value: f64) -> f64 {
    let less = window.iter().filter(|v| !v.is_nan() && **v < value).count() as f64;
    let equal = window
        .iter()
        .filter(|v| !v.is_nan() && **v == value)
        .count() as f64;
    if equal <= 0.0 {
        less + 1.0
    } else {
        less + (equal + 1.0) / 2.0
    }
}

// ---------------------------------------------------------------------------
// Unified row-major SoA & cache-blocked rolling panel kernels (ADR-010)
// ---------------------------------------------------------------------------

/// Mask rolling unary output cells to `NaN` wherever the trailing `w`-session
/// window has fewer than `min_samples` finite observations.
pub(crate) fn apply_min_samples_unary(
    panel: &mut Array2<f64>,
    x: ArrayView2<'_, f64>,
    w: usize,
    min_samples: usize,
) {
    if min_samples <= 1 {
        return;
    }
    let (rows, cols) = x.dim();
    let w = w.max(1);
    let mut counts = vec![0usize; cols];
    if let (Some(out_s), Some(x_s)) = (panel.as_slice_mut(), x.as_slice()) {
        for r in 0..rows {
            let row_off = r * cols;
            if r >= w {
                let old_off = (r - w) * cols;
                for c in 0..cols {
                    if x_s[old_off + c].is_finite() {
                        counts[c] -= 1;
                    }
                }
            }
            for c in 0..cols {
                if x_s[row_off + c].is_finite() {
                    counts[c] += 1;
                }
                if counts[c] < min_samples {
                    out_s[row_off + c] = f64::NAN;
                }
            }
        }
    } else {
        for r in 0..rows {
            if r >= w {
                for c in 0..cols {
                    if x[[r - w, c]].is_finite() {
                        counts[c] -= 1;
                    }
                }
            }
            for c in 0..cols {
                if x[[r, c]].is_finite() {
                    counts[c] += 1;
                }
                if counts[c] < min_samples {
                    panel[[r, c]] = f64::NAN;
                }
            }
        }
    }
}

/// Mask rolling bivariate output cells to `NaN` wherever the trailing `w`-session
/// window has fewer than `min_samples` jointly finite `(x, y)` pairs.
pub(crate) fn apply_min_samples_bivariate(
    panel: &mut Array2<f64>,
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    w: usize,
    min_samples: usize,
) {
    if min_samples <= 1 {
        return;
    }
    let (rows, cols) = x.dim();
    let w = w.max(1);
    let mut counts = vec![0usize; cols];
    if let (Some(out_s), Some(x_s), Some(y_s)) = (panel.as_slice_mut(), x.as_slice(), y.as_slice())
    {
        for r in 0..rows {
            let row_off = r * cols;
            if r >= w {
                let old_off = (r - w) * cols;
                for c in 0..cols {
                    if x_s[old_off + c].is_finite() && y_s[old_off + c].is_finite() {
                        counts[c] -= 1;
                    }
                }
            }
            for c in 0..cols {
                if x_s[row_off + c].is_finite() && y_s[row_off + c].is_finite() {
                    counts[c] += 1;
                }
                if counts[c] < min_samples {
                    out_s[row_off + c] = f64::NAN;
                }
            }
        }
    } else {
        for r in 0..rows {
            if r >= w {
                for c in 0..cols {
                    if x[[r - w, c]].is_finite() && y[[r - w, c]].is_finite() {
                        counts[c] -= 1;
                    }
                }
            }
            for c in 0..cols {
                if x[[r, c]].is_finite() && y[[r, c]].is_finite() {
                    counts[c] += 1;
                }
                if counts[c] < min_samples {
                    panel[[r, c]] = f64::NAN;
                }
            }
        }
    }
}

#[inline]
pub(super) fn fill_col_window(
    buf: &mut Vec<f64>,
    data: &[f64],
    n_instr: usize,
    i: usize,
    start: usize,
    end_inclusive: usize,
) {
    buf.clear();
    for r in start..=end_inclusive {
        buf.push(data[r * n_instr + i]);
    }
}

/// Unified row-major certified 106-bit DD `ts_mean` / `ts_sum` with exact fallback.
pub(crate) fn panel_ts_total(x: ArrayView2<'_, f64>, w: usize, mean: bool) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let w = w.max(1);
    let w_unit = (w.min(n_rows) as f64 + 1.0) * DD_UNIT;
    let reanchor_interval = w.saturating_mul(4).max(256);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut sum_hi = vec![0.0_f64; n_instr];
    let mut sum_lo = vec![0.0_f64; n_instr];
    let mut cum_abs = vec![0.0_f64; n_instr];
    let mut count = vec![0_usize; n_instr];
    let mut nz_count = vec![0_usize; n_instr];
    let mut dirty = vec![false; n_instr];
    let mut col_win = Vec::with_capacity(w.min(n_rows));

    for r in 0..n_rows {
        let row_off = r * n_instr;
        let row_in = &data[row_off..row_off + n_instr];
        let row_out = &mut out[row_off..row_off + n_instr];
        let periodic_reanchor = r >= w && r % reanchor_interval == 0;
        if r >= w {
            let old_off = (r - w) * n_instr;
            let old_in = &data[old_off..old_off + n_instr];
            for i in 0..n_instr {
                let old = old_in[i];
                if !old.is_nan() {
                    if old != 0.0 {
                        let next = Dd {
                            hi: sum_hi[i],
                            lo: sum_lo[i],
                        }
                        .add_f64(-old);
                        sum_hi[i] = next.hi;
                        sum_lo[i] = next.lo;
                        cum_abs[i] += old.abs();
                        nz_count[i] -= 1;
                        dirty[i] = true;
                    }
                    count[i] -= 1;
                }
            }
        }
        let start = r + 1 - w.min(r + 1);
        for i in 0..n_instr {
            let v = row_in[i];
            if !v.is_nan() {
                if v != 0.0 {
                    let next = Dd {
                        hi: sum_hi[i],
                        lo: sum_lo[i],
                    }
                    .add_f64(v);
                    sum_hi[i] = next.hi;
                    sum_lo[i] = next.lo;
                    cum_abs[i] += v.abs();
                    nz_count[i] += 1;
                }
                count[i] += 1;
            }
            let c = count[i];
            if c == 0 {
                sum_hi[i] = 0.0;
                sum_lo[i] = 0.0;
                cum_abs[i] = 0.0;
                nz_count[i] = 0;
                dirty[i] = false;
                row_out[i] = f64::NAN;
                continue;
            }
            if nz_count[i] == 0 {
                sum_hi[i] = 0.0;
                sum_lo[i] = 0.0;
                cum_abs[i] = 0.0;
                dirty[i] = false;
                row_out[i] = 0.0;
                continue;
            }
            if periodic_reanchor && dirty[i] {
                let mut rs = Dd::zero();
                let mut rc = 0.0_f64;
                for rr in start..=r {
                    let val = data[rr * n_instr + i];
                    if !val.is_nan() && val != 0.0 {
                        rs = rs.add_f64(val);
                        rc += val.abs();
                    }
                }
                sum_hi[i] = rs.hi;
                sum_lo[i] = rs.lo;
                cum_abs[i] = rc;
                dirty[i] = false;
            }
            let mut s = Dd {
                hi: sum_hi[i],
                lo: sum_lo[i],
            };
            let err_sum = cum_abs[i] * w_unit;
            let mut cert = if mean {
                let m = s.div_f64(c as f64);
                certify_f64(m, (err_sum + s.hi.abs() * DD_UNIT) / (c as f64))
            } else {
                certify_f64(s, err_sum)
            };
            if cert.is_none() && dirty[i] {
                let mut rs = Dd::zero();
                let mut rc = 0.0_f64;
                for rr in start..=r {
                    let val = data[rr * n_instr + i];
                    if !val.is_nan() && val != 0.0 {
                        rs = rs.add_f64(val);
                        rc += val.abs();
                    }
                }
                sum_hi[i] = rs.hi;
                sum_lo[i] = rs.lo;
                cum_abs[i] = rc;
                dirty[i] = false;
                s = rs;
                let fresh_err = rc * w_unit;
                cert = if mean {
                    let m = s.div_f64(c as f64);
                    certify_f64(m, (fresh_err + s.hi.abs() * DD_UNIT) / (c as f64))
                } else {
                    certify_f64(s, fresh_err)
                };
            }
            if let Some(val) = cert {
                row_out[i] = val;
            } else {
                fill_col_window(&mut col_win, &data, n_instr, i, start, r);
                row_out[i] = exact_window_total(&col_win, mean);
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Unified row-major `ts_delay` directly on `ArrayView2` (zero column copy).
pub(crate) fn panel_ts_delay(x: ArrayView2<'_, f64>, w: usize) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let w = w.max(1);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if w < n_rows {
        let copy_len = (n_rows - w) * n_instr;
        out[w * n_instr..w * n_instr + copy_len].copy_from_slice(&data[..copy_len]);
    }
    shape_panel(n_rows, n_instr, out)
}

/// Unified row-major `ts_delta` directly on `ArrayView2` (zero column copy).
pub(crate) fn panel_ts_delta(x: ArrayView2<'_, f64>, w: usize) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let w = w.max(1);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    for r in w..n_rows {
        let cur = &data[r * n_instr..(r + 1) * n_instr];
        let prev = &data[(r - w) * n_instr..(r - w + 1) * n_instr];
        let dst = &mut out[r * n_instr..(r + 1) * n_instr];
        for i in 0..n_instr {
            dst[i] = cur[i] - prev[i];
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Unified row-major O(1)-per-cell `ts_count` directly on `ArrayView2`.
pub(crate) fn panel_ts_count(x: ArrayView2<'_, f64>, w: usize) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let w = w.max(1);
    let mut out = vec![0.0_f64; n_rows * n_instr];
    let mut cnt = vec![0_usize; n_instr];
    for r in 0..n_rows {
        let row_off = r * n_instr;
        let cur = &data[row_off..row_off + n_instr];
        let dst = &mut out[row_off..row_off + n_instr];
        if r >= w {
            let old = &data[(r - w) * n_instr..(r - w + 1) * n_instr];
            for i in 0..n_instr {
                if !old[i].is_nan() {
                    cnt[i] -= 1;
                }
            }
        }
        for i in 0..n_instr {
            if !cur[i].is_nan() {
                cnt[i] += 1;
            }
            dst[i] = cnt[i] as f64;
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Unified row-major `returns` (`x[t] / x[t-1] - 1`, NaN when `prev == 0.0` or NaN).
pub(crate) fn panel_returns(x: ArrayView2<'_, f64>) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    for r in 1..n_rows {
        let cur = &data[r * n_instr..(r + 1) * n_instr];
        let prev = &data[(r - 1) * n_instr..r * n_instr];
        let dst = &mut out[r * n_instr..(r + 1) * n_instr];
        for i in 0..n_instr {
            let p = prev[i];
            let c = cur[i];
            dst[i] = if p.is_nan() || c.is_nan() || p == 0.0 {
                f64::NAN
            } else {
                c / p - 1.0
            };
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Column-blocked parallel helper (`BLOCK = 64`) for stateful rolling column kernels.
pub(super) fn eval_column_blocks<F>(x: ArrayView2<'_, f64>, col_fn: F) -> Array2<f64>
where
    F: Fn(&[f64], &mut [f64]) + Sync + Send,
{
    use rayon::prelude::*;

    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let data_ref: &[f64] = &data;
    const BLOCK: usize = 64;
    let n_blocks = n_instr.div_ceil(BLOCK);
    let run_block = |b: usize| -> (usize, usize, Vec<f64>) {
        let c0 = b * BLOCK;
        let b_len = (n_instr - c0).min(BLOCK);
        let mut col_in = vec![0.0_f64; b_len * n_rows];
        for r in 0..n_rows {
            let src = &data_ref[r * n_instr + c0..r * n_instr + c0 + b_len];
            for j in 0..b_len {
                col_in[j * n_rows + r] = src[j];
            }
        }
        let mut col_out = vec![f64::NAN; n_rows];
        let mut row_block = vec![f64::NAN; n_rows * b_len];
        for j in 0..b_len {
            let src_col = &col_in[j * n_rows..(j + 1) * n_rows];
            col_fn(src_col, &mut col_out);
            for r in 0..n_rows {
                row_block[r * b_len + j] = col_out[r];
            }
        }
        (c0, b_len, row_block)
    };

    let blocks: Vec<(usize, usize, Vec<f64>)> =
        if n_rows * n_instr >= 50_000 && n_blocks >= 2 && allow_inner_parallelism() {
            (0..n_blocks).into_par_iter().map(run_block).collect()
        } else {
            (0..n_blocks).map(run_block).collect()
        };

    let mut out = vec![f64::NAN; n_rows * n_instr];
    for (c0, b_len, row_block) in blocks {
        for r in 0..n_rows {
            out[r * n_instr + c0..r * n_instr + c0 + b_len]
                .copy_from_slice(&row_block[r * b_len..(r + 1) * b_len]);
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Canonical O(T) monotone-deque 1D rolling extrema / rightmost-tie arg-offset kernel.
fn monotone_deque_1d(col: &[f64], out: &mut [f64], w: usize, is_max: bool, return_offset: bool) {
    use std::collections::VecDeque;

    let w = w.max(1);
    let mut dq: VecDeque<(usize, f64)> = VecDeque::with_capacity(w.min(col.len()) + 1);
    for (r, &v) in col.iter().enumerate() {
        if let Some(&(front_idx, _)) = dq.front()
            && front_idx + w <= r
        {
            dq.pop_front();
        }
        if !v.is_nan() {
            if is_max {
                while let Some(&(_, back_v)) = dq.back() {
                    if back_v <= v {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
            } else {
                while let Some(&(_, back_v)) = dq.back() {
                    if back_v >= v {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
            }
            dq.push_back((r, v));
        }
        out[r] = dq.front().map_or(
            f64::NAN,
            |&(idx, val)| {
                if return_offset { (r - idx) as f64 } else { val }
            },
        );
    }
}

/// Unified O(T * N) monotone-deque `ts_min` / `ts_max`.
pub(crate) fn panel_ts_min_max(x: ArrayView2<'_, f64>, w: usize, is_max: bool) -> Array2<f64> {
    eval_column_blocks(x, |col, out| monotone_deque_1d(col, out, w, is_max, false))
}

/// Unified O(T * N) monotone-deque `ts_argmax` / `ts_argmin` (rightmost tie wins).
pub(crate) fn panel_ts_argmax_argmin(
    x: ArrayView2<'_, f64>,
    w: usize,
    is_max: bool,
) -> Array2<f64> {
    eval_column_blocks(x, |col, out| monotone_deque_1d(col, out, w, is_max, true))
}

/// Unified zero-per-cell-allocation dual-regime `ts_quantile` / `ts_median`.
pub(crate) fn panel_ts_quantile(x: ArrayView2<'_, f64>, w: usize, q: f64) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if !q.is_finite() || !(0.0..=1.0).contains(&q) {
        return Array2::from_elem((n_rows, n_instr), f64::NAN);
    }
    let w = w.max(1);
    eval_column_blocks(x, |col, out| {
        let n_col = col.len();
        if w <= 128 {
            // FIFO-stable sorted sliding window in L1 cache: pushing at upper_bound (`<=`)
            // and evicting at lower_bound (`<`) preserves exact insertion order of equal
            // values (including `-0.0` vs `+0.0`), matching `stable_numeric_sort` bit-for-bit.
            let mut sorted: Vec<f64> = Vec::with_capacity(w);
            for r in 0..n_col {
                if r >= w {
                    let old = col[r - w];
                    if !old.is_nan() {
                        let evict_pos = sorted.partition_point(|&u| u < old);
                        if evict_pos < sorted.len() {
                            sorted.remove(evict_pos);
                        }
                    }
                }
                let v = col[r];
                if !v.is_nan() {
                    let ins_pos = sorted.partition_point(|&u| u <= v);
                    sorted.insert(ins_pos, v);
                }
                let m = sorted.len();
                if m == 0 {
                    out[r] = f64::NAN;
                } else if m == 1 {
                    out[r] = sorted[0];
                } else {
                    let pos = q * (m as f64 - 1.0);
                    let lo = pos.floor() as usize;
                    let hi = pos.ceil() as usize;
                    out[r] = if lo == hi {
                        sorted[lo]
                    } else {
                        interpolate_finite(sorted[lo], sorted[hi], pos - lo as f64)
                    };
                }
            }
        } else {
            let mut buf: Vec<f64> = Vec::with_capacity(w);
            for r in 0..n_col {
                let start = r + 1 - w.min(r + 1);
                buf.clear();
                for &v in &col[start..=r] {
                    if !v.is_nan() {
                        buf.push(v);
                    }
                }
                let m = buf.len();
                if m == 0 {
                    out[r] = f64::NAN;
                } else if m == 1 {
                    out[r] = buf[0];
                } else {
                    stable_numeric_sort(&mut buf);
                    let pos = q * (m as f64 - 1.0);
                    let lo = pos.floor() as usize;
                    let hi = pos.ceil() as usize;
                    out[r] = if lo == hi {
                        buf[lo]
                    } else {
                        interpolate_finite(buf[lo], buf[hi], pos - lo as f64)
                    };
                }
            }
        }
    })
}

/// Strictly causal per-instrument forward fill carrying the latest finite
/// observation forward, optionally bounded to at most `limit` consecutive
/// missing sessions.
pub(crate) fn ffill(x: &[f64], limit: Option<usize>) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    let mut last: Option<f64> = None;
    let mut gap = 0usize;
    for i in 0..n {
        if x[i].is_finite() {
            last = Some(x[i]);
            gap = 0;
            out[i] = x[i];
        } else if let Some(val) = last {
            gap += 1;
            if limit.is_none_or(|lim| gap <= lim) {
                out[i] = val;
            }
        }
    }
    out
}

pub(crate) fn cumulative_sum(x: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let mut state = None;
    for (index, value) in x.iter().copied().enumerate() {
        if value.is_nan() {
            continue;
        }
        let next = state.map_or(value, |prior| prior + value);
        state = Some(next);
        out[index] = next;
    }
    out
}

// ---------------------------------------------------------------------------
// vector family (fixed-length vector per row; dim = rows × dim matrix)
// ---------------------------------------------------------------------------

/// Multi-period simple return `x_t / x_{t-k} - 1` for `k >= 1`.
pub(crate) fn returns_lag(x: &[f64], k: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if k == 0 || k >= n {
        return out;
    }
    for (dst, (&cur, &prev)) in out.iter_mut().skip(k).zip(x.iter().skip(k).zip(x.iter())) {
        if cur.is_finite() && prev.is_finite() && prev != 0.0 {
            let r = cur / prev - 1.0;
            if r.is_finite() {
                *dst = r;
            }
        }
    }
    out
}

/// Causal cumulative product ignoring interior NaNs and guarding overflow to `NaN`.
pub(crate) fn ts_cumprod(x: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let mut state: Option<f64> = None;
    let mut overflowed = false;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        if !v.is_finite() || overflowed {
            continue;
        }
        let next = state.map_or(v, |prev| prev * v);
        if next.is_finite() {
            state = Some(next);
            *dst = next;
        } else {
            overflowed = true;
        }
    }
    out
}

/// Causal cumulative maximum ignoring interior NaNs without contaminating state.
pub(crate) fn ts_cummax(x: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let mut state: Option<f64> = None;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        if !v.is_finite() {
            continue;
        }
        let next = state.map_or(v, |prev| prev.max(v));
        state = Some(next);
        *dst = next;
    }
    out
}

/// Causal cumulative minimum ignoring interior NaNs without contaminating state.
pub(crate) fn ts_cummin(x: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let mut state: Option<f64> = None;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        if !v.is_finite() {
            continue;
        }
        let next = state.map_or(v, |prev| prev.min(v));
        state = Some(next);
        *dst = next;
    }
    out
}

/// Causal expanding mean (Welford) ignoring interior NaNs without contaminating state.
pub(crate) fn ts_expanding_mean(x: &[f64], min_samples: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let min_n = min_samples.max(1);
    let mut count = 0usize;
    let mut mean = 0.0_f64;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        if v.is_finite() {
            count += 1;
            mean += (v - mean) / (count as f64);
        }
        if count >= min_n && mean.is_finite() {
            *dst = mean;
        }
    }
    out
}

/// Causal expanding sample std (`ddof=1`, Welford) ignoring interior NaNs.
pub(crate) fn ts_expanding_std(x: &[f64], min_samples: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let min_n = min_samples.max(2);
    let mut count = 0usize;
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        if v.is_finite() {
            count += 1;
            let delta = v - mean;
            mean += delta / (count as f64);
            let delta2 = v - mean;
            m2 += delta * delta2;
        }
        if count >= min_n {
            let var = (m2 / ((count - 1) as f64)).max(0.0);
            if var.is_finite() {
                *dst = var.sqrt();
            }
        }
    }
    out
}

pub(super) fn bool01(b: bool) -> f64 {
    if b { 1.0 } else { 0.0 }
}
