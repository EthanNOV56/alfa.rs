//! Unified rolling/time-series, elementwise, and vector operator kernels (ADR-010).
//!
//! NaN = missing placeholder; Inf is rejected by the engine hygiene layer
//! (never produced by kernels except where noted).
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy rolling time-series window and sliding-limb loops"
)]

use crate::error::FactorError;
use crate::numerics::dd::{
    DD_UNIT, Dd, SAFE_MAX, SAFE_MIN, certify_f64, dd_from_i128, dd_from_u128, exact_window_corr,
    exact_window_cov, exact_window_std, exact_window_total, two_prod,
};
use crate::numerics::exact::{
    ExactDyadicBivariateMoments, exact_finite_mean, exact_finite_sum, exact_finite_weighted_mean,
    finite_binary_integer, finite_moments, interpolate_finite, rounded_f64_from_big_ratio,
    rounded_f64_from_big_sqrt_ratio, stable_numeric_sort,
};
use ndarray::{Array2, ArrayView2};
use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer;
use num_traits::{One, Signed, Zero};

use super::contiguous_row_major;

#[inline]
fn shape_panel(n_rows: usize, n_instr: usize, out: Vec<f64>) -> Array2<f64> {
    Array2::from_shape_vec((n_rows, n_instr), out)
        .unwrap_or_else(|_| Array2::from_elem((n_rows, n_instr), f64::NAN))
}

/// Rolling window helper: output[i] = f(window of up to w entries ending at i).
/// Window is considered filled with `w` entries; entries before the series
/// start are absent. `min_periods` = minimum count of non-NaN entries inside
/// the window for the kernel to run (otherwise NaN).
fn windowed<F: Fn(&[f64]) -> f64>(x: &[f64], w: usize, min_periods: usize, f: F) -> Vec<f64> {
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
fn avg_rank_of_window(window: &[f64], value: f64) -> f64 {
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
fn extract_col_window(
    data: &[f64],
    n_instr: usize,
    i: usize,
    start: usize,
    end_inclusive: usize,
) -> Vec<f64> {
    let mut buf = Vec::with_capacity(end_inclusive - start + 1);
    for r in start..=end_inclusive {
        buf.push(data[r * n_instr + i]);
    }
    buf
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
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut sum_hi = vec![0.0_f64; n_instr];
    let mut sum_lo = vec![0.0_f64; n_instr];
    let mut cum_abs = vec![0.0_f64; n_instr];
    let mut count = vec![0_usize; n_instr];

    for r in 0..n_rows {
        let row_off = r * n_instr;
        let row_in = &data[row_off..row_off + n_instr];
        let row_out = &mut out[row_off..row_off + n_instr];
        if r >= w {
            let old_off = (r - w) * n_instr;
            let old_in = &data[old_off..old_off + n_instr];
            for i in 0..n_instr {
                let old = old_in[i];
                if !old.is_nan() {
                    let next = Dd {
                        hi: sum_hi[i],
                        lo: sum_lo[i],
                    }
                    .add_f64(-old);
                    sum_hi[i] = next.hi;
                    sum_lo[i] = next.lo;
                    cum_abs[i] += old.abs();
                    count[i] -= 1;
                }
            }
        }
        for i in 0..n_instr {
            let v = row_in[i];
            if !v.is_nan() {
                let next = Dd {
                    hi: sum_hi[i],
                    lo: sum_lo[i],
                }
                .add_f64(v);
                sum_hi[i] = next.hi;
                sum_lo[i] = next.lo;
                cum_abs[i] += v.abs();
                count[i] += 1;
            }
            let c = count[i];
            if c == 0 {
                sum_hi[i] = 0.0;
                sum_lo[i] = 0.0;
                cum_abs[i] = 0.0;
                row_out[i] = f64::NAN;
                continue;
            }
            if cum_abs[i] == 0.0 {
                row_out[i] = 0.0;
                continue;
            }
            let s = Dd {
                hi: sum_hi[i],
                lo: sum_lo[i],
            };
            let err_sum = cum_abs[i] * w_unit;
            let cert = if mean {
                let m = s.div_f64(c as f64);
                certify_f64(m, (err_sum + s.hi.abs() * DD_UNIT) / (c as f64))
            } else {
                certify_f64(s, err_sum)
            };
            if let Some(val) = cert {
                row_out[i] = val;
            } else {
                let start = r + 1 - w.min(r + 1);
                let col_win = extract_col_window(&data, n_instr, i, start, r);
                row_out[i] = exact_window_total(&col_win, mean);
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Unified row-major certified 106-bit DD `ts_std` (`ddof=1`) with exact fallback.
pub(crate) fn panel_ts_std(x: ArrayView2<'_, f64>, w: usize) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let w = w.max(1);
    let w_unit = (w.min(n_rows) as f64 + 1.0) * DD_UNIT;
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut sx_hi = vec![0.0_f64; n_instr];
    let mut sx_lo = vec![0.0_f64; n_instr];
    let mut sxx_hi = vec![0.0_f64; n_instr];
    let mut sxx_lo = vec![0.0_f64; n_instr];
    let mut cum_ax = vec![0.0_f64; n_instr];
    let mut cum_axx = vec![0.0_f64; n_instr];
    let mut count = vec![0_usize; n_instr];

    for r in 0..n_rows {
        let row_off = r * n_instr;
        let row_in = &data[row_off..row_off + n_instr];
        let row_out = &mut out[row_off..row_off + n_instr];
        if r >= w {
            let old_off = (r - w) * n_instr;
            let old_in = &data[old_off..old_off + n_instr];
            for i in 0..n_instr {
                let old = old_in[i];
                if !old.is_nan() {
                    let nsx = Dd {
                        hi: sx_hi[i],
                        lo: sx_lo[i],
                    }
                    .add_f64(-old);
                    sx_hi[i] = nsx.hi;
                    sx_lo[i] = nsx.lo;
                    let (sq_hi, sq_lo) = two_prod(old, old);
                    let nsxx = Dd {
                        hi: sxx_hi[i],
                        lo: sxx_lo[i],
                    }
                    .sub(Dd {
                        hi: sq_hi,
                        lo: sq_lo,
                    });
                    sxx_hi[i] = nsxx.hi;
                    sxx_lo[i] = nsxx.lo;
                    cum_ax[i] += old.abs();
                    cum_axx[i] += sq_hi.abs();
                    count[i] -= 1;
                }
            }
        }
        for i in 0..n_instr {
            let v = row_in[i];
            if !v.is_nan() {
                let nsx = Dd {
                    hi: sx_hi[i],
                    lo: sx_lo[i],
                }
                .add_f64(v);
                sx_hi[i] = nsx.hi;
                sx_lo[i] = nsx.lo;
                let (sq_hi, sq_lo) = two_prod(v, v);
                let nsxx = Dd {
                    hi: sxx_hi[i],
                    lo: sxx_lo[i],
                }
                .add(Dd {
                    hi: sq_hi,
                    lo: sq_lo,
                });
                sxx_hi[i] = nsxx.hi;
                sxx_lo[i] = nsxx.lo;
                cum_ax[i] += v.abs();
                cum_axx[i] += sq_hi.abs();
                count[i] += 1;
            }
            let c_u = count[i];
            if c_u < 2 {
                if c_u == 0 {
                    sx_hi[i] = 0.0;
                    sx_lo[i] = 0.0;
                    sxx_hi[i] = 0.0;
                    sxx_lo[i] = 0.0;
                    cum_ax[i] = 0.0;
                    cum_axx[i] = 0.0;
                }
                row_out[i] = f64::NAN;
                continue;
            }
            let c = c_u as f64;
            let sx = Dd {
                hi: sx_hi[i],
                lo: sx_lo[i],
            };
            let sxx = Dd {
                hi: sxx_hi[i],
                lo: sxx_lo[i],
            };
            let term1 = sxx.mul_f64(c);
            let term2 = sx.mul(sx);
            let centered = term1.sub(term2);
            let err_centered = (c * cum_axx[i] + 2.0 * sx.hi.abs() * cum_ax[i]) * (8.0 * w_unit)
                + (term1.hi.abs() + term2.hi.abs()) * (8.0 * DD_UNIT);
            let denom = c * (c - 1.0);
            let cert = if centered.hi > err_centered && centered.hi > SAFE_MIN {
                let var = centered.div_f64(denom);
                let err_var = (err_centered + centered.hi * DD_UNIT) / denom;
                if var.hi > err_var && var.hi > SAFE_MIN && var.hi < SAFE_MAX {
                    let sd = var.sqrt();
                    let err_sd = err_var / (2.0 * sd.hi) + sd.hi * (4.0 * DD_UNIT);
                    certify_f64(sd, err_sd)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(val) = cert {
                row_out[i] = val;
            } else {
                let start = r + 1 - w.min(r + 1);
                let col_win = extract_col_window(&data, n_instr, i, start, r);
                row_out[i] = exact_window_std(&col_win);
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Unified row-major certified 106-bit DD `ts_cov` / `ts_correlation` with exact fallback.
pub(crate) fn panel_ts_bivariate(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    w: usize,
    corr: bool,
) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    if x.dim() != y.dim() {
        return Array2::from_elem((n_rows, n_instr), f64::NAN);
    }
    let dx_slice = contiguous_row_major(x);
    let dy_slice = contiguous_row_major(y);
    let w = w.max(1);
    let w_unit = (w.min(n_rows) as f64 + 1.0) * DD_UNIT;
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut sx_hi = vec![0.0_f64; n_instr];
    let mut sx_lo = vec![0.0_f64; n_instr];
    let mut sy_hi = vec![0.0_f64; n_instr];
    let mut sy_lo = vec![0.0_f64; n_instr];
    let mut sxy_hi = vec![0.0_f64; n_instr];
    let mut sxy_lo = vec![0.0_f64; n_instr];
    let mut sxx_hi = if corr {
        vec![0.0_f64; n_instr]
    } else {
        Vec::new()
    };
    let mut sxx_lo = if corr {
        vec![0.0_f64; n_instr]
    } else {
        Vec::new()
    };
    let mut syy_hi = if corr {
        vec![0.0_f64; n_instr]
    } else {
        Vec::new()
    };
    let mut syy_lo = if corr {
        vec![0.0_f64; n_instr]
    } else {
        Vec::new()
    };
    let mut cum_ax = vec![0.0_f64; n_instr];
    let mut cum_ay = vec![0.0_f64; n_instr];
    let mut cum_axy = vec![0.0_f64; n_instr];
    let mut cum_axx = if corr {
        vec![0.0_f64; n_instr]
    } else {
        Vec::new()
    };
    let mut cum_ayy = if corr {
        vec![0.0_f64; n_instr]
    } else {
        Vec::new()
    };
    let mut count = vec![0_usize; n_instr];

    for r in 0..n_rows {
        let row_off = r * n_instr;
        let rx = &dx_slice[row_off..row_off + n_instr];
        let ry = &dy_slice[row_off..row_off + n_instr];
        let row_out = &mut out[row_off..row_off + n_instr];
        if r >= w {
            let old_off = (r - w) * n_instr;
            let ox_row = &dx_slice[old_off..old_off + n_instr];
            let oy_row = &dy_slice[old_off..old_off + n_instr];
            for i in 0..n_instr {
                let ox = ox_row[i];
                let oy = oy_row[i];
                if !ox.is_nan() && !oy.is_nan() {
                    let nsx = Dd {
                        hi: sx_hi[i],
                        lo: sx_lo[i],
                    }
                    .add_f64(-ox);
                    sx_hi[i] = nsx.hi;
                    sx_lo[i] = nsx.lo;
                    let nsy = Dd {
                        hi: sy_hi[i],
                        lo: sy_lo[i],
                    }
                    .add_f64(-oy);
                    sy_hi[i] = nsy.hi;
                    sy_lo[i] = nsy.lo;
                    let (p_xy, e_xy) = two_prod(ox, oy);
                    let nsxy = Dd {
                        hi: sxy_hi[i],
                        lo: sxy_lo[i],
                    }
                    .sub(Dd { hi: p_xy, lo: e_xy });
                    sxy_hi[i] = nsxy.hi;
                    sxy_lo[i] = nsxy.lo;
                    cum_ax[i] += ox.abs();
                    cum_ay[i] += oy.abs();
                    cum_axy[i] += p_xy.abs();
                    if corr {
                        let (p_xx, e_xx) = two_prod(ox, ox);
                        let (p_yy, e_yy) = two_prod(oy, oy);
                        let nsxx = Dd {
                            hi: sxx_hi[i],
                            lo: sxx_lo[i],
                        }
                        .sub(Dd { hi: p_xx, lo: e_xx });
                        sxx_hi[i] = nsxx.hi;
                        sxx_lo[i] = nsxx.lo;
                        let nsyy = Dd {
                            hi: syy_hi[i],
                            lo: syy_lo[i],
                        }
                        .sub(Dd { hi: p_yy, lo: e_yy });
                        syy_hi[i] = nsyy.hi;
                        syy_lo[i] = nsyy.lo;
                        cum_axx[i] += p_xx.abs();
                        cum_ayy[i] += p_yy.abs();
                    }
                    count[i] -= 1;
                }
            }
        }
        for i in 0..n_instr {
            let vx = rx[i];
            let vy = ry[i];
            if !vx.is_nan() && !vy.is_nan() {
                let nsx = Dd {
                    hi: sx_hi[i],
                    lo: sx_lo[i],
                }
                .add_f64(vx);
                sx_hi[i] = nsx.hi;
                sx_lo[i] = nsx.lo;
                let nsy = Dd {
                    hi: sy_hi[i],
                    lo: sy_lo[i],
                }
                .add_f64(vy);
                sy_hi[i] = nsy.hi;
                sy_lo[i] = nsy.lo;
                let (p_xy, e_xy) = two_prod(vx, vy);
                let nsxy = Dd {
                    hi: sxy_hi[i],
                    lo: sxy_lo[i],
                }
                .add(Dd { hi: p_xy, lo: e_xy });
                sxy_hi[i] = nsxy.hi;
                sxy_lo[i] = nsxy.lo;
                cum_ax[i] += vx.abs();
                cum_ay[i] += vy.abs();
                cum_axy[i] += p_xy.abs();
                if corr {
                    let (p_xx, e_xx) = two_prod(vx, vx);
                    let (p_yy, e_yy) = two_prod(vy, vy);
                    let nsxx = Dd {
                        hi: sxx_hi[i],
                        lo: sxx_lo[i],
                    }
                    .add(Dd { hi: p_xx, lo: e_xx });
                    sxx_hi[i] = nsxx.hi;
                    sxx_lo[i] = nsxx.lo;
                    let nsyy = Dd {
                        hi: syy_hi[i],
                        lo: syy_lo[i],
                    }
                    .add(Dd { hi: p_yy, lo: e_yy });
                    syy_hi[i] = nsyy.hi;
                    syy_lo[i] = nsyy.lo;
                    cum_axx[i] += p_xx.abs();
                    cum_ayy[i] += p_yy.abs();
                }
                count[i] += 1;
            }
            let c_u = count[i];
            if c_u < 2 {
                if c_u == 0 {
                    sx_hi[i] = 0.0;
                    sx_lo[i] = 0.0;
                    sy_hi[i] = 0.0;
                    sy_lo[i] = 0.0;
                    sxy_hi[i] = 0.0;
                    sxy_lo[i] = 0.0;
                    cum_ax[i] = 0.0;
                    cum_ay[i] = 0.0;
                    cum_axy[i] = 0.0;
                    if corr {
                        sxx_hi[i] = 0.0;
                        sxx_lo[i] = 0.0;
                        syy_hi[i] = 0.0;
                        syy_lo[i] = 0.0;
                        cum_axx[i] = 0.0;
                        cum_ayy[i] = 0.0;
                    }
                }
                row_out[i] = f64::NAN;
                continue;
            }
            let c = c_u as f64;
            let sx = Dd {
                hi: sx_hi[i],
                lo: sx_lo[i],
            };
            let sy = Dd {
                hi: sy_hi[i],
                lo: sy_lo[i],
            };
            let sxy = Dd {
                hi: sxy_hi[i],
                lo: sxy_lo[i],
            };
            let t_xy1 = sxy.mul_f64(c);
            let t_xy2 = sx.mul(sy);
            let cross = t_xy1.sub(t_xy2);
            let err_cross = (c * cum_axy[i] + sx.hi.abs() * cum_ay[i] + sy.hi.abs() * cum_ax[i])
                * (8.0 * w_unit)
                + (t_xy1.hi.abs() + t_xy2.hi.abs()) * (8.0 * DD_UNIT);
            let cert = if !corr {
                let denom = c * (c - 1.0);
                let cov = cross.div_f64(denom);
                let err_cov = (err_cross + cross.hi.abs() * DD_UNIT) / denom;
                certify_f64(cov, err_cov)
            } else {
                let sxx = Dd {
                    hi: sxx_hi[i],
                    lo: sxx_lo[i],
                };
                let syy = Dd {
                    hi: syy_hi[i],
                    lo: syy_lo[i],
                };
                let t_xx1 = sxx.mul_f64(c);
                let t_xx2 = sx.mul(sx);
                let dx = t_xx1.sub(t_xx2);
                let err_dx = (c * cum_axx[i] + 2.0 * sx.hi.abs() * cum_ax[i]) * (8.0 * w_unit)
                    + (t_xx1.hi.abs() + t_xx2.hi.abs()) * (8.0 * DD_UNIT);
                let t_yy1 = syy.mul_f64(c);
                let t_yy2 = sy.mul(sy);
                let dy = t_yy1.sub(t_yy2);
                let err_dy = (c * cum_ayy[i] + 2.0 * sy.hi.abs() * cum_ay[i]) * (8.0 * w_unit)
                    + (t_yy1.hi.abs() + t_yy2.hi.abs()) * (8.0 * DD_UNIT);
                if dx.hi > err_dx * 4.0
                    && dy.hi > err_dy * 4.0
                    && dx.hi > SAFE_MIN
                    && dy.hi > SAFE_MIN
                    && dx.hi < SAFE_MAX
                    && dy.hi < SAFE_MAX
                {
                    let dxy = dx.mul(dy);
                    let err_dxy = dx.hi * err_dy + dy.hi * err_dx + dxy.hi * (4.0 * DD_UNIT);
                    if dxy.hi > err_dxy * 4.0 && dxy.hi > SAFE_MIN && dxy.hi < SAFE_MAX {
                        let denom = dxy.sqrt();
                        let err_denom = err_dxy / (2.0 * denom.hi) + denom.hi * (4.0 * DD_UNIT);
                        let res = cross.div(denom);
                        if res.hi.abs() < 1.0 - 1e-12 {
                            let err_r = (err_cross + res.hi.abs() * err_denom) / denom.hi
                                + res.hi.abs() * (8.0 * DD_UNIT);
                            certify_f64(res, err_r)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some(val) = cert {
                row_out[i] = val;
            } else {
                let start = r + 1 - w.min(r + 1);
                let cx = extract_col_window(&dx_slice, n_instr, i, start, r);
                let cy = extract_col_window(&dy_slice, n_instr, i, start, r);
                row_out[i] = if corr {
                    exact_window_corr(&cx, &cy)
                } else {
                    exact_window_cov(&cx, &cy)
                };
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

#[inline]
fn exact_window_decay_linear(slice: &[f64], w: usize) -> f64 {
    let m = slice.len();
    let mut weighted = Vec::with_capacity(m);
    for (j, &v) in slice.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        let Ok(weight) = u64::try_from(w - (m - 1 - j)) else {
            return f64::NAN;
        };
        weighted.push((v, weight));
    }
    if weighted.is_empty() {
        return f64::NAN;
    }
    if weighted.iter().any(|(value, _)| !value.is_finite()) {
        let numerator: f64 = weighted
            .iter()
            .map(|(value, weight)| *value * (*weight as f64))
            .sum();
        let denominator: f64 = weighted.iter().map(|(_, weight)| *weight as f64).sum();
        return numerator / denominator;
    }
    exact_finite_weighted_mean(&weighted)
}

/// Unified row-major O(1)-sliding certified Double-Double `ts_decay_linear` / `ts_wma`.
///
/// Tracks inductive running error bounds `(err_s, err_ws)` across every update
/// (including `ws = ws - s` on zero/small rows, preventing unbounded O(r) drift
/// after an expired dynamic-range spike) and periodically re-anchors `(s, ws)`
/// from the active `w`-element window every `REANCHOR_INTERVAL` rows.
/// Windows exceeding `2^52` bypass DD weight rounding and invoke the exact 35-limb
/// superaccumulator directly.
pub(crate) fn panel_ts_decay_linear(x: ArrayView2<'_, f64>, w: usize) -> Array2<f64> {
    const REANCHOR_INTERVAL: usize = 4096;
    const MAX_EXACT_DD_WEIGHT: usize = 1_usize << 52;
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let w = w.max(1);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if w > MAX_EXACT_DD_WEIGHT {
        for r in 0..n_rows {
            let start = r + 1 - w.min(r + 1);
            let row_out = &mut out[r * n_instr..(r + 1) * n_instr];
            for i in 0..n_instr {
                let col_win = extract_col_window(&data, n_instr, i, start, r);
                row_out[i] = exact_window_decay_linear(&col_win, w);
            }
        }
        return shape_panel(n_rows, n_instr, out);
    }

    let w_f = w as f64;
    let w_u128 = w as u128;

    let mut s_hi = vec![0.0_f64; n_instr];
    let mut s_lo = vec![0.0_f64; n_instr];
    let mut w_hi = vec![0.0_f64; n_instr];
    let mut w_lo = vec![0.0_f64; n_instr];
    let mut err_s = vec![0.0_f64; n_instr];
    let mut err_ws = vec![0.0_f64; n_instr];
    let mut cum_abs = vec![0.0_f64; n_instr];
    let mut count = vec![0_u128; n_instr];
    let mut den_sum = vec![0_u128; n_instr];

    for r in 0..n_rows {
        let row_off = r * n_instr;
        let row_in = &data[row_off..row_off + n_instr];
        let row_out = &mut out[row_off..row_off + n_instr];
        let reanchor = r > 0 && r % REANCHOR_INTERVAL == 0;
        if r >= w {
            let old_in = &data[(r - w) * n_instr..(r - w + 1) * n_instr];
            for i in 0..n_instr {
                let old = old_in[i];
                if !old.is_nan() {
                    let prev_s = Dd {
                        hi: s_hi[i],
                        lo: s_lo[i],
                    };
                    let ns = prev_s.add_f64(-old);
                    err_s[i] += (prev_s.hi.abs() + old.abs() + ns.hi.abs()) * (4.0 * DD_UNIT);
                    s_hi[i] = ns.hi;
                    s_lo[i] = ns.lo;

                    let prev_w = Dd {
                        hi: w_hi[i],
                        lo: w_lo[i],
                    };
                    let nw = prev_w.add_f64(-old);
                    err_ws[i] += (prev_w.hi.abs() + old.abs() + nw.hi.abs()) * (4.0 * DD_UNIT);
                    w_hi[i] = nw.hi;
                    w_lo[i] = nw.lo;

                    cum_abs[i] += old.abs();
                    count[i] -= 1;
                    den_sum[i] -= 1;
                }
            }
        }
        for i in 0..n_instr {
            let mut s = Dd {
                hi: s_hi[i],
                lo: s_lo[i],
            };
            let prev_w = Dd {
                hi: w_hi[i],
                lo: w_lo[i],
            };
            let mut ws = prev_w.sub(s);
            let mut es = err_s[i];
            let mut ews =
                err_ws[i] + es + (prev_w.hi.abs() + s.hi.abs() + ws.hi.abs()) * (4.0 * DD_UNIT);
            let mut d = den_sum[i] - count[i];
            let v = row_in[i];
            if !v.is_nan() {
                let prev_s_abs = s.hi.abs();
                s = s.add_f64(v);
                es += (prev_s_abs + v.abs() + s.hi.abs()) * (4.0 * DD_UNIT);
                let (p_hi, p_lo) = two_prod(v, w_f);
                let prev_ws_abs = ws.hi.abs();
                ws = ws.add(Dd { hi: p_hi, lo: p_lo });
                ews += (prev_ws_abs + p_hi.abs() + ws.hi.abs()) * (4.0 * DD_UNIT);
                cum_abs[i] += v.abs();
                count[i] += 1;
                d += w_u128;
            }
            if d == 0 {
                s_hi[i] = 0.0;
                s_lo[i] = 0.0;
                w_hi[i] = 0.0;
                w_lo[i] = 0.0;
                err_s[i] = 0.0;
                err_ws[i] = 0.0;
                cum_abs[i] = 0.0;
                den_sum[i] = 0;
                row_out[i] = f64::NAN;
                continue;
            }
            if reanchor {
                let start = r + 1 - w.min(r + 1);
                let m = r - start + 1;
                let mut rs = Dd::zero();
                let mut rws = Dd::zero();
                let mut res = 0.0_f64;
                let mut rews = 0.0_f64;
                let mut rc = 0.0_f64;
                for j in 0..m {
                    let val = data[(start + j) * n_instr + i];
                    if !val.is_nan() {
                        let wt = (w - (m - 1 - j)) as f64;
                        let ps = rs.hi.abs();
                        rs = rs.add_f64(val);
                        res += (ps + val.abs() + rs.hi.abs()) * (4.0 * DD_UNIT);
                        let (ph, pl) = two_prod(val, wt);
                        let pw = rws.hi.abs();
                        rws = rws.add(Dd { hi: ph, lo: pl });
                        rews += (pw + ph.abs() + rws.hi.abs()) * (4.0 * DD_UNIT);
                        rc += val.abs();
                    }
                }
                s = rs;
                ws = rws;
                es = res;
                ews = rews;
                cum_abs[i] = rc;
            }
            s_hi[i] = s.hi;
            s_lo[i] = s.lo;
            w_hi[i] = ws.hi;
            w_lo[i] = ws.lo;
            err_s[i] = es;
            err_ws[i] = ews;
            den_sum[i] = d;
            if cum_abs[i] == 0.0 {
                row_out[i] = 0.0;
                continue;
            }
            let cert = if d <= (1_u128 << 53) {
                let d_f = d as f64;
                let q = ws.div_f64(d_f);
                let total_err = ews + ws.hi.abs() * (2.0 * DD_UNIT);
                certify_f64(q, total_err / d_f)
            } else {
                None
            };
            if let Some(val) = cert {
                row_out[i] = val;
            } else {
                let start = r + 1 - w.min(r + 1);
                let col_win = extract_col_window(&data, n_instr, i, start, r);
                row_out[i] = exact_window_decay_linear(&col_win, w);
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TsRegKind {
    Slope,
    Rsquare,
    Resi,
}

#[inline]
fn exact_window_regression(slice: &[f64], kind: TsRegKind) -> f64 {
    let m = slice.len();
    let mut moments = ExactDyadicBivariateMoments::default();
    for (j, &v) in slice.iter().enumerate() {
        if !v.is_nan() {
            if v.is_infinite() {
                return f64::NAN;
            }
            moments.push(&BigInt::from(j), &finite_binary_integer(v));
        }
    }
    if moments.y.count < 2 {
        return f64::NAN;
    }
    let dispersion_time = moments.x.centered_numerator();
    if dispersion_time.is_zero() {
        return f64::NAN;
    }
    let cross = moments.cross_numerator();
    match kind {
        TsRegKind::Slope => rounded_f64_from_big_ratio(&cross, &dispersion_time, -1074),
        TsRegKind::Rsquare => {
            let dispersion_response = moments.y.centered_numerator();
            if dispersion_response.is_zero() {
                return f64::NAN;
            }
            let num = BigInt::from_biguint(Sign::Plus, cross.magnitude() * cross.magnitude());
            let den = &dispersion_time * &dispersion_response;
            rounded_f64_from_big_ratio(&num, &den, 0)
        }
        TsRegKind::Resi => {
            let cur = slice[m - 1];
            if cur.is_nan() {
                return f64::NAN;
            }
            let count = BigUint::from(moments.y.count);
            let count_int = BigInt::from(moments.y.count);
            let disp_t_int = BigInt::from_biguint(Sign::Plus, dispersion_time.clone());
            let current = finite_binary_integer(cur);
            let centered_cur_t = &count_int * BigInt::from(m - 1) - &moments.x.sum;
            let res_num = &count_int * &disp_t_int * current
                - &disp_t_int * &moments.y.sum
                - &cross * centered_cur_t;
            let res_den = count * dispersion_time;
            rounded_f64_from_big_ratio(&res_num, &res_den, -1074)
        }
    }
}

/// Unified row-major O(1)-sliding certified Double-Double `ts_slope` / `ts_rsquare` / `ts_resi`.
pub(crate) fn panel_ts_regression(
    x: ArrayView2<'_, f64>,
    w: usize,
    kind: TsRegKind,
) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let w = w.max(1);
    let w_unit = (w.min(n_rows) as f64 + 1.0) * DD_UNIT;
    let need_syy = kind == TsRegKind::Rsquare;

    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut count = vec![0_usize; n_instr];
    let mut st = vec![0_u128; n_instr];
    let mut stt = vec![0_u128; n_instr];
    let mut sy_hi = vec![0.0_f64; n_instr];
    let mut sy_lo = vec![0.0_f64; n_instr];
    let mut sty_hi = vec![0.0_f64; n_instr];
    let mut sty_lo = vec![0.0_f64; n_instr];
    let mut syy_hi = if need_syy {
        vec![0.0_f64; n_instr]
    } else {
        Vec::new()
    };
    let mut syy_lo = if need_syy {
        vec![0.0_f64; n_instr]
    } else {
        Vec::new()
    };
    let mut cum_ay = vec![0.0_f64; n_instr];
    let mut cum_aty = vec![0.0_f64; n_instr];
    let mut cum_ayy = if need_syy {
        vec![0.0_f64; n_instr]
    } else {
        Vec::new()
    };

    for r in 0..n_rows {
        let row_off = r * n_instr;
        let row_in = &data[row_off..row_off + n_instr];
        let row_out = &mut out[row_off..row_off + n_instr];
        let r_u = r as u128;
        let r_f = r as f64;
        if r >= w {
            let old_r = r - w;
            let old_u = old_r as u128;
            let old_f = old_r as f64;
            let old_in = &data[old_r * n_instr..(old_r + 1) * n_instr];
            for i in 0..n_instr {
                let oy = old_in[i];
                if !oy.is_nan() {
                    count[i] -= 1;
                    st[i] -= old_u;
                    stt[i] -= old_u * old_u;
                    let nsy = Dd {
                        hi: sy_hi[i],
                        lo: sy_lo[i],
                    }
                    .add_f64(-oy);
                    sy_hi[i] = nsy.hi;
                    sy_lo[i] = nsy.lo;
                    let (p_hi, p_lo) = two_prod(old_f, oy);
                    let nsty = Dd {
                        hi: sty_hi[i],
                        lo: sty_lo[i],
                    }
                    .sub(Dd { hi: p_hi, lo: p_lo });
                    sty_hi[i] = nsty.hi;
                    sty_lo[i] = nsty.lo;
                    cum_ay[i] += oy.abs();
                    cum_aty[i] += p_hi.abs();
                    if need_syy {
                        let (q_hi, q_lo) = two_prod(oy, oy);
                        let nsyy = Dd {
                            hi: syy_hi[i],
                            lo: syy_lo[i],
                        }
                        .sub(Dd { hi: q_hi, lo: q_lo });
                        syy_hi[i] = nsyy.hi;
                        syy_lo[i] = nsyy.lo;
                        cum_ayy[i] += q_hi.abs();
                    }
                }
            }
        }
        for i in 0..n_instr {
            let vy = row_in[i];
            if !vy.is_nan() {
                count[i] += 1;
                st[i] += r_u;
                stt[i] += r_u * r_u;
                let nsy = Dd {
                    hi: sy_hi[i],
                    lo: sy_lo[i],
                }
                .add_f64(vy);
                sy_hi[i] = nsy.hi;
                sy_lo[i] = nsy.lo;
                let (p_hi, p_lo) = two_prod(r_f, vy);
                let nsty = Dd {
                    hi: sty_hi[i],
                    lo: sty_lo[i],
                }
                .add(Dd { hi: p_hi, lo: p_lo });
                sty_hi[i] = nsty.hi;
                sty_lo[i] = nsty.lo;
                cum_ay[i] += vy.abs();
                cum_aty[i] += p_hi.abs();
                if need_syy {
                    let (q_hi, q_lo) = two_prod(vy, vy);
                    let nsyy = Dd {
                        hi: syy_hi[i],
                        lo: syy_lo[i],
                    }
                    .add(Dd { hi: q_hi, lo: q_lo });
                    syy_hi[i] = nsyy.hi;
                    syy_lo[i] = nsyy.lo;
                    cum_ayy[i] += q_hi.abs();
                }
            }
            let c_u = count[i];
            if c_u < 2 {
                if c_u == 0 {
                    st[i] = 0;
                    stt[i] = 0;
                    sy_hi[i] = 0.0;
                    sy_lo[i] = 0.0;
                    sty_hi[i] = 0.0;
                    sty_lo[i] = 0.0;
                    cum_ay[i] = 0.0;
                    cum_aty[i] = 0.0;
                    if need_syy {
                        syy_hi[i] = 0.0;
                        syy_lo[i] = 0.0;
                        cum_ayy[i] = 0.0;
                    }
                }
                row_out[i] = f64::NAN;
                continue;
            }
            if kind == TsRegKind::Resi && vy.is_nan() {
                row_out[i] = f64::NAN;
                continue;
            }
            let disp_t_u = (c_u as u128) * stt[i] - st[i] * st[i];
            if disp_t_u == 0 {
                row_out[i] = f64::NAN;
                continue;
            }
            let c = c_u as f64;
            let disp_t = dd_from_u128(disp_t_u);
            let st_dd = dd_from_u128(st[i]);
            let sy = Dd {
                hi: sy_hi[i],
                lo: sy_lo[i],
            };
            let sty = Dd {
                hi: sty_hi[i],
                lo: sty_lo[i],
            };
            let t1 = sty.mul_f64(c);
            let t2 = sy.mul(st_dd);
            let cross = t1.sub(t2);
            let err_cross = (c * cum_aty[i] + st_dd.hi * cum_ay[i]) * (8.0 * w_unit)
                + (t1.hi.abs() + t2.hi.abs()) * (8.0 * DD_UNIT);

            let cert = match kind {
                TsRegKind::Slope => {
                    let sl = cross.div(disp_t);
                    let err_sl = err_cross / disp_t.hi + sl.hi.abs() * (8.0 * DD_UNIT);
                    certify_f64(sl, err_sl)
                }
                TsRegKind::Rsquare => {
                    let syy = Dd {
                        hi: syy_hi[i],
                        lo: syy_lo[i],
                    };
                    let y1 = syy.mul_f64(c);
                    let y2 = sy.mul(sy);
                    let disp_y = y1.sub(y2);
                    let err_dy = (c * cum_ayy[i] + 2.0 * sy.hi.abs() * cum_ay[i]) * (8.0 * w_unit)
                        + (y1.hi.abs() + y2.hi.abs()) * (8.0 * DD_UNIT);
                    if disp_y.hi > err_dy * 4.0 && disp_y.hi > SAFE_MIN && disp_y.hi < SAFE_MAX {
                        let num = cross.mul(cross);
                        let err_num = 2.0 * cross.hi.abs() * err_cross
                            + err_cross * err_cross
                            + num.hi * (4.0 * DD_UNIT);
                        let den = disp_t.mul(disp_y);
                        let err_den = disp_t.hi * err_dy + den.hi * (4.0 * DD_UNIT);
                        if den.hi > err_den * 4.0 && den.hi > SAFE_MIN && den.hi < SAFE_MAX {
                            let r2 = num.div(den);
                            if r2.hi > 1e-12 && r2.hi < 1.0 - 1e-12 {
                                let err_r2 =
                                    (err_num + r2.hi * err_den) / den.hi + r2.hi * (8.0 * DD_UNIT);
                                certify_f64(r2, err_r2)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                TsRegKind::Resi => {
                    let centered_t = dd_from_i128((c_u as i128) * (r as i128) - (st[i] as i128));
                    let y_part = Dd::from_f64(vy).mul_f64(c).sub(sy);
                    let term_a = disp_t.mul(y_part);
                    let term_b = cross.mul(centered_t);
                    let res_num = term_a.sub(term_b);
                    let err_y = cum_ay[i] * (4.0 * w_unit) + y_part.hi.abs() * (4.0 * DD_UNIT);
                    let err_num = disp_t.hi * err_y
                        + centered_t.hi.abs() * err_cross
                        + (term_a.hi.abs() + term_b.hi.abs()) * (8.0 * DD_UNIT);
                    let res_den = disp_t.mul_f64(c);
                    let res = res_num.div(res_den);
                    let err_res = err_num / res_den.hi + res.hi.abs() * (8.0 * DD_UNIT);
                    certify_f64(res, err_res)
                }
            };
            if let Some(val) = cert {
                row_out[i] = val;
            } else {
                let start = r + 1 - w.min(r + 1);
                let col_win = extract_col_window(&data, n_instr, i, start, r);
                row_out[i] = exact_window_regression(&col_win, kind);
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

/// Column-blocked parallel helper (`BLOCK = 64`) for stateful rolling column kernels.
fn eval_column_blocks<F>(x: ArrayView2<'_, f64>, col_fn: F) -> Array2<f64>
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

    let blocks: Vec<(usize, usize, Vec<f64>)> = if n_rows * n_instr >= 50_000 && n_blocks >= 2 {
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

/// Unified column-blocked parallel `ts_skew` / `ts_kurt`.
pub(crate) fn panel_ts_skew_kurt(
    x: ArrayView2<'_, f64>,
    w: usize,
    min_samples: usize,
    is_kurt: bool,
) -> Array2<f64> {
    eval_column_blocks(x, |col, out| {
        if is_kurt {
            ts_kurt_into(col, out, w, min_samples);
        } else {
            ts_skew_into(col, out, w, min_samples);
        }
    })
}

// ---------------------------------------------------------------------------
// Specialized per-column ts family
// ---------------------------------------------------------------------------

/// Complete-window mean absolute deviation around one current rounded mean.
/// Each subtraction rounds before its absolute value enters the exact mean.
pub(crate) fn ts_mad(x: &[f64], w: usize) -> Vec<f64> {
    windowed(x, w, w, |window| {
        let center = exact_finite_mean(window);
        let deviations = window
            .iter()
            .map(|value| (value - center).abs())
            .collect::<Vec<_>>();
        if deviations.iter().any(|value| value.is_infinite()) {
            // Preserve raw overflow for the engine's existing output hygiene.
            f64::INFINITY
        } else {
            exact_finite_mean(&deviations)
        }
    })
}

pub(crate) fn ts_rank(x: &[f64], w: usize) -> Vec<f64> {
    windowed(x, w, 1, |win| {
        let n = win.iter().filter(|v| !v.is_nan()).count();
        if n == 0 {
            return f64::NAN;
        }
        let value = win[win.len() - 1];
        if value.is_nan() {
            return f64::NAN;
        }
        if n == 1 {
            return 0.5;
        }
        let rank = avg_rank_of_window(win, value);
        (rank - 1.0) / (n as f64 - 1.0)
    })
}

fn multiply_dynamic_limbs(limbs: &mut Vec<u64>, factor: u64) {
    let mut carry = 0_u128;
    for limb in limbs.iter_mut() {
        let product = u128::from(*limb) * u128::from(factor) + carry;
        *limb = product as u64;
        carry = product >> 64;
    }
    if carry != 0 {
        limbs.push(carry as u64);
    }
}

fn divide_dynamic_limbs_exact(limbs: &mut Vec<u64>, divisor: u64) -> bool {
    if divisor == 0 {
        return false;
    }
    let mut remainder = 0_u128;
    for limb in limbs.iter_mut().rev() {
        let numerator = (remainder << 64) | u128::from(*limb);
        *limb = (numerator / u128::from(divisor)) as u64;
        remainder = numerator % u128::from(divisor);
    }
    while limbs.len() > 1 && limbs.last() == Some(&0) {
        limbs.pop();
    }
    remainder == 0
}

fn dynamic_bit_length(limbs: &[u64]) -> usize {
    let highest = limbs.iter().rposition(|limb| *limb != 0).unwrap_or(0);
    highest * 64 + (u64::BITS - limbs[highest].leading_zeros()) as usize
}

fn dynamic_bit(limbs: &[u64], bit: usize) -> bool {
    limbs
        .get(bit / 64)
        .is_some_and(|limb| limb & (1_u64 << (bit % 64)) != 0)
}

fn dynamic_any_bit_below(limbs: &[u64], limit: usize) -> bool {
    let whole_limbs = (limit / 64).min(limbs.len());
    if limbs[..whole_limbs].iter().any(|limb| *limb != 0) {
        return true;
    }
    let remaining = limit % 64;
    remaining != 0
        && limbs
            .get(whole_limbs)
            .is_some_and(|limb| limb & ((1_u64 << remaining) - 1) != 0)
}

fn rounded_dynamic_right_shift(limbs: &[u64], shift: usize) -> u64 {
    let bit_length = dynamic_bit_length(limbs);
    let retained = bit_length.saturating_sub(shift);
    debug_assert!(retained <= 53);
    let mut significand = 0_u64;
    for bit in (shift..bit_length).rev() {
        significand = (significand << 1) | u64::from(dynamic_bit(limbs, bit));
    }
    if shift != 0 {
        let halfway = dynamic_bit(limbs, shift - 1);
        let below_halfway = dynamic_any_bit_below(limbs, shift - 1);
        if halfway && (below_halfway || significand & 1 != 0) {
            significand += 1;
        }
    }
    significand
}

fn rounded_f64_from_exact_product(limbs: &[u64], binary_exponent: i64, negative: bool) -> f64 {
    let bit_length = dynamic_bit_length(limbs);
    let mut highest_exponent = bit_length as i64 - 1 + binary_exponent;
    let sign = u64::from(negative) << 63;
    if highest_exponent > 1023 {
        return f64::from_bits(sign | (0x7ff_u64 << 52));
    }
    if highest_exponent >= -1022 {
        let shift = bit_length.saturating_sub(53);
        let mut significand = rounded_dynamic_right_shift(limbs, shift);
        if significand == 1_u64 << 53 {
            significand >>= 1;
            highest_exponent += 1;
            if highest_exponent > 1023 {
                return f64::from_bits(sign | (0x7ff_u64 << 52));
            }
        }
        let exponent = (highest_exponent + 1023) as u64;
        return f64::from_bits(sign | exponent << 52 | (significand - (1_u64 << 52)));
    }

    let subnormal_shift = binary_exponent + 1074;
    let significand = if subnormal_shift >= 0 {
        debug_assert!(bit_length + subnormal_shift as usize <= 52);
        limbs[0] << subnormal_shift as usize
    } else {
        rounded_dynamic_right_shift(limbs, (-subnormal_shift) as usize)
    };
    f64::from_bits(sign | significand)
}

fn add_dynamic_shifted_value(accumulator: &mut Vec<u64>, value: u64, shift: usize) {
    if value == 0 {
        return;
    }
    let mut chunk = u128::from(value) << (shift % 64);
    let mut index = shift / 64;
    if accumulator.len() <= index {
        accumulator.resize(index + 1, 0);
    }
    while chunk != 0 {
        if accumulator.len() <= index {
            accumulator.push(0);
        }
        let (sum, carry) = accumulator[index].overflowing_add(chunk as u64);
        accumulator[index] = sum;
        chunk = (chunk >> 64) + u128::from(carry);
        index += 1;
    }
}

fn add_dynamic_shifted(accumulator: &mut Vec<u64>, magnitude: &[u64], shift: usize) {
    for (index, limb) in magnitude.iter().enumerate() {
        add_dynamic_shifted_value(accumulator, *limb, shift + index * 64);
    }
}

fn trim_dynamic(limbs: &mut Vec<u64>) {
    while limbs.len() > 1 && limbs.last() == Some(&0) {
        limbs.pop();
    }
}

fn compare_dynamic(left: &[u64], right: &[u64]) -> std::cmp::Ordering {
    let left_length = left
        .iter()
        .rposition(|limb| *limb != 0)
        .map_or(0, |i| i + 1);
    let right_length = right
        .iter()
        .rposition(|limb| *limb != 0)
        .map_or(0, |i| i + 1);
    left_length.cmp(&right_length).then_with(|| {
        left[..left_length]
            .iter()
            .rev()
            .cmp(right[..right_length].iter().rev())
    })
}

fn subtract_dynamic(larger: &[u64], smaller: &[u64]) -> Vec<u64> {
    let mut difference = vec![0_u64; larger.len()];
    let mut borrow = false;
    for index in 0..larger.len() {
        let rhs = smaller.get(index).copied().unwrap_or(0);
        let (without_rhs, first_borrow) = larger[index].overflowing_sub(rhs);
        let (value, second_borrow) = without_rhs.overflowing_sub(u64::from(borrow));
        difference[index] = value;
        borrow = first_borrow || second_borrow;
    }
    debug_assert!(!borrow);
    trim_dynamic(&mut difference);
    difference
}

fn exact_product_term(factors: &[f64], negate: bool) -> Option<(Vec<u64>, i64, bool)> {
    let mut magnitude = vec![1_u64];
    let mut exponent = 0_i64;
    let mut negative = negate;
    for factor in factors {
        negative ^= factor.is_sign_negative();
        let bits = factor.abs().to_bits();
        let exponent_bits = ((bits >> 52) & 0x7ff) as i64;
        let fraction = bits & ((1_u64 << 52) - 1);
        let (significand, factor_exponent) = if exponent_bits == 0 {
            (fraction, -1074)
        } else {
            ((1_u64 << 52) | fraction, exponent_bits - 1023 - 52)
        };
        if significand == 0 {
            return None;
        }
        multiply_dynamic_limbs(&mut magnitude, significand);
        exponent += factor_exponent;
    }
    Some((magnitude, exponent, negative))
}

fn exact_sma_step(alpha: f64, current: f64, previous: f64) -> f64 {
    let mut terms = Vec::with_capacity(3);
    if let Some(term) = exact_product_term(&[alpha, current], false) {
        terms.push(term);
    }
    if let Some(term) = exact_product_term(&[previous], false) {
        terms.push(term);
    }
    if let Some(term) = exact_product_term(&[alpha, previous], true) {
        terms.push(term);
    }
    if terms.is_empty() {
        return 0.0;
    }
    let base_exponent = terms
        .iter()
        .map(|(_, exponent, _)| *exponent)
        .min()
        .unwrap_or(0);
    let mut positive = vec![0_u64];
    let mut negative = vec![0_u64];
    for (magnitude, exponent, is_negative) in terms {
        let Ok(shift) = usize::try_from(exponent - base_exponent) else {
            return f64::NAN;
        };
        let accumulator = if is_negative {
            &mut negative
        } else {
            &mut positive
        };
        add_dynamic_shifted(accumulator, &magnitude, shift);
    }
    match compare_dynamic(&positive, &negative) {
        std::cmp::Ordering::Equal => 0.0,
        std::cmp::Ordering::Greater => rounded_f64_from_exact_product(
            &subtract_dynamic(&positive, &negative),
            base_exponent,
            false,
        ),
        std::cmp::Ordering::Less => rounded_f64_from_exact_product(
            &subtract_dynamic(&negative, &positive),
            base_exponent,
            true,
        ),
    }
}

pub(crate) fn finite_product(values: &[f64]) -> f64 {
    let negative = values
        .iter()
        .fold(false, |sign, value| sign ^ value.is_sign_negative());
    let has_zero = values.contains(&0.0);
    let has_infinite = values.iter().any(|value| value.is_infinite());
    if values.iter().any(|value| value.is_nan()) || (has_zero && has_infinite) {
        return f64::NAN;
    }
    if has_zero {
        return if negative { -0.0 } else { 0.0 };
    }
    if has_infinite {
        return if negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }

    let mut limbs = vec![1_u64];
    let mut binary_exponent = 0_i64;
    for value in values {
        let bits = value.abs().to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i64;
        let fraction = bits & ((1_u64 << 52) - 1);
        let (significand, value_exponent) = if exponent == 0 {
            (fraction, -1074)
        } else {
            ((1_u64 << 52) | fraction, exponent - 1023 - 52)
        };
        multiply_dynamic_limbs(&mut limbs, significand);
        binary_exponent += value_exponent;
    }
    rounded_f64_from_exact_product(&limbs, binary_exponent, negative)
}

struct ExactSlidingProduct {
    limbs: Vec<u64>,
    binary_exponent: i64,
    negative: bool,
    present: usize,
    zeros: usize,
    infinities: usize,
    corrupted: bool,
}

impl ExactSlidingProduct {
    fn update(&mut self, value: f64, arriving: bool) {
        if value.is_nan() {
            return;
        }
        if arriving {
            self.present += 1;
        } else {
            self.present -= 1;
        }
        self.negative ^= value.is_sign_negative();
        if value == 0.0 || value.is_infinite() {
            let count = if value == 0.0 {
                &mut self.zeros
            } else {
                &mut self.infinities
            };
            if arriving {
                *count += 1;
            } else {
                *count -= 1;
            }
        } else {
            let bits = value.abs().to_bits();
            let exponent = ((bits >> 52) & 0x7ff) as i64;
            let fraction = bits & ((1_u64 << 52) - 1);
            let (significand, value_exponent) = if exponent == 0 {
                (fraction, -1074)
            } else {
                ((1_u64 << 52) | fraction, exponent - 1023 - 52)
            };
            // Keep finite factors current even while zero/infinity controls
            // the output: those exceptional factors can leave the window.
            if arriving {
                multiply_dynamic_limbs(&mut self.limbs, significand);
                self.binary_exponent += value_exponent;
            } else {
                if !divide_dynamic_limbs_exact(&mut self.limbs, significand) {
                    self.corrupted = true;
                }
                self.binary_exponent -= value_exponent;
            }
        }
    }

    fn value(&self) -> f64 {
        if self.present == 0 || self.corrupted {
            return f64::NAN;
        }
        let magnitude = if self.zeros > 0 {
            0.0
        } else if self.infinities > 0 {
            f64::INFINITY
        } else {
            rounded_f64_from_exact_product(&self.limbs, self.binary_exponent, false)
        };
        if self.negative { -magnitude } else { magnitude }
    }
}

pub(crate) fn ts_product(x: &[f64], w: usize) -> Vec<f64> {
    if w >= x.len() {
        // Nothing expires in this query. Keep the exact significand product
        // across prefixes instead of rebuilding it for every output row.
        let mut limbs = vec![1_u64];
        let mut binary_exponent = 0_i64;
        let mut negative = false;
        let mut has_zero = false;
        let mut has_infinite = false;
        let mut output = Vec::with_capacity(x.len());
        for &value in x {
            if value.is_nan() {
                output.push(output.last().copied().unwrap_or(f64::NAN));
                continue;
            }
            negative ^= value.is_sign_negative();
            has_zero |= value == 0.0;
            has_infinite |= value.is_infinite();
            let magnitude = if has_zero {
                // Preserve ts_product's zero precedence even after infinity.
                0.0
            } else if has_infinite {
                f64::INFINITY
            } else {
                let bits = value.abs().to_bits();
                let exponent = ((bits >> 52) & 0x7ff) as i64;
                let fraction = bits & ((1_u64 << 52) - 1);
                let (significand, value_exponent) = if exponent == 0 {
                    (fraction, -1074)
                } else {
                    ((1_u64 << 52) | fraction, exponent - 1023 - 52)
                };
                multiply_dynamic_limbs(&mut limbs, significand);
                binary_exponent += value_exponent;
                rounded_f64_from_exact_product(&limbs, binary_exponent, false)
            };
            output.push(if negative { -magnitude } else { magnitude });
        }
        return output;
    }
    let w = w.max(1);
    let mut product = ExactSlidingProduct {
        limbs: vec![1],
        binary_exponent: 0,
        negative: false,
        present: 0,
        zeros: 0,
        infinities: 0,
        corrupted: false,
    };
    let mut output = Vec::with_capacity(x.len());
    for row in 0..x.len() {
        if row >= w {
            product.update(x[row - w], false);
        }
        product.update(x[row], true);
        output.push(product.value());
    }
    output
}

#[cfg(test)]
pub(crate) fn ts_product_sliding_reference(x: &[f64], w: usize) -> Vec<f64> {
    // Retained pre-optimization implementation, used only by genuine-input
    // regression checks to detect changes in window or rounding behavior.
    windowed(x, w, 1, |win| {
        let vals: Vec<f64> = win.iter().copied().filter(|v| !v.is_nan()).collect();
        if vals.is_empty() {
            f64::NAN
        } else if vals.contains(&0.0) {
            // Multiplication order must not turn an exact zero product into
            // `Inf * 0 = NaN` after an earlier finite-factor overflow.
            if vals
                .iter()
                .fold(false, |negative, value| negative ^ value.is_sign_negative())
            {
                -0.0
            } else {
                0.0
            }
        } else {
            finite_product(&vals)
        }
    })
}

enum PairedOlsCoefficient {
    Slope,
    Intercept,
}

fn paired_ols(
    y: &[f64],
    x: &[f64],
    w: usize,
    coefficient: PairedOlsCoefficient,
) -> Result<Vec<f64>, FactorError> {
    if y.len() != x.len() {
        return Err(FactorError::ContractViolation {
            detail: "paired OLS requires identical input lengths".to_string(),
        });
    }
    if w == 0 {
        return Err(FactorError::ContractViolation {
            detail: "paired OLS requires a positive window".to_string(),
        });
    }
    if y.iter().chain(x).any(|value| value.is_infinite()) {
        return Err(FactorError::Numerical {
            detail: "paired OLS private inputs must be finite or Missing".to_string(),
        });
    }
    let mut moments = ExactDyadicBivariateMoments::default();
    let mut output = Vec::with_capacity(y.len());
    for row in 0..y.len() {
        if y[row].is_finite() && x[row].is_finite() {
            moments.push(
                &finite_binary_integer(x[row]),
                &finite_binary_integer(y[row]),
            );
        }
        if row >= w && y[row - w].is_finite() && x[row - w].is_finite() {
            moments.remove(
                &finite_binary_integer(x[row - w]),
                &finite_binary_integer(y[row - w]),
            );
        }
        if moments.x.count < 2 {
            output.push(f64::NAN);
            continue;
        }
        let denominator = moments.x.centered_numerator();
        if denominator.is_zero() {
            output.push(f64::NAN);
            continue;
        }
        let cross = moments.cross_numerator();
        let value = match coefficient {
            PairedOlsCoefficient::Slope => rounded_f64_from_big_ratio(&cross, &denominator, 0),
            PairedOlsCoefficient::Intercept => {
                // Round the complete intercept once, independently of slope overflow.
                let numerator =
                    &moments.y.sum * BigInt::from(denominator.clone()) - cross * &moments.x.sum;
                let denominator = BigUint::from(moments.x.count) * denominator;
                rounded_f64_from_big_ratio(&numerator, &denominator, -1074)
            }
        };
        output.push(value);
    }
    Ok(output)
}

pub(crate) fn ts_ols_slope(y: &[f64], x: &[f64], w: usize) -> Result<Vec<f64>, FactorError> {
    paired_ols(y, x, w, PairedOlsCoefficient::Slope)
}

pub(crate) fn ts_ols_intercept(y: &[f64], x: &[f64], w: usize) -> Result<Vec<f64>, FactorError> {
    paired_ols(y, x, w, PairedOlsCoefficient::Intercept)
}

/// Select inclusive descending-score prefixes by exact binary64 mass, then
/// return endpoint membership or an oldest-first rounded payload sum (A-25).
pub(crate) fn ts_mass_selection(
    score: &[f64],
    mass: &[f64],
    payload: Option<&[f64]>,
    window: usize,
    numerator: usize,
    denominator: usize,
) -> Vec<f64> {
    let mut result = vec![f64::NAN; score.len()];
    if window > score.len() {
        return result;
    }
    for end in window - 1..score.len() {
        let start = end + 1 - window;
        let scores = &score[start..=end];
        let masses = &mass[start..=end];
        let values = payload.map(|values| &values[start..=end]);
        if scores.iter().any(|value| !value.is_finite())
            || masses
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
            || values.is_some_and(|values| values.iter().any(|value| !value.is_finite()))
        {
            continue;
        }
        let exact: Vec<_> = masses
            .iter()
            .map(|value| finite_binary_integer(*value))
            .collect();
        let total: BigInt = exact.iter().sum();
        let cutoff = total * numerator;
        let mut order: Vec<_> = (0..window).collect();
        order.sort_by(|&left, &right| {
            scores[right]
                .partial_cmp(&scores[left])
                .unwrap_or_else(|| scores[right].total_cmp(&scores[left]))
        });
        let mut prefix = BigInt::zero();
        let mut selected = vec![false; window];
        for index in order {
            prefix += &exact[index];
            selected[index] = &prefix * denominator <= cutoff;
        }
        result[end] = match values {
            Some(values) => values.iter().zip(selected).fold(0.0, |sum, (value, keep)| {
                sum + if keep { *value } else { 0.0 }
            }),
            None => bool01(selected[window - 1]),
        };
    }
    result
}

pub(crate) fn sma(x: &[f64], w: usize, alpha: f64) -> Vec<f64> {
    sma_with_min_samples(x, w, alpha, 1)
}

pub(crate) fn sma_with_min_samples(
    x: &[f64],
    w: usize,
    alpha: f64,
    min_samples: usize,
) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 {
        return out;
    }
    let min_n = min_samples.max(1);
    let a = alpha;
    let mut s = f64::NAN;
    let mut seen = 0usize;
    for i in 0..n {
        if x[i].is_nan() {
            out[i] = f64::NAN;
        } else {
            seen += 1;
            s = if s.is_nan() {
                x[i]
            } else if a.is_finite() && x[i].is_finite() && s.is_finite() {
                exact_sma_step(a, x[i], s)
            } else {
                a * x[i] + (1.0 - a) * s
            };
            out[i] = if seen >= min_n { s } else { f64::NAN };
        }
    }
    let _ = w;
    out
}

/// Standard exponential moving average (`alpha = 2 / (span + 1)`, `adjust=False`,
/// skipping NaNs without resetting state), emitting `NaN` until `min_samples`
/// finite observations have been seen.
pub(crate) fn ema(x: &[f64], span: usize, min_samples: usize) -> Vec<f64> {
    let alpha = 2.0 / (span.max(1) as f64 + 1.0);
    sma_with_min_samples(x, span, alpha, min_samples)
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

/// Centered Float64 rolling OLS slope `cov(x, y) / var(x)` strictly over
/// joint finite `(x, y)` pairs in the trailing `w`-session window.
/// Returns `NaN` when joint count `< max(2, min_samples)` or `sxx <= 1e-18`.
pub(crate) fn ts_regbeta(y: &[f64], x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = y.len().min(x.len());
    let w = w.max(1);
    let min_n = min_samples.max(2);
    let mut out = vec![f64::NAN; n];
    for i in 0..n {
        let start = i + 1 - w.min(i + 1);
        let mut cnt = 0usize;
        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        for j in start..=i {
            let xj = x[j];
            let yj = y[j];
            if xj.is_finite() && yj.is_finite() {
                cnt += 1;
                sum_x += xj;
                sum_y += yj;
            }
        }
        if cnt < min_n {
            continue;
        }
        let inv_n = 1.0 / (cnt as f64);
        let mx = sum_x * inv_n;
        let my = sum_y * inv_n;
        let mut sxx = 0.0_f64;
        let mut sxy = 0.0_f64;
        for j in start..=i {
            let xj = x[j];
            let yj = y[j];
            if xj.is_finite() && yj.is_finite() {
                let dx = xj - mx;
                let dy = yj - my;
                sxx += dx * dx;
                sxy += dx * dy;
            }
        }
        if sxx > 1e-18 {
            let beta = sxy / sxx;
            if beta.is_finite() {
                out[i] = beta;
            }
        }
    }
    out
}

/// Centered unbiased Fisher-Pearson rolling sample skewness matching
/// `pandas.Series.rolling(w, min_periods).skew()`.
fn ts_skew_into(x: &[f64], out: &mut [f64], w: usize, min_samples: usize) {
    let n = x.len();
    let w = w.max(1);
    let min_n = min_samples.max(3);
    out.fill(f64::NAN);
    for i in 0..n {
        let start = i + 1 - w.min(i + 1);
        let mut cnt = 0usize;
        let mut sum = 0.0_f64;
        for &v in &x[start..=i] {
            if v.is_finite() {
                cnt += 1;
                sum += v;
            }
        }
        if cnt < min_n {
            continue;
        }
        let nf = cnt as f64;
        let mean = sum / nf;
        let mut m2 = 0.0_f64;
        let mut m3 = 0.0_f64;
        for &v in &x[start..=i] {
            if v.is_finite() {
                let d = v - mean;
                let d2 = d * d;
                m2 += d2;
                m3 += d2 * d;
            }
        }
        if m2 > 1e-24 {
            let g1 = m3 / m2.powf(1.5);
            let val = (nf * (nf - 1.0).sqrt() / (nf - 2.0)) * g1;
            if val.is_finite() {
                out[i] = val;
            }
        }
    }
}

/// Centered unbiased Fisher rolling excess kurtosis matching
/// `pandas.Series.rolling(w, min_periods).kurt()`.
fn ts_kurt_into(x: &[f64], out: &mut [f64], w: usize, min_samples: usize) {
    let n = x.len();
    let w = w.max(1);
    let min_n = min_samples.max(4);
    out.fill(f64::NAN);
    for i in 0..n {
        let start = i + 1 - w.min(i + 1);
        let mut cnt = 0usize;
        let mut sum = 0.0_f64;
        for &v in &x[start..=i] {
            if v.is_finite() {
                cnt += 1;
                sum += v;
            }
        }
        if cnt < min_n {
            continue;
        }
        let nf = cnt as f64;
        let mean = sum / nf;
        let mut m2 = 0.0_f64;
        let mut m4 = 0.0_f64;
        for &v in &x[start..=i] {
            if v.is_finite() {
                let d = v - mean;
                let d2 = d * d;
                m2 += d2;
                m4 += d2 * d2;
            }
        }
        if m2 > 1e-24 {
            let denom = (nf - 2.0) * (nf - 3.0);
            let term1 = ((nf + 1.0) * nf * (nf - 1.0) / denom) * (m4 / (m2 * m2));
            let term2 = 3.0 * (nf - 1.0) * (nf - 1.0) / denom;
            let val = term1 - term2;
            if val.is_finite() {
                out[i] = val;
            }
        }
    }
}

/// Source EWM profile (A-22): each named operation rounds separately.
/// Do not fuse products, shortcut alpha endpoints, or reuse the old SMA kernel.
pub(crate) fn source_ewm_mean(
    x: &[f64],
    supplied_alpha: f64,
) -> Result<Vec<f64>, crate::error::FactorError> {
    use crate::error::FactorError;
    if !supplied_alpha.is_finite() || supplied_alpha <= 0.0 || supplied_alpha > 1.0 {
        return Err(FactorError::ContractViolation {
            detail: "operator 'ts_ewm_mean' alpha must be finite and in (0,1]".into(),
        });
    }
    let complement = 1.0 - supplied_alpha;
    let com = complement / supplied_alpha;
    // Tiny valid alpha may overflow these private coefficients to +Inf.
    let one_plus_com = 1.0 + com;
    let effective_alpha = 1.0 / one_plus_com;
    let old_factor = 1.0 - effective_alpha;
    let mut old_weight = 1.0;
    let mut new_weight = effective_alpha;
    let mut weighted = f64::NAN;
    let mut output = Vec::with_capacity(x.len());
    for (row, current) in x.iter().copied().enumerate() {
        let finite = |value: f64, stage: &str| {
            if value.is_finite() {
                Ok(value)
            } else {
                Err(FactorError::Numerical {
                    detail: format!("operator 'ts_ewm_mean' nonfinite {stage} at row {row}"),
                })
            }
        };
        if current.is_infinite() {
            return Err(FactorError::Numerical {
                detail: format!("operator 'ts_ewm_mean' nonfinite observation at row {row}"),
            });
        }
        if !weighted.is_nan() {
            old_weight = finite(old_weight * old_factor, "weight decay")?;
            if !current.is_nan() {
                if weighted != current {
                    if com == 1.0 {
                        new_weight = finite(1.0 - old_weight, "new weight")?;
                    }
                    let old_product = finite(old_weight * weighted, "old product")?;
                    let new_product = finite(new_weight * current, "new product")?;
                    let numerator = finite(old_product + new_product, "numerator")?;
                    let denominator = finite(old_weight + new_weight, "denominator")?;
                    weighted = finite(numerator / denominator, "quotient")?;
                }
                old_weight = 1.0;
            }
        } else if !current.is_nan() {
            weighted = current;
        }
        output.push(weighted);
    }
    Ok(output)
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

pub(crate) fn vec_reduce(values: &[f64], op: crate::ast::VecReduceOp) -> f64 {
    match op {
        crate::ast::VecReduceOp::Std => nanstd(values),
        crate::ast::VecReduceOp::Mean => nanmean(values),
        crate::ast::VecReduceOp::Sum => nansum(values),
        crate::ast::VecReduceOp::Min => nanmin(values),
        crate::ast::VecReduceOp::Max => nanmax(values),
        crate::ast::VecReduceOp::Count => values.iter().filter(|v| !v.is_nan()).count() as f64,
    }
}

pub(crate) fn vec_index(values: &[f64], index: usize) -> Result<f64, String> {
    values
        .get(index)
        .copied()
        .ok_or_else(|| format!("vec_index out of bounds: {index}"))
}

/// Elementwise binary/unary over matrices (rows × instruments).
pub(crate) fn elementwise_binary(
    a: ArrayView2<'_, f64>,
    b: ArrayView2<'_, f64>,
    op: &str,
) -> Result<Array2<f64>, String> {
    if a.dim() != b.dim() {
        return Err(format!(
            "binary operand shape mismatch: {:?} vs {:?}",
            a.dim(),
            b.dim()
        ));
    }
    let (rows, n) = a.dim();
    if let (Some(sa), Some(sb)) = (a.as_slice(), b.as_slice()) {
        let len = sa.len();
        let mut out = vec![0.0_f64; len];
        const PAR_THRESHOLD: usize = 131_072;
        const PAR_CHUNK: usize = 65_536;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            match op {
                "add" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = xa[i] + xb[i];
                        }
                    }),
                "sub" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = xa[i] - xb[i];
                        }
                    }),
                "mul" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = xa[i] * xb[i];
                        }
                    }),
                "div" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            let y = xb[i];
                            o[i] = if y == 0.0 { f64::NAN } else { xa[i] / y };
                        }
                    }),
                "pow" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = power_value(xa[i], xb[i]);
                        }
                    }),
                "gt" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] > xb[i]);
                        }
                    }),
                "ge" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] >= xb[i]);
                        }
                    }),
                "lt" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] < xb[i]);
                        }
                    }),
                "le" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] <= xb[i]);
                        }
                    }),
                "eq" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] == xb[i]);
                        }
                    }),
                "ne" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] != xb[i]);
                        }
                    }),
                "and" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] != 0.0 && xb[i] != 0.0);
                        }
                    }),
                "or" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            o[i] = bool01(xa[i] != 0.0 || xb[i] != 0.0);
                        }
                    }),
                "min" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            let (x, y) = (xa[i], xb[i]);
                            o[i] = if x.is_nan() || y.is_nan() {
                                f64::NAN
                            } else {
                                x.min(y)
                            };
                        }
                    }),
                "max" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .zip(sb.par_chunks(PAR_CHUNK))
                    .for_each(|((o, xa), xb)| {
                        for i in 0..o.len() {
                            let (x, y) = (xa[i], xb[i]);
                            o[i] = if x.is_nan() || y.is_nan() {
                                f64::NAN
                            } else {
                                x.max(y)
                            };
                        }
                    }),
                other => return Err(format!("unknown binary op '{other}'")),
            }
            return Array2::from_shape_vec((rows, n), out)
                .map_err(|err| format!("binary output shape error: {err}"));
        }
        match op {
            "add" => {
                for idx in 0..len {
                    out[idx] = sa[idx] + sb[idx];
                }
            }
            "sub" => {
                for idx in 0..len {
                    out[idx] = sa[idx] - sb[idx];
                }
            }
            "mul" => {
                for idx in 0..len {
                    out[idx] = sa[idx] * sb[idx];
                }
            }
            "div" => {
                for idx in 0..len {
                    let y = sb[idx];
                    out[idx] = if y == 0.0 { f64::NAN } else { sa[idx] / y };
                }
            }
            "pow" => {
                for idx in 0..len {
                    out[idx] = power_value(sa[idx], sb[idx]);
                }
            }
            "gt" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] > sb[idx]);
                }
            }
            "ge" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] >= sb[idx]);
                }
            }
            "lt" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] < sb[idx]);
                }
            }
            "le" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] <= sb[idx]);
                }
            }
            "eq" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] == sb[idx]);
                }
            }
            "ne" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] != sb[idx]);
                }
            }
            "and" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] != 0.0 && sb[idx] != 0.0);
                }
            }
            "or" => {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] != 0.0 || sb[idx] != 0.0);
                }
            }
            "min" => {
                for idx in 0..len {
                    let (x, y) = (sa[idx], sb[idx]);
                    out[idx] = if x.is_nan() || y.is_nan() {
                        f64::NAN
                    } else {
                        x.min(y)
                    };
                }
            }
            "max" => {
                for idx in 0..len {
                    let (x, y) = (sa[idx], sb[idx]);
                    out[idx] = if x.is_nan() || y.is_nan() {
                        f64::NAN
                    } else {
                        x.max(y)
                    };
                }
            }
            other => return Err(format!("unknown binary op '{other}'")),
        }
        return Array2::from_shape_vec((rows, n), out)
            .map_err(|err| format!("binary output shape error: {err}"));
    }
    let mut out = Array2::from_elem((rows, n), f64::NAN);
    for r in 0..rows {
        for i in 0..n {
            let x = a[[r, i]];
            let y = b[[r, i]];
            out[[r, i]] = binary_value(x, y, op)?;
        }
    }
    Ok(out)
}

pub(crate) fn fma_value(a: f64, b: f64, c: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        f64::NAN
    } else {
        a.mul_add(b, c)
    }
}

pub(crate) fn elementwise_fma(
    a: ArrayView2<'_, f64>,
    b: ArrayView2<'_, f64>,
    c: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    if a.dim() != b.dim() || a.dim() != c.dim() {
        return Err(format!(
            "fma operand shape mismatch: {:?}, {:?}, {:?}",
            a.dim(),
            b.dim(),
            c.dim()
        ));
    }
    Ok(Array2::from_shape_fn(a.dim(), |index| {
        fma_value(a[index], b[index], c[index])
    }))
}

pub(crate) fn elementwise_unary(a: ArrayView2<'_, f64>, op: &str) -> Result<Array2<f64>, String> {
    let (rows, n) = a.dim();
    if let Some(sa) = a.as_slice() {
        let len = sa.len();
        let mut out = vec![0.0_f64; len];
        const PAR_THRESHOLD: usize = 131_072;
        const PAR_CHUNK: usize = 65_536;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            match op {
                "neg" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = -x;
                        }
                    }),
                "abs" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = x.abs();
                        }
                    }),
                "sign" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = if x.is_nan() {
                                f64::NAN
                            } else if x == 0.0 {
                                0.0
                            } else {
                                x.signum()
                            };
                        }
                    }),
                "log" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = if !x.is_finite() || x <= 0.0 {
                                f64::NAN
                            } else {
                                certified_near_one_log(x).unwrap_or_else(|| x.ln())
                            };
                        }
                    }),
                "log10" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = if !x.is_finite() || x <= 0.0 {
                                f64::NAN
                            } else {
                                x.log10()
                            };
                        }
                    }),
                "exp" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = if !x.is_finite() {
                                f64::NAN
                            } else {
                                let v = certified_small_exp(x).unwrap_or_else(|| x.exp());
                                if v.is_finite() { v } else { f64::NAN }
                            };
                        }
                    }),
                "normal_cdf" | "norm_cdf" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = if x.is_nan() {
                                f64::NAN
                            } else {
                                alfars_finmath::norm_cdf(x)
                            };
                        }
                    }),
                "norm_pdf" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = if !x.is_finite() {
                                f64::NAN
                            } else {
                                alfars_finmath::norm_pdf(x)
                            };
                        }
                    }),
                "isnan" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = bool01(x.is_nan());
                        }
                    }),
                "isfinite" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = bool01(x.is_finite());
                        }
                    }),
                "sqrt" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = if !x.is_finite() || x < 0.0 {
                                f64::NAN
                            } else {
                                x.sqrt()
                            };
                        }
                    }),
                "not" => out
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(sa.par_chunks(PAR_CHUNK))
                    .for_each(|(o, xa)| {
                        for (dst, &x) in o.iter_mut().zip(xa.iter()) {
                            *dst = bool01(x == 0.0);
                        }
                    }),
                other => return Err(format!("unknown unary op '{other}'")),
            }
            return Array2::from_shape_vec((rows, n), out)
                .map_err(|err| format!("unary output shape error: {err}"));
        }
        match op {
            "neg" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = -x;
                }
            }
            "abs" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = x.abs();
                }
            }
            "sign" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = if x.is_nan() {
                        f64::NAN
                    } else if x == 0.0 {
                        0.0
                    } else {
                        x.signum()
                    };
                }
            }
            "log" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = if !x.is_finite() || x <= 0.0 {
                        f64::NAN
                    } else {
                        certified_near_one_log(x).unwrap_or_else(|| x.ln())
                    };
                }
            }
            "log10" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = if !x.is_finite() || x <= 0.0 {
                        f64::NAN
                    } else {
                        x.log10()
                    };
                }
            }
            "exp" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = if !x.is_finite() {
                        f64::NAN
                    } else {
                        let v = certified_small_exp(x).unwrap_or_else(|| x.exp());
                        if v.is_finite() { v } else { f64::NAN }
                    };
                }
            }
            "normal_cdf" | "norm_cdf" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = if x.is_nan() {
                        f64::NAN
                    } else {
                        alfars_finmath::norm_cdf(x)
                    };
                }
            }
            "norm_pdf" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = if !x.is_finite() {
                        f64::NAN
                    } else {
                        alfars_finmath::norm_pdf(x)
                    };
                }
            }
            "isnan" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = bool01(x.is_nan());
                }
            }
            "isfinite" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = bool01(x.is_finite());
                }
            }
            "sqrt" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = if !x.is_finite() || x < 0.0 {
                        f64::NAN
                    } else {
                        x.sqrt()
                    };
                }
            }
            "not" => {
                for (dst, &x) in out.iter_mut().zip(sa.iter()) {
                    *dst = bool01(x == 0.0);
                }
            }
            other => return Err(format!("unknown unary op '{other}'")),
        }
        return Array2::from_shape_vec((rows, n), out)
            .map_err(|err| format!("unary output shape error: {err}"));
    }
    let mut out = Array2::from_elem((rows, n), f64::NAN);
    for (dst, &x) in out.iter_mut().zip(a.iter()) {
        *dst = unary_value(x, op)?;
    }
    Ok(out)
}

fn power_value(base: f64, exponent: f64) -> f64 {
    crate::ast::power_f64(base, exponent)
}

pub(crate) fn binary_value(x: f64, y: f64, op: &str) -> Result<f64, String> {
    Ok(match op {
        "add" => x + y,
        "sub" => x - y,
        "mul" => x * y,
        "div" => {
            if y == 0.0 {
                f64::NAN
            } else {
                x / y
            }
        }
        "pow" => power_value(x, y),
        "gt" => bool01(x > y),
        "ge" => bool01(x >= y),
        "lt" => bool01(x < y),
        "le" => bool01(x <= y),
        "eq" => bool01(x == y),
        "ne" => bool01(x != y),
        "and" => bool01(x != 0.0 && y != 0.0),
        "or" => bool01(x != 0.0 || y != 0.0),
        "min" => {
            if x.is_nan() || y.is_nan() {
                f64::NAN
            } else {
                x.min(y)
            }
        }
        "max" => {
            if x.is_nan() || y.is_nan() {
                f64::NAN
            } else {
                x.max(y)
            }
        }
        other => return Err(format!("unknown binary op '{other}'")),
    })
}

/// Certify rounding near one, where a one-ulp platform exp error can be
/// amplified by later subtraction. DLMF 4.2.19 gives the exact series; after
/// term n, the absolute tail is below twice the absolute next term here.
/// Only matching rounded enclosure endpoints authorize a replacement value.
fn certified_small_exp(x: f64) -> Option<f64> {
    if !x.is_finite() || x.abs() > 1.0 / 16.0 {
        return None;
    }
    if x == 0.0 {
        return Some(1.0);
    }
    if let Some(fast) = crate::numerics::dd::certified_small_exp_dd(x) {
        return Some(fast);
    }
    let bits = x.to_bits();
    let raw_exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1_u64 << 52) - 1);
    let (mut significand, mut exponent) = if raw_exponent == 0 {
        (fraction, -1074)
    } else {
        ((1_u64 << 52) | fraction, raw_exponent - 1075)
    };
    let zeros = significand.trailing_zeros();
    significand >>= zeros;
    exponent += zeros as i32;
    let magnitude = BigInt::from(significand);
    let m = if x.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    };
    let q = BigUint::one() << (-exponent) as usize;
    let mut numerator = BigInt::one();
    let mut denominator = BigUint::one();
    let mut power = BigInt::one();
    for n in 1_u32..=32 {
        let scale = &q * n;
        power *= &m;
        numerator = numerator * BigInt::from(scale.clone()) + &power;
        denominator *= scale;
        let next_scale = &q * (n + 1);
        let center = &numerator * BigInt::from(next_scale.clone());
        let next_power = &power * &m;
        let radius = BigInt::from(next_power.magnitude() << 1_usize);
        let interval_denominator = &denominator * next_scale;
        let lower = rounded_f64_from_big_ratio(&(&center - &radius), &interval_denominator, 0);
        let upper = rounded_f64_from_big_ratio(&(&center + &radius), &interval_denominator, 0);
        if lower.to_bits() == upper.to_bits() {
            return Some(lower);
        }
    }
    // The existing platform result remains the bounded-work fallback, without
    // claiming certified rounding outside the resolved small-argument domain.
    None
}

/// DLMF 4.6.4: log(x) = 2 * sum(t^(2k+1)/(2k+1)), t=(x-1)/(x+1).
/// In this fixed domain |t|<=1/3. Exact partial sums plus a geometric tail
/// enclosure certify a replacement only when both endpoints round identically.
fn certified_near_one_log(x: f64) -> Option<f64> {
    if !(0.5..=2.0).contains(&x) {
        return None;
    }
    if x == 1.0 {
        return Some(0.0);
    }
    if let Some(fast) = crate::numerics::dd::certified_near_one_log_dd(x) {
        return Some(fast);
    }
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    let significand = (1_u64 << 52) | (bits & ((1_u64 << 52) - 1));
    let denominator = 1_u64 << (1075 - exponent);
    let difference = significand as i64 - denominator as i64;
    let sum = significand + denominator;
    let divisor = difference.unsigned_abs().gcd(&sum);
    let a = BigInt::from(difference / divisor as i64);
    let b = BigUint::from(sum / divisor);
    let a_squared = &a * &a;
    let b_squared = &b * &b;
    let mut power = a.clone();
    let mut odd_product = BigUint::one();
    let mut sum_numerator = &a << 1_usize;
    let mut sum_denominator = b;
    for odd in (1_u32..=127).step_by(2) {
        let next_odd = odd + 2;
        let next_power = &power * &a_squared;
        let scale = &b_squared * next_odd;
        let center = &sum_numerator * BigInt::from(scale.clone());
        // Tail <= 4*|t|^(odd+2)/(odd+2); common denominator includes
        // the product of the already included odd term denominators.
        let radius = BigInt::from((next_power.magnitude() * &odd_product) << 2_usize);
        let interval_denominator = &sum_denominator * scale;
        let lower = rounded_f64_from_big_ratio(&(&center - &radius), &interval_denominator, 0);
        let upper = rounded_f64_from_big_ratio(&(&center + &radius), &interval_denominator, 0);
        if lower.to_bits() == upper.to_bits() {
            return Some(lower);
        }
        sum_numerator = center + &next_power * BigInt::from(&odd_product << 1_usize);
        sum_denominator = interval_denominator;
        odd_product *= next_odd;
        power = next_power;
    }
    None
}

pub(crate) fn unary_value(x: f64, op: &str) -> Result<f64, String> {
    Ok(match op {
        "neg" => -x,
        "abs" => x.abs(),
        "sign" => {
            if x.is_nan() {
                f64::NAN
            } else if x == 0.0 {
                0.0
            } else {
                x.signum()
            }
        }
        "log" => {
            if !x.is_finite() || x <= 0.0 {
                f64::NAN
            } else {
                certified_near_one_log(x).unwrap_or_else(|| x.ln())
            }
        }
        "log10" => {
            if !x.is_finite() || x <= 0.0 {
                f64::NAN
            } else {
                x.log10()
            }
        }
        "exp" => {
            if !x.is_finite() {
                f64::NAN
            } else {
                let v = certified_small_exp(x).unwrap_or_else(|| x.exp());
                if v.is_finite() { v } else { f64::NAN }
            }
        }
        "normal_cdf" | "norm_cdf" => {
            if x.is_nan() {
                f64::NAN
            } else {
                alfars_finmath::norm_cdf(x)
            }
        }
        "norm_pdf" => {
            if !x.is_finite() {
                f64::NAN
            } else {
                alfars_finmath::norm_pdf(x)
            }
        }
        "isnan" => bool01(x.is_nan()),
        "isfinite" => bool01(x.is_finite()),
        "sqrt" => {
            if !x.is_finite() || x < 0.0 {
                f64::NAN
            } else {
                x.sqrt()
            }
        }
        "not" => bool01(x == 0.0),
        other => return Err(format!("unknown unary op '{other}'")),
    })
}

fn bool01(b: bool) -> f64 {
    if b { 1.0 } else { 0.0 }
}

/// quesval: c ≥ thr ? a : b ; quesval2: x ≥ y ? a : b
pub(crate) fn quesval(thr: &[f64], c: &[f64], a: &[f64], b: &[f64]) -> Vec<f64> {
    c.iter()
        .zip(thr.iter().zip(a.iter().zip(b.iter())))
        .map(|(c, (t, (a, b)))| {
            if c.is_nan() || t.is_nan() {
                f64::NAN
            } else if *c >= *t {
                *a
            } else {
                *b
            }
        })
        .collect()
}

pub(crate) fn quesval2(x: &[f64], y: &[f64], a: &[f64], b: &[f64]) -> Vec<f64> {
    x.iter()
        .zip(y.iter().zip(a.iter().zip(b.iter())))
        .map(|(x, (y, (a, b)))| {
            if x.is_nan() || y.is_nan() {
                f64::NAN
            } else if *x >= *y {
                *a
            } else {
                *b
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// v0.9.0 kernels (AF-065, AF-066, AF-069)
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

/// Partial-window Mean Absolute Deviation around the current window's finite mean
/// whenever `finite_count >= max(1, min_samples)`.
pub(crate) fn ts_mad_min_samples(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = min_samples.max(1);
    for (t, dst) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        let win = x.get(start..=t).unwrap_or_default();
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for &v in win {
            if v.is_finite() {
                sum += v;
                cnt += 1;
            }
        }
        if cnt < min_n {
            continue;
        }
        let mean = sum / (cnt as f64);
        let mut dev_sum = 0.0_f64;
        for &v in win {
            if v.is_finite() {
                dev_sum += (v - mean).abs();
            }
        }
        let mad = dev_sum / (cnt as f64);
        if mad.is_finite() {
            *dst = mad;
        }
    }
    out
}

/// Causal rolling sample variance (`ddof=1`), clamped `>= 0.0`, requiring
/// `finite_count >= max(2, min_samples)`.
pub(crate) fn ts_var(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = min_samples.max(2);
    for (t, dst) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        let win = x.get(start..=t).unwrap_or_default();
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for &v in win {
            if v.is_finite() {
                sum += v;
                cnt += 1;
            }
        }
        if cnt < min_n {
            continue;
        }
        let mean = sum / (cnt as f64);
        let mut m2 = 0.0_f64;
        for &v in win {
            if v.is_finite() {
                let d = v - mean;
                m2 += d * d;
            }
        }
        let var = (m2 / ((cnt - 1) as f64)).max(0.0);
        if var.is_finite() {
            *dst = var;
        }
    }
    out
}

/// Causal rolling z-score `(x_t - mu_w) / sd_w` (`ddof=1`) with scale-relative
/// variance floor `m2 > max(1e-30, n * (1e-12 * mean(|x|))^2)`.
pub(crate) fn ts_zscore(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = min_samples.max(2);
    for (t, (dst, &xt)) in out.iter_mut().zip(x.iter()).enumerate() {
        if !xt.is_finite() {
            continue;
        }
        let start = t + 1 - w.min(t + 1);
        let win = x.get(start..=t).unwrap_or_default();
        let mut sum = 0.0_f64;
        let mut sum_abs = 0.0_f64;
        let mut cnt = 0usize;
        for &v in win {
            if v.is_finite() {
                sum += v;
                sum_abs += v.abs();
                cnt += 1;
            }
        }
        if cnt < min_n {
            continue;
        }
        let nf = cnt as f64;
        let mean = sum / nf;
        let floor = 1e-30_f64.max(nf * (1e-12 * (sum_abs / nf)).powi(2));
        let mut m2 = 0.0_f64;
        for &v in win {
            if v.is_finite() {
                let d = v - mean;
                m2 += d * d;
            }
        }
        if !m2.is_finite() || m2 <= floor {
            continue;
        }
        let sd = (m2 / ((cnt - 1) as f64)).sqrt();
        let z = (xt - mean) / sd;
        if z.is_finite() {
            *dst = z;
        }
    }
    out
}

fn average_ranks(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut order: Vec<(f64, usize)> = values
        .iter()
        .enumerate()
        .map(|(idx, &v)| (if v == 0.0 { 0.0 } else { v }, idx))
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut ranks = vec![0.0_f64; n];
    let mut start = 0;
    while start < n {
        let Some(&(start_val, _)) = order.get(start) else {
            break;
        };
        let mut end = start + 1;
        while order.get(end).is_some_and(|&(v, _)| v == start_val) {
            end += 1;
        }
        let avg = 0.5 * ((start + 1 + end) as f64);
        for &(_, orig_idx) in order.get(start..end).unwrap_or_default() {
            if let Some(slot) = ranks.get_mut(orig_idx) {
                *slot = avg;
            }
        }
        start = end;
    }
    ranks
}

/// Causal rolling Spearman rank correlation over jointly finite `(y, x)` pairs
/// using average ranks for ties, clamped to `[-1, 1]`.
pub(crate) fn ts_rankcorr(y: &[f64], x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = y.len().min(x.len());
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = min_samples.max(2);
    let mut ys = Vec::with_capacity(w);
    let mut xs = Vec::with_capacity(w);
    for (t, dst) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        ys.clear();
        xs.clear();
        for (&yv, &xv) in y
            .get(start..=t)
            .unwrap_or_default()
            .iter()
            .zip(x.get(start..=t).unwrap_or_default().iter())
        {
            if yv.is_finite() && xv.is_finite() {
                ys.push(yv);
                xs.push(xv);
            }
        }
        let cnt = ys.len();
        if cnt < min_n {
            continue;
        }
        let ry = average_ranks(&ys);
        let rx = average_ranks(&xs);
        let mean_r = 0.5 * ((cnt + 1) as f64);
        let mut syy = 0.0_f64;
        let mut sxx = 0.0_f64;
        let mut sxy = 0.0_f64;
        for (&ryi, &rxi) in ry.iter().zip(rx.iter()) {
            let dy = ryi - mean_r;
            let dx = rxi - mean_r;
            syy += dy * dy;
            sxx += dx * dx;
            sxy += dy * dx;
        }
        if syy > 1e-30 && sxx > 1e-30 {
            let rho = sxy / (sxx * syy).sqrt();
            if rho.is_finite() {
                *dst = rho.clamp(-1.0, 1.0);
            }
        }
    }
    out
}

/// Causal rolling linear time-trend slope over finite `(t_idx, x)` pairs
/// with `finite_count >= max(2, min_samples)`.
pub(crate) fn ts_slope_min_samples(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = min_samples.max(2);
    for (t, dst) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        let win = x.get(start..=t).unwrap_or_default();
        let mut cnt = 0usize;
        let mut sum_idx = 0.0_f64;
        let mut sum_x = 0.0_f64;
        for (local, &v) in win.iter().enumerate() {
            if v.is_finite() {
                cnt += 1;
                sum_idx += local as f64;
                sum_x += v;
            }
        }
        if cnt < min_n {
            continue;
        }
        let nf = cnt as f64;
        let m_idx = sum_idx / nf;
        let m_x = sum_x / nf;
        let mut stt = 0.0_f64;
        let mut stx = 0.0_f64;
        for (local, &v) in win.iter().enumerate() {
            if v.is_finite() {
                let dt = (local as f64) - m_idx;
                let dx = v - m_x;
                stt += dt * dt;
                stx += dt * dx;
            }
        }
        let floor = 1e-30_f64.max(nf * (1e-12 * m_idx.abs()).powi(2));
        if stt > floor && stt.is_finite() {
            let slope = stx / stt;
            if slope.is_finite() {
                *dst = slope;
            }
        }
    }
    out
}

/// Causal bivariate rolling OLS residual `y_t - (alpha + beta * x_t)` with
/// `min_samples >= 2` and scale-relative `S_xx` floor.
pub(crate) fn ts_regresi_min_samples(
    y: &[f64],
    x: &[f64],
    w: usize,
    min_samples: usize,
) -> Vec<f64> {
    let n = y.len().min(x.len());
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = min_samples.max(2);
    for (t, (dst, (&yt, &xt))) in out.iter_mut().zip(y.iter().zip(x.iter())).enumerate() {
        if !yt.is_finite() || !xt.is_finite() {
            continue;
        }
        let start = t + 1 - w.min(t + 1);
        let yw = y.get(start..=t).unwrap_or_default();
        let xw = x.get(start..=t).unwrap_or_default();
        let mut cnt = 0usize;
        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        let mut sum_abs_x = 0.0_f64;
        for (&yv, &xv) in yw.iter().zip(xw.iter()) {
            if yv.is_finite() && xv.is_finite() {
                cnt += 1;
                sum_x += xv;
                sum_y += yv;
                sum_abs_x += xv.abs();
            }
        }
        if cnt < min_n {
            continue;
        }
        let nf = cnt as f64;
        let mx = sum_x / nf;
        let my = sum_y / nf;
        let floor_x = 1e-30_f64.max(nf * (1e-12 * (sum_abs_x / nf)).powi(2));
        let mut sxx = 0.0_f64;
        let mut sxy = 0.0_f64;
        for (&yv, &xv) in yw.iter().zip(xw.iter()) {
            if yv.is_finite() && xv.is_finite() {
                let dx = xv - mx;
                let dy = yv - my;
                sxx += dx * dx;
                sxy += dx * dy;
            }
        }
        if !sxx.is_finite() || sxx <= floor_x {
            continue;
        }
        let beta = sxy / sxx;
        let alpha = my - beta * mx;
        let resid = yt - (alpha + beta * xt);
        if resid.is_finite() {
            *dst = resid;
        }
    }
    out
}

/// Causal bivariate rolling OLS `R^2` in `[0, 1]` over jointly finite `(y, x)` pairs
/// with scale-relative variance floors on both `S_xx` and `S_yy`.
pub(crate) fn ts_rsquare_bivariate(y: &[f64], x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    let n = y.len().min(x.len());
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = min_samples.max(2);
    for (t, dst) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        let yw = y.get(start..=t).unwrap_or_default();
        let xw = x.get(start..=t).unwrap_or_default();
        let mut cnt = 0usize;
        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        let mut sum_abs_x = 0.0_f64;
        let mut sum_abs_y = 0.0_f64;
        for (&yv, &xv) in yw.iter().zip(xw.iter()) {
            if yv.is_finite() && xv.is_finite() {
                cnt += 1;
                sum_x += xv;
                sum_y += yv;
                sum_abs_x += xv.abs();
                sum_abs_y += yv.abs();
            }
        }
        if cnt < min_n {
            continue;
        }
        let nf = cnt as f64;
        let mx = sum_x / nf;
        let my = sum_y / nf;
        let floor_x = 1e-30_f64.max(nf * (1e-12 * (sum_abs_x / nf)).powi(2));
        let floor_y = 1e-30_f64.max(nf * (1e-12 * (sum_abs_y / nf)).powi(2));
        let mut sxx = 0.0_f64;
        let mut syy = 0.0_f64;
        let mut sxy = 0.0_f64;
        for (&yv, &xv) in yw.iter().zip(xw.iter()) {
            if yv.is_finite() && xv.is_finite() {
                let dx = xv - mx;
                let dy = yv - my;
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
            }
        }
        if !sxx.is_finite() || !syy.is_finite() || sxx <= floor_x || syy <= floor_y {
            continue;
        }
        let r2 = (sxy * sxy) / (sxx * syy);
        if r2.is_finite() {
            *dst = r2.clamp(0.0, 1.0);
        }
    }
    out
}

/// Causal consecutive-True run length (`0.0` on `0.0` or non-finite, `+1.0` on finite nonzero).
pub(crate) fn ts_streak(cond: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(cond.len());
    let mut run = 0.0_f64;
    for &c in cond {
        if c.is_finite() && c != 0.0 {
            run += 1.0;
        } else {
            run = 0.0;
        }
        out.push(run);
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CondAggKind {
    Mean,
    Sum,
    Std,
    Count,
    Max,
    Min,
}

/// Causal conditional rolling aggregation over bars in `[t - w + 1, t]` where
/// `cond` is finite nonzero and `val` is finite.
pub(crate) fn ts_cond_agg(
    val: &[f64],
    cond: &[f64],
    w: usize,
    kind: CondAggKind,
    min_samples: Option<usize>,
) -> Vec<f64> {
    let n = val.len().min(cond.len());
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 {
        return out;
    }
    let min_n = match kind {
        CondAggKind::Std => min_samples.unwrap_or(2).max(2),
        CondAggKind::Count => min_samples.unwrap_or(0),
        _ => min_samples.unwrap_or(1).max(1),
    };
    let mut matched = Vec::with_capacity(w);
    for (t, dst) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        matched.clear();
        for (&c, &v) in cond
            .get(start..=t)
            .unwrap_or_default()
            .iter()
            .zip(val.get(start..=t).unwrap_or_default().iter())
        {
            if c.is_finite() && c != 0.0 && v.is_finite() {
                matched.push(v);
            }
        }
        let cnt = matched.len();
        if cnt < min_n {
            continue;
        }
        let res = match kind {
            CondAggKind::Count => cnt as f64,
            CondAggKind::Sum => matched.iter().copied().sum(),
            CondAggKind::Mean => matched.iter().copied().sum::<f64>() / (cnt as f64),
            CondAggKind::Std => {
                let mean = matched.iter().copied().sum::<f64>() / (cnt as f64);
                let m2: f64 = matched.iter().map(|&v| (v - mean).powi(2)).sum();
                (m2 / ((cnt - 1) as f64)).max(0.0).sqrt()
            }
            CondAggKind::Max => matched
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, |acc, v| acc.max(v)),
            CondAggKind::Min => matched
                .iter()
                .copied()
                .fold(f64::INFINITY, |acc, v| acc.min(v)),
        };
        if res.is_finite() {
            *dst = res;
        }
    }
    out
}

/// Causal rolling mean of top-`k` (`largest = true`) or bottom-`k` (`largest = false`)
/// finite values in `[t - w + 1, t]`.
pub(crate) fn ts_topk_mean(
    x: &[f64],
    w: usize,
    k: usize,
    largest: bool,
    min_samples: Option<usize>,
) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || w == 0 || k == 0 || k > w {
        return out;
    }
    let min_n = k.max(min_samples.unwrap_or(k));
    let mut vals = Vec::with_capacity(w);
    for (t, dst) in out.iter_mut().enumerate() {
        let start = t + 1 - w.min(t + 1);
        vals.clear();
        for &v in x.get(start..=t).unwrap_or_default() {
            if v.is_finite() {
                vals.push(v);
            }
        }
        if vals.len() < min_n {
            continue;
        }
        vals.sort_by(f64::total_cmp);
        let slice = if largest {
            vals.get(vals.len() - k..).unwrap_or_default()
        } else {
            vals.get(..k).unwrap_or_default()
        };
        let mean = slice.iter().copied().sum::<f64>() / (k as f64);
        if mean.is_finite() {
            *dst = mean;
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

/// Elementwise `clip(x, lo, hi)` preserving `NaN` on any non-finite input or `lo > hi`.
pub(crate) fn elementwise_clip(
    x: ArrayView2<'_, f64>,
    lo: ArrayView2<'_, f64>,
    hi: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    if x.dim() != lo.dim() || x.dim() != hi.dim() {
        return Err(format!(
            "clip operand shape mismatch: {:?}, {:?}, {:?}",
            x.dim(),
            lo.dim(),
            hi.dim()
        ));
    }
    let (rows, cols) = x.dim();
    let mut out = Array2::from_elem((rows, cols), f64::NAN);
    ndarray::Zip::from(&mut out)
        .and(&x)
        .and(&lo)
        .and(&hi)
        .for_each(|dst, &xv, &lv, &hv| {
            if xv.is_finite() && lv.is_finite() && hv.is_finite() && lv <= hv {
                *dst = xv.clamp(lv, hv);
            }
        });
    Ok(out)
}

/// Elementwise `signed_power(x, p) = sign(x) * |x|^p` (`0 -> 0` for `p > 0`, `NaN` on `0^p` with `p <= 0` or non-finite/overflow).
pub(crate) fn elementwise_signed_power(
    x: ArrayView2<'_, f64>,
    p: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    if x.dim() != p.dim() {
        return Err(format!(
            "signed_power operand shape mismatch: {:?} vs {:?}",
            x.dim(),
            p.dim()
        ));
    }
    let (rows, cols) = x.dim();
    let mut out = Array2::from_elem((rows, cols), f64::NAN);
    ndarray::Zip::from(&mut out)
        .and(&x)
        .and(&p)
        .for_each(|dst, &xv, &pv| {
            if !xv.is_finite() || !pv.is_finite() {
                return;
            }
            if xv == 0.0 {
                if pv > 0.0 {
                    *dst = 0.0;
                }
                return;
            }
            let res = xv.signum() * xv.abs().powf(pv);
            if res.is_finite() {
                *dst = res;
            }
        });
    Ok(out)
}

/// Elementwise NaN-safe (`ne_safe`) and 3-valued comparison (`eq3`, `ne3`, `gt3`, `ge3`, `lt3`, `le3`).
pub(crate) fn elementwise_cmp_safe(
    a: ArrayView2<'_, f64>,
    b: ArrayView2<'_, f64>,
    op: &str,
) -> Result<Array2<f64>, String> {
    if a.dim() != b.dim() {
        return Err(format!(
            "{op} operand shape mismatch: {:?} vs {:?}",
            a.dim(),
            b.dim()
        ));
    }
    let cmp_fn: fn(f64, f64) -> bool = match op {
        "ne_safe" | "ne3" => |av, bv| av != bv,
        "eq3" => |av, bv| av == bv,
        "gt3" => |av, bv| av > bv,
        "ge3" => |av, bv| av >= bv,
        "lt3" => |av, bv| av < bv,
        "le3" => |av, bv| av <= bv,
        _ => return Err(op.to_string()),
    };
    let is_ne_safe = op == "ne_safe";
    let (rows, cols) = a.dim();
    let mut out = Array2::from_elem((rows, cols), f64::NAN);
    ndarray::Zip::from(&mut out)
        .and(&a)
        .and(&b)
        .for_each(|dst, &av, &bv| {
            if !av.is_finite() || !bv.is_finite() {
                if is_ne_safe {
                    *dst = 0.0;
                }
                return;
            }
            *dst = if cmp_fn(av, bv) { 1.0 } else { 0.0 };
        });
    Ok(out)
}

// ---------------------------------------------------------------------------
// Test-only 1D adapters delegating directly to the single unified panel kernels
// ---------------------------------------------------------------------------

#[cfg(test)]
#[inline]
fn col_view(x: &[f64]) -> ArrayView2<'_, f64> {
    ndarray::ArrayView1::from(x).insert_axis(ndarray::Axis(1))
}

#[cfg(test)]
#[inline]
fn col_vec(panel: Array2<f64>) -> Vec<f64> {
    panel.into_raw_vec_and_offset().0
}

#[cfg(test)]
pub(crate) fn ts_mean(x: &[f64], w: usize) -> Vec<f64> {
    col_vec(panel_ts_total(col_view(x), w, true))
}

#[cfg(test)]
pub(crate) fn ts_sum(x: &[f64], w: usize) -> Vec<f64> {
    col_vec(panel_ts_total(col_view(x), w, false))
}

#[cfg(test)]
pub(crate) fn ts_count(x: &[f64], w: usize) -> Vec<f64> {
    col_vec(panel_ts_count(col_view(x), w))
}

#[cfg(test)]
pub(crate) fn ts_std(x: &[f64], w: usize) -> Vec<f64> {
    col_vec(panel_ts_std(col_view(x), w))
}

#[cfg(test)]
pub(crate) fn ts_delta(x: &[f64], w: usize) -> Vec<f64> {
    col_vec(panel_ts_delta(col_view(x), w))
}

#[cfg(test)]
pub(crate) fn ts_delay(x: &[f64], w: usize) -> Vec<f64> {
    col_vec(panel_ts_delay(col_view(x), w))
}

#[cfg(test)]
pub(crate) fn ts_cov(x: &[f64], y: &[f64], w: usize) -> Vec<f64> {
    let n = x.len().min(y.len());
    col_vec(panel_ts_bivariate(
        col_view(&x[..n]),
        col_view(&y[..n]),
        w,
        false,
    ))
}

#[cfg(test)]
pub(crate) fn ts_corr(x: &[f64], y: &[f64], w: usize) -> Vec<f64> {
    let n = x.len().min(y.len());
    col_vec(panel_ts_bivariate(
        col_view(&x[..n]),
        col_view(&y[..n]),
        w,
        true,
    ))
}

#[cfg(test)]
pub(crate) fn ts_regression(x: &[f64], w: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let v = col_view(x);
    (
        col_vec(panel_ts_regression(v, w, TsRegKind::Slope)),
        col_vec(panel_ts_regression(v, w, TsRegKind::Rsquare)),
        col_vec(panel_ts_regression(v, w, TsRegKind::Resi)),
    )
}

#[cfg(test)]
pub(crate) fn ts_decay_linear(x: &[f64], w: usize) -> Vec<f64> {
    col_vec(panel_ts_decay_linear(col_view(x), w))
}

#[cfg(test)]
pub(crate) fn ts_skew(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    col_vec(panel_ts_skew_kurt(col_view(x), w, min_samples, false))
}

#[cfg(test)]
pub(crate) fn ts_kurt(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    col_vec(panel_ts_skew_kurt(col_view(x), w, min_samples, true))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expr_kernel_near_one_log_synthetic_domain_and_fallback() {
        // Explicit synthetic mathematical fixture verifying certified_near_one_log
        // across [0.5, 2.0] and unchanged fallback outside the certified interval.
        let mut in_domain = vec![
            0.5_f64,
            f64::from_bits(0.5_f64.to_bits() + 1),
            0.75,
            1.0 - 1e-12,
            f64::from_bits(1.0_f64.to_bits() - 1),
            1.0,
            f64::from_bits(1.0_f64.to_bits() + 1),
            1.0 + 1e-12,
            1.25,
            1.5,
            f64::from_bits(2.0_f64.to_bits() - 1),
            2.0,
        ];
        for i in 1..256_u32 {
            in_domain.push(0.5 + 1.5 * (f64::from(i) / 256.0));
        }
        assert_eq!(
            certified_near_one_log(1.0).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        for &x in &in_domain {
            assert!((0.5..=2.0).contains(&x));
            let certified = certified_near_one_log(x).expect("in-domain operand must certify");
            let actual = unary_value(x, "log").unwrap();
            assert_eq!(actual.to_bits(), certified.to_bits(), "x={x:?}");
            // Certified 106-bit DD + BigInt enclosure agrees with libm ln within 1 ULP.
            let libm_ln = x.ln();
            let ulp_diff = certified.to_bits().abs_diff(libm_ln.to_bits());
            assert!(
                ulp_diff <= 1,
                "x={x:?}: certified={certified:?} libm={libm_ln:?} ulp_diff={ulp_diff}"
            );
            // Symmetry check: log(x) + log(1/x) == 0 within 2e-15 on exact dyadic reciprocals.
            if x == 0.5 {
                assert_eq!(
                    certified.to_bits(),
                    (-certified_near_one_log(2.0).unwrap()).to_bits()
                );
            }
        }
        for fallback_x in [
            f64::from_bits(0.5_f64.to_bits() - 1),
            0.25,
            1e-9,
            f64::from_bits(2.0_f64.to_bits() + 1),
            3.5,
            1e6,
        ] {
            assert!(!(0.5..=2.0).contains(&fallback_x));
            assert!(certified_near_one_log(fallback_x).is_none());
            assert_eq!(
                unary_value(fallback_x, "log").unwrap().to_bits(),
                fallback_x.ln().to_bits()
            );
        }
    }

    #[test]
    fn expr_kernel_small_exp_synthetic_domain_and_fallback() {
        // Explicit synthetic mathematical fixture verifying certified_small_exp
        // across |x| <= 1/16 and unchanged fallback outside the certified interval.
        let mut in_domain = vec![
            -0.0625_f64,
            f64::from_bits((-0.0625_f64).to_bits() - 1),
            -1e-3,
            -1e-8,
            -1e-15,
            -f64::MIN_POSITIVE,
            -0.0,
            0.0,
            f64::MIN_POSITIVE,
            1e-15,
            1e-8,
            1e-3,
            f64::from_bits(0.0625_f64.to_bits() - 1),
            0.0625,
        ];
        for i in -127..=127_i32 {
            in_domain.push(f64::from(i) / 2048.0);
        }
        assert_eq!(
            certified_small_exp(0.0).unwrap().to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            certified_small_exp(-0.0).unwrap().to_bits(),
            1.0_f64.to_bits()
        );
        for &x in &in_domain {
            assert!(x.abs() <= 1.0 / 16.0);
            let certified = certified_small_exp(x).expect("small-exp operand must certify");
            let actual = unary_value(x, "exp").unwrap();
            assert_eq!(actual.to_bits(), certified.to_bits(), "x={x:?}");
            let libm_exp = x.exp();
            let ulp_diff = certified.to_bits().abs_diff(libm_exp.to_bits());
            assert!(
                ulp_diff <= 1,
                "x={x:?}: certified={certified:?} libm={libm_exp:?} ulp_diff={ulp_diff}"
            );
        }
        for fallback_x in [
            f64::from_bits((-0.0625_f64).to_bits() + 1),
            -0.5,
            -5.0,
            f64::from_bits(0.0625_f64.to_bits() + 1),
            0.5,
            5.0,
        ] {
            assert!(fallback_x.abs() > 1.0 / 16.0);
            assert!(certified_small_exp(fallback_x).is_none());
            assert_eq!(
                unary_value(fallback_x, "exp").unwrap().to_bits(),
                fallback_x.exp().to_bits()
            );
        }
    }

    #[test]
    fn expr_kernel_product_sliding_and_prefix_match_reference_synthetic() {
        // Explicit synthetic mathematical fixture exercising NaN, zero recovery,
        // negative sign alternation, overflow to infinity, and infinity expiration.
        let mut series = Vec::with_capacity(96);
        for i in 0..96_usize {
            let v = match i {
                5 | 31 | 70 => f64::NAN,
                12 | 48 => 0.0,
                20..=23 => 1e100, // product overflows to +inf, then expires cleanly
                _ => {
                    let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
                    sign * (1.0 + (i % 7) as f64 * 0.03125)
                }
            };
            series.push(v);
        }
        let mut recovered_zero = 0_usize;
        let mut recovered_infinity = 0_usize;
        for width in [0_usize, 1, 2, 4, 5, 16, 64, 96, 128] {
            let reference = ts_product_sliding_reference(&series, width);
            let actual = ts_product(&series, width);
            assert_eq!(actual.len(), reference.len());
            for row in 0..series.len() {
                if reference[row].is_nan() {
                    assert!(actual[row].is_nan(), "width={width} row={row}");
                } else {
                    assert_eq!(
                        actual[row].to_bits(),
                        reference[row].to_bits(),
                        "width={width} row={row}"
                    );
                }
                let eff = width.max(1);
                if row >= eff && actual[row].is_finite() {
                    let expired = series[row - eff];
                    recovered_zero += usize::from(expired == 0.0 && actual[row] != 0.0);
                }
                if width == 4 && row == 24 && actual[row].is_finite() {
                    recovered_infinity += 1;
                }
            }
        }
        assert!(recovered_zero > 0, "zero expiration recovery exercised");
        assert!(
            recovered_infinity > 0,
            "overflow-infinity expiration recovery exercised"
        );
    }

    #[test]
    fn expr_kernel_fma_and_normal_cdf_synthetic_contracts() {
        // Explicit synthetic mathematical contracts for fma_value, elementwise_fma,
        // and normal_cdf (symmetry, bounds, NaN propagation, exact cancellation).
        // Exact FMA avoids double-rounding cancellation: (1 + 2^-27) * (1 - 2^-27) - 1 = -2^-54.
        let eps = 2.0_f64.powi(-27);
        let fma_exact = fma_value(1.0 + eps, 1.0 - eps, -1.0);
        assert_eq!(fma_exact.to_bits(), (-2.0_f64.powi(-54)).to_bits());
        assert!(fma_value(f64::NAN, 2.0, 3.0).is_nan());
        assert!(fma_value(1.0, f64::NAN, 3.0).is_nan());
        assert!(fma_value(1.0, 2.0, f64::NAN).is_nan());

        let a =
            ndarray::Array2::from_shape_vec((4, 1), vec![1.0 + eps, -2.5, f64::NAN, 3.0]).unwrap();
        let b = ndarray::Array2::from_shape_vec((4, 1), vec![1.0 - eps, 4.0, 1.0, -0.5]).unwrap();
        let c = ndarray::Array2::from_shape_vec((4, 1), vec![-1.0, 10.0, 2.0, 1.5]).unwrap();
        let out = elementwise_fma(a.view(), b.view(), c.view()).unwrap();
        assert_eq!(out[[0, 0]].to_bits(), (-2.0_f64.powi(-54)).to_bits());
        assert_eq!(out[[1, 0]], 0.0);
        assert!(out[[2, 0]].is_nan());
        assert_eq!(out[[3, 0]], 0.0);
        // Reversed non-contiguous view produces matching elementwise bits.
        let rev_out = elementwise_fma(
            a.slice_axis(ndarray::Axis(0), ndarray::Slice::new(0, None, -1)),
            b.slice_axis(ndarray::Axis(0), ndarray::Slice::new(0, None, -1)),
            c.slice_axis(ndarray::Axis(0), ndarray::Slice::new(0, None, -1)),
        )
        .unwrap();
        for i in 0..4 {
            let expected = out[[3 - i, 0]];
            let got = rev_out[[i, 0]];
            assert!((expected.is_nan() && got.is_nan()) || expected.to_bits() == got.to_bits());
        }
        // Shape mismatch fails closed.
        assert!(
            elementwise_fma(
                a.view(),
                b.slice_axis(ndarray::Axis(0), ndarray::Slice::from(0..2)),
                c.view()
            )
            .is_err()
        );

        // normal_cdf synthetic mathematical invariants.
        assert_eq!(
            unary_value(0.0, "normal_cdf").unwrap().to_bits(),
            0.5_f64.to_bits()
        );
        assert!(unary_value(f64::NAN, "normal_cdf").unwrap().is_nan());
        let grid = [-6.0, -3.0, -1.96, -1.0, -0.5, 0.0, 0.5, 1.0, 1.96, 3.0, 6.0];
        let vals: Vec<f64> = grid
            .iter()
            .map(|&x| unary_value(x, "normal_cdf").unwrap())
            .collect();
        for &v in &vals {
            assert!(v.is_finite() && (0.0..=1.0).contains(&v));
        }
        assert!(vals.windows(2).all(|pair| pair[0] < pair[1]));
        for i in 0..grid.len() {
            let sym = vals[i] + vals[grid.len() - 1 - i];
            assert!(
                (sym - 1.0).abs() <= 2e-14,
                "symmetry error at {}: {sym}",
                grid[i]
            );
        }
    }

    #[test]
    fn expr_kernel_pairwise_corr_and_missing_residual() {
        let corr = ts_corr(&[1.0, 2.0, 100.0], &[1.0, 2.0, f64::NAN], 3);
        assert_eq!(corr[2], 1.0);

        let (_, _, residual) = ts_regression(&[1.0, 2.0, f64::NAN], 3);
        assert!(residual[2].is_nan());
    }

    #[test]
    fn expr_kernel_sliding_exact_moments_match_window_rebuild_bits() {
        fn rebuilt_pairwise(x: &[f64], y: &[f64], w: usize) -> (Vec<f64>, Vec<f64>) {
            let n = x.len().min(y.len());
            let mut covariance = Vec::with_capacity(n);
            let mut correlation = Vec::with_capacity(n);
            for i in 0..n {
                let start = i + 1 - w.max(1).min(i + 1);
                let mut moments = ExactDyadicBivariateMoments::default();
                for j in start..=i {
                    if !x[j].is_nan() && !y[j].is_nan() {
                        moments.push(&finite_binary_integer(x[j]), &finite_binary_integer(y[j]));
                    }
                }
                if moments.x.count < 2 {
                    covariance.push(f64::NAN);
                    correlation.push(f64::NAN);
                    continue;
                }
                let count = BigUint::from(moments.x.count);
                covariance.push(rounded_f64_from_big_ratio(
                    &moments.cross_numerator(),
                    &(&count * BigUint::from(moments.x.count - 1)),
                    -2148,
                ));
                let dispersion_x = moments.x.centered_numerator();
                let dispersion_y = moments.y.centered_numerator();
                if dispersion_x.is_zero() || dispersion_y.is_zero() {
                    correlation.push(f64::NAN);
                    continue;
                }
                let cross = moments.cross_numerator();
                if cross.is_zero() {
                    correlation.push(0.0);
                    continue;
                }
                correlation.push(rounded_f64_from_big_sqrt_ratio(
                    &(cross.magnitude() * cross.magnitude()),
                    &(dispersion_x * dispersion_y),
                    0,
                    cross.is_negative(),
                ));
            }
            (covariance, correlation)
        }

        fn rebuilt_regression(x: &[f64], w: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
            let mut slope = vec![f64::NAN; x.len()];
            let mut rsq = vec![f64::NAN; x.len()];
            let mut residual = vec![f64::NAN; x.len()];
            for i in 0..x.len() {
                let start = i + 1 - w.max(1).min(i + 1);
                let window = &x[start..=i];
                let mut moments = ExactDyadicBivariateMoments::default();
                for (position, value) in window.iter().enumerate() {
                    if !value.is_nan() {
                        moments.push(&BigInt::from(position), &finite_binary_integer(*value));
                    }
                }
                if moments.y.count < 2 {
                    continue;
                }
                let dispersion_time = moments.x.centered_numerator();
                if dispersion_time.is_zero() {
                    continue;
                }
                let dispersion_response = moments.y.centered_numerator();
                let cross = moments.cross_numerator();
                slope[i] = rounded_f64_from_big_ratio(&cross, &dispersion_time, -1074);
                if !dispersion_response.is_zero() {
                    rsq[i] = rounded_f64_from_big_ratio(
                        &BigInt::from_biguint(Sign::Plus, cross.magnitude() * cross.magnitude()),
                        &(&dispersion_time * &dispersion_response),
                        0,
                    );
                }
                if let Some(current) = window.last().filter(|value| !value.is_nan()) {
                    let count = BigUint::from(moments.y.count);
                    let count_integer = BigInt::from(moments.y.count);
                    let dispersion_time_integer =
                        BigInt::from_biguint(Sign::Plus, dispersion_time.clone());
                    let centered_current_time =
                        &count_integer * BigInt::from(window.len() - 1) - &moments.x.sum;
                    let residual_numerator =
                        &count_integer * &dispersion_time_integer * finite_binary_integer(*current)
                            - &dispersion_time_integer * &moments.y.sum
                            - &cross * centered_current_time;
                    residual[i] = rounded_f64_from_big_ratio(
                        &residual_numerator,
                        &(count * dispersion_time),
                        -1074,
                    );
                }
            }
            (slope, rsq, residual)
        }

        let tiny = f64::from_bits(1);
        let x = [
            -0.0,
            1.0,
            f64::NAN,
            -3.5,
            tiny,
            1.0e16,
            1.0e16 - 2.0,
            -tiny,
            7.25,
        ];
        let y = [
            2.0,
            f64::NAN,
            4.0,
            -7.0,
            -tiny,
            1.0e16 - 4.0,
            1.0e16,
            tiny,
            -2.5,
        ];
        for w in 1..=x.len() + 1 {
            let (expected_covariance, expected_correlation) = rebuilt_pairwise(&x, &y, w);
            assert_eq!(
                ts_cov(&x, &y, w)
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected_covariance
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                ts_corr(&x, &y, w)
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected_correlation
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
            let actual_regression = ts_regression(&x, w);
            let expected_regression = rebuilt_regression(&x, w);
            for (actual, expected) in [
                (&actual_regression.0, &expected_regression.0),
                (&actual_regression.1, &expected_regression.1),
                (&actual_regression.2, &expected_regression.2),
            ] {
                assert_eq!(
                    actual
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn expr_kernel_exact_dyadic_moments_match_oracle_bits() {
        assert_eq!(nanstd(&[-0.0, 0.0, -1.0]).to_bits(), 0x3fe2_79a7_4590_331c);
        assert_eq!(
            nanstd(&[2.0, -1.0, 3.0, 0.5]).to_bits(),
            0x3ffc_0000_0000_0000
        );

        let covariance = ts_cov(&[0.0, -1.0, 1.0], &[-1.0, -0.0, 0.0], 3);
        assert_eq!(covariance[2].to_bits(), 0x0000_0000_0000_0000);

        let correlation = ts_corr(&[-1.0, 0.0, 1.0, 4.0], &[0.5, 0.0, 0.0, 2.0], 3);
        assert_eq!(correlation[2].to_bits(), 0xbfeb_b67a_e858_4caa);
        assert_eq!(correlation[3].to_bits(), 0x3fef_102e_9868_d706);

        let underflow = [
            f64::from_bits(0x0000_0000_0000_0001),
            f64::from_bits(0x0000_0000_0000_0002),
            f64::from_bits(0x8000_0000_0000_0001),
            f64::from_bits(0x0010_0000_0000_0000),
        ];
        let (_, underflow_rsq, underflow_residual) = ts_regression(&underflow, 3);
        assert_eq!(underflow_rsq[2].to_bits(), 0x3fdb_6db6_db6d_b6db);
        assert_eq!(underflow_rsq[3].to_bits(), 0x3fe7_ffff_ffff_fffb);
        assert_eq!(underflow_residual[3].to_bits(), 0x0002_aaaa_aaaa_aaab);

        let (_, _, signed_zero_residual) = ts_regression(&[-0.0, 0.0, -1.0, 1.0], 3);
        assert_eq!(signed_zero_residual[2].to_bits(), 0xbfc5_5555_5555_5555);
        let (missing_position_slope, missing_position_rsq, missing_position_residual) =
            ts_regression(&[1.0, f64::NAN, 3.0], 3);
        assert_eq!(missing_position_slope[2], 1.0);
        assert_eq!(missing_position_rsq[2], 1.0);
        assert_eq!(missing_position_residual[2], 0.0);
        let (_, _, overflow_residual) =
            ts_regression(&[f64::MAX, f64::MAX, -f64::MAX, f64::MAX], 3);
        assert_eq!(overflow_residual[2].to_bits(), 0xffd5_5555_5555_5555);
        assert_eq!(overflow_residual[3].to_bits(), 0x7fe5_5555_5555_5555);
    }

    #[test]
    fn expr_kernel_exact_ratio_rounding_uses_ties_to_even() {
        let two = BigUint::from(2_u8);
        assert_eq!(
            rounded_f64_from_big_ratio(&BigInt::one(), &two, -1074).to_bits(),
            0x0000_0000_0000_0000
        );
        assert_eq!(
            rounded_f64_from_big_ratio(&-BigInt::one(), &two, -1074).to_bits(),
            0x8000_0000_0000_0000
        );
        assert_eq!(
            rounded_f64_from_big_ratio(&BigInt::from(3_u8), &two, -1074).to_bits(),
            0x0000_0000_0000_0002
        );

        let normal_denominator = BigUint::one() << 53_usize;
        let even_lower_midpoint = &normal_denominator + BigUint::one();
        let odd_lower_midpoint = &normal_denominator + BigUint::from(3_u8);
        assert_eq!(
            rounded_f64_from_big_ratio(
                &BigInt::from_biguint(Sign::Plus, even_lower_midpoint),
                &normal_denominator,
                0,
            )
            .to_bits(),
            0x3ff0_0000_0000_0000
        );
        assert_eq!(
            rounded_f64_from_big_ratio(
                &BigInt::from_biguint(Sign::Plus, odd_lower_midpoint),
                &normal_denominator,
                0,
            )
            .to_bits(),
            0x3ff0_0000_0000_0002
        );

        assert_eq!(
            rounded_f64_from_big_sqrt_ratio(&BigUint::one(), &BigUint::from(4_u8), -2148, false,)
                .to_bits(),
            0x0000_0000_0000_0000
        );
        assert_eq!(
            rounded_f64_from_big_sqrt_ratio(
                &BigUint::from(9_u8),
                &BigUint::from(4_u8),
                -2148,
                false,
            )
            .to_bits(),
            0x0000_0000_0000_0002
        );
        let root_midpoint = &normal_denominator + BigUint::one();
        assert_eq!(
            rounded_f64_from_big_sqrt_ratio(
                &(&root_midpoint * &root_midpoint),
                &(&normal_denominator * &normal_denominator),
                0,
                false,
            )
            .to_bits(),
            0x3ff0_0000_0000_0000
        );
    }

    #[test]
    fn expr_kernel_finite_extremes_are_overflow_safe() {
        assert_eq!(nanmean(&[f64::MAX, f64::MAX]), f64::MAX);
        assert_eq!(
            nanmean(&[1.0e16, 1.0, -1.0e16]).to_bits(),
            (1.0_f64 / 3.0).to_bits()
        );
        assert_eq!(
            nanmean(&[-f64::from_bits(1), 0.0]).to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(nansum(&[f64::MAX, f64::MAX, -f64::MAX]), f64::MAX);
        assert_eq!(nanstd(&[f64::MAX, f64::MAX]), 0.0);
        assert_eq!(nanmedian(&[f64::MAX, f64::MAX]), f64::MAX);
        assert_eq!(nanquantile(&[-f64::MAX, f64::MAX], 0.5), 0.0);
        assert_eq!(sma(&[f64::MAX, f64::MAX], 1, 2.0)[1], f64::MAX);

        let min_subnormal = f64::from_bits(1);
        let tiny = 1.0e-308_f64;
        let next_down = f64::from_bits(tiny.to_bits() - 1);
        let max_next_down = f64::from_bits(f64::MAX.to_bits() - 1);
        assert_eq!(
            nanmean(&[f64::MAX, max_next_down, max_next_down]),
            max_next_down
        );
        assert!(nansum(&[f64::MAX, f64::MAX, -max_next_down]).is_infinite());
        let finite_sum_left = f64::from_bits(f64::MAX.to_bits() - 3);
        let finite_sum_right = f64::from_bits(f64::MAX.to_bits() - 6);
        assert_eq!(
            nansum(&[finite_sum_left, finite_sum_left, -finite_sum_right]),
            f64::MAX
        );
        let cancellation_left = f64::from_bits(f64::MAX.to_bits() - 1);
        let cancellation_right = f64::from_bits(f64::MAX.to_bits() - 2);
        assert_eq!(
            nansum(&[
                cancellation_left,
                cancellation_left,
                -cancellation_left,
                -cancellation_right,
            ]),
            2.0_f64.powi(971)
        );
        assert_eq!(nanstd(&[tiny, next_down]), min_subnormal);
        let offset_std = nanstd(&[
            9_999_999_999_999_978.0,
            9_999_999_999_999_982.0,
            9_999_999_999_999_978.0,
        ]);
        let exact_offset_std = (16.0_f64 / 3.0).sqrt();
        assert!((offset_std - exact_offset_std).abs() <= exact_offset_std * 4.0 * f64::EPSILON);
        assert_eq!(
            nanmedian(&[min_subnormal, 2.0 * min_subnormal]),
            2.0 * min_subnormal
        );
        assert_eq!(
            nanmedian(&[-min_subnormal, 2.0 * min_subnormal]).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            nanquantile(&[min_subnormal, 2.0 * min_subnormal], 0.5),
            2.0 * min_subnormal
        );
        assert_eq!(
            nanquantile(&[-min_subnormal, 2.0 * min_subnormal], 0.5).to_bits(),
            0.0_f64.to_bits()
        );

        let corr = ts_corr(&[0.0, 1.0e154], &[0.0, 1.0e154], 2);
        assert!((corr[1] - 1.0).abs() <= 4.0 * f64::EPSILON);

        let covariance = ts_cov(&[f64::MAX, f64::MAX], &[1.0, 2.0], 2);
        assert_eq!(covariance[1], 0.0);

        let mixed_scale_covariance = ts_cov(&[tiny, next_down], &[f64::MAX, f64::MAX / 2.0], 2);
        let expected_covariance = 2.220_446_049_250_313e-16;
        assert!(mixed_scale_covariance[1] > 0.0);
        assert!(
            (mixed_scale_covariance[1] - expected_covariance).abs()
                <= expected_covariance * 8.0 * f64::EPSILON
        );
        let offset_covariance = ts_cov(
            &[9_999_999_999_999_992.0, 9_999_999_999_999_988.0, 1.0e16],
            &[
                9_999_999_999_999_990.0,
                10_000_000_000_000_014.0,
                10_000_000_000_000_012.0,
            ],
            3,
        );
        let exact_offset_covariance = 28.0 / 3.0;
        assert!(
            (offset_covariance[2] - exact_offset_covariance).abs()
                <= exact_offset_covariance * 8.0 * f64::EPSILON
        );

        let (slope, rsq, residual) = ts_regression(&[f64::MAX, f64::MAX], 2);
        assert_eq!(slope[1], 0.0);
        assert!(rsq[1].is_nan());
        assert_eq!(residual[1], 0.0);
        let (tiny_slope, tiny_rsq, tiny_residual) = ts_regression(&[tiny, next_down], 2);
        assert_eq!(tiny_slope[1], -min_subnormal);
        assert_eq!(tiny_rsq[1], 1.0);
        assert_eq!(tiny_residual[1], 0.0);
        let (offset_slope, offset_rsq, offset_residual) = ts_regression(
            &[
                9_999_999_999_999_980.0,
                9_999_999_999_999_976.0,
                9_999_999_999_999_982.0,
            ],
            3,
        );
        assert_eq!(offset_slope[2], 1.0);
        assert!((offset_rsq[2] - 3.0 / 28.0).abs() <= 4.0 * f64::EPSILON);
        assert!((offset_residual[2] - 5.0 / 3.0).abs() <= 4.0 * f64::EPSILON);

        let decay = ts_decay_linear(&[f64::MAX, f64::MAX, -f64::MAX], 3);
        assert_eq!(decay[2], 0.0);
        assert_eq!(
            ts_decay_linear(&[1.0e16, 1.0, -1.0e16], 3)[2].to_bits(),
            0xc327_af4c_4a80_aaaa
        );
        assert_eq!(ts_decay_linear(&[1.0, 2.0, 3.0], i64::MAX as usize)[2], 2.0);
        let precise_decay = ts_decay_linear(&[f64::MAX, max_next_down, max_next_down], 3);
        assert_eq!(precise_decay[2], max_next_down);

        let precise_sma = sma(&[f64::MAX, max_next_down], 2, 1.5);
        assert_eq!(precise_sma[1], max_next_down);
        let exact_sma = sma(
            &[
                f64::from_bits(0xd087_a48e_62e5_e202),
                f64::from_bits(0xd0a8_09bf_d749_7620),
            ],
            1,
            -0.25,
        );
        assert_eq!(exact_sma[1].to_bits(), 0xd066_0fc8_9157_918a);

        let product = ts_product(&[f64::MAX, f64::MAX, 0.0], 3);
        assert_eq!(product[2], 0.0);
        assert_eq!(
            ts_product(&[-0.0, 1.0], 2)[1].to_bits(),
            (-0.0_f64).to_bits()
        );
        let recovered_product = ts_product(&[f64::MAX, f64::MAX, min_subnormal], 3);
        let expected_product = (f64::MAX * min_subnormal) * f64::MAX;
        assert!(recovered_product[2].is_finite());
        assert!(
            (recovered_product[2] - expected_product).abs()
                <= expected_product * 8.0 * f64::EPSILON
        );
        let rounded_product = ts_product(&[min_subnormal, 0.75, f64::MAX], 3);
        let expected_rounded_product = (min_subnormal * f64::MAX) * 0.75;
        assert_eq!(rounded_product[2], expected_rounded_product);
        let midpoint_product = ts_product(&[min_subnormal, 0.5, 1.5], 3);
        assert_eq!(midpoint_product[2], min_subnormal);
        let exact_three_factor_product = ts_product(
            &[
                -f64::from_bits(0x44e8_2d25_6b17_1cae),
                -f64::from_bits(0x4675_b9aa_9414_06ca),
                f64::from_bits(0x4239_7aac_1baf_8c28),
            ],
            3,
        );
        assert_eq!(
            exact_three_factor_product[2].to_bits(),
            0x4dba_2350_183b_a60f
        );
    }

    #[test]
    fn expr_kernel_zero_window_is_defensively_non_panicking() {
        let x = [1.0, 2.0, 4.0];
        let y = [2.0, 3.0, 8.0];
        let same = |left: &[f64], right: &[f64]| {
            left.iter()
                .zip(right)
                .all(|(left, right)| (left.is_nan() && right.is_nan()) || left == right)
        };
        assert!(same(&ts_cov(&x, &y, 0), &ts_cov(&x, &y, 1)));
        assert!(same(&ts_corr(&x, &y, 0), &ts_corr(&x, &y, 1)));
        let zero = ts_regression(&x, 0);
        let one = ts_regression(&x, 1);
        assert!(same(&zero.0, &one.0));
        assert!(same(&zero.1, &one.1));
        assert!(same(&zero.2, &one.2));
    }

    #[test]
    fn expr_kernel_count_decay_and_sma_semantics() {
        assert_eq!(ts_count(&[f64::NAN, f64::NAN], 2), vec![0.0, 0.0]);
        assert_eq!(ts_decay_linear(&[1.0, 2.0], 3), vec![1.0, 1.6]);
        assert_eq!(sma(&[1.0, 2.0], 1, 2.0), vec![1.0, 3.0]);
        let cumulative = cumulative_sum(&[-0.0, f64::NAN, 2.0]);
        assert_eq!(cumulative[0].to_bits(), (-0.0_f64).to_bits());
        assert!(cumulative[1].is_nan());
        assert_eq!(cumulative[2], 2.0);
    }

    #[test]
    fn expr_kernel_elem_missing_and_signed_zero_semantics() {
        let sign = unary_value(-0.0, "sign").expect("registered unary operator");
        assert_eq!(sign.to_bits(), 0.0f64.to_bits());
        assert!(
            unary_value(f64::NAN, "sign")
                .expect("registered unary operator")
                .is_nan()
        );
        assert!(
            binary_value(f64::NAN, 2.0, "min")
                .expect("registered binary operator")
                .is_nan()
        );
        assert!(
            binary_value(2.0, f64::NAN, "max")
                .expect("registered binary operator")
                .is_nan()
        );
    }

    #[test]
    fn expr_kernel_quantile_domain_is_fail_closed() {
        assert!(nanquantile(&[1.0, 2.0], -0.1).is_nan());
        assert!(nanquantile(&[1.0, 2.0], 1.1).is_nan());
        assert!(nanquantile(&[1.0, 2.0], f64::NAN).is_nan());
    }

    #[test]
    fn expr_kernel_median_and_quantile_preserve_stable_numeric_zero_order() {
        let positive_zero_middle = [0.0, -0.0, -1.0];
        let negative_zero_middle = [0.0, -0.0, 1.0];

        assert_eq!(
            nanmedian(&positive_zero_middle).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            nanquantile(&positive_zero_middle, 0.5).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            nanmedian(&negative_zero_middle).to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            nanquantile(&negative_zero_middle, 0.5).to_bits(),
            (-0.0_f64).to_bits()
        );
    }

    /// Hand-computed anchors for the exact pairwise correlation/covariance
    /// class (differential refactor evidence 2026-11-15).
    ///
    /// Two complete pairs always give Pearson exactly +-1 and sample
    /// covariance exactly (x1-x2)(y1-y2)/2, independent of the offset
    /// magnitude; a constant input series has a zero denominator and yields
    /// NaN.  Pairwise-complete windows drop positions where either input is
    /// Missing.  These values are the mathematical definition, not a port of
    /// another implementation.
    #[test]
    fn expr_kernel_ts_corr_cov_pairwise_exact_hand_values() {
        assert_eq!(ts_corr(&[1.0, 2.0], &[3.0, 5.0], 2)[1], 1.0);
        assert_eq!(ts_corr(&[1.0, 2.0], &[5.0, 3.0], 2)[1], -1.0);
        // Near-constant two-point windows: the two centred deviations are
        // small but exactly representable differences of the inputs; the
        // canonical quotient is exactly -1.  A naive two-pass float64 means
        // loses them and returns -0.7071..., which is not the Pearson value.
        let near = ts_corr(&[25.9, 25.900_000_000_000_002], &[112.83, 112.11], 2);
        assert_eq!(near[1], -1.0);
        // Pairwise complete: x has a hole at row 1, leaving rows 2 and 3 as
        // the only usable pairs in the width-3 window.
        let pairs = ts_corr(&[1.0, f64::NAN, 3.0, 4.0], &[1.0, 2.0, 3.0, 4.0], 3);
        assert_eq!(pairs[2], 1.0);
        assert_eq!(pairs[3], 1.0);
        // Zero dispersion on either side -> NaN.
        assert!(ts_corr(&[2.0, 2.0, 2.0], &[1.0, 2.0, 3.0], 3)[2].is_nan());
        assert!(ts_corr(&[1.0, 2.0, 3.0], &[7.0, 7.0, 7.0], 3)[2].is_nan());
        // Covariance: (1,2),(2,4),(3,6) -> sum dx*dy = 4, ddof=1 -> 2.
        assert_eq!(ts_cov(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0], 3)[2], 2.0);
        // Pairwise (1,2),(3,6): centred products 2 and 2 -> 4/(2-1) = 4.
        assert_eq!(ts_cov(&[1.0, f64::NAN, 3.0], &[2.0, 4.0, 6.0], 3)[2], 4.0);
    }

    /// Hand-computed anchors for the A-20/A-22 recurrence class.
    ///
    /// sma/ts_ema_var round `alpha*x + (1-alpha)*state` once, carrying state
    /// across Missing rows; ts_ewm_mean uses the source Pandas weight
    /// recurrence (seed on first present, decay old_weight on every physical
    /// row, carry the prior mean on Missing, com==1 new weight).  The
    /// differential attributed long-horizon drift to this class; the actual
    /// source was a reference panel that started a year earlier, so these
    /// values pin the arithmetic itself.
    #[test]
    fn expr_kernel_sma_and_source_ewm_hand_values() {
        // alpha=1/2; row 1 Missing keeps state; row 2 = 0.5*2 + 0.5*1 = 1.5.
        let simple = sma(&[1.0, f64::NAN, 2.0], 2, 0.5);
        assert_eq!(simple.len(), 3);
        assert_eq!(simple[0], 1.0);
        assert!(simple[1].is_nan());
        assert_eq!(simple[2], 1.5);
        // alpha=1/2 on a present sequence: 1, 1.5, 2.25.
        assert_eq!(sma(&[1.0, 2.0, 3.0], 1, 0.5), vec![1.0, 1.5, 2.25]);
        // A-22 alpha=0.5: com=1, old_factor=0.5, eff=0.5.
        // seed 1; Missing row decays old_weight to 0.5 and carries 1;
        // next present: new_weight=1-0.25=0.75,
        // (0.25*1 + 0.75*2)/(0.25+0.75) = 1.75.
        let ewm = source_ewm_mean(&[1.0, f64::NAN, 2.0], 0.5).unwrap();
        assert_eq!(ewm, vec![1.0, 1.0, 1.75]);
        // Equal current preserves weighted bits and resets old_weight.
        assert_eq!(source_ewm_mean(&[2.0, 2.0], 0.5).unwrap(), vec![2.0, 2.0]);
    }

    /// Hand-computed anchors for A-23 exact paired OLS.
    ///
    /// An exactly constant predictor is Missing for both outputs.  A merely
    /// near-collinear predictor is not: the exact statistics define a finite
    /// (large) slope, and the intercept rounds the complete exact ratio, not
    /// `y_mean - rounded_slope * x_mean`.  No epsilon threshold is applied.
    #[test]
    fn expr_kernel_ts_ols_exact_constant_and_near_collinear() {
        assert!(ts_ols_slope(&[1.0, 2.0], &[5.0, 5.0], 2).expect("slope")[1].is_nan());
        assert!(ts_ols_intercept(&[1.0, 2.0], &[5.0, 5.0], 2).expect("intercept")[1].is_nan());
        let slope = ts_ols_slope(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], 3).expect("slope")[2];
        assert_eq!(slope, 1.0);
        assert_eq!(
            ts_ols_intercept(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], 3).expect("intercept")[2],
            0.0
        );
        // Witness from the Q1 differential: two predictor bits one ULP apart.
        let y1 = f64::from_bits(0x3ff8_c2a7_aadb_df19);
        let y2 = f64::from_bits(0x3ffa_a3b9_d023_5460);
        let x1 = f64::from_bits(0x3fe6_a09e_667f_3bbb);
        let x2 = f64::from_bits(0x3fe6_a09e_667f_3bcc);
        let slope = ts_ols_slope(&[y1, y2], &[x1, x2], 2).expect("slope")[1];
        let intercept = ts_ols_intercept(&[y1, y2], &[x1, x2], 2).expect("intercept")[1];
        assert_eq!(slope.to_bits(), 0x42cc_4c5c_8bbb_9ac4);
        assert_eq!(intercept.to_bits(), 0xc2c4_0289_8278_8073);
        // The two input differences are exact (Sterbenz), so f64 division is
        // the correctly rounded slope.  The complete exact intercept rounds
        // one ULP away from y1 - rounded_slope*x1.
        let rounded_slope = (y2 - y1) / (x2 - x1);
        assert_eq!(slope, rounded_slope);
        let rounded_intercept = y1 - rounded_slope * x1;
        assert_ne!(intercept.to_bits(), rounded_intercept.to_bits());
    }

    /// Exact rolling totals round the exact sum once, so cancellation order
    /// cannot flip a downstream rank tie.  Naive left-to-right addition of
    /// 1e16 + 1 - 1e16 gives 0; the exact sum is 1.
    #[test]
    fn expr_kernel_rolling_totals_round_exact_sum_once() {
        assert_eq!(ts_sum(&[1.0e16, 1.0, -1.0e16], 3)[2], 1.0);
        assert_eq!(ts_mean(&[1.0e16, 1.0, -1.0e16], 3)[2], 1.0 / 3.0);
    }

    fn assert_bits_eq(a: &[f64], b: &[f64], label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (idx, (&x, &y)) in a.iter().zip(b).enumerate() {
            if x.is_nan() && y.is_nan() {
                continue;
            }
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label} mismatch at idx={idx}: actual={x:?} ({:#x}) vs expected={y:?} ({:#x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    #[test]
    fn panel_ts_matches_exact_bigint_and_strided_bitwise() {
        let x: Vec<f64> = vec![
            10.23,
            10.25,
            f64::NAN,
            10.19,
            10.19,
            10.19,
            1e9 + 0.1,
            1e9 + 0.2,
            1e9 + 0.3,
            1e9 + 0.2,
            1e-12,
            2e-12,
            3e-12,
            f64::NAN,
            -5.5,
            5.5,
            0.0,
            0.0,
            12.3456789012345,
            12.3456789012346,
            99.99,
            100.01,
            50.0,
            50.0,
            50.0,
        ];
        let y: Vec<f64> = vec![
            100.0,
            102.5,
            103.0,
            f64::NAN,
            99.1,
            99.1,
            1e8 + 1.0,
            1e8 + 2.0,
            1e8 + 1.5,
            1e8 + 3.0,
            4e-12,
            1e-12,
            2e-12,
            5.0,
            7.5,
            -7.5,
            0.0,
            1.0,
            20.1,
            20.2,
            1.0,
            2.0,
            3.0,
            3.0,
            3.0,
        ];
        let mut mat_x = Array2::zeros((x.len(), 2));
        let mut mat_y = Array2::zeros((x.len(), 2));
        for r in 0..x.len() {
            mat_x[[r, 0]] = x[r];
            mat_x[[r, 1]] = y[r];
            mat_y[[r, 0]] = y[r];
            mat_y[[r, 1]] = x[r];
        }
        let mat_x_t = mat_x.t().as_standard_layout().to_owned();
        let mat_y_t = mat_y.t().as_standard_layout().to_owned();
        let strided_x = mat_x_t.t();
        let strided_y = mat_y_t.t();
        assert!(strided_x.as_slice().is_none());

        for w in [1, 2, 3, 5, 10] {
            let ref_mean: Vec<f64> = (0..x.len())
                .map(|r| exact_window_total(&x[r + 1 - w.min(r + 1)..=r], true))
                .collect();
            let ref_sum: Vec<f64> = (0..x.len())
                .map(|r| exact_window_total(&x[r + 1 - w.min(r + 1)..=r], false))
                .collect();
            let ref_std: Vec<f64> = (0..x.len())
                .map(|r| exact_window_std(&x[r + 1 - w.min(r + 1)..=r]))
                .collect();
            let ref_cov: Vec<f64> = (0..x.len())
                .map(|r| {
                    let s = r + 1 - w.min(r + 1);
                    exact_window_cov(&x[s..=r], &y[s..=r])
                })
                .collect();
            let ref_corr: Vec<f64> = (0..x.len())
                .map(|r| {
                    let s = r + 1 - w.min(r + 1);
                    exact_window_corr(&x[s..=r], &y[s..=r])
                })
                .collect();

            assert_bits_eq(&ts_mean(&x, w), &ref_mean, "1d mean");
            assert_bits_eq(&ts_sum(&x, w), &ref_sum, "1d sum");
            assert_bits_eq(&ts_std(&x, w), &ref_std, "1d std");
            assert_bits_eq(&ts_cov(&x, &y, w), &ref_cov, "1d cov");
            assert_bits_eq(&ts_corr(&x, &y, w), &ref_corr, "1d corr");

            let pm = panel_ts_total(mat_x.view(), w, true);
            let ps = panel_ts_std(mat_x.view(), w);
            let pcov = panel_ts_bivariate(mat_x.view(), mat_y.view(), w, false);
            let pcorr = panel_ts_bivariate(mat_x.view(), mat_y.view(), w, true);
            assert_bits_eq(&pm.column(0).to_vec(), &ref_mean, "panel mean");
            assert_bits_eq(&ps.column(0).to_vec(), &ref_std, "panel std");
            assert_bits_eq(&pcov.column(0).to_vec(), &ref_cov, "panel cov");
            assert_bits_eq(&pcorr.column(0).to_vec(), &ref_corr, "panel corr");

            // Non-contiguous strided view parity
            assert_bits_eq(
                &panel_ts_total(strided_x, w, true).column(0).to_vec(),
                &ref_mean,
                "strided mean",
            );
            assert_bits_eq(
                &panel_ts_std(strided_x, w).column(0).to_vec(),
                &ref_std,
                "strided std",
            );
            assert_bits_eq(
                &panel_ts_bivariate(strided_x, strided_y, w, true)
                    .column(0)
                    .to_vec(),
                &ref_corr,
                "strided corr",
            );
        }

        // Stress test: large window (w=250), ±0.0, and 1e160 overflow spike + expiration.
        let mut big_x = Vec::with_capacity(400);
        let mut big_y = Vec::with_capacity(400);
        for t in 0..400 {
            let v = if t == 20 {
                1e160
            } else if t % 37 == 0 {
                -0.0
            } else if t % 19 == 0 {
                f64::NAN
            } else {
                100.0 + (t as f64 * 0.13).sin() * 1e-4 + (t as f64) * 1e-3
            };
            big_x.push(v);
            big_y.push(if t % 23 == 0 {
                f64::NAN
            } else {
                50.0 + (t as f64 * 0.29).cos() * 2.0
            });
        }
        let mut mat = Array2::zeros((big_x.len(), 2));
        for r in 0..big_x.len() {
            mat[[r, 0]] = big_x[r];
            mat[[r, 1]] = big_y[r];
        }
        for w in [60, 250] {
            let ref_m: Vec<f64> = (0..big_x.len())
                .map(|r| exact_window_total(&big_x[r + 1 - w.min(r + 1)..=r], true))
                .collect();
            let ref_s: Vec<f64> = (0..big_x.len())
                .map(|r| exact_window_std(&big_x[r + 1 - w.min(r + 1)..=r]))
                .collect();
            let ref_c: Vec<f64> = (0..big_x.len())
                .map(|r| {
                    let s = r + 1 - w.min(r + 1);
                    exact_window_corr(&big_x[s..=r], &big_y[s..=r])
                })
                .collect();
            let ref_dec_x: Vec<f64> = (0..big_x.len())
                .map(|r| exact_window_decay_linear(&big_x[r + 1 - w.min(r + 1)..=r], w))
                .collect();
            let ref_dec_y: Vec<f64> = (0..big_y.len())
                .map(|r| exact_window_decay_linear(&big_y[r + 1 - w.min(r + 1)..=r], w))
                .collect();
            let ref_sl: Vec<f64> = (0..big_y.len())
                .map(|r| {
                    exact_window_regression(&big_y[r + 1 - w.min(r + 1)..=r], TsRegKind::Slope)
                })
                .collect();
            let ref_r2: Vec<f64> = (0..big_y.len())
                .map(|r| {
                    exact_window_regression(&big_y[r + 1 - w.min(r + 1)..=r], TsRegKind::Rsquare)
                })
                .collect();
            let ref_re: Vec<f64> = (0..big_y.len())
                .map(|r| exact_window_regression(&big_y[r + 1 - w.min(r + 1)..=r], TsRegKind::Resi))
                .collect();

            assert_bits_eq(&ts_mean(&big_x, w), &ref_m, "stress mean");
            assert_bits_eq(&ts_std(&big_x, w), &ref_s, "stress std");
            assert_bits_eq(&ts_corr(&big_x, &big_y, w), &ref_c, "stress corr");

            let p_dec = panel_ts_decay_linear(mat.view(), w);
            assert_bits_eq(
                &p_dec.column(0).to_vec(),
                &ref_dec_x,
                "panel decay_linear x",
            );
            assert_bits_eq(
                &p_dec.column(1).to_vec(),
                &ref_dec_y,
                "panel decay_linear y",
            );
            let p_sl = panel_ts_regression(mat.view(), w, TsRegKind::Slope);
            let p_r2 = panel_ts_regression(mat.view(), w, TsRegKind::Rsquare);
            let p_re = panel_ts_regression(mat.view(), w, TsRegKind::Resi);
            assert_bits_eq(&p_sl.column(1).to_vec(), &ref_sl, "panel ts_slope");
            assert_bits_eq(&p_r2.column(1).to_vec(), &ref_r2, "panel ts_rsquare");
            assert_bits_eq(&p_re.column(1).to_vec(), &ref_re, "panel ts_resi");
        }
    }

    #[test]
    fn panel_ts_decay_linear_adversarial_zero_run_zero_bit_diff() {
        // Adversarial counterexample from Carbon review F2:
        // Dynamic-range spike [2^106, 2^53, 1.0] followed by 500,000 zeros and a
        // near-midpoint window [2^71 - 262144, 2^71, 2^71 + 524288] with w = 3.
        let n_zeros = 500_000_usize;
        let mut xs = Vec::with_capacity(n_zeros + 6);
        xs.push(2.0_f64.powi(106));
        xs.push(2.0_f64.powi(53));
        xs.push(1.0);
        xs.resize(3 + n_zeros, 0.0);
        let p71 = 2.0_f64.powi(71);
        xs.push(p71 - 262_144.0);
        xs.push(p71);
        xs.push(p71 + 524_288.0);

        let mat = Array2::from_shape_vec((xs.len(), 1), xs.clone()).unwrap();
        let fast = panel_ts_decay_linear(mat.view(), 3);
        let last = xs.len() - 1;
        let expected = exact_window_decay_linear(&xs[last - 2..=last], 3);
        assert_eq!(
            fast[[last, 0]].to_bits(),
            expected.to_bits(),
            "row {last}: fast={:?} ({:#x}) vs exact={:?} ({:#x})",
            fast[[last, 0]],
            fast[[last, 0]].to_bits(),
            expected,
            expected.to_bits()
        );
    }

    #[test]
    fn panel_ts_min_max_argmax_argmin_quantile_skew_multi_block_match_reference() {
        // Cover NaNs, -0.0/+0.0 ties, repeated values, small & large windows, and multi-column blocks.
        let n_rows = 80;
        let n_instr = 70; // > BLOCK (64) to exercise multi-block assembly
        let mut flat = Vec::with_capacity(n_rows * n_instr);
        for r in 0..n_rows {
            for c in 0..n_instr {
                let v = match (r * 7 + c * 13) % 19 {
                    0 => f64::NAN,
                    1 => -0.0_f64,
                    2 => 0.0_f64,
                    3 => 10.0,
                    4 => 10.0,
                    k => ((k as f64) * 1.37 - 9.5) * (1.0 + 0.01 * (c as f64)),
                };
                flat.push(v);
            }
        }
        let mat = Array2::from_shape_vec((n_rows, n_instr), flat).unwrap();
        for &w in &[1usize, 5, 20, 60] {
            let f_max = panel_ts_min_max(mat.view(), w, true);
            let f_min = panel_ts_min_max(mat.view(), w, false);
            let f_amax = panel_ts_argmax_argmin(mat.view(), w, true);
            let f_amin = panel_ts_argmax_argmin(mat.view(), w, false);
            let f_med = panel_ts_quantile(mat.view(), w, 0.5);
            let f_q25 = panel_ts_quantile(mat.view(), w, 0.25);
            let f_skew = panel_ts_skew_kurt(mat.view(), w, 3, false);
            for c in [0usize, 1, 31, 63, 64, 69] {
                let col = mat.column(c).to_vec();
                let ref_max = windowed(&col, w, 1, nanmax);
                let ref_min = windowed(&col, w, 1, nanmin);
                let ref_amax = windowed(&col, w, 1, |win| {
                    let mut best = f64::NAN;
                    let mut best_idx = 0usize;
                    for (j, &v) in win.iter().enumerate() {
                        if !v.is_nan() && (best.is_nan() || v >= best) {
                            best = v;
                            best_idx = j;
                        }
                    }
                    if best.is_nan() {
                        f64::NAN
                    } else {
                        (win.len() - 1 - best_idx) as f64
                    }
                });
                let ref_amin = windowed(&col, w, 1, |win| {
                    let mut best = f64::NAN;
                    let mut best_idx = 0usize;
                    for (j, &v) in win.iter().enumerate() {
                        if !v.is_nan() && (best.is_nan() || v <= best) {
                            best = v;
                            best_idx = j;
                        }
                    }
                    if best.is_nan() {
                        f64::NAN
                    } else {
                        (win.len() - 1 - best_idx) as f64
                    }
                });
                let ref_med = windowed(&col, w, 1, |win| nanquantile(win, 0.5));
                let ref_q25 = windowed(&col, w, 1, |win| nanquantile(win, 0.25));
                let mut ref_skew = vec![f64::NAN; col.len()];
                ts_skew_into(&col, &mut ref_skew, w, 3);
                assert_bits_eq(&f_max.column(c).to_vec(), &ref_max, "panel_ts_max");
                assert_bits_eq(&f_min.column(c).to_vec(), &ref_min, "panel_ts_min");
                assert_bits_eq(&f_amax.column(c).to_vec(), &ref_amax, "panel_ts_argmax");
                assert_bits_eq(&f_amin.column(c).to_vec(), &ref_amin, "panel_ts_argmin");
                assert_bits_eq(&f_med.column(c).to_vec(), &ref_med, "panel_ts_median");
                assert_bits_eq(&f_q25.column(c).to_vec(), &ref_q25, "panel_ts_quantile_025");
                assert_bits_eq(&f_skew.column(c).to_vec(), &ref_skew, "panel_ts_skew");
            }
        }
    }

    #[test]
    fn af004_af005_scalar_and_ts_kernel_sanity() {
        assert!(unary_value(0.0, "log").unwrap().is_nan());
        assert!(unary_value(-1.0, "log").unwrap().is_nan());
        assert!(unary_value(0.0, "log10").unwrap().is_nan());
        assert!(unary_value(1000.0, "exp").unwrap().is_nan());
        assert_eq!(unary_value(f64::NAN, "isnan").unwrap(), 1.0);
        assert_eq!(unary_value(1.0, "isnan").unwrap(), 0.0);
        assert_eq!(unary_value(1.0, "isfinite").unwrap(), 1.0);
        assert_eq!(unary_value(f64::NAN, "isfinite").unwrap(), 0.0);
        assert_eq!(unary_value(f64::INFINITY, "isfinite").unwrap(), 0.0);

        let x = [1.0, 2.0, f64::NAN, 4.0, 5.0];
        let y = [3.0, 5.0, 99.0, 9.0, 11.0];
        let b = ts_regbeta(&y, &x, 5, 3);
        assert!(b[0].is_nan() && b[1].is_nan() && b[2].is_nan());
        assert!((b[3] - 2.0).abs() < 1e-12);
        assert!((b[4] - 2.0).abs() < 1e-12);

        let s = [f64::NAN, 10.0, f64::NAN, f64::NAN, 20.0, f64::NAN];
        let u = ffill(&s, None);
        assert!(u[0].is_nan());
        assert_eq!(u[1..6], [10.0, 10.0, 10.0, 20.0, 20.0]);
        let lim = ffill(&s, Some(1));
        assert!(lim[0].is_nan());
        assert_eq!(lim[1], 10.0);
        assert_eq!(lim[2], 10.0);
        assert!(lim[3].is_nan());
        assert_eq!(lim[4], 20.0);
        assert_eq!(lim[5], 20.0);

        let e = ema(&[1.0, f64::NAN, 2.0, 3.0], 3, 2);
        assert!(e[0].is_nan() && e[1].is_nan());
        assert!((e[2] - 1.5).abs() < 1e-12);
        assert!((e[3] - 2.25).abs() < 1e-12);

        let sk = ts_skew(&[1.0, 2.0, 3.0, 4.0, 10.0], 5, 3);
        assert!(sk[0].is_nan() && sk[1].is_nan());
        assert!(sk[2].abs() < 1e-12);
        assert!(sk[4] > 1.0);

        let ku = ts_kurt(&[1.0, 2.0, 3.0, 4.0, 10.0], 5, 4);
        assert!(ku[0].is_nan() && ku[1].is_nan() && ku[2].is_nan());
        assert!(ku[3].is_finite() && ku[4].is_finite());
    }
}
