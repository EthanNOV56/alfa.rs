//! Row-major panel kernels backed by `crate::numerics::{dd, exact}` (ADR-010).
//!
//! Pure 106-bit Double-Double arithmetic and certified 1D rolling accumulators
//! live in `crate::numerics::dd`, permanently breaking the baseline
//! `kernels <-> fast_rolling` cycle.

use ndarray::{Array2, ArrayView2};
use num_bigint::{BigInt, BigUint};
use num_traits::Zero;

use crate::numerics::dd::{
    DD_UNIT, Dd, SAFE_MAX, SAFE_MIN, certify_f64, dd_from_i128, dd_from_u128, exact_window_corr,
    exact_window_cov, exact_window_std, exact_window_total, two_prod,
};
use crate::numerics::exact::{
    ExactDyadicBivariateMoments, finite_binary_integer, interpolate_finite,
    rounded_f64_from_big_ratio, stable_numeric_sort,
};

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

// ---------------------------------------------------------------------------
// Row-major panel-level fast kernels (eliminate 5,265 strided column copies!)
// ---------------------------------------------------------------------------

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

/// Row-major `ts_mean` / `ts_sum` directly on a contiguous `ArrayView2`.
/// Returns `None` if `x` is non-contiguous or contains `Inf` (caller falls back).
pub(crate) fn panel_ts_total(x: ArrayView2<'_, f64>, w: usize, mean: bool) -> Option<Array2<f64>> {
    let data = x.as_slice()?;
    if data.iter().any(|v| v.is_infinite()) {
        return None;
    }
    let (n_rows, n_instr) = x.dim();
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
                let col_win = extract_col_window(data, n_instr, i, start, r);
                row_out[i] = exact_window_total(&col_win, mean);
            }
        }
    }
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

/// Row-major `ts_std` (`ddof=1`) directly on a contiguous `ArrayView2`.
pub(crate) fn panel_ts_std(x: ArrayView2<'_, f64>, w: usize) -> Option<Array2<f64>> {
    let data = x.as_slice()?;
    if data.iter().any(|v| v.is_infinite()) {
        return None;
    }
    let (n_rows, n_instr) = x.dim();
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
                let col_win = extract_col_window(data, n_instr, i, start, r);
                row_out[i] = exact_window_std(&col_win);
            }
        }
    }
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

/// Row-major `ts_cov` / `ts_correlation` directly on contiguous `ArrayView2`s.
pub(crate) fn panel_ts_bivariate(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    w: usize,
    corr: bool,
) -> Option<Array2<f64>> {
    let dx_slice = x.as_slice()?;
    let dy_slice = y.as_slice()?;
    if x.dim() != y.dim() {
        return None;
    }
    if dx_slice.iter().any(|v| v.is_infinite()) || dy_slice.iter().any(|v| v.is_infinite()) {
        return None;
    }
    let (n_rows, n_instr) = x.dim();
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
                let cx = extract_col_window(dx_slice, n_instr, i, start, r);
                let cy = extract_col_window(dy_slice, n_instr, i, start, r);
                row_out[i] = if corr {
                    exact_window_corr(&cx, &cy)
                } else {
                    exact_window_cov(&cx, &cy)
                };
            }
        }
    }
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

/// Row-major `ts_delay` directly on contiguous `ArrayView2` (zero column copy).
pub(crate) fn panel_ts_delay(x: ArrayView2<'_, f64>, w: usize) -> Option<Array2<f64>> {
    let data = x.as_slice()?;
    let (n_rows, n_instr) = x.dim();
    let w = w.max(1);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if w < n_rows {
        let copy_len = (n_rows - w) * n_instr;
        out[w * n_instr..w * n_instr + copy_len].copy_from_slice(&data[..copy_len]);
    }
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

/// Row-major `ts_delta` directly on contiguous `ArrayView2` (zero column copy).
pub(crate) fn panel_ts_delta(x: ArrayView2<'_, f64>, w: usize) -> Option<Array2<f64>> {
    let data = x.as_slice()?;
    let (n_rows, n_instr) = x.dim();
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
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

/// Row-major `ts_count` directly on contiguous `ArrayView2` (O(1) per cell, zero column copy).
pub(crate) fn panel_ts_count(x: ArrayView2<'_, f64>, w: usize) -> Option<Array2<f64>> {
    let data = x.as_slice()?;
    let (n_rows, n_instr) = x.dim();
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
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

/// Row-major `returns` (`x[t] / x[t-1] - 1`, NaN when `prev == 0.0` or non-finite).
pub(crate) fn panel_returns(x: ArrayView2<'_, f64>) -> Option<Array2<f64>> {
    let data = x.as_slice()?;
    let (n_rows, n_instr) = x.dim();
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
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

#[inline]
fn exact_window_decay_linear(slice: &[f64], w: usize) -> f64 {
    let m = slice.len();
    let mut num = BigInt::zero();
    let mut den = 0_u64;
    for (j, &v) in slice.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        let Ok(weight) = u64::try_from(w - (m - 1 - j)) else {
            return f64::NAN;
        };
        num += finite_binary_integer(v) * BigInt::from(weight);
        den += weight;
    }
    if den == 0 {
        f64::NAN
    } else {
        rounded_f64_from_big_ratio(&num, &BigUint::from(den), -1074)
    }
}

/// Row-major O(1)-sliding certified Double-Double `ts_decay_linear` / `ts_wma`.
///
/// Tracks inductive running error bounds `(err_s, err_ws)` across every update
/// (including `ws = ws - s` on zero/small rows, preventing unbounded O(r) drift
/// after an expired dynamic-range spike) and periodically re-anchors `(s, ws)`
/// from the active `w`-element window every `REANCHOR_INTERVAL` rows.
pub(crate) fn panel_ts_decay_linear(x: ArrayView2<'_, f64>, w: usize) -> Option<Array2<f64>> {
    const REANCHOR_INTERVAL: usize = 4096;
    let data = x.as_slice()?;
    if data.iter().any(|v| v.is_infinite()) {
        return None;
    }
    let (n_rows, n_instr) = x.dim();
    let w = w.max(1);
    let w_f = w as f64;
    let w_u64 = w as u64;

    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut s_hi = vec![0.0_f64; n_instr];
    let mut s_lo = vec![0.0_f64; n_instr];
    let mut w_hi = vec![0.0_f64; n_instr];
    let mut w_lo = vec![0.0_f64; n_instr];
    let mut err_s = vec![0.0_f64; n_instr];
    let mut err_ws = vec![0.0_f64; n_instr];
    let mut cum_abs = vec![0.0_f64; n_instr];
    let mut count = vec![0_u64; n_instr];
    let mut den_sum = vec![0_u64; n_instr];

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
                d += w_u64;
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
                // Periodically re-anchor active window accumulators so long streams
                // (500k+ rows) stay in the certified fast path with O(w) error.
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
            let d_f = d as f64;
            let q = ws.div_f64(d_f);
            let total_err = ews + ws.hi.abs() * (2.0 * DD_UNIT);
            if let Some(val) = certify_f64(q, total_err / d_f) {
                row_out[i] = val;
            } else {
                let start = r + 1 - w.min(r + 1);
                let col_win = extract_col_window(data, n_instr, i, start, r);
                row_out[i] = exact_window_decay_linear(&col_win, w);
            }
        }
    }
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TsRegKind {
    Slope,
    Rsquare,
    Resi,
}

#[inline]
fn exact_window_regression(slice: &[f64], kind: TsRegKind) -> f64 {
    use num_bigint::Sign;
    let m = slice.len();
    let mut moments = ExactDyadicBivariateMoments::default();
    for (j, &v) in slice.iter().enumerate() {
        if !v.is_nan() {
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

/// Row-major O(1)-sliding certified Double-Double `ts_slope` / `ts_rsquare` / `ts_resi`.
pub(crate) fn panel_ts_regression(
    x: ArrayView2<'_, f64>,
    w: usize,
    kind: TsRegKind,
) -> Option<Array2<f64>> {
    let data = x.as_slice()?;
    if data.iter().any(|v| v.is_infinite()) {
        return None;
    }
    let (n_rows, n_instr) = x.dim();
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
                let col_win = extract_col_window(data, n_instr, i, start, r);
                row_out[i] = exact_window_regression(&col_win, kind);
            }
        }
    }
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

/// Row-major O(N log N) `cs_rank` directly on contiguous `ArrayView2` (zero transpose).
pub(crate) fn panel_cs_rank(x: ArrayView2<'_, f64>) -> Option<Array2<f64>> {
    use rayon::prelude::*;

    let data = x.as_slice()?;
    let (n_rows, n_instr) = x.dim();
    if n_instr == 0 {
        return Array2::from_shape_vec((n_rows, n_instr), Vec::new()).ok();
    }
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
        out.par_chunks_mut(n_instr).enumerate().for_each_init(
            || Vec::with_capacity(n_instr),
            |ordered, (r, row_out)| {
                let row_in = &data[r * n_instr..(r + 1) * n_instr];
                rank_row(row_in, row_out, ordered);
            },
        );
    } else {
        let mut ordered = Vec::with_capacity(n_instr);
        for (r, row_out) in out.chunks_mut(n_instr).enumerate() {
            let row_in = &data[r * n_instr..(r + 1) * n_instr];
            rank_row(row_in, row_out, &mut ordered);
        }
    }
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

/// Row-major O(N log N) `cs_rank_pct` (`rank_avg / N in (0, 1]`) directly on contiguous `ArrayView2`.
pub(crate) fn panel_cs_rank_pct(x: ArrayView2<'_, f64>) -> Option<Array2<f64>> {
    use rayon::prelude::*;

    let data = x.as_slice()?;
    let (n_rows, n_instr) = x.dim();
    if n_instr == 0 {
        return Array2::from_shape_vec((n_rows, n_instr), Vec::new()).ok();
    }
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
        out.par_chunks_mut(n_instr).enumerate().for_each_init(
            || Vec::with_capacity(n_instr),
            |ordered, (r, row_out)| {
                let row_in = &data[r * n_instr..(r + 1) * n_instr];
                rank_row(row_in, row_out, ordered);
            },
        );
    } else {
        let mut ordered = Vec::with_capacity(n_instr);
        for (r, row_out) in out.chunks_mut(n_instr).enumerate() {
            let row_in = &data[r * n_instr..(r + 1) * n_instr];
            rank_row(row_in, row_out, &mut ordered);
        }
    }
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

/// Column-blocked parallel helper for rolling column kernels with cache-local transposition.
fn eval_column_blocks<F>(x: ArrayView2<'_, f64>, col_fn: F) -> Option<Array2<f64>>
where
    F: Fn(&[f64], &mut [f64]) + Sync + Send,
{
    use rayon::prelude::*;

    let data = x.as_slice()?;
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return Array2::from_shape_vec((n_rows, n_instr), Vec::new()).ok();
    }
    const BLOCK: usize = 64;
    let n_blocks = n_instr.div_ceil(BLOCK);
    let run_block = |b: usize| -> (usize, usize, Vec<f64>) {
        let c0 = b * BLOCK;
        let b_len = (n_instr - c0).min(BLOCK);
        let mut col_in = vec![0.0_f64; b_len * n_rows];
        for r in 0..n_rows {
            let src = &data[r * n_instr + c0..r * n_instr + c0 + b_len];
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
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

/// O(T * N) monotonic-deque `ts_min` / `ts_max` (bit-for-bit identical to `kernels::ts_min`/`ts_max`).
pub(crate) fn panel_ts_min_max(
    x: ArrayView2<'_, f64>,
    w: usize,
    is_max: bool,
) -> Option<Array2<f64>> {
    use std::collections::VecDeque;

    let w = w.max(1);
    eval_column_blocks(x, |col, out| {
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
            out[r] = dq.front().map_or(f64::NAN, |&(_, val)| val);
        }
    })
}

/// Fast zero-per-cell-allocation `ts_quantile` / `ts_median` (bit-for-bit identical to `kernels::ts_quantile`).
pub(crate) fn panel_ts_quantile(x: ArrayView2<'_, f64>, w: usize, q: f64) -> Option<Array2<f64>> {
    let (n_rows, n_instr) = x.dim();
    if !q.is_finite() || !(0.0..=1.0).contains(&q) {
        return Some(Array2::from_elem((n_rows, n_instr), f64::NAN));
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
                        debug_assert!(evict_pos < sorted.len() && sorted[evict_pos] == old);
                        sorted.remove(evict_pos);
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

/// Column-blocked parallel `ts_skew` / `ts_kurt` (bit-for-bit identical to `kernels::ts_skew`/`ts_kurt`).
pub(crate) fn panel_ts_skew_kurt(
    x: ArrayView2<'_, f64>,
    w: usize,
    min_samples: usize,
    is_kurt: bool,
) -> Option<Array2<f64>> {
    eval_column_blocks(x, |col, out| {
        let res = if is_kurt {
            super::ts::ts_kurt(col, w, min_samples)
        } else {
            super::ts::ts_skew(col, w, min_samples)
        };
        out.copy_from_slice(&res);
    })
}

/// Row-major O(N log N) `cs_rank_min_percentile` directly on contiguous `ArrayView2`.
pub(crate) fn panel_cs_rank_min_percentile(x: ArrayView2<'_, f64>) -> Option<Array2<f64>> {
    let data = x.as_slice()?;
    let (n_rows, n_instr) = x.dim();
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut ordered: Vec<(f64, usize)> = Vec::with_capacity(n_instr);
    for r in 0..n_rows {
        let row_off = r * n_instr;
        let row_in = &data[row_off..row_off + n_instr];
        let row_out = &mut out[row_off..row_off + n_instr];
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
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

/// Row-major O(N) `cs_count` directly on contiguous `ArrayView2` (AF-145).
pub(crate) fn panel_cs_count(x: ArrayView2<'_, f64>) -> Option<Array2<f64>> {
    let data = x.as_slice()?;
    let (n_rows, n_instr) = x.dim();
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if n_rows == 0 || n_instr == 0 {
        return Array2::from_shape_vec((n_rows, n_instr), out).ok();
    }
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
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

/// Row-major O(N log N) `cs_rank_desc` directly on contiguous `ArrayView2` (AF-145).
pub(crate) fn panel_cs_rank_desc(x: ArrayView2<'_, f64>) -> Option<Array2<f64>> {
    let data = x.as_slice()?;
    let (n_rows, n_instr) = x.dim();
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if n_rows == 0 || n_instr == 0 {
        return Array2::from_shape_vec((n_rows, n_instr), out).ok();
    }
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
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

/// Row-major O(N log N) `cs_rank_band` directly on contiguous `ArrayView2` (AF-145).
pub(crate) fn panel_cs_rank_band(
    x: ArrayView2<'_, f64>,
    lo: usize,
    hi: usize,
) -> Option<Array2<f64>> {
    let data = x.as_slice()?;
    let (n_rows, n_instr) = x.dim();
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if lo == 0 || lo > hi || n_rows == 0 || n_instr == 0 {
        return Array2::from_shape_vec((n_rows, n_instr), out).ok();
    }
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
    Array2::from_shape_vec((n_rows, n_instr), out).ok()
}

/// Row-major O(N log N) `cs_top_k` directly on contiguous `ArrayView2` (AF-145).
pub(crate) fn panel_cs_top_k(x: ArrayView2<'_, f64>, k: usize) -> Option<Array2<f64>> {
    panel_cs_rank_band(x, 1, k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::dd::{
        certified_rolling_bivariate, certified_rolling_std, certified_rolling_total,
    };
    use ndarray::Array2;

    fn assert_bits_eq(a: &[f64], b: &[f64], label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (idx, (&x, &y)) in a.iter().zip(b).enumerate() {
            if x.is_nan() && y.is_nan() {
                continue;
            }
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label} mismatch at idx={idx}: fast={x:?} ({:#x}) vs exact={y:?} ({:#x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    #[test]
    fn fast_rolling_matches_exact_bigint_bitwise() {
        // Mix normal prices, NaNs, exact repeats, small/large magnitudes, and
        // catastrophic-cancellation offsets (1e9 + tiny perturbation).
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

            assert_bits_eq(&certified_rolling_total(&x, w, true), &ref_mean, "1d mean");
            assert_bits_eq(&certified_rolling_total(&x, w, false), &ref_sum, "1d sum");
            assert_bits_eq(&certified_rolling_std(&x, w), &ref_std, "1d std");
            assert_bits_eq(
                &certified_rolling_bivariate(&x, &y, w, false),
                &ref_cov,
                "1d cov",
            );
            assert_bits_eq(
                &certified_rolling_bivariate(&x, &y, w, true),
                &ref_corr,
                "1d corr",
            );

            // Panel row-major parity on a 2-column matrix [x, y].
            let mut mat_x = Array2::zeros((x.len(), 2));
            let mut mat_y = Array2::zeros((x.len(), 2));
            for r in 0..x.len() {
                mat_x[[r, 0]] = x[r];
                mat_x[[r, 1]] = y[r];
                mat_y[[r, 0]] = y[r];
                mat_y[[r, 1]] = x[r];
            }
            let pm = panel_ts_total(mat_x.view(), w, true).unwrap();
            let ps = panel_ts_std(mat_x.view(), w).unwrap();
            let pcov = panel_ts_bivariate(mat_x.view(), mat_y.view(), w, false).unwrap();
            let pcorr = panel_ts_bivariate(mat_x.view(), mat_y.view(), w, true).unwrap();
            assert_bits_eq(&pm.column(0).to_vec(), &ref_mean, "panel mean");
            assert_bits_eq(&ps.column(0).to_vec(), &ref_std, "panel std");
            assert_bits_eq(&pcov.column(0).to_vec(), &ref_cov, "panel cov");
            assert_bits_eq(&pcorr.column(0).to_vec(), &ref_corr, "panel corr");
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
            assert_bits_eq(
                &certified_rolling_total(&big_x, w, true),
                &ref_m,
                "stress mean",
            );
            assert_bits_eq(&certified_rolling_std(&big_x, w), &ref_s, "stress std");
            assert_bits_eq(
                &certified_rolling_bivariate(&big_x, &big_y, w, true),
                &ref_c,
                "stress corr",
            );

            // Verify decay_linear and ts_regression (slope, rsquare, resi) bitwise parity.
            let mut mat = Array2::zeros((big_x.len(), 2));
            for r in 0..big_x.len() {
                mat[[r, 0]] = big_x[r];
                mat[[r, 1]] = big_y[r];
            }
            let p_dec = panel_ts_decay_linear(mat.view(), w).unwrap();
            assert_bits_eq(
                &p_dec.column(0).to_vec(),
                &crate::kernels::ts::ts_decay_linear(&big_x, w),
                "panel decay_linear x",
            );
            assert_bits_eq(
                &p_dec.column(1).to_vec(),
                &crate::kernels::ts::ts_decay_linear(&big_y, w),
                "panel decay_linear y",
            );
            let (ref_sl, ref_r2, ref_re) = crate::kernels::ts::ts_regression(&big_y, w);
            let p_sl = panel_ts_regression(mat.view(), w, TsRegKind::Slope).unwrap();
            let p_r2 = panel_ts_regression(mat.view(), w, TsRegKind::Rsquare).unwrap();
            let p_re = panel_ts_regression(mat.view(), w, TsRegKind::Resi).unwrap();
            assert_bits_eq(&p_sl.column(1).to_vec(), &ref_sl, "panel ts_slope");
            assert_bits_eq(&p_r2.column(1).to_vec(), &ref_r2, "panel ts_rsquare");
            assert_bits_eq(&p_re.column(1).to_vec(), &ref_re, "panel ts_resi");
        }

        // Verify panel_cs_rank and panel_cs_rank_min_percentile bitwise parity (with ties, -0.0, NaNs).
        let mut cs_mat = Array2::zeros((5, 7));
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
        for r in 0..5 {
            for c in 0..7 {
                cs_mat[[r, c]] = rows_data[r][c];
            }
        }
        let transposed: Vec<Vec<f64>> = (0..7).map(|i| cs_mat.column(i).to_vec()).collect();
        let ref_rk = crate::kernels::ts::cs_rank(&transposed);
        let ref_mp = crate::kernels::ts::cs_rank_min_percentile(&transposed);
        let p_rk = panel_cs_rank(cs_mat.view()).unwrap();
        let p_mp = panel_cs_rank_min_percentile(cs_mat.view()).unwrap();
        for i in 0..7 {
            assert_bits_eq(&p_rk.column(i).to_vec(), &ref_rk[i], "panel cs_rank");
            assert_bits_eq(
                &p_mp.column(i).to_vec(),
                &ref_mp[i],
                "panel cs_rank_min_percentile",
            );
        }
    }

    #[test]
    fn fast_rolling_decay_linear_adversarial_zero_run_zero_bit_diff() {
        // Adversarial counterexample from Carbon review F2:
        // Dynamic-range spike [2^106, 2^53, 1.0] followed by 500,000 zeros and a
        // near-midpoint window [2^71 - 262144, 2^71, 2^71 + 524288] with w = 3.
        // Without inductive error tracking + periodic re-anchoring, O(r) drift
        // falsely certified row 500_005 by +1 ULP.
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
        let fast = panel_ts_decay_linear(mat.view(), 3).unwrap();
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
    fn fast_rolling_min_max_quantile_skew_match_kernels_bitwise() {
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
            let f_max = panel_ts_min_max(mat.view(), w, true).unwrap();
            let f_min = panel_ts_min_max(mat.view(), w, false).unwrap();
            let f_med = panel_ts_quantile(mat.view(), w, 0.5).unwrap();
            let f_q25 = panel_ts_quantile(mat.view(), w, 0.25).unwrap();
            let f_skew = panel_ts_skew_kurt(mat.view(), w, 3, false).unwrap();
            for c in [0usize, 1, 31, 63, 64, 69] {
                let col = mat.column(c).to_vec();
                assert_bits_eq(
                    &f_max.column(c).to_vec(),
                    &crate::kernels::ts::ts_max(&col, w),
                    "panel_ts_max",
                );
                assert_bits_eq(
                    &f_min.column(c).to_vec(),
                    &crate::kernels::ts::ts_min(&col, w),
                    "panel_ts_min",
                );
                assert_bits_eq(
                    &f_med.column(c).to_vec(),
                    &crate::kernels::ts::ts_quantile(&col, w, 0.5),
                    "panel_ts_median",
                );
                assert_bits_eq(
                    &f_q25.column(c).to_vec(),
                    &crate::kernels::ts::ts_quantile(&col, w, 0.25),
                    "panel_ts_quantile_025",
                );
                assert_bits_eq(
                    &f_skew.column(c).to_vec(),
                    &crate::kernels::ts::ts_skew(&col, w, 3),
                    "panel_ts_skew",
                );
            }
        }
    }

    #[test]
    fn af145_panel_cs_fast_rolling_parity() {
        let rows = vec![
            vec![100.0, 100.0, 90.0, f64::NAN, 80.0],
            vec![-0.0, 0.0, f64::NAN, f64::NAN, 50.0],
            vec![f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN],
        ];
        let cols: Vec<Vec<f64>> = (0..5)
            .map(|i| (0..3).map(|r| rows[r][i]).collect())
            .collect();
        let flat: Vec<f64> = rows.iter().flatten().copied().collect();
        let mat = Array2::from_shape_vec((3, 5), flat).unwrap();
        let check_parity = |fast: Array2<f64>, kern: Vec<Vec<f64>>, label: &str| {
            for r in 0..3 {
                for i in 0..5 {
                    let a = fast[[r, i]];
                    let b = kern[i][r];
                    if a.is_nan() && b.is_nan() {
                        continue;
                    }
                    assert_eq!(a.to_bits(), b.to_bits(), "{label} parity at ({r},{i})");
                }
            }
        };
        check_parity(
            panel_cs_count(mat.view()).unwrap(),
            crate::kernels::ts::cs_count(&cols),
            "cs_count",
        );
        check_parity(
            panel_cs_rank_desc(mat.view()).unwrap(),
            crate::kernels::ts::cs_rank_desc(&cols),
            "cs_rank_desc",
        );
        check_parity(
            panel_cs_rank_band(mat.view(), 2, 3).unwrap(),
            crate::kernels::ts::cs_rank_band(&cols, 2, 3),
            "cs_rank_band",
        );
        check_parity(
            panel_cs_top_k(mat.view(), 2).unwrap(),
            crate::kernels::ts::cs_top_k(&cols, 2),
            "cs_top_k",
        );
    }
}
