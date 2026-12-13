//! Rolling standard deviation, variance, covariance, correlation, MAD, z-score, skew, and kurtosis.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy rolling moments and sliding-window loops"
)]

use ndarray::{Array2, ArrayView2};

use crate::kernels::contiguous_row_major;
use crate::numerics::dd::{
    DD_UNIT, Dd, SAFE_MAX, SAFE_MIN, certify_f64, exact_window_corr, exact_window_cov,
    exact_window_std, two_prod, two_sqr,
};
use crate::numerics::exact::exact_finite_mean;

use super::rolling::{eval_column_blocks, fill_col_window, shape_panel, windowed};

#[inline]
fn certify_std_from_moments(
    c_u: usize,
    sx: Dd,
    sxx: Dd,
    cum_ax: f64,
    cum_axx: f64,
    w_unit: f64,
) -> Option<f64> {
    let c = c_u as f64;
    let term1 = sxx.mul_f64(c);
    let term2 = sx.mul(sx);
    let centered = term1.sub(term2);
    let err_centered = (c * cum_axx + 2.0 * sx.hi.abs() * cum_ax) * (8.0 * w_unit)
        + (term1.hi.abs() + term2.hi.abs()) * (8.0 * DD_UNIT);
    let denom = c * (c - 1.0);
    if centered.hi > err_centered && centered.hi > SAFE_MIN {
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
    }
}

pub(crate) fn panel_ts_std(x: ArrayView2<'_, f64>, w: usize) -> Array2<f64> {
    let (n_rows, n_instr) = x.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    let data = contiguous_row_major(x);
    let w = w.max(1);
    let w_unit = (w.min(n_rows) as f64 + 1.0) * DD_UNIT;
    let reanchor_interval = w.saturating_mul(4).max(256);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut sx_hi = vec![0.0_f64; n_instr];
    let mut sx_lo = vec![0.0_f64; n_instr];
    let mut sxx_hi = vec![0.0_f64; n_instr];
    let mut sxx_lo = vec![0.0_f64; n_instr];
    let mut cum_ax = vec![0.0_f64; n_instr];
    let mut cum_axx = vec![0.0_f64; n_instr];
    let mut count = vec![0_usize; n_instr];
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
                    let nsx = Dd {
                        hi: sx_hi[i],
                        lo: sx_lo[i],
                    }
                    .add_f64(-old);
                    sx_hi[i] = nsx.hi;
                    sx_lo[i] = nsx.lo;
                    let (sq_hi, sq_lo) = two_sqr(old);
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
                    dirty[i] = true;
                }
            }
        }
        let start = r + 1 - w.min(r + 1);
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
                let (sq_hi, sq_lo) = two_sqr(v);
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
                    dirty[i] = false;
                }
                row_out[i] = f64::NAN;
                continue;
            }
            if periodic_reanchor && dirty[i] {
                let mut rsx = Dd::zero();
                let mut rsxx = Dd::zero();
                let mut rax = 0.0_f64;
                let mut raxx = 0.0_f64;
                for rr in start..=r {
                    let val = data[rr * n_instr + i];
                    if !val.is_nan() {
                        rsx = rsx.add_f64(val);
                        let (sq_hi, sq_lo) = two_sqr(val);
                        rsxx = rsxx.add(Dd {
                            hi: sq_hi,
                            lo: sq_lo,
                        });
                        rax += val.abs();
                        raxx += sq_hi.abs();
                    }
                }
                sx_hi[i] = rsx.hi;
                sx_lo[i] = rsx.lo;
                sxx_hi[i] = rsxx.hi;
                sxx_lo[i] = rsxx.lo;
                cum_ax[i] = rax;
                cum_axx[i] = raxx;
                dirty[i] = false;
            }
            let sx = Dd {
                hi: sx_hi[i],
                lo: sx_lo[i],
            };
            let sxx = Dd {
                hi: sxx_hi[i],
                lo: sxx_lo[i],
            };
            let mut cert = certify_std_from_moments(c_u, sx, sxx, cum_ax[i], cum_axx[i], w_unit);
            if cert.is_none() {
                let mut rsx = Dd::zero();
                let mut rsxx = Dd::zero();
                let mut rax = 0.0_f64;
                let mut raxx = 0.0_f64;
                let mut first_val: Option<f64> = None;
                let mut all_equal_finite = true;
                for rr in start..=r {
                    let val = data[rr * n_instr + i];
                    if !val.is_nan() {
                        if !val.is_finite() {
                            all_equal_finite = false;
                        } else if let Some(fv) = first_val {
                            if val != fv {
                                all_equal_finite = false;
                            }
                        } else {
                            first_val = Some(val);
                        }
                        if dirty[i] {
                            rsx = rsx.add_f64(val);
                            let (sq_hi, sq_lo) = two_sqr(val);
                            rsxx = rsxx.add(Dd {
                                hi: sq_hi,
                                lo: sq_lo,
                            });
                            rax += val.abs();
                            raxx += sq_hi.abs();
                        }
                    }
                }
                if dirty[i] {
                    sx_hi[i] = rsx.hi;
                    sx_lo[i] = rsx.lo;
                    sxx_hi[i] = rsxx.hi;
                    sxx_lo[i] = rsxx.lo;
                    cum_ax[i] = rax;
                    cum_axx[i] = raxx;
                    dirty[i] = false;
                    if !all_equal_finite {
                        cert = certify_std_from_moments(c_u, rsx, rsxx, rax, raxx, w_unit);
                    }
                }
                if all_equal_finite {
                    row_out[i] = 0.0;
                    continue;
                }
            }
            if let Some(val) = cert {
                row_out[i] = val;
            } else {
                fill_col_window(&mut col_win, &data, n_instr, i, start, r);
                row_out[i] = exact_window_std(&col_win);
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "bivariate certified DD moments carry x/y/xy/xx/yy accumulators and error bounds"
)]
fn certify_bivariate_from_moments(
    c_u: usize,
    corr: bool,
    sx: Dd,
    sy: Dd,
    sxy: Dd,
    sxx: Dd,
    syy: Dd,
    cum_ax: f64,
    cum_ay: f64,
    cum_axy: f64,
    cum_axx: f64,
    cum_ayy: f64,
    w_unit: f64,
) -> Option<f64> {
    let c = c_u as f64;
    let t_xy1 = sxy.mul_f64(c);
    let t_xy2 = sx.mul(sy);
    let cross = t_xy1.sub(t_xy2);
    let err_cross = (c * cum_axy + sx.hi.abs() * cum_ay + sy.hi.abs() * cum_ax) * (8.0 * w_unit)
        + (t_xy1.hi.abs() + t_xy2.hi.abs()) * (8.0 * DD_UNIT);
    if !corr {
        let denom = c * (c - 1.0);
        let cov = cross.div_f64(denom);
        let err_cov = (err_cross + cross.hi.abs() * DD_UNIT) / denom;
        return certify_f64(cov, err_cov);
    }
    let t_xx1 = sxx.mul_f64(c);
    let t_xx2 = sx.mul(sx);
    let dx = t_xx1.sub(t_xx2);
    let err_dx = (c * cum_axx + 2.0 * sx.hi.abs() * cum_ax) * (8.0 * w_unit)
        + (t_xx1.hi.abs() + t_xx2.hi.abs()) * (8.0 * DD_UNIT);
    let t_yy1 = syy.mul_f64(c);
    let t_yy2 = sy.mul(sy);
    let dy = t_yy1.sub(t_yy2);
    let err_dy = (c * cum_ayy + 2.0 * sy.hi.abs() * cum_ay) * (8.0 * w_unit)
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
            let err_r =
                (err_cross + res.hi.abs() * err_denom) / denom.hi + res.hi.abs() * (8.0 * DD_UNIT);
            if res.hi.abs() + err_r < 1.0 {
                return certify_f64(res, err_r);
            }
            if let Some(val) = certify_f64(res, err_r)
                && val.abs() <= 1.0
            {
                return Some(val);
            }
        }
    }
    None
}

/// Exact O(1) Pearson correlation of two jointly non-NaN points `(x0, y0)` and `(x1, y1)`.
#[inline(always)]
fn exact_corr_two_points(x0: f64, y0: f64, x1: f64, y1: f64) -> f64 {
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return f64::NAN;
    }
    if x0 == x1 || y0 == y1 {
        return f64::NAN;
    }
    if (x1 > x0) == (y1 > y0) { 1.0 } else { -1.0 }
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
    let mut out = vec![f64::NAN; n_rows * n_instr];
    if w == 1 {
        return shape_panel(n_rows, n_instr, out);
    }
    // Exact O(1) streaming fast path for `ts_corr(..., w=2)`: two finite points have exact
    // correlation NaN (if either delta == 0), +1.0, or -1.0 with zero rounding or BigInt work.
    if corr && w == 2 {
        for r in 1..n_rows {
            let prev_off = (r - 1) * n_instr;
            let cur_off = r * n_instr;
            let px = &dx_slice[prev_off..prev_off + n_instr];
            let py = &dy_slice[prev_off..prev_off + n_instr];
            let cx = &dx_slice[cur_off..cur_off + n_instr];
            let cy = &dy_slice[cur_off..cur_off + n_instr];
            let row_out = &mut out[cur_off..cur_off + n_instr];
            for i in 0..n_instr {
                row_out[i] = exact_corr_two_points(px[i], py[i], cx[i], cy[i]);
            }
        }
        return shape_panel(n_rows, n_instr, out);
    }

    let w_unit = (w.min(n_rows) as f64 + 1.0) * DD_UNIT;
    let reanchor_interval = w.saturating_mul(4).max(256);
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
    let mut dirty = vec![false; n_instr];
    let mut col_x = Vec::with_capacity(w.min(n_rows));
    let mut col_y = Vec::with_capacity(w.min(n_rows));

    for r in 0..n_rows {
        let row_off = r * n_instr;
        let rx = &dx_slice[row_off..row_off + n_instr];
        let ry = &dy_slice[row_off..row_off + n_instr];
        let row_out = &mut out[row_off..row_off + n_instr];
        let periodic_reanchor = r >= w && r % reanchor_interval == 0;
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
                        let (p_xx, e_xx) = two_sqr(ox);
                        let (p_yy, e_yy) = two_sqr(oy);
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
                    dirty[i] = true;
                }
            }
        }
        let start = r + 1 - w.min(r + 1);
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
                    let (p_xx, e_xx) = two_sqr(vx);
                    let (p_yy, e_yy) = two_sqr(vy);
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
                    dirty[i] = false;
                }
                row_out[i] = f64::NAN;
                continue;
            }
            // Exact O(1) 2-point correlation fast path (also handles r == 1 for any w >= 2).
            if corr && c_u == 2 {
                let mut found = 0_usize;
                let mut x0 = 0.0_f64;
                let mut y0 = 0.0_f64;
                let mut x1 = 0.0_f64;
                let mut y1 = 0.0_f64;
                for rr in start..=r {
                    let tx = dx_slice[rr * n_instr + i];
                    let ty = dy_slice[rr * n_instr + i];
                    if !tx.is_nan() && !ty.is_nan() {
                        if found == 0 {
                            x0 = tx;
                            y0 = ty;
                            found = 1;
                        } else {
                            x1 = tx;
                            y1 = ty;
                            break;
                        }
                    }
                }
                row_out[i] = exact_corr_two_points(x0, y0, x1, y1);
                continue;
            }
            if periodic_reanchor && dirty[i] {
                let mut rsx = Dd::zero();
                let mut rsy = Dd::zero();
                let mut rsxy = Dd::zero();
                let mut rsxx = Dd::zero();
                let mut rsyy = Dd::zero();
                let mut rax = 0.0_f64;
                let mut ray = 0.0_f64;
                let mut raxy = 0.0_f64;
                let mut raxx = 0.0_f64;
                let mut rayy = 0.0_f64;
                for rr in start..=r {
                    let tx = dx_slice[rr * n_instr + i];
                    let ty = dy_slice[rr * n_instr + i];
                    if !tx.is_nan() && !ty.is_nan() {
                        rsx = rsx.add_f64(tx);
                        rsy = rsy.add_f64(ty);
                        let (p_xy, e_xy) = two_prod(tx, ty);
                        rsxy = rsxy.add(Dd { hi: p_xy, lo: e_xy });
                        rax += tx.abs();
                        ray += ty.abs();
                        raxy += p_xy.abs();
                        if corr {
                            let (p_xx, e_xx) = two_sqr(tx);
                            let (p_yy, e_yy) = two_sqr(ty);
                            rsxx = rsxx.add(Dd { hi: p_xx, lo: e_xx });
                            rsyy = rsyy.add(Dd { hi: p_yy, lo: e_yy });
                            raxx += p_xx.abs();
                            rayy += p_yy.abs();
                        }
                    }
                }
                sx_hi[i] = rsx.hi;
                sx_lo[i] = rsx.lo;
                sy_hi[i] = rsy.hi;
                sy_lo[i] = rsy.lo;
                sxy_hi[i] = rsxy.hi;
                sxy_lo[i] = rsxy.lo;
                cum_ax[i] = rax;
                cum_ay[i] = ray;
                cum_axy[i] = raxy;
                if corr {
                    sxx_hi[i] = rsxx.hi;
                    sxx_lo[i] = rsxx.lo;
                    syy_hi[i] = rsyy.hi;
                    syy_lo[i] = rsyy.lo;
                    cum_axx[i] = raxx;
                    cum_ayy[i] = rayy;
                }
                dirty[i] = false;
            }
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
            let (sxx, syy, c_axx, c_ayy) = if corr {
                (
                    Dd {
                        hi: sxx_hi[i],
                        lo: sxx_lo[i],
                    },
                    Dd {
                        hi: syy_hi[i],
                        lo: syy_lo[i],
                    },
                    cum_axx[i],
                    cum_ayy[i],
                )
            } else {
                (Dd::zero(), Dd::zero(), 0.0, 0.0)
            };
            let mut cert = certify_bivariate_from_moments(
                c_u, corr, sx, sy, sxy, sxx, syy, cum_ax[i], cum_ay[i], cum_axy[i], c_axx, c_ayy,
                w_unit,
            );
            if cert.is_none() {
                let mut rsx = Dd::zero();
                let mut rsy = Dd::zero();
                let mut rsxy = Dd::zero();
                let mut rsxx = Dd::zero();
                let mut rsyy = Dd::zero();
                let mut rax = 0.0_f64;
                let mut ray = 0.0_f64;
                let mut raxy = 0.0_f64;
                let mut raxx = 0.0_f64;
                let mut rayy = 0.0_f64;
                let mut first_x: Option<f64> = None;
                let mut first_y: Option<f64> = None;
                let mut all_x_eq = true;
                let mut all_y_eq = true;
                let mut all_finite = true;
                for rr in start..=r {
                    let tx = dx_slice[rr * n_instr + i];
                    let ty = dy_slice[rr * n_instr + i];
                    if !tx.is_nan() && !ty.is_nan() {
                        if !tx.is_finite() || !ty.is_finite() {
                            all_finite = false;
                        } else {
                            if let Some(fx) = first_x {
                                if tx != fx {
                                    all_x_eq = false;
                                }
                            } else {
                                first_x = Some(tx);
                            }
                            if let Some(fy) = first_y {
                                if ty != fy {
                                    all_y_eq = false;
                                }
                            } else {
                                first_y = Some(ty);
                            }
                        }
                        if dirty[i] {
                            rsx = rsx.add_f64(tx);
                            rsy = rsy.add_f64(ty);
                            let (p_xy, e_xy) = two_prod(tx, ty);
                            rsxy = rsxy.add(Dd { hi: p_xy, lo: e_xy });
                            rax += tx.abs();
                            ray += ty.abs();
                            raxy += p_xy.abs();
                            if corr {
                                let (p_xx, e_xx) = two_sqr(tx);
                                let (p_yy, e_yy) = two_sqr(ty);
                                rsxx = rsxx.add(Dd { hi: p_xx, lo: e_xx });
                                rsyy = rsyy.add(Dd { hi: p_yy, lo: e_yy });
                                raxx += p_xx.abs();
                                rayy += p_yy.abs();
                            }
                        }
                    }
                }
                if dirty[i] {
                    sx_hi[i] = rsx.hi;
                    sx_lo[i] = rsx.lo;
                    sy_hi[i] = rsy.hi;
                    sy_lo[i] = rsy.lo;
                    sxy_hi[i] = rsxy.hi;
                    sxy_lo[i] = rsxy.lo;
                    cum_ax[i] = rax;
                    cum_ay[i] = ray;
                    cum_axy[i] = raxy;
                    if corr {
                        sxx_hi[i] = rsxx.hi;
                        sxx_lo[i] = rsxx.lo;
                        syy_hi[i] = rsyy.hi;
                        syy_lo[i] = rsyy.lo;
                        cum_axx[i] = raxx;
                        cum_ayy[i] = rayy;
                    }
                    dirty[i] = false;
                }
                if all_finite && (all_x_eq || all_y_eq) {
                    row_out[i] = if corr { f64::NAN } else { 0.0 };
                    continue;
                }
                if !all_finite {
                    row_out[i] = f64::NAN;
                    continue;
                }
                cert = certify_bivariate_from_moments(
                    c_u,
                    corr,
                    Dd {
                        hi: sx_hi[i],
                        lo: sx_lo[i],
                    },
                    Dd {
                        hi: sy_hi[i],
                        lo: sy_lo[i],
                    },
                    Dd {
                        hi: sxy_hi[i],
                        lo: sxy_lo[i],
                    },
                    if corr {
                        Dd {
                            hi: sxx_hi[i],
                            lo: sxx_lo[i],
                        }
                    } else {
                        Dd::zero()
                    },
                    if corr {
                        Dd {
                            hi: syy_hi[i],
                            lo: syy_lo[i],
                        }
                    } else {
                        Dd::zero()
                    },
                    cum_ax[i],
                    cum_ay[i],
                    cum_axy[i],
                    if corr { cum_axx[i] } else { 0.0 },
                    if corr { cum_ayy[i] } else { 0.0 },
                    w_unit,
                );
            }
            if let Some(val) = cert {
                row_out[i] = val;
            } else {
                fill_col_window(&mut col_x, &dx_slice, n_instr, i, start, r);
                fill_col_window(&mut col_y, &dy_slice, n_instr, i, start, r);
                row_out[i] = if corr {
                    exact_window_corr(&col_x, &col_y)
                } else {
                    exact_window_cov(&col_x, &col_y)
                };
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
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

/// Centered unbiased Fisher-Pearson rolling sample skewness matching
/// `pandas.Series.rolling(w, min_periods).skew()`.
pub(super) fn ts_skew_into(x: &[f64], out: &mut [f64], w: usize, min_samples: usize) {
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
