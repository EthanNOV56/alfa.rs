//! Rolling univariate and bivariate OLS slope, intercept, residual, beta, and R-squared kernels.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy rolling OLS window loops"
)]

use ndarray::{Array2, ArrayView2};
use num_bigint::{BigInt, BigUint, Sign};
use num_traits::Zero;

use crate::error::FactorError;
use crate::kernels::contiguous_row_major;
use crate::numerics::dd::{
    DD_UNIT, Dd, SAFE_MAX, SAFE_MIN, certify_f64, dd_from_i128, dd_from_u128, two_prod, two_sqr,
};
use crate::numerics::exact::{
    ExactDyadicBivariateMoments, finite_binary_integer, rounded_f64_from_big_ratio,
};

use super::rolling::{fill_col_window, shape_panel};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TsRegKind {
    Slope,
    Rsquare,
    Resi,
}

#[inline]
pub(super) fn exact_window_regression(slice: &[f64], kind: TsRegKind) -> f64 {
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

#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "certified DD rolling OLS helper carries time/response moments and error bounds"
)]
fn certify_time_reg_from_moments(
    kind: TsRegKind,
    r: usize,
    c_u: usize,
    st_u: u128,
    disp_t_u: u128,
    vy: f64,
    sy: Dd,
    sty: Dd,
    syy: Dd,
    cum_ay: f64,
    cum_aty: f64,
    cum_ayy: f64,
    w_unit: f64,
) -> Option<f64> {
    let c = c_u as f64;
    let disp_t = dd_from_u128(disp_t_u);
    let st_dd = dd_from_u128(st_u);
    let t1 = sty.mul_f64(c);
    let t2 = sy.mul(st_dd);
    let cross = t1.sub(t2);
    let err_cross = (c * cum_aty + st_dd.hi * cum_ay) * (8.0 * w_unit)
        + (t1.hi.abs() + t2.hi.abs()) * (8.0 * DD_UNIT);

    match kind {
        TsRegKind::Slope => {
            let sl = cross.div(disp_t);
            let err_sl = err_cross / disp_t.hi + sl.hi.abs() * (8.0 * DD_UNIT);
            certify_f64(sl, err_sl)
        }
        TsRegKind::Rsquare => {
            let y1 = syy.mul_f64(c);
            let y2 = sy.mul(sy);
            let disp_y = y1.sub(y2);
            let err_dy = (c * cum_ayy + 2.0 * sy.hi.abs() * cum_ay) * (8.0 * w_unit)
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
                        let err_r2 = (err_num + r2.hi * err_den) / den.hi + r2.hi * (8.0 * DD_UNIT);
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
            let centered_t = dd_from_i128((c_u as i128) * (r as i128) - (st_u as i128));
            let y_part = Dd::from_f64(vy).mul_f64(c).sub(sy);
            let term_a = disp_t.mul(y_part);
            let term_b = cross.mul(centered_t);
            let res_num = term_a.sub(term_b);
            let err_y = cum_ay * (4.0 * w_unit) + y_part.hi.abs() * (4.0 * DD_UNIT);
            let err_num = disp_t.hi * err_y
                + centered_t.hi.abs() * err_cross
                + (term_a.hi.abs() + term_b.hi.abs()) * (8.0 * DD_UNIT);
            let res_den = disp_t.mul_f64(c);
            let res = res_num.div(res_den);
            let err_res = err_num / res_den.hi + res.hi.abs() * (8.0 * DD_UNIT);
            certify_f64(res, err_res)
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
    let reanchor_interval = w.saturating_mul(4).max(256);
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
    let mut dirty = vec![false; n_instr];
    let mut col_win = Vec::with_capacity(w.min(n_rows));

    for r in 0..n_rows {
        let row_off = r * n_instr;
        let row_in = &data[row_off..row_off + n_instr];
        let row_out = &mut out[row_off..row_off + n_instr];
        let r_u = r as u128;
        let r_f = r as f64;
        let periodic_reanchor = r >= w && r % reanchor_interval == 0;
        let start = r + 1 - w.min(r + 1);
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
                        let (q_hi, q_lo) = two_sqr(oy);
                        let nsyy = Dd {
                            hi: syy_hi[i],
                            lo: syy_lo[i],
                        }
                        .sub(Dd { hi: q_hi, lo: q_lo });
                        syy_hi[i] = nsyy.hi;
                        syy_lo[i] = nsyy.lo;
                        cum_ayy[i] += q_hi.abs();
                    }
                    dirty[i] = true;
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
                    let (q_hi, q_lo) = two_sqr(vy);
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
                    dirty[i] = false;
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
            if periodic_reanchor && dirty[i] {
                let mut rsy = Dd::zero();
                let mut rsty = Dd::zero();
                let mut rsyy = Dd::zero();
                let mut ray = 0.0_f64;
                let mut raty = 0.0_f64;
                let mut rayy = 0.0_f64;
                for rr in start..=r {
                    let val = data[rr * n_instr + i];
                    if !val.is_nan() {
                        rsy = rsy.add_f64(val);
                        let (p_hi, p_lo) = two_prod(rr as f64, val);
                        rsty = rsty.add(Dd { hi: p_hi, lo: p_lo });
                        ray += val.abs();
                        raty += p_hi.abs();
                        if need_syy {
                            let (q_hi, q_lo) = two_sqr(val);
                            rsyy = rsyy.add(Dd { hi: q_hi, lo: q_lo });
                            rayy += q_hi.abs();
                        }
                    }
                }
                sy_hi[i] = rsy.hi;
                sy_lo[i] = rsy.lo;
                sty_hi[i] = rsty.hi;
                sty_lo[i] = rsty.lo;
                cum_ay[i] = ray;
                cum_aty[i] = raty;
                if need_syy {
                    syy_hi[i] = rsyy.hi;
                    syy_lo[i] = rsyy.lo;
                    cum_ayy[i] = rayy;
                }
                dirty[i] = false;
            }
            let sy = Dd {
                hi: sy_hi[i],
                lo: sy_lo[i],
            };
            let sty = Dd {
                hi: sty_hi[i],
                lo: sty_lo[i],
            };
            let (syy, c_ayy) = if need_syy {
                (
                    Dd {
                        hi: syy_hi[i],
                        lo: syy_lo[i],
                    },
                    cum_ayy[i],
                )
            } else {
                (Dd::zero(), 0.0)
            };
            let mut cert = certify_time_reg_from_moments(
                kind, r, c_u, st[i], disp_t_u, vy, sy, sty, syy, cum_ay[i], cum_aty[i], c_ayy,
                w_unit,
            );
            if cert.is_none() {
                let mut rsy = Dd::zero();
                let mut rsty = Dd::zero();
                let mut rsyy = Dd::zero();
                let mut ray = 0.0_f64;
                let mut raty = 0.0_f64;
                let mut rayy = 0.0_f64;
                let mut first_y: Option<f64> = None;
                let mut all_y_eq = true;
                let mut all_finite = true;
                for rr in start..=r {
                    let val = data[rr * n_instr + i];
                    if !val.is_nan() {
                        if !val.is_finite() {
                            all_finite = false;
                        } else if let Some(fy) = first_y {
                            if val != fy {
                                all_y_eq = false;
                            }
                        } else {
                            first_y = Some(val);
                        }
                        if dirty[i] {
                            rsy = rsy.add_f64(val);
                            let (p_hi, p_lo) = two_prod(rr as f64, val);
                            rsty = rsty.add(Dd { hi: p_hi, lo: p_lo });
                            ray += val.abs();
                            raty += p_hi.abs();
                            if need_syy {
                                let (q_hi, q_lo) = two_sqr(val);
                                rsyy = rsyy.add(Dd { hi: q_hi, lo: q_lo });
                                rayy += q_hi.abs();
                            }
                        }
                    }
                }
                if dirty[i] {
                    sy_hi[i] = rsy.hi;
                    sy_lo[i] = rsy.lo;
                    sty_hi[i] = rsty.hi;
                    sty_lo[i] = rsty.lo;
                    cum_ay[i] = ray;
                    cum_aty[i] = raty;
                    if need_syy {
                        syy_hi[i] = rsyy.hi;
                        syy_lo[i] = rsyy.lo;
                        cum_ayy[i] = rayy;
                    }
                    dirty[i] = false;
                }
                if !all_finite {
                    row_out[i] = f64::NAN;
                    continue;
                }
                if all_y_eq {
                    row_out[i] = match kind {
                        TsRegKind::Slope | TsRegKind::Resi => 0.0,
                        TsRegKind::Rsquare => f64::NAN,
                    };
                    continue;
                }
                cert = certify_time_reg_from_moments(
                    kind,
                    r,
                    c_u,
                    st[i],
                    disp_t_u,
                    vy,
                    Dd {
                        hi: sy_hi[i],
                        lo: sy_lo[i],
                    },
                    Dd {
                        hi: sty_hi[i],
                        lo: sty_lo[i],
                    },
                    if need_syy {
                        Dd {
                            hi: syy_hi[i],
                            lo: syy_lo[i],
                        }
                    } else {
                        Dd::zero()
                    },
                    cum_ay[i],
                    cum_aty[i],
                    if need_syy { cum_ayy[i] } else { 0.0 },
                    w_unit,
                );
            }
            if let Some(val) = cert {
                row_out[i] = val;
            } else {
                fill_col_window(&mut col_win, &data, n_instr, i, start, r);
                row_out[i] = exact_window_regression(&col_win, kind);
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
}

#[inline]
fn exact_window_bivariate_regresi(ys: &[f64], xs: &[f64]) -> f64 {
    let m = ys.len();
    if m < 2 {
        return f64::NAN;
    }
    let cur_y = ys[m - 1];
    let cur_x = xs[m - 1];
    if !cur_y.is_finite() || !cur_x.is_finite() {
        return f64::NAN;
    }
    let mut moments = ExactDyadicBivariateMoments::default();
    for (&yv, &xv) in ys.iter().zip(xs.iter()) {
        if yv.is_finite() && xv.is_finite() {
            moments.push(&finite_binary_integer(xv), &finite_binary_integer(yv));
        }
    }
    if moments.x.count < 2 {
        return f64::NAN;
    }
    let dx = moments.x.centered_numerator();
    if dx.is_zero() {
        return f64::NAN;
    }
    let cross = moments.cross_numerator();
    let count = BigUint::from(moments.x.count);
    let count_int = BigInt::from(moments.x.count);
    let dx_int = BigInt::from_biguint(Sign::Plus, dx.clone());
    let cur_y_int = finite_binary_integer(cur_y);
    let cur_x_int = finite_binary_integer(cur_x);
    let centered_cur_x = &count_int * cur_x_int - &moments.x.sum;
    let res_num = &dx_int * (&count_int * cur_y_int - &moments.y.sum) - &cross * centered_cur_x;
    let res_den = count * dx;
    rounded_f64_from_big_ratio(&res_num, &res_den, -1074)
}

#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "certified DD bivariate OLS residual helper carries x/y/xx/xy moments and error bounds"
)]
fn certify_bivariate_regresi_from_moments(
    c_u: usize,
    vy: f64,
    vx: f64,
    sx: Dd,
    sy: Dd,
    sxx: Dd,
    sxy: Dd,
    cum_ax: f64,
    cum_ay: f64,
    cum_axx: f64,
    cum_axy: f64,
    w_unit: f64,
) -> Option<f64> {
    let c = c_u as f64;
    let t_xx1 = sxx.mul_f64(c);
    let t_xx2 = sx.mul(sx);
    let dx = t_xx1.sub(t_xx2);
    let err_dx = (c * cum_axx + 2.0 * sx.hi.abs() * cum_ax) * (8.0 * w_unit)
        + (t_xx1.hi.abs() + t_xx2.hi.abs()) * (8.0 * DD_UNIT);
    if !(dx.hi > err_dx * 4.0 && dx.hi > SAFE_MIN && dx.hi < SAFE_MAX) {
        return None;
    }
    let t_xy1 = sxy.mul_f64(c);
    let t_xy2 = sx.mul(sy);
    let cross = t_xy1.sub(t_xy2);
    let err_cross = (c * cum_axy + sx.hi.abs() * cum_ay + sy.hi.abs() * cum_ax) * (8.0 * w_unit)
        + (t_xy1.hi.abs() + t_xy2.hi.abs()) * (8.0 * DD_UNIT);

    let y_part = Dd::from_f64(vy).mul_f64(c).sub(sy);
    let x_part = Dd::from_f64(vx).mul_f64(c).sub(sx);
    let err_y = cum_ay * (4.0 * w_unit) + y_part.hi.abs() * (4.0 * DD_UNIT);
    let err_x = cum_ax * (4.0 * w_unit) + x_part.hi.abs() * (4.0 * DD_UNIT);
    let term_a = dx.mul(y_part);
    let term_b = cross.mul(x_part);
    let res_num = term_a.sub(term_b);
    let err_num = dx.hi * err_y
        + y_part.hi.abs() * err_dx
        + x_part.hi.abs() * err_cross
        + cross.hi.abs() * err_x
        + (term_a.hi.abs() + term_b.hi.abs()) * (8.0 * DD_UNIT);
    let res_den = dx.mul_f64(c);
    if !(res_den.hi > SAFE_MIN && res_den.hi < SAFE_MAX) {
        return None;
    }
    let err_den = c * err_dx + res_den.hi * (4.0 * DD_UNIT);
    let res = res_num.div(res_den);
    let err_res = (err_num + res.hi.abs() * err_den) / res_den.hi + res.hi.abs() * (8.0 * DD_UNIT);
    certify_f64(res, err_res)
}

#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "bivariate xy re-anchor helper refreshes 4 DD moments and 4 absolute sums for one column"
)]
fn reanchor_bivariate_xy_col(
    dy_slice: &[f64],
    dx_slice: &[f64],
    n_instr: usize,
    col: usize,
    start: usize,
    end_inclusive: usize,
    require_finite: bool,
) -> (Dd, Dd, Dd, Dd, f64, f64, f64, f64) {
    let mut rsx = Dd::zero();
    let mut rsy = Dd::zero();
    let mut rsxx = Dd::zero();
    let mut rsxy = Dd::zero();
    let mut rax = 0.0_f64;
    let mut ray = 0.0_f64;
    let mut raxx = 0.0_f64;
    let mut raxy = 0.0_f64;
    for rr in start..=end_inclusive {
        let ty = dy_slice[rr * n_instr + col];
        let tx = dx_slice[rr * n_instr + col];
        let ok = if require_finite {
            ty.is_finite() && tx.is_finite()
        } else {
            !ty.is_nan() && !tx.is_nan()
        };
        if ok {
            rsx = rsx.add_f64(tx);
            rsy = rsy.add_f64(ty);
            let (p_xx, e_xx) = two_sqr(tx);
            let (p_xy, e_xy) = two_prod(tx, ty);
            rsxx = rsxx.add(Dd { hi: p_xx, lo: e_xx });
            rsxy = rsxy.add(Dd { hi: p_xy, lo: e_xy });
            rax += tx.abs();
            ray += ty.abs();
            raxx += p_xx.abs();
            raxy += p_xy.abs();
        }
    }
    (rsx, rsy, rsxx, rsxy, rax, ray, raxx, raxy)
}

/// Unified row-major O(1)-sliding certified 106-bit DD 1-regressor `ts_regresi(y, x, w)`
/// with exact `BigInt` fallback (bit-for-bit identical to `regression_exact::ts_regresi`).
pub(crate) fn panel_ts_regresi_1(
    y: ArrayView2<'_, f64>,
    x: ArrayView2<'_, f64>,
    w: usize,
) -> Result<Array2<f64>, FactorError> {
    let (n_rows, n_instr) = y.dim();
    if y.dim() != x.dim() {
        return Err(FactorError::ContractViolation {
            detail: "rolling regression requires identical column lengths".to_string(),
        });
    }
    if w == 0 {
        return Err(FactorError::ContractViolation {
            detail: "rolling regression requires a positive window".to_string(),
        });
    }
    if n_rows == 0 || n_instr == 0 {
        return Ok(shape_panel(n_rows, n_instr, Vec::new()));
    }
    let dy_slice = contiguous_row_major(y);
    let dx_slice = contiguous_row_major(x);
    if dy_slice.iter().any(|v| v.is_infinite()) || dx_slice.iter().any(|v| v.is_infinite()) {
        return Err(FactorError::Numerical {
            detail: "rolling regression private inputs must be finite or Missing".to_string(),
        });
    }

    let w_unit = (w.min(n_rows) as f64 + 1.0) * DD_UNIT;
    let reanchor_interval = w.saturating_mul(4).max(256);
    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut sx_hi = vec![0.0_f64; n_instr];
    let mut sx_lo = vec![0.0_f64; n_instr];
    let mut sy_hi = vec![0.0_f64; n_instr];
    let mut sy_lo = vec![0.0_f64; n_instr];
    let mut sxx_hi = vec![0.0_f64; n_instr];
    let mut sxx_lo = vec![0.0_f64; n_instr];
    let mut sxy_hi = vec![0.0_f64; n_instr];
    let mut sxy_lo = vec![0.0_f64; n_instr];
    let mut cum_ax = vec![0.0_f64; n_instr];
    let mut cum_ay = vec![0.0_f64; n_instr];
    let mut cum_axx = vec![0.0_f64; n_instr];
    let mut cum_axy = vec![0.0_f64; n_instr];
    let mut count = vec![0_usize; n_instr];
    let mut dirty = vec![false; n_instr];
    let mut col_y = Vec::with_capacity(w.min(n_rows));
    let mut col_x = Vec::with_capacity(w.min(n_rows));

    for r in 0..n_rows {
        let row_off = r * n_instr;
        let ry = &dy_slice[row_off..row_off + n_instr];
        let rx = &dx_slice[row_off..row_off + n_instr];
        let row_out = &mut out[row_off..row_off + n_instr];
        let periodic_reanchor = r >= w && r % reanchor_interval == 0;
        let start = r + 1 - w.min(r + 1);
        if r >= w {
            let old_off = (r - w) * n_instr;
            let oy_row = &dy_slice[old_off..old_off + n_instr];
            let ox_row = &dx_slice[old_off..old_off + n_instr];
            for i in 0..n_instr {
                let oy = oy_row[i];
                let ox = ox_row[i];
                if !oy.is_nan() && !ox.is_nan() {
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
                    let (p_xx, e_xx) = two_sqr(ox);
                    let nsxx = Dd {
                        hi: sxx_hi[i],
                        lo: sxx_lo[i],
                    }
                    .sub(Dd { hi: p_xx, lo: e_xx });
                    sxx_hi[i] = nsxx.hi;
                    sxx_lo[i] = nsxx.lo;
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
                    cum_axx[i] += p_xx.abs();
                    cum_axy[i] += p_xy.abs();
                    count[i] -= 1;
                    dirty[i] = true;
                }
            }
        }
        for i in 0..n_instr {
            let vy = ry[i];
            let vx = rx[i];
            if !vy.is_nan() && !vx.is_nan() {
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
                let (p_xx, e_xx) = two_sqr(vx);
                let nsxx = Dd {
                    hi: sxx_hi[i],
                    lo: sxx_lo[i],
                }
                .add(Dd { hi: p_xx, lo: e_xx });
                sxx_hi[i] = nsxx.hi;
                sxx_lo[i] = nsxx.lo;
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
                cum_axx[i] += p_xx.abs();
                cum_axy[i] += p_xy.abs();
                count[i] += 1;
            }
            let c_u = count[i];
            if c_u < 2 {
                if c_u == 0 {
                    sx_hi[i] = 0.0;
                    sx_lo[i] = 0.0;
                    sy_hi[i] = 0.0;
                    sy_lo[i] = 0.0;
                    sxx_hi[i] = 0.0;
                    sxx_lo[i] = 0.0;
                    sxy_hi[i] = 0.0;
                    sxy_lo[i] = 0.0;
                    cum_ax[i] = 0.0;
                    cum_ay[i] = 0.0;
                    cum_axx[i] = 0.0;
                    cum_axy[i] = 0.0;
                    dirty[i] = false;
                }
                row_out[i] = f64::NAN;
                continue;
            }
            if vy.is_nan() || vx.is_nan() {
                row_out[i] = f64::NAN;
                continue;
            }
            // Exact O(1) 2-point OLS residual: line fits both points exactly -> 0.0 (NaN if x0 == vx).
            if c_u == 2 {
                let mut other_x = vx;
                for rr in start..r {
                    let ty = dy_slice[rr * n_instr + i];
                    let tx = dx_slice[rr * n_instr + i];
                    if !ty.is_nan() && !tx.is_nan() {
                        other_x = tx;
                        break;
                    }
                }
                row_out[i] = if other_x == vx { f64::NAN } else { 0.0 };
                continue;
            }
            if periodic_reanchor && dirty[i] {
                let (rsx, rsy, rsxx, rsxy, rax, ray, raxx, raxy) =
                    reanchor_bivariate_xy_col(&dy_slice, &dx_slice, n_instr, i, start, r, false);
                sx_hi[i] = rsx.hi;
                sx_lo[i] = rsx.lo;
                sy_hi[i] = rsy.hi;
                sy_lo[i] = rsy.lo;
                sxx_hi[i] = rsxx.hi;
                sxx_lo[i] = rsxx.lo;
                sxy_hi[i] = rsxy.hi;
                sxy_lo[i] = rsxy.lo;
                cum_ax[i] = rax;
                cum_ay[i] = ray;
                cum_axx[i] = raxx;
                cum_axy[i] = raxy;
                dirty[i] = false;
            }
            let mut cert = certify_bivariate_regresi_from_moments(
                c_u,
                vy,
                vx,
                Dd {
                    hi: sx_hi[i],
                    lo: sx_lo[i],
                },
                Dd {
                    hi: sy_hi[i],
                    lo: sy_lo[i],
                },
                Dd {
                    hi: sxx_hi[i],
                    lo: sxx_lo[i],
                },
                Dd {
                    hi: sxy_hi[i],
                    lo: sxy_lo[i],
                },
                cum_ax[i],
                cum_ay[i],
                cum_axx[i],
                cum_axy[i],
                w_unit,
            );
            if cert.is_none() && dirty[i] {
                let (rsx, rsy, rsxx, rsxy, rax, ray, raxx, raxy) =
                    reanchor_bivariate_xy_col(&dy_slice, &dx_slice, n_instr, i, start, r, false);
                sx_hi[i] = rsx.hi;
                sx_lo[i] = rsx.lo;
                sy_hi[i] = rsy.hi;
                sy_lo[i] = rsy.lo;
                sxx_hi[i] = rsxx.hi;
                sxx_lo[i] = rsxx.lo;
                sxy_hi[i] = rsxy.hi;
                sxy_lo[i] = rsxy.lo;
                cum_ax[i] = rax;
                cum_ay[i] = ray;
                cum_axx[i] = raxx;
                cum_axy[i] = raxy;
                dirty[i] = false;
                cert = certify_bivariate_regresi_from_moments(
                    c_u, vy, vx, rsx, rsy, rsxx, rsxy, rax, ray, raxx, raxy, w_unit,
                );
            }
            if let Some(val) = cert {
                row_out[i] = val;
            } else {
                fill_col_window(&mut col_y, &dy_slice, n_instr, i, start, r);
                fill_col_window(&mut col_x, &dx_slice, n_instr, i, start, r);
                row_out[i] = exact_window_bivariate_regresi(&col_y, &col_x);
            }
        }
    }
    Ok(shape_panel(n_rows, n_instr, out))
}

#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "certified DD regbeta helper carries x/y/xx/xy moments and error bounds"
)]
fn certify_regbeta_from_moments(
    c_u: usize,
    sx: Dd,
    sy: Dd,
    sxx: Dd,
    sxy: Dd,
    cum_ax: f64,
    cum_ay: f64,
    cum_axx: f64,
    cum_axy: f64,
    w_unit: f64,
) -> Option<f64> {
    let c = c_u as f64;
    let t_xx1 = sxx.mul_f64(c);
    let t_xx2 = sx.mul(sx);
    let dx = t_xx1.sub(t_xx2);
    let err_dx = (c * cum_axx + 2.0 * sx.hi.abs() * cum_ax) * (8.0 * w_unit)
        + (t_xx1.hi.abs() + t_xx2.hi.abs()) * (8.0 * DD_UNIT);
    let sxx_hi_bound = (dx.hi + err_dx) / c;
    if sxx_hi_bound <= 1e-18 {
        return Some(f64::NAN);
    }
    let sxx_lo_bound = (dx.hi - err_dx) / c;
    if !(sxx_lo_bound > 1e-18 && dx.hi > err_dx * 4.0 && dx.hi > SAFE_MIN && dx.hi < SAFE_MAX) {
        return None;
    }
    let t_xy1 = sxy.mul_f64(c);
    let t_xy2 = sx.mul(sy);
    let cross = t_xy1.sub(t_xy2);
    let err_cross = (c * cum_axy + sx.hi.abs() * cum_ay + sy.hi.abs() * cum_ax) * (8.0 * w_unit)
        + (t_xy1.hi.abs() + t_xy2.hi.abs()) * (8.0 * DD_UNIT);
    let beta = cross.div(dx);
    let err_beta = (err_cross + beta.hi.abs() * err_dx) / dx.hi + beta.hi.abs() * (8.0 * DD_UNIT);
    certify_f64(beta, err_beta)
}

/// Row-major O(1)-sliding certified 106-bit DD `ts_regbeta(y, x, w, min_samples)`
/// matching `ts_regbeta`'s `sxx > 1e-18` floor and exact 2-pass fallback on boundary cells.
pub(crate) fn panel_ts_regbeta(
    y: ArrayView2<'_, f64>,
    x: ArrayView2<'_, f64>,
    w: usize,
    min_samples: usize,
) -> Array2<f64> {
    let (n_rows, n_instr) = y.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    if y.dim() != x.dim() {
        return Array2::from_elem((n_rows, n_instr), f64::NAN);
    }
    let dy_slice = contiguous_row_major(y);
    let dx_slice = contiguous_row_major(x);
    let w = w.max(1);
    let min_n = min_samples.max(2);
    let w_unit = (w.min(n_rows) as f64 + 1.0) * DD_UNIT;
    let reanchor_interval = w.saturating_mul(4).max(256);

    let mut out = vec![f64::NAN; n_rows * n_instr];
    let mut sx_hi = vec![0.0_f64; n_instr];
    let mut sx_lo = vec![0.0_f64; n_instr];
    let mut sy_hi = vec![0.0_f64; n_instr];
    let mut sy_lo = vec![0.0_f64; n_instr];
    let mut sxx_hi = vec![0.0_f64; n_instr];
    let mut sxx_lo = vec![0.0_f64; n_instr];
    let mut sxy_hi = vec![0.0_f64; n_instr];
    let mut sxy_lo = vec![0.0_f64; n_instr];
    let mut cum_ax = vec![0.0_f64; n_instr];
    let mut cum_ay = vec![0.0_f64; n_instr];
    let mut cum_axx = vec![0.0_f64; n_instr];
    let mut cum_axy = vec![0.0_f64; n_instr];
    let mut count = vec![0_usize; n_instr];
    let mut dirty = vec![false; n_instr];

    for r in 0..n_rows {
        let row_off = r * n_instr;
        let ry = &dy_slice[row_off..row_off + n_instr];
        let rx = &dx_slice[row_off..row_off + n_instr];
        let row_out = &mut out[row_off..row_off + n_instr];
        let periodic_reanchor = r >= w && r % reanchor_interval == 0;
        let start = r + 1 - w.min(r + 1);
        if r >= w {
            let old_off = (r - w) * n_instr;
            let oy_row = &dy_slice[old_off..old_off + n_instr];
            let ox_row = &dx_slice[old_off..old_off + n_instr];
            for i in 0..n_instr {
                let oy = oy_row[i];
                let ox = ox_row[i];
                if oy.is_finite() && ox.is_finite() {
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
                    let (p_xx, e_xx) = two_sqr(ox);
                    let nsxx = Dd {
                        hi: sxx_hi[i],
                        lo: sxx_lo[i],
                    }
                    .sub(Dd { hi: p_xx, lo: e_xx });
                    sxx_hi[i] = nsxx.hi;
                    sxx_lo[i] = nsxx.lo;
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
                    cum_axx[i] += p_xx.abs();
                    cum_axy[i] += p_xy.abs();
                    count[i] -= 1;
                    dirty[i] = true;
                }
            }
        }
        for i in 0..n_instr {
            let vy = ry[i];
            let vx = rx[i];
            if vy.is_finite() && vx.is_finite() {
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
                let (p_xx, e_xx) = two_sqr(vx);
                let nsxx = Dd {
                    hi: sxx_hi[i],
                    lo: sxx_lo[i],
                }
                .add(Dd { hi: p_xx, lo: e_xx });
                sxx_hi[i] = nsxx.hi;
                sxx_lo[i] = nsxx.lo;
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
                cum_axx[i] += p_xx.abs();
                cum_axy[i] += p_xy.abs();
                count[i] += 1;
            }
            let c_u = count[i];
            if c_u < min_n {
                if c_u == 0 {
                    sx_hi[i] = 0.0;
                    sx_lo[i] = 0.0;
                    sy_hi[i] = 0.0;
                    sy_lo[i] = 0.0;
                    sxx_hi[i] = 0.0;
                    sxx_lo[i] = 0.0;
                    sxy_hi[i] = 0.0;
                    sxy_lo[i] = 0.0;
                    cum_ax[i] = 0.0;
                    cum_ay[i] = 0.0;
                    cum_axx[i] = 0.0;
                    cum_axy[i] = 0.0;
                    dirty[i] = false;
                }
                row_out[i] = f64::NAN;
                continue;
            }
            if periodic_reanchor && dirty[i] {
                let (rsx, rsy, rsxx, rsxy, rax, ray, raxx, raxy) =
                    reanchor_bivariate_xy_col(&dy_slice, &dx_slice, n_instr, i, start, r, true);
                sx_hi[i] = rsx.hi;
                sx_lo[i] = rsx.lo;
                sy_hi[i] = rsy.hi;
                sy_lo[i] = rsy.lo;
                sxx_hi[i] = rsxx.hi;
                sxx_lo[i] = rsxx.lo;
                sxy_hi[i] = rsxy.hi;
                sxy_lo[i] = rsxy.lo;
                cum_ax[i] = rax;
                cum_ay[i] = ray;
                cum_axx[i] = raxx;
                cum_axy[i] = raxy;
                dirty[i] = false;
            }
            let mut cert = certify_regbeta_from_moments(
                c_u,
                Dd {
                    hi: sx_hi[i],
                    lo: sx_lo[i],
                },
                Dd {
                    hi: sy_hi[i],
                    lo: sy_lo[i],
                },
                Dd {
                    hi: sxx_hi[i],
                    lo: sxx_lo[i],
                },
                Dd {
                    hi: sxy_hi[i],
                    lo: sxy_lo[i],
                },
                cum_ax[i],
                cum_ay[i],
                cum_axx[i],
                cum_axy[i],
                w_unit,
            );
            if cert.is_none() && dirty[i] {
                let (rsx, rsy, rsxx, rsxy, rax, ray, raxx, raxy) =
                    reanchor_bivariate_xy_col(&dy_slice, &dx_slice, n_instr, i, start, r, true);
                sx_hi[i] = rsx.hi;
                sx_lo[i] = rsx.lo;
                sy_hi[i] = rsy.hi;
                sy_lo[i] = rsy.lo;
                sxx_hi[i] = rsxx.hi;
                sxx_lo[i] = rsxx.lo;
                sxy_hi[i] = rsxy.hi;
                sxy_lo[i] = rsxy.lo;
                cum_ax[i] = rax;
                cum_ay[i] = ray;
                cum_axx[i] = raxx;
                cum_axy[i] = raxy;
                dirty[i] = false;
                cert = certify_regbeta_from_moments(
                    c_u, rsx, rsy, rsxx, rsxy, rax, ray, raxx, raxy, w_unit,
                );
            }
            if let Some(val) = cert {
                row_out[i] = val;
            } else {
                // Zero-alloc 2-pass window fallback on floor boundary / cancellation cells.
                let mut sum_x = 0.0_f64;
                let mut sum_y = 0.0_f64;
                for rr in start..=r {
                    let ty = dy_slice[rr * n_instr + i];
                    let tx = dx_slice[rr * n_instr + i];
                    if ty.is_finite() && tx.is_finite() {
                        sum_x += tx;
                        sum_y += ty;
                    }
                }
                let inv_n = 1.0 / (c_u as f64);
                let mx = sum_x * inv_n;
                let my = sum_y * inv_n;
                let mut sxx_v = 0.0_f64;
                let mut sxy_v = 0.0_f64;
                for rr in start..=r {
                    let ty = dy_slice[rr * n_instr + i];
                    let tx = dx_slice[rr * n_instr + i];
                    if ty.is_finite() && tx.is_finite() {
                        let dx_v = tx - mx;
                        let dy_v = ty - my;
                        sxx_v += dx_v * dx_v;
                        sxy_v += dx_v * dy_v;
                    }
                }
                row_out[i] = if sxx_v > 1e-18 {
                    let beta = sxy_v / sxx_v;
                    if beta.is_finite() { beta } else { f64::NAN }
                } else {
                    f64::NAN
                };
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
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

/// Centered Float64 rolling OLS slope `cov(x, y) / var(x)` strictly over
/// joint finite `(x, y)` pairs in the trailing `w`-session window.
/// Returns `NaN` when joint count `< max(2, min_samples)` or `sxx <= 1e-18`.
#[cfg(test)]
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
