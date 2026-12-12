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
    DD_UNIT, Dd, SAFE_MAX, SAFE_MIN, certify_f64, dd_from_i128, dd_from_u128, two_prod,
};
use crate::numerics::exact::{
    ExactDyadicBivariateMoments, finite_binary_integer, rounded_f64_from_big_ratio,
};

use super::rolling::{extract_col_window, shape_panel};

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
