//! Elementwise scalar/vector math, conditional rolling aggregations, streaks, and top-k mean.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy elementwise and conditional rolling window loops"
)]

use ndarray::{Array2, ArrayView2};
use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::One;

use crate::kernels::{allow_inner_parallelism, contiguous_row_major};
use crate::numerics::dd::Dd;
use crate::numerics::exact::rounded_f64_from_big_ratio;

use super::rolling::{bool01, nanmax, nanmean, nanmin, nanstd, nansum, shape_panel};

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
        if len >= PAR_THRESHOLD && allow_inner_parallelism() {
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

/// Zero-copy elementwise binary with a scalar right-hand operand (`a op b_scalar`).
pub(crate) fn elementwise_binary_scalar_right(
    a: ArrayView2<'_, f64>,
    b: f64,
    op: &str,
) -> Result<Array2<f64>, String> {
    let (rows, n) = a.dim();
    let sa = contiguous_row_major(a);
    let len = sa.len();
    let mut out = vec![0.0_f64; len];
    match op {
        "add" => {
            for idx in 0..len {
                out[idx] = sa[idx] + b;
            }
        }
        "sub" => {
            for idx in 0..len {
                out[idx] = sa[idx] - b;
            }
        }
        "mul" => {
            for idx in 0..len {
                out[idx] = sa[idx] * b;
            }
        }
        "div" => {
            if b == 0.0 {
                out.fill(f64::NAN);
            } else {
                for idx in 0..len {
                    out[idx] = sa[idx] / b;
                }
            }
        }
        "pow" => {
            for idx in 0..len {
                out[idx] = power_value(sa[idx], b);
            }
        }
        "gt" => {
            for idx in 0..len {
                out[idx] = bool01(sa[idx] > b);
            }
        }
        "ge" => {
            for idx in 0..len {
                out[idx] = bool01(sa[idx] >= b);
            }
        }
        "lt" => {
            for idx in 0..len {
                out[idx] = bool01(sa[idx] < b);
            }
        }
        "le" => {
            for idx in 0..len {
                out[idx] = bool01(sa[idx] <= b);
            }
        }
        "eq" => {
            for idx in 0..len {
                out[idx] = bool01(sa[idx] == b);
            }
        }
        "ne" => {
            for idx in 0..len {
                out[idx] = bool01(sa[idx] != b);
            }
        }
        "and" => {
            if b == 0.0 {
                out.fill(0.0);
            } else {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] != 0.0);
                }
            }
        }
        "or" => {
            if b != 0.0 {
                out.fill(1.0);
            } else {
                for idx in 0..len {
                    out[idx] = bool01(sa[idx] != 0.0);
                }
            }
        }
        "min" => {
            if b.is_nan() {
                out.fill(f64::NAN);
            } else {
                for idx in 0..len {
                    let x = sa[idx];
                    out[idx] = if x.is_nan() { f64::NAN } else { x.min(b) };
                }
            }
        }
        "max" => {
            if b.is_nan() {
                out.fill(f64::NAN);
            } else {
                for idx in 0..len {
                    let x = sa[idx];
                    out[idx] = if x.is_nan() { f64::NAN } else { x.max(b) };
                }
            }
        }
        other => return Err(format!("unknown binary op '{other}'")),
    }
    Array2::from_shape_vec((rows, n), out)
        .map_err(|err| format!("binary scalar-right output shape error: {err}"))
}

/// Zero-copy elementwise binary with a scalar left-hand operand (`a_scalar op b`).
pub(crate) fn elementwise_binary_scalar_left(
    a: f64,
    b: ArrayView2<'_, f64>,
    op: &str,
) -> Result<Array2<f64>, String> {
    let (rows, n) = b.dim();
    let sb = contiguous_row_major(b);
    let len = sb.len();
    let mut out = vec![0.0_f64; len];
    match op {
        "add" => {
            for idx in 0..len {
                out[idx] = a + sb[idx];
            }
        }
        "sub" => {
            for idx in 0..len {
                out[idx] = a - sb[idx];
            }
        }
        "mul" => {
            for idx in 0..len {
                out[idx] = a * sb[idx];
            }
        }
        "div" => {
            for idx in 0..len {
                let y = sb[idx];
                out[idx] = if y == 0.0 { f64::NAN } else { a / y };
            }
        }
        "pow" => {
            for idx in 0..len {
                out[idx] = power_value(a, sb[idx]);
            }
        }
        "gt" => {
            for idx in 0..len {
                out[idx] = bool01(a > sb[idx]);
            }
        }
        "ge" => {
            for idx in 0..len {
                out[idx] = bool01(a >= sb[idx]);
            }
        }
        "lt" => {
            for idx in 0..len {
                out[idx] = bool01(a < sb[idx]);
            }
        }
        "le" => {
            for idx in 0..len {
                out[idx] = bool01(a <= sb[idx]);
            }
        }
        "eq" => {
            for idx in 0..len {
                out[idx] = bool01(a == sb[idx]);
            }
        }
        "ne" => {
            for idx in 0..len {
                out[idx] = bool01(a != sb[idx]);
            }
        }
        "and" => {
            if a == 0.0 {
                out.fill(0.0);
            } else {
                for idx in 0..len {
                    out[idx] = bool01(sb[idx] != 0.0);
                }
            }
        }
        "or" => {
            if a != 0.0 {
                out.fill(1.0);
            } else {
                for idx in 0..len {
                    out[idx] = bool01(sb[idx] != 0.0);
                }
            }
        }
        "min" => {
            if a.is_nan() {
                out.fill(f64::NAN);
            } else {
                for idx in 0..len {
                    let y = sb[idx];
                    out[idx] = if y.is_nan() { f64::NAN } else { a.min(y) };
                }
            }
        }
        "max" => {
            if a.is_nan() {
                out.fill(f64::NAN);
            } else {
                for idx in 0..len {
                    let y = sb[idx];
                    out[idx] = if y.is_nan() { f64::NAN } else { a.max(y) };
                }
            }
        }
        other => return Err(format!("unknown binary op '{other}'")),
    }
    Array2::from_shape_vec((rows, n), out)
        .map_err(|err| format!("binary scalar-left output shape error: {err}"))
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
        if len >= PAR_THRESHOLD && allow_inner_parallelism() {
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

/// Row-major O(1)-sliding `ts_cond_count` / `ts_cond_sum` / `ts_cond_mean` kernel.
///
/// Uses periodic DD re-anchoring every `max(256, 4 * w)` rows for `Sum`/`Mean` and
/// tracks `nz_count` for exact `0.0` empty-nonzero windows. Supports an optional
/// constant scalar `val_const` (e.g. `ts_cond_count(1.0, cond, w)`) with zero matrix alloc.
pub(crate) fn panel_ts_cond_sliding(
    val: Option<ArrayView2<'_, f64>>,
    val_const: f64,
    cond: ArrayView2<'_, f64>,
    w: usize,
    kind: CondAggKind,
    min_samples: Option<usize>,
) -> Array2<f64> {
    let (n_rows, n_instr) = cond.dim();
    if n_rows == 0 || n_instr == 0 {
        return shape_panel(n_rows, n_instr, Vec::new());
    }
    if w == 0 {
        return Array2::from_elem((n_rows, n_instr), f64::NAN);
    }
    let cond_data = contiguous_row_major(cond);
    let val_data = val.map(contiguous_row_major);
    let const_finite = val_const.is_finite();
    let mut out = vec![f64::NAN; n_rows * n_instr];

    if kind == CondAggKind::Count {
        let min_n = min_samples.unwrap_or(0);
        let mut cnt = vec![0_usize; n_instr];
        for r in 0..n_rows {
            let row_off = r * n_instr;
            let rc = &cond_data[row_off..row_off + n_instr];
            let dst = &mut out[row_off..row_off + n_instr];
            if r >= w {
                let old_off = (r - w) * n_instr;
                let oc = &cond_data[old_off..old_off + n_instr];
                if let Some(ref vd) = val_data {
                    let ov = &vd[old_off..old_off + n_instr];
                    for i in 0..n_instr {
                        let c = oc[i];
                        if c.is_finite() && c != 0.0 && ov[i].is_finite() {
                            cnt[i] -= 1;
                        }
                    }
                } else if const_finite {
                    for i in 0..n_instr {
                        let c = oc[i];
                        if c.is_finite() && c != 0.0 {
                            cnt[i] -= 1;
                        }
                    }
                }
            }
            if let Some(ref vd) = val_data {
                let rv = &vd[row_off..row_off + n_instr];
                for i in 0..n_instr {
                    let c = rc[i];
                    if c.is_finite() && c != 0.0 && rv[i].is_finite() {
                        cnt[i] += 1;
                    }
                    if cnt[i] >= min_n {
                        dst[i] = cnt[i] as f64;
                    }
                }
            } else if const_finite {
                for i in 0..n_instr {
                    let c = rc[i];
                    if c.is_finite() && c != 0.0 {
                        cnt[i] += 1;
                    }
                    if cnt[i] >= min_n {
                        dst[i] = cnt[i] as f64;
                    }
                }
            } else if min_n == 0 {
                dst.fill(0.0);
            }
        }
        return shape_panel(n_rows, n_instr, out);
    }

    let is_mean = kind == CondAggKind::Mean;
    let min_n = min_samples.unwrap_or(1).max(1);
    let reanchor_interval = w.saturating_mul(4).max(256);
    let mut sum_hi = vec![0.0_f64; n_instr];
    let mut sum_lo = vec![0.0_f64; n_instr];
    let mut cnt = vec![0_usize; n_instr];
    let mut nz_count = vec![0_usize; n_instr];
    let mut dirty = vec![false; n_instr];

    for r in 0..n_rows {
        let row_off = r * n_instr;
        let rc = &cond_data[row_off..row_off + n_instr];
        let dst = &mut out[row_off..row_off + n_instr];
        let periodic_reanchor = r >= w && r % reanchor_interval == 0;
        let start = r + 1 - w.min(r + 1);
        if r >= w {
            let old_off = (r - w) * n_instr;
            let oc = &cond_data[old_off..old_off + n_instr];
            for i in 0..n_instr {
                let c = oc[i];
                let ov = val_data.as_ref().map_or(val_const, |vd| vd[old_off + i]);
                if c.is_finite() && c != 0.0 && ov.is_finite() {
                    if ov != 0.0 {
                        let next = Dd {
                            hi: sum_hi[i],
                            lo: sum_lo[i],
                        }
                        .add_f64(-ov);
                        sum_hi[i] = next.hi;
                        sum_lo[i] = next.lo;
                        nz_count[i] -= 1;
                        dirty[i] = true;
                    }
                    cnt[i] -= 1;
                }
            }
        }
        for i in 0..n_instr {
            let c = rc[i];
            let rv = val_data.as_ref().map_or(val_const, |vd| vd[row_off + i]);
            if c.is_finite() && c != 0.0 && rv.is_finite() {
                if rv != 0.0 {
                    let next = Dd {
                        hi: sum_hi[i],
                        lo: sum_lo[i],
                    }
                    .add_f64(rv);
                    sum_hi[i] = next.hi;
                    sum_lo[i] = next.lo;
                    nz_count[i] += 1;
                }
                cnt[i] += 1;
            }
            let c_u = cnt[i];
            if c_u == 0 {
                sum_hi[i] = 0.0;
                sum_lo[i] = 0.0;
                nz_count[i] = 0;
                dirty[i] = false;
                continue;
            }
            if nz_count[i] == 0 {
                sum_hi[i] = 0.0;
                sum_lo[i] = 0.0;
                dirty[i] = false;
                if c_u >= min_n {
                    dst[i] = 0.0;
                }
                continue;
            }
            if periodic_reanchor && dirty[i] {
                let mut rs = Dd::zero();
                for rr in start..=r {
                    let tc = cond_data[rr * n_instr + i];
                    let tv = val_data
                        .as_ref()
                        .map_or(val_const, |vd| vd[rr * n_instr + i]);
                    if tc.is_finite() && tc != 0.0 && tv.is_finite() && tv != 0.0 {
                        rs = rs.add_f64(tv);
                    }
                }
                sum_hi[i] = rs.hi;
                sum_lo[i] = rs.lo;
                dirty[i] = false;
            }
            if c_u >= min_n {
                let s = Dd {
                    hi: sum_hi[i],
                    lo: sum_lo[i],
                };
                let res = if is_mean {
                    let m = s.div_f64(c_u as f64);
                    m.hi + m.lo
                } else {
                    s.hi + s.lo
                };
                if res.is_finite() {
                    dst[i] = res;
                }
            }
        }
    }
    shape_panel(n_rows, n_instr, out)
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
mod tests {
    use num_bigint::Sign;
    use num_traits::{Signed, Zero};

    use crate::numerics::dd::{
        exact_window_corr, exact_window_cov, exact_window_std, exact_window_total,
    };
    use crate::numerics::exact::{
        ExactDyadicBivariateMoments, finite_binary_integer, rounded_f64_from_big_sqrt_ratio,
    };

    use super::super::moments::ts_skew_into;
    use super::super::ols::exact_window_regression;
    use super::super::rank_decay::exact_window_decay_linear;
    use super::super::rolling::windowed;
    use super::super::*;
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
