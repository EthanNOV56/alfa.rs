//! Elementwise math, financial pricing solvers, calendar/string/conditional panel operators.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy elementwise and string/curve interpolation loops"
)]

use std::collections::HashMap;
use std::sync::Arc;

use alfars_core::ids::stable_category_hash_i64;
use ndarray::Array2;

use crate::ast::{Expr, split_field};
use crate::error::FactorError;
use crate::kernels::pricing;
use crate::kernels::ts as kernels;

use super::types::{
    EvalCtx, arg_view, decode_cal_date_f64, integer_parameter, nonnegative_usize_parameter,
    positive_window, write_panel_col, write_panel_row,
};

pub(super) fn try_eval_fast_panel_op(
    name: &str,
    args: &[Arc<Expr>],
    arg_panels: &[Arc<Array2<f64>>],
    ctx: &EvalCtx<'_>,
) -> Result<Option<Array2<f64>>, FactorError> {
    let n_rows = ctx.rows.len();
    let n_instr = ctx.instruments.len();
    let fast_result: Option<Array2<f64>> = match name {
        "neg" | "abs" | "sign" | "log" | "log10" | "exp" | "sqrt" | "not" | "normal_cdf"
        | "norm_cdf" | "norm_pdf" | "isnan" | "isfinite" => Some(
            kernels::elementwise_unary(arg_panels[0].view(), name)
                .map_err(|msg| FactorError::UnknownOperator { name: msg })?,
        ),
        "add" | "sub" | "mul" | "div" | "pow" | "min" | "max" | "gt" | "ge" | "lt" | "le"
        | "eq" | "ne" | "and" | "or" => Some(
            kernels::elementwise_binary(arg_panels[0].view(), arg_panels[1].view(), name)
                .map_err(|msg| FactorError::UnknownOperator { name: msg })?,
        ),
        "power" => Some(
            kernels::elementwise_binary(arg_panels[0].view(), arg_panels[1].view(), "pow")
                .map_err(|msg| FactorError::UnknownOperator { name: msg })?,
        ),
        "fma" => Some(
            kernels::elementwise_fma(
                arg_panels[0].view(),
                arg_panels[1].view(),
                arg_panels[2].view(),
            )
            .map_err(|detail| FactorError::ContractViolation { detail })?,
        ),
        "bs_implied_vol" => {
            if !(5..=7).contains(&arg_panels.len()) {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "bs_implied_vol expects 5 to 7 arguments, got {}",
                        arg_panels.len()
                    ),
                });
            }
            Some(
                pricing::elementwise_bs_implied_vol(
                    arg_panels[0].view(),
                    arg_panels[1].view(),
                    arg_panels[2].view(),
                    arg_panels[3].view(),
                    arg_panels[4].view(),
                    arg_panels.get(5).map(|p| p.view()),
                    arg_panels.get(6).map(|p| p.view()),
                )
                .map_err(|detail| FactorError::ContractViolation { detail })?,
            )
        }
        "bond_ytm" => {
            if !(3..=6).contains(&arg_panels.len()) {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "bond_ytm expects 3 to 6 arguments, got {}",
                        arg_panels.len()
                    ),
                });
            }
            Some(
                pricing::elementwise_bond_ytm_with_inclusive(
                    arg_view(arg_panels, 0, name)?,
                    arg_view(arg_panels, 1, name)?,
                    arg_view(arg_panels, 2, name)?,
                    arg_panels.get(3).map(|p| p.view()),
                    arg_panels.get(4).map(|p| p.view()),
                    arg_panels.get(5).map(|p| p.view()),
                )
                .map_err(|detail| FactorError::ContractViolation { detail })?,
            )
        }
        "cashflow_irr" => {
            if arg_panels.len() < 3 || arg_panels.len().is_multiple_of(2) {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "cashflow_irr expects odd arity >= 3, got {}",
                        arg_panels.len()
                    ),
                });
            }
            let (price_panel, rest_panels) =
                arg_panels
                    .split_first()
                    .ok_or_else(|| FactorError::ContractViolation {
                        detail: "cashflow_irr missing price argument".to_string(),
                    })?;
            let pair_views: Vec<_> = rest_panels.iter().map(|p| p.view()).collect();
            Some(
                pricing::elementwise_cashflow_irr(price_panel.view(), &pair_views)
                    .map_err(|detail| FactorError::ContractViolation { detail })?,
            )
        }
        "tf_binomial_cb" => {
            let views: Vec<_> = arg_panels.iter().map(|p| p.view()).collect();
            Some(
                pricing::elementwise_tf_binomial_cb(&views)
                    .map_err(|detail| FactorError::ContractViolation { detail })?,
            )
        }
        "bs_call" | "bs_put" | "bs_delta" | "bs_gamma" | "bs_vega" | "bs_theta" => {
            if !(5..=6).contains(&arg_panels.len()) {
                return Err(FactorError::ContractViolation {
                    detail: format!("{name} expects 5 to 6 arguments, got {}", arg_panels.len()),
                });
            }
            Some(
                pricing::elementwise_bs_metric(
                    name,
                    arg_view(arg_panels, 0, name)?,
                    arg_view(arg_panels, 1, name)?,
                    arg_view(arg_panels, 2, name)?,
                    arg_view(arg_panels, 3, name)?,
                    arg_view(arg_panels, 4, name)?,
                    arg_panels.get(5).map(|p| p.view()),
                )
                .map_err(|detail| FactorError::ContractViolation { detail })?,
            )
        }
        "black76_iv" => {
            if !(6..=8).contains(&arg_panels.len()) {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "black76_iv expects 6 to 8 arguments, got {}",
                        arg_panels.len()
                    ),
                });
            }
            Some(
                pricing::elementwise_black76_iv(
                    arg_view(arg_panels, 0, name)?,
                    arg_view(arg_panels, 1, name)?,
                    arg_view(arg_panels, 2, name)?,
                    arg_view(arg_panels, 3, name)?,
                    arg_view(arg_panels, 4, name)?,
                    arg_view(arg_panels, 5, name)?,
                    arg_panels.get(6).map(|p| p.view()),
                    arg_panels.get(7).map(|p| p.view()),
                )
                .map_err(|detail| FactorError::ContractViolation { detail })?,
            )
        }
        "bachelier_iv" => {
            if arg_panels.len() != 6 {
                return Err(FactorError::ContractViolation {
                    detail: format!("bachelier_iv expects 6 arguments, got {}", arg_panels.len()),
                });
            }
            Some(
                pricing::elementwise_bachelier_iv(
                    arg_view(arg_panels, 0, name)?,
                    arg_view(arg_panels, 1, name)?,
                    arg_view(arg_panels, 2, name)?,
                    arg_view(arg_panels, 3, name)?,
                    arg_view(arg_panels, 4, name)?,
                    arg_view(arg_panels, 5, name)?,
                )
                .map_err(|detail| FactorError::ContractViolation { detail })?,
            )
        }
        "merton_dd" => {
            if !(4..=5).contains(&arg_panels.len()) {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "merton_dd expects 4 to 5 arguments, got {}",
                        arg_panels.len()
                    ),
                });
            }
            Some(
                pricing::elementwise_merton_dd(
                    arg_view(arg_panels, 0, name)?,
                    arg_view(arg_panels, 1, name)?,
                    arg_view(arg_panels, 2, name)?,
                    arg_view(arg_panels, 3, name)?,
                    arg_panels.get(4).map(|p| p.view()),
                )
                .map_err(|detail| FactorError::ContractViolation { detail })?,
            )
        }
        "t_cdf" => Some(
            pricing::elementwise_t_cdf(
                arg_view(arg_panels, 0, name)?,
                arg_view(arg_panels, 1, name)?,
            )
            .map_err(|detail| FactorError::ContractViolation { detail })?,
        ),
        "norm_inv" => Some(
            pricing::elementwise_norm_inv(arg_view(arg_panels, 0, name)?)
                .map_err(|detail| FactorError::ContractViolation { detail })?,
        ),
        "returns" if args.len() == 1 => {
            Some(kernels::panel_returns(arg_view(arg_panels, 0, name)?))
        }
        "clip" => Some(
            kernels::elementwise_clip(
                arg_view(arg_panels, 0, name)?,
                arg_view(arg_panels, 1, name)?,
                arg_view(arg_panels, 2, name)?,
            )
            .map_err(|detail| FactorError::ContractViolation { detail })?,
        ),
        "signed_power" => Some(
            kernels::elementwise_signed_power(
                arg_view(arg_panels, 0, name)?,
                arg_view(arg_panels, 1, name)?,
            )
            .map_err(|detail| FactorError::ContractViolation { detail })?,
        ),
        "ne_safe" | "eq3" | "ne3" | "gt3" | "ge3" | "lt3" | "le3" => Some(
            kernels::elementwise_cmp_safe(
                arg_view(arg_panels, 0, name)?,
                arg_view(arg_panels, 1, name)?,
                name,
            )
            .map_err(|msg| FactorError::UnknownOperator { name: msg })?,
        ),
        "cal_trading_days_between" => {
            let mut cal: Vec<i32> = if let Some(days) = &ctx.calendar_days {
                days.to_vec()
            } else {
                ctx.scalar_panel
                    .dates()
                    .iter()
                    .map(|d| d.days() as i32)
                    .collect()
            };
            cal.sort_unstable();
            cal.dedup();
            let start_p = arg_view(arg_panels, 0, name)?;
            let end_p = arg_view(arg_panels, 1, name)?;
            let mut out = Array2::from_elem((n_rows, n_instr), f64::NAN);
            ndarray::Zip::from(&mut out)
                .and(&start_p)
                .and(&end_p)
                .for_each(|dst, &sf, &ef| {
                    let (Some(s), Some(e)) = (decode_cal_date_f64(sf), decode_cal_date_f64(ef))
                    else {
                        return;
                    };
                    *dst = if s == e {
                        0.0
                    } else if e > s {
                        let idx_e = cal.partition_point(|&d| d <= e);
                        let idx_s = cal.partition_point(|&d| d <= s);
                        (idx_e - idx_s) as f64
                    } else {
                        let idx_s = cal.partition_point(|&d| d <= s);
                        let idx_e = cal.partition_point(|&d| d <= e);
                        -((idx_s - idx_e) as f64)
                    };
                });
            Some(out)
        }

        "startswith" | "endswith" | "contains_str"
            if n_rows > 0
                && matches!(
                    args.first().map(|a| a.as_ref()),
                    Some(Expr::Column(field)) if split_field(field).1 == "symbol"
                ) =>
        {
            let pat_val = arg_panels[1].view()[[0, 0]];
            let pat_hash = pat_val.round() as i64;
            if let Some(pat) = ctx.lookup_label(pat_hash) {
                let x = arg_panels[0].view();
                let mut row0 = vec![0.0_f64; n_instr];
                for i in 0..n_instr {
                    let v = x[[0, i]];
                    if v.is_finite() {
                        let h = v.round() as i64;
                        if let Some(label) = ctx.lookup_label(h) {
                            let ok = match name {
                                "startswith" => label.starts_with(pat.as_ref()),
                                "endswith" => label.ends_with(pat.as_ref()),
                                _ => label.contains(pat.as_ref()),
                            };
                            if ok {
                                row0[i] = 1.0;
                            }
                        }
                    }
                }
                let total = n_rows * n_instr;
                let mut data = vec![0.0_f64; total];
                if n_instr > 0 {
                    if total >= 131_072 {
                        use rayon::prelude::*;
                        data.par_chunks_mut(n_instr)
                            .for_each(|row| row.copy_from_slice(&row0));
                    } else {
                        for row in data.chunks_mut(n_instr) {
                            row.copy_from_slice(&row0);
                        }
                    }
                }
                Array2::from_shape_vec((n_rows, n_instr), data).ok()
            } else {
                None
            }
        }

        _ => None,
    };
    Ok(fast_result)
}

pub(super) fn try_eval_panel_op(
    name: &str,
    args: &[Arc<Expr>],
    arg_panels: &[Arc<Array2<f64>>],
    ctx: &EvalCtx<'_>,
    panel: &mut Array2<f64>,
) -> Result<bool, FactorError> {
    let n_rows = ctx.rows.len();
    let n_instr = ctx.instruments.len();
    match name {
        // --- elem ---
        "returns" => {
            let x = arg_panels[0].view();
            let k = if args.len() > 1 {
                positive_window(args, 1, name)?
            } else {
                1
            };
            if k == 1 {
                *panel = kernels::panel_returns(x);
            } else {
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = kernels::returns_lag(&col, k);
                    for r in 0..n_rows {
                        panel[[r, i]] = out[r];
                    }
                }
            }
        }

        "quesval" | "quesval2" => {
            let (a, b, c, d) = (
                arg_view(arg_panels, 0, name)?,
                arg_view(arg_panels, 1, name)?,
                arg_view(arg_panels, 2, name)?,
                arg_view(arg_panels, 3, name)?,
            );
            for i in 0..n_instr {
                let c0 = a.column(i).to_vec();
                let c1 = b.column(i).to_vec();
                let c2 = c.column(i).to_vec();
                let c3 = d.column(i).to_vec();
                let out = if name == "quesval" {
                    kernels::quesval(&c0, &c1, &c2, &c3)
                } else {
                    kernels::quesval2(&c0, &c1, &c2, &c3)
                };
                write_panel_col(panel, i, &out);
            }
        }
        "event_agg" => {
            return Err(FactorError::ContractViolation {
                    detail: "operator 'event_agg' is declared-only: use DataSpec EventAggJoin for PIT event aggregations".to_string(),
                });
        }
        "where" => {
            let cond = arg_view(arg_panels, 0, name)?;
            let a = arg_view(arg_panels, 1, name)?;
            let b = arg_view(arg_panels, 2, name)?;
            ndarray::Zip::from(&mut *panel)
                .and(&cond)
                .and(&a)
                .and(&b)
                .for_each(|dst, &cv, &av, &bv| {
                    *dst = if cv.is_finite() && cv != 0.0 { av } else { bv };
                });
        }
        "fill_nan" => {
            let x = arg_view(arg_panels, 0, name)?;
            let fb = arg_view(arg_panels, 1, name)?;
            ndarray::Zip::from(&mut *panel)
                .and(&x)
                .and(&fb)
                .for_each(|dst, &v, &f| {
                    *dst = if v.is_finite() { v } else { f };
                });
        }
        "coalesce" => {
            for ((r, i), dst) in panel.indexed_iter_mut() {
                let mut chosen = f64::NAN;
                for ap in arg_panels {
                    if let Some(&v) = ap.get((r, i))
                        && v.is_finite()
                    {
                        chosen = v;
                        break;
                    }
                }
                *dst = chosen;
            }
        }
        "eq_str" => {
            let target_hash = integer_parameter(args, 1, name)?;
            let x = arg_view(arg_panels, 0, name)?;
            ndarray::Zip::from(&mut *panel).and(&x).for_each(|dst, &v| {
                *dst = if v.is_finite() && (v.round() as i64) == target_hash {
                    1.0
                } else {
                    0.0
                };
            });
        }
        "in_str" => {
            let mut targets = Vec::with_capacity(args.len().saturating_sub(1));
            for idx in 1..args.len() {
                targets.push(integer_parameter(args, idx, name)?);
            }
            let x = arg_view(arg_panels, 0, name)?;
            ndarray::Zip::from(&mut *panel).and(&x).for_each(|dst, &v| {
                *dst = if v.is_finite() && targets.contains(&(v.round() as i64)) {
                    1.0
                } else {
                    0.0
                };
            });
        }
        "startswith" | "endswith" | "contains_str" => {
            let pat_hash = integer_parameter(args, 1, name)?;
            let pat = ctx
                .lookup_label(pat_hash)
                .ok_or_else(|| FactorError::ContractViolation {
                    detail: format!("operator '{name}' string literal pattern is not interned"),
                })?;
            let x = arg_view(arg_panels, 0, name)?;
            let is_symbol_col = matches!(
                args.first().map(Arc::as_ref),
                Some(Expr::Column(field)) if split_field(field).1 == "symbol"
            );
            if is_symbol_col && n_rows > 0 {
                // `symbol` is constant down every column: evaluate once per instrument and broadcast!
                let mut row0 = vec![0.0_f64; n_instr];
                for (slot, &v) in row0.iter_mut().zip(x.row(0).iter()) {
                    if v.is_finite() {
                        let h = v.round() as i64;
                        if let Some(label) = ctx.lookup_label(h) {
                            let ok = match name {
                                "startswith" => label.starts_with(pat.as_ref()),
                                "endswith" => label.ends_with(pat.as_ref()),
                                _ => label.contains(pat.as_ref()),
                            };
                            if ok {
                                *slot = 1.0;
                            }
                        }
                    }
                }
                if let Some(dst) = panel.as_slice_mut() {
                    for row_dst in dst.chunks_exact_mut(n_instr) {
                        row_dst.copy_from_slice(&row0);
                    }
                } else {
                    for r in 0..n_rows {
                        write_panel_row(panel, r, &row0);
                    }
                }
            } else {
                let mut memo: ahash::AHashMap<i64, f64> = ahash::AHashMap::new();
                ndarray::Zip::from(&mut *panel).and(&x).for_each(|dst, &v| {
                    if !v.is_finite() {
                        *dst = 0.0;
                        return;
                    }
                    let h = v.round() as i64;
                    let matched = *memo.entry(h).or_insert_with(|| match ctx.lookup_label(h) {
                        Some(label) => {
                            let ok = match name {
                                "startswith" => label.starts_with(pat.as_ref()),
                                "endswith" => label.ends_with(pat.as_ref()),
                                _ => label.contains(pat.as_ref()),
                            };
                            if ok { 1.0 } else { 0.0 }
                        }
                        None => 0.0,
                    });
                    *dst = matched;
                });
            }
        }
        "str_slice" => {
            let start = nonnegative_usize_parameter(args, 1, name)?;
            let len = nonnegative_usize_parameter(args, 2, name)?;
            let x = arg_view(arg_panels, 0, name)?;
            let mut memo: HashMap<i64, f64> = HashMap::new();
            ndarray::Zip::from(&mut *panel).and(&x).for_each(|dst, &v| {
                if !v.is_finite() {
                    *dst = f64::NAN;
                    return;
                }
                let h = v.round() as i64;
                let out_v = *memo.entry(h).or_insert_with(|| match ctx.lookup_label(h) {
                    Some(label) => {
                        let sliced: String = label.chars().skip(start).take(len).collect();
                        let out_h = stable_category_hash_i64(&sliced);
                        ctx.record_derived_label(out_h, Arc::from(sliced));
                        out_h as f64
                    }
                    None => f64::NAN,
                });
                *dst = out_v;
            });
        }
        "interp_curve" => {
            let rest = arg_panels.len().saturating_sub(1);
            if rest < 2 {
                return Err(FactorError::ContractViolation {
                    detail: "interp_curve requires at least one (knot, y) pair".to_string(),
                });
            }
            let has_fallback = rest % 2 == 1;
            let n_pairs = rest / 2;
            let x = arg_view(arg_panels, 0, name)?;
            let fallback_panel = if has_fallback {
                arg_panels.last().map(|p| p.view())
            } else {
                None
            };
            let pair_panels = arg_panels.get(1..(1 + 2 * n_pairs)).unwrap_or_default();
            let mut pts: Vec<(f64, f64)> = Vec::with_capacity(n_pairs);
            for ((r, i), dst) in panel.indexed_iter_mut() {
                let xv = x.get((r, i)).copied().unwrap_or(f64::NAN);
                let fb = fallback_panel
                    .and_then(|p| p.get((r, i)).copied())
                    .unwrap_or(f64::NAN);
                if !xv.is_finite() {
                    *dst = fb;
                    continue;
                }
                pts.clear();
                for [kp, yp] in pair_panels.as_chunks::<2>().0 {
                    let kv = kp.get((r, i)).copied().unwrap_or(f64::NAN);
                    let yv = yp.get((r, i)).copied().unwrap_or(f64::NAN);
                    if kv.is_finite() && yv.is_finite() {
                        pts.push((kv, yv));
                    }
                }
                if pts.is_empty() {
                    *dst = fb;
                    continue;
                }
                pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                let first_pt = pts.first().copied().unwrap_or((f64::NAN, f64::NAN));
                let last_pt = pts.last().copied().unwrap_or((f64::NAN, f64::NAN));
                let out_v = if xv <= first_pt.0 {
                    first_pt.1
                } else if xv >= last_pt.0 {
                    last_pt.1
                } else {
                    let mut interp = last_pt.1;
                    for w in pts.windows(2) {
                        if let [(k0, y0), (k1, y1)] = *w
                            && xv <= k1
                        {
                            interp = if (k1 - k0).abs() == 0.0 {
                                y0
                            } else {
                                y0 + (xv - k0) / (k1 - k0) * (y1 - y0)
                            };
                            break;
                        }
                    }
                    interp
                };
                *dst = out_v;
            }
        }

        _ => return Ok(false),
    }
    Ok(true)
}
