//! Time-series rolling, EWM, multi-OLS, polynomial OLS, tail-risk, and microstructure operators.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy per-instrument rolling time-series loops"
)]

use std::sync::Arc;

use ndarray::Array2;

use crate::ast::{Expr, decode_calendar_agg, decode_calendar_freq};
use crate::error::FactorError;
use crate::kernels::calendar;
use crate::kernels::ewm;
use crate::kernels::microstructure;
use crate::kernels::tail_econ;
use crate::kernels::ts as kernels;
use crate::numerics::qr as ols_qr;
use crate::numerics::regression as regression_exact;

use super::types::{
    EvalCtx, ScalarArg, arg_panel, finite_parameter, integer_parameter, mask_cs_args,
    mask_nonmembers, masked_view, nonnegative_usize_parameter, positive_window, quantile_parameter,
    ts_window_argument_index, write_panel_col, write_panel_row,
};

pub(super) fn try_eval_fast_ts_op(
    name: &str,
    args: &[Arc<Expr>],
    arg_panels: &[ScalarArg<'_>],
    n_rows: usize,
    n_instr: usize,
) -> Result<Option<Array2<f64>>, FactorError> {
    let fast_result: Option<Array2<f64>> = match name {
        "ts_mean" | "ts_sum" | "ts_std" | "ts_max" | "ts_min" | "ts_argmax" | "ts_argmin"
        | "ts_delay" | "ts_delta" | "ts_count" | "ts_decay_linear" | "ts_wma" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let w = positive_window(args, 1, name)?;
            let min_samples = if args.len() > 2 {
                Some(positive_window(args, 2, name)?)
            } else {
                None
            };
            let mut out = match name {
                "ts_mean" => kernels::panel_ts_total(x, w, true),
                "ts_sum" => kernels::panel_ts_total(x, w, false),
                "ts_std" => kernels::panel_ts_std(x, w),
                "ts_max" => kernels::panel_ts_min_max(x, w, true),
                "ts_min" => kernels::panel_ts_min_max(x, w, false),
                "ts_argmax" => kernels::panel_ts_argmax_argmin(x, w, true),
                "ts_argmin" => kernels::panel_ts_argmax_argmin(x, w, false),
                "ts_delay" => kernels::panel_ts_delay(x, w),
                "ts_delta" => kernels::panel_ts_delta(x, w),
                "ts_count" => kernels::panel_ts_count(x, w),
                _ => kernels::panel_ts_decay_linear(x, w),
            };
            if let Some(mp) = min_samples {
                kernels::apply_min_samples_unary(&mut out, x, w, mp);
            }
            Some(out)
        }
        "ts_median" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let w = positive_window(args, 1, name)?;
            let min_samples = if args.len() > 2 {
                Some(positive_window(args, 2, name)?)
            } else {
                None
            };
            let mut out = kernels::panel_ts_quantile(x, w, 0.5);
            if let Some(mp) = min_samples {
                kernels::apply_min_samples_unary(&mut out, x, w, mp);
            }
            Some(out)
        }
        "ts_quantile" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let w = positive_window(args, 1, name)?;
            let q = quantile_parameter(args, 2, name)?;
            let min_samples = if args.len() > 3 {
                Some(positive_window(args, 3, name)?)
            } else {
                None
            };
            let mut out = kernels::panel_ts_quantile(x, w, q);
            if let Some(mp) = min_samples {
                kernels::apply_min_samples_unary(&mut out, x, w, mp);
            }
            Some(out)
        }
        "ts_skew" | "ts_kurt" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let window = positive_window(args, 1, name)?;
            let min_samples = if args.len() > 2 {
                positive_window(args, 2, name)?
            } else if name == "ts_skew" {
                3
            } else {
                4
            };
            Some(kernels::panel_ts_skew_kurt(
                x,
                window,
                min_samples,
                name == "ts_kurt",
            ))
        }
        "ts_correlation" | "ts_cov" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
            let (x, y, w) = (p0.view(), p1.view(), positive_window(args, 2, name)?);
            let min_samples = if args.len() > 3 {
                Some(positive_window(args, 3, name)?)
            } else {
                None
            };
            let mut out = kernels::panel_ts_bivariate(x, y, w, name == "ts_correlation");
            if let Some(mp) = min_samples {
                kernels::apply_min_samples_bivariate(&mut out, x, y, w, mp);
            }
            Some(out)
        }
        "ts_decay_exp" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let w = positive_window(args, 1, name)?;
            let decay = finite_parameter(args, 2, name)?;
            if !(decay.is_finite() && decay > 0.0 && decay <= 1.0) {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "operator '{name}' parameter 'decay' must be in (0,1], got {decay}"
                    ),
                });
            }
            let min_samples = if args.len() > 3 {
                positive_window(args, 3, name)?
            } else {
                1
            };
            Some(kernels::panel_ts_decay_exp(x, w, decay, min_samples))
        }
        "ts_slope" if args.len() == 2 => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let (x, w) = (p0.view(), positive_window(args, 1, name)?);
            Some(kernels::panel_ts_regression(
                x,
                w,
                kernels::TsRegKind::Slope,
            ))
        }
        "ts_resi" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let (x, w) = (p0.view(), positive_window(args, 1, name)?);
            let min_samples = if args.len() > 2 {
                Some(positive_window(args, 2, name)?.max(2))
            } else {
                None
            };
            let mut out = kernels::panel_ts_regression(x, w, kernels::TsRegKind::Resi);
            if let Some(mp) = min_samples {
                kernels::apply_min_samples_unary(&mut out, x, w, mp);
            }
            Some(out)
        }
        "ts_rsquare" if !crate::checked::is_ts_rsquare_bivariate(args) => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let (x, w) = (p0.view(), positive_window(args, 1, name)?);
            let min_samples = if args.len() > 2 {
                Some(positive_window(args, 2, name)?.max(2))
            } else {
                None
            };
            let mut out = kernels::panel_ts_regression(x, w, kernels::TsRegKind::Rsquare);
            if let Some(mp) = min_samples {
                kernels::apply_min_samples_unary(&mut out, x, w, mp);
            }
            Some(out)
        }
        "ts_rank" | "ts_product" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let (x, w) = (p0.view(), positive_window(args, 1, name)?);
            let min_samples = if args.len() > 2 {
                Some(positive_window(args, 2, name)?)
            } else {
                None
            };
            let mut out = if name == "ts_rank" {
                kernels::panel_ts_rank(x, w)
            } else {
                kernels::panel_ts_product(x, w)
            };
            if let Some(mp) = min_samples {
                kernels::apply_min_samples_unary(&mut out, x, w, mp);
            }
            Some(out)
        }
        "sma" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let (x, w) = (p0.view(), positive_window(args, 1, name)?);
            let m = if args.len() > 2 {
                finite_parameter(args, 2, name)?
            } else {
                1.0
            };
            let min_samples = if args.len() > 3 {
                positive_window(args, 3, name)?
            } else {
                1
            };
            let alpha = m / w as f64;
            Some(kernels::panel_ts_sma(x, alpha, min_samples))
        }
        "ema" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let span = positive_window(args, 1, name)?;
            let min_samples = if args.len() > 2 {
                positive_window(args, 2, name)?
            } else {
                1
            };
            let alpha = 2.0 / (span.max(1) as f64 + 1.0);
            Some(kernels::panel_ts_sma(x, alpha, min_samples))
        }
        "ts_ema_var" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let alpha = finite_parameter(args, 1, name)?;
            if !(0.0..=1.0).contains(&alpha) {
                return Err(FactorError::ContractViolation {
                    detail: format!("operator '{name}' alpha must be in [0,1], got {alpha}"),
                });
            }
            Some(kernels::panel_ts_sma(x, alpha, 1))
        }
        "ts_regbeta" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
            let window = positive_window(args, 2, name)?;
            let min_samples = if args.len() > 3 {
                positive_window(args, 3, name)?
            } else {
                2
            };
            Some(kernels::panel_ts_regbeta(
                p0.view(),
                p1.view(),
                window,
                min_samples,
            ))
        }
        "ts_regresi" if args.len() == 3 => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
            let window = positive_window(args, 2, name)?;
            Some(kernels::panel_ts_regresi_1(p0.view(), p1.view(), window)?)
        }
        "ts_cond_count" | "ts_cond_sum" | "ts_cond_mean" => {
            let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
            let cond = p1.view();
            let w = positive_window(args, 2, name)?;
            let min_samples = if args.len() > 3 {
                Some(positive_window(args, 3, name)?)
            } else {
                None
            };
            let kind = match name {
                "ts_cond_count" => kernels::CondAggKind::Count,
                "ts_cond_sum" => kernels::CondAggKind::Sum,
                _ => kernels::CondAggKind::Mean,
            };
            if let Some(c) = arg_panels.first().and_then(ScalarArg::as_const) {
                Some(kernels::panel_ts_cond_sliding(
                    None,
                    c,
                    cond,
                    w,
                    kind,
                    min_samples,
                ))
            } else {
                let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
                Some(kernels::panel_ts_cond_sliding(
                    Some(p0.view()),
                    f64::NAN,
                    cond,
                    w,
                    kind,
                    min_samples,
                ))
            }
        }

        _ => None,
    };
    Ok(fast_result)
}

pub(super) fn try_eval_ts_op(
    name: &str,
    args: &[Arc<Expr>],
    arg_panels: &[ScalarArg<'_>],
    ctx: &EvalCtx<'_>,
    valid_from: usize,
    panel: &mut Array2<f64>,
) -> Result<bool, FactorError> {
    let n_rows = ctx.rows.len();
    let n_instr = ctx.instruments.len();
    match name {
        // --- ts family ---
        "ts_mad" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let (x, w) = (p0.view(), positive_window(args, 1, name)?);
            let min_samples = if args.len() > 2 {
                Some(positive_window(args, 2, name)?)
            } else {
                None
            };
            for i in 0..n_instr {
                let col = x.column(i).to_vec();
                let out = if let Some(mp) = min_samples {
                    kernels::ts_mad_min_samples(&col, w, mp)
                } else {
                    kernels::ts_mad(&col, w)
                };
                for r in 0..n_rows {
                    panel[[r, i]] = out[r];
                }
            }
        }
        "ffill" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let limit = if args.len() > 1 {
                Some(positive_window(args, 1, name)?)
            } else {
                None
            };
            for i in 0..n_instr {
                let col = x.column(i).to_vec();
                let out = kernels::ffill(&col, limit);
                for r in 0..n_rows {
                    panel[[r, i]] = out[r];
                }
            }
        }
        "ts_ols_slope" | "ts_ols_intercept" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
            let window = positive_window(args, 2, name)?;
            for instrument in 0..n_instr {
                let response = p0.view().column(instrument).to_vec();
                let predictor = p1.view().column(instrument).to_vec();
                let output = if name == "ts_ols_slope" {
                    kernels::ts_ols_slope(&response, &predictor, window)?
                } else {
                    kernels::ts_ols_intercept(&response, &predictor, window)?
                };
                for row in 0..n_rows {
                    panel[[row, instrument]] = output[row];
                }
            }
        }
        "ts_regresi" | "ts_regresi2" | "ts_regresi3" | "ts_regbeta2" | "ts_regbeta3" => {
            let window = positive_window(args, ts_window_argument_index(name), name)?;
            if name == "ts_regresi" && args.len() > 3 {
                let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
                let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
                let min_samples = positive_window(args, 3, name)?.max(2);
                for instrument in 0..n_instr {
                    let response = p0.view().column(instrument).to_vec();
                    let predictor = p1.view().column(instrument).to_vec();
                    let output =
                        kernels::ts_regresi_min_samples(&response, &predictor, window, min_samples);
                    for row in 0..n_rows {
                        panel[[row, instrument]] = output[row];
                    }
                }
            } else {
                let regressors = match name {
                    "ts_regresi" => 1,
                    "ts_regresi2" | "ts_regbeta2" => 2,
                    _ => 3,
                };
                let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
                let pred_panels: Vec<_> = (1..=regressors)
                    .map(|idx| arg_panel(arg_panels, idx, name, n_rows, n_instr))
                    .collect::<Result<_, _>>()?;
                for instrument in 0..n_instr {
                    let response = p0.view().column(instrument).to_vec();
                    let predictors = pred_panels
                        .iter()
                        .map(|p| p.view().column(instrument).to_vec())
                        .collect::<Vec<_>>();
                    let predictor_views = predictors.iter().map(Vec::as_slice).collect::<Vec<_>>();
                    let output = match name {
                        "ts_regresi" | "ts_regresi2" | "ts_regresi3" => {
                            regression_exact::ts_regresi(&response, &predictor_views, window)?
                        }
                        _ => {
                            regression_exact::ts_regbeta_last(&response, &predictor_views, window)?
                        }
                    };
                    for row in 0..n_rows {
                        panel[[row, instrument]] = output[row];
                    }
                }
            }
        }

        "ts_mass_sum" | "ts_mass_selected" => {
            let offset = usize::from(name == "ts_mass_sum");
            let window = positive_window(args, offset + 2, name)?;
            let numerator = positive_window(args, offset + 3, name)?;
            let denominator = positive_window(args, offset + 4, name)?;
            let p_score = arg_panel(arg_panels, offset, name, n_rows, n_instr)?;
            let p_mass = arg_panel(arg_panels, offset + 1, name, n_rows, n_instr)?;
            let p_payload = if offset == 1 {
                Some(arg_panel(arg_panels, 0, name, n_rows, n_instr)?)
            } else {
                None
            };
            for instrument in 0..n_instr {
                let score = p_score.view().column(instrument).to_vec();
                let mass = p_mass.view().column(instrument).to_vec();
                let payload = p_payload
                    .as_ref()
                    .map(|p| p.view().column(instrument).to_vec());
                let output = kernels::ts_mass_selection(
                    &score,
                    &mass,
                    payload.as_deref(),
                    window,
                    numerator,
                    denominator,
                );
                for row in 0..n_rows {
                    panel[[row, instrument]] = output[row];
                }
            }
        }
        "ts_rsquare" if crate::checked::is_ts_rsquare_bivariate(args) => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
            let w = positive_window(args, 2, name)?;
            let min_samples = if args.len() > 3 {
                positive_window(args, 3, name)?.max(2)
            } else {
                2
            };
            for i in 0..n_instr {
                let y_col = p0.view().column(i).to_vec();
                let x_col = p1.view().column(i).to_vec();
                let out = kernels::ts_rsquare_bivariate(&y_col, &x_col, w, min_samples);
                for r in 0..n_rows {
                    panel[[r, i]] = out[r];
                }
            }
        }
        "ts_slope" if args.len() > 2 => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let w = positive_window(args, 1, name)?;
            let min_samples = positive_window(args, 2, name)?.max(2);
            for i in 0..n_instr {
                let col = p0.view().column(i).to_vec();
                let out = kernels::ts_slope_min_samples(&col, w, min_samples);
                for r in 0..n_rows {
                    panel[[r, i]] = out[r];
                }
            }
        }
        "ts_ewm_mean" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let alpha = finite_parameter(args, 1, name)?;
            for i in 0..n_instr {
                let out = kernels::source_ewm_mean(&x.column(i).to_vec(), alpha)?;
                for r in 0..n_rows {
                    panel[[r, i]] = out[r];
                }
            }
        }
        "cumsum" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            for i in 0..n_instr {
                let col = x.column(i).to_vec();
                let out = kernels::cumulative_sum(&col);
                for r in 0..n_rows {
                    panel[[r, i]] = out[r];
                }
            }
        }

        "ts_var" | "ts_zscore" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let w = positive_window(args, 1, name)?;
            let min_samples = if args.len() > 2 {
                positive_window(args, 2, name)?
            } else {
                2
            };
            for i in 0..n_instr {
                let col = x.column(i).to_vec();
                let out = if name == "ts_var" {
                    kernels::ts_var(&col, w, min_samples)
                } else {
                    kernels::ts_zscore(&col, w, min_samples)
                };
                write_panel_col(panel, i, &out);
            }
        }
        "ts_rankcorr" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
            let (y, x) = (p0.view(), p1.view());
            let w = positive_window(args, 2, name)?;
            let min_samples = if args.len() > 3 {
                positive_window(args, 3, name)?
            } else {
                2
            };
            for i in 0..n_instr {
                let cy = y.column(i).to_vec();
                let cx = x.column(i).to_vec();
                let out = kernels::ts_rankcorr(&cy, &cx, w, min_samples);
                write_panel_col(panel, i, &out);
            }
        }
        "ts_streak" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let c = p0.view();
            for i in 0..n_instr {
                let col = c.column(i).to_vec();
                let out = kernels::ts_streak(&col);
                write_panel_col(panel, i, &out);
            }
        }
        "ts_cond_mean" | "ts_cond_sum" | "ts_cond_std" | "ts_cond_count" | "ts_cond_max"
        | "ts_cond_min" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
            let (val, cond) = (p0.view(), p1.view());
            let w = positive_window(args, 2, name)?;
            let min_samples = if args.len() > 3 {
                Some(positive_window(args, 3, name)?)
            } else {
                None
            };
            let kind = match name {
                "ts_cond_mean" => kernels::CondAggKind::Mean,
                "ts_cond_sum" => kernels::CondAggKind::Sum,
                "ts_cond_std" => kernels::CondAggKind::Std,
                "ts_cond_count" => kernels::CondAggKind::Count,
                "ts_cond_max" => kernels::CondAggKind::Max,
                _ => kernels::CondAggKind::Min,
            };
            for i in 0..n_instr {
                let cv = val.column(i).to_vec();
                let cc = cond.column(i).to_vec();
                let out = kernels::ts_cond_agg(&cv, &cc, w, kind, min_samples);
                write_panel_col(panel, i, &out);
            }
        }
        "ts_topk_mean" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let w = positive_window(args, 1, name)?;
            let k = positive_window(args, 2, name)?;
            let largest = if args.len() > 3 {
                nonnegative_usize_parameter(args, 3, name)? != 0
            } else {
                true
            };
            let min_samples = if args.len() > 4 {
                Some(positive_window(args, 4, name)?)
            } else {
                None
            };
            for i in 0..n_instr {
                let col = x.column(i).to_vec();
                let out = kernels::ts_topk_mean(&col, w, k, largest, min_samples);
                write_panel_col(panel, i, &out);
            }
        }
        "ts_cumprod" | "ts_cummax" | "ts_cummin" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            for i in 0..n_instr {
                let col = x.column(i).to_vec();
                let out = match name {
                    "ts_cumprod" => kernels::ts_cumprod(&col),
                    "ts_cummax" => kernels::ts_cummax(&col),
                    _ => kernels::ts_cummin(&col),
                };
                write_panel_col(panel, i, &out);
            }
        }
        "ts_expanding_mean" | "ts_expanding_std" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let min_samples = if args.len() > 1 {
                positive_window(args, 1, name)?
            } else if name == "ts_expanding_mean" {
                1
            } else {
                2
            };
            for i in 0..n_instr {
                let col = x.column(i).to_vec();
                let out = if name == "ts_expanding_mean" {
                    kernels::ts_expanding_mean(&col, min_samples)
                } else {
                    kernels::ts_expanding_std(&col, min_samples)
                };
                write_panel_col(panel, i, &out);
            }
        }
        "ts_ema_dynamic" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
            let (x, alpha) = (p0.view(), p1.view());
            let clamp = if args.len() > 2 {
                nonnegative_usize_parameter(args, 2, name)? != 0
            } else {
                true
            };
            let min_samples = if args.len() > 3 {
                positive_window(args, 3, name)?
            } else {
                1
            };
            for i in 0..n_instr {
                let cx = x.column(i).to_vec();
                let ca = alpha.column(i).to_vec();
                let out = ewm::ts_ema_dynamic(&cx, &ca, clamp, min_samples);
                write_panel_col(panel, i, &out);
            }
        }
        "ts_ewm_var" | "ts_ewm_std" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let halflife = finite_parameter(args, 1, name)?;
            let min_samples = if args.len() > 2 {
                positive_window(args, 2, name)?
            } else {
                2
            };
            let bias = if args.len() > 3 {
                nonnegative_usize_parameter(args, 3, name)? != 0
            } else {
                false
            };
            let take_sqrt = name == "ts_ewm_std";
            for i in 0..n_instr {
                let col = x.column(i).to_vec();
                let out = ewm::ts_ewm_var_or_std(&col, halflife, min_samples, bias, take_sqrt);
                write_panel_col(panel, i, &out);
            }
        }
        "ts_ewm_cov" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
            let (y, x) = (p0.view(), p1.view());
            let halflife = finite_parameter(args, 2, name)?;
            let min_samples = if args.len() > 3 {
                positive_window(args, 3, name)?
            } else {
                2
            };
            let bias = if args.len() > 4 {
                nonnegative_usize_parameter(args, 4, name)? != 0
            } else {
                false
            };
            for i in 0..n_instr {
                let cy = y.column(i).to_vec();
                let cx = x.column(i).to_vec();
                let out = ewm::ts_ewm_cov(&cy, &cx, halflife, min_samples, bias);
                write_panel_col(panel, i, &out);
            }
        }
        "ts_ewm_beta" | "ts_ewm_alpha" | "ts_ewm_resid" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
            let (y, x) = (p0.view(), p1.view());
            let halflife = finite_parameter(args, 2, name)?;
            let min_samples = if args.len() > 3 {
                positive_window(args, 3, name)?
            } else {
                3
            };
            let out_kind = match name {
                "ts_ewm_beta" => ewm::EwmWlsOutput::Beta,
                "ts_ewm_alpha" => ewm::EwmWlsOutput::Alpha,
                _ => ewm::EwmWlsOutput::Resid,
            };
            for i in 0..n_instr {
                let cy = y.column(i).to_vec();
                let cx = x.column(i).to_vec();
                let out = ewm::ts_ewm_wls(&cy, &cx, halflife, min_samples, out_kind);
                write_panel_col(panel, i, &out);
            }
        }
        "ts_multi_ols_beta"
        | "ts_multi_ols_resid"
        | "ts_multi_ols_rsquare"
        | "ts_multi_wls_beta"
        | "ts_multi_wls_resid"
        | "ts_multi_wls_rsquare" => {
            let weighted = name.starts_with("ts_multi_wls_");
            let is_beta = name.ends_with("_beta");
            let w_pos = if weighted { 2 } else { 1 };
            let w = positive_window(args, w_pos, name)?;
            let (output, min_pos, ai_pos, x_start) = if is_beta {
                let coef_idx = nonnegative_usize_parameter(args, w_pos + 1, name)?;
                (
                    ols_qr::MultiOlsOutput::Beta(coef_idx),
                    w_pos + 2,
                    w_pos + 3,
                    w_pos + 4,
                )
            } else {
                let kind = if name.ends_with("_resid") {
                    ols_qr::MultiOlsOutput::Resid
                } else {
                    ols_qr::MultiOlsOutput::Rsquare
                };
                (kind, w_pos + 1, w_pos + 2, w_pos + 3)
            };
            let min_samples = positive_window(args, min_pos, name)?;
            let add_intercept = nonnegative_usize_parameter(args, ai_pos, name)? != 0;
            let p_y = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let p_w = if weighted {
                Some(arg_panel(arg_panels, 1, name, n_rows, n_instr)?)
            } else {
                None
            };
            let x_resolved: Vec<_> = arg_panels
                .get(x_start..)
                .unwrap_or_default()
                .iter()
                .map(|p| p.as_panel(n_rows, n_instr))
                .collect::<Result<_, _>>()?;
            for i in 0..n_instr {
                let cy = p_y.view().column(i).to_vec();
                let cw = p_w.as_ref().map(|wp| wp.view().column(i).to_vec());
                let cxs: Vec<Vec<f64>> = x_resolved
                    .iter()
                    .map(|p| p.view().column(i).to_vec())
                    .collect();
                let x_views: Vec<&[f64]> = cxs.iter().map(Vec::as_slice).collect();
                let out = ols_qr::ts_multi_ols(
                    &cy,
                    &x_views,
                    cw.as_deref(),
                    w,
                    min_samples,
                    add_intercept,
                    output,
                );
                write_panel_col(panel, i, &out);
            }
        }
        "ts_poly_coef" | "ts_poly_resid" | "ts_poly_rsquare" | "ts_poly_ols" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let y = p0.view();
            let w = positive_window(args, 1, name)?;
            let degree = nonnegative_usize_parameter(args, 2, name)?;
            let (output, mp_idx) = if name == "ts_poly_coef" {
                let coef_idx = nonnegative_usize_parameter(args, 3, name)?;
                (ols_qr::PolyOlsOutput::Coef(coef_idx), 4usize)
            } else {
                let kind = match name {
                    "ts_poly_resid" => ols_qr::PolyOlsOutput::Resid,
                    "ts_poly_rsquare" => ols_qr::PolyOlsOutput::Rsquare,
                    _ => ols_qr::PolyOlsOutput::Fitted,
                };
                (kind, 3usize)
            };
            let min_samples = if args.len() > mp_idx {
                positive_window(args, mp_idx, name)?
            } else {
                degree + 2
            };
            for i in 0..n_instr {
                let cy = y.column(i).to_vec();
                let out = ols_qr::ts_poly_ols(&cy, w, degree, min_samples, output);
                write_panel_col(panel, i, &out);
            }
        }
        "ts_arma_resi" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let w = positive_window(args, 1, name)?;
            let p = if args.len() > 2 {
                nonnegative_usize_parameter(args, 2, name)?
            } else {
                1
            };
            let q = if args.len() > 3 {
                nonnegative_usize_parameter(args, 3, name)?
            } else {
                0
            };
            let min_samples = if args.len() > 4 {
                positive_window(args, 4, name)?
            } else {
                w
            };
            for i in 0..n_instr {
                let col = x.column(i).to_vec();
                let out = tail_econ::ts_arma_resi(&col, w, p, q, min_samples);
                write_panel_col(panel, i, &out);
            }
        }
        "ts_hill" | "ts_gpd_gamma" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let w = positive_window(args, 1, name)?;
            let tail_frac = finite_parameter(args, 2, name)?;
            let min_samples = if args.len() > 3 {
                positive_window(args, 3, name)?
            } else {
                w
            };
            for i in 0..n_instr {
                let col = x.column(i).to_vec();
                let out = if name == "ts_hill" {
                    tail_econ::ts_hill(&col, w, tail_frac, min_samples)
                } else {
                    tail_econ::ts_gpd_gamma(&col, w, tail_frac, min_samples)
                };
                write_panel_col(panel, i, &out);
            }
        }
        "ts_es" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let w = positive_window(args, 1, name)?;
            let alpha = finite_parameter(args, 2, name)?;
            let min_samples = if args.len() > 3 {
                positive_window(args, 3, name)?
            } else {
                w
            };
            for i in 0..n_instr {
                let col = x.column(i).to_vec();
                let out = tail_econ::ts_es(&col, w, alpha, min_samples);
                write_panel_col(panel, i, &out);
            }
        }
        "ts_mdd" | "ts_mdd_dur" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let w = positive_window(args, 1, name)?;
            let min_samples = if args.len() > 2 {
                positive_window(args, 2, name)?
            } else {
                w
            };
            for i in 0..n_instr {
                let col = x.column(i).to_vec();
                let out = if name == "ts_mdd" {
                    tail_econ::ts_mdd(&col, w, min_samples)
                } else {
                    tail_econ::ts_mdd_dur(&col, w, min_samples)
                };
                write_panel_col(panel, i, &out);
            }
        }
        "crowd_contrast" => {
            let n_buckets = if args.len() > 2 {
                Some(positive_window(args, 2, name)?)
            } else {
                None
            };
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
            let masked = mask_cs_args(&[p0.view(), p1.view()], ctx, valid_from)?;
            let x = masked_view(&masked, 0, name)?;
            let b = masked_view(&masked, 1, name)?;
            if ctx.has_participation() && ctx.min_participation_count() > 0 {
                let min_count = ctx.min_participation_count();
                for r in 0..n_rows {
                    let valid = (0..n_instr)
                        .filter(|&i| {
                            ctx.is_member(r, i)
                                && x.get((r, i)).copied().is_some_and(f64::is_finite)
                                && b.get((r, i)).copied().is_some_and(f64::is_finite)
                        })
                        .count();
                    if r >= valid_from && valid < min_count {
                        return Err(FactorError::ContractViolation {
                            detail: format!(
                                "participation floor: row {} has {valid} valid members, min {}",
                                ctx.row_offset + r,
                                min_count
                            ),
                        });
                    }
                }
            }
            for r in 0..n_rows {
                let x_row = x.row(r).to_vec();
                let b_row = b.row(r).to_vec();
                let out = microstructure::crowd_contrast_row(&x_row, &b_row, n_buckets);
                write_panel_row(panel, r, &out);
            }
            mask_nonmembers(panel, ctx);
        }
        "volume_clock_vpin" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
            let (price, volume) = (p0.view(), p1.view());
            let n_buckets = if args.len() > 2 {
                positive_window(args, 2, name)?
            } else {
                50
            };
            let window_buckets = if args.len() > 3 {
                positive_window(args, 3, name)?
            } else {
                n_buckets
            };
            let min_buckets = if args.len() > 4 {
                positive_window(args, 4, name)?
            } else {
                window_buckets
            };
            let bucket_size = if args.len() > 5 {
                Some(finite_parameter(args, 5, name)?)
            } else {
                None
            };
            for i in 0..n_instr {
                let cp = price.column(i).to_vec();
                let cv = volume.column(i).to_vec();
                let out = microstructure::volume_clock_vpin_series(
                    &cp,
                    &cv,
                    n_buckets,
                    window_buckets,
                    min_buckets,
                    bucket_size,
                );
                write_panel_col(panel, i, &out);
            }
        }
        "ekop_pin_mle" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let p1 = arg_panel(arg_panels, 1, name, n_rows, n_instr)?;
            let (buy, sell) = (p0.view(), p1.view());
            let window = positive_window(args, 2, name)?;
            let min_samples = if args.len() > 3 {
                positive_window(args, 3, name)?
            } else {
                window
            };
            let max_iter = if args.len() > 4 {
                positive_window(args, 4, name)?
            } else {
                60
            };
            let symmetric_eps = if args.len() > 5 {
                nonnegative_usize_parameter(args, 5, name)? != 0
            } else {
                false
            };
            for i in 0..n_instr {
                let cb = buy.column(i).to_vec();
                let cs = sell.column(i).to_vec();
                let out = microstructure::ekop_pin_mle_series(
                    &cb,
                    &cs,
                    window,
                    min_samples,
                    max_iter,
                    symmetric_eps,
                );
                write_panel_col(panel, i, &out);
            }
        }
        "resample_calendar" => {
            let p0 = arg_panel(arg_panels, 0, name, n_rows, n_instr)?;
            let x = p0.view();
            let freq_hash = integer_parameter(args, 1, name)?;
            let agg_hash = integer_parameter(args, 2, name)?;
            let lag_periods = if args.len() > 3 {
                nonnegative_usize_parameter(args, 3, name)?
            } else {
                0
            };
            let freq = decode_calendar_freq(freq_hash).ok_or_else(
                    || FactorError::ContractViolation {
                        detail: "operator 'resample_calendar' parameter 'freq' must be one of \"1W\", \"1M\", or \"1Q\"".to_string(),
                    },
                )?;
            let agg = decode_calendar_agg(agg_hash).ok_or_else(
                    || FactorError::ContractViolation {
                        detail: "operator 'resample_calendar' parameter 'agg' must be one of \"last\", \"first\", \"sum\", \"mean\", \"std\", \"max\", \"min\", or \"prod\"".to_string(),
                    },
                )?;
            let period_keys = calendar::calendar_period_keys(&ctx.rows, freq)
                .map_err(|detail| FactorError::ContractViolation { detail })?;
            for i in 0..n_instr {
                let col = x.column(i).to_vec();
                let out = calendar::resample_calendar_series(&col, &period_keys, agg, lag_periods);
                write_panel_col(panel, i, &out);
            }
        }

        _ => return Ok(false),
    }
    Ok(true)
}
