//! Cross-sectional, grouped, neutralization, peer-graph, and CS-regression panel operators.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy cross-sectional row loops"
)]

use std::borrow::Cow;
use std::sync::Arc;

use ndarray::Array2;

use crate::ast::Expr;
use crate::error::FactorError;
use crate::kernels::cs;
use crate::kernels::group as group_stats;
use crate::kernels::peer_graph;
use crate::kernels::regression_cs;
use crate::numerics::qr as ols_qr;

use super::factor_value::ensure_neighbor_visibility_owned;
use super::types::{
    EvalCtx, arg_view, mask_cs_args, mask_nonmembers, nonnegative_parameter,
    nonnegative_usize_parameter, positive_window, quantile_parameter, write_panel_row,
};

pub(super) fn try_eval_fast_cs_op(
    name: &str,
    args: &[Arc<Expr>],
    arg_panels: &[Arc<Array2<f64>>],
    ctx: &EvalCtx<'_>,
    valid_from: usize,
) -> Result<Option<Array2<f64>>, FactorError> {
    let n_rows = ctx.rows.len();
    let n_instr = ctx.instruments.len();
    let fast_result: Option<Array2<f64>> = match name {
        "cs_mean_abs_tscorr" | "cs_topk_corr_mean" | "cs_topk_corr_csad" => {
            let w = positive_window(args, 1, name)?;
            let (kind, min_samples) = match name {
                "cs_mean_abs_tscorr" => {
                    let mp = if args.len() > 2 {
                        positive_window(args, 2, name)?
                    } else {
                        2
                    };
                    (peer_graph::CorrGraphKind::MeanAbsCorr, mp)
                }
                "cs_topk_corr_mean" => {
                    let k = positive_window(args, 2, name)?;
                    let mp = if args.len() > 3 {
                        positive_window(args, 3, name)?
                    } else {
                        2
                    };
                    (peer_graph::CorrGraphKind::TopKMean { k }, mp)
                }
                _ => {
                    let k = positive_window(args, 2, name)?;
                    let mp = if args.len() > 3 {
                        positive_window(args, 3, name)?
                    } else {
                        2
                    };
                    (peer_graph::CorrGraphKind::TopKCsad { k }, mp)
                }
            };
            let ret_view = arg_view(arg_panels, 0, name)?;
            let active_mask = if ctx.has_participation() {
                let min_count = ctx.min_participation_count();
                let mut mask = vec![0u8; n_rows * n_instr];
                for (r, mask_row) in mask.chunks_exact_mut(n_instr).enumerate() {
                    let mut valid = 0usize;
                    for (c, m_slot) in mask_row.iter_mut().enumerate() {
                        if ctx.is_member(r, c) {
                            *m_slot = 1;
                            if ret_view.get((r, c)).copied().is_some_and(f64::is_finite) {
                                valid += 1;
                            }
                        }
                    }
                    if min_count > 0 && r >= valid_from && valid < min_count {
                        return Err(FactorError::ContractViolation {
                            detail: format!(
                                "participation floor: row {} has {valid} valid members, min {}",
                                ctx.row_offset + r,
                                min_count
                            ),
                        });
                    }
                }
                Some(mask)
            } else {
                None
            };
            Some(peer_graph::panel_corr_graph(
                ret_view,
                w,
                min_samples,
                kind,
                active_mask.as_deref(),
            ))
        }

        _ => None,
    };
    Ok(fast_result)
}

pub(super) fn try_eval_cs_op(
    name: &str,
    args: &[Arc<Expr>],
    arg_panels: &[Arc<Array2<f64>>],
    ctx: &EvalCtx<'_>,
    valid_from: usize,
    panel: &mut Array2<f64>,
) -> Result<bool, FactorError> {
    let n_rows = ctx.rows.len();
    let n_instr = ctx.instruments.len();
    match name {
        "group_zscore" | "group_pct" | "group_median" => {
            // CR-202 L2: grouped cross-sectional statistics. The key is an
            // ordinary Value operand, so participation masks it like any
            // other operand.
            let masked = mask_cs_args(
                &[arg_panels[0].view(), arg_panels[1].view()],
                ctx,
                valid_from,
            )?;
            let x = masked[0].view();
            let key = masked[1].view();
            if ctx.has_participation() && ctx.min_participation_count() > 0 {
                let min_count = ctx.min_participation_count();
                for r in 0..n_rows {
                    let valid = (0..n_instr)
                        .filter(|&i| {
                            ctx.is_member(r, i) && x[[r, i]].is_finite() && key[[r, i]].is_finite()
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
                let key_row = key.row(r).to_vec();
                let output = match name {
                    "group_zscore" => group_stats::group_zscore(&x_row, &key_row)?,
                    "group_pct" => group_stats::group_pct(&x_row, &key_row)?,
                    _ => group_stats::group_median(&x_row, &key_row)?,
                };
                for instrument in 0..n_instr {
                    panel[[r, instrument]] = output[instrument];
                }
            }
            mask_nonmembers(panel, ctx);
        }
        "cs_regresi" | "cs_regresi_min" | "cs_neutralize" => {
            let (min_obs, cov_start) = if name == "cs_regresi_min" {
                (Some(positive_window(args, 1, name)?), 2usize)
            } else {
                (None, 1usize)
            };
            let mut views = vec![arg_panels[0].view()];
            for p in &arg_panels[cov_start..] {
                views.push(p.view());
            }
            let masked = mask_cs_args(&views, ctx, valid_from)?;
            let response = masked[0].view();
            let predictors: Vec<_> = masked[1..].iter().map(|m| m.view()).collect();
            if ctx.has_participation() && ctx.min_participation_count() > 0 {
                let min_count = ctx.min_participation_count();
                for r in 0..n_rows {
                    let valid = (0..n_instr)
                        .filter(|&i| {
                            ctx.is_member(r, i)
                                && response[[r, i]].is_finite()
                                && predictors.iter().all(|p| p[[r, i]].is_finite())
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
                let response_row = response.row(r).to_vec();
                let predictor_rows: Vec<Vec<f64>> =
                    predictors.iter().map(|p| p.row(r).to_vec()).collect();
                let predictor_views: Vec<&[f64]> =
                    predictor_rows.iter().map(Vec::as_slice).collect();
                let output = if name == "cs_neutralize" {
                    cs::cs_neutralize_f64(&response_row, &predictor_views)
                } else {
                    cs::cs_regresi_f64(&response_row, &predictor_views, min_obs)
                };
                for instrument in 0..n_instr {
                    panel[[r, instrument]] = output[instrument];
                }
            }
            mask_nonmembers(panel, ctx);
        }
        "cs_regresi_w" | "cs_regresi2" | "cs_regresi3" | "cs_regresi4" => {
            // CR-202 L4: exact with-intercept residual. `_w` is the
            // univariate weighted form; the numbered forms carry k = the
            // suffix regressors and an optional trailing group key.
            let regressors = match name {
                "cs_regresi_w" => 1,
                "cs_regresi2" => 2,
                "cs_regresi3" => 3,
                _ => 4,
            };
            let weights = (name == "cs_regresi_w").then(|| arg_panels[2].view());
            let group = (name != "cs_regresi_w" && arg_panels.len() > regressors + 1)
                .then(|| arg_panels[regressors + 1].view());
            let mut views = vec![arg_panels[0].view()];
            views.extend((1..=regressors).map(|index| arg_panels[index].view()));
            if let Some(weights) = weights {
                views.push(weights);
            }
            if let Some(group) = group {
                views.push(group);
            }
            let masked = mask_cs_args(&views, ctx, valid_from)?;
            let response = masked[0].view();
            let predictors = (0..regressors)
                .map(|index| masked[1 + index].view())
                .collect::<Vec<_>>();
            let weight_panel = weights.map(|_| masked[1 + regressors].view());
            let group_offset = 1 + regressors + usize::from(weights.is_some());
            let group_panel = group.map(|_| masked[group_offset].view());
            if ctx.has_participation() && ctx.min_participation_count() > 0 {
                let min_count = ctx.min_participation_count();
                for r in 0..n_rows {
                    let valid = (0..n_instr)
                        .filter(|&i| {
                            ctx.is_member(r, i)
                                && response[[r, i]].is_finite()
                                && predictors
                                    .iter()
                                    .all(|predictor| predictor[[r, i]].is_finite())
                                && weight_panel.is_none_or(|weights| {
                                    weights[[r, i]].is_finite() && weights[[r, i]] > 0.0
                                })
                                && group_panel.is_none_or(|group| !group[[r, i]].is_nan())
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
                let response_row = response.row(r).to_vec();
                let predictor_rows = predictors
                    .iter()
                    .map(|predictor| predictor.row(r).to_vec())
                    .collect::<Vec<_>>();
                let predictor_views = predictor_rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
                let weight_row = weight_panel.map(|weights| weights.row(r).to_vec());
                let group_row = group_panel.map(|group| group.row(r).to_vec());
                let output = regression_cs::cs_residual(
                    &response_row,
                    &predictor_views,
                    weight_row.as_deref(),
                    group_row.as_deref(),
                )?;
                for instrument in 0..n_instr {
                    panel[[r, instrument]] = output[instrument];
                }
            }
            mask_nonmembers(panel, ctx);
        }
        "cs_regbeta3_1" | "cs_regbeta3_2" | "cs_regbeta3_3" => {
            // CR-202 L4: through-origin slope broadcast to group members.
            let coefficient = match name {
                "cs_regbeta3_1" => 0,
                "cs_regbeta3_2" => 1,
                _ => 2,
            };
            let group = (arg_panels.len() > 4).then(|| arg_panels[4].view());
            let mut views = vec![
                arg_panels[0].view(),
                arg_panels[1].view(),
                arg_panels[2].view(),
                arg_panels[3].view(),
            ];
            if let Some(group) = group {
                views.push(group);
            }
            let masked = mask_cs_args(&views, ctx, valid_from)?;
            let response = masked[0].view();
            let predictors = [masked[1].view(), masked[2].view(), masked[3].view()];
            let group_panel = group.map(|_| masked[4].view());
            if ctx.has_participation() && ctx.min_participation_count() > 0 {
                let min_count = ctx.min_participation_count();
                for r in 0..n_rows {
                    let valid = (0..n_instr)
                        .filter(|&i| {
                            ctx.is_member(r, i)
                                && response[[r, i]].is_finite()
                                && predictors
                                    .iter()
                                    .all(|predictor| predictor[[r, i]].is_finite())
                                && group_panel.is_none_or(|group| !group[[r, i]].is_nan())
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
                let response_row = response.row(r).to_vec();
                let predictor_rows = predictors
                    .iter()
                    .map(|predictor| predictor.row(r).to_vec())
                    .collect::<Vec<_>>();
                let predictor_views = predictor_rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
                let group_row = group_panel.map(|group| group.row(r).to_vec());
                let output = regression_cs::cs_through_origin_coefficient(
                    &response_row,
                    &predictor_views,
                    group_row.as_deref(),
                    coefficient,
                )?;
                for instrument in 0..n_instr {
                    panel[[r, instrument]] = output[instrument];
                }
            }
            mask_nonmembers(panel, ctx);
        }

        // --- cs family ---
        "cs_ols_slope" | "cs_ols_intercept" | "cs_ols_fitted" | "cs_ols_residual" => {
            let selected = match name {
                "cs_ols_slope" => cs::CsOlsOutput::Slope,
                "cs_ols_intercept" => cs::CsOlsOutput::Intercept,
                "cs_ols_fitted" => cs::CsOlsOutput::Fitted,
                _ => cs::CsOlsOutput::Residual,
            };
            for r in 0..n_rows {
                let y_row = arg_panels[0].row(r);
                let x_row = arg_panels[1].row(r);
                let mut y = y_row
                    .as_slice()
                    .map_or_else(|| Cow::Owned(y_row.to_vec()), Cow::Borrowed);
                let mut x = x_row
                    .as_slice()
                    .map_or_else(|| Cow::Owned(x_row.to_vec()), Cow::Borrowed);
                if ctx.has_participation() {
                    let min_count = ctx.min_participation_count();
                    let y = y.to_mut();
                    let x = x.to_mut();
                    for i in 0..ctx.instruments.len() {
                        if !ctx.is_member(r, i) {
                            y[i] = f64::NAN;
                            x[i] = f64::NAN;
                        }
                    }
                    // Unlike older CS branches, support is jointly finite pairs.
                    let valid = y
                        .iter()
                        .zip(x.iter())
                        .filter(|(y, x)| y.is_finite() && x.is_finite())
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
                for (i, value) in cs::cs_paired_ols(&y, &x, selected)?.into_iter().enumerate() {
                    panel[[r, i]] = value;
                }
            }
            mask_nonmembers(panel, ctx);
        }
        "cs_rank"
        | "cs_rank_pct"
        | "cs_rank_min_percentile"
        | "cs_rank_gauss"
        | "cs_count"
        | "cs_rank_desc"
        | "cs_rank_band"
        | "cs_top_k"
        | "cs_scale"
        | "cs_zscore"
        | "cs_winsor"
        | "cs_winsorize_q"
        | "cs_winsorize_mad"
        | "cs_winsorize_sigma"
        | "cs_demean"
        | "cs_mean"
        | "cs_sum"
        | "cs_max"
        | "cs_min"
        | "cs_median" => {
            // cr-064 (expr I-31): cross-sectional operators compute
            // over the day's member set only — non-members are NaN'd
            // before the kernel (they join no statistic) and stay NaN
            // after (NotInUniverse at output); the run-level floor is
            // per-row over VALID members, fail-closed.
            let mut x_owned = arg_panels[0].view().to_owned();
            if ctx.has_participation() {
                let min_count = ctx.min_participation_count();
                if let (Some(x_slice), Some(bits)) =
                    (x_owned.as_slice_mut(), ctx.participation_mask.as_deref())
                    && ctx.column_offset == 0
                    && n_instr == ctx.full_n_instr
                {
                    let base = ctx.row_offset * n_instr;
                    let mask_slice = &bits[base..base + n_rows * n_instr];
                    for (val, &m) in x_slice.iter_mut().zip(mask_slice.iter()) {
                        if m == 0 {
                            *val = f64::NAN;
                        }
                    }
                } else {
                    for r in 0..n_rows {
                        for i in 0..n_instr {
                            if !ctx.is_member(r, i) {
                                x_owned[[r, i]] = f64::NAN;
                            }
                        }
                    }
                }
                if min_count > 0 {
                    for r in 0..n_rows {
                        let valid = (0..n_instr)
                            .filter(|&i| ctx.is_member(r, i) && x_owned[[r, i]].is_finite())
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
            }
            let x = x_owned.view();
            *panel = match name {
                "cs_rank" => cs::panel_cs_rank(x),
                "cs_rank_pct" => cs::panel_cs_rank_pct(x),
                "cs_rank_min_percentile" => cs::panel_cs_rank_min_percentile(x),
                "cs_rank_gauss" => cs::panel_cs_rank_gauss(x),
                "cs_count" => cs::panel_cs_count(x),
                "cs_rank_desc" => cs::panel_cs_rank_desc(x),
                "cs_rank_band" => {
                    let lo = positive_window(args, 1, name)?;
                    let hi = positive_window(args, 2, name)?;
                    if lo > hi {
                        return Err(FactorError::ContractViolation {
                            detail: format!(
                                "operator 'cs_rank_band' requires 1 <= lo <= hi, got lo={lo}, hi={hi}"
                            ),
                        });
                    }
                    cs::panel_cs_rank_band(x, lo, hi)
                }
                "cs_top_k" => {
                    let k = positive_window(args, 1, name)?;
                    cs::panel_cs_top_k(x, k)
                }
                "cs_scale" => cs::panel_cs_scale(x),
                "cs_zscore" => cs::panel_cs_zscore(x),
                "cs_demean" => cs::panel_cs_demean(x),
                "cs_winsor" | "cs_winsorize_sigma" => {
                    let n_sigma = if arg_panels.len() > 1 {
                        nonnegative_parameter(args, 1, name)?
                    } else {
                        3.0
                    };
                    cs::panel_cs_winsor(x, n_sigma)
                }
                "cs_winsorize_mad" => {
                    let k = if arg_panels.len() > 1 {
                        nonnegative_parameter(args, 1, name)?
                    } else {
                        5.0
                    };
                    cs::panel_cs_winsorize_mad(x, k)
                }
                "cs_winsorize_q" => {
                    let lo = nonnegative_parameter(args, 1, name)?;
                    let hi = nonnegative_parameter(args, 2, name)?;
                    if !(0.0..=1.0).contains(&lo) || !(0.0..=1.0).contains(&hi) || lo >= hi {
                        return Err(FactorError::ContractViolation {
                            detail: format!(
                                "cs_winsorize_q bounds must satisfy 0 <= lo < hi <= 1 (got lo={lo}, hi={hi})"
                            ),
                        });
                    }
                    cs::panel_cs_winsorize_q(x, lo, hi)
                }
                "cs_mean" => cs::panel_cs_aggregate(x, cs::CsAgg::Mean),
                "cs_sum" => cs::panel_cs_aggregate(x, cs::CsAgg::Sum),
                "cs_max" => cs::panel_cs_aggregate(x, cs::CsAgg::Max),
                "cs_min" => cs::panel_cs_aggregate(x, cs::CsAgg::Min),
                _ => cs::panel_cs_aggregate(x, cs::CsAgg::Median),
            };
            // Scalar aggregates broadcast across participating members,
            // including members whose own input is missing. They must not
            // reintroduce values for non-members before an enclosing node
            // (for example ts_delay) consumes this intermediate.
            if matches!(
                name,
                "cs_mean" | "cs_sum" | "cs_max" | "cs_min" | "cs_median"
            ) {
                mask_nonmembers(panel, ctx);
            }
        }
        "cs_cap_neu" => {
            let masked = mask_cs_args(
                &[arg_panels[0].view(), arg_panels[1].view()],
                ctx,
                valid_from,
            )?;
            *panel = cs::panel_cs_cap_neu(masked[0].view(), masked[1].view());
            mask_nonmembers(panel, ctx);
        }
        "cs_quantile" => {
            let masked = mask_cs_args(&[arg_panels[0].view()], ctx, valid_from)?;
            let q = quantile_parameter(args, 1, name)?;
            *panel = cs::panel_cs_aggregate(masked[0].view(), cs::CsAgg::Quantile(q));
            mask_nonmembers(panel, ctx);
        }
        "cs_neighbor_agg" => {
            let masked = mask_cs_args(&[arg_panels[0].view()], ctx, valid_from)?;
            // V1 consumes the weights carried by NeighborView; an absent
            // weight has the frozen equal-weight value 1.0.
            let neighbor = ctx.neighbor.ok_or_else(|| FactorError::ContractViolation {
                detail: "cs_neighbor_agg requires ExprInput::Neighbor".to_string(),
            })?;
            ensure_neighbor_visibility_owned(neighbor)?;
            let mut weights = Vec::new();
            for i in 0..n_instr {
                if let Some((_, entries)) = neighbor
                    .entries
                    .iter()
                    .find(|(id, _)| *id == ctx.instruments[i])
                {
                    for e in entries {
                        if let Some(j) = ctx.instruments.iter().position(|id| *id == e.peer) {
                            weights.push((i, j, e.weight.unwrap_or(1.0)));
                        }
                    }
                }
            }
            *panel = cs::panel_cs_neighbor_agg_weights(masked[0].view(), &weights);
            mask_nonmembers(panel, ctx);
        }

        // --- v0.9.0 group_* / cs_* / ts_* / ewm / multi-OLS / poly-OLS ---
        "group_mean" | "group_sum" | "group_std" | "group_count" | "group_rank"
        | "group_rank_desc" | "group_demean" | "group_neutralize" => {
            let ddof = if name == "group_std" && args.len() > 2 {
                nonnegative_usize_parameter(args, 2, name)?
            } else {
                1
            };
            let masked = mask_cs_args(
                &[arg_panels[0].view(), arg_panels[1].view()],
                ctx,
                valid_from,
            )?;
            let x = masked[0].view();
            let key = masked[1].view();
            if ctx.has_participation() && ctx.min_participation_count() > 0 {
                let min_count = ctx.min_participation_count();
                for r in 0..n_rows {
                    let valid = (0..n_instr)
                        .filter(|&i| {
                            ctx.is_member(r, i)
                                && key[[r, i]].is_finite()
                                && (name == "group_count" || x[[r, i]].is_finite())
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
                let key_row = key.row(r).to_vec();
                let output = match name {
                    "group_mean" => group_stats::group_mean(&x_row, &key_row),
                    "group_sum" => group_stats::group_sum(&x_row, &key_row),
                    "group_std" => group_stats::group_std(&x_row, &key_row, ddof),
                    "group_count" => group_stats::group_count(&x_row, &key_row),
                    "group_rank" => group_stats::group_rank(&x_row, &key_row, false),
                    "group_rank_desc" => group_stats::group_rank(&x_row, &key_row, true),
                    _ => group_stats::group_demean(&x_row, &key_row),
                };
                for instrument in 0..n_instr {
                    panel[[r, instrument]] = output[instrument];
                }
            }
            mask_nonmembers(panel, ctx);
        }
        "cs_std" => {
            let ddof = if args.len() > 1 {
                nonnegative_usize_parameter(args, 1, name)?
            } else {
                1
            };
            let masked = mask_cs_args(&[arg_view(arg_panels, 0, name)?], ctx, valid_from)?;
            let x = arg_view(&masked, 0, name)?;
            *panel = cs::panel_cs_std(x, ddof);
            mask_nonmembers(panel, ctx);
        }
        "cs_wmean" => {
            let masked = mask_cs_args(
                &[
                    arg_view(arg_panels, 0, name)?,
                    arg_view(arg_panels, 1, name)?,
                ],
                ctx,
                valid_from,
            )?;
            let x = arg_view(&masked, 0, name)?;
            let w = arg_view(&masked, 1, name)?;
            if ctx.has_participation() && ctx.min_participation_count() > 0 {
                let min_count = ctx.min_participation_count();
                for r in 0..n_rows {
                    let valid = (0..n_instr)
                        .filter(|&i| {
                            ctx.is_member(r, i)
                                && x.get((r, i)).copied().is_some_and(f64::is_finite)
                                && w.get((r, i))
                                    .copied()
                                    .is_some_and(|wv| wv.is_finite() && wv > 0.0)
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
            *panel = cs::panel_cs_wmean(x, w);
            mask_nonmembers(panel, ctx);
        }
        "cs_qbucket" => {
            let k = positive_window(args, 1, name)?;
            let masked = mask_cs_args(&[arg_view(arg_panels, 0, name)?], ctx, valid_from)?;
            let x = arg_view(&masked, 0, name)?;
            *panel = cs::panel_cs_qbucket(x, k);
            mask_nonmembers(panel, ctx);
        }
        "cs_regbetas" => {
            let coef_idx = nonnegative_usize_parameter(args, 1, name)?;
            let min_obs = positive_window(args, 2, name)?;
            let add_intercept = nonnegative_usize_parameter(args, 3, name)? != 0;
            let mut views = vec![arg_view(arg_panels, 0, name)?];
            for p in arg_panels.get(4..).unwrap_or_default() {
                views.push(p.view());
            }
            let masked = mask_cs_args(&views, ctx, valid_from)?;
            let (resp_panel, pred_panels) =
                masked
                    .split_first()
                    .ok_or_else(|| FactorError::ContractViolation {
                        detail: "cs_regbetas missing response panel".to_string(),
                    })?;
            let response = resp_panel.view();
            let predictors: Vec<_> = pred_panels.iter().map(|p| p.view()).collect();
            if ctx.has_participation() && ctx.min_participation_count() > 0 {
                let min_count = ctx.min_participation_count();
                for r in 0..n_rows {
                    let valid = (0..n_instr)
                        .filter(|&i| {
                            ctx.is_member(r, i)
                                && response.get((r, i)).copied().is_some_and(f64::is_finite)
                                && predictors
                                    .iter()
                                    .all(|p| p.get((r, i)).copied().is_some_and(f64::is_finite))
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
                let y_row = response.row(r).to_vec();
                let x_rows: Vec<Vec<f64>> = predictors.iter().map(|p| p.row(r).to_vec()).collect();
                let x_views: Vec<&[f64]> = x_rows.iter().map(Vec::as_slice).collect();
                let out =
                    ols_qr::cs_regbetas_row(&y_row, &x_views, coef_idx, min_obs, add_intercept);
                write_panel_row(panel, r, &out);
            }
            mask_nonmembers(panel, ctx);
        }
        "cs_ind_cap_neu" => {
            let log_cap = if args.len() > 3 {
                nonnegative_usize_parameter(args, 3, name)? != 0
            } else {
                true
            };
            let min_obs = if args.len() > 4 {
                positive_window(args, 4, name)?
            } else {
                30
            };
            let masked = mask_cs_args(
                &[
                    arg_view(arg_panels, 0, name)?,
                    arg_view(arg_panels, 1, name)?,
                    arg_view(arg_panels, 2, name)?,
                ],
                ctx,
                valid_from,
            )?;
            let y = arg_view(&masked, 0, name)?;
            let cap = arg_view(&masked, 1, name)?;
            let ind = arg_view(&masked, 2, name)?;
            if ctx.has_participation() && ctx.min_participation_count() > 0 {
                let min_count = ctx.min_participation_count();
                for r in 0..n_rows {
                    let valid = (0..n_instr)
                        .filter(|&i| {
                            ctx.is_member(r, i)
                                && y.get((r, i)).copied().is_some_and(f64::is_finite)
                                && cap
                                    .get((r, i))
                                    .copied()
                                    .is_some_and(|cv| cv.is_finite() && (!log_cap || cv > 0.0))
                                && ind.get((r, i)).copied().is_some_and(f64::is_finite)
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
                let y_row = y.row(r).to_vec();
                let cap_row = cap.row(r).to_vec();
                let ind_row = ind.row(r).to_vec();
                let out = ols_qr::cs_ind_cap_neu_row(&y_row, &cap_row, &ind_row, log_cap, min_obs);
                write_panel_row(panel, r, &out);
            }
            mask_nonmembers(panel, ctx);
        }
        "cs_peer_wmean" => {
            let exclude_self = if args.len() > 3 {
                nonnegative_usize_parameter(args, 3, name)? != 0
            } else {
                true
            };
            let has_w = arg_panels.len() > 2;
            let mut views = vec![
                arg_view(arg_panels, 0, name)?,
                arg_view(arg_panels, 1, name)?,
            ];
            if has_w {
                views.push(arg_view(arg_panels, 2, name)?);
            }
            let masked = mask_cs_args(&views, ctx, valid_from)?;
            let val = arg_view(&masked, 0, name)?;
            let grp = arg_view(&masked, 1, name)?;
            let w_panel = has_w.then(|| masked.get(2).map(|p| p.view())).flatten();
            for r in 0..n_rows {
                let val_row = val.row(r).to_vec();
                let grp_row = grp.row(r).to_vec();
                let w_row = w_panel.map(|wp| wp.row(r).to_vec());
                let out = peer_graph::cs_peer_wmean_row(
                    &val_row,
                    &grp_row,
                    w_row.as_deref(),
                    exclude_self,
                );
                write_panel_row(panel, r, &out);
            }
            mask_nonmembers(panel, ctx);
        }

        _ => return Ok(false),
    }
    Ok(true)
}
