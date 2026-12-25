//! 3-ecological-slot model execution (`Feature`, `AlphaScore`, `DirectWeights`)
//! for [`super::execute::PipelineRunner`].

use std::collections::HashMap;
use std::time::Instant;

use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, TradingDate};
use alfars_strat::roles::validate_and_project_direct_weights;
use alfars_strat::{
    FeatureTransformKind, FitMode, ImputePolicy, LinearModelKind, OnlineExpertMethod,
    OnlineLossKind,
};
use chrono::NaiveDate;

use super::helpers::{
    format_trading_ymd, invalid_arg, lgbm_spec_to_options_params, naive_window_to_date_range,
    resolve_canonical_model_features, validate_online_expert_spec,
};
use super::types::{PipelineModelOutput, PipelineSignalOutput};
use crate::Sha256Hasher;
use crate::data::factor_record::FactorValueRecord;
use crate::error::LabError;
use crate::execution::t2_weights::format_ymd;
use crate::factors::postprocess::resolve_strat_mask;
use crate::modeling::research_opt::{OptDiagnostics, OptSummary, ResearchOptResult};
use crate::modeling::{
    OnlineExpertResearchOptions, ResearchLgbmOptions, ResearchLinearOptions,
    research_lgbm_with_options, research_linear, research_neural, research_online,
};
use crate::pipeline::neural_spec::parse_refit_cadence;
use crate::pipeline::spec::{ModelSpec, PipelineSpec};
use crate::session::AlfarsLab;

/// Resolve `(fit_window, inference_window)` into `DateRange` bounds for model execution.
pub(super) fn resolve_model_date_ranges(
    entries: &[(String, ModelSpec)],
    fit_window: Option<(NaiveDate, NaiveDate)>,
    inference_window: Option<(NaiveDate, NaiveDate)>,
    stage_label: &str,
) -> Result<(DateRange, DateRange), LabError> {
    let all_label_free = entries.iter().all(|(_, m)| match m {
        ModelSpec::Linear(ls) => ls.model == "equal_weight" || ls.weights.is_some(),
        ModelSpec::Lgbm(_) | ModelSpec::OnlineExpert(_) | ModelSpec::Neural(_) => false,
    });
    let eff_fit_win = match fit_window {
        Some(fw) => Some(fw),
        None if all_label_free => inference_window.map(|(inf_s, _)| {
            let prior = inf_s.pred_opt().unwrap_or(inf_s);
            (prior, prior)
        }),
        None => None,
    };
    let (Some(fw), Some(iw)) = (eff_fit_win, inference_window) else {
        return Err(invalid_arg(format!(
            "Pipeline with {stage_label} requires both fit_window= and inference_window="
        )));
    };
    let fit_dr = naive_window_to_date_range(fw, "fit_window")?;
    let inf_dr = naive_window_to_date_range(iw, "inference_window")?;
    Ok((fit_dr, inf_dr))
}

/// Execute one [`ModelSpec`] (`Linear`, `Lgbm`, `OnlineExpert`, or `Neural`) strictly causally
/// against currently available pipeline factors in `factors_lookup`.
#[allow(
    clippy::too_many_arguments,
    reason = "single model execution helper carries lab session, spec, factor registry, windows, and resource bounds"
)]
pub(super) fn run_single_model_spec(
    lab: &mut AlfarsLab,
    m_name: &str,
    m_spec: &ModelSpec,
    available_factors: &[(String, String)],
    factors_lookup: &HashMap<String, FactorValueRecord>,
    eff_mask: Option<&str>,
    fit_dr: DateRange,
    inf_dr: DateRange,
    eff_threads: Option<usize>,
    cap_usize: usize,
    context_prefix: &str,
) -> Result<PipelineModelOutput, LabError> {
    let feat_names = resolve_canonical_model_features(m_spec.features(), available_factors);
    let mut missing = Vec::new();
    let mut feat_recs: Vec<FactorValueRecord> = Vec::with_capacity(feat_names.len());
    for f in &feat_names {
        if let Some(rec) = factors_lookup.get(f) {
            feat_recs.push(rec.clone());
        } else {
            missing.push(f.clone());
        }
    }
    if !missing.is_empty() {
        return Err(invalid_arg(format!(
            "{context_prefix} {m_name:?} references unknown pipeline factor(s): {missing:?}"
        )));
    }
    let feat_refs: Vec<&FactorValueRecord> = feat_recs.iter().collect();
    let m_mask: Option<String> = m_spec
        .mask()
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| eff_mask.map(ToString::to_string));

    match m_spec {
        ModelSpec::Linear(ls) => {
            let parsed_model =
                LinearModelKind::parse(&ls.model).map_err(|e| invalid_arg(format!("{e}")))?;
            let parsed_fit_mode = FitMode::parse(&ls.fit_mode).map_err(LabError::from)?;
            let parsed_transform = FeatureTransformKind::parse(&ls.feature_transform)
                .map_err(|e| invalid_arg(format!("{e}")))?;
            let parsed_impute =
                ImputePolicy::parse(&ls.impute).map_err(|e| invalid_arg(format!("{e}")))?;
            let cadence = usize::try_from(ls.cadence_days).map_err(|_| {
                invalid_arg(format!(
                    "LinearSpec.cadence_days must be positive (got {})",
                    ls.cadence_days
                ))
            })?;
            let fixed_weights: Option<Vec<f64>> = match &ls.weights {
                Some(wmap) => {
                    let mut wv = Vec::with_capacity(feat_names.len());
                    for fnm in &feat_names {
                        let w = wmap.get(fnm).copied().ok_or_else(|| {
                            invalid_arg(format!("LinearSpec.weights missing feature {fnm:?}"))
                        })?;
                        wv.push(w);
                    }
                    Some(wv)
                }
                None => None,
            };
            let lin_opts = ResearchLinearOptions {
                model: parsed_model,
                label: ls.label.clone(),
                mask_expr: m_mask,
                fit_mode: parsed_fit_mode,
                rolling_window_days: ls
                    .rolling_window_days
                    .map(|v| usize::try_from(v).unwrap_or(0)),
                purge_gap: ls.purge_gap.map(|v| usize::try_from(v).unwrap_or(0)),
                alpha: ls.alpha,
                alphas: ls.alphas.clone(),
                l1_ratio: ls.l1_ratio,
                cv_folds: ls.cv_folds.max(2) as usize,
                positive: ls.positive,
                fit_intercept: ls.fit_intercept,
                l1_normalize: ls.l1_normalize,
                feature_transform: parsed_transform,
                impute: parsed_impute,
                post_zscore: ls.post_zscore,
                max_threads: eff_threads,
                feature_names: Some(feat_names),
                fixed_weights,
                min_feature_weight: ls.min_feature_weight,
                max_feature_weight: ls.max_feature_weight,
            };
            let res = research_linear(
                lab, &feat_refs, None, fit_dr, inf_dr, cadence, lin_opts, cap_usize,
            )?;
            Ok(PipelineModelOutput::Linear(Box::new(res)))
        }
        ModelSpec::Lgbm(lg) => {
            let parsed_fit_mode = FitMode::parse(&lg.fit_mode).map_err(LabError::from)?;
            let parsed_transform = FeatureTransformKind::parse(&lg.feature_transform)
                .map_err(|e| invalid_arg(format!("{e}")))?;
            let cadence = usize::try_from(lg.cadence_days).map_err(|_| {
                invalid_arg(format!(
                    "LgbmSpec.cadence_days must be positive (got {})",
                    lg.cadence_days
                ))
            })?;
            let n_est = usize::try_from(lg.n_estimators).map_err(|_| {
                invalid_arg(format!(
                    "LgbmSpec.n_estimators must be positive (got {})",
                    lg.n_estimators
                ))
            })?;
            let refit_cadence = parse_refit_cadence(lg.refit_cadence.as_deref())?;
            let (lgbm_params, monotone_constraints) = lgbm_spec_to_options_params(
                lg,
                &feat_names,
                &format!("{context_prefix}[{m_name:?}]"),
            )?;
            let lg_opts = ResearchLgbmOptions {
                label: lg.label.clone(),
                mask_expr: m_mask,
                fit_mode: parsed_fit_mode,
                rolling_window_days: lg
                    .rolling_window_days
                    .map(|v| usize::try_from(v).unwrap_or(0)),
                refit_cadence,
                purge_gap: lg.purge_gap.map(|v| usize::try_from(v).unwrap_or(0)),
                lgbm_params,
                feature_transform: parsed_transform,
                post_zscore: lg.post_zscore,
                include_model_text: lg.include_model_text,
                max_threads: eff_threads,
                feature_names: Some(feat_names),
                monotone_constraints,
                sample_weight_expr: lg.sample_weight_expr.clone(),
                eval_frac: lg.eval_frac,
                early_stopping_rounds: lg.early_stopping_rounds,
                train_stride: lg.train_stride,
                ndcg_truncation: lg.ndcg_truncation,
            };
            let res = research_lgbm_with_options(
                lab, &feat_refs, None, fit_dr, inf_dr, cadence, n_est, lg_opts, cap_usize,
            )?;
            Ok(PipelineModelOutput::Lgbm(Box::new(res)))
        }
        ModelSpec::OnlineExpert(oe) => {
            validate_online_expert_spec(oe)?;
            let parsed_method = OnlineExpertMethod::parse(&oe.method).map_err(LabError::Strat)?;
            let parsed_loss = OnlineLossKind::parse(&oe.loss).map_err(LabError::Strat)?;
            let parsed_transform = FeatureTransformKind::parse(&oe.feature_transform)
                .map_err(|e| invalid_arg(format!("{e}")))?;
            let pg_opt: Option<usize> = match oe.purge_gap {
                Some(pg) => Some(usize::try_from(pg).map_err(|_| {
                    invalid_arg(format!(
                        "OnlineExpertSpec.purge_gap must be >= 1 (got {pg})"
                    ))
                })?),
                None => None,
            };
            let oe_opts = OnlineExpertResearchOptions {
                method: parsed_method,
                eta: oe.eta,
                alpha_share: oe.alpha_share,
                discount: oe.discount,
                loss: parsed_loss,
                purge_gap: pg_opt,
                min_obs: oe.min_obs,
                label: oe.label.clone(),
                mask_expr: m_mask,
                feature_transform: parsed_transform,
                post_zscore: oe.post_zscore,
                max_threads: eff_threads,
                feature_names: Some(feat_names),
            };
            let res = research_online(
                lab,
                &feat_refs,
                None,
                fit_dr,
                Some(inf_dr),
                oe_opts,
                cap_usize,
            )?;
            Ok(PipelineModelOutput::OnlineExpert(Box::new(res)))
        }
        ModelSpec::Neural(ns) => {
            let (cadence, neural_opts) = ns.to_research_options(m_mask, eff_threads, feat_names)?;
            let res = research_neural(
                lab,
                &feat_refs,
                None,
                fit_dr,
                inf_dr,
                cadence,
                neural_opts,
                cap_usize,
            )?;
            Ok(PipelineModelOutput::Neural(Box::new(res)))
        }
    }
}

/// Slot 1 (`ModelOutputRole::Feature`): run every declared learned feature strictly causally
/// and register its lagged OOS `FactorValueRecord` into `factors_ordered` / `factors_lookup`
/// (rejecting duplicate names) so downstream models / blends consume them transparently.
#[allow(
    clippy::too_many_arguments,
    reason = "Slot 1 learned-feature execution updates ordered factor tables in place"
)]
pub(super) fn run_learned_features_slot(
    lab: &mut AlfarsLab,
    spec: &PipelineSpec,
    factors_ordered: &mut Vec<(String, FactorValueRecord)>,
    factors_lookup: &mut HashMap<String, FactorValueRecord>,
    available_factor_keys: &mut Vec<(String, String)>,
    eff_mask: Option<&str>,
    fit_window: Option<(NaiveDate, NaiveDate)>,
    inference_window: Option<(NaiveDate, NaiveDate)>,
    eff_threads: Option<usize>,
    cap_usize: usize,
) -> Result<(), LabError> {
    let Some(ref learned_entries) = spec.learned_features else {
        return Ok(());
    };
    if learned_entries.is_empty() {
        return Ok(());
    }
    let (fit_dr, inf_dr) = resolve_model_date_ranges(
        learned_entries,
        fit_window,
        inference_window,
        "learned_features",
    )?;
    for (lf_name, lf_spec) in learned_entries {
        if factors_lookup.contains_key(lf_name) {
            return Err(invalid_arg(format!(
                "Pipeline.learned_features name {lf_name:?} duplicates an existing factor"
            )));
        }
        let m_out = run_single_model_spec(
            lab,
            lf_name,
            lf_spec,
            available_factor_keys,
            factors_lookup,
            eff_mask,
            fit_dr,
            inf_dr,
            eff_threads,
            cap_usize,
            "Pipeline learned_features",
        )?;
        let rec = m_out.to_factor_record(Some(lf_name))?;
        if rec.lag_sessions() != 1 {
            return Err(LabError::Lookahead {
                detail: format!(
                    "learned feature {lf_name:?} must emit lag_sessions == 1, got {}",
                    rec.lag_sessions()
                ),
            });
        }
        factors_ordered.push((lf_name.clone(), rec.clone()));
        factors_lookup.insert(lf_name.clone(), rec);
        available_factor_keys.push((lf_name.clone(), format!("learned:{lf_name}")));
    }
    Ok(())
}

/// Slot 3 (`ModelOutputRole::DirectWeights`): project causal OOS model weights through
/// `validate_and_project_direct_weights` against the PIT tradability mask and wrap the
/// projected weights into a [`ResearchOptResult`] routed straight to `run_explicit_weights`.
#[allow(
    clippy::too_many_arguments,
    reason = "Slot 3 direct-weight projection binds session, signal output, guardrail, mask, and window"
)]
pub(super) fn project_direct_weights_slot(
    lab: &mut AlfarsLab,
    spec: &PipelineSpec,
    signal: &PipelineSignalOutput,
    signal_record: &FactorValueRecord,
    models_ordered: &[(String, PipelineModelOutput)],
    eff_mask: Option<&str>,
    inference_window: Option<(NaiveDate, NaiveDate)>,
    eff_bytes: u64,
    eff_threads: Option<usize>,
) -> Result<ResearchOptResult, LabError> {
    let t0 = Instant::now();
    let guardrail = spec.direct_weights_guardrail.clone().unwrap_or_default();
    guardrail.validate().map_err(LabError::Strat)?;

    let sig = signal.to_research_signal_input(lab, models_ordered)?;
    if sig.lag_sessions != 1 {
        return Err(LabError::Lookahead {
            detail: format!(
                "DirectWeights requires lag_sessions == 1, got {}",
                sig.lag_sessions
            ),
        });
    }
    let resolved_mask = if let Some(m_expr) = eff_mask {
        resolve_strat_mask(
            lab,
            signal_record,
            Some(m_expr),
            None,
            eff_bytes,
            eff_threads,
        )?
    } else {
        None
    };

    let n_dates_all = sig.dates.len();
    let n_assets = sig.instruments.len();
    if n_dates_all == 0 || n_assets == 0 {
        return Err(invalid_arg("DirectWeights signal panel is empty"));
    }

    let (start_idx, end_idx) =
        match inference_window {
            Some((s_nd, e_nd)) => {
                let dr = naive_window_to_date_range((s_nd, e_nd), "inference_window")?;
                let ws = TradingDate::from(dr.start());
                let we = TradingDate::from(dr.end());
                let i0 =
                    sig.dates.iter().position(|&d| d >= ws).ok_or_else(|| {
                        invalid_arg("DirectWeights inference_window has no dates")
                    })?;
                let i1 =
                    sig.dates.iter().rposition(|&d| d <= we).ok_or_else(|| {
                        invalid_arg("DirectWeights inference_window has no dates")
                    })?;
                if i0 > i1 {
                    return Err(invalid_arg("DirectWeights inference_window is empty"));
                }
                (i0, i1)
            }
            None => (0, n_dates_all - 1),
        };

    let out_dates = sig.dates[start_idx..=end_idx].to_vec();
    let n_out = out_dates.len();
    let cell_lo = start_idx * n_assets;
    let cell_hi = (end_idx + 1) * n_assets;
    let raw_slice = &sig.values[cell_lo..cell_hi];
    let valid_slice = &sig.valid_mask[cell_lo..cell_hi];
    let mask_slice = resolved_mask.as_deref().map(|m| &m[cell_lo..cell_hi]);

    let mut tradable_mask = Vec::with_capacity(n_out * n_assets);
    for idx in 0..(n_out * n_assets) {
        let m_ok = mask_slice.is_none_or(|m| m[idx]);
        let v_ok = valid_slice[idx] && raw_slice[idx].is_finite();
        tradable_mask.push(m_ok && v_ok);
    }

    let projected =
        validate_and_project_direct_weights(raw_slice, &tradable_mask, n_out, n_assets, &guardrail)
            .map_err(LabError::Strat)?;

    // Canonicalize symbol order identically to `run_research_opt`.
    let mut order: Vec<usize> = (0..n_assets).collect();
    order.sort_by(|&a, &b| sig.symbols[a].cmp(&sig.symbols[b]));
    let canon_insts: Vec<InstrumentId> = order.iter().map(|&i| sig.instruments[i]).collect();
    let canon_syms: Vec<String> = order.iter().map(|&i| sig.symbols[i].clone()).collect();
    let mut canon_vals = vec![0.0_f64; n_out * n_assets];
    for t in 0..n_out {
        let off = t * n_assets;
        for (new_j, &old_j) in order.iter().enumerate() {
            canon_vals[off + new_j] = projected[off + old_j];
        }
    }

    let mut diag = OptDiagnostics {
        dates: Vec::with_capacity(n_out),
        n_holdings: Vec::with_capacity(n_out),
        turnover_1way: Vec::with_capacity(n_out),
        turnover_2way: Vec::with_capacity(n_out),
        cash_weight: Vec::with_capacity(n_out),
        max_weight: Vec::with_capacity(n_out),
        min_pos_weight: Vec::with_capacity(n_out),
        max_group_weight: vec![0.0; n_out],
        solver_status: vec!["direct_weights".to_string(); n_out],
        max_constraint_residual: vec![0.0; n_out],
    };
    let mut prev_w = vec![0.0_f64; n_assets];
    let mut to1_sum = 0.0_f64;
    let mut max_to1 = 0.0_f64;
    let mut hold_sum = 0.0_f64;

    for (t, &td) in out_dates.iter().enumerate() {
        let row = &canon_vals[t * n_assets..(t + 1) * n_assets];
        let to2: f64 = row.iter().zip(&prev_w).map(|(a, b)| (a - b).abs()).sum();
        let to1 = 0.5 * to2;
        to1_sum += to1;
        max_to1 = max_to1.max(to1);
        let mut n_hold = 0usize;
        let mut max_w = 0.0_f64;
        let mut min_pos = f64::INFINITY;
        let mut sum_w = 0.0_f64;
        for &w in row {
            sum_w += w;
            if w.abs() > 1e-8 {
                n_hold += 1;
                max_w = max_w.max(w.abs());
                min_pos = min_pos.min(w.abs());
            }
        }
        hold_sum += n_hold as f64;
        let d_str = Date::try_from(td)
            .map(format_ymd)
            .unwrap_or_else(|_| format_trading_ymd(td));
        diag.dates.push(d_str);
        diag.n_holdings.push(n_hold);
        diag.turnover_1way.push(to1);
        diag.turnover_2way.push(to2);
        diag.cash_weight.push(if guardrail.long_only {
            (1.0 - sum_w).max(0.0)
        } else {
            0.0
        });
        diag.max_weight.push(max_w);
        diag.min_pos_weight
            .push(if n_hold > 0 { min_pos } else { f64::NAN });
        prev_w.copy_from_slice(row);
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let nf = (n_out as f64).max(1.0);
    let summary = OptSummary {
        avg_daily_turnover_1way: to1_sum / nf,
        avg_rebalance_turnover_1way: to1_sum / nf,
        max_daily_turnover_1way: max_to1,
        avg_holdings: hold_sum / nf,
        max_group_weight: 0.0,
        infeasible_days: 0,
        elapsed_ms,
        n_dates: n_out,
        n_instruments: n_assets,
    };

    let mut h = Sha256Hasher::new();
    h.update(b"alfars.direct-weights-result.v1\0");
    if let Ok(g_json) = serde_json::to_vec(&guardrail) {
        h.update((g_json.len() as u64).to_le_bytes());
        h.update(g_json);
    }
    for d in &out_dates {
        h.update(d.days().to_le_bytes());
    }
    for id in &canon_insts {
        h.update(id.as_u64().to_le_bytes());
    }
    for v in &canon_vals {
        h.update(v.to_bits().to_le_bytes());
    }

    Ok(ResearchOptResult {
        dates: out_dates,
        instruments: canon_insts,
        symbols: canon_syms,
        values: canon_vals,
        lag_sessions: 1,
        solver: "direct_weights".to_string(),
        mode: if guardrail.long_only {
            "long_only".to_string()
        } else {
            "signed".to_string()
        },
        fingerprint: h.finalize_hex(),
        diagnostics: diag,
        summary,
    })
}
