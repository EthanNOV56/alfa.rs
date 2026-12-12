//! Core `PipelineRunner::run` execution stage (`Universe -> Factor -> Model ->
//! Blend -> BookSpec Optimizer -> Backtest`) and signal/optimizer fingerprinting.

use std::collections::HashMap;
use std::time::Instant;

use alfars_book::heuristic::SignalAllocation;
use alfars_core::ids::InstrumentId;
use alfars_core::time::DateRange;
use alfars_executor::MatrixCostDecl;
use alfars_strat::{
    FeatureTransformKind, FitMode, ImputePolicy, LinearModelKind, MissingPolicy,
    OnlineExpertMethod, OnlineLossKind, PreviewMethod,
};

use super::helpers::{
    FunnelRow, SYNTHETIC_ZERO_ALPHA_KEY, align_external_factor_matrix, default_fee_for_schedule,
    effective_pipeline_factors, eval_lagged_factors_batch, eval_universe_mask_raw,
    format_trading_ymd, invalid_arg, lgbm_spec_to_options_params, naive_window_to_date_range,
    parse_execution, parse_explicit_sizing, parse_fee_schedule, parse_limit_rule,
    parse_lot_rounding, parse_slippage_model, parse_tier, register_pipeline_universes,
    resolve_canonical_model_features, validate_online_expert_spec,
};
use super::types::{
    PipelineModelOutput, PipelineRunOptions, PipelineRunOutcome, PipelineSignalOutput,
    funnel_row_from_report, now_rfc3339_utc, resolve_backtest_window_pure,
    resolve_blend_weights_vec, resolve_req_contract_multipliers_pure,
};
use crate::data::factor_record::FactorValueRecord;
use crate::error::LabError;
use crate::execution::t2_weights::{
    ExplicitMode, ExplicitRebalance, ExplicitSizing, ExplicitWeightsReport, ExplicitWeightsRequest,
    resolve_symbols, run_explicit_weights, run_signal_backtest,
};
use crate::factors::matrix::eval_raw_factor_matrix_many;
use crate::factors::postprocess::resolve_strat_mask;
use crate::governance::trial_ledger::{StrategyTrialRecord, TrialLedgerMode};
use crate::modeling::research_opt::{
    ResearchOptResult, run_closed_loop_opt_backtest, run_research_opt,
};
use crate::modeling::{
    OnlineExpertResearchOptions, ResearchLgbmOptions, ResearchLinearOptions, preview_strat_ext,
    research_lgbm_with_options, research_linear, research_online,
};
use crate::pipeline::spec::{ModelSpec, PipelineSpec, canonical_sha256_prefix16};
use crate::session::AlfarsLab;

/// Pure-Rust flagship pipeline orchestrator (`Universe -> Factor -> Model -> Blend -> Opt -> Backtest`,
/// close-of-day live inference, chronological pseudo-production replay, and physical table
/// truncation auditing — zero PyO3).
pub struct PipelineRunner;

impl PipelineRunner {
    /// Execute a declarative `PipelineSpec` end-to-end on `&mut AlfarsLab` without Python/PyO3.
    pub fn run(
        lab: &mut AlfarsLab,
        spec: &PipelineSpec,
        opts: &PipelineRunOptions,
    ) -> Result<PipelineRunOutcome, LabError> {
        let t0 = Instant::now();
        lab.ensure_open()?;

        // 1. Register pipeline universes if any.
        if !spec.universes.is_empty() {
            register_pipeline_universes(lab, &spec.universes)?;
        }

        // 2. Resolve effective mask.
        let eff_mask: Option<String> = spec
            .mask
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| opts.default_mask.clone().filter(|s| !s.is_empty()));

        // 3. Evaluate factors (reusing optional precomputed cache and aligning external factors).
        let eff_factors = effective_pipeline_factors(&spec.factors);
        let mut raw_factors: HashMap<String, FactorValueRecord> =
            HashMap::with_capacity(eff_factors.len());
        let mut missing_exprs: Vec<(String, String)> = Vec::new();
        let mut external_keys: Vec<String> = Vec::new();

        for (k, expr) in &eff_factors {
            if opts.external_factors.contains_key(k) {
                external_keys.push(k.clone());
            } else if let Some(ref cache) = opts.precomputed_factors
                && let Some(rec) = cache.get(&(eff_mask.clone(), expr.clone()))
            {
                raw_factors.insert(k.clone(), rec.clone());
            } else {
                missing_exprs.push((k.clone(), expr.clone()));
            }
        }

        if !missing_exprs.is_empty() {
            let evaluated = eval_lagged_factors_batch(
                lab,
                &missing_exprs,
                eff_mask.as_deref(),
                opts.max_threads,
            )?;
            raw_factors.extend(evaluated);
        }

        if !external_keys.is_empty() {
            let cutoff_iso = lab.epoch_snapshot().and_then(|(ts, _)| {
                let last_micros = ts.micros().saturating_sub(1);
                chrono::DateTime::from_timestamp_micros(last_micros as i64)
                    .map(|dt| dt.date_naive().format("%Y-%m-%d").to_string())
            });
            let (target_dates, target_codes): (Vec<String>, Vec<String>) =
                if let Some(first_rec) = raw_factors.values().next() {
                    let ds: Vec<String> = first_rec
                        .dates()
                        .iter()
                        .map(|d| format_trading_ymd(*d))
                        .collect();
                    let cs: Vec<String> = resolve_symbols(lab, first_rec.instruments())
                        .unwrap_or_else(|_| {
                            first_rec
                                .instruments()
                                .iter()
                                .map(|id| id.as_u64().to_string())
                                .collect()
                        });
                    (ds, cs)
                } else {
                    let cap = lab.budget_max_bytes().unwrap_or(8_589_934_592);
                    let eff_threads = opts.max_threads.or_else(|| lab.budget_max_threads());
                    let raw_axis = eval_raw_factor_matrix_many(
                        lab,
                        &[("__ext_axis".to_string(), "close".to_string())],
                        "long",
                        None,
                        None,
                        "CN",
                        cap,
                        eff_threads,
                    )?;
                    let ds: Vec<String> = raw_axis
                        .dates
                        .iter()
                        .map(|d| format_trading_ymd(*d))
                        .collect();
                    (ds, raw_axis.codes)
                };
            let mask_mat = match eff_mask.as_deref() {
                Some(m) if !m.is_empty() => Some(eval_universe_mask_raw(lab, m)?),
                _ => None,
            };
            for k in &external_keys {
                if let Some(entry) = opts.external_factors.get(k) {
                    let (rec, _) = align_external_factor_matrix(
                        lab,
                        entry,
                        k,
                        &target_dates,
                        &target_codes,
                        mask_mat.as_ref(),
                        cutoff_iso.as_deref(),
                    )?;
                    raw_factors.insert(k.clone(), rec);
                }
            }
        }

        // Preserve declared `spec.factors` insertion order.
        let mut factors_ordered: Vec<(String, FactorValueRecord)> =
            Vec::with_capacity(spec.factors.len());
        let mut factors_lookup: HashMap<String, FactorValueRecord> =
            HashMap::with_capacity(spec.factors.len());
        for (k, _) in &spec.factors {
            if let Some(rec) = raw_factors.get(k) {
                factors_ordered.push((k.clone(), rec.clone()));
                factors_lookup.insert(k.clone(), rec.clone());
            }
        }

        let eff_bytes = lab.budget_max_bytes().unwrap_or(4_294_967_296);
        let cap_usize = lab
            .budget_max_bytes()
            .map(|b| b as usize)
            .unwrap_or(4 << 30);
        let eff_threads = opts.max_threads.or_else(|| lab.budget_max_threads());

        // 4. Evaluate models (if declared).
        let mut models_ordered: Vec<(String, PipelineModelOutput)> = Vec::new();
        if let Some(ref model_entries) = spec.models
            && !model_entries.is_empty()
        {
            let all_label_free = model_entries.iter().all(|(_, m)| match m {
                ModelSpec::Linear(ls) => ls.model == "equal_weight" || ls.weights.is_some(),
                ModelSpec::Lgbm(_) | ModelSpec::OnlineExpert(_) => false,
            });
            let eff_fit_win = match opts.fit_window {
                Some(fw) => Some(fw),
                None if all_label_free => opts.inference_window.map(|(inf_s, _)| {
                    let prior = inf_s.pred_opt().unwrap_or(inf_s);
                    (prior, prior)
                }),
                None => None,
            };
            let (Some(fw), Some(iw)) = (eff_fit_win, opts.inference_window) else {
                return Err(invalid_arg(
                    "Pipeline with models requires both fit_window= and inference_window=",
                ));
            };
            let fit_dr = naive_window_to_date_range(fw, "fit_window")?;
            let inf_dr = naive_window_to_date_range(iw, "inference_window")?;

            for (m_name, m_spec) in model_entries {
                let feat_names = resolve_canonical_model_features(m_spec.features(), &spec.factors);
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
                        "model {m_name:?} references unknown pipeline factor(s): {missing:?}"
                    )));
                }
                let feat_refs: Vec<&FactorValueRecord> = feat_recs.iter().collect();
                let m_mask: Option<String> = m_spec
                    .mask()
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .or_else(|| eff_mask.clone());

                let out = match m_spec {
                    ModelSpec::Linear(ls) => {
                        let parsed_model = LinearModelKind::parse(&ls.model)
                            .map_err(|e| invalid_arg(format!("{e}")))?;
                        let parsed_fit_mode =
                            FitMode::parse(&ls.fit_mode).map_err(LabError::Strat)?;
                        let parsed_transform = FeatureTransformKind::parse(&ls.feature_transform)
                            .map_err(|e| invalid_arg(format!("{e}")))?;
                        let parsed_impute = ImputePolicy::parse(&ls.impute)
                            .map_err(|e| invalid_arg(format!("{e}")))?;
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
                                        invalid_arg(format!(
                                            "LinearSpec.weights missing feature {fnm:?}"
                                        ))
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
                        PipelineModelOutput::Linear(Box::new(res))
                    }
                    ModelSpec::Lgbm(lg) => {
                        let parsed_fit_mode =
                            FitMode::parse(&lg.fit_mode).map_err(LabError::Strat)?;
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
                        let (lgbm_params, monotone_constraints) = lgbm_spec_to_options_params(
                            lg,
                            &feat_names,
                            &format!("Pipeline models[{m_name:?}]"),
                        )?;
                        let lg_opts = ResearchLgbmOptions {
                            label: lg.label.clone(),
                            mask_expr: m_mask,
                            fit_mode: parsed_fit_mode,
                            rolling_window_days: lg
                                .rolling_window_days
                                .map(|v| usize::try_from(v).unwrap_or(0)),
                            purge_gap: lg.purge_gap.map(|v| usize::try_from(v).unwrap_or(0)),
                            lgbm_params,
                            feature_transform: parsed_transform,
                            post_zscore: lg.post_zscore,
                            include_model_text: lg.include_model_text,
                            max_threads: eff_threads,
                            feature_names: Some(feat_names),
                            monotone_constraints,
                        };
                        let res = research_lgbm_with_options(
                            lab, &feat_refs, None, fit_dr, inf_dr, cadence, n_est, lg_opts,
                            cap_usize,
                        )?;
                        PipelineModelOutput::Lgbm(Box::new(res))
                    }
                    ModelSpec::OnlineExpert(oe) => {
                        validate_online_expert_spec(oe)?;
                        let parsed_method =
                            OnlineExpertMethod::parse(&oe.method).map_err(LabError::Strat)?;
                        let parsed_loss =
                            OnlineLossKind::parse(&oe.loss).map_err(LabError::Strat)?;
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
                        PipelineModelOutput::OnlineExpert(Box::new(res))
                    }
                };
                models_ordered.push((m_name.clone(), out));
            }
        }

        // 5. Blend / signal stage.
        let signal: PipelineSignalOutput = if !models_ordered.is_empty() {
            if models_ordered.len() == 1 {
                let (m_name, m_out) = models_ordered
                    .first()
                    .ok_or_else(|| LabError::Internal("empty models list".into()))?;
                match m_out {
                    PipelineModelOutput::Linear(_) | PipelineModelOutput::Lgbm(_) => {
                        PipelineSignalOutput::SingleModel(0)
                    }
                    PipelineModelOutput::OnlineExpert(r) => {
                        PipelineSignalOutput::Factor(Box::new(r.to_factor_record(Some(m_name))?))
                    }
                }
            } else {
                let mut m_keys: Vec<String> = Vec::with_capacity(models_ordered.len());
                let mut m_recs: Vec<FactorValueRecord> = Vec::with_capacity(models_ordered.len());
                for (mk, mv) in &models_ordered {
                    m_keys.push(mk.clone());
                    m_recs.push(mv.to_factor_record(Some(mk))?);
                }
                let m_refs: Vec<&FactorValueRecord> = m_recs.iter().collect();
                let (method, weights, b_mask, policy) = if let Some(ref b) = spec.blend {
                    let pm =
                        PreviewMethod::parse(&b.method).map_err(|e| invalid_arg(format!("{e}")))?;
                    let mp = MissingPolicy::parse(&b.missing_policy)
                        .map_err(|e| invalid_arg(format!("{e}")))?;
                    let ws = resolve_blend_weights_vec(b, &m_keys)?;
                    let bm = b
                        .mask
                        .clone()
                        .filter(|s| !s.is_empty())
                        .or_else(|| eff_mask.clone());
                    (pm, ws, bm, mp)
                } else {
                    (
                        PreviewMethod::ZScoreAverage,
                        None,
                        eff_mask.clone(),
                        MissingPolicy::Renormalize,
                    )
                };
                let resolved_mask = if let Some(first_ref) = m_refs.first()
                    && b_mask.is_some()
                {
                    resolve_strat_mask(
                        lab,
                        first_ref,
                        b_mask.as_deref(),
                        None,
                        cap_usize as u64,
                        eff_threads,
                    )?
                } else {
                    None
                };
                let preview = preview_strat_ext(
                    lab,
                    &m_refs,
                    method,
                    weights.as_deref(),
                    resolved_mask.as_deref(),
                    policy,
                    cap_usize,
                )?;
                PipelineSignalOutput::Preview(Box::new(preview))
            }
        } else if factors_ordered.is_empty() {
            let synth_key = eff_factors
                .first()
                .map(|(k, _)| k.as_str())
                .unwrap_or(SYNTHETIC_ZERO_ALPHA_KEY);
            let rec = raw_factors.get(synth_key).cloned().ok_or_else(|| {
                LabError::Internal("missing synthesized zero-alpha factor".into())
            })?;
            PipelineSignalOutput::Factor(Box::new(rec))
        } else if factors_ordered.len() == 1 {
            let (_, rec) = factors_ordered
                .first()
                .ok_or_else(|| LabError::Internal("empty factors list".into()))?;
            PipelineSignalOutput::Factor(Box::new(rec.clone()))
        } else {
            let f_keys: Vec<String> = factors_ordered.iter().map(|(k, _)| k.clone()).collect();
            let f_refs: Vec<&FactorValueRecord> = factors_ordered.iter().map(|(_, r)| r).collect();
            let (method, weights, b_mask, policy) = if let Some(ref b) = spec.blend {
                let pm =
                    PreviewMethod::parse(&b.method).map_err(|e| invalid_arg(format!("{e}")))?;
                let mp = MissingPolicy::parse(&b.missing_policy)
                    .map_err(|e| invalid_arg(format!("{e}")))?;
                let ws = resolve_blend_weights_vec(b, &f_keys)?;
                let bm = b
                    .mask
                    .clone()
                    .filter(|s| !s.is_empty())
                    .or_else(|| eff_mask.clone());
                (pm, ws, bm, mp)
            } else {
                (
                    PreviewMethod::RankAverage,
                    None,
                    eff_mask.clone(),
                    MissingPolicy::Renormalize,
                )
            };
            let resolved_mask = if let Some(first_ref) = f_refs.first()
                && b_mask.is_some()
            {
                resolve_strat_mask(
                    lab,
                    first_ref,
                    b_mask.as_deref(),
                    None,
                    cap_usize as u64,
                    eff_threads,
                )?
            } else {
                None
            };
            let preview = preview_strat_ext(
                lab,
                &f_refs,
                method,
                weights.as_deref(),
                resolved_mask.as_deref(),
                policy,
                cap_usize,
            )?;
            PipelineSignalOutput::Preview(Box::new(preview))
        };

        let signal_record = signal.to_factor_record(&models_ordered, None)?;

        let inf_dr: Option<DateRange> = match opts.inference_window {
            Some(iw) => Some(naive_window_to_date_range(iw, "inference_window")?),
            None => None,
        };

        // 6. Optimizer stage (standalone decoupled optimization unless closed-loop backtest).
        let opt_res: Option<ResearchOptResult> = if let Some(ref book_cfg) = opts.optimizer
            && !(opts.run_backtest && opts.closed_loop_backtest && spec.execution.is_some())
        {
            let eff_book = if !book_cfg.has_mask() && eff_mask.is_some() {
                book_cfg.with_mask_expr(eff_mask.clone())
            } else {
                book_cfg.clone()
            };
            let sig_input = signal.to_research_signal_input(lab, &models_ordered)?;
            let cutoff = lab.epoch_snapshot().map(|(ts, _)| ts).ok_or_else(|| {
                invalid_arg("Pipeline optimizer requires cutoff (call lab.set_cutoff(...))")
            })?;
            Some(run_research_opt(
                lab,
                &sig_input,
                &eff_book.spec,
                &eff_book.extras,
                inf_dr,
                None,
                None,
                cutoff,
                eff_bytes,
                eff_threads,
            )?)
        } else {
            None
        };

        // 7. Backtest stage.
        let mut funnel: Vec<FunnelRow> = Vec::new();
        let bt_res: Option<ExplicitWeightsReport> = if opts.run_backtest
            && let Some(ref exec_spec) = spec.execution
        {
            let research_cutoff = lab.epoch_snapshot().map(|(ts, _)| ts).ok_or_else(|| {
                invalid_arg("Pipeline backtest requires cutoff (call lab.set_cutoff(...))")
            })?;
            let tier_val = parse_tier(&exec_spec.tier)?;
            let exec_val = parse_execution(&exec_spec.execution)?;
            let fee_schedule_val = parse_fee_schedule(exec_spec.fee_schedule.as_deref())?;
            let limit_rule_val = parse_limit_rule(&exec_spec.limit_rule)?;
            let lot_rounding_val = parse_lot_rounding(&exec_spec.lot_rounding)?;
            let slippage_val = parse_slippage_model(
                &exec_spec.slippage_model,
                exec_spec.impact_bps,
                exec_spec.adv_floor,
            )?;
            let eff_lot_size = exec_spec.lot_size.filter(|&v| v > 0).map(|v| v as usize);
            let default_fee = default_fee_for_schedule(exec_spec.fee_schedule.as_deref());
            let bf = exec_spec
                .buy_fee
                .unwrap_or_else(|| exec_spec.fee.unwrap_or(default_fee));
            let sf = exec_spec
                .sell_fee
                .unwrap_or_else(|| exec_spec.fee.unwrap_or(default_fee));
            let bs = exec_spec
                .buy_slippage
                .unwrap_or_else(|| exec_spec.slippage.unwrap_or(0.0));
            let ss = exec_spec
                .sell_slippage
                .unwrap_or_else(|| exec_spec.slippage.unwrap_or(0.0));
            if !exec_spec.min_commission.is_finite() || exec_spec.min_commission < 0.0 {
                return Err(invalid_arg(format!(
                    "min_commission must be finite >= 0.0 (got {})",
                    exec_spec.min_commission
                )));
            }

            let report = if opts.closed_loop_backtest
                && let Some(ref book_cfg) = opts.optimizer
            {
                let eff_book = if !book_cfg.has_mask() && eff_mask.is_some() {
                    book_cfg.with_mask_expr(eff_mask.clone())
                } else {
                    book_cfg.clone()
                };
                let sig_input = signal.to_research_signal_input(lab, &models_ordered)?;
                let contract_multipliers = resolve_req_contract_multipliers_pure(
                    lab,
                    &exec_spec.contract_multiplier,
                    &sig_input.dates,
                    &sig_input.symbols,
                    research_cutoff,
                    eff_bytes,
                    eff_threads,
                )?;
                let base_req = ExplicitWeightsRequest {
                    dates: Vec::new(),
                    instruments: Vec::new(),
                    symbols: Vec::new(),
                    weights: Vec::new(),
                    research_cutoff,
                    booksize: exec_spec.booksize,
                    cost: MatrixCostDecl {
                        buy_fee: bf,
                        sell_fee: sf,
                        buy_slippage: bs,
                        sell_slippage: ss,
                    },
                    fee_schedule: fee_schedule_val,
                    max_task_allocation_bytes: eff_bytes,
                    max_threads: eff_threads,
                    cache_dir: None,
                    ignore_tradability: !exec_spec.tradable,
                    tier: tier_val,
                    mode: ExplicitMode::LongOnly,
                    execution: exec_val,
                    rebalance: ExplicitRebalance::Daily,
                    allow_cash: true,
                    outside_participation: None,
                    sizing: ExplicitSizing::Nav,
                    limit_rule: limit_rule_val,
                    lot_size: eff_lot_size,
                    lot_rounding: lot_rounding_val,
                    extra_lag_sessions: exec_spec.extra_lag_sessions,
                    slippage_model: slippage_val,
                    adv_field: exec_spec.adv_field.clone(),
                    pre_lagged: true,
                    skip_rebalance: None,
                    contract_multipliers,
                    min_commission: exec_spec.min_commission,
                    buy_commission_rate: Some(bf),
                    sell_commission_rate: Some(sf),
                };
                let cl = run_closed_loop_opt_backtest(
                    lab,
                    &sig_input,
                    &eff_book.spec,
                    &eff_book.extras,
                    inf_dr,
                    base_req,
                    exec_spec.min_trade_delta,
                )?;
                cl.report
            } else if let Some(ref opt) = opt_res {
                if opt.lag_sessions != 1 {
                    return Err(LabError::Lookahead {
                        detail: format!(
                            "backtest(OptResult) requires lag_sessions == 1, got {}",
                            opt.lag_sessions
                        ),
                    });
                }
                let is_long_only = opt.mode == "long_only";
                let eff_sizing_str = exec_spec.sizing.as_deref().unwrap_or(
                    if is_long_only
                        || eff_lot_size.is_some()
                        || exec_spec.slippage_model != "flat"
                        || exec_spec.min_commission > 0.0
                    {
                        "nav"
                    } else {
                        "booksize"
                    },
                );
                let sizing_val = parse_explicit_sizing(eff_sizing_str)?;
                let eff_allow_cash = if is_long_only {
                    true
                } else {
                    exec_spec.allow_cash
                };
                let eff_mode = if is_long_only {
                    ExplicitMode::LongOnly
                } else {
                    ExplicitMode::Signed
                };
                let skip_vec: Vec<bool> = opt
                    .diagnostics
                    .solver_status
                    .iter()
                    .map(|status| status == "hold_off_cadence" || status == "no_eligible")
                    .collect();
                let mut skip_rebalance =
                    if skip_vec.len() == opt.dates.len() && skip_vec.iter().any(|&b| b) {
                        Some(skip_vec)
                    } else {
                        None
                    };

                // Align columns by InstrumentId order (matching `run_explicit_weights_dict`).
                let n_dates = opt.dates.len();
                let n_codes = opt.symbols.len();
                let mut order: Vec<usize> = (0..n_codes).collect();
                order.sort_by_key(|&idx| opt.instruments.get(idx).copied());
                let identity_order = order.iter().enumerate().all(|(i, &idx)| i == idx);
                let instruments: Vec<InstrumentId> = order
                    .iter()
                    .filter_map(|&idx| opt.instruments.get(idx).copied())
                    .collect();
                let symbols: Vec<String> = order
                    .iter()
                    .filter_map(|&idx| opt.symbols.get(idx).cloned())
                    .collect();
                let mut weights = if identity_order {
                    opt.values.clone()
                } else {
                    let mut out = Vec::with_capacity(n_dates * n_codes);
                    for t in 0..n_dates {
                        let off = t * n_codes;
                        for &idx in &order {
                            out.push(opt.values.get(off + idx).copied().unwrap_or(f64::NAN));
                        }
                    }
                    out
                };
                let mut dates = opt.dates.clone();
                if let Some((i0, i1)) =
                    resolve_backtest_window_pure(&dates, opts.inference_window, research_cutoff)?
                {
                    dates = dates.get(i0..=i1).unwrap_or_default().to_vec();
                    let cell_range = i0 * n_codes..(i1 + 1) * n_codes;
                    weights = weights.get(cell_range).unwrap_or_default().to_vec();
                    skip_rebalance =
                        skip_rebalance.map(|v| v.get(i0..=i1).unwrap_or_default().to_vec());
                }
                let contract_multipliers = resolve_req_contract_multipliers_pure(
                    lab,
                    &exec_spec.contract_multiplier,
                    &dates,
                    &symbols,
                    research_cutoff,
                    eff_bytes,
                    eff_threads,
                )?;
                let req = ExplicitWeightsRequest {
                    dates,
                    instruments,
                    symbols,
                    weights,
                    research_cutoff,
                    booksize: exec_spec.booksize,
                    cost: MatrixCostDecl {
                        buy_fee: bf,
                        sell_fee: sf,
                        buy_slippage: bs,
                        sell_slippage: ss,
                    },
                    fee_schedule: fee_schedule_val,
                    max_task_allocation_bytes: eff_bytes,
                    max_threads: eff_threads,
                    cache_dir: None,
                    ignore_tradability: !exec_spec.tradable,
                    tier: tier_val,
                    mode: eff_mode,
                    execution: exec_val,
                    rebalance: ExplicitRebalance::Daily,
                    allow_cash: eff_allow_cash,
                    outside_participation: None,
                    sizing: sizing_val,
                    limit_rule: limit_rule_val,
                    lot_size: eff_lot_size,
                    lot_rounding: lot_rounding_val,
                    extra_lag_sessions: exec_spec.extra_lag_sessions,
                    slippage_model: slippage_val,
                    adv_field: exec_spec.adv_field.clone(),
                    pre_lagged: true,
                    skip_rebalance,
                    contract_multipliers,
                    min_commission: exec_spec.min_commission,
                    buy_commission_rate: Some(bf),
                    sell_commission_rate: Some(sf),
                };
                run_explicit_weights(lab, &req)?
            } else {
                let sig = signal.to_research_signal_input(lab, &models_ordered)?;
                if sig.lag_sessions != 1 {
                    return Err(LabError::Lookahead {
                        detail: format!(
                            "signal backtest requires lag_sessions == 1, got {}",
                            sig.lag_sessions
                        ),
                    });
                }
                let n_assets = sig.instruments.len();
                let (dates, values, valid_mask, outside_participation) = if let Some((i0, i1)) =
                    resolve_backtest_window_pure(
                        &sig.dates,
                        opts.inference_window,
                        research_cutoff,
                    )? {
                    let sub_dates = sig.dates.get(i0..=i1).unwrap_or_default().to_vec();
                    let cell_range = i0 * n_assets..(i1 + 1) * n_assets;
                    let sub_vals = sig
                        .values
                        .get(cell_range.clone())
                        .unwrap_or_default()
                        .to_vec();
                    let sub_mask = sig
                        .valid_mask
                        .get(cell_range.clone())
                        .unwrap_or_default()
                        .to_vec();
                    let sub_out = sig
                        .outside_participation
                        .map(|v| v.get(cell_range).unwrap_or_default().to_vec());
                    (sub_dates, sub_vals, sub_mask, sub_out)
                } else {
                    (
                        sig.dates,
                        sig.values,
                        sig.valid_mask,
                        sig.outside_participation,
                    )
                };
                let eff_sizing_str = exec_spec.sizing.as_deref().unwrap_or(
                    if eff_lot_size.is_some()
                        || exec_spec.slippage_model != "flat"
                        || exec_spec.min_commission > 0.0
                    {
                        "nav"
                    } else {
                        "booksize"
                    },
                );
                let sizing_val = parse_explicit_sizing(eff_sizing_str)?;
                let contract_multipliers = resolve_req_contract_multipliers_pure(
                    lab,
                    &exec_spec.contract_multiplier,
                    &dates,
                    &sig.symbols,
                    research_cutoff,
                    eff_bytes,
                    eff_threads,
                )?;
                let alloc = SignalAllocation {
                    top_k: None,
                    top_hold: None,
                    rebalance_every: 1,
                    warmup: 1,
                    min_score: None,
                    fallback: None,
                };
                let base_req = ExplicitWeightsRequest {
                    dates: Vec::new(),
                    instruments: Vec::new(),
                    symbols: Vec::new(),
                    weights: Vec::new(),
                    research_cutoff,
                    booksize: exec_spec.booksize,
                    cost: MatrixCostDecl {
                        buy_fee: bf,
                        sell_fee: sf,
                        buy_slippage: bs,
                        sell_slippage: ss,
                    },
                    fee_schedule: fee_schedule_val,
                    max_task_allocation_bytes: eff_bytes,
                    max_threads: eff_threads,
                    cache_dir: None,
                    ignore_tradability: !exec_spec.tradable,
                    tier: tier_val,
                    mode: ExplicitMode::Signed,
                    execution: exec_val,
                    rebalance: ExplicitRebalance::Daily,
                    allow_cash: exec_spec.allow_cash,
                    outside_participation,
                    sizing: sizing_val,
                    limit_rule: limit_rule_val,
                    lot_size: eff_lot_size,
                    lot_rounding: lot_rounding_val,
                    extra_lag_sessions: exec_spec.extra_lag_sessions,
                    slippage_model: slippage_val,
                    adv_field: exec_spec.adv_field.clone(),
                    pre_lagged: false,
                    skip_rebalance: None,
                    contract_multipliers,
                    min_commission: exec_spec.min_commission,
                    buy_commission_rate: Some(bf),
                    sell_commission_rate: Some(sf),
                };
                run_signal_backtest(
                    lab,
                    dates,
                    sig.instruments,
                    sig.symbols,
                    &values,
                    &valid_mask,
                    &alloc,
                    base_req,
                )?
            };

            let stage_name = if opt_res.is_some() || opts.closed_loop_backtest {
                "opt_backtest".to_string()
            } else {
                "backtest".to_string()
            };
            funnel.push(funnel_row_from_report(stage_name, &report));

            if opts.record_trial_ledger && lab.trial_ledger_mode() == TrialLedgerMode::Record {
                let pipe_fp = opts
                    .fingerprint_override
                    .clone()
                    .unwrap_or_else(|| spec.fingerprint());
                let exec_fp = exec_spec.fingerprint();
                let strat_name = opts
                    .strategy_name_override
                    .clone()
                    .or_else(|| spec.name.clone())
                    .unwrap_or_else(|| format!("pipeline_{pipe_fp}"));
                let dates_vec: Vec<String> = report
                    .dates
                    .iter()
                    .map(|d| format_trading_ymd(*d))
                    .collect();
                let rets_vec = report.returns.clone();
                if !dates_vec.is_empty() && dates_vec.len() == rets_vec.len() {
                    let scope_win = opts
                        .inference_window
                        .map(|(s, e)| {
                            (
                                s.format("%Y-%m-%d").to_string(),
                                e.format("%Y-%m-%d").to_string(),
                            )
                        })
                        .unwrap_or_else(|| {
                            let first = dates_vec.first().cloned().unwrap_or_default();
                            let last = dates_vec.last().cloned().unwrap_or_default();
                            (first, last)
                        });
                    let n_obs = rets_vec.iter().filter(|v| v.is_finite()).count();
                    let (skewness, excess_kurtosis) = if n_obs < 4 {
                        (0.0, 0.0)
                    } else {
                        let (sk, kt) = alfars_diag::return_moments(&rets_vec);
                        (
                            if sk.is_finite() { sk } else { 0.0 },
                            if kt.is_finite() { kt } else { 0.0 },
                        )
                    };
                    let record = StrategyTrialRecord {
                        dataset_fingerprint: "default".to_string(),
                        eval_window: scope_win,
                        pipeline_fingerprint: pipe_fp,
                        exec_fingerprint: exec_fp,
                        strategy_name: strat_name,
                        sharpe_ann: report.summary.sharpe,
                        skewness,
                        excess_kurtosis,
                        n_obs,
                        daily_dates: dates_vec,
                        daily_returns: rets_vec,
                        recorded_at: now_rfc3339_utc(),
                    };
                    let _ = lab.record_strategy_trial(record)?;
                }
            }

            Some(report)
        } else {
            None
        };

        let fingerprint = opts
            .fingerprint_override
            .clone()
            .unwrap_or_else(|| spec.fingerprint());
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(PipelineRunOutcome {
            factors: factors_ordered,
            models: models_ordered,
            signal,
            signal_record,
            opt: opt_res,
            backtest: bt_res,
            funnel,
            fingerprint,
            elapsed_ms,
        })
    }
}

/// signal+optimizer fingerprint used by `PseudoProdCacheKey` (`AF-125`).
/// Convenience helper for converting a `PipelineSpec` (without `execution`) into a canonical
/// SHA-256 fingerprint.
pub fn pipeline_signal_opt_fingerprint(spec: &PipelineSpec) -> String {
    let mut cloned = spec.clone();
    cloned.execution = None;
    canonical_sha256_prefix16(&cloned.to_json_value())
}
