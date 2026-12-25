//! Hoisted close-of-day live inference context (`HoistedLiveContext`) and
//! single-step evaluation (`build_hoisted_live_context_pure`,
//! `evaluate_live_step_from_hoisted`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use chrono::NaiveDate;

use alfars_book::prep::apply_off_rebalance_hard_exits;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{DateRange, Timestamp, TradingDate};
use alfars_strat::{
    FeatureTransformKind, FitMode, ImputePolicy, LinearModelKind, LiveRefitMode,
    OnlineExpertMethod, OnlineLossKind, blend_live_rows, score_linear_live_row,
};

use super::helpers::{
    ExternalFactorPanel, PipelineBookConfig, align_external_factor_matrix,
    effective_pipeline_factors, eval_lagged_factors_batch, eval_universe_mask_raw,
    format_trading_ymd, invalid_arg, lgbm_spec_to_options_params, naive_date_to_temporal,
    register_pipeline_universes, resolve_canonical_model_features,
    validate_lgbm_spec_monotone_af109,
};
use crate::data::factor_record::FactorValueRecord;
use crate::error::LabError;
use crate::factors::matrix::{
    eval_raw_factor_matrix_many, eval_universe_masks_matrix, reject_label_only_ops,
};
use crate::modeling::research_opt::{
    LaggedPlaneInput, ResearchCovModel, ResearchOptSpec, RiskBudgetsSpec,
};
use crate::modeling::{
    OnlineExpertResearchOptions, ResearchLgbmOptions, ResearchLinearOptions,
    research_lgbm_live_row, research_linear_live_row, research_online_live_row,
};
use crate::pipeline::live_predict::{
    LiveOptExtras, LivePredictionResult, canonicalize_live_prediction,
    compute_live_max_weight_caps, solve_live_opt_step_with_extras,
};
use crate::pipeline::spec::{BlendSpec, BlendWeights, ModelSpec, PipelineSpec};
use crate::session::AlfarsLab;

// ---------------------------------------------------------------------------
// 4. Hoisted Live Prediction Engine (Zero PyO3, AF-058 / AF-125..AF-154)
// ---------------------------------------------------------------------------

pub fn align_raw_batch_matrix(
    src_dates: &[TradingDate],
    src_codes: &[String],
    src_vals: &[f64],
    dst_dates: &[TradingDate],
    dst_codes: &[String],
) -> Vec<f64> {
    let n_d = dst_dates.len();
    let n_c = dst_codes.len();
    if src_dates == dst_dates && src_codes == dst_codes && src_vals.len() == n_d * n_c {
        return src_vals.to_vec();
    }
    let s_ncols = src_codes.len();
    let d_map: HashMap<TradingDate, usize> = src_dates
        .iter()
        .copied()
        .enumerate()
        .map(|(i, d)| (d, i))
        .collect();
    let c_map: HashMap<&str, usize> = src_codes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.as_str(), i))
        .collect();
    let mut out = vec![f64::NAN; n_d * n_c];
    for (t, d) in dst_dates.iter().enumerate() {
        if let Some(&sr) = d_map.get(d)
            && let Some(dst_row) = out.get_mut(t * n_c..(t + 1) * n_c)
        {
            let s_off = sr * s_ncols;
            for (dst, code) in dst_row.iter_mut().zip(dst_codes.iter()) {
                if let Some(&sc) = c_map.get(code.as_str())
                    && let Some(&v) = src_vals.get(s_off + sc)
                {
                    *dst = v;
                }
            }
        }
    }
    out
}

pub fn extract_lagged_plane_row_at(
    plane: &LaggedPlaneInput,
    dates: &[TradingDate],
    as_of_idx: usize,
    dst_insts: &[InstrumentId],
) -> Option<Vec<f64>> {
    let target_date = if plane.lag_sessions == 1 {
        dates.get(as_of_idx + 1).copied()?
    } else {
        dates.get(as_of_idx).copied()?
    };
    let row_idx = plane.dates.iter().position(|d| *d == target_date)?;
    let p_ncols = plane.instruments.len();
    let inst_map: HashMap<InstrumentId, usize> = plane
        .instruments
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let src_off = row_idx * p_ncols;
    let mut out = vec![f64::NAN; dst_insts.len()];
    for (dst, id) in out.iter_mut().zip(dst_insts.iter()) {
        if let Some(&pc) = inst_map.get(id)
            && let Some(&v) = plane.values.get(src_off + pc)
        {
            *dst = v;
        }
    }
    Some(out)
}

pub fn resolve_rebalance_anchor_idx_live(
    dates: &[TradingDate],
    spec: &ResearchOptSpec,
) -> Option<usize> {
    if spec.rebalance_every <= 1 {
        return None;
    }
    if let Some(ref anchor_str) = spec.rebalance_anchor
        && let Ok(nd) = NaiveDate::parse_from_str(anchor_str.trim(), "%Y-%m-%d")
            .or_else(|_| NaiveDate::parse_from_str(anchor_str.trim(), "%Y%m%d"))
        && let Ok(anchor_date) = naive_date_to_temporal(nd)
        && let Some(idx) = dates
            .iter()
            .position(|d| *d >= TradingDate::from(anchor_date))
    {
        return Some(idx);
    }
    Some(0)
}

pub fn canonicalize_bool_vec_by_symbols(
    symbols: &[String],
    vec: Option<Vec<bool>>,
) -> Option<Vec<bool>> {
    let v = vec?;
    let n = symbols.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| symbols.get(a).cmp(&symbols.get(b)));
    if order.iter().enumerate().all(|(i, &p)| i == p) {
        return Some(v);
    }
    Some(order.iter().filter_map(|&i| v.get(i).copied()).collect())
}

/// Cutoff-bounded hoisted evaluation context shared between standalone `predict_live`
/// and chronological `run_pseudo_prod` (`AF-125`, `AF-126`, `AF-128`, `AF-132`, `AF-133`).
///
/// All DSL panels, masks, unmasked closes, causal return histories, optimizer constraint
/// planes, and lagged training `FactorValueRecord`s are evaluated ONCE strictly `<= lab.cutoff`,
/// while per-day inference slices strictly `..=as_of_idx` for bit-exact zero-lookahead parity.
#[derive(Debug, Clone)]
pub struct HoistedLiveContext {
    pub pipe_factors: Vec<(String, String)>,
    pub is_alpha_free: bool,
    pub external_factors: BTreeMap<String, ExternalFactorPanel>,
    pub pipe_models: Option<Vec<(String, ModelSpec)>>,
    pub pipe_blend: Option<BlendSpec>,
    pub eff_mask_str: Option<String>,
    pub eff_opt: Option<PipelineBookConfig>,
    pub dates: Vec<TradingDate>,
    pub date_strs: Vec<String>,
    pub codes: Vec<String>,
    pub instruments: Vec<InstrumentId>,
    pub cutoff: Option<Timestamp>,
    pub dsl_values: HashMap<String, Vec<f64>>,
    pub masks_bool: BTreeMap<String, Vec<bool>>,
    pub close_aligned: Option<Vec<f64>>,
    pub returns_history: Option<Vec<f64>>,
    pub opt_panels: HashMap<String, Vec<f64>>,
    pub lagged_records: HashMap<String, FactorValueRecord>,
    pub has_fitted_models: bool,
    pub max_threads: Option<usize>,
}

/// Single-step live output including optimizer eligibility mask and effective mask row (`AF-154`).
#[derive(Debug, Clone)]
pub struct HoistedLiveStepOutput {
    pub pred: LivePredictionResult,
    pub eligible_mask: Option<Vec<bool>>,
    pub eff_mask_row: Option<Vec<bool>>,
}

/// Build a pure-Rust `HoistedLiveContext` directly from `&mut AlfarsLab` and `PipelineSpec`.
///
/// `mask_override` follows `OptArg` semantics (`AF-104`):
/// - `None` => use `spec.mask`, falling back to `default_mask`.
/// - `Some(None)` => explicitly clear mask.
/// - `Some(Some(m))` => explicit mask override (`""` treated as `None`).
#[allow(
    clippy::too_many_arguments,
    reason = "hoisted live context builder and step evaluator thread pipeline spec, lagged planes, optimizer, and session state"
)]
pub fn build_hoisted_live_context_pure(
    lab: &mut AlfarsLab,
    spec: &PipelineSpec,
    external_factors: &BTreeMap<String, ExternalFactorPanel>,
    optimizer: Option<PipelineBookConfig>,
    mask_override: Option<Option<String>>,
    default_mask: Option<&str>,
    max_threads: Option<usize>,
) -> Result<HoistedLiveContext, LabError> {
    lab.ensure_open()?;
    let eco_plan = crate::pipeline::neural_spec::validate_pipeline_ecological_roles(
        spec,
        optimizer.is_some(),
    )?;
    if eco_plan.has_learned_features || eco_plan.is_direct_weights {
        return Err(invalid_arg(
            "predict_live / run_pseudo_prod do not yet support learned_features or role='direct_weights'; use PipelineRunner::run",
        ));
    }
    let pipe_factors = effective_pipeline_factors(&spec.factors);
    let is_alpha_free = spec.factors.is_empty();
    let pipe_models = spec.models.clone();
    let pipe_blend = spec.blend.clone();

    if pipe_factors.is_empty() {
        return Err(invalid_arg(
            "predict_live requires at least one factor expression",
        ));
    }

    let mut dsl_factor_items: Vec<(String, String)> = Vec::new();
    for (k, expr) in &pipe_factors {
        if !external_factors.contains_key(k) {
            reject_label_only_ops(expr)?;
            dsl_factor_items.push((k.clone(), expr.clone()));
        }
    }
    if let Some(ref model_entries) = pipe_models {
        for (m_name, m_spec) in model_entries {
            if let ModelSpec::Lgbm(lg) = m_spec {
                validate_lgbm_spec_monotone_af109(lg, &format!("predict_live model {m_name:?}"))?;
            }
        }
    }

    if !spec.universes.is_empty() {
        register_pipeline_universes(lab, &spec.universes)?;
    }

    let eff_mask_str: Option<String> = match mask_override {
        Some(None) => None,
        Some(Some(s)) => {
            if s.is_empty() {
                None
            } else {
                Some(s)
            }
        }
        None => spec.mask.clone().filter(|s| !s.is_empty()).or_else(|| {
            default_mask
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
        }),
    };

    let eff_opt = optimizer;

    let mut needed_masks: Vec<String> = Vec::new();
    let mut push_unique_mask = |m: &str| {
        if !m.is_empty() && !needed_masks.iter().any(|x| x == m) {
            needed_masks.push(m.to_string());
        }
    };
    if let Some(ref m) = eff_mask_str {
        push_unique_mask(m);
    }
    for dto in &spec.universes {
        push_unique_mask(&dto.name);
    }
    if let Some(ref entries) = pipe_models {
        for (_, ms) in entries {
            if let Some(m) = ms.mask() {
                push_unique_mask(m);
            }
        }
    }
    if let Some(ref b) = pipe_blend
        && let Some(ref m) = b.mask
    {
        push_unique_mask(m);
    }
    if let Some(ref o) = eff_opt
        && let Some(ref m) = o.spec.mask_expr
    {
        push_unique_mask(m);
    }

    let need_cov_returns = eff_opt
        .as_ref()
        .is_some_and(|o| !matches!(o.spec.covariance, ResearchCovModel::None));

    let mut opt_expr_items: Vec<(String, String)> = Vec::new();
    if let Some(ref o) = eff_opt {
        if o.extras.max_weight_plane.is_none()
            && let Some(ref e) = o.spec.max_weight_expr
        {
            opt_expr_items.push(("__opt_max_w".into(), e.clone()));
        }
        if o.extras.min_weight_plane.is_none()
            && let Some(ref e) = o.spec.min_weight_expr
        {
            opt_expr_items.push(("__opt_min_w".into(), e.clone()));
        }
        if o.extras.adv_plane.is_none()
            && let Some(ref e) = o.spec.adv_expr
        {
            opt_expr_items.push(("__opt_adv".into(), e.clone()));
        }
        if o.extras.target_sum_plane.is_none()
            && let Some(ref e) = o.spec.target_sum_expr
        {
            opt_expr_items.push(("__opt_target_sum".into(), e.clone()));
        }
        if o.extras.gross_limit_plane.is_none()
            && let Some(ref e) = o.spec.gross_limit_expr
        {
            opt_expr_items.push(("__opt_gross_limit".into(), e.clone()));
        }
        if o.spec.group_map.is_none()
            && let Some(ref g) = o.spec.group_field
        {
            opt_expr_items.push(("__opt_group".into(), g.clone()));
        }
        if o.extras.benchmark_plane.is_none()
            && let Some(ref b) = o.spec.benchmark_expr
            && b != "equal_weight"
        {
            opt_expr_items.push(("__opt_benchmark".into(), b.clone()));
        }
        if o.extras.risk_budgets_plane.is_none()
            && let Some(RiskBudgetsSpec::Field(ref f)) = o.spec.risk_budgets
        {
            opt_expr_items.push(("__opt_risk_budgets".into(), f.clone()));
        }
        if o.extras.style_planes.is_empty() {
            for (k, expr) in o.spec.style_exprs.iter().enumerate() {
                opt_expr_items.push((format!("__opt_style_{k}"), expr.clone()));
            }
        }
    }

    let cap = lab.budget_max_bytes().unwrap_or(8_589_934_592);
    let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
    let cutoff = lab.epoch_snapshot().map(|(ts, _)| ts);

    let (dates, codes, dsl_values) = if !dsl_factor_items.is_empty() {
        let raw = eval_raw_factor_matrix_many(
            lab,
            &dsl_factor_items,
            "long",
            None,
            eff_mask_str.as_deref(),
            "CN",
            cap,
            eff_threads,
        )?;
        if !raw.failures.is_empty() {
            return Err(LabError::Internal(format!(
                "predict_live failed evaluating factor(s): {:?}",
                raw.failures
            )));
        }
        let val_map: HashMap<String, Vec<f64>> = raw.values.into_iter().collect();
        (raw.dates, raw.codes, val_map)
    } else {
        let raw_axis = eval_raw_factor_matrix_many(
            lab,
            &[("__live_axis_close".to_string(), "close".to_string())],
            "long",
            None,
            None,
            "CN",
            cap,
            eff_threads,
        )?;
        if !raw_axis.failures.is_empty() {
            return Err(LabError::Internal(format!(
                "predict_live failed resolving lab axis: {:?}",
                raw_axis.failures
            )));
        }
        (raw_axis.dates, raw_axis.codes, HashMap::new())
    };

    let n_dates = dates.len();
    let n_codes = codes.len();

    let mut masks_bool: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    if !needed_masks.is_empty() {
        let mb = eval_universe_masks_matrix(lab, &needed_masks, cap, eff_threads)?;
        for (mname, vals) in &mb.values {
            let aligned = align_raw_batch_matrix(&mb.dates, &mb.codes, vals, &dates, &codes);
            let bools: Vec<bool> = aligned
                .into_iter()
                .map(|v| v.is_finite() && v != 0.0)
                .collect();
            masks_bool.insert(mname.clone(), bools);
        }
    }

    let close_panel_opt = eval_raw_factor_matrix_many(
        lab,
        &[("__live_close".to_string(), "close".to_string())],
        "long",
        None,
        None,
        "CN",
        cap,
        eff_threads,
    )
    .ok()
    .filter(|cp| cp.failures.is_empty() && !cp.dates.is_empty() && !cp.codes.is_empty());

    let (close_aligned, returns_history) = if let Some(cp) = close_panel_opt
        && let Some((_, cvals)) = cp.values.iter().find(|(k, _)| k == "__live_close")
    {
        let closes = align_raw_batch_matrix(&cp.dates, &cp.codes, cvals, &dates, &codes);
        let rets_opt = if need_cov_returns {
            let mut rets = vec![f64::NAN; n_dates * n_codes];
            for t in 1..n_dates {
                if let (Some(prev_r), Some(curr_r), Some(dst_r)) = (
                    closes.get((t - 1) * n_codes..t * n_codes),
                    closes.get(t * n_codes..(t + 1) * n_codes),
                    rets.get_mut(t * n_codes..(t + 1) * n_codes),
                ) {
                    for ((&p0, &p1), dst) in prev_r.iter().zip(curr_r.iter()).zip(dst_r.iter_mut())
                    {
                        if p0.is_finite() && p0 > 0.0 && p1.is_finite() && p1 > 0.0 {
                            *dst = p1 / p0 - 1.0;
                        }
                    }
                }
            }
            Some(rets)
        } else {
            None
        };
        (Some(closes), rets_opt)
    } else {
        (None, None)
    };

    let mut opt_panels: HashMap<String, Vec<f64>> = HashMap::new();
    if !opt_expr_items.is_empty() {
        let opt_raw = eval_raw_factor_matrix_many(
            lab,
            &opt_expr_items,
            "long",
            None,
            None,
            "CN",
            cap,
            eff_threads,
        )?;
        if !opt_raw.failures.is_empty() {
            return Err(LabError::Internal(format!(
                "predict_live failed evaluating optimizer constraint expression(s): {:?}",
                opt_raw.failures
            )));
        }
        for (k, vals) in &opt_raw.values {
            let aligned =
                align_raw_batch_matrix(&opt_raw.dates, &opt_raw.codes, vals, &dates, &codes);
            opt_panels.insert(k.clone(), aligned);
        }
    }

    let date_strs: Vec<String> = dates.iter().map(|d| format_trading_ymd(*d)).collect();
    let instruments: Vec<InstrumentId> = codes
        .iter()
        .map(|c| alfars_data::storage::sources::stable_instrument_id(c))
        .collect();

    // Determine whether any model requires lagged `FactorValueRecord` training history and
    // batch-evaluate all required lagged FactorValueRecords ONCE.
    let mut needed_lagged_names: BTreeSet<String> = BTreeSet::new();
    let mut has_fitted_models = false;
    if let Some(ref model_entries) = pipe_models {
        for (_, m_spec) in model_entries {
            let needs_fit = match m_spec {
                ModelSpec::Lgbm(_) | ModelSpec::OnlineExpert(_) | ModelSpec::Neural(_) => true,
                ModelSpec::Linear(ls) => {
                    let kind = LinearModelKind::parse(&ls.model)
                        .map_err(|e| invalid_arg(format!("{e}")))?;
                    !(kind.is_label_free() || ls.weights.is_some())
                }
            };
            if needs_fit {
                has_fitted_models = true;
                match m_spec.features() {
                    Some(fs) => {
                        for f in fs {
                            needed_lagged_names.insert(f.clone());
                        }
                    }
                    None => {
                        for (k, _) in &pipe_factors {
                            needed_lagged_names.insert(k.clone());
                        }
                    }
                }
            }
        }
    }

    let mut lagged_records: HashMap<String, FactorValueRecord> = HashMap::new();
    if !needed_lagged_names.is_empty() {
        let mut dsl_lagged_items: Vec<(String, String)> = Vec::new();
        let mut needed_ext: Vec<String> = Vec::new();
        for nm in &needed_lagged_names {
            if external_factors.contains_key(nm) {
                needed_ext.push(nm.clone());
            } else {
                let ex = pipe_factors
                    .iter()
                    .find(|(k, _)| k == nm)
                    .map(|(_, v)| v.as_str())
                    .ok_or_else(|| {
                        invalid_arg(format!(
                            "predict_live model references unknown factor {nm:?}"
                        ))
                    })?;
                dsl_lagged_items.push((nm.clone(), ex.to_string()));
            }
        }
        if !dsl_lagged_items.is_empty() {
            let evaluated = eval_lagged_factors_batch(
                lab,
                &dsl_lagged_items,
                eff_mask_str.as_deref(),
                max_threads,
            )?;
            lagged_records.extend(evaluated);
        }
        if !needed_ext.is_empty() {
            let mask_mat = match eff_mask_str.as_deref() {
                Some(m) if !m.is_empty() => Some(eval_universe_mask_raw(lab, m)?),
                _ => None,
            };
            let cutoff_iso = cutoff.and_then(|ts| {
                let last_micros = ts.micros().saturating_sub(1);
                chrono::DateTime::from_timestamp_micros(last_micros as i64)
                    .map(|dt| dt.date_naive().format("%Y-%m-%d").to_string())
            });
            for nm in &needed_ext {
                if let Some(entry) = external_factors.get(nm) {
                    let (rec, _) = align_external_factor_matrix(
                        lab,
                        entry,
                        nm,
                        &date_strs,
                        &codes,
                        mask_mat.as_ref(),
                        cutoff_iso.as_deref(),
                    )?;
                    lagged_records.insert(nm.clone(), rec);
                }
            }
        }
    }

    Ok(HoistedLiveContext {
        pipe_factors,
        is_alpha_free,
        external_factors: external_factors.clone(),
        pipe_models,
        pipe_blend,
        eff_mask_str,
        eff_opt,
        dates,
        date_strs,
        codes,
        instruments,
        cutoff,
        dsl_values,
        masks_bool,
        close_aligned,
        returns_history,
        opt_panels,
        lagged_records,
        has_fitted_models,
        max_threads,
    })
}

/// Evaluate a single causal live step at `as_of_idx` directly from a `HoistedLiveContext`,
/// strictly slicing history `..=as_of_idx` (`AF-125`, `AF-126`, `AF-128`, `AF-132`, `AF-133`, `AF-154`).
#[allow(
    clippy::too_many_arguments,
    reason = "hoisted live context builder and step evaluator thread pipeline spec, lagged planes, optimizer, and session state"
)]
pub fn evaluate_live_step_from_hoisted(
    lab: &mut AlfarsLab,
    ctx: &HoistedLiveContext,
    as_of_idx: usize,
    as_of_str: &str,
    fit_window_range: Option<DateRange>,
    cur_w_raw_order: Option<&[f64]>,
    parsed_refit_mode: LiveRefitMode,
    skip_model_on_hold: bool,
) -> Result<HoistedLiveStepOutput, LabError> {
    let n_codes = ctx.codes.len();
    let row_off = as_of_idx * n_codes;

    let mut live_mask_rows: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    for (mname, flat_bools) in &ctx.masks_bool {
        if let Some(slice) = flat_bools.get(row_off..row_off + n_codes) {
            live_mask_rows.insert(mname.clone(), slice.to_vec());
        }
    }

    let ref_prices: Option<Vec<f64>> = ctx
        .close_aligned
        .as_ref()
        .and_then(|c| c.get(row_off..row_off + n_codes))
        .map(|s| s.to_vec());

    let extract_opt_panel_row = |key: &str| -> Option<Vec<f64>> {
        ctx.opt_panels
            .get(key)
            .and_then(|v| v.get(row_off..row_off + n_codes))
            .map(|s| s.to_vec())
    };

    // AF-125 hold-day fast path.
    let mut off_cadence_hold_outcome: Option<(Vec<f64>, String, Vec<f64>)> = None;
    if skip_model_on_hold
        && let Some(ref opt_spec) = ctx.eff_opt
        && opt_spec.spec.rebalance_every > 1
        && let Some(cur_w) = cur_w_raw_order
        && cur_w.len() == n_codes
        && cur_w.iter().any(|w| w.abs() > 1e-9)
    {
        let anchor_idx = resolve_rebalance_anchor_idx_live(&ctx.dates, &opt_spec.spec);
        let exec_idx = as_of_idx.saturating_add(1);
        let is_reb = match anchor_idx {
            Some(a) => exec_idx.abs_diff(a) % opt_spec.spec.rebalance_every == 0,
            None => true,
        };
        if !is_reb {
            let mask_row: Option<Vec<bool>> = opt_spec
                .extras
                .mask_plane
                .as_ref()
                .and_then(|p| {
                    extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments)
                })
                .map(|r| r.into_iter().map(|v| v.is_finite() && v != 0.0).collect())
                .or_else(|| {
                    opt_spec
                        .spec
                        .mask_expr
                        .as_deref()
                        .or(ctx.eff_mask_str.as_deref())
                        .and_then(|k| live_mask_rows.get(k).cloned())
                });
            let max_w_row = opt_spec
                .extras
                .max_weight_plane
                .as_ref()
                .and_then(|p| {
                    extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments)
                })
                .or_else(|| extract_opt_panel_row("__opt_max_w"));
            let adv_row = opt_spec
                .extras
                .adv_plane
                .as_ref()
                .and_then(|p| {
                    extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments)
                })
                .or_else(|| extract_opt_panel_row("__opt_adv"));
            let vol_ubs = compute_live_max_weight_caps(
                n_codes,
                max_w_row.as_deref(),
                adv_row.as_deref(),
                &opt_spec.spec,
            );
            let (out_w, changed) = apply_off_rebalance_hard_exits(
                cur_w,
                &vol_ubs,
                mask_row.as_deref(),
                opt_spec.spec.disqualified_policy,
                None,
            );
            let st = if changed {
                "hard_exit_off_cadence".to_string()
            } else {
                "hold_off_cadence".to_string()
            };
            if ctx.has_fitted_models {
                let inst_ids: Vec<u64> = ctx.instruments.iter().map(|id| id.as_u64()).collect();
                let eff_mask_canon = canonicalize_bool_vec_by_symbols(&ctx.codes, mask_row);
                return Ok(HoistedLiveStepOutput {
                    pred: canonicalize_live_prediction(LivePredictionResult {
                        as_of_date: as_of_str.to_string(),
                        for_execution_session: "next_open".to_string(),
                        lag_sessions: 0,
                        symbols: ctx.codes.clone(),
                        instruments: inst_ids,
                        signal: vec![f64::NAN; n_codes],
                        target_weights: Some(out_w),
                        solver_status: Some(st),
                        is_rebalance_day: Some(false),
                        ref_prices,
                        universe_flags: live_mask_rows,
                        max_weight_caps: Some(vol_ubs),
                        factor_values: BTreeMap::new(),
                        model_scores: BTreeMap::new(),
                    }),
                    eligible_mask: None,
                    eff_mask_row: eff_mask_canon,
                });
            }
            off_cadence_hold_outcome = Some((out_w, st, vol_ubs));
        }
    }

    let eff_mask_row = ctx
        .eff_mask_str
        .as_deref()
        .and_then(|k| live_mask_rows.get(k).map(Vec::as_slice));
    let mut factor_values: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (name, _) in &ctx.pipe_factors {
        if let Some(ext) = ctx.external_factors.get(name) {
            let next_date_str = ctx.date_strs.get(as_of_idx + 1).ok_or_else(|| {
                invalid_arg(format!(
                    "predict_live(as_of={as_of_str}): external lag_sessions=1 Factor {name:?} \
                     has no T+1 row at the final date {as_of_str} (a lag_sessions=1 external \
                     Factor stores bar-T signal at row T+1)"
                ))
            })?;
            let ext_row_idx = ext
                .date_strs
                .iter()
                .position(|d| d == next_date_str)
                .ok_or_else(|| {
                    invalid_arg(format!(
                        "predict_live(as_of={as_of_str}): external lag_sessions=1 Factor {name:?} \
                         is missing execution-date row {next_date_str} (a lag_sessions=1 external \
                         Factor stores bar-T signal at row T+1)"
                    ))
                })?;
            let ext_c_map: HashMap<&str, usize> = ext
                .symbols
                .iter()
                .enumerate()
                .map(|(i, s)| (s.as_str(), i))
                .collect();
            let ext_off = ext_row_idx * ext.symbols.len();
            let mut row = vec![f64::NAN; n_codes];
            for (i, code) in ctx.codes.iter().enumerate() {
                if eff_mask_row.is_some_and(|m| !m.get(i).copied().unwrap_or(false)) {
                    continue;
                }
                if let Some(&ec) = ext_c_map.get(code.as_str())
                    && let Some(&v) = ext.values.get(ext_off + ec)
                    && let Some(slot) = row.get_mut(i)
                {
                    *slot = v;
                }
            }
            factor_values.insert(name.clone(), row);
        } else {
            let mat = ctx.dsl_values.get(name.as_str()).ok_or_else(|| {
                LabError::Internal(format!("predict_live missing evaluated factor {name:?}"))
            })?;
            let row_slice = mat.get(row_off..row_off + n_codes).ok_or_else(|| {
                LabError::Internal(format!(
                    "predict_live factor {name:?} row {as_of_idx} out of bounds"
                ))
            })?;
            factor_values.insert(name.clone(), row_slice.to_vec());
        }
    }

    let mut model_scores: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut score_keys: Vec<String> = Vec::new();
    let mut score_rows: Vec<Vec<f64>> = Vec::new();
    let has_models = ctx.pipe_models.as_ref().is_some_and(|m| !m.is_empty());
    let as_of_trading_date = ctx.dates.get(as_of_idx).copied();

    if let Some(ref model_entries) = ctx.pipe_models
        && !model_entries.is_empty()
    {
        for (m_name, m_spec) in model_entries {
            let feat_names: Vec<String> =
                resolve_canonical_model_features(m_spec.features(), &ctx.pipe_factors);
            let raw_feats: Vec<Vec<f64>> = feat_names
                .iter()
                .map(|fnm| {
                    factor_values.get(fnm).cloned().ok_or_else(|| {
                        invalid_arg(format!(
                            "predict_live model {m_name:?} references unknown factor {fnm:?}"
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;

            let model_mask_name = m_spec.mask().or(ctx.eff_mask_str.as_deref());
            let model_mask_slice =
                model_mask_name.and_then(|k| live_mask_rows.get(k).map(Vec::as_slice));

            let scored = match m_spec {
                ModelSpec::Linear(ls) => {
                    let parsed_model = LinearModelKind::parse(&ls.model)
                        .map_err(|e| invalid_arg(format!("{e}")))?;
                    let parsed_transform = FeatureTransformKind::parse(&ls.feature_transform)
                        .map_err(|e| invalid_arg(format!("{e}")))?;
                    let parsed_impute =
                        ImputePolicy::parse(&ls.impute).map_err(|e| invalid_arg(format!("{e}")))?;
                    let is_label_free = parsed_model.is_label_free() || ls.weights.is_some();

                    if is_label_free {
                        let p = feat_names.len();
                        let fixed_w = match &ls.weights {
                            Some(wm) => {
                                let mut wv = Vec::with_capacity(p);
                                for nm in &feat_names {
                                    wv.push(*wm.get(nm).ok_or_else(|| {
                                        invalid_arg(format!(
                                            "predict_live LinearSpec.weights missing {nm:?}"
                                        ))
                                    })?);
                                }
                                Some(wv)
                            }
                            None => None,
                        };
                        let coefs: Vec<f64> = if let Some(ref fw) = fixed_w {
                            if ls.l1_normalize {
                                let s: f64 = fw.iter().map(|v| v.abs()).sum();
                                if s > 1e-12 {
                                    fw.iter().map(|v| v / s).collect()
                                } else {
                                    vec![0.0; p]
                                }
                            } else {
                                fw.clone()
                            }
                        } else {
                            vec![1.0 / (p as f64); p]
                        };
                        let raw_slices: Vec<&[f64]> = raw_feats.iter().map(Vec::as_slice).collect();
                        score_linear_live_row(
                            &raw_slices,
                            model_mask_slice,
                            &coefs,
                            0.0,
                            parsed_transform,
                            parsed_impute,
                            ls.post_zscore,
                        )
                        .map_err(LabError::Strat)?
                    } else {
                        let parsed_fit_mode =
                            FitMode::parse(&ls.fit_mode).map_err(LabError::from)?;
                        let factor_refs: Vec<&FactorValueRecord> = feat_names
                            .iter()
                            .map(|nm| {
                                ctx.lagged_records.get(nm).ok_or_else(|| {
                                    LabError::Internal(format!(
                                        "predict_live missing lagged factor {nm:?}"
                                    ))
                                })
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let factor_as_of_idx = as_of_trading_date
                            .and_then(|td| {
                                factor_refs
                                    .first()
                                    .and_then(|f| f.dates().iter().position(|d| *d == td))
                            })
                            .unwrap_or(as_of_idx);
                        let options = ResearchLinearOptions {
                            model: parsed_model,
                            label: ls.label.clone(),
                            mask_expr: model_mask_name.map(ToString::to_string),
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
                            max_threads: ctx.max_threads,
                            feature_names: Some(feat_names.clone()),
                            fixed_weights: None,
                            min_feature_weight: ls.min_feature_weight,
                            max_feature_weight: ls.max_feature_weight,
                        };
                        let cadence = usize::try_from(ls.cadence_days).map_err(|_| {
                            invalid_arg(format!(
                                "LinearSpec.cadence_days must be positive (got {})",
                                ls.cadence_days
                            ))
                        })?;
                        let cap = lab
                            .budget_max_bytes()
                            .map(|b| b as usize)
                            .unwrap_or(4 << 30);
                        research_linear_live_row(
                            lab,
                            &factor_refs,
                            None,
                            &raw_feats,
                            model_mask_slice,
                            factor_as_of_idx,
                            fit_window_range,
                            cadence,
                            parsed_refit_mode,
                            options,
                            cap,
                        )?
                    }
                }
                ModelSpec::Lgbm(lg) => {
                    let parsed_fit_mode = FitMode::parse(&lg.fit_mode).map_err(LabError::from)?;
                    let parsed_transform = FeatureTransformKind::parse(&lg.feature_transform)
                        .map_err(|e| invalid_arg(format!("{e}")))?;
                    let factor_refs: Vec<&FactorValueRecord> = feat_names
                        .iter()
                        .map(|nm| {
                            ctx.lagged_records.get(nm).ok_or_else(|| {
                                LabError::Internal(format!(
                                    "predict_live missing lagged factor {nm:?}"
                                ))
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let factor_as_of_idx = as_of_trading_date
                        .and_then(|td| {
                            factor_refs
                                .first()
                                .and_then(|f| f.dates().iter().position(|d| *d == td))
                        })
                        .unwrap_or(as_of_idx);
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
                        &format!("predict_live model {m_name:?}"),
                    )?;
                    let options = ResearchLgbmOptions {
                        label: lg.label.clone(),
                        mask_expr: model_mask_name.map(ToString::to_string),
                        fit_mode: parsed_fit_mode,
                        rolling_window_days: lg
                            .rolling_window_days
                            .map(|v| usize::try_from(v).unwrap_or(0)),
                        refit_cadence: crate::pipeline::neural_spec::parse_refit_cadence(
                            lg.refit_cadence.as_deref(),
                        )?,
                        purge_gap: lg.purge_gap.map(|v| usize::try_from(v).unwrap_or(0)),
                        lgbm_params,
                        feature_transform: parsed_transform,
                        post_zscore: lg.post_zscore,
                        include_model_text: false,
                        max_threads: ctx.max_threads,
                        feature_names: Some(feat_names.clone()),
                        monotone_constraints,
                        sample_weight_expr: lg.sample_weight_expr.clone(),
                        eval_frac: lg.eval_frac,
                        early_stopping_rounds: lg.early_stopping_rounds,
                        train_stride: lg.train_stride,
                        ndcg_truncation: lg.ndcg_truncation,
                    };
                    let cap = lab
                        .budget_max_bytes()
                        .map(|b| b as usize)
                        .unwrap_or(4 << 30);
                    research_lgbm_live_row(
                        lab,
                        &factor_refs,
                        None,
                        &raw_feats,
                        model_mask_slice,
                        factor_as_of_idx,
                        fit_window_range,
                        cadence,
                        n_est,
                        parsed_refit_mode,
                        options,
                        cap,
                    )?
                }
                ModelSpec::OnlineExpert(oe) => {
                    let parsed_method =
                        OnlineExpertMethod::parse(&oe.method).map_err(LabError::Strat)?;
                    let parsed_loss = OnlineLossKind::parse(&oe.loss).map_err(LabError::Strat)?;
                    let parsed_transform = FeatureTransformKind::parse(&oe.feature_transform)
                        .map_err(|e| invalid_arg(format!("{e}")))?;
                    let factor_refs: Vec<&FactorValueRecord> = feat_names
                        .iter()
                        .map(|nm| {
                            ctx.lagged_records.get(nm).ok_or_else(|| {
                                LabError::Internal(format!(
                                    "predict_live missing lagged factor {nm:?}"
                                ))
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let factor_as_of_idx = as_of_trading_date
                        .and_then(|td| {
                            factor_refs
                                .first()
                                .and_then(|f| f.dates().iter().position(|d| *d == td))
                        })
                        .unwrap_or(as_of_idx);
                    let pg_opt: Option<usize> = match oe.purge_gap {
                        Some(pg) => Some(usize::try_from(pg).map_err(|_| {
                            invalid_arg(format!(
                                "OnlineExpertSpec.purge_gap must be >= 1 (got {pg})"
                            ))
                        })?),
                        None => None,
                    };
                    let options = OnlineExpertResearchOptions {
                        method: parsed_method,
                        eta: oe.eta,
                        alpha_share: oe.alpha_share,
                        discount: oe.discount,
                        loss: parsed_loss,
                        purge_gap: pg_opt,
                        min_obs: oe.min_obs,
                        label: oe.label.clone(),
                        mask_expr: model_mask_name.map(ToString::to_string),
                        feature_transform: parsed_transform,
                        post_zscore: oe.post_zscore,
                        max_threads: ctx.max_threads,
                        feature_names: Some(feat_names.clone()),
                    };
                    let cap = lab
                        .budget_max_bytes()
                        .map(|b| b as usize)
                        .unwrap_or(4 << 30);
                    let (live_scores, _w, _neff, _nupd) = research_online_live_row(
                        lab,
                        &factor_refs,
                        None,
                        &raw_feats,
                        model_mask_slice,
                        factor_as_of_idx,
                        fit_window_range,
                        options,
                        cap,
                    )?;
                    live_scores
                }
                ModelSpec::Neural(_) => {
                    return Err(invalid_arg(
                        "predict_live does not yet support NeuralSpec; use PipelineRunner::run for walk-forward neural evaluation",
                    ));
                }
            };
            model_scores.insert(m_name.clone(), scored.clone());
            score_keys.push(m_name.clone());
            score_rows.push(scored);
        }
    } else {
        for (name, _) in &ctx.pipe_factors {
            score_keys.push(name.clone());
            if let Some(fv) = factor_values.get(name) {
                score_rows.push(fv.clone());
            }
        }
    }

    let final_signal = if score_rows.len() == 1
        && (ctx.pipe_blend.is_none() || ctx.is_alpha_free)
        && let Some(first_row) = score_rows.first()
    {
        first_row.clone()
    } else {
        let default_blend = if has_models {
            "zscore_average"
        } else {
            "rank_average"
        };
        let blend_method = ctx
            .pipe_blend
            .as_ref()
            .map(|b| b.method.as_str())
            .unwrap_or(default_blend);
        let blend_weights: Option<Vec<f64>> = ctx.pipe_blend.as_ref().and_then(|b| {
            b.weights.as_ref().map(|bw| match bw {
                BlendWeights::Positional(v) => v.clone(),
                BlendWeights::Named(wm) => score_keys
                    .iter()
                    .map(|k| wm.get(k).copied().unwrap_or(1.0))
                    .collect(),
            })
        });
        let blend_mask_slice = ctx
            .pipe_blend
            .as_ref()
            .and_then(|b| b.mask.as_deref())
            .or(ctx.eff_mask_str.as_deref())
            .and_then(|k| live_mask_rows.get(k).map(Vec::as_slice));
        blend_live_rows(
            &score_rows,
            blend_method,
            blend_weights.as_deref(),
            blend_mask_slice,
        )
        .map_err(LabError::Strat)?
    };

    let (
        target_weights,
        solver_status,
        is_rebalance_day,
        max_weight_caps,
        eligible_mask_raw,
        eff_mask_raw,
    ) = if let Some((hold_w, hold_st, hold_caps)) = off_cadence_hold_outcome {
        (
            Some(hold_w),
            Some(hold_st),
            Some(false),
            Some(hold_caps),
            None,
            None,
        )
    } else if let Some(ref opt_spec) = ctx.eff_opt {
        let mask_row: Option<Vec<bool>> = opt_spec
            .extras
            .mask_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .map(|r| r.into_iter().map(|v| v.is_finite() && v != 0.0).collect())
            .or_else(|| {
                opt_spec
                    .spec
                    .mask_expr
                    .as_deref()
                    .or(ctx.eff_mask_str.as_deref())
                    .and_then(|k| live_mask_rows.get(k).cloned())
            });
        let max_w_row = opt_spec
            .extras
            .max_weight_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_max_w"));
        let min_w_row = opt_spec
            .extras
            .min_weight_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_min_w"));
        let adv_row = opt_spec
            .extras
            .adv_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_adv"));
        let ts_override = opt_spec
            .extras
            .target_sum_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_target_sum"))
            .and_then(|v| {
                let fin: Vec<f64> = v.into_iter().filter(|x| x.is_finite()).collect();
                (!fin.is_empty()).then(|| fin.iter().sum::<f64>() / (fin.len() as f64))
            })
            .or_else(|| {
                opt_spec
                    .spec
                    .target_sum_by_date
                    .as_ref()
                    .and_then(|m| m.get(as_of_str).copied())
            })
            .or_else(|| {
                opt_spec
                    .spec
                    .target_sum_series
                    .as_ref()
                    .and_then(|s| s.get(as_of_idx).copied())
            });
        let gl_override = opt_spec
            .extras
            .gross_limit_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_gross_limit"))
            .and_then(|v| {
                let fin: Vec<f64> = v.into_iter().filter(|x| x.is_finite()).collect();
                (!fin.is_empty()).then(|| fin.iter().sum::<f64>() / (fin.len() as f64))
            })
            .or_else(|| {
                opt_spec
                    .spec
                    .gross_limit_by_date
                    .as_ref()
                    .and_then(|m| m.get(as_of_str).copied())
            })
            .or_else(|| {
                opt_spec
                    .spec
                    .gross_limit_series
                    .as_ref()
                    .and_then(|s| s.get(as_of_idx).copied())
            });

        let group_ids: Option<Vec<i64>> = if let Some(ref gm) = opt_spec.spec.group_map {
            Some(
                ctx.codes
                    .iter()
                    .map(|s| *gm.get(s).unwrap_or(&-1))
                    .collect(),
            )
        } else {
            extract_opt_panel_row("__opt_group").map(|row| {
                row.into_iter()
                    .map(|v| if v.is_finite() { v.round() as i64 } else { -1 })
                    .collect()
            })
        };

        let benchmark_row: Option<Vec<f64>> = opt_spec
            .extras
            .benchmark_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_benchmark"));

        let risk_budgets_row: Option<Vec<f64>> = opt_spec
            .extras
            .risk_budgets_plane
            .as_ref()
            .and_then(|p| extract_lagged_plane_row_at(p, &ctx.dates, as_of_idx, &ctx.instruments))
            .or_else(|| extract_opt_panel_row("__opt_risk_budgets"));

        let (styles_row_major, n_styles): (Option<Vec<f64>>, usize) =
            if !opt_spec.extras.style_planes.is_empty() {
                let ns = opt_spec.extras.style_planes.len();
                let mut rows = Vec::with_capacity(ns);
                for plane in &opt_spec.extras.style_planes {
                    let r =
                        extract_lagged_plane_row_at(plane, &ctx.dates, as_of_idx, &ctx.instruments)
                            .unwrap_or_else(|| vec![f64::NAN; n_codes]);
                    rows.push(r);
                }
                let mut packed = vec![0.0_f64; n_codes * ns];
                for i in 0..n_codes {
                    let dst_off = i * ns;
                    for (k, r) in rows.iter().enumerate() {
                        if let (Some(dst), Some(&v)) = (packed.get_mut(dst_off + k), r.get(i)) {
                            *dst = v;
                        }
                    }
                }
                (Some(packed), ns)
            } else if !opt_spec.spec.style_exprs.is_empty() {
                let ns = opt_spec.spec.style_exprs.len();
                let mut packed = vec![f64::NAN; n_codes * ns];
                for k in 0..ns {
                    if let Some(r) = extract_opt_panel_row(&format!("__opt_style_{k}")) {
                        for (i, &v) in r.iter().enumerate() {
                            if let Some(dst) = packed.get_mut(i * ns + k) {
                                *dst = v;
                            }
                        }
                    }
                }
                (Some(packed), ns)
            } else {
                (None, 0)
            };

        let style_bounds_vec: Option<Vec<f64>> = if n_styles > 0 && !opt_spec.spec.style_neutral {
            if let Some(ref bmap) = opt_spec.spec.style_bound_map {
                let style_names: Vec<String> = if !opt_spec.extras.style_planes.is_empty() {
                    opt_spec
                        .extras
                        .style_planes
                        .iter()
                        .map(|sp| sp.name.clone())
                        .collect()
                } else {
                    opt_spec.spec.resolved_style_names()
                };
                let mut bv = Vec::with_capacity(n_styles);
                for name in &style_names {
                    if let Some(&b) = bmap.get(name) {
                        bv.push(b);
                    } else {
                        return Err(invalid_arg(format!(
                            "style_bounds missing entry for style {name:?}"
                        )));
                    }
                }
                Some(bv)
            } else {
                opt_spec.spec.style_bound_scalar.map(|s| vec![s; n_styles])
            }
        } else {
            None
        };

        let extras = LiveOptExtras {
            benchmark_row: benchmark_row.as_deref(),
            risk_budgets_row: risk_budgets_row.as_deref(),
            symbols: Some(ctx.codes.as_slice()),
            styles_row_major: styles_row_major.as_deref(),
            n_styles,
            style_bounds: style_bounds_vec.as_deref(),
        };

        let caps = compute_live_max_weight_caps(
            n_codes,
            max_w_row.as_deref(),
            adv_row.as_deref(),
            &opt_spec.spec,
        );
        let outcome = solve_live_opt_step_with_extras(
            as_of_str,
            &ctx.dates,
            as_of_idx,
            &final_signal,
            mask_row.as_deref(),
            max_w_row.as_deref(),
            min_w_row.as_deref(),
            adv_row.as_deref(),
            group_ids.as_deref(),
            ts_override,
            gl_override,
            ctx.returns_history.as_deref(),
            &opt_spec.spec,
            cur_w_raw_order,
            &extras,
        )?;
        (
            Some(outcome.weights),
            Some(outcome.solver_status),
            Some(outcome.is_rebalance_day),
            Some(caps),
            Some(outcome.eligible_mask),
            mask_row,
        )
    } else {
        (None, None, None, None, None, None)
    };

    let inst_ids: Vec<u64> = ctx.instruments.iter().map(|id| id.as_u64()).collect();
    let eligible_mask = canonicalize_bool_vec_by_symbols(&ctx.codes, eligible_mask_raw);
    let eff_mask_row = canonicalize_bool_vec_by_symbols(&ctx.codes, eff_mask_raw);
    Ok(HoistedLiveStepOutput {
        pred: canonicalize_live_prediction(LivePredictionResult {
            as_of_date: as_of_str.to_string(),
            for_execution_session: "next_open".to_string(),
            lag_sessions: 0,
            symbols: ctx.codes.clone(),
            instruments: inst_ids,
            signal: final_signal,
            target_weights,
            solver_status,
            is_rebalance_day,
            ref_prices,
            universe_flags: live_mask_rows,
            max_weight_caps,
            factor_values: if ctx.is_alpha_free {
                BTreeMap::new()
            } else {
                factor_values
            },
            model_scores,
        }),
        eligible_mask,
        eff_mask_row,
    })
}
