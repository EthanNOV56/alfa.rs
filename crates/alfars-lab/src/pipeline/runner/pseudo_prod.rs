//! Chronological day-by-day pseudo-production replay and settlement engine
//! (`run_pseudo_prod_pure`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use chrono::NaiveDate;

use alfars_book::prep::{
    DisqualifiedPolicy, PortfolioMode, RebalanceHysteresisInput, apply_off_rebalance_hard_exits,
    should_rebalance_hysteresis,
};
use alfars_core::time::{Date, DateRange, TradingDate};
use alfars_executor::{
    LimitRule, MatrixCostDecl, NavFeeParams, NavSlippageModel, PanelExecutionPriceKind,
    PanelTradabilityInput, TradableState, evaluate_panel_tradability,
    resolve_commission_and_extra_rates, resolve_daily_costs, resolve_limit_rule_for_schedule,
    settle_continuous_rebalance_with_fees, settle_lot_rebalance_step_with_fees,
    settle_signed_continuous_rebalance, settle_signed_lot_rebalance_step, tradable_state_can_buy,
    tradable_state_can_sell,
};
use alfars_portfolio::{
    DeadzoneSummary, FULL_EXIT_WEIGHT_EPS, ValuationSummary, apply_weight_deadzone_into,
    mark_to_market_into,
};

use super::helpers::{
    PipelineBookConfig, default_fee_for_schedule, format_trading_ymd, invalid_arg,
    naive_date_to_temporal, naive_window_to_date_range, parse_fee_schedule, parse_limit_rule,
    parse_lot_rounding, parse_slippage_model, register_pipeline_universes,
};
use super::live::{
    HoistedLiveContext, align_raw_batch_matrix, build_hoisted_live_context_pure,
    evaluate_live_step_from_hoisted,
};
use super::pseudo_types::{
    PseudoProdCacheKey, PseudoProdOutcome, PseudoProdRequest, PseudoProdSummaryData,
    PseudoProdTargetCacheEntry, extract_routing_symbol_panel, pseudo_prod_cache_get,
    pseudo_prod_cache_put,
};
use crate::error::LabError;
use crate::execution::intraday::{
    IntradayDayExecutionRequest, IntradayExecutionAttribution, IntradayMatchIndex,
    IntradayMatchMode, IntradayStepOptions, execute_intraday_rebalance_step_with_options,
    load_intraday_match_index, merge_attribution,
};
use crate::execution::reports::{
    ContractMultiplierSpec, ExecutionSpec, resolve_contract_multipliers,
};
use crate::execution::t2_weights::summarize_backtest_series;
use crate::factors::matrix::eval_raw_factor_matrix_many;
use crate::pipeline::spec::PipelineSpec;
use crate::session::AlfarsLab;

struct PseudoProdOptionalPanels {
    vol: Option<Vec<f64>>,
    adv: Option<Vec<f64>>,
    trad: Option<Vec<f64>>,
    susp: Option<Vec<f64>>,
    up_limit: Option<Vec<f64>>,
    down_limit: Option<Vec<f64>>,
    low: Option<Vec<f64>>,
    high: Option<Vec<f64>>,
    mult_field: Option<Vec<f64>>,
}

/// Core pure-Rust chronological day-by-day pseudo-production replay loop (`AF-102`..`AF-157`).
pub fn run_pseudo_prod_pure(
    lab: &mut AlfarsLab,
    spec: &PipelineSpec,
    req: &PseudoProdRequest,
) -> Result<PseudoProdOutcome, LabError> {
    lab.ensure_open()?;

    let intraday_mode: Option<IntradayMatchMode> = match req.matching.as_str() {
        "bar" => None,
        "snapshot" => Some(IntradayMatchMode::Snapshot),
        "lob" => Some(IntradayMatchMode::Lob),
        _ => {
            return Err(invalid_arg("matching must be 'bar', 'snapshot', or 'lob'"));
        }
    };
    if intraday_mode.is_some() && req.intraday_sources.is_none() {
        return Err(invalid_arg(
            "matching='snapshot'/'lob' requires a matching_source TableSource with L1/L2 depth or MBO order columns",
        ));
    }
    if !req.initial_cash.is_finite() || req.initial_cash <= 0.0 {
        return Err(invalid_arg(format!(
            "initial_cash must be finite and > 0.0 (got {})",
            req.initial_cash
        )));
    }

    if !spec.universes.is_empty() {
        register_pipeline_universes(lab, &spec.universes)?;
    }

    let exec_spec: ExecutionSpec = if let Some(ref e) = req.execution {
        e.clone()
    } else if let Some(ref pe) = spec.execution {
        pe.clone()
    } else {
        ExecutionSpec {
            tier: "t2".to_string(),
            sizing: Some("nav".to_string()),
            execution: "open".to_string(),
            booksize: req.initial_cash,
            ..Default::default()
        }
    };

    let eff_lot_rounding_str = req
        .lot_rounding
        .as_deref()
        .unwrap_or(exec_spec.lot_rounding.as_str());
    let lot_rounding_policy = parse_lot_rounding(eff_lot_rounding_str)?;

    let exec_field: &str = match exec_spec.execution.as_str() {
        "open" => "open",
        "vwap" => "vwap",
        "close" => "close",
        other => {
            return Err(invalid_arg(format!(
                "unknown execution price {other:?} (expected 'open', 'vwap', or 'close')"
            )));
        }
    };

    let fee_schedule_val = parse_fee_schedule(exec_spec.fee_schedule.as_deref())?;
    let limit_rule_val = parse_limit_rule(&exec_spec.limit_rule)?;
    let eff_limit_rule = resolve_limit_rule_for_schedule(limit_rule_val, fee_schedule_val);
    let slippage_model = parse_slippage_model(
        &exec_spec.slippage_model,
        exec_spec.impact_bps,
        exec_spec.adv_floor,
    )?;

    let (cutoff_date, cutoff_micros): (Option<NaiveDate>, Option<u64>) = match lab.epoch_snapshot()
    {
        Some((ts, _)) => {
            let last_micros = ts.micros().saturating_sub(1);
            let nd = chrono::DateTime::from_timestamp_micros(last_micros as i64)
                .map(|dt| dt.date_naive());
            (nd, Some(ts.micros()))
        }
        None => (None, None),
    };

    if let Some((ws, we)) = req.window {
        if ws > we {
            return Err(invalid_arg("window start must be <= end"));
        }
        if let Some(c) = cutoff_date
            && we > c
        {
            return Err(LabError::Lookahead {
                detail: format!(
                    "run_pseudo_prod window end {} exceeds lab.cutoff ({})",
                    we.format("%Y-%m-%d"),
                    c.format("%Y-%m-%d")
                ),
            });
        }
    }

    let (fit_window_range, fit_end_opt, fit_win_iso): (
        Option<DateRange>,
        Option<NaiveDate>,
        Option<(String, String)>,
    ) = match req.fit_window {
        Some((fs, fe)) => {
            let dr = naive_window_to_date_range((fs, fe), "fit_window")?;
            (
                Some(dr),
                Some(fe),
                Some((
                    fs.format("%Y-%m-%d").to_string(),
                    fe.format("%Y-%m-%d").to_string(),
                )),
            )
        }
        None => (None, None, None),
    };

    let want_adv = exec_spec.adv_field.is_some()
        || matches!(slippage_model, NavSlippageModel::SqrtImpact { .. });
    let adv_expr_str = exec_spec
        .adv_field
        .clone()
        .unwrap_or_else(|| "amount".to_string());
    let exec_field_owned = exec_field.to_string();
    let want_tradable = exec_spec.tradable;
    let want_limit_cols = want_tradable && eff_limit_rule != LimitRule::None;
    let want_vwap_hl = want_tradable
        && exec_field_owned == "vwap"
        && matches!(eff_limit_rule, LimitRule::CnCbPit | LimitRule::CnAsharePit);
    let mult_field_opt: Option<String> = match &exec_spec.contract_multiplier {
        Some(ContractMultiplierSpec::Field(f)) => Some(f.clone()),
        _ => None,
    };

    let cap = lab.budget_max_bytes().unwrap_or(8_589_934_592);
    let eff_threads = req.max_threads.or_else(|| lab.budget_max_threads());

    let mut req_items: Vec<(String, String)> =
        vec![("__pp_close".to_string(), "close".to_string())];
    if exec_field_owned != "close" {
        req_items.push(("__pp_exec".to_string(), exec_field_owned.clone()));
    }
    let px_raw =
        eval_raw_factor_matrix_many(lab, &req_items, "long", None, None, "CN", cap, eff_threads)?;
    if !px_raw.failures.is_empty() {
        return Err(invalid_arg(format!(
            "run_pseudo_prod failed loading price panel(s): {:?}",
            px_raw.failures
        )));
    }
    if px_raw.dates.is_empty() || px_raw.codes.is_empty() {
        return Err(invalid_arg("run_pseudo_prod price panel is empty"));
    }

    let n_dates = px_raw.dates.len();
    let n_syms = px_raw.codes.len();
    let mut sym_order: Vec<usize> = (0..n_syms).collect();
    sym_order.sort_by(|&a, &b| px_raw.codes.get(a).cmp(&px_raw.codes.get(b)));
    let canon_symbols: Vec<String> = sym_order
        .iter()
        .filter_map(|&i| px_raw.codes.get(i).cloned())
        .collect();

    let raw_close = px_raw
        .values
        .iter()
        .find(|(k, _)| k == "__pp_close")
        .map(|(_, v)| v.as_slice())
        .ok_or_else(|| {
            LabError::Internal("run_pseudo_prod missing evaluated close panel".into())
        })?;
    let raw_exec = if exec_field_owned == "close" {
        raw_close
    } else {
        px_raw
            .values
            .iter()
            .find(|(k, _)| k == "__pp_exec")
            .map(|(_, v)| v.as_slice())
            .ok_or_else(|| {
                LabError::Internal(format!(
                    "run_pseudo_prod missing evaluated {exec_field_owned:?} panel"
                ))
            })?
    };

    let mut close_mat = vec![f64::NAN; n_dates * n_syms];
    let mut exec_mat = vec![f64::NAN; n_dates * n_syms];
    for (t, (dst_c, dst_e)) in close_mat
        .chunks_exact_mut(n_syms)
        .zip(exec_mat.chunks_exact_mut(n_syms))
        .enumerate()
    {
        let off = t * n_syms;
        for (cj, &orig_j) in sym_order.iter().enumerate() {
            if let (Some(dc), Some(&rc)) = (dst_c.get_mut(cj), raw_close.get(off + orig_j)) {
                *dc = rc;
            }
            if let (Some(de), Some(&re)) = (dst_e.get_mut(cj), raw_exec.get(off + orig_j)) {
                *de = re;
            }
        }
    }

    let all_dates = px_raw.dates;
    let load_optional_panel = |lg: &mut AlfarsLab, key: &str, expr: &str| -> Option<Vec<f64>> {
        let items = vec![(key.to_string(), expr.to_string())];
        let raw_opt =
            eval_raw_factor_matrix_many(lg, &items, "long", None, None, "CN", cap, eff_threads)
                .ok()?;
        if raw_opt.dates.is_empty() || raw_opt.codes.is_empty() {
            return None;
        }
        let (_, vals) = raw_opt.values.iter().find(|(k, _)| k == key)?;
        Some(align_raw_batch_matrix(
            &raw_opt.dates,
            &raw_opt.codes,
            vals,
            &all_dates,
            &canon_symbols,
        ))
    };

    let mult_field_panel = match mult_field_opt.as_deref() {
        Some(fname) => {
            let loaded = load_optional_panel(lab, "__pp_mult", fname);
            if loaded.is_none() {
                return Err(invalid_arg(format!(
                    "contract_multiplier field {fname:?} not found in panel"
                )));
            }
            loaded
        }
        None => None,
    };

    let opt_panels = PseudoProdOptionalPanels {
        vol: want_tradable
            .then(|| load_optional_panel(lab, "__pp_vol", "volume"))
            .flatten(),
        adv: want_adv
            .then(|| load_optional_panel(lab, "__pp_adv", &adv_expr_str))
            .flatten(),
        trad: want_tradable
            .then(|| load_optional_panel(lab, "__pp_trad", "tradable"))
            .flatten(),
        susp: want_tradable
            .then(|| load_optional_panel(lab, "__pp_susp", "suspended"))
            .flatten(),
        up_limit: want_limit_cols
            .then(|| load_optional_panel(lab, "__pp_up_lim", "up_limit"))
            .flatten(),
        down_limit: want_limit_cols
            .then(|| load_optional_panel(lab, "__pp_dn_lim", "down_limit"))
            .flatten(),
        low: want_vwap_hl
            .then(|| load_optional_panel(lab, "__pp_low", "low"))
            .flatten(),
        high: want_vwap_hl
            .then(|| load_optional_panel(lab, "__pp_high", "high"))
            .flatten(),
        mult_field: mult_field_panel,
    };

    let mult_vec: Option<Vec<f64>> = resolve_contract_multipliers(
        &exec_spec.contract_multiplier,
        &canon_symbols,
        opt_panels.mult_field.as_deref(),
    )
    .map_err(invalid_arg)?;
    let mult_at = |i: usize| -> f64 {
        mult_vec
            .as_ref()
            .and_then(|v| v.get(i).copied())
            .unwrap_or(1.0)
    };

    let n_all_dates = all_dates.len();
    let extra_lag = exec_spec.extra_lag_sessions;
    let min_exec_idx = 1_usize.saturating_add(extra_lag);
    if n_all_dates <= min_exec_idx {
        return Err(invalid_arg(format!(
            "run_pseudo_prod requires at least {} trading sessions (extra_lag_sessions={extra_lag})",
            min_exec_idx + 1
        )));
    }

    let mut win_start_idx: usize = match req.window {
        Some((ws, _)) => {
            let ws_core = naive_date_to_temporal(ws)?;
            all_dates
                .iter()
                .position(|d| *d >= TradingDate::from(ws_core))
                .ok_or_else(|| invalid_arg("run_pseudo_prod window contains no trading sessions"))?
        }
        None => match fit_end_opt {
            Some(fe) => {
                let fe_core = naive_date_to_temporal(fe)?;
                all_dates
                    .iter()
                    .position(|d| *d > TradingDate::from(fe_core))
                    .ok_or_else(|| {
                        invalid_arg("run_pseudo_prod has no trading sessions after fit_window end")
                    })?
            }
            None => min_exec_idx,
        },
    };
    let mut win_end_idx: usize = match req.window {
        Some((_, we)) => {
            let we_core = naive_date_to_temporal(we)?;
            all_dates
                .iter()
                .rposition(|d| *d <= TradingDate::from(we_core))
                .ok_or_else(|| invalid_arg("run_pseudo_prod window contains no trading sessions"))?
        }
        None => n_all_dates - 1,
    };
    if let Some(c) = cutoff_date {
        let c_core = naive_date_to_temporal(c)?;
        if let Some(c_idx) = all_dates
            .iter()
            .rposition(|d| *d <= TradingDate::from(c_core))
        {
            win_end_idx = win_end_idx.min(c_idx);
        } else {
            return Err(invalid_arg(
                "run_pseudo_prod has no trading sessions <= lab.cutoff",
            ));
        }
    }
    if win_start_idx < min_exec_idx {
        if win_end_idx >= min_exec_idx {
            win_start_idx = min_exec_idx;
        } else {
            return Err(invalid_arg(format!(
                "run_pseudo_prod requires at least {min_exec_idx} prior session(s) before window[0] for causal as_of (extra_lag_sessions={extra_lag})"
            )));
        }
    }
    if win_start_idx > win_end_idx {
        return Err(invalid_arg(
            "run_pseudo_prod resolved empty execution window",
        ));
    }

    let routing_panel: Option<Vec<Option<String>>> = if intraday_mode.is_some() {
        extract_routing_symbol_panel(
            req.routing_table.as_ref(),
            req.matching_symbol_field.as_deref(),
            &all_dates,
            &canon_symbols,
            cutoff_date,
        )?
    } else {
        None
    };

    let intraday_index: Option<IntradayMatchIndex> =
        if let (Some(mode), Some((primary_ts, trades_ts))) =
            (intraday_mode, req.intraday_sources.as_ref())
        {
            let eff_cutoff_date: Date = match cutoff_date {
                Some(c) => naive_date_to_temporal(c)?,
                None => {
                    let last = all_dates
                        .last()
                        .copied()
                        .ok_or_else(|| invalid_arg("run_pseudo_prod has no trading sessions"))?;
                    Date::try_from(last).map_err(|_| {
                        invalid_arg("run_pseudo_prod last trading date out of range")
                    })?
                }
            };
            let mut target_sym_set: HashSet<String> = canon_symbols.iter().cloned().collect();
            if let Some(ref rpanel) = routing_panel {
                for sym in rpanel.iter().flatten() {
                    target_sym_set.insert(sym.clone());
                }
            }
            let idx = load_intraday_match_index(
                mode,
                primary_ts,
                trades_ts.as_ref(),
                eff_cutoff_date,
                Some(&target_sym_set),
                None,
            )?;
            Some(idx)
        } else {
            None
        };

    let mut intraday_attr: Option<IntradayExecutionAttribution> =
        intraday_index
            .as_ref()
            .map(|_| IntradayExecutionAttribution {
                fill_rate: 1.0,
                unfilled_ratio: 0.0,
                ..Default::default()
            });

    let pipe_opt = req.optimizer.as_ref();
    let opt_allows_short = pipe_opt.is_some_and(|o| {
        matches!(
            o.spec.mode,
            PortfolioMode::MarketNeutral | PortfolioMode::Signed
        )
    });
    let drift_band_opt = pipe_opt.and_then(|o| o.spec.drift_band);
    let max_hold_days_opt = pipe_opt.and_then(|o| o.spec.max_hold_days);
    let opt_disq_policy = pipe_opt
        .map(|o| o.spec.disqualified_policy)
        .unwrap_or(DisqualifiedPolicy::ForceExit);
    let use_drift_trigger =
        drift_band_opt.is_some_and(|db| db > 0.0) || max_hold_days_opt.is_some();
    let cache_eligible = pipe_opt.is_none_or(|opt| {
        opt.spec.rebalance_every <= 1
            && opt.spec.turnover_l1 == 0.0
            && opt.spec.turnover_l2 == 0.0
            && opt.spec.max_turnover_1way.is_none()
            && opt.spec.disqualified_policy != DisqualifiedPolicy::Hold
            && opt.spec.ramp_daily_deploy >= 1.0
            && opt.spec.drift_band.is_none()
            && opt.spec.max_hold_days.is_none()
    });
    let eff_opt_for_hoist: Option<PipelineBookConfig> = match pipe_opt {
        Some(opt_spec)
            if opt_spec.spec.rebalance_every > 1 && opt_spec.spec.rebalance_anchor.is_none() =>
        {
            let anchor_idx = win_start_idx.saturating_sub(extra_lag);
            let anchor_date = all_dates.get(anchor_idx).ok_or_else(|| {
                LabError::Internal("run_pseudo_prod failed resolving cadence anchor date".into())
            })?;
            let mut cloned = opt_spec.clone();
            cloned.spec.rebalance_anchor = Some(format_trading_ymd(*anchor_date));
            Some(cloned)
        }
        other => other.cloned(),
    };

    let win_start_iso = all_dates
        .get(win_start_idx)
        .map(|d| format_trading_ymd(*d))
        .unwrap_or_default();
    let win_end_iso = all_dates
        .get(win_end_idx)
        .map(|d| format_trading_ymd(*d))
        .unwrap_or_default();
    let cache_key: Option<PseudoProdCacheKey> = if cache_eligible
        && let Some(ref cc) = req.cache_context
        && let Some(ref fp) = cc.signal_opt_fp
    {
        Some(PseudoProdCacheKey {
            lab_instance_id: cc.lab_instance_id,
            mem_table_gen: cc.mem_table_gen,
            cutoff_micros,
            data_range: cc.data_range,
            default_mask: cc.default_mask.clone(),
            univ_digest: cc.univ_digest.clone(),
            signal_opt_fp: fp.clone(),
            fit_win_iso,
            win_start_iso,
            win_end_iso,
            extra_lag,
            refit_mode: req.refit_mode.as_str().to_string(),
        })
    } else {
        None
    };

    let cached_targets: Option<Arc<PseudoProdTargetCacheEntry>> = cache_key
        .as_ref()
        .and_then(pseudo_prod_cache_get)
        .filter(|e| e.symbols == canon_symbols);

    let hoisted_ctx: Option<HoistedLiveContext> = if cached_targets.is_none() {
        Some(build_hoisted_live_context_pure(
            lab,
            spec,
            &req.external_factors,
            eff_opt_for_hoist,
            None,
            req.default_mask.as_deref(),
            req.max_threads,
        )?)
    } else {
        None
    };

    let sym_to_idx: HashMap<&str, usize> = canon_symbols
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let ctx_to_canon: Vec<Option<usize>> = hoisted_ctx
        .as_ref()
        .map(|ctx| {
            ctx.codes
                .iter()
                .map(|c| sym_to_idx.get(c.as_str()).copied())
                .collect()
        })
        .unwrap_or_default();
    let ctx_date_to_idx: HashMap<TradingDate, usize> = hoisted_ctx
        .as_ref()
        .map(|ctx| {
            ctx.dates
                .iter()
                .copied()
                .enumerate()
                .map(|(i, d)| (d, i))
                .collect()
        })
        .unwrap_or_default();

    let def_fee = default_fee_for_schedule(exec_spec.fee_schedule.as_deref());
    let base_cost = MatrixCostDecl {
        buy_fee: exec_spec.buy_fee.or(exec_spec.fee).unwrap_or(def_fee),
        sell_fee: exec_spec.sell_fee.or(exec_spec.fee).unwrap_or(def_fee),
        buy_slippage: exec_spec.buy_slippage.or(exec_spec.slippage).unwrap_or(0.0),
        sell_slippage: exec_spec
            .sell_slippage
            .or(exec_spec.slippage)
            .unwrap_or(0.0),
    };
    let daily_costs = resolve_daily_costs(&all_dates, &base_cost, fee_schedule_val);

    let eff_lot_size: Option<usize> = exec_spec.lot_size.filter(|&l| l > 0).map(|l| l as usize);
    let n_window_days = win_end_idx - win_start_idx + 1;

    let mut out_dates: Vec<String> = Vec::with_capacity(n_window_days);
    let mut out_nav: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_daily_returns: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_cash: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_cash_ratio: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_turnover_1way: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_turnover_2way: Vec<f64> = Vec::with_capacity(n_window_days);
    let mut out_realized_weights: Vec<f64> = Vec::with_capacity(n_window_days * n_syms);
    let mut out_target_weights: Vec<f64> = Vec::with_capacity(n_window_days * n_syms);
    let mut out_signals: Vec<f64> = Vec::with_capacity(n_window_days * n_syms);
    let mut out_solver_statuses: Vec<String> = Vec::with_capacity(n_window_days);
    let mut cache_day_caps: Vec<Option<Vec<f64>>> =
        if cached_targets.is_none() && cache_key.is_some() {
            Vec::with_capacity(n_window_days)
        } else {
            Vec::new()
        };

    let mut shares = vec![0.0_f64; n_syms];
    let mut held_contract: Vec<Option<String>> = vec![None; n_syms];
    let mut cash = req.initial_cash;
    let mut prev_nav = req.initial_cash;
    let mut bankrupt = false;
    let mut last_valid_close = vec![f64::NAN; n_syms];
    for t in 0..win_start_idx {
        if let Some(row) = close_mat.get(t * n_syms..(t + 1) * n_syms) {
            for (lvc, &p) in last_valid_close.iter_mut().zip(row.iter()) {
                if p.is_finite() && p > 0.0 {
                    *lvc = p;
                }
            }
        }
    }

    let mut drift_has_rebalanced = false;
    let mut drift_days_since_rebalance: usize = 0;
    let mut drift_prev_eligible: Vec<bool> = vec![false; n_syms];
    let mut prev_vals = vec![0.0_f64; n_syms];
    let mut prev_weights = vec![0.0_f64; n_syms];
    let mut exec_cur_vals = vec![0.0_f64; n_syms];
    let mut exec_cur_weights = vec![0.0_f64; n_syms];
    let mut target_vals = vec![0.0_f64; n_syms];
    let mut eod_vals = vec![0.0_f64; n_syms];
    let mut eod_weights = vec![0.0_f64; n_syms];
    for (day_step, t_exec) in (win_start_idx..=win_end_idx).enumerate() {
        let prev_idx = t_exec - 1;
        let as_of_idx = t_exec - 1 - extra_lag;
        let prev_off = prev_idx * n_syms;
        let exec_off = t_exec * n_syms;
        let as_of_date = all_dates
            .get(as_of_idx)
            .ok_or_else(|| LabError::Internal("run_pseudo_prod as_of_idx out of bounds".into()))?;
        let exec_date = all_dates
            .get(t_exec)
            .ok_or_else(|| LabError::Internal("run_pseudo_prod t_exec out of bounds".into()))?;
        let as_of_str = format_trading_ymd(*as_of_date);
        let exec_date_str = format_trading_ymd(*exec_date);
        let exec_ymd: i64 = exec_date_str.replace('-', "").parse::<i64>().unwrap_or(0);

        if use_drift_trigger && drift_has_rebalanced {
            drift_days_since_rebalance = drift_days_since_rebalance.saturating_add(1);
        }

        let mut px_prev = vec![0.0_f64; n_syms];
        let prev_close_slice = close_mat.get(prev_off..prev_off + n_syms).ok_or_else(|| {
            LabError::Internal("run_pseudo_prod prev close row out of bounds".into())
        })?;
        for ((&raw_c, lvc), px_dst) in prev_close_slice
            .iter()
            .zip(last_valid_close.iter_mut())
            .zip(px_prev.iter_mut())
        {
            let p = if raw_c.is_finite() && raw_c > 0.0 {
                *lvc = raw_c;
                raw_c
            } else if lvc.is_finite() && *lvc > 0.0 {
                *lvc
            } else {
                0.0
            };
            *px_dst = p;
        }
        let _prev_val: ValuationSummary = mark_to_market_into(
            cash,
            &shares,
            prev_close_slice,
            Some(&last_valid_close),
            mult_vec.as_deref(),
            true,
            &mut prev_vals,
            &mut prev_weights,
        )
        .map_err(|e| {
            LabError::Internal(format!(
                "run_pseudo_prod pre-decision valuation failed: {e}"
            ))
        })?;
        let cur_w_canon: Vec<f64> = if use_drift_trigger {
            prev_weights.clone()
        } else {
            Vec::new()
        };

        let (day_signal, day_target_w, day_caps, day_status) = if let Some(ref cached) =
            cached_targets
        {
            let c_off = day_step * n_syms;
            let sig = cached
                .signals
                .get(c_off..c_off + n_syms)
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![f64::NAN; n_syms]);
            let tw = cached
                .target_weights
                .get(c_off..c_off + n_syms)
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![0.0; n_syms]);
            let caps = cached.day_caps.get(day_step).cloned().flatten();
            let st = cached
                .solver_statuses
                .get(day_step)
                .cloned()
                .unwrap_or_else(|| "signal_only".to_string());
            (sig, tw, caps, st)
        } else {
            let ctx = hoisted_ctx.as_ref().ok_or_else(|| {
                LabError::Internal("run_pseudo_prod missing hoisted live context".into())
            })?;
            let ctx_as_of_idx = ctx_date_to_idx
                .get(as_of_date)
                .copied()
                .unwrap_or(as_of_idx);
            let mut cur_w_raw = vec![0.0_f64; ctx.codes.len()];
            for (dst, &canon_opt) in cur_w_raw.iter_mut().zip(ctx_to_canon.iter()) {
                if let Some(ci) = canon_opt {
                    *dst = prev_weights.get(ci).copied().unwrap_or(0.0);
                }
            }
            let step = evaluate_live_step_from_hoisted(
                lab,
                ctx,
                ctx_as_of_idx,
                &as_of_str,
                fit_window_range,
                Some(&cur_w_raw),
                req.refit_mode,
                true,
            )?;
            let live = step.pred;

            let mut day_signal = vec![f64::NAN; n_syms];
            let mut day_target_w = vec![0.0_f64; n_syms];
            let mut day_caps: Option<Vec<f64>> = live
                .max_weight_caps
                .as_ref()
                .map(|_| vec![f64::INFINITY; n_syms]);
            let mut day_eligible = vec![false; n_syms];
            let mut day_eff_mask: Option<Vec<bool>> =
                step.eff_mask_row.as_ref().map(|_| vec![false; n_syms]);

            for (li, sym) in live.symbols.iter().enumerate() {
                if let Some(&ci) = sym_to_idx.get(sym.as_str()) {
                    if let (Some(dst), Some(&sv)) = (day_signal.get_mut(ci), live.signal.get(li)) {
                        *dst = sv;
                    }
                    if let Some(ref tw) = live.target_weights
                        && let (Some(dst), Some(&w)) = (day_target_w.get_mut(ci), tw.get(li))
                    {
                        *dst = if w.is_finite() { w } else { 0.0 };
                    }
                    if let (Some(src_caps), Some(dst_caps)) =
                        (live.max_weight_caps.as_ref(), day_caps.as_mut())
                        && let (Some(dst), Some(&cv)) = (dst_caps.get_mut(ci), src_caps.get(li))
                    {
                        *dst = cv;
                    }
                    if let Some(ref em) = step.eligible_mask
                        && let (Some(dst), Some(&ev)) = (day_eligible.get_mut(ci), em.get(li))
                    {
                        *dst = ev;
                    }
                    if let (Some(src_m), Some(dst_m)) =
                        (step.eff_mask_row.as_ref(), day_eff_mask.as_mut())
                        && let (Some(dst), Some(&mv)) = (dst_m.get_mut(ci), src_m.get(li))
                    {
                        *dst = mv;
                    }
                }
            }
            if live.target_weights.is_none() {
                let pos_sum: f64 = day_signal
                    .iter()
                    .filter(|v| v.is_finite() && **v > 0.0)
                    .sum();
                if pos_sum > 1e-12 {
                    for (&sig_v, tw_dst) in day_signal.iter().zip(day_target_w.iter_mut()) {
                        if sig_v.is_finite() && sig_v > 0.0 {
                            *tw_dst = sig_v / pos_sum;
                        }
                    }
                } else {
                    let n_fin = day_signal.iter().filter(|v| v.is_finite()).count();
                    if n_fin > 0 {
                        let w = 1.0 / (n_fin as f64);
                        for (&sig_v, tw_dst) in day_signal.iter().zip(day_target_w.iter_mut()) {
                            if sig_v.is_finite() {
                                *tw_dst = w;
                            }
                        }
                    }
                }
            }
            let day_status = live
                .solver_status
                .unwrap_or_else(|| "signal_only".to_string());
            let (day_target_w, day_status) = if use_drift_trigger
                && !matches!(
                    day_status.as_str(),
                    "warmup_cov"
                        | "no_eligible"
                        | "hold_off_cadence"
                        | "hard_exit_off_cadence"
                        | "skipped_no_signal"
                        | "skipped_empty"
                        | "empty"
                ) {
                let should_rebalance = should_rebalance_hysteresis(&RebalanceHysteresisInput {
                    candidate_weights: &day_target_w,
                    reference_weights: &cur_w_canon,
                    has_rebalanced: drift_has_rebalanced,
                    prev_eligible: &drift_prev_eligible,
                    cur_eligible: &day_eligible,
                    drift_band: drift_band_opt,
                    max_hold_days: max_hold_days_opt,
                    days_since_rebalance: drift_days_since_rebalance,
                });
                if should_rebalance {
                    drift_has_rebalanced = true;
                    drift_days_since_rebalance = 0;
                    drift_prev_eligible = day_eligible;
                    (day_target_w, day_status)
                } else {
                    let (hold_w, hard_exit) = apply_off_rebalance_hard_exits(
                        &cur_w_canon,
                        day_caps.as_deref().unwrap_or(&[]),
                        day_eff_mask.as_deref(),
                        opt_disq_policy,
                        None,
                    );
                    let hold_status = if hard_exit {
                        "hard_exit_off_cadence".to_string()
                    } else {
                        "hold_off_cadence".to_string()
                    };
                    (hold_w, hold_status)
                }
            } else {
                (day_target_w, day_status)
            };
            if cache_key.is_some() {
                cache_day_caps.push(day_caps.clone());
            }
            (day_signal, day_target_w, day_caps, day_status)
        };

        let day_routing: Option<&[Option<String>]> = routing_panel
            .as_ref()
            .and_then(|rp| rp.get(exec_off..exec_off + n_syms));
        let has_contract_roll = day_routing.is_some_and(|day_r| {
            shares.iter().enumerate().any(|(i, &sh)| {
                sh.abs() > 1e-12
                    && held_contract.get(i).and_then(|h| h.as_deref())
                        != day_r.get(i).and_then(|r| r.as_deref())
            })
        });

        let day_allow_short = opt_allows_short
            || day_target_w.iter().any(|&w| w < -FULL_EXIT_WEIGHT_EPS)
            || shares.iter().any(|&s| s < -FULL_EXIT_WEIGHT_EPS);

        let skip_settlement = bankrupt
            || (!has_contract_roll
                && matches!(day_status.as_str(), "hold_off_cadence" | "no_eligible"));
        let traded_notional: f64 = if skip_settlement {
            0.0
        } else {
            let exec_px_slice = exec_mat.get(exec_off..exec_off + n_syms).ok_or_else(|| {
                LabError::Internal("run_pseudo_prod exec row out of bounds".into())
            })?;
            let vol_row_opt = opt_panels
                .vol
                .as_ref()
                .and_then(|vm| vm.get(exec_off..exec_off + n_syms));
            let adv_row_opt = opt_panels
                .adv
                .as_ref()
                .and_then(|am| am.get(exec_off..exec_off + n_syms));
            let trad_row_opt = opt_panels
                .trad
                .as_ref()
                .and_then(|tm| tm.get(exec_off..exec_off + n_syms));
            let susp_row_opt = opt_panels
                .susp
                .as_ref()
                .and_then(|sm| sm.get(exec_off..exec_off + n_syms));
            let up_row_opt = opt_panels
                .up_limit
                .as_ref()
                .and_then(|um| um.get(exec_off..exec_off + n_syms));
            let dn_row_opt = opt_panels
                .down_limit
                .as_ref()
                .and_then(|dm| dm.get(exec_off..exec_off + n_syms));
            let low_row_opt = opt_panels
                .low
                .as_ref()
                .and_then(|lm| lm.get(exec_off..exec_off + n_syms));
            let high_row_opt = opt_panels
                .high
                .as_ref()
                .and_then(|hm| hm.get(exec_off..exec_off + n_syms));

            let panel_exec_kind = match exec_field {
                "open" => PanelExecutionPriceKind::Open,
                "close" => PanelExecutionPriceKind::Close,
                _ => PanelExecutionPriceKind::Vwap,
            };
            let day_states = if exec_spec.tradable {
                evaluate_panel_tradability(&PanelTradabilityInput {
                    n_dates: 1,
                    n_assets: n_syms,
                    date_ymds: &[exec_ymd],
                    symbols: &canon_symbols,
                    close: None,
                    exec_price: exec_px_slice,
                    raw_exec_price: Some(exec_px_slice),
                    volume: vol_row_opt,
                    is_suspended: susp_row_opt,
                    tradable_flag: trad_row_opt,
                    up_limit: up_row_opt,
                    down_limit: dn_row_opt,
                    prev_close: Some(&px_prev),
                    high: high_row_opt,
                    low: low_row_opt,
                    execution_kind: panel_exec_kind,
                    effective_limit_rule: eff_limit_rule,
                    vwap_fallback_to_exec: true,
                })
                .ok_or_else(|| {
                    LabError::Internal("run_pseudo_prod panel tradability shape mismatch".into())
                })?
            } else {
                exec_px_slice
                    .iter()
                    .map(|&px| {
                        if px.is_finite() && px > 0.0 {
                            TradableState::Normal
                        } else {
                            TradableState::Suspended
                        }
                    })
                    .collect()
            };
            let can_buy: Vec<bool> = day_states
                .iter()
                .copied()
                .map(tradable_state_can_buy)
                .collect();
            let can_sell: Vec<bool> = day_states
                .iter()
                .copied()
                .map(tradable_state_can_sell)
                .collect();
            let exec_val: ValuationSummary = mark_to_market_into(
                cash,
                &shares,
                exec_px_slice,
                Some(&last_valid_close),
                mult_vec.as_deref(),
                day_allow_short,
                &mut exec_cur_vals,
                &mut exec_cur_weights,
            )
            .map_err(|e| {
                LabError::Internal(format!(
                    "run_pseudo_prod pre-execution valuation failed: {e}"
                ))
            })?;
            let exec_eq_raw = exec_val.nav;
            if day_allow_short && exec_eq_raw <= 0.0 {
                bankrupt = true;
                shares.fill(0.0);
                held_contract.fill(None);
                cash = 0.0;
                0.0
            } else {
                let exec_eq = exec_eq_raw.max(1e-12);

                let _dz: DeadzoneSummary = apply_weight_deadzone_into(
                    exec_eq,
                    &exec_cur_vals,
                    &exec_cur_weights,
                    &day_target_w,
                    exec_spec.min_trade_delta,
                    day_allow_short,
                    Some(exec_px_slice),
                    &mut target_vals,
                )
                .map_err(|e| LabError::Internal(format!("run_pseudo_prod deadzone failed: {e}")))?;

                let max_vals: Option<Vec<f64>> = day_caps.as_ref().map(|caps| {
                    caps.iter()
                        .map(|&c| {
                            if c.is_finite() {
                                (c.max(0.0)) * exec_eq
                            } else {
                                f64::INFINITY
                            }
                        })
                        .collect()
                });

                let cost_t = daily_costs
                    .as_ref()
                    .and_then(|dc| dc.get(t_exec))
                    .copied()
                    .unwrap_or(base_cost);
                let exec_civil = Date::try_from(*exec_date)
                    .map_err(|_| invalid_arg("run_pseudo_prod exec_date out of range"))?;
                let split = resolve_commission_and_extra_rates(
                    exec_civil,
                    &base_cost,
                    fee_schedule_val,
                    None,
                    None,
                );
                let fee_params = NavFeeParams::from_commission_and_extra(
                    split,
                    exec_spec.min_commission,
                    slippage_model,
                );

                let unit_px: Vec<f64> = exec_px_slice
                    .iter()
                    .enumerate()
                    .map(|(i, &px)| px * mult_at(i))
                    .collect();

                if let Some(ref idx) = intraday_index {
                    let buy_stat_extra =
                        (split.buy_extra_rate - base_cost.buy_slippage.max(0.0)).max(0.0);
                    let sell_stat_extra =
                        (split.sell_extra_rate - base_cost.sell_slippage.max(0.0)).max(0.0);
                    let day_res = execute_intraday_rebalance_step_with_options(
                        idx,
                        IntradayDayExecutionRequest {
                            exec_date: exec_civil,
                            symbols: &canon_symbols,
                            shares: &mut shares,
                            cash,
                            target_vals: &target_vals,
                            fallback_exec_px: exec_px_slice,
                            can_buy: &can_buy,
                            can_sell: &can_sell,
                            buy_fee_rate: cost_t.buy_fee,
                            sell_fee_rate: cost_t.sell_fee,
                            lot_size: eff_lot_size.map(|l| l as f64),
                            lot_rounding: lot_rounding_policy,
                            sell_before_buy: req.sell_before_buy,
                            max_vals: max_vals.as_deref(),
                            exec_field,
                        },
                        IntradayStepOptions {
                            allow_short: day_allow_short,
                            contract_multipliers: mult_vec.as_deref(),
                            min_commission: exec_spec.min_commission,
                            buy_commission_rate: Some(split.buy_commission_rate),
                            sell_commission_rate: Some(split.sell_commission_rate),
                            buy_extra_rate: buy_stat_extra,
                            sell_extra_rate: sell_stat_extra,
                            routing_symbols: day_routing,
                            held_contract: day_routing.map(|_| held_contract.as_mut_slice()),
                        },
                    )?;
                    cash = day_res.new_cash;
                    if let Some(ref mut acc) = intraday_attr {
                        merge_attribution(acc, &day_res.attribution);
                    }
                    day_res.total_traded_notional
                } else if day_allow_short {
                    if let Some(lot) = eff_lot_size {
                        let settled = settle_signed_lot_rebalance_step(
                            &mut shares,
                            &unit_px,
                            &target_vals,
                            &can_buy,
                            &can_sell,
                            cash,
                            fee_params,
                            lot,
                            adv_row_opt,
                            lot_rounding_policy,
                        );
                        cash = settled.new_cash;
                        settled.total_traded
                    } else {
                        let mut old_vals = vec![0.0_f64; n_syms];
                        for ((&upx, &sh), ov_dst) in
                            unit_px.iter().zip(shares.iter()).zip(old_vals.iter_mut())
                        {
                            if upx.is_finite() && upx > 0.0 && sh.abs() > 1e-12 {
                                *ov_dst = sh * upx;
                            }
                        }
                        let settled = settle_signed_continuous_rebalance(
                            &mut shares,
                            &unit_px,
                            &old_vals,
                            &target_vals,
                            &can_buy,
                            &can_sell,
                            cash,
                            fee_params,
                            adv_row_opt,
                        );
                        cash = settled.new_cash;
                        settled.total_traded
                    }
                } else if let Some(lot) = eff_lot_size {
                    let settled = settle_lot_rebalance_step_with_fees(
                        &mut shares,
                        &unit_px,
                        &target_vals,
                        &can_buy,
                        &can_sell,
                        cash,
                        fee_params,
                        lot,
                        adv_row_opt,
                        lot_rounding_policy,
                        max_vals.as_deref(),
                        req.sell_before_buy,
                    );
                    cash = settled.new_cash;
                    settled.total_traded
                } else {
                    let mut old_vals = vec![0.0_f64; n_syms];
                    for ((&upx, &sh), ov_dst) in
                        unit_px.iter().zip(shares.iter()).zip(old_vals.iter_mut())
                    {
                        if upx.is_finite() && upx > 0.0 && sh > 1e-12 {
                            *ov_dst = sh * upx;
                        }
                    }
                    let settled = settle_continuous_rebalance_with_fees(
                        &old_vals,
                        &target_vals,
                        &can_buy,
                        &can_sell,
                        cash,
                        fee_params,
                        adv_row_opt,
                        req.sell_before_buy,
                    );
                    for ((&upx, &nv), sh_dst) in unit_px
                        .iter()
                        .zip(settled.new_vals.iter())
                        .zip(shares.iter_mut())
                    {
                        if upx.is_finite() && upx > 0.0 {
                            *sh_dst = (nv / upx).max(0.0);
                            if *sh_dst < 1e-12 {
                                *sh_dst = 0.0;
                            }
                        }
                    }
                    cash = settled.new_cash;
                    settled.total_traded
                }
            }
        };

        let tv_2way = if prev_nav > 1e-12 {
            traded_notional / prev_nav
        } else {
            0.0
        };
        let tv_1way = 0.5 * tv_2way;

        let close_t_slice = close_mat
            .get(exec_off..exec_off + n_syms)
            .ok_or_else(|| LabError::Internal("run_pseudo_prod close row out of bounds".into()))?;
        for (&c, lvc) in close_t_slice.iter().zip(last_valid_close.iter_mut()) {
            if c.is_finite() && c > 0.0 {
                *lvc = c;
            }
        }
        let (eod_nav, cash_ratio_t) = if bankrupt {
            eod_weights.fill(0.0);
            (0.0, 0.0)
        } else {
            let eod_val: ValuationSummary = mark_to_market_into(
                cash,
                &shares,
                close_t_slice,
                Some(&last_valid_close),
                mult_vec.as_deref(),
                day_allow_short,
                &mut eod_vals,
                &mut eod_weights,
            )
            .map_err(|e| {
                LabError::Internal(format!("run_pseudo_prod EOD valuation failed: {e}"))
            })?;
            if day_allow_short && eod_val.nav <= 0.0 {
                bankrupt = true;
                shares.fill(0.0);
                held_contract.fill(None);
                cash = 0.0;
                eod_weights.fill(0.0);
                (0.0, 0.0)
            } else {
                let cr = if eod_val.nav > 1e-12 {
                    eod_val.cash_ratio
                } else {
                    1.0
                };
                (eod_val.nav, cr)
            }
        };
        let daily_ret = if bankrupt {
            if prev_nav > 1e-12 { -1.0 } else { 0.0 }
        } else if prev_nav > 1e-12 {
            eod_nav / prev_nav - 1.0
        } else {
            0.0
        };

        out_dates.push(exec_date_str);
        out_nav.push(eod_nav);
        out_daily_returns.push(daily_ret);
        out_cash.push(cash);
        out_cash_ratio.push(cash_ratio_t);
        out_turnover_1way.push(tv_1way);
        out_turnover_2way.push(tv_2way);
        out_realized_weights.extend_from_slice(&eod_weights);
        out_target_weights.extend_from_slice(&day_target_w);
        out_signals.extend_from_slice(&day_signal);
        out_solver_statuses.push(day_status);

        prev_nav = eod_nav;
    }

    if cached_targets.is_none()
        && let Some(key) = cache_key
    {
        pseudo_prod_cache_put(
            key,
            Arc::new(PseudoProdTargetCacheEntry {
                symbols: canon_symbols.clone(),
                signals: out_signals.clone(),
                target_weights: out_target_weights.clone(),
                solver_statuses: out_solver_statuses.clone(),
                day_caps: cache_day_caps,
            }),
        );
    }

    let n_days = out_dates.len();
    let bt_sum = summarize_backtest_series(
        req.initial_cash,
        0,
        &out_daily_returns,
        &out_nav,
        &out_turnover_2way,
        true,
    );
    let avg_daily_turnover_1way = if n_days > 0 {
        out_turnover_1way.iter().sum::<f64>() / (n_days as f64)
    } else {
        0.0
    };
    let avg_cash_ratio = if n_days > 0 {
        out_cash_ratio.iter().sum::<f64>() / (n_days as f64)
    } else {
        0.0
    };
    let final_nav = out_nav.last().copied().unwrap_or(req.initial_cash);

    Ok(PseudoProdOutcome {
        dates: out_dates,
        symbols: canon_symbols,
        matching: req.matching.clone(),
        initial_cash: req.initial_cash,
        nav: out_nav,
        daily_returns: out_daily_returns,
        cash: out_cash,
        cash_ratio: out_cash_ratio,
        turnover_1way: out_turnover_1way,
        realized_weights: out_realized_weights,
        target_weights: out_target_weights,
        signals: out_signals,
        solver_statuses: out_solver_statuses,
        summary_data: PseudoProdSummaryData {
            total_return: bt_sum.total_return,
            ann_return: bt_sum.ann_return,
            ann_vol: bt_sum.ann_vol,
            sharpe: bt_sum.sharpe,
            max_drawdown: bt_sum.max_drawdown,
            avg_daily_turnover_1way,
            final_nav,
            avg_cash_ratio,
            n_days,
            intraday_attribution: intraday_attr,
        },
    })
}
