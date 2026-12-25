//! Explicit-weights execution kernels (`T1` stateless & `T2` stateful),
//! NAV compounding/additive summaries, and signal-to-weight backtest runner.

use std::fs;

use alfars_book::heuristic::{
    HeuristicWeights, SignalAllocation, SignalMatrixView, signal_to_weights,
};
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, TradingDate};
use alfars_diag::performance::{BacktestSummary, summarize_backtest_series};
use alfars_executor::{
    FixedBooksizeAdditive, NavAccountConfig, NavMode, NavSlippageModel, NoExecutionReason,
    RebalanceSchedule, T1CostDecl, T2SizingMode, TradableState, WeightRowState,
    resolve_daily_costs, resolve_limit_rule_for_schedule, run_nav_account_weights,
    serial_matrix_signed_general_writeoff, serial_matrix_t2_slice, t1_nav,
};

use super::market::{
    compute_market_source_fingerprint, decode_states, load_optional_adv_plane,
    load_or_build_market, resolve_market_dataset, select_execution_prices,
};
use super::types::{
    ExplicitExecution, ExplicitMode, ExplicitRebalance, ExplicitSizing, ExplicitTier,
    ExplicitWeightsReport, ExplicitWeightsRequest, MARKET_SCHEMA, RESULT_SCHEMA, atomic_write,
    check_lookahead, default_turnover_convention, enrich_executor_coords,
    explicit_execution_field_name, hash_json, hex, validate,
};
use crate::Sha256Hasher as Sha256;
use crate::error::LabError;
use crate::session::{AlfarsLab, CachedMarket};

/// Fill strictly pre-listing leading-NaN price cells with a neutral sentinel `1.0`
/// only when the instrument has exact zero target weight and `Suspended` state on
/// those days. Any nonzero weight on a missing price fails closed immediately.
type PreparedLongOnlyPrices = (Vec<f64>, Vec<f64>, Vec<f64>);

fn prepare_long_only_prices(
    weights: &[f64],
    close_raw: &[f64],
    exec_raw: &[f64],
    states: &mut [TradableState],
    symbols: &[String],
    n_dates: usize,
    n_assets: usize,
) -> Result<PreparedLongOnlyPrices, LabError> {
    let mut close = close_raw.to_vec();
    let mut exec = exec_raw.to_vec();
    for i in 0..n_assets {
        let sym = symbols.get(i).map_or("?", String::as_str);
        let mut seen_valid = false;
        for t in 0..n_dates {
            let idx = t * n_assets + i;
            if matches!(states[idx], TradableState::OutsideParticipation) && weights[idx] != 0.0 {
                return Err(LabError::Internal(format!(
                    "backtest assigned nonzero weight ({}) to outside-participation cell without tradability state (t={t}, symbol={sym}, asset_index={i})",
                    weights[idx]
                )));
            }
            let c_ok = close[idx].is_finite() && close[idx] > 0.0;
            let x_ok = exec[idx].is_finite() && exec[idx] > 0.0;
            if c_ok && x_ok {
                seen_valid = true;
                continue;
            }
            if !seen_valid {
                if weights[idx] != 0.0 {
                    return Err(LabError::Internal(format!(
                        "backtest assigned nonzero weight ({}) to pre-listing/missing price (t={t}, symbol={sym}, asset_index={i})",
                        weights[idx]
                    )));
                }
                close[idx] = 1.0;
                exec[idx] = 1.0;
                states[idx] = TradableState::Suspended;
            }
        }
    }
    // Lagged close as FixedAtDecision sizing price (t=0 uses close[0] because
    // row 0 is gated by eff_warmup >= 1 and never executes).
    let mut sizing = vec![0.0; n_dates * n_assets];
    for i in 0..n_assets {
        sizing[i] = close[i];
        let mut prev_valid = if close[i].is_finite() && close[i] > 0.0 {
            close[i]
        } else {
            1.0
        };
        for t in 1..n_dates {
            let idx = t * n_assets + i;
            sizing[idx] = prev_valid;
            if close[idx].is_finite() && close[idx] > 0.0 {
                prev_valid = close[idx];
            }
        }
    }
    Ok((close, exec, sizing))
}

pub(super) fn compound_nav(returns: &[f64], booksize: f64) -> Vec<f64> {
    let mut nav = Vec::with_capacity(returns.len());
    let mut level = booksize;
    for r in returns {
        level *= 1.0 + *r;
        nav.push(level);
    }
    nav
}

pub(super) fn additive_nav(returns: &[f64], booksize: f64) -> Vec<f64> {
    let mut nav = Vec::with_capacity(returns.len());
    let mut cum = 0.0;
    for r in returns {
        cum += *r;
        nav.push(booksize * (1.0 + cum));
    }
    nav
}

pub fn summarize_backtest(
    req: &ExplicitWeightsRequest,
    warmup_days: usize,
    returns: &[f64],
    nav: &[f64],
    turnover: &[f64],
    compound: bool,
) -> BacktestSummary {
    let mut summary =
        summarize_backtest_series(req.booksize, warmup_days, returns, nav, turnover, compound);
    if summary.active_days == 0 {
        return summary;
    }
    let n_dates = returns.len();
    let n_assets = req.instruments.len();
    let active_start = warmup_days.min(n_dates);
    let n = summary.active_days;
    for (i, sym) in req.symbols.iter().enumerate() {
        let mean_w = (active_start..n_dates)
            .map(|t| req.weights[t * n_assets + i])
            .sum::<f64>()
            / (n as f64);
        summary
            .holding_share
            .insert(sym.clone(), (mean_w * 10_000.0).round() / 10_000.0);
    }
    summary
}

pub(super) fn execute_kernel(
    req: &ExplicitWeightsRequest,
    resolved: ExplicitMode,
    warmup_days: usize,
    market: &CachedMarket,
    adv_plane: Option<&[f64]>,
) -> Result<ExplicitWeightsReport, LabError> {
    let n_dates = req.dates.len();
    let n_assets = req.instruments.len();
    let shifted_weights: Option<Vec<f64>> = if req.extra_lag_sessions > 0 {
        let mut sw = vec![0.0_f64; req.weights.len()];
        let lag = req.extra_lag_sessions.min(n_dates);
        if lag < n_dates && n_assets > 0 {
            let copy_elems = (n_dates - lag) * n_assets;
            if let (Some(dst), Some(src)) = (
                sw.get_mut(lag * n_assets..lag * n_assets + copy_elems),
                req.weights.get(..copy_elems),
            ) {
                dst.copy_from_slice(src);
            }
        }
        Some(sw)
    } else {
        None
    };
    let shifted_skip_rebalance: Option<Vec<bool>> = if req.extra_lag_sessions > 0 {
        req.skip_rebalance.as_ref().map(|skip| {
            let mut shifted = vec![false; skip.len()];
            let lag = req.extra_lag_sessions.min(n_dates).min(skip.len());
            let copy_len = skip.len().saturating_sub(lag);
            if let (Some(dst), Some(src)) =
                (shifted.get_mut(lag..lag + copy_len), skip.get(..copy_len))
            {
                dst.copy_from_slice(src);
            }
            shifted
        })
    } else {
        None
    };
    let eff_weights: &[f64] = shifted_weights.as_deref().unwrap_or(&req.weights);
    let eff_skip_rebalance: Option<&[bool]> = shifted_skip_rebalance
        .as_deref()
        .or(req.skip_rebalance.as_deref());
    let eff_warmup_days = warmup_days
        .saturating_add(req.extra_lag_sessions)
        .min(n_dates);
    let exec_prices = select_execution_prices(market, req.execution);
    let daily_costs = resolve_daily_costs(&req.dates, &req.cost, req.fee_schedule);
    let use_account_engine = req.sizing == ExplicitSizing::Nav
        || req.lot_size.is_some()
        || matches!(req.slippage_model, NavSlippageModel::SqrtImpact { .. })
        || req.min_commission > 0.0;

    if use_account_engine {
        if req.tier == ExplicitTier::T1 {
            return Err(LabError::Internal(
                "sizing='nav', lot_size, min_commission, and sqrt_impact slippage require stateful account execution (not stateless T1)"
                    .into(),
            ));
        }
        let states = decode_states(&market.states)?;
        let schedule = match req.rebalance {
            ExplicitRebalance::Daily => RebalanceSchedule::Daily,
            ExplicitRebalance::Sparse { threshold } => RebalanceSchedule::Sparse { threshold },
        };
        let buy_commission_rate = Some(req.buy_commission_rate.unwrap_or(req.cost.buy_fee));
        let sell_commission_rate = Some(req.sell_commission_rate.unwrap_or(req.cost.sell_fee));
        let cfg = NavAccountConfig {
            booksize: req.booksize,
            schedule,
            warmup_days: eff_warmup_days,
            allow_cash: req.allow_cash,
            lot_size: req.lot_size,
            lot_rounding: req.lot_rounding,
            slippage_model: req.slippage_model,
            min_trade_delta: 0.0,
            skip_rebalance: eff_skip_rebalance.map(<[bool]>::to_vec),
            allow_short: resolved == ExplicitMode::Signed,
            sell_before_buy: true,
            contract_multipliers: req.contract_multipliers.clone(),
            min_commission: req.min_commission,
            buy_commission_rate,
            sell_commission_rate,
        };
        let out = run_nav_account_weights(
            eff_weights,
            &market.close,
            exec_prices,
            &states,
            adv_plane,
            n_dates,
            n_assets,
            &req.cost,
            daily_costs.as_deref(),
            &cfg,
        )
        .map_err(|e| LabError::Internal(format!("Account NAV kernel: {e}")))?;
        let summary = summarize_backtest(
            req,
            eff_warmup_days,
            &out.ret,
            &out.nav,
            &out.turnover,
            true,
        );
        return Ok(ExplicitWeightsReport {
            schema_version: RESULT_SCHEMA.into(),
            dates: req.dates.clone(),
            returns: out.ret,
            nav: out.nav,
            pnl: out.pnl,
            turnover: out.turnover,
            summary,
            cache_hit: false,
            turnover_convention: default_turnover_convention(),
            cost: Some(out.cost),
            n_holdings: Some(out.n_holdings),
            cash_ratio: Some(out.cash_ratio),
        });
    }

    match req.tier {
        ExplicitTier::T1 => {
            if daily_costs.is_some() {
                return Err(LabError::Internal(
                    "T1 backtest requires constant fees; use tier='t2' for fee_schedule='cn_ashare_pit' or 'cn_cb_pit'"
                        .into(),
                ));
            }
            let w_rows: Vec<Vec<f64>> = eff_weights
                .chunks_exact(n_assets)
                .map(|r| r.to_vec())
                .collect();
            let c_rows: Vec<Vec<f64>> = market
                .close
                .chunks_exact(n_assets)
                .map(|r| r.to_vec())
                .collect();
            let x_rows: Vec<Vec<f64>> = exec_prices
                .chunks_exact(n_assets)
                .map(|r| r.to_vec())
                .collect();
            let cost = T1CostDecl {
                buy_fee: req.cost.buy_fee,
                sell_fee: req.cost.sell_fee,
                buy_slippage: req.cost.buy_slippage,
                sell_slippage: req.cost.sell_slippage,
            };
            let nav_mode = match resolved {
                ExplicitMode::LongOnly => NavMode::Compound,
                ExplicitMode::Signed | ExplicitMode::Auto => NavMode::Additive,
            };
            let out = t1_nav(
                &w_rows,
                &c_rows,
                &x_rows,
                &cost,
                req.booksize,
                nav_mode,
                None,
                None,
            );
            let mut turnover = vec![0.0; n_dates];
            for t in 0..n_dates {
                let mut tv = 0.0;
                for i in 0..n_assets {
                    let prev = if t == 0 { 0.0 } else { w_rows[t - 1][i] };
                    tv += (w_rows[t][i] - prev).abs();
                }
                turnover[t] = tv;
            }
            let nav: Vec<f64> = out.nav.into_iter().skip(1).collect();
            let pnl: Vec<f64> = out
                .ret
                .iter()
                .enumerate()
                .map(|(t, r)| {
                    if nav_mode == NavMode::Compound {
                        let prev_nav = if t == 0 { req.booksize } else { nav[t - 1] };
                        prev_nav * *r
                    } else {
                        req.booksize * *r
                    }
                })
                .collect();
            let summary = summarize_backtest(
                req,
                eff_warmup_days,
                &out.ret,
                &nav,
                &turnover,
                nav_mode == NavMode::Compound,
            );
            Ok(ExplicitWeightsReport {
                schema_version: RESULT_SCHEMA.into(),
                dates: req.dates.clone(),
                returns: out.ret,
                nav,
                pnl,
                turnover,
                summary,
                cache_hit: false,
                turnover_convention: default_turnover_convention(),
                cost: None,
                n_holdings: None,
                cash_ratio: None,
            })
        }
        ExplicitTier::T2 => match resolved {
            ExplicitMode::Signed => {
                let mut row_states = Vec::with_capacity(n_dates);
                let row0_nonzero = eff_weights[..n_assets].iter().any(|v| v.to_bits() != 0);
                let mut active_seen = req.pre_lagged && row0_nonzero;
                if active_seen {
                    row_states.push(WeightRowState::Active);
                } else {
                    row_states.push(WeightRowState::NoExecution(NoExecutionReason::UpstreamLag));
                }
                for row in eff_weights.chunks_exact(n_assets).skip(1) {
                    let all_zero = row.iter().all(|v| v.to_bits() == 0);
                    if !active_seen && all_zero {
                        row_states.push(WeightRowState::NoExecution(
                            NoExecutionReason::FormationWarmup,
                        ));
                    } else {
                        active_seen = true;
                        row_states.push(WeightRowState::Active);
                    }
                }
                let states = decode_states(&market.states)?;
                let schedule = match req.rebalance {
                    ExplicitRebalance::Daily => RebalanceSchedule::Daily,
                    ExplicitRebalance::Sparse { threshold } => {
                        RebalanceSchedule::Sparse { threshold }
                    }
                };
                let kernel = serial_matrix_signed_general_writeoff(
                    eff_weights,
                    &row_states,
                    &market.close,
                    exec_prices,
                    &states,
                    n_dates,
                    n_assets,
                    &req.cost,
                    daily_costs.as_deref(),
                    &schedule,
                    FixedBooksizeAdditive {
                        booksize: req.booksize,
                    },
                    eff_skip_rebalance,
                )
                .map_err(|e| {
                    let exec_field = explicit_execution_field_name(req.execution);
                    let enriched = enrich_executor_coords(
                        &e.to_string(),
                        &req.dates,
                        &req.symbols,
                        exec_field,
                    );
                    LabError::Internal(format!("T2 signed kernel: {enriched}"))
                })?;
                let nav = additive_nav(&kernel.returns, req.booksize);
                let summary = summarize_backtest(
                    req,
                    eff_warmup_days,
                    &kernel.returns,
                    &nav,
                    &kernel.executed_turnover,
                    false,
                );
                Ok(ExplicitWeightsReport {
                    schema_version: RESULT_SCHEMA.into(),
                    dates: req.dates.clone(),
                    returns: kernel.returns,
                    nav,
                    pnl: kernel.net_pnl,
                    turnover: kernel.executed_turnover,
                    summary,
                    cache_hit: false,
                    turnover_convention: default_turnover_convention(),
                    cost: None,
                    n_holdings: None,
                    cash_ratio: None,
                })
            }
            ExplicitMode::LongOnly => {
                let mut states = decode_states(&market.states)?;
                let (close, exec, sizing) = prepare_long_only_prices(
                    eff_weights,
                    &market.close,
                    exec_prices,
                    &mut states,
                    &req.symbols,
                    n_dates,
                    n_assets,
                )?;
                let (sizing_mode, sizing_opt) = match req.execution {
                    ExplicitExecution::Vwap => (T2SizingMode::ContinuousSizing, None),
                    ExplicitExecution::Open | ExplicitExecution::Close => {
                        (T2SizingMode::FixedAtDecision, Some(sizing.as_slice()))
                    }
                };
                let schedule = match req.rebalance {
                    ExplicitRebalance::Daily => RebalanceSchedule::Daily,
                    ExplicitRebalance::Sparse { threshold } => {
                        RebalanceSchedule::Sparse { threshold }
                    }
                };
                let kernel = serial_matrix_t2_slice(
                    eff_weights,
                    &close,
                    sizing_opt,
                    &exec,
                    &states,
                    n_dates,
                    n_assets,
                    &req.cost,
                    daily_costs.as_deref(),
                    sizing_mode,
                    &schedule,
                    eff_warmup_days,
                    1e-12,
                    req.allow_cash,
                    req.pre_lagged && eff_warmup_days == 0,
                    eff_skip_rebalance,
                )
                .map_err(|e| {
                    let exec_field = explicit_execution_field_name(req.execution);
                    let enriched = enrich_executor_coords(
                        &e.to_string(),
                        &req.dates,
                        &req.symbols,
                        exec_field,
                    );
                    LabError::Internal(format!("T2 long-only kernel: {enriched}"))
                })?;
                let nav = if req.allow_cash {
                    additive_nav(&kernel.pnl, req.booksize)
                } else {
                    compound_nav(&kernel.ret, req.booksize)
                };
                // Carbon Round-2 N1: under `allow_cash = true` (`sigma_w_waiver`),
                // `nav` accumulates booksize-normalized `kernel.pnl`, whereas
                // `kernel.ret` is holdings-normalized (`pnl / open_asset`).
                let summary_ret = if req.allow_cash {
                    &kernel.pnl
                } else {
                    &kernel.ret
                };
                let summary = summarize_backtest(
                    req,
                    eff_warmup_days,
                    summary_ret,
                    &nav,
                    &kernel.turnover,
                    !req.allow_cash,
                );
                let pnl: Vec<f64> = kernel.pnl.into_iter().map(|v| v * req.booksize).collect();
                Ok(ExplicitWeightsReport {
                    schema_version: RESULT_SCHEMA.into(),
                    dates: req.dates.clone(),
                    returns: kernel.ret,
                    nav,
                    pnl,
                    turnover: kernel.turnover,
                    summary,
                    cache_hit: false,
                    turnover_convention: default_turnover_convention(),
                    cost: None,
                    n_holdings: None,
                    cash_ratio: None,
                })
            }
            ExplicitMode::Auto => Err(LabError::Internal("unresolved ExplicitMode::Auto".into())),
        },
    }
}

pub fn run_explicit_weights(
    lab: &mut AlfarsLab,
    req: &ExplicitWeightsRequest,
) -> Result<ExplicitWeightsReport, LabError> {
    let (cells, resolved, warmup_days) = validate(req)?;
    let dataset_tag = lab
        .data_env()
        .and_then(|env| resolve_market_dataset(&env.env).ok())
        .unwrap_or_default();
    let source_fp = compute_market_source_fingerprint(lab, &dataset_tag);
    let eff_limit = resolve_limit_rule_for_schedule(req.limit_rule, req.fee_schedule);
    let market_key = hash_json(&(
        MARKET_SCHEMA,
        &dataset_tag,
        &source_fp,
        &req.dates,
        &req.instruments,
        req.research_cutoff.micros(),
        req.ignore_tradability,
        req.execution,
        eff_limit,
        req.outside_participation.as_deref().map(|m| {
            hex(Sha256::digest(
                m.iter().map(|&b| u8::from(b)).collect::<Vec<_>>(),
            ))
        }),
    ))?;
    let mults_bits: Option<Vec<u64>> = req
        .contract_multipliers
        .as_ref()
        .map(|v| v.iter().map(|m| m.to_bits()).collect());
    let weight_key = hash_json(&(
        RESULT_SCHEMA,
        &market_key,
        &req.weights,
        req.booksize.to_bits(),
        req.cost,
        req.fee_schedule,
        req.max_task_allocation_bytes,
        req.tier,
        resolved,
        req.execution,
        req.rebalance,
        req.allow_cash,
        (
            req.sizing,
            req.limit_rule,
            req.lot_size,
            req.lot_rounding,
            req.extra_lag_sessions,
            req.slippage_model,
            &req.adv_field,
            req.pre_lagged,
        ),
        (
            &req.skip_rebalance,
            &mults_bits,
            req.min_commission.to_bits(),
            req.buy_commission_rate.map(f64::to_bits),
            req.sell_commission_rate.map(f64::to_bits),
        ),
    ))?;
    let result_path = req
        .cache_dir
        .as_ref()
        .map(|dir| dir.join(format!("result_{weight_key}.json")));
    if let Some(ref rp) = result_path
        && rp.exists()
        && let Ok(bytes) = fs::read(rp)
        && let Ok(mut report) = serde_json::from_slice::<ExplicitWeightsReport>(&bytes)
        && report.schema_version == RESULT_SCHEMA
        && report.dates == req.dates
        && report.returns.len() == req.dates.len()
        && report.nav.len() == req.dates.len()
        && report.pnl.len() == req.dates.len()
        && report.turnover.len() == req.dates.len()
    {
        report.cache_hit = true;
        return Ok(report);
    }
    let caller_live_bytes = (req.weights.capacity() as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
        .saturating_add(lab.retained_participation_cache_bytes());
    let (_mk, market, _hit) = load_or_build_market(lab, req, caller_live_bytes)?;
    if market.open.len() != cells
        || market.close.len() != cells
        || market.vwap.len() != cells
        || market.states.len() != cells
    {
        return Err(LabError::Internal(
            "explicit weights cached market shape mismatch".into(),
        ));
    }
    let adv_plane = load_optional_adv_plane(lab, req)?;
    let report = execute_kernel(req, resolved, warmup_days, &market, adv_plane.as_deref())?;
    if let Some(ref rp) = result_path {
        let bytes = serde_json::to_vec(&report)
            .map_err(|e| LabError::Internal(format!("explicit weights result encode: {e}")))?;
        atomic_write(rp, &bytes)?;
    }
    Ok(report)
}

/// Signal-level backtest request: loads market panel FIRST so unpriceable/suspended
/// instruments on rebalance dates are excluded from new buys, then runs `run_explicit_weights`.
#[allow(
    clippy::too_many_arguments,
    reason = "signal backtest entry point forwards explicit weights, cost, schedule, and cache parameters"
)]
pub fn run_signal_backtest(
    lab: &mut AlfarsLab,
    dates: Vec<TradingDate>,
    instruments: Vec<InstrumentId>,
    symbols: Vec<String>,
    values: &[f64],
    valid_mask: &[bool],
    alloc: &SignalAllocation,
    mut base_req: ExplicitWeightsRequest,
) -> Result<ExplicitWeightsReport, LabError> {
    let n_dates = dates.len();
    let n_assets = instruments.len();
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| LabError::Internal("backtest D*N overflow".into()))?;
    if n_dates < 2 || n_assets == 0 {
        return Err(LabError::Internal(
            "backtest requires at least 2 dates and 1 instrument".into(),
        ));
    }
    let last_civil = Date::try_from(dates[n_dates - 1])
        .map_err(|_| LabError::Internal("backtest end date out of civil Date range".into()))?;
    check_lookahead(last_civil, base_req.research_cutoff)?;
    base_req.dates = dates;
    base_req.instruments = instruments;
    base_req.symbols = symbols;
    let caller_signal_bytes = (values.len() as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
        .saturating_add(valid_mask.len() as u64)
        .saturating_add(lab.retained_participation_cache_bytes());
    let (_mk, market, _hit) = load_or_build_market(lab, &base_req, caller_signal_bytes)?;
    if market.close.len() != cells {
        return Err(LabError::Internal(
            "signal backtest cached market shape mismatch".into(),
        ));
    }
    let exec_prices = select_execution_prices(&market, base_req.execution);
    let HeuristicWeights {
        weights,
        skip_rebalance,
    } = signal_to_weights(
        &SignalMatrixView {
            dates: &base_req.dates,
            values,
            valid_mask,
            symbols: &base_req.symbols,
        },
        alloc,
        Some((&market.close, exec_prices)),
    )
    .map_err(|e| LabError::Internal(e.to_string()))?;
    if base_req.skip_rebalance.is_none() && skip_rebalance.iter().any(|&s| s) {
        base_req.skip_rebalance = Some(skip_rebalance);
    }
    if alloc.top_k.is_none() && base_req.mode == ExplicitMode::Auto {
        base_req.mode = ExplicitMode::Signed;
    }
    if weights.iter().all(|v| v.to_bits() == 0) && base_req.mode != ExplicitMode::Signed {
        // AF-121: 100%-flat signal outputs (e.g. constant factor or no eligible names)
        // settle cleanly as zero-return, zero-turnover, constant-booksize.
        base_req.allow_cash = true;
    }
    base_req.weights = weights;
    run_explicit_weights(lab, &base_req)
}

/// Cross-sectionally normalize non-negative raw benchmark weights `(n_dates, n_assets)`
/// across active masked assets into row-wise simplex weights summing to `1.0` (or `0.0`
/// on dates with zero positive weight). Fails closed on any negative or infinite entry.
pub fn normalize_weighted_benchmark_matrix(
    raw_weights: &[f64],
    mask: Option<&[bool]>,
    n_dates: usize,
    n_assets: usize,
) -> Result<Vec<f64>, LabError> {
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| LabError::Internal("benchmark weights D*N overflow".into()))?;
    if raw_weights.len() != cells {
        return Err(LabError::Internal(format!(
            "benchmark weights length {} != n_dates*n_assets ({cells})",
            raw_weights.len()
        )));
    }
    if let Some(m) = mask
        && m.len() != cells
    {
        return Err(LabError::Internal(format!(
            "benchmark mask length {} != n_dates*n_assets ({cells})",
            m.len()
        )));
    }
    let mut out = vec![0.0_f64; cells];
    for t in 0..n_dates {
        let base = t * n_assets;
        let mut row_sum = 0.0_f64;
        for a in 0..n_assets {
            let idx = base + a;
            let v = raw_weights[idx];
            if v.is_infinite() {
                return Err(LabError::Internal(format!(
                    "benchmark weight at date_idx={t} asset={a} is infinite ({v})"
                )));
            }
            if v.is_finite() && v < 0.0 {
                return Err(LabError::Internal(format!(
                    "benchmark weight at date_idx={t} asset={a} must be >= 0.0 (got {v})"
                )));
            }
            let active = mask.is_none_or(|m| m[idx]);
            if active && v.is_finite() && v > 0.0 {
                out[idx] = v;
                row_sum += v;
            }
        }
        if row_sum > 0.0 {
            let inv = 1.0 / row_sum;
            for slot in &mut out[base..base + n_assets] {
                *slot *= inv;
            }
        }
    }
    Ok(out)
}

/// Execute a frictionless weighted benchmark (e.g. cap-weighted or custom-weighted)
/// via cross-sectional normalization into `run_explicit_weights`, failing closed on
/// negative weights while leaving equal-weight benchmarks untouched.
#[allow(
    clippy::too_many_arguments,
    reason = "weighted benchmark entry point parallels run_signal_backtest signature"
)]
pub fn run_weighted_benchmark(
    lab: &mut AlfarsLab,
    dates: Vec<TradingDate>,
    instruments: Vec<InstrumentId>,
    symbols: Vec<String>,
    raw_weights: &[f64],
    mask: Option<&[bool]>,
    mut base_req: ExplicitWeightsRequest,
) -> Result<ExplicitWeightsReport, LabError> {
    let n_dates = dates.len();
    let n_assets = instruments.len();
    if n_dates < 2 || n_assets == 0 {
        return Err(LabError::Internal(
            "benchmark requires at least 2 dates and 1 instrument".into(),
        ));
    }
    let last_civil = Date::try_from(dates[n_dates - 1])
        .map_err(|_| LabError::Internal("benchmark end date out of civil Date range".into()))?;
    check_lookahead(last_civil, base_req.research_cutoff)?;

    let normalized = normalize_weighted_benchmark_matrix(raw_weights, mask, n_dates, n_assets)?;
    base_req.dates = dates;
    base_req.instruments = instruments;
    base_req.symbols = symbols;
    base_req.weights = normalized;
    base_req.mode = ExplicitMode::LongOnly;
    base_req.allow_cash = true;
    base_req.cost = alfars_executor::MatrixCostDecl {
        buy_fee: 0.0,
        sell_fee: 0.0,
        buy_slippage: 0.0,
        sell_slippage: 0.0,
    };
    base_req.fee_schedule = alfars_executor::FeeSchedule::Constant;
    base_req.min_commission = 0.0;
    base_req.buy_commission_rate = Some(0.0);
    base_req.sell_commission_rate = Some(0.0);
    run_explicit_weights(lab, &base_req)
}
