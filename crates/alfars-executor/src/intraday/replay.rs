//! Intraday rebalance step orchestration and multi-day compounding replay engine.

use std::collections::HashSet;

use chrono::NaiveDate;

use alfars_core::time::Date;
use alfars_portfolio::{
    DeadzoneSummary, LotRoundingPolicy, OrderIntentInput, OrderSide, PlannedOrderIntent,
    ValuationSummary, apply_weight_deadzone_into, mark_to_market_into, plan_order_intent,
};

use crate::cost::compute_fill_cost;
use crate::error::ExecError;

use super::index::{BookSide, IntradayMatchIndex, IntradayMatchMode, naive_date_to_ymd_i32};
use super::lob::{execute_lob_order, execute_snapshot_order, session_ref_price};
use super::types::{
    EPS, IntradayDayExecutionRequest, IntradayDayExecutionResult, IntradayExecutionAttribution,
    IntradayReplayConfig, IntradayReplayResult, IntradayStepOptions, OrderFillResult,
    merge_attribution,
};

#[derive(Debug, Clone)]
struct PlannedOrder {
    idx: usize,
    route_sym: String,
    has_session: bool,
    ref_px: f64,
    mult: f64,
    qty: f64,
    tgt_val: f64,
    cur_val: f64,
    cap_val: Option<f64>,
    is_full_close: bool,
}

#[derive(Default)]
struct ExecStepAcc {
    avail_cash: f64,
    total_traded_notional: f64,
    weighted_spread: f64,
    weighted_impact: f64,
    weighted_total: f64,
    filled_notional_sum: f64,
    intended_notional_sum: f64,
    attr: IntradayExecutionAttribution,
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal single-order dispatcher forwards index, routing metadata, cash, fee, multiplier, and lot directly"
)]
fn match_single_order(
    index: &IntradayMatchIndex,
    exec_date: Date,
    route_sym: &str,
    has_session: bool,
    side: BookSide,
    qty: f64,
    exec_field: &str,
    avail_cash: f64,
    buy_comm_rate: f64,
    buy_extra_rate: f64,
    min_commission: f64,
    contract_mult: f64,
    lot_size: Option<f64>,
) -> OrderFillResult {
    if !has_session || (side == BookSide::Buy && avail_cash <= EPS) {
        return OrderFillResult::unfilled();
    }
    match index.mode() {
        IntradayMatchMode::Snapshot => match index.snapshot_events(exec_date, route_sym) {
            Some(evts) => execute_snapshot_order(
                evts,
                side,
                qty,
                exec_field,
                avail_cash,
                buy_comm_rate,
                buy_extra_rate,
                min_commission,
                contract_mult,
                lot_size,
            ),
            None => OrderFillResult::unfilled(),
        },
        IntradayMatchMode::Lob => match index.mbo_events(exec_date, route_sym) {
            Some(evts) => execute_lob_order(
                evts,
                side,
                qty,
                exec_field,
                avail_cash,
                buy_comm_rate,
                buy_extra_rate,
                min_commission,
                contract_mult,
                lot_size,
            ),
            None => OrderFillResult::unfilled(),
        },
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal fill settlement updates shares, cash, fees, and attribution accumulators in one pass"
)]
fn apply_order_fill_to_acc(
    side: BookSide,
    ord_idx: usize,
    ord_qty: f64,
    res: OrderFillResult,
    shares: &mut [f64],
    acc: &mut ExecStepAcc,
    allow_short: bool,
    comm_rate: f64,
    extra_rate: f64,
    min_commission: f64,
    cash_ref_scale: f64,
) {
    if res.filled_qty <= EPS {
        acc.attr.unfilled_orders = acc.attr.unfilled_orders.saturating_add(1);
        return;
    }
    if res.filled_qty + 1e-9 >= ord_qty {
        acc.attr.filled_orders = acc.attr.filled_orders.saturating_add(1);
    } else {
        acc.attr.partial_fill_orders = acc.attr.partial_fill_orders.saturating_add(1);
    }
    let signed_fill_qty = match side {
        BookSide::Buy => res.filled_qty,
        BookSide::Sell => -res.filled_qty,
    };
    if let Some(sh_slot) = shares.get_mut(ord_idx) {
        let updated = *sh_slot + signed_fill_qty;
        *sh_slot = if allow_short {
            if updated.abs() <= EPS { 0.0 } else { updated }
        } else {
            let clamped = updated.max(0.0);
            if clamped <= EPS { 0.0 } else { clamped }
        };
    }
    let is_buy = side == BookSide::Buy;
    let fee = compute_fill_cost(
        res.filled_notional,
        is_buy,
        comm_rate,
        extra_rate,
        min_commission,
    );
    // Cash accounting: cash -= signed_fill_qty * fill_px * mult + fill_cost.
    if is_buy {
        acc.avail_cash -= res.filled_notional + fee;
    } else {
        acc.avail_cash += res.filled_notional - fee;
    }
    let cash_eps = cash_ref_scale * 1e-12;
    if acc.avail_cash.abs() <= cash_eps {
        acc.avail_cash = 0.0;
    }
    acc.total_traded_notional += res.filled_notional;
    acc.filled_notional_sum += res.filled_notional;
    acc.weighted_spread += res.spread_bps * res.filled_notional;
    acc.weighted_impact += res.impact_bps * res.filled_notional;
    acc.weighted_total += res.total_bps * res.filled_notional;
}

/// Execute a single day's rebalance against an immutable, cutoff-pruned [`IntradayMatchIndex`]
/// with default [`IntradayStepOptions`].
pub fn execute_intraday_rebalance_step(
    index: &IntradayMatchIndex,
    req: IntradayDayExecutionRequest<'_>,
) -> Result<IntradayDayExecutionResult, ExecError> {
    execute_intraday_rebalance_step_with_options(index, req, IntradayStepOptions::default())
}

/// Execute a single day's rebalance with full AF-114 (signed long/short), AF-119 (contract
/// multipliers), AF-130 (dominant-contract routing + two-leg roll-day execution), and AF-134
/// (brokerage-only minimum commission floor) support.
pub fn execute_intraday_rebalance_step_with_options(
    index: &IntradayMatchIndex,
    req: IntradayDayExecutionRequest<'_>,
    mut opts: IntradayStepOptions<'_>,
) -> Result<IntradayDayExecutionResult, ExecError> {
    let n = req.symbols.len();
    if req.shares.len() != n
        || req.target_vals.len() != n
        || req.fallback_exec_px.len() != n
        || req.can_buy.len() != n
        || req.can_sell.len() != n
    {
        return Err(ExecError::Internal(format!(
            "execute_intraday_rebalance_step slice length mismatch: symbols={n}, shares={}, target_vals={}, fallback_exec_px={}, can_buy={}, can_sell={}",
            req.shares.len(),
            req.target_vals.len(),
            req.fallback_exec_px.len(),
            req.can_buy.len(),
            req.can_sell.len(),
        )));
    }
    if let Some(caps) = req.max_vals
        && caps.len() != n
    {
        return Err(ExecError::Internal(format!(
            "execute_intraday_rebalance_step max_vals length {} != symbols length {n}",
            caps.len()
        )));
    }
    if let Some(mults) = opts.contract_multipliers {
        if mults.len() != n {
            return Err(ExecError::Internal(format!(
                "execute_intraday_rebalance_step contract_multipliers length {} != symbols length {n}",
                mults.len()
            )));
        }
        if let Some((i, m)) = mults
            .iter()
            .enumerate()
            .find(|(_, m)| !m.is_finite() || **m <= 0.0)
        {
            return Err(ExecError::Internal(format!(
                "execute_intraday_rebalance_step contract_multipliers[{i}] must be finite positive (got {m})"
            )));
        }
    }
    if let Some(rs) = opts.routing_symbols
        && rs.len() != n
    {
        return Err(ExecError::Internal(format!(
            "execute_intraday_rebalance_step routing_symbols length {} != symbols length {n}",
            rs.len()
        )));
    }
    if let Some(ref hc) = opts.held_contract
        && hc.len() != n
    {
        return Err(ExecError::Internal(format!(
            "execute_intraday_rebalance_step held_contract length {} != symbols length {n}",
            hc.len()
        )));
    }
    if !req.cash.is_finite() {
        return Err(ExecError::Internal(format!(
            "execute_intraday_rebalance_step requires finite cash (got {})",
            req.cash
        )));
    }
    if !req.buy_fee_rate.is_finite()
        || req.buy_fee_rate < 0.0
        || !req.sell_fee_rate.is_finite()
        || req.sell_fee_rate < 0.0
    {
        return Err(ExecError::InvalidCost(format!(
            "execute_intraday_rebalance_step requires non-negative finite fee rates (buy={}, sell={})",
            req.buy_fee_rate, req.sell_fee_rate
        )));
    }
    if !opts.min_commission.is_finite() || opts.min_commission < 0.0 {
        return Err(ExecError::InvalidCost(format!(
            "execute_intraday_rebalance_step requires non-negative finite min_commission (got {})",
            opts.min_commission
        )));
    }
    if !opts.buy_extra_rate.is_finite()
        || opts.buy_extra_rate < 0.0
        || !opts.sell_extra_rate.is_finite()
        || opts.sell_extra_rate < 0.0
    {
        return Err(ExecError::InvalidCost(format!(
            "execute_intraday_rebalance_step requires non-negative finite extra rates (buy={}, sell={})",
            opts.buy_extra_rate, opts.sell_extra_rate
        )));
    }
    let buy_comm_rate = opts.buy_commission_rate.unwrap_or(req.buy_fee_rate);
    let sell_comm_rate = opts.sell_commission_rate.unwrap_or(req.sell_fee_rate);
    if !buy_comm_rate.is_finite()
        || buy_comm_rate < 0.0
        || !sell_comm_rate.is_finite()
        || sell_comm_rate < 0.0
    {
        return Err(ExecError::InvalidCost(format!(
            "execute_intraday_rebalance_step requires non-negative finite commission rates (buy={buy_comm_rate}, sell={sell_comm_rate})"
        )));
    }
    let buy_extra_rate = opts.buy_extra_rate;
    let sell_extra_rate = opts.sell_extra_rate;
    let min_commission = opts.min_commission;
    let allow_short = opts.allow_short;

    let exec_ymd = NaiveDate::try_from(req.exec_date)
        .map(naive_date_to_ymd_i32)
        .map_err(|e| ExecError::Internal(format!("intraday: invalid exec_date: {e}")))?;
    if exec_ymd > index.cutoff_ymd() {
        return Err(ExecError::CutoffViolation);
    }

    let mult_at = |i: usize| -> f64 {
        opts.contract_multipliers
            .and_then(|m| m.get(i).copied())
            .unwrap_or(1.0)
    };
    let active_syms: Vec<String> = (0..n)
        .map(|i| {
            opts.routing_symbols
                .and_then(|rs| rs.get(i).and_then(|s| s.as_deref()))
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| req.symbols.get(i).map(String::as_str).unwrap_or(""))
                .to_string()
        })
        .collect();

    let mut acc = ExecStepAcc {
        avail_cash: req.cash,
        ..ExecStepAcc::default()
    };
    let cash_ref_scale = req.cash.abs().max(1.0);
    let mut matched_sessions_set: HashSet<String> = HashSet::new();
    let mut sell_orders: Vec<PlannedOrder> = Vec::new();
    let mut buy_orders: Vec<PlannedOrder> = Vec::new();
    let mut roll_unclosed = vec![false; n];

    // Phase 0 (AF-130): Two-leg roll-day execution — Leg 1 closes existing position on the old
    // contract's L1/LOB book before Leg 2 opens the target position on today's active contract.
    for i in 0..n {
        let raw_sh = req.shares.get(i).copied().unwrap_or(0.0);
        let cur_shares = if !raw_sh.is_finite() {
            0.0
        } else if allow_short {
            raw_sh
        } else {
            raw_sh.max(0.0)
        };
        let Some(active_sym) = active_syms.get(i) else {
            continue;
        };
        let old_sym_opt: Option<String> = opts
            .held_contract
            .as_ref()
            .and_then(|hc| hc.get(i).and_then(|s| s.as_ref()))
            .filter(|old| old.as_str() != active_sym.as_str())
            .cloned();

        let mult = mult_at(i);
        let fallback_px = req.fallback_exec_px.get(i).copied().unwrap_or(f64::NAN);

        if cur_shares.abs() > EPS
            && let Some(old_sym) = old_sym_opt
        {
            let (has_old_session, old_ref_px_opt) =
                session_ref_price(index, req.exec_date, &old_sym, req.exec_field, fallback_px);
            if has_old_session {
                matched_sessions_set.insert(old_sym.clone());
            }
            let close_side = if cur_shares > 0.0 {
                BookSide::Sell
            } else {
                BookSide::Buy
            };
            let close_allowed = match close_side {
                BookSide::Sell => req.can_sell.get(i).copied().unwrap_or(false),
                BookSide::Buy => req.can_buy.get(i).copied().unwrap_or(false),
            };
            if close_allowed {
                let close_qty = cur_shares.abs();
                let intended_px = old_ref_px_opt.unwrap_or(0.0);
                acc.intended_notional_sum += close_qty * intended_px * mult;
                acc.attr.total_orders = acc.attr.total_orders.saturating_add(1);
                let leg1_avail_cash = match close_side {
                    BookSide::Sell => f64::INFINITY,
                    BookSide::Buy => {
                        if allow_short {
                            f64::INFINITY
                        } else {
                            acc.avail_cash
                        }
                    }
                };
                let (comm_r, extra_r) = match close_side {
                    BookSide::Buy => (buy_comm_rate, buy_extra_rate),
                    BookSide::Sell => (sell_comm_rate, sell_extra_rate),
                };
                let res = match_single_order(
                    index,
                    req.exec_date,
                    &old_sym,
                    has_old_session,
                    close_side,
                    close_qty,
                    req.exec_field,
                    leg1_avail_cash,
                    buy_comm_rate,
                    buy_extra_rate,
                    min_commission,
                    mult,
                    None, // Full close of expiring contract avoids odd-lot residual
                );
                apply_order_fill_to_acc(
                    close_side,
                    i,
                    close_qty,
                    res,
                    req.shares,
                    &mut acc,
                    allow_short,
                    comm_r,
                    extra_r,
                    min_commission,
                    cash_ref_scale,
                );
            }

            let rem_shares = req.shares.get(i).copied().unwrap_or(0.0);
            if rem_shares.abs() > EPS {
                // Fail-closed: old contract was not fully closed, so retain old_sym and do not
                // open overlapping Leg 2 exposure in the single per-product share slot.
                if let Some(slot) = roll_unclosed.get_mut(i) {
                    *slot = true;
                }
                continue;
            }
            if let Some(sh_slot) = req.shares.get_mut(i) {
                *sh_slot = 0.0;
            }
            if let Some(ref mut hc) = opts.held_contract
                && let Some(slot) = hc.get_mut(i)
            {
                *slot = None;
            }
        }

        // Plan normal rebalance order (or Leg 2 roll-open from 0.0 shares) on `active_sym`.
        let post_roll_sh = req.shares.get(i).copied().unwrap_or(0.0);
        let eff_shares = if !post_roll_sh.is_finite() {
            0.0
        } else if allow_short {
            post_roll_sh
        } else {
            post_roll_sh.max(0.0)
        };
        let (has_session, ref_px_opt) = session_ref_price(
            index,
            req.exec_date,
            active_sym,
            req.exec_field,
            fallback_px,
        );
        let Some(ref_px) = ref_px_opt else {
            continue;
        };
        if has_session {
            matched_sessions_set.insert(active_sym.clone());
        }

        let raw_tgt = req.target_vals.get(i).copied().unwrap_or(0.0);
        let tgt_val = if !raw_tgt.is_finite() {
            0.0
        } else if allow_short {
            raw_tgt
        } else {
            raw_tgt.max(0.0)
        };
        let cap_val = req
            .max_vals
            .and_then(|caps| caps.get(i).copied())
            .filter(|c| c.is_finite());

        if let Some(intent) = plan_order_intent(&OrderIntentInput {
            reference_price: ref_px,
            contract_multiplier: mult,
            current_shares: eff_shares,
            target_value: tgt_val,
            cap_value: cap_val,
            can_buy: req.can_buy.get(i).copied().unwrap_or(false),
            can_sell: req.can_sell.get(i).copied().unwrap_or(false),
            allow_short,
            lot_size: req.lot_size,
            lot_rounding: req.lot_rounding,
            min_trade_notional: 1e-9,
        })
        .map_err(|e| ExecError::Internal(format!("execute_intraday_rebalance_step: {e}")))?
        {
            let intent: PlannedOrderIntent = intent;
            let planned = PlannedOrder {
                idx: i,
                route_sym: active_sym.clone(),
                has_session,
                ref_px,
                mult,
                qty: intent.quantity,
                tgt_val: intent.effective_target_value,
                cur_val: intent.current_value,
                cap_val,
                is_full_close: intent.is_full_close,
            };
            match intent.side {
                OrderSide::Sell => sell_orders.push(planned),
                OrderSide::Buy => buy_orders.push(planned),
            }
        }
    }

    let run_sells = |sells: &[PlannedOrder], shares: &mut [f64], acc: &mut ExecStepAcc| {
        for ord in sells {
            let intended_notional = ord.qty * ord.ref_px * ord.mult;
            acc.intended_notional_sum += intended_notional;
            acc.attr.total_orders = acc.attr.total_orders.saturating_add(1);

            let eff_sell_lot = if ord.is_full_close {
                None
            } else {
                req.lot_size
            };
            let res = match_single_order(
                index,
                req.exec_date,
                &ord.route_sym,
                ord.has_session,
                BookSide::Sell,
                ord.qty,
                req.exec_field,
                f64::INFINITY,
                0.0,
                0.0,
                0.0,
                ord.mult,
                eff_sell_lot,
            );
            apply_order_fill_to_acc(
                BookSide::Sell,
                ord.idx,
                ord.qty,
                res,
                shares,
                acc,
                allow_short,
                sell_comm_rate,
                sell_extra_rate,
                min_commission,
                cash_ref_scale,
            );
        }
    };

    let run_buys = |buys: &mut [PlannedOrder], shares: &mut [f64], acc: &mut ExecStepAcc| {
        // Optional GreedyTopup 1-lot allocation (long-only cash conservation mode).
        if !allow_short
            && req.lot_rounding == LotRoundingPolicy::GreedyTopup
            && let Some(lot) = req.lot_size.filter(|l| l.is_finite() && *l > EPS)
            && acc.avail_cash > EPS
        {
            let planned_cash: f64 = buys
                .iter()
                .map(|o| {
                    let n_val = o.qty * o.ref_px * o.mult;
                    n_val
                        + compute_fill_cost(
                            n_val,
                            true,
                            buy_comm_rate,
                            buy_extra_rate,
                            min_commission,
                        )
                })
                .sum();
            let mut extra_cash = (acc.avail_cash - planned_cash).max(0.0);
            loop {
                let mut best_pos: Option<usize> = None;
                let mut best_deficit = 0.0_f64;
                let mut best_lot_cost = 0.0_f64;
                for (pos, ord) in buys.iter().enumerate() {
                    let unit_px = ord.ref_px * ord.mult;
                    let old_n = ord.qty * unit_px;
                    let new_n = (ord.qty + lot) * unit_px;
                    let old_fee = compute_fill_cost(
                        old_n,
                        true,
                        buy_comm_rate,
                        buy_extra_rate,
                        min_commission,
                    );
                    let new_fee = compute_fill_cost(
                        new_n,
                        true,
                        buy_comm_rate,
                        buy_extra_rate,
                        min_commission,
                    );
                    let lot_cost = lot * unit_px + (new_fee - old_fee).max(0.0);
                    if lot_cost > extra_cash + 1e-9 {
                        continue;
                    }
                    let next_val = ord.cur_val + new_n;
                    if let Some(cap) = ord.cap_val
                        && next_val > cap + 1e-9
                    {
                        continue;
                    }
                    let deficit = ord.tgt_val - (ord.cur_val + old_n);
                    if deficit > best_deficit + 1e-9 {
                        best_deficit = deficit;
                        best_pos = Some(pos);
                        best_lot_cost = lot_cost;
                    }
                }
                let Some(pos) = best_pos else {
                    break;
                };
                if let Some(ord) = buys.get_mut(pos) {
                    ord.qty += lot;
                    extra_cash = (extra_cash - best_lot_cost).max(0.0);
                } else {
                    break;
                }
            }
        }

        for ord in buys.iter() {
            let intended_notional = ord.qty * ord.ref_px * ord.mult;
            acc.intended_notional_sum += intended_notional;
            acc.attr.total_orders = acc.attr.total_orders.saturating_add(1);

            let buy_avail_cash = if allow_short {
                f64::INFINITY
            } else {
                acc.avail_cash
            };
            let eff_buy_lot = if ord.is_full_close {
                None
            } else {
                req.lot_size
            };
            let res = match_single_order(
                index,
                req.exec_date,
                &ord.route_sym,
                ord.has_session,
                BookSide::Buy,
                ord.qty,
                req.exec_field,
                buy_avail_cash,
                buy_comm_rate,
                buy_extra_rate,
                min_commission,
                ord.mult,
                eff_buy_lot,
            );
            apply_order_fill_to_acc(
                BookSide::Buy,
                ord.idx,
                ord.qty,
                res,
                shares,
                acc,
                allow_short,
                buy_comm_rate,
                buy_extra_rate,
                min_commission,
                cash_ref_scale,
            );
        }
    };

    if req.sell_before_buy {
        run_sells(&sell_orders, req.shares, &mut acc);
        run_buys(&mut buy_orders, req.shares, &mut acc);
    } else {
        run_buys(&mut buy_orders, req.shares, &mut acc);
        run_sells(&sell_orders, req.shares, &mut acc);
    }

    // Update held_contract tracker for all assets whose roll did not fail to close.
    if let Some(hc) = opts.held_contract {
        for (i, &unclosed) in roll_unclosed.iter().enumerate() {
            if unclosed {
                continue;
            }
            let sh = req.shares.get(i).copied().unwrap_or(0.0);
            if sh.abs() > EPS {
                if let Some(slot) = hc.get_mut(i)
                    && let Some(sym) = active_syms.get(i)
                {
                    *slot = Some(sym.clone());
                }
            } else {
                if let Some(sh_slot) = req.shares.get_mut(i) {
                    *sh_slot = 0.0;
                }
                if let Some(slot) = hc.get_mut(i) {
                    *slot = None;
                }
            }
        }
    }

    let cash_eps = cash_ref_scale * 1e-12;
    if acc.avail_cash.abs() <= cash_eps {
        acc.avail_cash = 0.0;
    }

    let mut attr = acc.attr;
    attr.total_intended_notional = acc.intended_notional_sum;
    attr.total_filled_notional = acc.filled_notional_sum;
    attr.fill_rate = if acc.intended_notional_sum <= EPS {
        1.0
    } else {
        (acc.filled_notional_sum / acc.intended_notional_sum).clamp(0.0, 1.0)
    };
    attr.unfilled_ratio = (1.0 - attr.fill_rate).clamp(0.0, 1.0);
    if acc.filled_notional_sum > EPS {
        attr.spread_cost_bps = acc.weighted_spread / acc.filled_notional_sum;
        attr.market_impact_bps = acc.weighted_impact / acc.filled_notional_sum;
        attr.total_slippage_bps = acc.weighted_total / acc.filled_notional_sum;
    }
    attr.matched_sessions = matched_sessions_set.len();

    Ok(IntradayDayExecutionResult {
        new_cash: acc.avail_cash,
        total_traded_notional: acc.total_traded_notional,
        attribution: attr,
    })
}

/// Multi-day intraday replay engine supporting signed long/short settlement (`AF-114`),
/// contract multipliers (`AF-119`), dominant-contract routing + two-leg roll-day execution
/// (`AF-130`), and brokerage-only minimum commission floors (`AF-134`).
pub fn run_intraday_replay(
    index: &IntradayMatchIndex,
    cfg: &IntradayReplayConfig<'_>,
) -> Result<IntradayReplayResult, ExecError> {
    let n_dates = cfg.dates.len();
    let n_assets = cfg.symbols.len();
    if n_dates == 0 || n_assets == 0 {
        return Err(ExecError::Internal(
            "run_intraday_replay: empty axes".into(),
        ));
    }
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| ExecError::Internal("run_intraday_replay: D*N overflow".into()))?;
    if cfg.close.len() != cells
        || cfg.fallback_exec_px.len() != cells
        || cfg.can_buy.len() != cells
        || cfg.can_sell.len() != cells
        || cfg.target_weights.len() != cells
    {
        return Err(ExecError::Internal(
            "run_intraday_replay: market/target plane shape mismatch".into(),
        ));
    }
    if cfg.buy_commission_rates.len() != n_dates
        || cfg.sell_commission_rates.len() != n_dates
        || cfg.buy_extra_rates.len() != n_dates
        || cfg.sell_extra_rates.len() != n_dates
    {
        return Err(ExecError::Internal(
            "run_intraday_replay: per-day fee rate vector length mismatch".into(),
        ));
    }
    if let Some(rs) = cfg.routing_symbols
        && rs.len() != cells
    {
        return Err(ExecError::Internal(format!(
            "run_intraday_replay: routing_symbols length {} != D*N ({cells})",
            rs.len()
        )));
    }
    if let Some(skip) = cfg.skip_rebalance
        && skip.len() != n_dates
    {
        return Err(ExecError::Internal(format!(
            "run_intraday_replay: skip_rebalance length {} != n_dates ({n_dates})",
            skip.len()
        )));
    }
    if !cfg.booksize.is_finite() || cfg.booksize <= 0.0 {
        return Err(ExecError::Internal(format!(
            "run_intraday_replay: booksize must be finite positive (got {})",
            cfg.booksize
        )));
    }
    if let Some(mults) = cfg.contract_multipliers {
        if mults.len() != n_assets {
            return Err(ExecError::Internal(
                "run_intraday_replay: contract_multipliers length mismatch".into(),
            ));
        }
        if mults.iter().any(|m| !m.is_finite() || *m <= 0.0) {
            return Err(ExecError::Internal(
                "run_intraday_replay: contract_multipliers must be finite positive".into(),
            ));
        }
    }

    let mut shares = vec![0.0_f64; n_assets];
    let mut last_px = vec![f64::NAN; n_assets];
    let mut held_contract: Vec<Option<String>> = vec![None; n_assets];
    let mut cash = cfg.booksize;
    let mut bankrupt = false;
    let mut prev_nav = cfg.booksize;

    let mut nav = Vec::with_capacity(n_dates);
    let mut returns = Vec::with_capacity(n_dates);
    let mut pnl = Vec::with_capacity(n_dates);
    let mut turnover = Vec::with_capacity(n_dates);
    let mut cash_ratio = Vec::with_capacity(n_dates);
    let mut n_holdings = Vec::with_capacity(n_dates);
    let mut realized_weights = vec![0.0_f64; cells];
    let mut attribution = IntradayExecutionAttribution::default();
    let mut cur_vals = vec![0.0_f64; n_assets];
    let mut cur_weights = vec![0.0_f64; n_assets];
    let mut target_vals = vec![0.0_f64; n_assets];

    for t in 0..n_dates {
        let row_off = t * n_assets;
        let c_row = cfg.close.get(row_off..row_off + n_assets).ok_or_else(|| {
            ExecError::Internal("run_intraday_replay: close row out of bounds".into())
        })?;
        let fb_row = cfg
            .fallback_exec_px
            .get(row_off..row_off + n_assets)
            .ok_or_else(|| {
                ExecError::Internal(
                    "run_intraday_replay: fallback_exec_px row out of bounds".into(),
                )
            })?;
        let cb_row = cfg
            .can_buy
            .get(row_off..row_off + n_assets)
            .ok_or_else(|| {
                ExecError::Internal("run_intraday_replay: can_buy row out of bounds".into())
            })?;
        let cs_row = cfg
            .can_sell
            .get(row_off..row_off + n_assets)
            .ok_or_else(|| {
                ExecError::Internal("run_intraday_replay: can_sell row out of bounds".into())
            })?;
        let tw_row = cfg
            .target_weights
            .get(row_off..row_off + n_assets)
            .ok_or_else(|| {
                ExecError::Internal("run_intraday_replay: target_weights row out of bounds".into())
            })?;

        for (lp, &c) in last_px.iter_mut().zip(c_row.iter()) {
            if c.is_finite() && c > 0.0 {
                *lp = c;
            }
        }

        if bankrupt {
            nav.push(0.0);
            returns.push(0.0);
            pnl.push(0.0);
            turnover.push(0.0);
            cash_ratio.push(0.0);
            n_holdings.push(0);
            prev_nav = 0.0;
            continue;
        }

        let skip_today = cfg
            .skip_rebalance
            .and_then(|s| s.get(t).copied())
            .unwrap_or(false);
        let mut traded_notional = 0.0_f64;

        if t >= cfg.warmup_days && !skip_today {
            let pre_val: ValuationSummary = mark_to_market_into(
                cash,
                &shares,
                fb_row,
                Some(&last_px),
                cfg.contract_multipliers,
                cfg.allow_short,
                &mut cur_vals,
                &mut cur_weights,
            )
            .map_err(|e| {
                ExecError::Internal(format!(
                    "run_intraday_replay: pre-rebalance valuation failed: {e}"
                ))
            })?;
            let exec_eq = pre_val.nav;
            if exec_eq <= 0.0 {
                bankrupt = true;
                shares.fill(0.0);
                held_contract.fill(None);
                cash = 0.0;
                nav.push(0.0);
                pnl.push(-prev_nav);
                returns.push(if prev_nav > EPS { -1.0 } else { 0.0 });
                turnover.push(0.0);
                cash_ratio.push(0.0);
                n_holdings.push(0);
                prev_nav = 0.0;
                continue;
            }
            let _dz: DeadzoneSummary = apply_weight_deadzone_into(
                exec_eq,
                &cur_vals,
                &cur_weights,
                tw_row,
                cfg.min_trade_delta,
                cfg.allow_short,
                None,
                &mut target_vals,
            )
            .map_err(|e| {
                ExecError::Internal(format!("run_intraday_replay: deadzone failed: {e}"))
            })?;
            let day_routing = cfg
                .routing_symbols
                .and_then(|rs| rs.get(row_off..row_off + n_assets));
            let exec_date = cfg.dates.get(t).copied().ok_or_else(|| {
                ExecError::Internal("run_intraday_replay: date index out of bounds".into())
            })?;
            let buy_comm = cfg.buy_commission_rates.get(t).copied().unwrap_or(0.0);
            let sell_comm = cfg.sell_commission_rates.get(t).copied().unwrap_or(0.0);
            let buy_extra = cfg.buy_extra_rates.get(t).copied().unwrap_or(0.0);
            let sell_extra = cfg.sell_extra_rates.get(t).copied().unwrap_or(0.0);
            let day_res = execute_intraday_rebalance_step_with_options(
                index,
                IntradayDayExecutionRequest {
                    exec_date,
                    symbols: cfg.symbols,
                    shares: &mut shares,
                    cash,
                    target_vals: &target_vals,
                    fallback_exec_px: fb_row,
                    can_buy: cb_row,
                    can_sell: cs_row,
                    buy_fee_rate: buy_comm + buy_extra,
                    sell_fee_rate: sell_comm + sell_extra,
                    lot_size: cfg.lot_size,
                    lot_rounding: cfg.lot_rounding,
                    sell_before_buy: cfg.sell_before_buy,
                    max_vals: None,
                    exec_field: cfg.exec_field,
                },
                IntradayStepOptions {
                    allow_short: cfg.allow_short,
                    contract_multipliers: cfg.contract_multipliers,
                    min_commission: cfg.min_commission,
                    buy_commission_rate: Some(buy_comm),
                    sell_commission_rate: Some(sell_comm),
                    buy_extra_rate: buy_extra,
                    sell_extra_rate: sell_extra,
                    routing_symbols: day_routing,
                    held_contract: Some(&mut held_contract),
                },
            )?;
            cash = day_res.new_cash;
            traded_notional = day_res.total_traded_notional;
            merge_attribution(&mut attribution, &day_res.attribution);
        }

        // EOD mark-to-market: equity = cash + sum(shares[i] * close[i] * mult[i]).
        let rw_row = realized_weights
            .get_mut(row_off..row_off + n_assets)
            .ok_or_else(|| {
                ExecError::Internal(
                    "run_intraday_replay: realized_weights row out of bounds".into(),
                )
            })?;
        let eod_val: ValuationSummary = mark_to_market_into(
            cash,
            &shares,
            c_row,
            Some(&last_px),
            cfg.contract_multipliers,
            cfg.allow_short,
            &mut cur_vals,
            rw_row,
        )
        .map_err(|e| {
            ExecError::Internal(format!("run_intraday_replay: EOD valuation failed: {e}"))
        })?;
        let mut equity = eod_val.nav;
        let mut active_cnt = eod_val.active_holdings;
        let mut cash_ratio_day = eod_val.cash_ratio;
        if equity <= 0.0 {
            bankrupt = true;
            shares.fill(0.0);
            held_contract.fill(None);
            cash = 0.0;
            equity = 0.0;
            active_cnt = 0;
            cash_ratio_day = 0.0;
            rw_row.fill(0.0);
        }
        nav.push(equity);
        n_holdings.push(active_cnt);
        cash_ratio.push(cash_ratio_day);
        pnl.push(equity - prev_nav);
        returns.push(if prev_nav > EPS {
            equity / prev_nav - 1.0
        } else {
            0.0
        });
        turnover.push(if prev_nav > EPS {
            traded_notional / prev_nav
        } else {
            0.0
        });
        prev_nav = equity;
    }

    Ok(IntradayReplayResult {
        nav,
        returns,
        pnl,
        turnover,
        cash_ratio,
        n_holdings,
        realized_weights,
        held_contract,
        attribution,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::super::index::{MboEvent, MboEventType, PriceLevel, SnapshotBookEvent};
    use super::*;
    use crate::intraday::index::try_date_to_ymd_i32;

    fn snapshot_index_from_map(
        cutoff: Date,
        entries: Vec<(Date, &str, Vec<SnapshotBookEvent>)>,
    ) -> IntradayMatchIndex {
        let mut map = BTreeMap::new();
        for (d, sym, evts) in entries {
            map.insert((try_date_to_ymd_i32(d).unwrap(), sym.to_string()), evts);
        }
        IntradayMatchIndex::from_snapshot_sessions(try_date_to_ymd_i32(cutoff).unwrap(), map)
    }

    fn mbo_index_from_map(
        cutoff: Date,
        entries: Vec<(Date, &str, Vec<MboEvent>)>,
    ) -> IntradayMatchIndex {
        let mut map = BTreeMap::new();
        for (d, sym, evts) in entries {
            map.insert((try_date_to_ymd_i32(d).unwrap(), sym.to_string()), evts);
        }
        IntradayMatchIndex::from_mbo_sessions(try_date_to_ymd_i32(cutoff).unwrap(), map)
    }

    fn simple_snap(bid: f64, ask: f64, qty: f64) -> SnapshotBookEvent {
        SnapshotBookEvent {
            timestamp_us: 1_000,
            seq: 0,
            bids: vec![PriceLevel { price: bid, qty }],
            asks: vec![PriceLevel { price: ask, qty }],
            last_px: Some(0.5 * (bid + ask)),
            limit_up: None,
            limit_down: None,
        }
    }

    #[test]
    fn af114_af119_signed_short_settlement_multiplier_and_bankruptcy_freeze() {
        let d0 = Date::from_civil(2024, 3, 1).unwrap();
        let d1 = Date::from_civil(2024, 3, 4).unwrap();
        let d2 = Date::from_civil(2024, 3, 5).unwrap();
        let idx = snapshot_index_from_map(
            d2,
            vec![
                (d0, "IF", vec![simple_snap(100.0, 100.0, 100.0)]),
                (d1, "IF", vec![simple_snap(100.0, 100.0, 100.0)]),
                (d2, "IF", vec![simple_snap(250.0, 250.0, 100.0)]),
            ],
        );

        let symbols = vec!["IF".to_string()];
        let mults = [10.0];
        let cfg = IntradayReplayConfig {
            dates: &[d0, d1, d2],
            symbols: &symbols,
            close: &[100.0, 90.0, 250.0],
            fallback_exec_px: &[100.0, 100.0, 250.0],
            can_buy: &[true; 3],
            can_sell: &[true; 3],
            target_weights: &[0.0, -1.0, -1.0],
            booksize: 10_000.0,
            warmup_days: 1,
            allow_short: true,
            contract_multipliers: Some(&mults),
            routing_symbols: None,
            buy_commission_rates: &[0.0; 3],
            sell_commission_rates: &[0.0; 3],
            buy_extra_rates: &[0.0; 3],
            sell_extra_rates: &[0.0; 3],
            min_commission: 0.0,
            lot_size: Some(1.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            exec_field: "open",
            min_trade_delta: 0.0,
            skip_rebalance: Some(&[false, false, true]),
        };

        let out = run_intraday_replay(&idx, &cfg).unwrap();
        assert!((out.nav[0] - 10_000.0).abs() < 1e-9);
        assert!((out.nav[1] - 11_000.0).abs() < 1e-9);
        assert!((out.realized_weights[1] - (-9_000.0 / 11_000.0)).abs() < 1e-9);
        assert_eq!(out.nav[2], 0.0);
        assert_eq!(out.realized_weights[2], 0.0);
        assert_eq!(out.n_holdings[2], 0);
    }

    #[test]
    fn af134_min_commission_floor_isolated_from_statutory_tax() {
        let d0 = Date::from_civil(2024, 3, 1).unwrap();
        let idx = snapshot_index_from_map(
            d0,
            vec![(d0, "000001.SZ", vec![simple_snap(10.0, 10.0, 10_000.0)])],
        );
        let symbols = vec!["000001.SZ".to_string()];
        let mut shares = vec![100.0];
        let res = execute_intraday_rebalance_step_with_options(
            &idx,
            IntradayDayExecutionRequest {
                exec_date: d0,
                symbols: &symbols,
                shares: &mut shares,
                cash: 10_000.0,
                target_vals: &[0.0],
                fallback_exec_px: &[10.0],
                can_buy: &[true],
                can_sell: &[true],
                buy_fee_rate: 0.00025 + 0.0000641,
                sell_fee_rate: 0.00025 + 0.0005641,
                lot_size: Some(100.0),
                lot_rounding: LotRoundingPolicy::Floor,
                sell_before_buy: true,
                max_vals: None,
                exec_field: "open",
            },
            IntradayStepOptions {
                min_commission: 5.0,
                buy_commission_rate: Some(0.00025),
                sell_commission_rate: Some(0.00025),
                buy_extra_rate: 0.0000641,
                sell_extra_rate: 0.0005641,
                ..Default::default()
            },
        )
        .unwrap();
        let expected_fee = 5.0 + 1_000.0 * 0.0005641;
        assert_eq!(shares[0], 0.0);
        assert!((res.new_cash - (10_000.0 + 1_000.0 - expected_fee)).abs() < 1e-9);
    }

    #[test]
    fn af130_dominant_contract_two_leg_roll_executes_against_old_and_new_books() {
        let d0 = Date::from_civil(2024, 3, 1).unwrap();
        let d1 = Date::from_civil(2024, 3, 4).unwrap();
        let d2 = Date::from_civil(2024, 3, 5).unwrap();
        let idx = snapshot_index_from_map(
            d2,
            vec![
                (d1, "IF2403", vec![simple_snap(99.0, 100.0, 100.0)]),
                (d2, "IF2403", vec![simple_snap(105.0, 106.0, 100.0)]),
                (d2, "IF2406", vec![simple_snap(109.0, 110.0, 100.0)]),
            ],
        );
        let symbols = vec!["IF".to_string()];
        let routing = vec![
            Some("IF2403".to_string()),
            Some("IF2403".to_string()),
            Some("IF2406".to_string()),
        ];
        let mults = [10.0];
        let cfg = IntradayReplayConfig {
            dates: &[d0, d1, d2],
            symbols: &symbols,
            close: &[100.0, 105.0, 112.0],
            fallback_exec_px: &[100.0, 100.0, 105.0],
            can_buy: &[true; 3],
            can_sell: &[true; 3],
            target_weights: &[0.0, 1.0, 1.0],
            booksize: 10_000.0,
            warmup_days: 1,
            allow_short: true,
            contract_multipliers: Some(&mults),
            routing_symbols: Some(&routing),
            buy_commission_rates: &[0.0; 3],
            sell_commission_rates: &[0.0; 3],
            buy_extra_rates: &[0.0; 3],
            sell_extra_rates: &[0.0; 3],
            min_commission: 0.0,
            lot_size: Some(1.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            exec_field: "open",
            min_trade_delta: 0.0,
            skip_rebalance: None,
        };
        let out = run_intraday_replay(&idx, &cfg).unwrap();
        assert_eq!(out.held_contract, vec![Some("IF2406".to_string())]);
        assert_eq!(out.attribution.total_orders, 3);
        assert_eq!(out.attribution.filled_orders, 3);
        assert!(
            (out.nav[2] - 10_680.0).abs() < 1e-6,
            "nav[2]={}",
            out.nav[2]
        );
    }

    #[test]
    fn lob_fifo_queue_modify_priority_and_cutoff_violation() {
        let d0 = Date::from_civil(2024, 3, 1).unwrap();
        let d1 = Date::from_civil(2024, 3, 4).unwrap();
        let evts = vec![
            MboEvent {
                timestamp_us: 100,
                source_rank: 0,
                seq: 0,
                event_type: MboEventType::Add,
                side: Some(BookSide::Buy),
                price: 10.00,
                qty: 200.0,
                order_id: 1,
                bid_order_id: 0,
                ask_order_id: 0,
            },
            MboEvent {
                timestamp_us: 101,
                source_rank: 0,
                seq: 1,
                event_type: MboEventType::Add,
                side: Some(BookSide::Sell),
                price: 10.02,
                qty: 100.0,
                order_id: 2,
                bid_order_id: 0,
                ask_order_id: 0,
            },
            // Modify order 1 down to 100 -> preserves priority ahead of our passive bid!
            MboEvent {
                timestamp_us: 200,
                source_rank: 0,
                seq: 2,
                event_type: MboEventType::Modify,
                side: Some(BookSide::Buy),
                price: 10.00,
                qty: 100.0,
                order_id: 1,
                bid_order_id: 0,
                ask_order_id: 0,
            },
            // Trade 150 at 10.00 -> consumes order 1 (100) then spills 50 into our passive bid!
            MboEvent {
                timestamp_us: 300,
                source_rank: 1,
                seq: 3,
                event_type: MboEventType::Trade,
                side: Some(BookSide::Sell),
                price: 10.00,
                qty: 150.0,
                order_id: 0,
                bid_order_id: 1,
                ask_order_id: 0,
            },
        ];
        let idx = mbo_index_from_map(d0, vec![(d0, "AAA", evts)]);
        assert_eq!(idx.mode(), IntradayMatchMode::Lob);
        assert_eq!(idx.event_count(), 4);
        assert!(idx.has_session(d0, "AAA"));
        assert!(!idx.has_session(d1, "AAA"));

        // Passive VWAP buy of 100 shares at bid=10.00 -> receives 50-share spillover partial fill.
        let syms = vec!["AAA".to_string()];
        let mut shares = vec![0.0];
        let res = execute_intraday_rebalance_step(
            &idx,
            IntradayDayExecutionRequest {
                exec_date: d0,
                symbols: &syms,
                shares: &mut shares,
                cash: 2_000.0,
                target_vals: &[1_001.0],
                fallback_exec_px: &[10.01],
                can_buy: &[true],
                can_sell: &[true],
                buy_fee_rate: 0.0,
                sell_fee_rate: 0.0,
                lot_size: None,
                lot_rounding: LotRoundingPolicy::Floor,
                sell_before_buy: true,
                max_vals: None,
                exec_field: "vwap",
            },
        )
        .unwrap();
        assert!((shares[0] - 50.0).abs() < 1e-9);
        assert!((res.new_cash - 1_500.0).abs() < 1e-9);
        assert_eq!(res.attribution.partial_fill_orders, 1);

        // Post-cutoff execution fails closed with ExecError::CutoffViolation.
        let mut sh2 = vec![0.0];
        let err = execute_intraday_rebalance_step(
            &idx,
            IntradayDayExecutionRequest {
                exec_date: d1,
                symbols: &syms,
                shares: &mut sh2,
                cash: 2_000.0,
                target_vals: &[1_000.0],
                fallback_exec_px: &[10.0],
                can_buy: &[true],
                can_sell: &[true],
                buy_fee_rate: 0.0,
                sell_fee_rate: 0.0,
                lot_size: None,
                lot_rounding: LotRoundingPolicy::Floor,
                sell_before_buy: true,
                max_vals: None,
                exec_field: "open",
            },
        )
        .unwrap_err();
        assert_eq!(err, ExecError::CutoffViolation);
    }
}
