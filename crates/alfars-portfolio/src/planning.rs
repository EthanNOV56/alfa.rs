//! Parent-order rebalance planning primitives (`alfars-portfolio`, ADR-014).
//!
//! Consolidates target-notional parent order intent planning ([`plan_order_intent`]),
//! integer-share parent target activation ([`plan_integer_parent_intents`]), weight-to-target
//! position conversion ([`weights_to_target_positions`]), and T+1 `TieredAccountSnapshot`
//! netting ([`plan_rebalance_from_snapshot`]) with zero dependency on `alfars-executor`
//! or `alfars-data`.

use std::collections::{BTreeMap, BTreeSet};

use alfars_contracts::trading::account_snapshot::TieredAccountSnapshot;
use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;

use crate::deadzone::{DeadzoneSummary, apply_weight_deadzone_with_mask};
use crate::error::PortfolioError;
use crate::rounding::{
    LotRoundingPolicy, floor_integer_lots, max_lots_for_cap, round_order_qty, round_target_shares,
};
use crate::semantics::{PositionSemantics, SemanticsKind};
use crate::target::{
    CashEvent, ExecutionStep, OrderSide, RebalancePlan, SettlementTiming, TargetPosition,
};
use crate::valuation::{POSITION_EPS, ValuationSummary, mark_to_market_into};

const EPS: f64 = POSITION_EPS;
const NOTIONAL_EPS: f64 = 1e-9;

fn invalid(detail: impl Into<String>) -> PortfolioError {
    PortfolioError::InvalidInput {
        detail: detail.into(),
    }
}

/// Inputs for planning one asset's parent buy/sell order intent from a target notional.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrderIntentInput {
    /// Reference share/contract price (positive finite; non-positive/non-finite yields `Ok(None)`).
    pub reference_price: f64,
    /// Per-share/contract notional multiplier (`1.0` for cash equities; must be finite `> 0.0`).
    pub contract_multiplier: f64,
    /// Current signed share/contract position.
    pub current_shares: f64,
    /// Target signed position notional (post-deadzone).
    pub target_value: f64,
    /// Optional single-asset maximum long notional cap applied on buys.
    pub cap_value: Option<f64>,
    /// Buy tradability permission (e.g., not suspended / not limit-up).
    pub can_buy: bool,
    /// Sell tradability permission (e.g., not suspended / not limit-down).
    pub can_sell: bool,
    /// Whether negative target/current share positions are permitted.
    pub allow_short: bool,
    /// Optional lot size (`None` = continuous share quantity).
    pub lot_size: Option<f64>,
    /// Lot quantization policy (`Floor`, `Nearest`, `GreedyTopup`).
    pub lot_rounding: LotRoundingPolicy,
    /// Minimum absolute notional delta required to emit an order (floored internally at `1e-9`).
    pub min_trade_notional: f64,
}

/// Planned parent order intent emitted for one asset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlannedOrderIntent {
    /// Index of the asset in the caller's dense slice (`0` for standalone [`plan_order_intent`]).
    pub asset_index: usize,
    pub side: OrderSide,
    /// Positive order share/contract quantity (`> 1e-12`).
    pub quantity: f64,
    /// Effective target notional after applying any buy-side `cap_value`.
    pub effective_target_value: f64,
    /// Pre-trade marked notional `current_shares * reference_price * contract_multiplier`.
    pub current_value: f64,
    /// `true` when this order liquidates the position to zero (triggering odd-lot full-exit).
    pub is_full_close: bool,
}

/// Plan a single asset's parent buy/sell order intent from target notional, tradability flags,
/// cap ceiling, and lot rounding rules.
///
/// Rejects non-finite `current_shares`, non-finite `target_value`, non-finite/non-positive
/// `contract_multiplier`, non-finite/negative `min_trade_notional`, or `NaN` `cap_value`
/// with [`PortfolioError::InvalidInput`].
pub fn plan_order_intent(
    input: &OrderIntentInput,
) -> Result<Option<PlannedOrderIntent>, PortfolioError> {
    plan_order_intent_inner(input, true)
}

fn plan_order_intent_inner(
    input: &OrderIntentInput,
    allow_odd_lot_full_exit: bool,
) -> Result<Option<PlannedOrderIntent>, PortfolioError> {
    if !input.current_shares.is_finite() {
        return Err(invalid(format!(
            "order intent current_shares must be finite: {}",
            input.current_shares
        )));
    }
    if !input.target_value.is_finite() {
        return Err(invalid(format!(
            "order intent target_value must be finite: {}",
            input.target_value
        )));
    }
    if !input.contract_multiplier.is_finite() || input.contract_multiplier <= 0.0 {
        return Err(invalid(format!(
            "order intent contract_multiplier must be finite positive: {}",
            input.contract_multiplier
        )));
    }
    if !input.min_trade_notional.is_finite() || input.min_trade_notional < 0.0 {
        return Err(invalid(format!(
            "order intent min_trade_notional must be finite non-negative: {}",
            input.min_trade_notional
        )));
    }
    if input.cap_value.is_some_and(f64::is_nan) {
        return Err(invalid("order intent cap_value must not be NaN"));
    }

    let unit_px = input.reference_price * input.contract_multiplier;
    if !unit_px.is_finite() || unit_px <= EPS {
        return Ok(None);
    }
    let cur_val = input.current_shares * unit_px;
    let delta_val = input.target_value - cur_val;
    let notional_eps = input.min_trade_notional.max(NOTIONAL_EPS);
    if delta_val.abs() <= notional_eps {
        return Ok(None);
    }

    if delta_val < 0.0 {
        if !input.can_sell || (!input.allow_short && input.current_shares <= EPS) {
            return Ok(None);
        }
        let (qty, is_full_close) = if input.allow_short {
            if input.target_value.abs() <= NOTIONAL_EPS {
                let max_close = input.current_shares.max(0.0);
                let qty = round_order_qty(
                    max_close,
                    input.lot_size,
                    input.lot_rounding,
                    max_close,
                    allow_odd_lot_full_exit,
                );
                (qty, (max_close - qty).abs() <= EPS)
            } else if input.lot_size.is_some_and(|l| l.is_finite() && l > EPS) {
                let tgt_shares = round_target_shares(
                    input.target_value,
                    unit_px,
                    input.lot_size,
                    input.lot_rounding,
                );
                if !allow_odd_lot_full_exit && tgt_shares.abs() <= EPS && input.current_shares > EPS
                {
                    let max_close = input.current_shares;
                    let qty = round_order_qty(
                        max_close,
                        input.lot_size,
                        input.lot_rounding,
                        max_close,
                        false,
                    );
                    (qty, (max_close - qty).abs() <= EPS)
                } else {
                    (
                        (input.current_shares - tgt_shares).max(0.0),
                        tgt_shares.abs() <= EPS,
                    )
                }
            } else {
                (-delta_val / unit_px, false)
            }
        } else if input.target_value <= NOTIONAL_EPS {
            let qty = round_order_qty(
                input.current_shares,
                input.lot_size,
                input.lot_rounding,
                input.current_shares,
                allow_odd_lot_full_exit,
            );
            (qty, (input.current_shares - qty).abs() <= EPS)
        } else {
            let raw_qty = (-delta_val / unit_px).min(input.current_shares);
            (
                round_order_qty(
                    raw_qty,
                    input.lot_size,
                    input.lot_rounding,
                    input.current_shares,
                    false,
                ),
                false,
            )
        };
        if qty > EPS {
            Ok(Some(PlannedOrderIntent {
                asset_index: 0,
                side: OrderSide::Sell,
                quantity: qty,
                effective_target_value: input.target_value,
                current_value: cur_val,
                is_full_close,
            }))
        } else {
            Ok(None)
        }
    } else {
        if !input.can_buy {
            return Ok(None);
        }
        let eff_tgt_val = match input.cap_value {
            Some(cap) => {
                if input.allow_short {
                    input.target_value.min(cap)
                } else {
                    input.target_value.min(cap.max(0.0))
                }
            }
            None => input.target_value,
        };
        let eff_delta_val = eff_tgt_val - cur_val;
        if eff_delta_val <= notional_eps {
            return Ok(None);
        }
        let (qty, is_full_close) = if input.allow_short {
            if eff_tgt_val.abs() <= NOTIONAL_EPS && input.current_shares < -EPS {
                let max_cover = -input.current_shares;
                let qty = round_order_qty(
                    max_cover,
                    input.lot_size,
                    input.lot_rounding,
                    max_cover,
                    allow_odd_lot_full_exit,
                );
                (qty, (max_cover - qty).abs() <= EPS)
            } else if input.lot_size.is_some_and(|l| l.is_finite() && l > EPS) {
                let tgt_shares =
                    round_target_shares(eff_tgt_val, unit_px, input.lot_size, input.lot_rounding);
                if !allow_odd_lot_full_exit
                    && tgt_shares.abs() <= EPS
                    && input.current_shares < -EPS
                {
                    let max_cover = -input.current_shares;
                    let qty = round_order_qty(
                        max_cover,
                        input.lot_size,
                        input.lot_rounding,
                        max_cover,
                        false,
                    );
                    (qty, (max_cover - qty).abs() <= EPS)
                } else {
                    (
                        (tgt_shares - input.current_shares).max(0.0),
                        tgt_shares.abs() <= EPS,
                    )
                }
            } else {
                (eff_delta_val / unit_px, false)
            }
        } else {
            let valid_lot = input.lot_size.filter(|l| l.is_finite() && *l > EPS);
            let (raw_buy_qty, max_buy_qty) = match (input.cap_value, valid_lot) {
                (Some(cap), Some(lot)) => {
                    let cap_nonneg = cap.max(0.0);
                    let max_qty =
                        max_lots_for_cap(input.current_shares, unit_px, lot, Some(cap_nonneg))
                            .map_or(f64::INFINITY, |lots| lots * lot);
                    let raw = if input.target_value > cap_nonneg {
                        (input.target_value - cur_val) / unit_px
                    } else {
                        eff_delta_val / unit_px
                    };
                    (raw, max_qty)
                }
                (Some(cap), None) => (
                    eff_delta_val / unit_px,
                    ((cap.max(0.0) + NOTIONAL_EPS - cur_val).max(0.0)) / unit_px,
                ),
                (None, _) => (eff_delta_val / unit_px, f64::INFINITY),
            };
            (
                round_order_qty(
                    raw_buy_qty,
                    input.lot_size,
                    input.lot_rounding,
                    max_buy_qty,
                    false,
                ),
                false,
            )
        };
        if qty > EPS {
            Ok(Some(PlannedOrderIntent {
                asset_index: 0,
                side: OrderSide::Buy,
                quantity: qty,
                effective_target_value: eff_tgt_val,
                current_value: cur_val,
                is_full_close,
            }))
        } else {
            Ok(None)
        }
    }
}

/// Configuration for end-to-end stateless dense portfolio rebalance planning
/// ([`plan_portfolio_rebalance`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PortfolioRebalanceConfig {
    /// Minimum absolute weight delta `|w_target - w_current|` required to trade.
    /// Mandatory full liquidations (`|w_target| <= FULL_EXIT_WEIGHT_EPS`) always bypass this band.
    pub min_trade_delta: f64,
    /// Optional positive lot size (`None` = continuous share quantities).
    pub lot_size: Option<f64>,
    /// Integer-lot rounding policy (`Floor`, `Nearest`, `GreedyTopup`).
    pub lot_rounding: LotRoundingPolicy,
    /// Minimum absolute notional delta required to emit an order (floored internally at `1e-9`).
    pub min_trade_notional: f64,
    /// Whether negative target/current share positions are permitted.
    pub allow_short: bool,
    /// Whether full liquidations bypass `lot_size` to clear odd-lot residuals cleanly.
    pub allow_odd_lot_full_exit: bool,
}

/// Complete output of [`plan_portfolio_rebalance`], combining mark-to-market valuation,
/// weight-level deadzone filtering, and sells-first parent order intents.
#[derive(Debug, Clone, PartialEq)]
pub struct PortfolioRebalanceOutput {
    pub valuation: ValuationSummary,
    pub position_values: Vec<f64>,
    pub drifted_weights: Vec<f64>,
    pub target_values: Vec<f64>,
    pub deadzone: DeadzoneSummary,
    /// Planned parent order intents ordered deterministically sells-first, then buys,
    /// ascending `asset_index` within each side.
    pub intents: Vec<PlannedOrderIntent>,
}

/// Run the full stateless Depth-2 portfolio rebalance planning pipeline
/// (`mark_to_market_into` → `apply_weight_deadzone_into` → per-asset `plan_order_intent`,
/// emitting sells before buys and ascending `asset_index` within each side).
#[allow(
    clippy::too_many_arguments,
    reason = "stateless portfolio rebalance planner accepting explicit borrowed dense market slices"
)]
pub fn plan_portfolio_rebalance(
    cash: f64,
    current_shares: &[f64],
    target_weights: &[f64],
    valuation_prices: &[f64],
    exec_prices: Option<&[f64]>,
    fallback_prices: Option<&[f64]>,
    contract_multipliers: Option<&[f64]>,
    max_position_values: Option<&[f64]>,
    can_buy: Option<&[bool]>,
    can_sell: Option<&[bool]>,
    config: &PortfolioRebalanceConfig,
) -> Result<PortfolioRebalanceOutput, PortfolioError> {
    let n = current_shares.len();
    if target_weights.len() != n || valuation_prices.len() != n {
        return Err(invalid(format!(
            "portfolio rebalance slice length mismatch: current_shares={n}, target_weights={}, valuation_prices={}",
            target_weights.len(),
            valuation_prices.len()
        )));
    }
    if let Some(ep) = exec_prices
        && ep.len() != n
    {
        return Err(invalid(format!(
            "portfolio rebalance exec_prices length {} does not match current_shares length {n}",
            ep.len()
        )));
    }
    if let Some(fb) = fallback_prices
        && fb.len() != n
    {
        return Err(invalid(format!(
            "portfolio rebalance fallback_prices length {} does not match current_shares length {n}",
            fb.len()
        )));
    }
    if let Some(mults) = contract_multipliers
        && mults.len() != n
    {
        return Err(invalid(format!(
            "portfolio rebalance contract_multipliers length {} does not match current_shares length {n}",
            mults.len()
        )));
    }
    if let Some(caps) = max_position_values {
        if caps.len() != n {
            return Err(invalid(format!(
                "portfolio rebalance max_position_values length {} does not match current_shares length {n}",
                caps.len()
            )));
        }
        if let Some((idx, _)) = caps.iter().enumerate().find(|(_, c)| c.is_nan()) {
            return Err(invalid(format!(
                "portfolio rebalance max_position_values[{idx}] must not be NaN"
            )));
        }
    }
    if let Some(cb) = can_buy
        && cb.len() != n
    {
        return Err(invalid(format!(
            "portfolio rebalance can_buy length {} does not match current_shares length {n}",
            cb.len()
        )));
    }
    if let Some(cs) = can_sell
        && cs.len() != n
    {
        return Err(invalid(format!(
            "portfolio rebalance can_sell length {} does not match current_shares length {n}",
            cs.len()
        )));
    }
    if !config.min_trade_delta.is_finite() || config.min_trade_delta < 0.0 {
        return Err(invalid(format!(
            "portfolio rebalance min_trade_delta must be finite non-negative: {}",
            config.min_trade_delta
        )));
    }
    if !config.min_trade_notional.is_finite() || config.min_trade_notional < 0.0 {
        return Err(invalid(format!(
            "portfolio rebalance min_trade_notional must be finite non-negative: {}",
            config.min_trade_notional
        )));
    }
    if let Some(lot) = config.lot_size
        && (!lot.is_finite() || lot <= 0.0)
    {
        return Err(invalid(format!(
            "portfolio rebalance lot_size must be finite positive when provided: {lot}"
        )));
    }

    let mut position_values = vec![0.0_f64; n];
    let mut drifted_weights = vec![0.0_f64; n];
    let valuation = mark_to_market_into(
        cash,
        current_shares,
        valuation_prices,
        fallback_prices,
        contract_multipliers,
        config.allow_short,
        &mut position_values,
        &mut drifted_weights,
    )?;

    if valuation.nav <= EPS {
        return Ok(PortfolioRebalanceOutput {
            valuation,
            position_values,
            drifted_weights,
            target_values: vec![0.0_f64; n],
            deadzone: DeadzoneSummary {
                any_trade: false,
                suppressed_count: 0,
                full_exit_count: 0,
            },
            intents: Vec::new(),
        });
    }

    let active_exec_prices = exec_prices.unwrap_or(valuation_prices);
    let mut target_values = vec![0.0_f64; n];
    let mut traded_mask = vec![false; n];
    let deadzone = apply_weight_deadzone_with_mask(
        valuation.nav,
        &position_values,
        &drifted_weights,
        target_weights,
        config.min_trade_delta,
        config.allow_short,
        Some(active_exec_prices),
        &mut target_values,
        Some(&mut traded_mask),
    )?;

    let mut intents = Vec::new();
    for i in 0..n {
        if !traded_mask[i] {
            continue;
        }
        let mult = contract_multipliers
            .and_then(|s| s.get(i).copied())
            .unwrap_or(1.0);
        let cap_value = max_position_values.and_then(|s| s.get(i).copied());
        let buy_ok = can_buy.and_then(|s| s.get(i).copied()).unwrap_or(true);
        let sell_ok = can_sell.and_then(|s| s.get(i).copied()).unwrap_or(true);
        if let Some(mut intent) = plan_order_intent_inner(
            &OrderIntentInput {
                reference_price: active_exec_prices[i],
                contract_multiplier: mult,
                current_shares: current_shares[i],
                target_value: target_values[i],
                cap_value,
                can_buy: buy_ok,
                can_sell: sell_ok,
                allow_short: config.allow_short,
                lot_size: config.lot_size,
                lot_rounding: config.lot_rounding,
                min_trade_notional: config.min_trade_notional,
            },
            config.allow_odd_lot_full_exit,
        )? {
            intent.asset_index = i;
            intents.push(intent);
        }
    }

    intents.sort_by_key(|intent| (intent.side == OrderSide::Buy, intent.asset_index));

    Ok(PortfolioRebalanceOutput {
        valuation,
        position_values,
        drifted_weights,
        target_values,
        deadzone,
        intents,
    })
}

/// Integer-share parent trade intent produced by [`plan_integer_parent_intents`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegerParentIntent {
    /// Asset ordinal matching the caller's sorted `instruments` slice.
    pub instrument_ordinal: usize,
    pub instrument: InstrumentId,
    pub side: OrderSide,
    /// Positive integer share delta (`> 0`).
    pub quantity: u64,
    /// `true` iff `side == OrderSide::Sell && desired_quantity == 0 && odd_lot_sell_only_full_exit[i]`.
    pub odd_lot_full_exit: bool,
}

/// Complete integer-share sizing and parent-intent output for one target activation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegerTargetPlan {
    /// Lot-floored desired total share count per instrument (aligned 1-to-1 with `instruments`).
    pub desired_quantities: Vec<u64>,
    /// Non-zero parent trade intents sorted sells-first, then buys, ascending `instrument`.
    pub intents: Vec<IntegerParentIntent>,
}

/// Convert positive NAV and long-only target weights into increment-floored integer target
/// share counts and sell-first parent trade intents.
///
/// Rejects `!nav.is_finite() || nav <= 0.0`, mismatched slice lengths, any `!w.is_finite() || w < 0.0`,
/// any `!unit_price.is_finite() || unit_price <= 0.0` ([`PortfolioError::PriceUnavailable`]),
/// any `increment == 0` ([`PortfolioError::InvalidInput`]), or raw quantity `> u64::MAX as f64`
/// ([`PortfolioError::ResourceLimit`]).
pub fn plan_integer_parent_intents(
    nav: f64,
    instruments: &[InstrumentId],
    target_weights: &[f64],
    held_quantities: &[u64],
    unit_prices: &[f64],
    quantity_increments: &[u64],
    odd_lot_sell_only_full_exit: &[bool],
) -> Result<IntegerTargetPlan, PortfolioError> {
    if !nav.is_finite() || nav <= 0.0 {
        return Err(invalid(format!(
            "integer parent planning NAV must be finite positive: {nav}"
        )));
    }
    let n = instruments.len();
    if target_weights.len() != n
        || held_quantities.len() != n
        || unit_prices.len() != n
        || quantity_increments.len() != n
        || odd_lot_sell_only_full_exit.len() != n
    {
        return Err(invalid(format!(
            "integer parent planning slice length mismatch: instruments={n}, target_weights={}, held_quantities={}, unit_prices={}, quantity_increments={}, odd_lot_sell_only_full_exit={}",
            target_weights.len(),
            held_quantities.len(),
            unit_prices.len(),
            quantity_increments.len(),
            odd_lot_sell_only_full_exit.len()
        )));
    }

    let mut desired_quantities = Vec::with_capacity(n);
    let mut intents = Vec::new();
    for (
        instrument_ordinal,
        (((((&instrument, &weight), &held), &unit_price), &increment), &allow_odd_exit),
    ) in instruments
        .iter()
        .zip(target_weights)
        .zip(held_quantities)
        .zip(unit_prices)
        .zip(quantity_increments)
        .zip(odd_lot_sell_only_full_exit)
        .enumerate()
    {
        if !weight.is_finite() || weight < 0.0 {
            return Err(invalid(format!(
                "integer parent planning target_weights[{instrument_ordinal}] must be finite non-negative: {weight}"
            )));
        }
        if !unit_price.is_finite() || unit_price <= 0.0 {
            return Err(PortfolioError::PriceUnavailable {
                reason: format!(
                    "integer parent planning unit_prices[{instrument_ordinal}] must be finite positive: {unit_price}"
                ),
            });
        }
        if increment == 0 {
            return Err(invalid(format!(
                "integer parent planning quantity_increments[{instrument_ordinal}] must be positive"
            )));
        }
        let raw_qty = nav * weight / unit_price;
        if !raw_qty.is_finite() || raw_qty < 0.0 || raw_qty > u64::MAX as f64 {
            return Err(PortfolioError::ResourceLimit {
                detail: format!(
                    "integer parent planning target-share sizing overflow for instrument {}",
                    instrument.as_u64()
                ),
            });
        }
        let desired = floor_integer_lots(raw_qty.floor() as u64, increment)?;
        desired_quantities.push(desired);

        if desired > held {
            intents.push(IntegerParentIntent {
                instrument_ordinal,
                instrument,
                side: OrderSide::Buy,
                quantity: desired - held,
                odd_lot_full_exit: false,
            });
        } else if held > desired {
            intents.push(IntegerParentIntent {
                instrument_ordinal,
                instrument,
                side: OrderSide::Sell,
                quantity: held - desired,
                odd_lot_full_exit: desired == 0 && allow_odd_exit,
            });
        }
    }

    intents.sort_by_key(|intent| (intent.side == OrderSide::Buy, intent.instrument));
    Ok(IntegerTargetPlan {
        desired_quantities,
        intents,
    })
}

/// Convert target weights at a rebalance instant into validated [`TargetPosition`] records
/// using explicit `capital`, positive finite reference `prices`, and [`PositionSemantics`].
///
/// Sets `quantity = weights[i] * capital / prices[i]` and sets `value` to `weights[i]` when
/// `semantics.kind == SemanticsKind::Weight` or `weights[i] * capital` for `Amount` / `Shares`.
pub fn weights_to_target_positions(
    instruments: &[InstrumentId],
    weights: &[f64],
    prices: &[f64],
    capital: f64,
    at: Timestamp,
    semantics: PositionSemantics,
) -> Result<Vec<TargetPosition>, PortfolioError> {
    if instruments.is_empty() {
        return Err(invalid(
            "weights_to_target_positions requires at least one instrument",
        ));
    }
    if instruments.len() != weights.len() || instruments.len() != prices.len() {
        return Err(invalid(format!(
            "weights_to_target_positions length mismatch: instruments={}, weights={}, prices={}",
            instruments.len(),
            weights.len(),
            prices.len()
        )));
    }
    if !capital.is_finite() || capital <= 0.0 {
        return Err(invalid(format!(
            "weights_to_target_positions capital must be finite positive: {capital}"
        )));
    }

    let mut targets = Vec::with_capacity(instruments.len());
    for ((&instrument, &weight), &price) in instruments.iter().zip(weights).zip(prices) {
        if !weight.is_finite() {
            return Err(invalid(format!(
                "weights_to_target_positions weight must be finite for instrument {}: {weight}",
                instrument.as_u64()
            )));
        }
        if !price.is_finite() || price <= 0.0 {
            return Err(PortfolioError::PriceUnavailable {
                reason: format!(
                    "non-positive or non-finite reference price {price} for instrument {}",
                    instrument.as_u64()
                ),
            });
        }
        let notional = weight * capital;
        let quantity = notional / price;
        if !notional.is_finite() || !quantity.is_finite() {
            return Err(invalid(format!(
                "weights_to_target_positions overflowed target quantity for instrument {}",
                instrument.as_u64()
            )));
        }
        let value = match semantics.kind {
            SemanticsKind::Weight => weight,
            SemanticsKind::Amount | SemanticsKind::Shares => notional,
        };
        targets.push(TargetPosition::new(
            instrument, quantity, semantics, at, value,
        ));
    }
    Ok(targets)
}

/// Executable parent-order delta for one instrument against a [`TieredAccountSnapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct ParentTargetDelta {
    pub instrument: InstrumentId,
    pub target_qty: f64,
    pub effective_qty: f64,
    pub raw_delta: f64,
    pub executable_delta: f64,
    pub sell_capped_by_t1: bool,
    pub reference_price: f64,
    pub estimated_notional: f64,
}

fn resolve_reference_price(
    target: &TargetPosition,
    raw_delta: f64,
    prices: Option<&BTreeMap<InstrumentId, f64>>,
) -> Result<f64, PortfolioError> {
    let inst = *target.instrument();
    if let Some(price_map) = prices
        && let Some(&price) = price_map.get(&inst)
    {
        if !price.is_finite() || price <= 0.0 {
            return Err(PortfolioError::PriceUnavailable {
                reason: format!(
                    "non-positive or non-finite reference price {price} for instrument {}",
                    inst.as_u64()
                ),
            });
        }
        return Ok(price);
    }

    let qty = target.quantity();
    if qty.abs() > EPS {
        let derived = target.value / qty;
        if derived.is_finite() && derived > 0.0 {
            return Ok(derived);
        }
        return Err(PortfolioError::PriceUnavailable {
            reason: format!(
                "cannot derive positive finite reference price from target value/qty for instrument {}",
                inst.as_u64()
            ),
        });
    }

    if raw_delta.abs() <= EPS {
        return Ok(0.0);
    }

    Err(PortfolioError::PriceUnavailable {
        reason: format!(
            "reference price map required to price zero-target liquidation for instrument {}",
            inst.as_u64()
        ),
    })
}

/// Compute per-instrument parent target deltas against a validated three-tier
/// [`TieredAccountSnapshot`].
///
/// - `effective_qty = settled_qty + pending_buy_qty - pending_sell_qty`
/// - `raw_delta = target_qty - effective_qty`
/// - When `enforce_t1_sell_cap` is `true` and `raw_delta < 0.0`, the sell size is
///   clamped to `snapshot.remaining_sellable_qty(instrument)` and
///   `sell_capped_by_t1` is set to `true` whenever clamping occurs.
pub(crate) fn compute_parent_target_deltas(
    targets: &[TargetPosition],
    snapshot: &TieredAccountSnapshot,
    prices: Option<&BTreeMap<InstrumentId, f64>>,
    enforce_t1_sell_cap: bool,
) -> Result<Vec<ParentTargetDelta>, PortfolioError> {
    snapshot
        .validate()
        .map_err(|error| PortfolioError::InvalidInput {
            detail: format!("invalid tiered account snapshot: {error}"),
        })?;

    let mut seen = BTreeSet::new();
    let mut sorted_targets = Vec::with_capacity(targets.len());
    for target in targets {
        let inst = *target.instrument();
        if !seen.insert(inst) {
            return Err(PortfolioError::DuplicateInstrument { instrument: inst });
        }
        if !target.quantity().is_finite() || !target.value.is_finite() {
            return Err(PortfolioError::InvalidInput {
                detail: format!(
                    "target quantity and value must be finite for instrument {}",
                    inst.as_u64()
                ),
            });
        }
        sorted_targets.push(target);
    }
    sorted_targets.sort_by_key(|t| t.instrument().as_u64());

    let mut deltas = Vec::with_capacity(sorted_targets.len());
    for target in sorted_targets {
        let inst = *target.instrument();
        let target_qty = target.quantity();
        let effective_qty = snapshot.net_effective_qty(inst);
        let raw_delta = target_qty - effective_qty;
        let reference_price = resolve_reference_price(target, raw_delta, prices)?;

        let (mut executable_delta, sell_capped_by_t1) = if raw_delta < -EPS && enforce_t1_sell_cap {
            let max_sell = snapshot.remaining_sellable_qty(inst);
            let desired_sell = -raw_delta;
            if desired_sell > max_sell + EPS {
                (if max_sell <= EPS { 0.0 } else { -max_sell }, true)
            } else {
                (raw_delta, false)
            }
        } else {
            (raw_delta, false)
        };

        if executable_delta.abs() <= EPS {
            executable_delta = 0.0;
        }
        let estimated_notional = executable_delta * reference_price;

        deltas.push(ParentTargetDelta {
            instrument: inst,
            target_qty,
            effective_qty,
            raw_delta,
            executable_delta,
            sell_capped_by_t1,
            reference_price,
            estimated_notional,
        });
    }

    Ok(deltas)
}

/// Assemble a cash-checked [`RebalancePlan`] from delta-expressed target positions.
///
/// Sells are emitted before buys within deterministic instrument-ID order; buys are checked
/// against `current_cash + sell_proceeds + 1e-8`.
pub(crate) fn build_rebalance_plan(
    targets: &[TargetPosition],
    current_cash: f64,
) -> Result<RebalancePlan, PortfolioError> {
    if !current_cash.is_finite() {
        return Err(PortfolioError::InvalidInput {
            detail: format!("available cash must be finite: {current_cash}"),
        });
    }
    let mut sequence = Vec::new();
    let mut cash_chain = Vec::new();
    let mut sell_total = 0.0_f64;
    let mut event_at = None;
    let mut sorted = targets.to_vec();
    sorted.sort_by_key(|t| t.instrument().as_u64());

    for t in &sorted {
        if t.quantity() != 0.0 && !t.value.is_finite() {
            return Err(PortfolioError::InvalidInput {
                detail: format!(
                    "target value must be finite (amount caliber = qty * reference price), instrument {}",
                    t.instrument().as_u64()
                ),
            });
        }
        if t.quantity() < 0.0 {
            sequence.push(ExecutionStep {
                instrument: *t.instrument(),
                side: OrderSide::Sell,
                quantity: -t.quantity(),
            });
            sell_total += -t.value;
            event_at.get_or_insert(t.at);
        }
    }
    for t in &sorted {
        if t.quantity() > 0.0 {
            sequence.push(ExecutionStep {
                instrument: *t.instrument(),
                side: OrderSide::Buy,
                quantity: t.quantity(),
            });
            event_at.get_or_insert(t.at);
        }
    }

    let at = event_at.unwrap_or_else(|| Timestamp::from_micros(0));
    cash_chain.push(CashEvent {
        at,
        amount: sell_total,
        available_at: SettlementTiming::T0,
    });
    let buy_total: f64 = sorted
        .iter()
        .filter(|t| t.quantity() > 0.0)
        .map(|t| t.value)
        .sum();
    if buy_total > current_cash + sell_total + 1e-8 {
        return Err(PortfolioError::BudgetMismatch {
            detail: format!("buy total {buy_total} > cash {current_cash} + proceeds {sell_total}"),
        });
    }
    Ok(RebalancePlan::from_parts(sorted, sequence, cash_chain))
}

/// Compute parent target deltas against `snapshot` and build a cash-checked
/// [`RebalancePlan`] using `snapshot.cash_available` as the spendable cash budget.
pub fn plan_rebalance_from_snapshot(
    targets: &[TargetPosition],
    snapshot: &TieredAccountSnapshot,
    prices: Option<&BTreeMap<InstrumentId, f64>>,
    enforce_t1_sell_cap: bool,
) -> Result<(Vec<ParentTargetDelta>, RebalancePlan), PortfolioError> {
    let deltas = compute_parent_target_deltas(targets, snapshot, prices, enforce_t1_sell_cap)?;
    let target_meta: BTreeMap<InstrumentId, &TargetPosition> =
        targets.iter().map(|t| (*t.instrument(), t)).collect();

    let mut delta_targets = Vec::with_capacity(deltas.len());
    for delta in &deltas {
        let orig = target_meta
            .get(&delta.instrument)
            .ok_or_else(|| PortfolioError::Internal {
                reason: format!(
                    "missing target metadata for instrument {}",
                    delta.instrument.as_u64()
                ),
            })?;
        delta_targets.push(TargetPosition::new(
            delta.instrument,
            delta.executable_delta,
            orig.semantics,
            orig.at,
            delta.estimated_notional,
        ));
    }

    let plan = build_rebalance_plan(&delta_targets, snapshot.cash_available)?;
    Ok((deltas, plan))
}
