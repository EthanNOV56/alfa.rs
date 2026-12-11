//! Parent-order rebalance planning against L0 `TieredAccountSnapshot`.
//!
//! Computes executable rebalance deltas by netting settled inventory + pending
//! buys - pending sells (`net_effective_qty`) and optionally clamping sells to
//! T+1 `remaining_sellable_qty`, with zero dependency on `alfars-executor` or
//! `alfars-data`.

use std::collections::{BTreeMap, BTreeSet};

use alfars_contracts::trading::account_snapshot::TieredAccountSnapshot;
use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;

use crate::error::PortfolioError;
use crate::target::{
    CashEvent, ExecutionStep, OrderSide, RebalancePlan, SettlementTiming, TargetPosition,
};

const EPS: f64 = 1e-12;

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
