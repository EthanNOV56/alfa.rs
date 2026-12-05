//! Parent-order target-delta computation against L0 `TieredAccountSnapshot`.
//!
//! Computes executable rebalance deltas by netting settled inventory + pending
//! buys - pending sells (`net_effective_qty`) and optionally clamping sells to
//! T+1 `remaining_sellable_qty`, with zero dependency on `alfars-executor` or
//! `alfars-data`.

use std::collections::{BTreeMap, BTreeSet};

use alfars_contracts::trading::account_snapshot::TieredAccountSnapshot;
use alfars_core::ids::InstrumentId;

use crate::error::PortfolioError;
use crate::plan::{RebalancePlan, plan_rebalance};
use crate::target::TargetPosition;

const EPS: f64 = 1e-12;

/// Executable parent-order delta for one instrument against a `TieredAccountSnapshot`.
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
/// `TieredAccountSnapshot`.
///
/// - `effective_qty = settled_qty + pending_buy_qty - pending_sell_qty`
/// - `raw_delta = target_qty - effective_qty`
/// - When `enforce_t1_sell_cap` is `true` and `raw_delta < 0.0`, the sell size is
///   clamped to `snapshot.remaining_sellable_qty(instrument)` and
///   `sell_capped_by_t1` is set to `true` whenever clamping occurs.
pub fn compute_parent_target_deltas(
    targets: &[TargetPosition],
    snapshot: &TieredAccountSnapshot,
    prices: Option<&BTreeMap<InstrumentId, f64>>,
    enforce_t1_sell_cap: bool,
) -> Result<Vec<ParentTargetDelta>, PortfolioError> {
    snapshot
        .validate()
        .map_err(|error| PortfolioError::InvalidRequest {
            detail: format!("invalid tiered account snapshot: {error}"),
        })?;

    let mut seen = BTreeSet::new();
    let mut sorted_targets = Vec::with_capacity(targets.len());
    for target in targets {
        let inst = *target.instrument();
        if !seen.insert(inst) {
            return Err(PortfolioError::MergeConflict { instrument: inst });
        }
        if !target.quantity().is_finite() || !target.value.is_finite() {
            return Err(PortfolioError::InvalidRequest {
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

/// Compute parent target deltas against `snapshot` and build a cash-checked
/// `RebalancePlan` using `snapshot.cash_available` as the spendable cash budget.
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
            orig.semantics.clone(),
            orig.at,
            delta.estimated_notional,
        ));
    }

    let plan = plan_rebalance(&delta_targets, snapshot.cash_available)?;
    Ok((deltas, plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::OrderSide;
    use crate::semantics::{PositionSemantics, PriceTiming, SemanticsKind};
    use alfars_contracts::governance::risk_exec_facts::AccountId;
    use alfars_contracts::trading::account_snapshot::PositionTier;
    use alfars_core::time::Timestamp;

    fn semantics() -> PositionSemantics {
        PositionSemantics {
            kind: SemanticsKind::Shares,
            price_timing: PriceTiming::PrevClose,
        }
    }

    fn target(id: u64, qty: f64, price: f64) -> TargetPosition {
        TargetPosition::new(
            InstrumentId::new(id),
            qty,
            semantics(),
            Timestamp::from_micros(100),
            qty * price,
        )
    }

    fn snapshot_with(
        cash_available: f64,
        cash_reserved: f64,
        tiers: Vec<PositionTier>,
    ) -> TieredAccountSnapshot {
        let positions = tiers.into_iter().map(|t| (t.instrument, t)).collect();
        TieredAccountSnapshot::new(
            AccountId(1),
            Timestamp::from_micros(100),
            cash_available,
            cash_reserved,
            positions,
            cash_available + cash_reserved,
            1,
        )
        .unwrap()
    }

    #[test]
    fn pending_buy_and_sell_netting_prevents_over_ordering() {
        let i1 = InstrumentId::new(1);
        let i2 = InstrumentId::new(2);
        // i1: settled=200, pending_buy=100 -> effective=300; target=350 -> buy only 50
        // i2: settled=400, pending_sell=150 -> effective=250; target=200 -> sell only 50
        let snap = snapshot_with(
            100_000.0,
            10_000.0,
            vec![
                PositionTier::new(i1, 200.0, 200.0, 100.0, 0.0).unwrap(),
                PositionTier::new(i2, 400.0, 400.0, 0.0, 150.0).unwrap(),
            ],
        );
        let targets = vec![target(1, 350.0, 20.0), target(2, 200.0, 10.0)];

        let deltas = compute_parent_target_deltas(&targets, &snap, None, true).unwrap();
        assert_eq!(deltas.len(), 2);

        assert_eq!(deltas[0].instrument, i1);
        assert_eq!(deltas[0].effective_qty, 300.0);
        assert_eq!(deltas[0].raw_delta, 50.0);
        assert_eq!(deltas[0].executable_delta, 50.0);
        assert!(!deltas[0].sell_capped_by_t1);
        assert_eq!(deltas[0].estimated_notional, 1000.0);

        assert_eq!(deltas[1].instrument, i2);
        assert_eq!(deltas[1].effective_qty, 250.0);
        assert_eq!(deltas[1].raw_delta, -50.0);
        assert_eq!(deltas[1].executable_delta, -50.0);
        assert!(!deltas[1].sell_capped_by_t1);
        assert_eq!(deltas[1].estimated_notional, -500.0);
    }

    #[test]
    fn t1_sell_cap_clamps_locked_inventory_and_flags_delta() {
        let i1 = InstrumentId::new(10);
        // Settled 500, but only 200 unlocked/T+1-settled, and 50 already in pending_sell
        // => effective_qty = 450, remaining_sellable_qty = 150.
        // Target = 100 => raw_delta = -350, clamped to -150 with sell_capped_by_t1 = true.
        let snap = snapshot_with(
            50_000.0,
            0.0,
            vec![PositionTier::new(i1, 500.0, 200.0, 0.0, 50.0).unwrap()],
        );
        let targets = vec![target(10, 100.0, 15.0)];

        let capped = compute_parent_target_deltas(&targets, &snap, None, true).unwrap();
        assert_eq!(capped[0].effective_qty, 450.0);
        assert_eq!(capped[0].raw_delta, -350.0);
        assert_eq!(capped[0].executable_delta, -150.0);
        assert!(capped[0].sell_capped_by_t1);
        assert_eq!(capped[0].estimated_notional, -2250.0);

        // With T+1 cap disabled, full raw_delta is executable.
        let uncapped = compute_parent_target_deltas(&targets, &snap, None, false).unwrap();
        assert_eq!(uncapped[0].executable_delta, -350.0);
        assert!(!uncapped[0].sell_capped_by_t1);
    }

    #[test]
    fn liquidation_to_zero_uses_price_map_and_requires_price_when_absent() {
        let i1 = InstrumentId::new(20);
        let snap = snapshot_with(
            10_000.0,
            0.0,
            vec![PositionTier::new(i1, 300.0, 300.0, 0.0, 0.0).unwrap()],
        );
        let liq_target = vec![target(20, 0.0, 0.0)];

        // Without price map, zero target liquidation cannot infer a reference price.
        assert!(matches!(
            compute_parent_target_deltas(&liq_target, &snap, None, true),
            Err(PortfolioError::PriceUnavailable { .. })
        ));

        let prices = BTreeMap::from([(i1, 25.0)]);
        let (deltas, plan) =
            plan_rebalance_from_snapshot(&liq_target, &snap, Some(&prices), true).unwrap();
        assert_eq!(deltas[0].executable_delta, -300.0);
        assert_eq!(deltas[0].reference_price, 25.0);
        assert_eq!(deltas[0].estimated_notional, -7500.0);
        assert_eq!(plan.sequence.len(), 1);
        assert_eq!(plan.sequence[0].side, OrderSide::Sell);
        assert_eq!(plan.sequence[0].quantity, 300.0);
        assert_eq!(plan.cash_chain[0].amount, 7500.0);
    }

    #[test]
    fn rebalance_plan_enforces_cash_available_not_reserved_cash() {
        let i1 = InstrumentId::new(30);
        let i2 = InstrumentId::new(31);
        // Only 1_000 available (50_000 reserved must NOT be spent!).
        // Selling 100 of i1 @ 10.0 yields +1_000 proceeds => total buying power = 2_000.
        let snap = snapshot_with(
            1_000.0,
            50_000.0,
            vec![PositionTier::new(i1, 100.0, 100.0, 0.0, 0.0).unwrap()],
        );
        let prices = BTreeMap::from([(i1, 10.0), (i2, 20.0)]);

        // Buying 100 of i2 @ 20.0 costs 2_000 == 1_000 available + 1_000 proceeds -> OK.
        let ok_targets = vec![target(30, 0.0, 0.0), target(31, 100.0, 20.0)];
        let (_, plan) =
            plan_rebalance_from_snapshot(&ok_targets, &snap, Some(&prices), true).unwrap();
        assert_eq!(plan.sequence.len(), 2);

        // Buying 101 of i2 @ 20.0 costs 2_020 > 2_000 -> BudgetMismatch (reserved cash ignored).
        let over_targets = vec![target(30, 0.0, 0.0), target(31, 101.0, 20.0)];
        assert!(matches!(
            plan_rebalance_from_snapshot(&over_targets, &snap, Some(&prices), true),
            Err(PortfolioError::BudgetMismatch { .. })
        ));
    }
}
