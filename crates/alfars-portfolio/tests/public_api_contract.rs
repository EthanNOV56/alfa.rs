//! External public-API contract tests for `alfars-portfolio` (ADR-014 Stage 1).
//!
//! Pure in-memory synthetic contract fixtures only (zero `std::fs`, zero `Command::new`).

use std::collections::BTreeMap;

use alfars_contracts::governance::risk_exec_facts::AccountId;
use alfars_contracts::trading::account_snapshot::{PositionTier, TieredAccountSnapshot};
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, MarketTz, Timestamp};
use alfars_portfolio::{
    BlendedPortfolioTarget, LONG_ONLY_ZERO_TOL, OrderSide, ParentTargetDelta, PortfolioError,
    PositionSemantics, PriceTiming, RebalancePlan, SemanticsKind, SettlementTiming,
    SleeveAllocation, SleeveBlendConfig, SleeveBookSlice, TargetPosition, blend_sleeves,
    plan_rebalance_from_snapshot, project_long_only_weights,
};

#[test]
fn public_project_long_only_weights_contract() {
    let projected = project_long_only_weights(&[-LONG_ONLY_ZERO_TOL, 0.25, 0.75]).unwrap();
    assert_eq!(projected, vec![0.0, 0.25, 0.75]);
    assert!(!projected[0].is_sign_negative());

    assert!(matches!(
        project_long_only_weights(&[-1e-8, 0.5, 0.5]),
        Err(PortfolioError::InvalidInput { .. })
    ));
    assert!(matches!(
        project_long_only_weights(&[0.3, 0.3]),
        Err(PortfolioError::InvalidInput { .. })
    ));
}

#[test]
fn public_blend_sleeves_market_agnostic_contract() {
    let d1 = Date::from_civil(2025, 3, 3).unwrap();
    let d2 = Date::from_civil(2025, 3, 4).unwrap();
    let t1 = Timestamp::from_micros(u64::from(d1.days()) * 86_400_000_000 + 79_200_000_000); // 22:00 UTC
    let t2 = Timestamp::from_micros(u64::from(d2.days()) * 86_400_000_000 + 50_400_000_000); // 14:00 UTC

    let a = InstrumentId::new(101);
    let b = InstrumentId::new(202);
    let c = InstrumentId::new(303);

    let s0 = [
        SleeveBookSlice {
            rebalance_at: t1,
            instruments: &[a, b],
            weights: &[0.7, 0.3],
        },
        SleeveBookSlice {
            rebalance_at: t2,
            instruments: &[a, b],
            weights: &[0.4, 0.6],
        },
    ];
    let s1 = [SleeveBookSlice {
        rebalance_at: t1,
        instruments: &[b, c],
        weights: &[0.5, 0.5],
    }];

    // In Tokyo (+09:00), t1 (22:00 UTC on Mar 3) falls on civil date Mar 4, so [Mar 4, Mar 4] keeps both t1 and t2.
    let blended: BlendedPortfolioTarget = blend_sleeves(
        &[&s0, &s1],
        &SleeveBlendConfig {
            allocation: SleeveAllocation::Fixed(vec![0.6, 0.4]),
            market_tz: MarketTz::FixedOffsetMinutes(540),
            window: Some(DateRange::new(d2, d2).unwrap()),
            max_rebalance_dates: Some(8),
            max_assets: Some(8),
            max_target_cells: Some(64),
        },
    )
    .unwrap();

    assert_eq!(blended.dates, vec![t1, t2]);
    assert_eq!(blended.instruments, vec![a, b, c]);
    assert_eq!(blended.allocation_weights, vec![0.6, 0.4]);
    assert_eq!(blended.active_book_indices, vec![0, 0, 1, 0]);
    // Row 0: 0.6*[0.7, 0.3, 0.0] + 0.4*[0.0, 0.5, 0.5] = [0.42, 0.38, 0.20]
    // Row 1: 0.6*[0.4, 0.6, 0.0] + 0.4*[0.0, 0.5, 0.5] = [0.24, 0.56, 0.20]
    for (got, expected) in blended
        .weights
        .iter()
        .zip([0.42, 0.38, 0.20, 0.24, 0.56, 0.20])
    {
        assert!((got - expected).abs() <= LONG_ONLY_ZERO_TOL);
    }
}

#[test]
fn public_target_rebalance_and_snapshot_planning_contract() {
    let sem = PositionSemantics {
        kind: SemanticsKind::Shares,
        price_timing: PriceTiming::Latest,
    };
    let as_of = Timestamp::from_micros(1_000_000);
    let i1 = InstrumentId::new(11);
    let i2 = InstrumentId::new(22);

    let t1 = TargetPosition::new(i1, 0.0, sem, as_of, 0.0);
    let t2 = TargetPosition::new(i2, 300.0, sem, as_of, 300.0 * 15.0);
    let simple_plan = RebalancePlan::new(vec![t1.clone(), t2.clone()]).unwrap();
    assert_eq!(simple_plan.targets().len(), 2);

    let snap = TieredAccountSnapshot::new(
        AccountId(9),
        as_of,
        1_000.0,
        20_000.0,
        BTreeMap::from([(i1, PositionTier::new(i1, 500.0, 300.0, 0.0, 0.0).unwrap())]),
        21_000.0,
        1,
    )
    .unwrap();
    let prices = BTreeMap::from([(i1, 20.0), (i2, 15.0)]);

    // T+1 caps i1 sell to 300 shares (proceeds 6_000) + 1_000 available = 7_000 >= 4_500 buy.
    let (deltas, plan): (Vec<ParentTargetDelta>, RebalancePlan) =
        plan_rebalance_from_snapshot(&[t1, t2], &snap, Some(&prices), true).unwrap();
    assert_eq!(deltas.len(), 2);
    assert!(deltas[0].sell_capped_by_t1);
    assert_eq!(deltas[0].executable_delta, -300.0);
    assert_eq!(deltas[1].executable_delta, 300.0);

    assert_eq!(plan.sequence.len(), 2);
    assert_eq!(plan.sequence[0].side, OrderSide::Sell);
    assert_eq!(plan.sequence[0].quantity, 300.0);
    assert_eq!(plan.sequence[1].side, OrderSide::Buy);
    assert_eq!(plan.sequence[1].quantity, 300.0);
    assert_eq!(plan.cash_chain[0].amount, 6_000.0);
    assert_eq!(plan.cash_chain[0].available_at, SettlementTiming::T0);
}
