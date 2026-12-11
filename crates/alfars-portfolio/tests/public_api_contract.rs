//! External public-API contract tests for `alfars-portfolio` (ADR-014 Stages 1–3).
//!
//! Pure in-memory synthetic contract fixtures only (zero `std::fs`, zero `Command::new`).

use std::collections::BTreeMap;

use alfars_contracts::governance::risk_exec_facts::AccountId;
use alfars_contracts::trading::account_snapshot::{PositionTier, TieredAccountSnapshot};
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, MarketTz, Timestamp};
use alfars_portfolio::{
    BlendedPortfolioTarget, DeadzoneSummary, FULL_EXIT_WEIGHT_EPS, IntegerParentIntent,
    IntegerTargetPlan, LONG_ONLY_ZERO_TOL, LotRoundingPolicy, OrderIntentInput, OrderSide,
    ParentTargetDelta, PlannedOrderIntent, PortfolioError, PortfolioRebalanceConfig,
    PortfolioRebalanceOutput, PositionSemantics, PriceTiming, RebalancePlan, SemanticsKind,
    SettlementTiming, SleeveAllocation, SleeveBlendConfig, SleeveBookSlice, TargetPosition,
    ValuationSummary, apply_weight_deadzone_into, blend_sleeves, floor_integer_lots,
    floor_quantity, mark_to_market_into, max_lots_for_cap, plan_integer_parent_intents,
    plan_order_intent, plan_portfolio_rebalance, plan_rebalance_from_snapshot,
    project_long_only_weights, round_order_qty, round_target_shares, round_to_board_lot,
    strict_marked_nav, weights_to_target_positions,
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

#[test]
fn public_valuation_deadzone_rounding_and_planning_stage2_contract() {
    // 1. Valuation + Deadzone pipeline.
    let shares = [137.0, 200.0];
    let prices = [10.0, f64::NAN];
    let fallback = [10.0, 25.0];
    let mut cur_vals = [0.0; 2];
    let mut cur_weights = [0.0; 2];
    let val: ValuationSummary = mark_to_market_into(
        3_630.0,
        &shares,
        &prices,
        Some(&fallback),
        None,
        false,
        &mut cur_vals,
        &mut cur_weights,
    )
    .unwrap();
    assert_eq!(val.nav, 10_000.0);
    assert_eq!(val.holdings_value, 6_370.0);
    assert_eq!(val.active_holdings, 2);
    assert!((val.cash_ratio - 0.363).abs() <= 1e-12);
    assert_eq!(
        strict_marked_nav(3_630.0, &[137.0, 200.0], &[10.0, 25.0]).unwrap(),
        10_000.0
    );

    let mut target_vals = [0.0; 2];
    let dz: DeadzoneSummary = apply_weight_deadzone_into(
        val.nav,
        &cur_vals,
        &cur_weights,
        &[0.0, 0.505],
        0.02,
        false,
        None,
        &mut target_vals,
    )
    .unwrap();
    assert_eq!(FULL_EXIT_WEIGHT_EPS, 1e-12);
    assert!(dz.any_trade);
    assert_eq!(dz.full_exit_count, 1);
    assert_eq!(dz.suppressed_count, 1);
    assert_eq!(target_vals[0], 0.0);
    assert_eq!(target_vals[1].to_bits(), cur_vals[1].to_bits());

    // 2. Rounding primitives.
    assert_eq!(
        max_lots_for_cap(0.0, 0.3, 100.0, Some(0.03 * 100_000.0)),
        Some(100.0)
    );
    assert_eq!(
        round_order_qty(137.0, Some(100.0), LotRoundingPolicy::Floor, 137.0, true),
        137.0
    );
    assert_eq!(
        round_target_shares(-2_500.0, 10.0, Some(100.0), LotRoundingPolicy::Floor),
        -200.0
    );
    assert_eq!(floor_quantity(237.5, 200.0, 1.0), 237.0);
    assert_eq!(floor_integer_lots(257, 100).unwrap(), 200);
    assert_eq!(round_to_board_lot(150.0, 100.0, OrderSide::Buy), 100.0);
    assert_eq!(round_to_board_lot(150.0, 100.0, OrderSide::Sell), 200.0);

    // 3. Planning primitives.
    let intent: PlannedOrderIntent = plan_order_intent(&OrderIntentInput {
        reference_price: 10.0,
        contract_multiplier: 1.0,
        current_shares: 137.0,
        target_value: target_vals[0],
        cap_value: None,
        can_buy: true,
        can_sell: true,
        allow_short: false,
        lot_size: Some(100.0),
        lot_rounding: LotRoundingPolicy::Floor,
        min_trade_notional: 1e-9,
    })
    .unwrap()
    .unwrap();
    assert_eq!(intent.side, OrderSide::Sell);
    assert_eq!(intent.quantity, 137.0);
    assert!(intent.is_full_close);

    let a = InstrumentId::new(1);
    let b = InstrumentId::new(2);
    let int_plan: IntegerTargetPlan = plan_integer_parent_intents(
        10_000.0,
        &[a, b],
        &[0.5, 0.0],
        &[0, 137],
        &[10.0, 10.0],
        &[100, 100],
        &[true, true],
    )
    .unwrap();
    let first: IntegerParentIntent = int_plan.intents[0];
    assert_eq!(first.instrument, b);
    assert_eq!(first.side, OrderSide::Sell);
    assert_eq!(first.quantity, 137);
    assert!(first.odd_lot_full_exit);

    let targets = weights_to_target_positions(
        &[a, b],
        &[0.6, 0.4],
        &[10.0, 20.0],
        10_000.0,
        Timestamp::from_micros(86_400_000_000),
        PositionSemantics {
            kind: SemanticsKind::Weight,
            price_timing: PriceTiming::PrevClose,
        },
    )
    .unwrap();
    assert_eq!(targets[0].quantity(), 600.0);
    assert_eq!(targets[0].value, 0.6);
    assert_eq!(targets[1].quantity(), 200.0);
    assert_eq!(targets[1].value, 0.4);
}

#[test]
fn public_plan_portfolio_rebalance_stage3_contract() {
    let cfg = PortfolioRebalanceConfig {
        min_trade_delta: 0.02,
        lot_size: Some(100.0),
        lot_rounding: LotRoundingPolicy::Nearest,
        min_trade_notional: 500.0,
        allow_short: false,
        allow_odd_lot_full_exit: true,
    };
    let out: PortfolioRebalanceOutput = plan_portfolio_rebalance(
        4_630.0,
        &[0.0, 137.0, 400.0],
        &[0.50, 0.0, 0.405],
        &[10.0, 10.0, 10.0],
        None,
        None,
        None,
        Some(&[3_000.0, f64::INFINITY, f64::INFINITY]),
        None,
        None,
        &cfg,
    )
    .unwrap();

    // NAV = 4_630 + 1_370 + 4_000 = 10_000.
    // Asset 0: buy capped at 3_000 -> 300 shares
    // Asset 1: odd-lot full exit 137 shares (cur_w = 0.137) -> Sell 137, is_full_close = true
    // Asset 2: |0.405 - 0.40| = 0.005 < 0.02 -> deadzone suppressed
    assert_eq!(out.valuation.nav, 10_000.0);
    assert_eq!(out.valuation.active_holdings, 2);
    assert_eq!(out.deadzone.suppressed_count, 1);
    assert_eq!(out.deadzone.full_exit_count, 1);
    assert_eq!(out.intents.len(), 2);
    assert_eq!(out.intents[0].asset_index, 1);
    assert_eq!(out.intents[0].side, OrderSide::Sell);
    assert_eq!(out.intents[0].quantity, 137.0);
    assert!(out.intents[0].is_full_close);
    assert_eq!(out.intents[1].asset_index, 0);
    assert_eq!(out.intents[1].side, OrderSide::Buy);
    assert_eq!(out.intents[1].quantity, 300.0);
    assert_eq!(out.intents[1].effective_target_value, 3_000.0);
}
