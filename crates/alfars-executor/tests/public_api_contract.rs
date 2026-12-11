//! External public-API contract tests for `alfars-executor` (ADR-015 Stages 1a–1b).
//!
//! Pure in-memory synthetic contract fixtures only (zero `std::fs`, zero `Command::new`,
//! zero imports from `alfars_executor::legacy::*`).

use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;
use alfars_executor::{
    Account, AccountId, AccountSnapshot, ContinuousSettlement, CostConfig, CostModelId, ExecError,
    FactorCostProfile, Fill, FillStatus, LotRoundingPolicy, LotSettlement, NavAccountConfig,
    NavAccountOutput, NavMode, NavSlippageModel, OrderId, RebalanceSchedule, T1CostDecl, T1Nav,
    TieredAccountSnapshot, TradableState, compute_fill_cost, run_nav_account_closed_loop,
    run_nav_account_weights, settle_continuous_rebalance, settle_lot_rebalance_step, t1_nav,
    t1_nav_flat_core,
};

#[test]
fn public_cost_and_tradability_contract() {
    let model_id = CostModelId(42);
    assert_eq!(model_id.0, 42);

    // CostConfig::estimate_total_cost: deterministic min-fee + slippage + impact + holding.
    let cfg = CostConfig::default();
    let est = cfg.estimate_total_cost(100.0, 10.0);
    // notional = 1_000 -> fee = max(0.3, 5.0) = 5.0, slippage = 1_000 * 0.5 / 10_000 = 0.05
    assert!((est - 5.05).abs() <= 1e-12);
    assert_eq!(cfg.estimate_total_cost(0.0, 10.0), 0.0);
    assert_eq!(cfg.estimate_total_cost(f64::NAN, 10.0), 0.0);

    // T1CostDecl & FactorCostProfile::AlphaBaseline validation.
    let alpha_cost: T1CostDecl = FactorCostProfile::AlphaBaseline.resolve();
    assert!(alpha_cost.validate().is_ok());
    assert_eq!(alpha_cost, T1CostDecl::defaults());

    let bad_cost = T1CostDecl {
        buy_fee: -0.001,
        ..alpha_cost
    };
    assert!(matches!(
        bad_cost.validate(),
        Err(ExecError::InvalidCost(_))
    ));

    // NavSlippageModel: Flat vs SqrtImpact.
    let flat = NavSlippageModel::Flat;
    assert_eq!(flat.impact_rate(100_000.0, Some(1_000_000.0)), 0.0);
    assert_eq!(
        flat.effective_rate(0.001, 100_000.0, Some(1_000_000.0)),
        0.001
    );

    let sqrt = NavSlippageModel::SqrtImpact {
        impact_bps: 10.0,
        adv_floor: 100_000.0,
    };
    // participation = 250_000 / 1_000_000 = 0.25 -> sqrt = 0.5 -> 10 bps * 0.5 = 5 bps = 5e-4
    let impact = sqrt.impact_rate(250_000.0, Some(1_000_000.0));
    assert!((impact - 5e-4).abs() <= 1e-15);
    assert!((sqrt.effective_rate(0.001, 250_000.0, Some(1_000_000.0)) - 0.0015).abs() <= 1e-15);

    // compute_fill_cost: brokerage-only minimum commission floor never swallows extra_rate (AF-134).
    let fill_cost = compute_fill_cost(10_000.0, false, 0.0003, 0.0015, 5.0);
    // max(3.0, 5.0) + 10_000 * 0.0015 = 5.0 + 15.0 = 20.0
    assert!((fill_cost - 20.0).abs() <= 1e-12);
    assert_eq!(compute_fill_cost(0.0, true, 0.0003, 0.001, 5.0), 0.0);

    // Unified L0b TradableState variants and repr(u8) stability.
    let states = [
        TradableState::Normal,
        TradableState::Suspended,
        TradableState::LimitUp,
        TradableState::LimitDown,
        TradableState::Delisted,
        TradableState::OutsideParticipation,
    ];
    assert_eq!(states.len(), 6);
    assert_ne!(TradableState::LimitUp, TradableState::LimitDown);
}

#[test]
fn public_account_lifecycle_and_snapshots_contract() {
    let mut acct = Account::new(AccountId(7));
    acct.seed_cash(50_000.0);

    let snap0: AccountSnapshot = acct.snapshot();
    assert_eq!(snap0.account, AccountId(7));
    assert_eq!(snap0.cash.cash, 50_000.0);
    assert_eq!(snap0.version, 0);

    let inst = InstrumentId::new(101);
    let buy = Fill {
        order_id: OrderId(1),
        instrument: inst,
        filled_qty: 1_000.0,
        price: 20.0,
        fees: 6.0,
        status: FillStatus::Filled,
        at: Timestamp::from_micros(10_000),
        event_id: None,
    };
    let st1 = acct.apply(&[buy], Timestamp::from_micros(10_000)).unwrap();
    assert_eq!(st1.version, 1);
    assert!((st1.cash.cash - (50_000.0 - 20_006.0)).abs() <= 1e-12);

    // Oversell is rejected transactionally without mutating account state.
    let bad_sell = Fill {
        order_id: OrderId(2),
        instrument: inst,
        filled_qty: -2_000.0,
        price: 21.0,
        fees: 5.0,
        status: FillStatus::Filled,
        at: Timestamp::from_micros(20_000),
        event_id: None,
    };
    assert_eq!(
        acct.apply(&[bad_sell], Timestamp::from_micros(20_000)),
        Err(ExecError::InsufficientPosition)
    );
    assert_eq!(acct.snapshot().version, 1);

    // Partial sell succeeds and updates cash + net position.
    let sell = Fill {
        order_id: OrderId(3),
        instrument: inst,
        filled_qty: -400.0,
        price: 22.0,
        fees: 10.0,
        status: FillStatus::Filled,
        at: Timestamp::from_micros(30_000),
        event_id: None,
    };
    let st2 = acct.apply(&[sell], Timestamp::from_micros(30_000)).unwrap();
    assert_eq!(st2.version, 2);
    assert!((st2.cash.cash - (29_994.0 + 8_800.0 - 10.0)).abs() <= 1e-12);

    // Three-tier snapshots via both `to_tiered_snapshot` and `to_account_snapshot`.
    let ts = Timestamp::from_micros(40_000);
    let tiered: TieredAccountSnapshot = acct.to_tiered_snapshot(ts, &[]).unwrap();
    let plain: TieredAccountSnapshot = acct.to_account_snapshot(ts).unwrap();
    assert_eq!(tiered, plain);
    assert_eq!(tiered.account, AccountId(7));
    assert!((tiered.cash_available - st2.cash.cash).abs() <= 1e-12);
    assert_eq!(tiered.positions[&inst].settled_qty, 600.0);
}

#[test]
fn public_t1_nav_and_flat_core_parity_contract() {
    let cost = T1CostDecl {
        buy_fee: 0.0005,
        sell_fee: 0.0015,
        buy_slippage: 0.0005,
        sell_slippage: 0.0005,
    };
    let weights_nested = vec![
        vec![0.0, 0.0],
        vec![0.6, 0.4],
        vec![0.3, 0.7],
        vec![0.5, 0.5],
    ];
    let closes_nested = vec![
        vec![10.0, 20.0],
        vec![10.5, 19.6],
        vec![10.8, 20.2],
        vec![11.0, 20.0],
    ];
    let execs_nested = vec![
        vec![10.0, 20.0],
        vec![10.2, 19.8],
        vec![10.6, 20.0],
        vec![10.9, 20.1],
    ];
    let flat_w: Vec<f64> = weights_nested.iter().flatten().copied().collect();
    let flat_c: Vec<f64> = closes_nested.iter().flatten().copied().collect();
    let flat_x: Vec<f64> = execs_nested.iter().flatten().copied().collect();

    for mode in [NavMode::Compound, NavMode::Additive] {
        let nested: T1Nav = t1_nav(
            &weights_nested,
            &closes_nested,
            &execs_nested,
            &cost,
            1_000_000.0,
            mode,
            None,
            None,
        );
        let flat: T1Nav = t1_nav_flat_core(
            &flat_w,
            &flat_c,
            &flat_x,
            4,
            2,
            &cost,
            1_000_000.0,
            mode,
            None,
            None,
        )
        .unwrap();
        assert_eq!(nested.nav.len(), 5);
        assert_eq!(nested.ret.len(), 4);
        assert!(flat.freeze_events.is_empty());
        for (a, b) in nested.nav.iter().zip(&flat.nav) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in nested.ret.iter().zip(&flat.ret) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    // Suspension freeze in `t1_nav_flat_core`: NaN exec on day 2 freezes rebalance and records event.
    let mut frozen_x = flat_x.clone();
    frozen_x[2 * 2] = f64::NAN;
    let frozen = t1_nav_flat_core(
        &flat_w,
        &flat_c,
        &frozen_x,
        4,
        2,
        &cost,
        1.0,
        NavMode::Compound,
        None,
        None,
    )
    .unwrap();
    assert_eq!(frozen.freeze_events.len(), 1);
    assert_eq!(frozen.freeze_events[0].instrument, 0);
    assert_eq!(frozen.freeze_events[0].start, 2);
    assert_eq!(frozen.freeze_events[0].days, 1);

    // Fail-closed shape & invalid-cost validation (zero panics).
    assert!(
        t1_nav_flat_core(
            &flat_w[..6],
            &flat_c,
            &flat_x,
            4,
            2,
            &cost,
            1.0,
            NavMode::Compound,
            None,
            None,
        )
        .is_err()
    );
    assert!(matches!(
        t1_nav_flat_core(
            &flat_w,
            &flat_c,
            &flat_x,
            4,
            2,
            &T1CostDecl {
                buy_fee: -0.01,
                ..cost
            },
            1.0,
            NavMode::Compound,
            None,
            None,
        ),
        Err(ExecError::InvalidCost(_))
    ));
}

#[test]
fn public_nav_account_settlement_and_schedule_contract() {
    // 1. Continuous settlement conserves equity & respects buy/sell tradability clamps.
    let old_vals = [400.0, 400.0];
    let target_vals = [700.0, 100.0];
    let cont: ContinuousSettlement = settle_continuous_rebalance(
        &old_vals,
        &target_vals,
        &[true, true],
        &[true, true],
        200.0,
        0.001,
        0.002,
        None,
        NavSlippageModel::Flat,
    );
    let post_equity: f64 = cont.new_vals.iter().sum::<f64>() + cont.new_cash + cont.total_fee;
    assert!((post_equity - 1_000.0).abs() <= 1e-10);
    assert!(cont.new_cash >= 0.0);

    // 2. Integer-lot settlement conserves equity with non-negative post-fee cash.
    let mut shares = [0.0, 200.0];
    let lot_out: LotSettlement = settle_lot_rebalance_step(
        &mut shares,
        &[10.0, 20.0],
        &[6_000.0, 2_000.0],
        &[true, true],
        &[true, true],
        6_000.0,
        0.001,
        0.002,
        100,
        None,
        NavSlippageModel::Flat,
        LotRoundingPolicy::Floor,
        None,
    );
    let lot_equity = shares[0] * 10.0 + shares[1] * 20.0 + lot_out.new_cash + lot_out.total_fee;
    assert!((lot_equity - 10_000.0).abs() <= 1e-9);
    assert!(lot_out.new_cash >= 0.0);

    // 3. `run_nav_account_weights` & `run_nav_account_closed_loop` with `RebalanceSchedule`.
    let cost = T1CostDecl {
        buy_fee: 0.0005,
        sell_fee: 0.0015,
        buy_slippage: 0.0005,
        sell_slippage: 0.0005,
    };
    let close = [10.0, 20.0, 10.5, 19.5, 11.0, 20.0, 10.8, 20.4];
    let exec = [10.0, 20.0, 10.4, 19.6, 10.9, 19.9, 10.8, 20.4];
    let weights = [0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.3, 0.7];
    let states = vec![TradableState::Normal; 8];
    let cfg = NavAccountConfig {
        booksize: 100_000.0,
        warmup_days: 1,
        schedule: RebalanceSchedule::Sparse { threshold: 0.05 },
        ..NavAccountConfig::default()
    };

    let out: NavAccountOutput = run_nav_account_weights(
        &weights, &close, &exec, &states, None, 4, 2, &cost, None, &cfg,
    )
    .unwrap();
    assert_eq!(out.nav.len(), 4);
    assert_eq!(out.ret.len(), 4);
    assert_eq!(out.turnover.len(), 4);
    assert_eq!(out.turnover[0], 0.0);
    assert!(out.turnover[1] > 0.0);
    // Day 2 has identical target weights [0.5, 0.5] and small drift < 0.05 -> Sparse skips trade!
    assert_eq!(out.turnover[2], 0.0);
    assert!(out.turnover[3] > 0.0);

    // Closed-loop callback with explicit targets matches daily schedule.
    let daily_cfg = NavAccountConfig {
        booksize: 100_000.0,
        warmup_days: 1,
        schedule: RebalanceSchedule::Daily,
        ..NavAccountConfig::default()
    };
    let w_out = run_nav_account_weights(
        &weights, &close, &exec, &states, None, 4, 2, &cost, None, &daily_cfg,
    )
    .unwrap();
    let cl_out = run_nav_account_closed_loop(
        &close,
        &exec,
        &states,
        None,
        4,
        2,
        &cost,
        None,
        &daily_cfg,
        &mut |t, _h_prev, _cb, _cs, _eq| Ok(Some(weights[t * 2..(t + 1) * 2].to_vec())),
    )
    .unwrap();
    assert_eq!(w_out.nav, cl_out.nav);
    assert_eq!(w_out.ret, cl_out.ret);
    assert_eq!(w_out.turnover, cl_out.turnover);
}
