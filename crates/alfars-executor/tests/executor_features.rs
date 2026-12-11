use alfars_executor::legacy::serial_matrix::{
    ExecutionBenchmark, FixedBooksizeAdditive, NoExecutionReason, OrderExecutionModel,
    SizingPolicy, WeightRowState, serial_matrix_signed_general_writeoff,
    serial_matrix_t2_with_cost_schedule_and_skip,
};
use alfars_executor::{
    LotRoundingPolicy, MatrixCostDecl, NavAccountConfig, NavSlippageModel, RebalanceSchedule,
    TradableState, compute_fill_cost, run_nav_account_weights,
};

fn zero_cost() -> MatrixCostDecl {
    MatrixCostDecl {
        buy_fee: 0.0,
        sell_fee: 0.0,
        buy_slippage: 0.0,
        sell_slippage: 0.0,
    }
}

#[test]
fn signed_nav_shorting_cover_flat_liquidation_and_realized_weights() {
    // 4 days, 2 assets:
    // Day 0: warmup
    // Day 1: open [+0.5, -0.5] at px=[10, 10], eq=100 -> shares=[+5, -5], cash=100
    // Day 2: hold [+0.5, -0.5] at px=[12, 8] -> pre-trade eq=100 + 60 - 40 = 120 (+20%),
    //        rebalance to [+60, -60] -> shares=[+5, -7.5], cash=100 - (0 + -20) = 120, EOD eq=120
    // Day 3: flat [0.0, 0.0] at px=[12, 10] -> pre-trade eq=120 + 60 - 75 = 105 (-12.5%),
    //        close all -> shares=[0, 0], cash=105 == eq, n_holdings=0
    let close = [10.0, 10.0, 10.0, 10.0, 12.0, 8.0, 12.0, 10.0];
    let w = [0.0, 0.0, 0.5, -0.5, 0.5, -0.5, 0.0, 0.0];
    let states = vec![TradableState::Normal; 8];
    let cfg = NavAccountConfig {
        booksize: 100.0,
        warmup_days: 1,
        allow_short: true,
        ..Default::default()
    };

    let out = run_nav_account_weights(
        &w,
        &close,
        &close,
        &states,
        None,
        4,
        2,
        &zero_cost(),
        None,
        &cfg,
    )
    .unwrap();

    // Day 1: opened [+50, -50], total_traded=100, turnover=1.0, nav=100
    assert!((out.nav[1] - 100.0).abs() < 1e-12);
    assert!((out.turnover[1] - 1.0).abs() < 1e-12);
    assert_eq!(out.n_holdings[1], 2);
    assert!((out.realized_weights[2] - 0.5).abs() < 1e-12);
    assert!((out.realized_weights[3] - (-0.5)).abs() < 1e-12);
    assert!((out.cash_ratio[1] - 1.0).abs() < 1e-12);

    // Day 2: eq=120, ret=+20%, short increased by 20 notional => turnover=20/100=0.2
    assert!((out.nav[2] - 120.0).abs() < 1e-12);
    assert!((out.ret[2] - 0.2).abs() < 1e-12);
    assert!((out.turnover[2] - 0.2).abs() < 1e-12);
    assert!((out.realized_weights[4] - 0.5).abs() < 1e-12);
    assert!((out.realized_weights[5] - (-0.5)).abs() < 1e-12);

    // Day 3: liquidated to cash=105
    assert!((out.nav[3] - 105.0).abs() < 1e-12);
    assert!((out.ret[3] - (105.0 / 120.0 - 1.0)).abs() < 1e-12);
    assert_eq!(out.n_holdings[3], 0);
    assert!((out.cash_ratio[3] - 1.0).abs() < 1e-12);
    assert!((out.realized_weights[6]).abs() < 1e-12);
    assert!((out.realized_weights[7]).abs() < 1e-12);
    // Traded 60 (sell long) + 75 (buy to cover short) = 135; turnover = 135/120
    assert!((out.turnover[3] - 135.0 / 120.0).abs() < 1e-12);
}

#[test]
fn signed_nav_limit_lock_symmetry_blocks_both_long_and_short_directions() {
    // Day 0: warmup
    // Day 1: Normal -> open [+0.5, -0.5] at px=10 -> shares=[+5, -5], cash=100
    // Day 2: Asset 0 is LimitDown (cannot sell long to close),
    //        Asset 1 is LimitUp (cannot buy-to-cover short to close)!
    //        Target is [0.0, 0.0], so BOTH trades must be blocked -> 0 turnover, holdings unchanged!
    // Day 3: Normal -> both close cleanly!
    let close = [10.0, 10.0, 10.0, 10.0, 9.0, 11.0, 9.0, 11.0];
    let w = [0.0, 0.0, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0];
    let states = [
        TradableState::Normal,
        TradableState::Normal,
        TradableState::Normal,
        TradableState::Normal,
        TradableState::LimitDown,
        TradableState::LimitUp,
        TradableState::Normal,
        TradableState::Normal,
    ];
    let cfg = NavAccountConfig {
        booksize: 100.0,
        warmup_days: 1,
        allow_short: true,
        ..Default::default()
    };

    let out = run_nav_account_weights(
        &w,
        &close,
        &close,
        &states,
        None,
        4,
        2,
        &zero_cost(),
        None,
        &cfg,
    )
    .unwrap();

    // Day 2: blocked in both directions -> zero turnover, 2 holdings remain.
    // eq = 100 + 5*9 + (-5)*11 = 100 + 45 - 55 = 90.
    assert_eq!(out.turnover[2], 0.0);
    assert_eq!(out.n_holdings[2], 2);
    assert!((out.nav[2] - 90.0).abs() < 1e-12);
    assert!((out.realized_weights[4] - 45.0 / 90.0).abs() < 1e-12);
    assert!((out.realized_weights[5] - (-55.0 / 90.0)).abs() < 1e-12);

    // Day 3: Normal -> closes both cleanly -> 0 holdings, cash == nav == 90.
    assert_eq!(out.n_holdings[3], 0);
    assert!((out.nav[3] - 90.0).abs() < 1e-12);
    assert!((out.cash_ratio[3] - 1.0).abs() < 1e-12);
    assert!((out.turnover[3] - (45.0 + 55.0) / 90.0).abs() < 1e-12);
}

#[test]
fn signed_nav_bankruptcy_equity_floor_freezes_nav_at_zero() {
    // 100% short at px=10 -> shares=-10, cash=200.
    // Day 2: price surges to 25 -> equity = 200 - 250 = -50 <= 0 -> bankrupt! NAV frozen at 0, ret=-1.0.
    // Day 3: price surges to 40 -> stays frozen at NAV=0, ret=0, turnover=0, n_holdings=0.
    let close = [10.0, 10.0, 25.0, 40.0];
    let w = [0.0, -1.0, -1.0, -1.0];
    let states = vec![TradableState::Normal; 4];
    let cfg = NavAccountConfig {
        booksize: 100.0,
        warmup_days: 1,
        allow_short: true,
        ..Default::default()
    };

    let out = run_nav_account_weights(
        &w,
        &close,
        &close,
        &states,
        None,
        4,
        1,
        &zero_cost(),
        None,
        &cfg,
    )
    .unwrap();

    assert!((out.nav[1] - 100.0).abs() < 1e-12);
    assert_eq!(out.nav[2], 0.0);
    assert!((out.ret[2] - (-1.0)).abs() < 1e-12);
    assert_eq!(out.n_holdings[2], 0);
    assert_eq!(out.nav[3], 0.0);
    assert_eq!(out.ret[3], 0.0);
    assert_eq!(out.turnover[3], 0.0);
    assert_eq!(out.n_holdings[3], 0);
}

#[test]
fn signed_nav_lot_rounding_truncates_toward_zero_and_sqrt_impact_uses_abs_notional() {
    // Booksize = 10_000, px = 100, lot_size = 10 (1 lot = 1000).
    // Target weights [+0.36, -0.36] => target_vals = [+3600, -3600] => ±3.6 lots.
    // Floor (trunc toward zero) must yield [+30, -30] shares (gross 6000, never overshooting ±3600).
    let close = [100.0, 100.0, 100.0, 100.0];
    let adv = [100_000.0; 4];
    let w = [0.0, 0.0, 0.36, -0.36];
    let states = vec![TradableState::Normal; 4];
    let cost = MatrixCostDecl {
        buy_fee: 1e-4,
        sell_fee: 1e-4,
        buy_slippage: 5e-4,
        sell_slippage: 5e-4,
    };
    let cfg = NavAccountConfig {
        booksize: 10_000.0,
        warmup_days: 1,
        allow_short: true,
        lot_size: Some(10),
        lot_rounding: LotRoundingPolicy::Floor,
        slippage_model: NavSlippageModel::SqrtImpact {
            impact_bps: 20.0,
            adv_floor: 100.0,
        },
        ..Default::default()
    };

    let out = run_nav_account_weights(
        &w,
        &close,
        &close,
        &states,
        Some(&adv),
        2,
        2,
        &cost,
        None,
        &cfg,
    )
    .unwrap();

    // Total traded = 3000 (buy) + 3000 (short sell) = 6000 -> turnover = 0.6.
    assert!((out.turnover[1] - 0.6).abs() < 1e-12);
    // Expected symmetric sqrt impact rate for each leg of 3000 notional on 100_000 ADV:
    let expected_rate = 6e-4 + 20e-4 * (3000.0_f64 / 100_000.0).sqrt();
    let expected_fee = 2.0 * 3000.0 * expected_rate;
    assert!((out.cost[1] - expected_fee / 10_000.0).abs() < 1e-12);
    assert!((out.nav[1] - (10_000.0 - expected_fee)).abs() < 1e-10);
    // Realized weights symmetric around 0 with abs < 0.36 (truncated toward zero).
    assert!((out.realized_weights[2] - 3000.0 / out.nav[1]).abs() < 1e-12);
    assert!((out.realized_weights[3] - (-3000.0 / out.nav[1])).abs() < 1e-12);
}

#[test]
fn skip_rebalance_holds_positions_with_zero_turnover_and_cost_across_nav_and_t2() {
    // 4 days, 2 assets:
    // Day 0: warmup
    // Day 1: buy [1.0, 0.0] at px=[10, 10]
    // Day 2: skip_rebalance=true despite target changing to [0.0, 1.0] (or all-zero)!
    //        Must hold asset 0 at px=12 (+20% return), 0.0 turnover, 0.0 cost.
    // Day 3: rebalance to [0.0, 1.0] at px=[12, 10].
    let close = [10.0, 10.0, 10.0, 10.0, 12.0, 10.0, 12.0, 10.0];
    let w = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let skip = [false, false, true, false];
    let states = vec![TradableState::Normal; 8];
    let cost = MatrixCostDecl {
        buy_fee: 0.001,
        sell_fee: 0.001,
        buy_slippage: 0.0005,
        sell_slippage: 0.0005,
    };

    // 1) NAV account
    let cfg = NavAccountConfig {
        booksize: 100.0,
        warmup_days: 1,
        skip_rebalance: Some(skip.to_vec()),
        ..Default::default()
    };
    let nav_out =
        run_nav_account_weights(&w, &close, &close, &states, None, 4, 2, &cost, None, &cfg)
            .unwrap();
    assert_eq!(nav_out.turnover[2], 0.0);
    assert_eq!(nav_out.cost[2], 0.0);
    assert!((nav_out.ret[2] - 0.2).abs() < 1e-12);
    assert_eq!(nav_out.n_holdings[2], 1);
    assert!(nav_out.turnover[3] > 1.5);

    // 2) Long-only T2 with skip
    let exec = OrderExecutionModel {
        benchmark: ExecutionBenchmark::CanonicalDailyVwap,
        sizing: SizingPolicy::ContinuousSizing,
    };
    let t2_out = serial_matrix_t2_with_cost_schedule_and_skip(
        &w,
        &close,
        None,
        &close,
        &states,
        4,
        2,
        &cost,
        None,
        &exec,
        &RebalanceSchedule::Daily,
        1,
        1e-8,
        false,
        false,
        Some(&skip),
    )
    .unwrap();
    assert_eq!(t2_out.turnover[2], 0.0);
    assert!((t2_out.ret[2] - 0.2).abs() < 1e-12);
    assert!(t2_out.turnover[3] > 1.5);

    // 3) Generalized signed T2 with skip
    let row_states = [
        WeightRowState::NoExecution(NoExecutionReason::UpstreamLag),
        WeightRowState::Active,
        WeightRowState::Active,
        WeightRowState::Active,
    ];
    let signed_out = serial_matrix_signed_general_writeoff(
        &w,
        &row_states,
        &close,
        &close,
        &states,
        4,
        2,
        &cost,
        None,
        &RebalanceSchedule::Daily,
        FixedBooksizeAdditive { booksize: 1.0 },
        Some(&skip),
    )
    .unwrap();
    assert_eq!(signed_out.executed_turnover[2], 0.0);
    assert_eq!(signed_out.commission[2], 0.0);
    assert_eq!(signed_out.slippage[2], 0.0);
    assert!((signed_out.returns[2] - 0.2).abs() < 1e-12);
    assert!(signed_out.executed_turnover[3] > 1.5);
}

#[test]
fn signed_general_t2_supports_arbitrary_weights_interior_flats_and_all_zero_windows() {
    // Test 1: arbitrary gross/net weights: [+0.5, -0.5] -> [+0.6, -0.4] -> [0.0, 0.0] interior flat -> [+1.0, 0.0] CTA
    let close = [
        10.0, 10.0, // t=0 warmup
        10.0, 10.0, // t=1 open [+0.5, -0.5]
        12.0,
        8.0, // t=2 holding_pnl = 0.05*2 + (-0.05)*(-2) = +0.20, rebalance to [+0.6, -0.4]
        12.0, 8.0, // t=3 interior flat [0.0, 0.0] closes all positions
        15.0, 5.0, // t=4 still flat -> 0 pnl, then open [+1.0, 0.0]
        18.0, 5.0, // t=5 directional long +20% on asset 0
    ];
    let w = [0.0, 0.0, 0.5, -0.5, 0.6, -0.4, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    let row_states = [
        WeightRowState::NoExecution(NoExecutionReason::UpstreamLag),
        WeightRowState::Active,
        WeightRowState::Active,
        WeightRowState::Active,
        WeightRowState::Active,
        WeightRowState::Active,
    ];
    let states = vec![TradableState::Normal; 12];
    let out = serial_matrix_signed_general_writeoff(
        &w,
        &row_states,
        &close,
        &close,
        &states,
        6,
        2,
        &zero_cost(),
        None,
        &RebalanceSchedule::Daily,
        FixedBooksizeAdditive { booksize: 1.0 },
        None,
    )
    .unwrap();

    // t=1: turnover = 0.5 + 0.5 = 1.0 (NOT rescaled to 2.0!)
    assert!((out.executed_turnover[1] - 1.0).abs() < 1e-12);
    assert!((out.realized_exposure[2] - 0.5).abs() < 1e-12);
    assert!((out.realized_exposure[3] - (-0.5)).abs() < 1e-12);
    // t=2: holding return = 0.5*(12/10-1) + (-0.5)*(8/10-1) = +0.20
    assert!((out.returns[2] - 0.20).abs() < 1e-12);
    assert!((out.realized_exposure[4] - 0.6).abs() < 1e-12);
    assert!((out.realized_exposure[5] - (-0.4)).abs() < 1e-12);
    // t=3: interior flat closes both legs -> 0 exposure, turnover = 0.6 + 0.4 = 1.0
    assert!((out.realized_exposure[6]).abs() < 1e-12);
    assert!((out.realized_exposure[7]).abs() < 1e-12);
    assert!((out.executed_turnover[3] - 1.0).abs() < 1e-12);
    // t=4: was flat overnight -> 0 return, opens directional [+1.0, 0.0]
    assert!((out.returns[4]).abs() < 1e-12);
    assert!((out.realized_exposure[8] - 1.0).abs() < 1e-12);
    assert!((out.realized_exposure[9]).abs() < 1e-12);
    // t=5: directional long returns (18-15)/15 = +0.20
    assert!((out.returns[5] - 0.20).abs() < 1e-12);

    // Test 2: All-zero window -> 0 return, 0 turnover, constant wealth 1.0
    let w_zero = vec![0.0; 6];
    let rs_zero = [
        WeightRowState::NoExecution(NoExecutionReason::UpstreamLag),
        WeightRowState::NoExecution(NoExecutionReason::FormationWarmup),
        WeightRowState::NoExecution(NoExecutionReason::FormationWarmup),
    ];
    let out_zero = serial_matrix_signed_general_writeoff(
        &w_zero,
        &rs_zero,
        &close[..6],
        &close[..6],
        &states[..6],
        3,
        2,
        &zero_cost(),
        None,
        &RebalanceSchedule::Daily,
        FixedBooksizeAdditive { booksize: 100.0 },
        None,
    )
    .unwrap();
    for t in 0..3 {
        assert_eq!(out_zero.returns[t], 0.0);
        assert_eq!(out_zero.executed_turnover[t], 0.0);
        assert_eq!(out_zero.normalized_wealth[t], 1.0);
    }
}

#[test]
fn contract_multiplier_5x_and_10x_sizing_and_pnl_parity() {
    // Asset 0: quoted price p0, mult=5 -> unit notional = 5*p0.
    // Asset 1: quoted price p1, mult=10 -> unit notional = 10*p1.
    // Comparing (p, mult=[5, 10]) vs (p*mult, mult=[1, 1]) MUST yield identical NAV, returns,
    // turnover, costs, cash_ratio, and realized_weights under both continuous and lot modes,
    // and both long-only and signed!
    let close_raw = [10.0, 20.0, 10.0, 20.0, 12.0, 18.0, 11.0, 22.0];
    let mults = [5.0, 10.0];
    let close_scaled: Vec<f64> = close_raw
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|r| [r[0] * mults[0], r[1] * mults[1]])
        .collect();
    let adv = [500_000.0; 8];
    let states = vec![TradableState::Normal; 8];
    let cost = MatrixCostDecl {
        buy_fee: 2e-4,
        sell_fee: 2e-4,
        buy_slippage: 3e-4,
        sell_slippage: 3e-4,
    };
    let slippage = NavSlippageModel::SqrtImpact {
        impact_bps: 15.0,
        adv_floor: 1_000.0,
    };

    for (allow_short, w) in [
        (false, [0.0, 0.0, 0.5, 0.5, 0.4, 0.6, 0.0, 0.0]),
        (true, [0.0, 0.0, 0.5, -0.5, 0.6, -0.4, 0.0, 0.0]),
    ] {
        for lot_size in [None, Some(1)] {
            let cfg_mult = NavAccountConfig {
                booksize: 100_000.0,
                warmup_days: 1,
                allow_short,
                lot_size,
                slippage_model: slippage,
                contract_multipliers: Some(mults.to_vec()),
                ..Default::default()
            };
            let cfg_unit = NavAccountConfig {
                contract_multipliers: None,
                ..cfg_mult.clone()
            };

            let out_mult = run_nav_account_weights(
                &w,
                &close_raw,
                &close_raw,
                &states,
                Some(&adv),
                4,
                2,
                &cost,
                None,
                &cfg_mult,
            )
            .unwrap();
            let out_unit = run_nav_account_weights(
                &w,
                &close_scaled,
                &close_scaled,
                &states,
                Some(&adv),
                4,
                2,
                &cost,
                None,
                &cfg_unit,
            )
            .unwrap();

            for t in 0..4 {
                assert!((out_mult.nav[t] - out_unit.nav[t]).abs() < 1e-9);
                assert!((out_mult.ret[t] - out_unit.ret[t]).abs() < 1e-12);
                assert!((out_mult.turnover[t] - out_unit.turnover[t]).abs() < 1e-12);
                assert!((out_mult.cost[t] - out_unit.cost[t]).abs() < 1e-12);
                assert!((out_mult.cash_ratio[t] - out_unit.cash_ratio[t]).abs() < 1e-12);
            }
            for (a, b) in out_mult
                .realized_weights
                .iter()
                .zip(&out_unit.realized_weights)
            {
                assert!((a - b).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn min_commission_brokerage_only_floor_exact_cn_ashare_oracle() {
    // 1. Direct helper oracle: 6000 RMB sell with 2.5bps comm, 5bps stamp, 5bps slip
    //    -> max(5.0, 6000 * 0.00025 = 1.5) + 6000 * (0.0005 + 0.0005) = 5.0 + 6.0 = 11.0 RMB!
    let sell_cost = compute_fill_cost(6_000.0, false, 2.5e-4, 5e-4 + 5e-4, 5.0);
    assert!((sell_cost - 11.0).abs() < 1e-12);
    // Large order (100,000 RMB sell): comm = 25.0 > 5.0 -> 25.0 + 100.0 = 125.0 RMB!
    let large_cost = compute_fill_cost(100_000.0, false, 2.5e-4, 10e-4, 5.0);
    assert!((large_cost - 125.0).abs() < 1e-12);
    // Zero notional -> 0.0 (never charges floor on non-fills!)
    assert_eq!(compute_fill_cost(0.0, true, 2.5e-4, 5e-4, 5.0), 0.0);

    // 2. End-to-end NAV account with CN A-share small-ticket buy & sell (6000 RMB fill):
    //    booksize = 10_000 RMB, px = 10 RMB, lot_size = 100 (1 lot = 1000 RMB).
    //    Day 1: buy 60% = 6000 RMB (600 shares).
    //      buy_fee = 2.5bps comm, buy_slippage = 5bps -> max(5.0, 1.5) + 3.0 = 8.0 RMB.
    //      cash after day 1 = 10_000 - 6_000 - 8.0 = 3_992.0, nav = 9_992.0.
    //    Day 2: liquidate to 0.0 (sell 600 shares @ 10 = 6000 RMB).
    //      sell_fee = 7.5bps (2.5bps comm + 5bps stamp), sell_slippage = 5bps,
    //      sell_commission_rate = Some(2.5bps) -> max(5.0, 1.5) + 6.0 = 11.0 RMB!
    //      cash after day 2 = 3_992 + 6_000 - 11.0 = 9_981.0, nav = 9_981.0.
    let close = [10.0, 10.0, 10.0];
    let w = [0.0, 0.6, 0.0];
    let states = vec![TradableState::Normal; 3];
    let cost = MatrixCostDecl {
        buy_fee: 2.5e-4,
        sell_fee: 7.5e-4, // 2.5bps brokerage + 5bps stamp duty
        buy_slippage: 5e-4,
        sell_slippage: 5e-4,
    };
    let cfg = NavAccountConfig {
        booksize: 10_000.0,
        warmup_days: 1,
        lot_size: Some(100),
        min_commission: 5.0,
        buy_commission_rate: Some(2.5e-4),
        sell_commission_rate: Some(2.5e-4),
        ..Default::default()
    };

    let out = run_nav_account_weights(&w, &close, &close, &states, None, 3, 1, &cost, None, &cfg)
        .unwrap();

    assert!((out.cost[1] - 8.0 / 10_000.0).abs() < 1e-12);
    assert!((out.nav[1] - 9_992.0).abs() < 1e-10);
    assert!((out.cost[2] - 11.0 / 9_992.0).abs() < 1e-12);
    assert!((out.nav[2] - 9_981.0).abs() < 1e-10);
    assert!((out.cash_ratio[2] - 1.0).abs() < 1e-12);

    // 3. Also verify continuous mode with tight cash never goes negative under min_commission!
    let cfg_cont = NavAccountConfig {
        booksize: 6_000.0,
        warmup_days: 1,
        lot_size: None,
        min_commission: 5.0,
        buy_commission_rate: Some(2.5e-4),
        sell_commission_rate: Some(2.5e-4),
        ..Default::default()
    };
    let w_full = [0.0, 1.0, 0.0];
    let out_cont = run_nav_account_weights(
        &w_full, &close, &close, &states, None, 3, 1, &cost, None, &cfg_cont,
    )
    .unwrap();
    assert!(out_cont.cash_ratio[1] >= -1e-12);
    assert!(out_cont.cost[1] * 6_000.0 >= 5.0);
    assert!((out_cont.cash_ratio[2] - 1.0).abs() < 1e-12);
}
