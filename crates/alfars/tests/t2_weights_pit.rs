//! Verification tests for PIT CN A-share statutory fee schedule and time-varying T2 cost kernels.

use alfars::executor::legacy::serial_matrix::{
    ExecutionBenchmark, FixedBooksizeAdditive, NoExecutionReason, OrderExecutionModel,
    SizingPolicy, WeightRowState, serial_matrix_signed_factor_writeoff_with_schedule_and_skip,
    serial_matrix_t2_with_cost_schedule_and_skip,
};
use alfars::executor::{MatrixCostDecl, RebalanceSchedule, TradableState};
use alfars::lab::{cn_ashare_pit_cost, cn_cb_pit_cost};
use alfars::time::Date;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual:.16}, expected={expected:.16}, diff={:.3e}",
        (actual - expected).abs()
    );
}

#[test]
fn cn_ashare_pit_fee_boundaries_match_statutory_history() {
    let net_comm = 0.0001; // 1.0 bps net commission
    let slip = 0.0010; // 10.0 bps slippage

    // 2015-07-31 (pre 2015-08-01 handling/transfer reform)
    let c0 = cn_ashare_pit_cost(Date::from_civil(2015, 7, 31).unwrap(), net_comm, slip, slip);
    assert_close(c0.buy_fee, 0.0002096, 1e-15, "2015-07-31 buy_fee");
    assert_close(c0.sell_fee, 0.0012096, 1e-15, "2015-07-31 sell_fee");

    // 2015-08-01 (SSE/SZSE handling cut to 0.487 bps, unified transfer 0.20 bps)
    let c1 = cn_ashare_pit_cost(Date::from_civil(2015, 8, 1).unwrap(), net_comm, slip, slip);
    assert_close(c1.buy_fee, 0.0001887, 1e-15, "2015-08-01 buy_fee");
    assert_close(c1.sell_fee, 0.0011887, 1e-15, "2015-08-01 sell_fee");

    // 2022-04-28 vs 2022-04-29 (CSDC transfer fee halved 0.20 -> 0.10 bps)
    let c2 = cn_ashare_pit_cost(Date::from_civil(2022, 4, 28).unwrap(), net_comm, slip, slip);
    let c3 = cn_ashare_pit_cost(Date::from_civil(2022, 4, 29).unwrap(), net_comm, slip, slip);
    assert_close(c2.buy_fee, 0.0001887, 1e-15, "2022-04-28 buy_fee");
    assert_close(c3.buy_fee, 0.0001787, 1e-15, "2022-04-29 buy_fee");
    assert_close(c3.sell_fee, 0.0011787, 1e-15, "2022-04-29 sell_fee");

    // 2023-08-27 vs 2023-08-28 (MOF/STA stamp duty halved 10 -> 5 bps, handling cut 0.487 -> 0.341 bps)
    let c4 = cn_ashare_pit_cost(Date::from_civil(2023, 8, 27).unwrap(), net_comm, slip, slip);
    let c5 = cn_ashare_pit_cost(Date::from_civil(2023, 8, 28).unwrap(), net_comm, slip, slip);
    assert_close(c4.buy_fee, 0.0001787, 1e-15, "2023-08-27 buy_fee");
    assert_close(c4.sell_fee, 0.0011787, 1e-15, "2023-08-27 sell_fee");
    assert_close(c5.buy_fee, 0.0001641, 1e-15, "2023-08-28 buy_fee");
    assert_close(c5.sell_fee, 0.0006641, 1e-15, "2023-08-28 sell_fee");
    assert_close(c5.buy_slippage, slip, 1e-15, "2023-08-28 buy_slip");
    assert_close(c5.sell_slippage, slip, 1e-15, "2023-08-28 sell_slip");
}

#[test]
fn t2_long_only_and_signed_apply_pit_daily_fee_schedule_exactly() {
    // 4 days spanning the 2023-08-28 stamp duty cut:
    // t=0: 2023-08-24 (lag row, no execution)
    // t=1: 2023-08-25 (pre-cut: buy asset 0)
    // t=2: 2023-08-28 (post-cut: sell asset 0, buy asset 1 — pays 5 bps stamp duty, not 10 bps!)
    // t=3: 2023-08-29 (post-cut: hold)
    let dates = [
        Date::from_civil(2023, 8, 24).unwrap(),
        Date::from_civil(2023, 8, 25).unwrap(),
        Date::from_civil(2023, 8, 28).unwrap(),
        Date::from_civil(2023, 8, 29).unwrap(),
    ];
    let daily_costs: Vec<MatrixCostDecl> = dates
        .iter()
        .map(|&d| cn_ashare_pit_cost(d, 0.0001, 0.0010, 0.0010))
        .collect();
    let base_cost = MatrixCostDecl {
        buy_fee: 0.0001,
        sell_fee: 0.0001,
        buy_slippage: 0.0010,
        sell_slippage: 0.0010,
    };

    // Flat unit prices so every PnL movement is strictly exact transaction costs.
    let close = vec![1.0; 8];
    let vwap = vec![1.0; 8];
    let states = vec![TradableState::Normal; 8];
    let weights_lo = vec![
        0.0, 0.0, // t=0
        1.0, 0.0, // t=1: buy 1.0 of asset 0 at pre-cut buy rate
        0.0,
        1.0, // t=2: sell 1.0 of asset 0 at post-cut sell rate, buy 1.0 of asset 1 at post-cut buy rate
        0.0, 1.0, // t=3: hold
    ];
    let model = OrderExecutionModel {
        benchmark: ExecutionBenchmark::CanonicalDailyVwap,
        sizing: SizingPolicy::ContinuousSizing,
    };
    let out_lo = serial_matrix_t2_with_cost_schedule_and_skip(
        &weights_lo,
        &close,
        None,
        &vwap,
        &states,
        4,
        2,
        &base_cost,
        Some(&daily_costs),
        &model,
        &RebalanceSchedule::Daily,
        1,
        1e-12,
        false,
        false,
        None,
    )
    .expect("long-only PIT T2 succeeds");

    // t=1: buy 1.0 * (0.0001787 + 0.0010) = 0.0011787
    let exp_ret1 = -(daily_costs[1].buy_fee + daily_costs[1].buy_slippage);
    // t=2: sell 1.0 * (0.0006641 + 0.0010) + buy 1.0 * (0.0001641 + 0.0010)
    let exp_ret2 = -(daily_costs[2].sell_fee
        + daily_costs[2].sell_slippage
        + daily_costs[2].buy_fee
        + daily_costs[2].buy_slippage);
    assert_close(out_lo.ret[0], 0.0, 1e-15, "LO t=0");
    assert_close(out_lo.ret[1], exp_ret1, 1e-15, "LO t=1 pre-cut buy");
    assert_close(out_lo.ret[2], exp_ret2, 1e-15, "LO t=2 post-cut rotate");
    assert_close(out_lo.ret[3], 0.0, 1e-15, "LO t=3 hold");

    // Signed (+1/-1) test spanning the exact same boundary:
    // t=1: +1 asset 0, -1 asset 1 (buys 1, sells 1 at pre-cut rates)
    // t=2: -1 asset 0, +1 asset 1 (sells 2, buys 2 at post-cut rates)
    let weights_signed = vec![
        0.0, 0.0, // t=0
        1.0, -1.0, // t=1
        -1.0, 1.0, // t=2
        -1.0, 1.0, // t=3
    ];
    let row_states = vec![
        WeightRowState::NoExecution(NoExecutionReason::UpstreamLag),
        WeightRowState::Active,
        WeightRowState::Active,
        WeightRowState::Active,
    ];
    let out_s = serial_matrix_signed_factor_writeoff_with_schedule_and_skip(
        &weights_signed,
        &row_states,
        &close,
        &vwap,
        &states,
        4,
        2,
        &base_cost,
        Some(&daily_costs),
        &RebalanceSchedule::Daily,
        FixedBooksizeAdditive { booksize: 1.0 },
        None,
    )
    .expect("signed PIT T2 succeeds");

    let exp_s1 = -(daily_costs[1].buy_fee
        + daily_costs[1].buy_slippage
        + daily_costs[1].sell_fee
        + daily_costs[1].sell_slippage);
    let exp_s2 = -2.0
        * (daily_costs[2].buy_fee
            + daily_costs[2].buy_slippage
            + daily_costs[2].sell_fee
            + daily_costs[2].sell_slippage);
    assert_close(out_s.returns[0], 0.0, 1e-15, "Signed t=0");
    assert_close(out_s.returns[1], exp_s1, 1e-15, "Signed t=1 pre-cut");
    assert_close(out_s.returns[2], exp_s2, 1e-15, "Signed t=2 post-cut flip");
    assert_close(out_s.returns[3], 0.0, 1e-15, "Signed t=3 hold");
}

#[test]
fn cn_cb_pit_cost_zero_stamp_duty_and_signed_sparse_rebalance() {
    let cb = cn_cb_pit_cost(
        Date::from_civil(2024, 1, 2).unwrap(),
        0.00005,
        0.0002,
        0.0002,
    );
    assert_close(cb.buy_fee, 0.00009, 1e-15, "CB buy_fee (0.5 + 0.4 bps)");
    assert_close(
        cb.sell_fee,
        0.00009,
        1e-15,
        "CB sell_fee symmetric, zero stamp duty",
    );
    assert_close(cb.buy_slippage, 0.0002, 1e-15, "CB buy_slippage");
    assert_close(cb.sell_slippage, 0.0002, 1e-15, "CB sell_slippage");

    // Verify signed sparse schedule skips drift-rebalancing on unchanged target rows.
    let weights_signed = vec![
        0.0, 0.0, // t=0 lag
        1.0, -1.0, // t=1 enter
        1.0, -1.0, // t=2 same weights, asset 0 rallies +10% (drift!)
        1.0, -1.0, // t=3 same weights, asset 0 rallies another +10%
    ];
    let close = vec![100.0, 100.0, 100.0, 100.0, 110.0, 100.0, 121.0, 100.0];
    let states = vec![TradableState::Normal; 8];
    let row_states = vec![
        WeightRowState::NoExecution(NoExecutionReason::UpstreamLag),
        WeightRowState::Active,
        WeightRowState::Active,
        WeightRowState::Active,
    ];
    let cost = MatrixCostDecl {
        buy_fee: 0.001,
        sell_fee: 0.001,
        buy_slippage: 0.0,
        sell_slippage: 0.0,
    };
    let daily = serial_matrix_signed_factor_writeoff_with_schedule_and_skip(
        &weights_signed,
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
        None,
    )
    .unwrap();
    let sparse = serial_matrix_signed_factor_writeoff_with_schedule_and_skip(
        &weights_signed,
        &row_states,
        &close,
        &close,
        &states,
        4,
        2,
        &cost,
        None,
        &RebalanceSchedule::Sparse { threshold: 1.0 },
        FixedBooksizeAdditive { booksize: 1.0 },
        None,
    )
    .unwrap();
    assert!(daily.executed_turnover[2] > 0.0, "daily rebalances drift");
    assert_close(
        sparse.executed_turnover[2],
        0.0,
        1e-15,
        "sparse t=2 zero turnover",
    );
    assert_close(
        sparse.executed_turnover[3],
        0.0,
        1e-15,
        "sparse t=3 zero turnover",
    );
}
