use alfars_executor::{
    LotRoundingPolicy, MatrixCostDecl, NavAccountConfig, NavSlippageModel, TradableState,
    run_nav_account_weights, settle_lot_rebalance_step,
};

fn zero_cost() -> MatrixCostDecl {
    MatrixCostDecl {
        buy_fee: 0.0,
        sell_fee: 0.0,
        buy_slippage: 0.0,
        sell_slippage: 0.0,
    }
}

fn expected_sqrt_impact_rate(
    base_rate: f64,
    trade_notional: f64,
    adv: f64,
    impact_bps: f64,
    adv_floor: f64,
) -> f64 {
    if trade_notional <= 0.0 || impact_bps <= 0.0 {
        return base_rate;
    }
    let denom = adv.max(adv_floor.max(1e-12));
    let part = (trade_notional / denom).clamp(0.0, 1.0);
    base_rate + impact_bps * 1e-4 * part.sqrt()
}

#[test]
fn floor_parity_and_default_policy() {
    assert_eq!(
        NavAccountConfig::default().lot_rounding,
        LotRoundingPolicy::Floor
    );

    let px = [120.0; 4];
    let target_vals = [2500.0; 4];
    let can_buy = [true; 4];
    let can_sell = [true; 4];
    let mut shares = [0.0; 4];
    let res = settle_lot_rebalance_step(
        &mut shares,
        &px,
        &target_vals,
        &can_buy,
        &can_sell,
        10_000.0,
        0.0,
        0.0,
        10,
        None,
        NavSlippageModel::Flat,
        LotRoundingPolicy::Floor,
        None,
    );
    assert_eq!(shares, [20.0, 20.0, 20.0, 20.0]);
    assert!((res.new_cash - 400.0).abs() < 1e-12);
    assert!((res.total_traded - 9600.0).abs() < 1e-12);
    assert!((res.total_fee - 0.0).abs() < 1e-12);

    let close = [120.0; 8];
    let w = [0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25];
    let states = vec![TradableState::Normal; 8];
    let cfg = NavAccountConfig {
        booksize: 10_000.0,
        lot_size: Some(10),
        ..Default::default()
    };
    let out = run_nav_account_weights(
        &w,
        &close,
        &close,
        &states,
        None,
        2,
        4,
        &zero_cost(),
        None,
        &cfg,
    )
    .unwrap();
    assert!((out.cash_ratio[1] - 0.04).abs() < 1e-12);
}

#[test]
fn greedy_topup_small_nav_cb_reduces_idle_cash_sharply() {
    let n = 28usize;
    let cash0 = 100_000.0;
    let px: Vec<f64> = (0..n).map(|i| 105.0 + (i as f64) * 1.5).collect();
    let target_vals = vec![cash0 / (n as f64); n];
    let can_buy = vec![true; n];
    let can_sell = vec![true; n];
    let buy_rate = 6e-4;
    let sell_rate = 6e-4;

    let mut shares_floor = vec![0.0; n];
    let res_floor = settle_lot_rebalance_step(
        &mut shares_floor,
        &px,
        &target_vals,
        &can_buy,
        &can_sell,
        cash0,
        buy_rate,
        sell_rate,
        10,
        None,
        NavSlippageModel::Flat,
        LotRoundingPolicy::Floor,
        None,
    );

    let mut shares_topup = vec![0.0; n];
    let res_topup = settle_lot_rebalance_step(
        &mut shares_topup,
        &px,
        &target_vals,
        &can_buy,
        &can_sell,
        cash0,
        buy_rate,
        sell_rate,
        10,
        None,
        NavSlippageModel::Flat,
        LotRoundingPolicy::GreedyTopup,
        None,
    );

    let floor_cash_ratio = res_floor.new_cash / cash0;
    let topup_cash_ratio = res_topup.new_cash / cash0;
    assert!(
        floor_cash_ratio > 0.12,
        "expected >12% floor cash drag, got {floor_cash_ratio:.4}"
    );
    assert!(
        topup_cash_ratio < 0.02,
        "expected <2% greedy_topup idle cash, got {topup_cash_ratio:.4}"
    );
    assert!(res_topup.new_cash >= 0.0);

    let pos_val_topup: f64 = (0..n).map(|i| shares_topup[i] * px[i]).sum();
    let recon = pos_val_topup + res_topup.new_cash + res_topup.total_fee;
    assert!((recon - cash0).abs() < 1e-10);

    for i in 0..n {
        assert!((shares_topup[i] % 10.0).abs() < 1e-12);
        let floor_lots = (target_vals[i] / (px[i] * 10.0)).floor();
        assert!(shares_topup[i] <= (floor_lots + 1.0) * 10.0 + 1e-9);
    }

    let mut close_mat = Vec::with_capacity(2 * n);
    close_mat.extend_from_slice(&px);
    close_mat.extend_from_slice(&px);
    let mut w_mat = vec![0.0; n];
    w_mat.extend(vec![1.0 / (n as f64); n]);
    let states = vec![TradableState::Normal; 2 * n];
    let cost = MatrixCostDecl {
        buy_fee: 1e-4,
        sell_fee: 1e-4,
        buy_slippage: 5e-4,
        sell_slippage: 5e-4,
    };
    let cfg = NavAccountConfig {
        booksize: cash0,
        lot_size: Some(10),
        lot_rounding: LotRoundingPolicy::GreedyTopup,
        ..Default::default()
    };
    let out = run_nav_account_weights(
        &w_mat, &close_mat, &close_mat, &states, None, 2, n, &cost, None, &cfg,
    )
    .unwrap();
    assert!(out.cash_ratio[1] < 0.02);
    assert!((out.cash_ratio[1] - res_topup.new_cash / out.nav[1]).abs() < 1e-12);
}

#[test]
fn greedy_topup_respects_max_vals_cap_and_tradability() {
    let px = [100.0; 4];
    let target_vals = [3600.0, 3600.0, 0.0, 3500.0];
    let max_vals = [3500.0, 5000.0, 5000.0, 4500.0];
    let can_buy = [true, false, true, true];
    let can_sell = [true; 4];
    let mut shares = [0.0; 4];
    let cash0 = 10_000.0;
    let res = settle_lot_rebalance_step(
        &mut shares,
        &px,
        &target_vals,
        &can_buy,
        &can_sell,
        cash0,
        0.001,
        0.001,
        10,
        None,
        NavSlippageModel::Flat,
        LotRoundingPolicy::GreedyTopup,
        Some(&max_vals),
    );
    assert_eq!(shares, [30.0, 0.0, 0.0, 40.0]);
    for i in 0..4 {
        assert!(shares[i] * px[i] <= max_vals[i] + 1e-9);
    }
    assert!(res.new_cash >= 0.0);
    let recon: f64 = (0..4).map(|i| shares[i] * px[i]).sum::<f64>() + res.new_cash + res.total_fee;
    assert!((recon - cash0).abs() < 1e-10);
}

#[test]
fn greedy_topup_deterministic_tie_break() {
    let px = [100.0; 5];
    let target_vals = [2500.0; 5];
    let can_buy = [true; 5];
    let can_sell = [true; 5];
    let cash0 = 12_500.0;

    let mut shares1 = [0.0; 5];
    let r1 = settle_lot_rebalance_step(
        &mut shares1,
        &px,
        &target_vals,
        &can_buy,
        &can_sell,
        cash0,
        0.0,
        0.0,
        10,
        None,
        NavSlippageModel::Flat,
        LotRoundingPolicy::GreedyTopup,
        None,
    );
    assert_eq!(shares1, [30.0, 30.0, 20.0, 20.0, 20.0]);
    assert!((r1.new_cash - 500.0).abs() < 1e-12);

    let mut shares2 = [0.0; 5];
    let r2 = settle_lot_rebalance_step(
        &mut shares2,
        &px,
        &target_vals,
        &can_buy,
        &can_sell,
        cash0,
        0.0,
        0.0,
        10,
        None,
        NavSlippageModel::Flat,
        LotRoundingPolicy::GreedyTopup,
        None,
    );
    assert_eq!(shares1, shares2);
    assert_eq!(r1, r2);
}

#[test]
fn nearest_rounding_cash_caps_and_no_wash_buyback() {
    let px = [100.0; 4];
    let target_vals = [3600.0, 3600.0, 2400.0, 3400.0];
    let max_vals = [3500.0, 5000.0, 5000.0, 5000.0];
    let can_buy = [true; 4];
    let can_sell = [true; 4];
    let mut shares = [0.0, 0.0, 0.0, 50.0];
    let cash0 = 7_500.0;
    let initial_eq = cash0 + 50.0 * 100.0;

    let res = settle_lot_rebalance_step(
        &mut shares,
        &px,
        &target_vals,
        &can_buy,
        &can_sell,
        cash0,
        0.001,
        0.001,
        10,
        None,
        NavSlippageModel::Flat,
        LotRoundingPolicy::Nearest,
        Some(&max_vals),
    );
    assert_eq!(shares, [30.0, 40.0, 20.0, 30.0]);
    assert!(res.new_cash >= 0.0);
    let recon: f64 = (0..4).map(|i| shares[i] * px[i]).sum::<f64>() + res.new_cash + res.total_fee;
    assert!((recon - initial_eq).abs() < 1e-10);

    let mut shares_tight = [0.0; 3];
    let res_tight = settle_lot_rebalance_step(
        &mut shares_tight,
        &[100.0; 3],
        &[3600.0, 3600.0, 2800.0],
        &[true; 3],
        &[true; 3],
        10_000.0,
        0.002,
        0.002,
        10,
        None,
        NavSlippageModel::Flat,
        LotRoundingPolicy::Nearest,
        None,
    );
    assert!(res_tight.new_cash >= 0.0);
    let recon_tight: f64 =
        shares_tight.iter().sum::<f64>() * 100.0 + res_tight.new_cash + res_tight.total_fee;
    assert!((recon_tight - 10_000.0).abs() < 1e-10);
}

#[test]
fn greedy_topup_with_sqrt_impact_exact_marginal_fee_and_conservation() {
    let n = 10usize;
    let cash0 = 35_000.0;
    let px: Vec<f64> = (0..n).map(|i| 110.0 + (i as f64) * 3.0).collect();
    let adv: Vec<f64> = (0..n).map(|i| 50_000.0 + (i as f64) * 10_000.0).collect();
    let target_vals = vec![cash0 / (n as f64); n];
    let can_buy = vec![true; n];
    let can_sell = vec![true; n];
    let buy_rate = 5e-4;
    let sell_rate = 5e-4;
    let impact_bps = 30.0;
    let adv_floor = 1_000.0;
    let slippage = NavSlippageModel::SqrtImpact {
        impact_bps,
        adv_floor,
    };

    let mut shares = vec![0.0; n];
    let res = settle_lot_rebalance_step(
        &mut shares,
        &px,
        &target_vals,
        &can_buy,
        &can_sell,
        cash0,
        buy_rate,
        sell_rate,
        10,
        Some(&adv),
        slippage,
        LotRoundingPolicy::GreedyTopup,
        None,
    );

    assert!(res.new_cash >= 0.0);
    assert!(res.new_cash / cash0 < 0.05);

    let pos_val: f64 = (0..n).map(|i| shares[i] * px[i]).sum();
    let recon = pos_val + res.new_cash + res.total_fee;
    assert!((recon - cash0).abs() < 1e-10);

    let expected_fee: f64 = (0..n)
        .map(|i| {
            let bv = shares[i] * px[i];
            bv * expected_sqrt_impact_rate(buy_rate, bv, adv[i], impact_bps, adv_floor)
        })
        .sum();
    assert!((res.total_fee - expected_fee).abs() < 1e-10);
}

#[test]
fn lot_rounding_policy_serde_roundtrip() {
    for (policy, expected_json) in [
        (LotRoundingPolicy::Floor, "\"floor\""),
        (LotRoundingPolicy::Nearest, "\"nearest\""),
        (LotRoundingPolicy::GreedyTopup, "\"greedy_topup\""),
    ] {
        let encoded = serde_json::to_string(&policy).unwrap();
        assert_eq!(encoded, expected_json);
        let decoded: LotRoundingPolicy = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, policy);
    }
}
