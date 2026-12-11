//! External public-API contract tests for `alfars-executor` (ADR-015 Stages 1a–2).
//!
//! Pure in-memory synthetic contract fixtures only (zero `std::fs`, zero `Command::new`,
//! zero imports from `alfars_executor::legacy::*`).

use std::collections::BTreeMap;

use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, Timestamp, TradingDate};
use alfars_executor::{
    Account, AccountId, AccountSnapshot, BookSide, CommissionAndExtraRates, ContinuousSettlement,
    CostConfig, CostModelId, ExecError, FactorCostProfile, FeeSchedule, Fill, FillStatus,
    IntradayDayExecutionRequest, IntradayExecutionAttribution, IntradayMatchIndex,
    IntradayMatchMode, IntradayReplayConfig, IntradayStepOptions, LimitRule, LotRoundingPolicy,
    LotSettlement, MboEvent, MboEventType, NavAccountConfig, NavAccountOutput, NavFeeParams,
    NavMode, NavSlippageModel, OrderId, PanelExecutionPriceKind, PanelTradabilityInput, PriceLevel,
    RebalanceSchedule, SnapshotBookEvent, T1CostDecl, T1Nav, TieredAccountSnapshot, TradableState,
    bar_availability_states, cn_ashare_pit_cost, cn_ashare_pit_statutory_rates, cn_cb_pit_cost,
    compute_fill_cost, decode_tradable_state_u8, evaluate_panel_tradability,
    execute_intraday_rebalance_step, execute_intraday_rebalance_step_with_options,
    merge_attribution, resolve_commission_and_extra_rates, resolve_daily_costs,
    resolve_effective_limit_rule, resolve_limit_rule_for_schedule, run_intraday_replay,
    run_nav_account_closed_loop, run_nav_account_weights, settle_continuous_rebalance,
    settle_continuous_rebalance_with_fees, settle_lot_rebalance_step,
    settle_lot_rebalance_step_with_fees, settle_signed_continuous_rebalance,
    settle_signed_lot_rebalance_step, t1_nav, t1_nav_flat_core, tradable_state_can_buy,
    tradable_state_can_sell,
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

#[test]
fn public_fee_schedule_limit_rule_and_panel_tradability_contract() {
    // FeeSchedule parsing & CN A-share / CB PIT schedules.
    assert_eq!(FeeSchedule::parse(None).unwrap(), FeeSchedule::Constant);
    assert_eq!(
        FeeSchedule::parse(Some("cn_ashare_pit")).unwrap(),
        FeeSchedule::CnAsharePit
    );
    assert_eq!(
        FeeSchedule::parse(Some("cn_cb_pit")).unwrap(),
        FeeSchedule::CnCbPit
    );
    assert!(matches!(
        FeeSchedule::parse(Some("unknown")),
        Err(ExecError::InvalidCost(_))
    ));

    let d_pre = Date::from_civil(2023, 8, 25).unwrap();
    let d_post = Date::from_civil(2023, 8, 28).unwrap();
    let (b_pre, s_pre) = cn_ashare_pit_statutory_rates(d_pre);
    let (b_post, s_post) = cn_ashare_pit_statutory_rates(d_post);
    assert!((b_pre - 0.0000787).abs() <= 1e-15);
    assert!((s_pre - 0.0010787).abs() <= 1e-15);
    assert!((b_post - 0.0000641).abs() <= 1e-15);
    assert!((s_post - 0.0005641).abs() <= 1e-15);

    let a_cost = cn_ashare_pit_cost(d_post, 0.00025, 0.0005, 0.0005);
    let cb_cost = cn_cb_pit_cost(d_post, 0.0001, 0.0002, 0.0002);
    assert!((a_cost.sell_fee - (0.00025 + 0.0005641)).abs() <= 1e-15);
    assert!((cb_cost.buy_fee - 0.00014).abs() <= 1e-15);

    let base = T1CostDecl {
        buy_fee: 0.00025,
        sell_fee: 0.00025,
        buy_slippage: 0.0005,
        sell_slippage: 0.0005,
    };
    let split: CommissionAndExtraRates =
        resolve_commission_and_extra_rates(d_post, &base, FeeSchedule::CnAsharePit, None, None);
    let fee_params = NavFeeParams::from_commission_and_extra(split, 5.0, NavSlippageModel::Flat);
    assert!((fee_params.fill_cost(10_000.0, false, None) - (5.0 + 10.641)).abs() <= 1e-12);
    let daily = resolve_daily_costs(
        &[TradingDate::from(d_pre), TradingDate::from(d_post)],
        &base,
        FeeSchedule::CnAsharePit,
    )
    .unwrap();
    assert_eq!(daily.len(), 2);

    // LimitRule + resolve_effective_limit_rule + resolve_limit_rule_for_schedule + evaluate_panel_tradability.
    assert_eq!(
        LimitRule::parse("cn_ashare_pit"),
        Some(LimitRule::CnAsharePit)
    );
    assert_eq!(
        resolve_effective_limit_rule(LimitRule::Auto, LimitRule::CnCbPit),
        LimitRule::CnCbPit
    );
    assert_eq!(
        resolve_limit_rule_for_schedule(LimitRule::Auto, FeeSchedule::CnAsharePit),
        LimitRule::CnAsharePit
    );
    assert_eq!(decode_tradable_state_u8(2), Some(TradableState::LimitUp));
    assert!(!tradable_state_can_buy(TradableState::LimitUp));
    assert!(tradable_state_can_sell(TradableState::LimitUp));

    let avail = bar_availability_states(&[10.0, f64::NAN], &[10.0, 10.0]);
    assert_eq!(avail, vec![TradableState::Normal, TradableState::Suspended]);

    let syms = vec!["600000.SH".to_string(), "688001.SH".to_string()];
    let states = evaluate_panel_tradability(&PanelTradabilityInput {
        n_dates: 1,
        n_assets: 2,
        date_ymds: &[20_240_301],
        symbols: &syms,
        close: Some(&[11.0, 115.0]),
        exec_price: &[11.0, 115.0],
        raw_exec_price: Some(&[11.0, 115.0]),
        volume: Some(&[1_000.0, 1_000.0]),
        is_suspended: None,
        tradable_flag: None,
        up_limit: None,
        down_limit: None,
        prev_close: Some(&[10.0, 100.0]),
        high: None,
        low: None,
        execution_kind: PanelExecutionPriceKind::Open,
        effective_limit_rule: LimitRule::CnAsharePit,
        vwap_fallback_to_exec: false,
    })
    .unwrap();
    assert_eq!(states, vec![TradableState::LimitUp, TradableState::Normal]);
}

#[test]
fn public_unified_nav_account_sequencing_and_signed_contract() {
    let fee_params = NavFeeParams::from_day_cost(
        &T1CostDecl {
            buy_fee: 0.00025,
            sell_fee: 0.0008141,
            buy_slippage: 0.0005,
            sell_slippage: 0.0005,
        },
        5.0,
        Some(0.00025),
        Some(0.00025),
        NavSlippageModel::Flat,
    );

    // Continuous sell_before_buy = false vs true with min_commission.
    let bbs = settle_continuous_rebalance_with_fees(
        &[4_000.0, 0.0],
        &[0.0, 4_000.0],
        &[true, true],
        &[true, true],
        1_000.0,
        fee_params,
        None,
        false,
    );
    let sbb = settle_continuous_rebalance_with_fees(
        &[4_000.0, 0.0],
        &[0.0, 4_000.0],
        &[true, true],
        &[true, true],
        1_000.0,
        fee_params,
        None,
        true,
    );
    assert!(bbs.buy_vals[1] < 1_000.0);
    assert!(sbb.buy_vals[1] > 3_900.0);
    assert!(
        (bbs.new_vals.iter().sum::<f64>() + bbs.new_cash + bbs.total_fee - 5_000.0).abs() < 1e-9
    );
    assert!(
        (sbb.new_vals.iter().sum::<f64>() + sbb.new_cash + sbb.total_fee - 5_000.0).abs() < 1e-9
    );

    // Integer-lot GreedyTopup with sell_before_buy = true & false.
    let mut shares_gt = [0.0, 0.0];
    let lot_gt = settle_lot_rebalance_step_with_fees(
        &mut shares_gt,
        &[100.0, 100.0],
        &[2_500.0, 2_500.0],
        &[true, true],
        &[true, true],
        5_500.0,
        NavFeeParams::from_flat_rates(0.0, 0.0, NavSlippageModel::Flat),
        10,
        None,
        LotRoundingPolicy::GreedyTopup,
        None,
        true,
    );
    assert_eq!(shares_gt, [30.0, 20.0]);
    assert!((lot_gt.new_cash - 500.0).abs() <= 1e-12);

    // Signed continuous & signed lot settlement.
    let mut signed_c = [0.0];
    let sc = settle_signed_continuous_rebalance(
        &mut signed_c,
        &[100.0],
        &[0.0],
        &[-2_000.0],
        &[true],
        &[true],
        10_000.0,
        fee_params,
        None,
    );
    assert!((signed_c[0] - (-20.0)).abs() <= 1e-12);
    assert!((sc.total_traded - 2_000.0).abs() <= 1e-12);

    let mut signed_l = [0.0];
    let sl = settle_signed_lot_rebalance_step(
        &mut signed_l,
        &[100.0],
        &[-2_600.0],
        &[true],
        &[true],
        10_000.0,
        fee_params,
        10,
        None,
        LotRoundingPolicy::Nearest,
    );
    assert_eq!(signed_l[0], -30.0);
    assert!((sl.total_traded - 3_000.0).abs() <= 1e-12);

    // NavAccountConfig.sell_before_buy = false via run_nav_account_weights.
    let cfg_bbs = NavAccountConfig {
        booksize: 10_000.0,
        warmup_days: 1,
        sell_before_buy: false,
        ..NavAccountConfig::default()
    };
    let out = run_nav_account_weights(
        &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        &[100.0; 6],
        &[100.0; 6],
        &[TradableState::Normal; 6],
        None,
        3,
        2,
        &T1CostDecl {
            buy_fee: 0.0,
            sell_fee: 0.0,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        },
        None,
        &cfg_bbs,
    )
    .unwrap();
    // Day 1 buys 100% of asset 0 (cash=0); Day 2 tries to rotate 0->1 under sell_before_buy=false
    // so buy gets 0 cash budget and asset 0 sells to 100% cash!
    assert!((out.cash_ratio[2] - 1.0).abs() <= 1e-12);
}

#[test]
fn public_intraday_snapshot_and_mbo_lob_contract() {
    let d0 = Date::from_civil(2024, 3, 1).unwrap();
    let d1 = Date::from_civil(2024, 3, 4).unwrap();

    // 1. Snapshot mode with multi-day replay & merge_attribution.
    let mut snap_sessions = BTreeMap::new();
    snap_sessions.insert(
        (20_240_301, "AAA".to_string()),
        vec![SnapshotBookEvent {
            timestamp_us: 1_000,
            seq: 0,
            bids: vec![PriceLevel {
                price: 9.99,
                qty: 5_000.0,
            }],
            asks: vec![PriceLevel {
                price: 10.01,
                qty: 5_000.0,
            }],
            last_px: Some(10.0),
            limit_up: Some(11.0),
            limit_down: Some(9.0),
        }],
    );
    let snap_idx = IntradayMatchIndex::from_snapshot_sessions(20_240_301, snap_sessions);
    assert_eq!(snap_idx.mode(), IntradayMatchMode::Snapshot);
    assert_eq!(snap_idx.cutoff_ymd(), 20_240_301);
    assert_eq!(snap_idx.event_count(), 1);
    assert!(snap_idx.has_session(d0, "AAA"));
    assert!(snap_idx.snapshot_events(d0, "AAA").is_some());

    let syms = vec!["AAA".to_string()];
    let replay = run_intraday_replay(
        &snap_idx,
        &IntradayReplayConfig {
            dates: &[d0],
            symbols: &syms,
            close: &[10.0],
            fallback_exec_px: &[10.0],
            can_buy: &[true],
            can_sell: &[true],
            target_weights: &[0.5],
            booksize: 10_000.0,
            warmup_days: 0,
            allow_short: false,
            contract_multipliers: None,
            routing_symbols: None,
            buy_commission_rates: &[0.00025],
            sell_commission_rates: &[0.00025],
            buy_extra_rates: &[0.0],
            sell_extra_rates: &[0.0],
            min_commission: 5.0,
            lot_size: Some(100.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            exec_field: "open",
            min_trade_delta: 0.0,
            skip_rebalance: None,
        },
    )
    .unwrap();
    assert_eq!(replay.attribution.filled_orders, 1);
    assert!(replay.nav[0] > 9_900.0 && replay.nav[0] < 10_000.0);

    // 2. MBO LOB mode: aggressive open sweep + cutoff violation guard.
    let mut mbo_sessions = BTreeMap::new();
    mbo_sessions.insert(
        (20_240_301, "AAA".to_string()),
        vec![
            MboEvent {
                timestamp_us: 100,
                source_rank: 0,
                seq: 0,
                event_type: MboEventType::Add,
                side: Some(BookSide::Buy),
                price: 10.00,
                qty: 500.0,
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
                qty: 500.0,
                order_id: 2,
                bid_order_id: 0,
                ask_order_id: 0,
            },
        ],
    );
    let lob_idx = IntradayMatchIndex::from_mbo_sessions(20_240_301, mbo_sessions);
    assert_eq!(lob_idx.mode(), IntradayMatchMode::Lob);
    assert!(lob_idx.mbo_events(d0, "AAA").is_some());

    let mut shares = vec![0.0];
    let step = execute_intraday_rebalance_step(
        &lob_idx,
        IntradayDayExecutionRequest {
            exec_date: d0,
            symbols: &syms,
            shares: &mut shares,
            cash: 5_000.0,
            target_vals: &[2_002.0],
            fallback_exec_px: &[10.01],
            can_buy: &[true],
            can_sell: &[true],
            buy_fee_rate: 0.0005,
            sell_fee_rate: 0.0005,
            lot_size: Some(100.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "open",
        },
    )
    .unwrap();
    assert_eq!(shares[0], 200.0);
    assert_eq!(step.attribution.filled_orders, 1);

    // Cutoff violation returns Err(ExecError::CutoffViolation).
    let mut sh_bad = vec![0.0];
    let err = execute_intraday_rebalance_step_with_options(
        &lob_idx,
        IntradayDayExecutionRequest {
            exec_date: d1,
            symbols: &syms,
            shares: &mut sh_bad,
            cash: 5_000.0,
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
        IntradayStepOptions::default(),
    )
    .unwrap_err();
    assert_eq!(err, ExecError::CutoffViolation);

    let mut acc = IntradayExecutionAttribution::default();
    merge_attribution(&mut acc, &replay.attribution);
    merge_attribution(&mut acc, &step.attribution);
    assert_eq!(acc.filled_orders, 2);
}
