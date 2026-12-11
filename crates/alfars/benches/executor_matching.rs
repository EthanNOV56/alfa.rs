//! Core L2 `alfars-executor` execution simulation & intraday matching benchmarks (ADR-015).
//!
//! All fixtures are 100% deterministic in-memory synthetic panels generated via xorshift64*
//! (zero external data, zero `rand` dependency, zero `.unwrap()`, zero bare `#[allow]`).

use std::collections::BTreeMap;

use alfars::executor::{
    BookSide, IntradayMatchIndex, IntradayReplayConfig, LotRoundingPolicy, MatrixCostDecl,
    MboEvent, MboEventType, NavAccountConfig, NavSlippageModel, PriceLevel, SnapshotBookEvent,
    TradableState, run_intraday_replay, run_nav_account_weights,
};
use alfars::time::Date;
use criterion::{Criterion, criterion_group, criterion_main};

/// Deterministic xorshift64* PRNG producing reproducible synthetic fixtures.
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

struct NavFixture {
    n_dates: usize,
    n_assets: usize,
    weights: Vec<f64>,
    close: Vec<f64>,
    exec_px: Vec<f64>,
    states: Vec<TradableState>,
    adv: Vec<f64>,
}

fn build_nav_fixture(n_dates: usize, n_assets: usize, seed: u64) -> NavFixture {
    let mut rng = XorShift64(seed);
    let cells = n_dates * n_assets;
    let mut weights = vec![0.0_f64; cells];
    let mut close = vec![0.0_f64; cells];
    let mut exec_px = vec![0.0_f64; cells];
    let mut states = vec![TradableState::Normal; cells];
    let mut adv = vec![0.0_f64; cells];

    let mut base: Vec<f64> = (0..n_assets).map(|_| 8.0 + 42.0 * rng.next_f64()).collect();
    let active_k = (n_assets / 4).max(4).min(n_assets);

    for t in 0..n_dates {
        let row_off = t * n_assets;
        let rot = (t * 3) % n_assets;
        let mut w_sum = 0.0_f64;
        for i in 0..n_assets {
            let idx = row_off + i;
            base[i] *= 1.0 + (rng.next_f64() - 0.5) * 0.035;
            close[idx] = base[i];
            exec_px[idx] = base[i] * (1.0 + (rng.next_f64() - 0.5) * 0.004);
            adv[idx] = 2.0e6 + 1.8e7 * rng.next_f64();

            // Inject ~2% limit-lock / suspension events deterministically.
            let roll = rng.next_f64();
            states[idx] = if roll < 0.006 {
                TradableState::Suspended
            } else if roll < 0.013 {
                TradableState::LimitUp
            } else if roll < 0.020 {
                TradableState::LimitDown
            } else {
                TradableState::Normal
            };

            let dist = (i + n_assets - rot) % n_assets;
            if dist < active_k {
                let raw_w = 0.5 + rng.next_f64();
                weights[idx] = raw_w;
                w_sum += raw_w;
            }
        }
        if w_sum > 0.0 {
            for w in &mut weights[row_off..row_off + n_assets] {
                *w /= w_sum;
            }
        }
    }

    NavFixture {
        n_dates,
        n_assets,
        weights,
        close,
        exec_px,
        states,
        adv,
    }
}

struct IntradayFixture {
    dates: Vec<Date>,
    symbols: Vec<String>,
    close: Vec<f64>,
    fallback_exec_px: Vec<f64>,
    can_buy: Vec<bool>,
    can_sell: Vec<bool>,
    target_weights: Vec<f64>,
    buy_comm: Vec<f64>,
    sell_comm: Vec<f64>,
    buy_extra: Vec<f64>,
    sell_extra: Vec<f64>,
}

fn synthetic_dates_and_ymds(n_dates: usize) -> (Vec<Date>, Vec<i32>) {
    let mut dates = Vec::with_capacity(n_dates);
    let mut ymds = Vec::with_capacity(n_dates);
    let mut year = 2024_i32;
    let mut month = 1_u8;
    let mut day = 2_u8;
    while dates.len() < n_dates {
        if let Some(d) = Date::from_civil(year, month, day) {
            dates.push(d);
            ymds.push(year * 10_000 + i32::from(month) * 100 + i32::from(day));
        }
        day += 1;
        if day > 28 {
            day = 1;
            month += 1;
            if month > 12 {
                month = 1;
                year += 1;
            }
        }
    }
    (dates, ymds)
}

fn build_intraday_panel(n_dates: usize, n_assets: usize, seed: u64) -> (IntradayFixture, Vec<i32>) {
    let mut rng = XorShift64(seed);
    let (dates, ymds) = synthetic_dates_and_ymds(n_dates);
    let symbols: Vec<String> = (0..n_assets)
        .map(|i| format!("{:06}.SH", 600_000 + i))
        .collect();
    let cells = n_dates * n_assets;
    let mut close = vec![0.0_f64; cells];
    let mut fallback_exec_px = vec![0.0_f64; cells];
    let can_buy = vec![true; cells];
    let can_sell = vec![true; cells];
    let mut target_weights = vec![0.0_f64; cells];

    let mut base: Vec<f64> = (0..n_assets)
        .map(|i| 12.0 + (i as f64) * 1.25 + rng.next_f64())
        .collect();
    let active_k = (n_assets / 2).max(2).min(n_assets);

    for t in 0..n_dates {
        let row_off = t * n_assets;
        let rot = (t * 2) % n_assets;
        let mut w_sum = 0.0_f64;
        for i in 0..n_assets {
            let idx = row_off + i;
            base[i] *= 1.0 + (rng.next_f64() - 0.5) * 0.02;
            fallback_exec_px[idx] = (base[i] * 100.0).round() / 100.0;
            close[idx] =
                ((base[i] * (1.0 + (rng.next_f64() - 0.5) * 0.008)) * 100.0).round() / 100.0;
            if (i + n_assets - rot) % n_assets < active_k {
                let rw = 0.5 + rng.next_f64();
                target_weights[idx] = rw;
                w_sum += rw;
            }
        }
        if w_sum > 0.0 {
            for w in &mut target_weights[row_off..row_off + n_assets] {
                *w /= w_sum;
            }
        }
    }

    (
        IntradayFixture {
            dates,
            symbols,
            close,
            fallback_exec_px,
            can_buy,
            can_sell,
            target_weights,
            buy_comm: vec![0.00025; n_dates],
            sell_comm: vec![0.00025; n_dates],
            buy_extra: vec![0.0000641; n_dates],
            sell_extra: vec![0.0005641; n_dates],
        },
        ymds,
    )
}

fn build_snapshot_index(panel: &IntradayFixture, ymds: &[i32]) -> IntradayMatchIndex {
    let n_dates = panel.dates.len();
    let n_assets = panel.symbols.len();
    let mut sessions: BTreeMap<(i32, String), Vec<SnapshotBookEvent>> = BTreeMap::new();
    let cutoff_ymd = ymds.last().copied().unwrap_or(20_241_231);

    for (t, &ymd) in ymds.iter().enumerate().take(n_dates) {
        for (i, sym) in panel.symbols.iter().enumerate().take(n_assets) {
            let mid0 = panel.fallback_exec_px[t * n_assets + i];
            let limit_up = Some((mid0 * 1.10 * 100.0).round() / 100.0);
            let limit_down = Some((mid0 * 0.90 * 100.0).round() / 100.0);
            let mut events = Vec::with_capacity(8);
            for s in 0..8usize {
                let drift = ((s as f64) - 3.5) * 0.01;
                let mid = (mid0 + drift).max(1.0);
                let bids: Vec<PriceLevel> = (0..5)
                    .map(|lvl| PriceLevel {
                        price: ((mid - 0.01 * (lvl as f64 + 1.0)) * 100.0).round() / 100.0,
                        qty: 1_500.0 + 500.0 * (lvl as f64),
                    })
                    .collect();
                let asks: Vec<PriceLevel> = (0..5)
                    .map(|lvl| PriceLevel {
                        price: ((mid + 0.01 * (lvl as f64 + 1.0)) * 100.0).round() / 100.0,
                        qty: 1_500.0 + 500.0 * (lvl as f64),
                    })
                    .collect();
                events.push(SnapshotBookEvent {
                    timestamp_us: 34_200_000_000 + (s as i64) * 1_800_000_000,
                    seq: s,
                    bids,
                    asks,
                    last_px: Some(mid),
                    limit_up,
                    limit_down,
                });
            }
            sessions.insert((ymd, sym.clone()), events);
        }
    }

    IntradayMatchIndex::from_snapshot_sessions(cutoff_ymd, sessions)
}

fn build_mbo_index(panel: &IntradayFixture, ymds: &[i32]) -> IntradayMatchIndex {
    let n_dates = panel.dates.len();
    let n_assets = panel.symbols.len();
    let mut sessions: BTreeMap<(i32, String), Vec<MboEvent>> = BTreeMap::new();
    let cutoff_ymd = ymds.last().copied().unwrap_or(20_241_231);

    for (t, &ymd) in ymds.iter().enumerate().take(n_dates) {
        for (i, sym) in panel.symbols.iter().enumerate().take(n_assets) {
            let mid = panel.fallback_exec_px[t * n_assets + i];
            let mut events = Vec::with_capacity(24);
            let mut seq = 0usize;
            let base_ts = 34_200_000_000_i64;
            let oid_base = ((t * n_assets + i + 1) as u64) * 1_000;

            // Initial 5-level bid and ask book construction (Add events).
            for lvl in 0..5u64 {
                let bid_px = ((mid - 0.01 * (lvl as f64 + 1.0)) * 100.0).round() / 100.0;
                let ask_px = ((mid + 0.01 * (lvl as f64 + 1.0)) * 100.0).round() / 100.0;
                events.push(MboEvent {
                    timestamp_us: base_ts + (seq as i64) * 1_000,
                    source_rank: 0,
                    seq,
                    event_type: MboEventType::Add,
                    side: Some(BookSide::Buy),
                    price: bid_px,
                    qty: 1_200.0 + 400.0 * (lvl as f64),
                    order_id: oid_base + 10 + lvl,
                    bid_order_id: 0,
                    ask_order_id: 0,
                });
                seq += 1;
                events.push(MboEvent {
                    timestamp_us: base_ts + (seq as i64) * 1_000,
                    source_rank: 0,
                    seq,
                    event_type: MboEventType::Add,
                    side: Some(BookSide::Sell),
                    price: ask_px,
                    qty: 1_200.0 + 400.0 * (lvl as f64),
                    order_id: oid_base + 20 + lvl,
                    bid_order_id: 0,
                    ask_order_id: 0,
                });
                seq += 1;
            }

            // Mid-session Modify (queue-preserving qty decrease), partial Cancel, and Trades.
            let best_bid = ((mid - 0.01) * 100.0).round() / 100.0;
            let best_ask = ((mid + 0.01) * 100.0).round() / 100.0;
            events.push(MboEvent {
                timestamp_us: base_ts + 60_000_000,
                source_rank: 0,
                seq,
                event_type: MboEventType::Modify,
                side: Some(BookSide::Buy),
                price: best_bid,
                qty: 900.0,
                order_id: oid_base + 10,
                bid_order_id: 0,
                ask_order_id: 0,
            });
            seq += 1;
            events.push(MboEvent {
                timestamp_us: base_ts + 120_000_000,
                source_rank: 0,
                seq,
                event_type: MboEventType::Cancel,
                side: Some(BookSide::Sell),
                price: best_ask,
                qty: 200.0,
                order_id: oid_base + 20,
                bid_order_id: 0,
                ask_order_id: 0,
            });
            seq += 1;
            for k in 0..6u64 {
                let is_buy_aggr = k % 2 == 0;
                events.push(MboEvent {
                    timestamp_us: base_ts + 200_000_000 + (k as i64) * 50_000_000,
                    source_rank: 1,
                    seq,
                    event_type: MboEventType::Trade,
                    side: Some(if is_buy_aggr {
                        BookSide::Buy
                    } else {
                        BookSide::Sell
                    }),
                    price: if is_buy_aggr { best_ask } else { best_bid },
                    qty: 500.0,
                    order_id: 0,
                    bid_order_id: if is_buy_aggr { 0 } else { oid_base + 10 },
                    ask_order_id: if is_buy_aggr { oid_base + 20 } else { 0 },
                });
                seq += 1;
            }

            sessions.insert((ymd, sym.clone()), events);
        }
    }

    IntradayMatchIndex::from_mbo_sessions(cutoff_ymd, sessions)
}

fn bench(c: &mut Criterion) {
    let cost = MatrixCostDecl::defaults();

    // 1. Continuous compounding NAV + SqrtImpact slippage.
    let nav_cont_fix = build_nav_fixture(60, 100, 0xA015_C0A7);
    let nav_cont_cfg = NavAccountConfig {
        booksize: 1_000_000.0,
        warmup_days: 1,
        allow_cash: true,
        lot_size: None,
        lot_rounding: LotRoundingPolicy::Floor,
        slippage_model: NavSlippageModel::SqrtImpact {
            impact_bps: 15.0,
            adv_floor: 1.0e5,
        },
        ..Default::default()
    };
    assert!(
        run_nav_account_weights(
            &nav_cont_fix.weights,
            &nav_cont_fix.close,
            &nav_cont_fix.exec_px,
            &nav_cont_fix.states,
            Some(&nav_cont_fix.adv),
            nav_cont_fix.n_dates,
            nav_cont_fix.n_assets,
            &cost,
            None,
            &nav_cont_cfg,
        )
        .is_ok(),
        "nav_account_continuous_sqrt_impact fixture must be valid"
    );

    // 2. Integer-lot GreedyTopup + brokerage min_commission + SqrtImpact.
    let nav_lot_fix = build_nav_fixture(60, 80, 0xA015_1075);
    let nav_lot_cfg = NavAccountConfig {
        booksize: 500_000.0,
        warmup_days: 1,
        allow_cash: true,
        lot_size: Some(100),
        lot_rounding: LotRoundingPolicy::GreedyTopup,
        slippage_model: NavSlippageModel::SqrtImpact {
            impact_bps: 10.0,
            adv_floor: 1.0e5,
        },
        min_commission: 5.0,
        ..Default::default()
    };
    assert!(
        run_nav_account_weights(
            &nav_lot_fix.weights,
            &nav_lot_fix.close,
            &nav_lot_fix.exec_px,
            &nav_lot_fix.states,
            Some(&nav_lot_fix.adv),
            nav_lot_fix.n_dates,
            nav_lot_fix.n_assets,
            &cost,
            None,
            &nav_lot_cfg,
        )
        .is_ok(),
        "nav_account_lot_greedy_topup_min_comm fixture must be valid"
    );

    // 3. Intraday L1/L2 depth-snapshot multi-slice VWAP replay.
    let (snap_panel, snap_ymds) = build_intraday_panel(10, 20, 0xA015_5AA9);
    let snap_index = build_snapshot_index(&snap_panel, &snap_ymds);
    let snap_cfg = IntradayReplayConfig {
        dates: &snap_panel.dates,
        symbols: &snap_panel.symbols,
        close: &snap_panel.close,
        fallback_exec_px: &snap_panel.fallback_exec_px,
        can_buy: &snap_panel.can_buy,
        can_sell: &snap_panel.can_sell,
        target_weights: &snap_panel.target_weights,
        booksize: 1_000_000.0,
        warmup_days: 0,
        allow_short: false,
        contract_multipliers: None,
        routing_symbols: None,
        buy_commission_rates: &snap_panel.buy_comm,
        sell_commission_rates: &snap_panel.sell_comm,
        buy_extra_rates: &snap_panel.buy_extra,
        sell_extra_rates: &snap_panel.sell_extra,
        min_commission: 5.0,
        lot_size: Some(100.0),
        lot_rounding: LotRoundingPolicy::GreedyTopup,
        sell_before_buy: true,
        exec_field: "vwap",
        min_trade_delta: 0.0,
        skip_rebalance: None,
    };
    let snap_check = run_intraday_replay(&snap_index, &snap_cfg);
    assert!(
        matches!(snap_check, Ok(ref res) if res.attribution.matched_sessions > 0),
        "intraday_snapshot_replay fixture must match sessions"
    );

    // 4. Intraday L2/L3 FIFO MBO LimitOrderBook replay.
    let (mbo_panel, mbo_ymds) = build_intraday_panel(10, 15, 0xA015_10B0);
    let mbo_index = build_mbo_index(&mbo_panel, &mbo_ymds);
    let mbo_cfg = IntradayReplayConfig {
        dates: &mbo_panel.dates,
        symbols: &mbo_panel.symbols,
        close: &mbo_panel.close,
        fallback_exec_px: &mbo_panel.fallback_exec_px,
        can_buy: &mbo_panel.can_buy,
        can_sell: &mbo_panel.can_sell,
        target_weights: &mbo_panel.target_weights,
        booksize: 1_000_000.0,
        warmup_days: 0,
        allow_short: false,
        contract_multipliers: None,
        routing_symbols: None,
        buy_commission_rates: &mbo_panel.buy_comm,
        sell_commission_rates: &mbo_panel.sell_comm,
        buy_extra_rates: &mbo_panel.buy_extra,
        sell_extra_rates: &mbo_panel.sell_extra,
        min_commission: 5.0,
        lot_size: Some(100.0),
        lot_rounding: LotRoundingPolicy::Floor,
        sell_before_buy: true,
        exec_field: "open",
        min_trade_delta: 0.0,
        skip_rebalance: None,
    };
    let mbo_check = run_intraday_replay(&mbo_index, &mbo_cfg);
    assert!(
        matches!(mbo_check, Ok(ref res) if res.attribution.matched_sessions > 0),
        "intraday_mbo_lob_replay fixture must match sessions"
    );

    let mut group = c.benchmark_group("executor_matching");

    group.bench_function("nav_account_continuous_sqrt_impact", |b| {
        b.iter(|| {
            let res = run_nav_account_weights(
                std::hint::black_box(&nav_cont_fix.weights),
                std::hint::black_box(&nav_cont_fix.close),
                std::hint::black_box(&nav_cont_fix.exec_px),
                std::hint::black_box(&nav_cont_fix.states),
                Some(std::hint::black_box(&nav_cont_fix.adv)),
                nav_cont_fix.n_dates,
                nav_cont_fix.n_assets,
                &cost,
                None,
                &nav_cont_cfg,
            );
            let _ = std::hint::black_box(res);
        })
    });

    group.bench_function("nav_account_lot_greedy_topup_min_comm", |b| {
        b.iter(|| {
            let res = run_nav_account_weights(
                std::hint::black_box(&nav_lot_fix.weights),
                std::hint::black_box(&nav_lot_fix.close),
                std::hint::black_box(&nav_lot_fix.exec_px),
                std::hint::black_box(&nav_lot_fix.states),
                Some(std::hint::black_box(&nav_lot_fix.adv)),
                nav_lot_fix.n_dates,
                nav_lot_fix.n_assets,
                &cost,
                None,
                &nav_lot_cfg,
            );
            let _ = std::hint::black_box(res);
        })
    });

    group.bench_function("intraday_snapshot_replay", |b| {
        b.iter(|| {
            let res = run_intraday_replay(
                std::hint::black_box(&snap_index),
                std::hint::black_box(&snap_cfg),
            );
            let _ = std::hint::black_box(res);
        })
    });

    group.bench_function("intraday_mbo_lob_replay", |b| {
        b.iter(|| {
            let res = run_intraday_replay(
                std::hint::black_box(&mbo_index),
                std::hint::black_box(&mbo_cfg),
            );
            let _ = std::hint::black_box(res);
        })
    });

    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
