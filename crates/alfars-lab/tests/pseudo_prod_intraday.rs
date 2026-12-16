//! Unit & integration tests for AF-108: Intraday L1/L2 snapshot and L2/L3 MBO (LOB)
//! queue-replay matching for `run_pseudo_prod(matching='snapshot'|'lob')`.
//!
//! All synthetic order books below are explicitly labeled mathematical fixtures.
//! Real-data schema tests are guarded by `Path::exists()` so CI without external
//! market files passes cleanly.

use std::collections::HashSet;

use arrow::array::StringArray;

use alfars_core::time::Date;
use alfars_data::panel::dataspec::{
    ClickHouseTableSpec, ColumnData, DataTable, SessionClock, TableSource,
    compute_clickhouse_cache_key, write_table_parquet,
};
use alfars_executor::LotRoundingPolicy;
use alfars_lab::LabError;
use alfars_lab::execution::intraday::{
    IntradayDayExecutionRequest, IntradayExecutionAttribution, IntradayMatchMode,
    execute_intraday_rebalance_step, load_intraday_match_index, merge_attribution,
};

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_civil(y, m, day).expect("valid civil date")
}

fn table_source_from_datatable(tbl: &DataTable) -> TableSource {
    let batch = tbl.to_record_batch().expect("to_record_batch");
    TableSource::new(batch)
}

fn str_col(vals: &[&str]) -> ColumnData {
    ColumnData::Str(StringArray::from(vals.to_vec()))
}

fn f64_col(vals: &[f64]) -> ColumnData {
    ColumnData::f64_non_null(vals.to_vec())
}

fn i64_col(vals: &[i64]) -> ColumnData {
    ColumnData::I64 {
        values: vals.to_vec(),
        valid: None,
    }
}

#[test]
fn snapshot_multilevel_sweep_and_attribution() {
    // Synthetic mathematical fixture: 2-level L2 book for 000001.SZ.
    // Bid1 = 9.99 x 100, Bid2 = 9.98 x 100; Ask1 = 10.01 x 100, Ask2 = 10.03 x 200.
    // Arrival mid = 10.00, arrival buy touch = 10.01.
    let tbl = DataTable::try_new(vec![
        ("ts_code".into(), str_col(&["000001.SZ"])),
        ("trade_date".into(), str_col(&["2024-01-02"])),
        ("timestamp".into(), str_col(&["2024-01-02 09:30:00"])),
        ("bid_px_1".into(), f64_col(&[9.99])),
        ("bid_sz_1".into(), f64_col(&[100.0])),
        ("bid_px_2".into(), f64_col(&[9.98])),
        ("bid_sz_2".into(), f64_col(&[100.0])),
        ("ask_px_1".into(), f64_col(&[10.01])),
        ("ask_sz_1".into(), f64_col(&[100.0])),
        ("ask_px_2".into(), f64_col(&[10.03])),
        ("ask_sz_2".into(), f64_col(&[200.0])),
    ])
    .expect("build synthetic snapshot table");

    let src = table_source_from_datatable(&tbl);
    let idx = load_intraday_match_index(
        IntradayMatchMode::Snapshot,
        &src,
        None,
        d(2024, 1, 2),
        None,
        Some(SessionClock::CnEquity),
    )
    .expect("load snapshot index");

    let syms = vec!["000001.SZ".to_string()];
    let mut shares = vec![0.0];
    let target_vals = vec![2_000.0]; // 200 shares at ref mid = 10.00
    let fallback_px = vec![10.0];
    let can_buy = vec![true];
    let can_sell = vec![true];

    let res = execute_intraday_rebalance_step(
        &idx,
        IntradayDayExecutionRequest {
            exec_date: d(2024, 1, 2),
            symbols: &syms,
            shares: &mut shares,
            cash: 5_000.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.001,
            sell_fee_rate: 0.001,
            lot_size: Some(100.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "open",
        },
    )
    .expect("execute snapshot step");

    // 100 @ 10.01 + 100 @ 10.03 = 2004.0 -> fill VWAP = 10.02
    assert!((shares[0] - 200.0).abs() < 1e-9);
    assert!((res.total_traded_notional - 2_004.0).abs() < 1e-9);
    let expected_cash = 5_000.0 - 2_004.0 * 1.001;
    assert!((res.new_cash - expected_cash).abs() < 1e-9);

    let a = &res.attribution;
    assert_eq!(a.total_orders, 1);
    assert_eq!(a.filled_orders, 1);
    assert_eq!(a.partial_fill_orders, 0);
    assert_eq!(a.unfilled_orders, 0);
    assert_eq!(a.matched_sessions, 1);
    assert!((a.fill_rate - 1.0).abs() < 1e-9);
    assert!(a.unfilled_ratio.abs() < 1e-9);
    // spread = (10.01 - 10.00)/10.00 * 1e4 = 10 bps
    assert!((a.spread_cost_bps - 10.0).abs() < 1e-6);
    // impact = (10.02 - 10.01)/10.00 * 1e4 = 10 bps
    assert!((a.market_impact_bps - 10.0).abs() < 1e-6);
    // total = 20 bps
    assert!((a.total_slippage_bps - 20.0).abs() < 1e-6);
}

#[test]
fn snapshot_partial_fill_lot_rounding_and_limit_up() {
    // Synthetic fixture: Ask1 = 10.01 x 150, Ask2 = 10.05 x 200, limit_up = 10.02.
    // Ask2 exceeds limit_up so only 150 shares are eligible; lot_size=100 trims fill to 100.
    let tbl = DataTable::try_new(vec![
        ("ts_code".into(), str_col(&["000002.SZ"])),
        ("trade_date".into(), str_col(&["2024-01-02"])),
        ("timestamp".into(), str_col(&["2024-01-02 09:30:00"])),
        ("bid_px_1".into(), f64_col(&[9.99])),
        ("bid_sz_1".into(), f64_col(&[500.0])),
        ("ask_px_1".into(), f64_col(&[10.01])),
        ("ask_sz_1".into(), f64_col(&[150.0])),
        ("ask_px_2".into(), f64_col(&[10.05])),
        ("ask_sz_2".into(), f64_col(&[200.0])),
        ("limit_up".into(), f64_col(&[10.02])),
    ])
    .expect("build synthetic table");

    let src = table_source_from_datatable(&tbl);
    let idx = load_intraday_match_index(
        IntradayMatchMode::Snapshot,
        &src,
        None,
        d(2024, 1, 2),
        None,
        None,
    )
    .expect("load index");

    let syms = vec!["000002.SZ".to_string()];
    let mut shares = vec![0.0];
    let target_vals = vec![3_000.0]; // intends 300 shares
    let fallback_px = vec![10.0];
    let can_buy = vec![true];
    let can_sell = vec![true];

    let res = execute_intraday_rebalance_step(
        &idx,
        IntradayDayExecutionRequest {
            exec_date: d(2024, 1, 2),
            symbols: &syms,
            shares: &mut shares,
            cash: 10_000.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.0,
            sell_fee_rate: 0.0,
            lot_size: Some(100.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "open",
        },
    )
    .expect("execute");

    assert!((shares[0] - 100.0).abs() < 1e-9);
    assert!((res.total_traded_notional - 1_001.0).abs() < 1e-9);
    assert_eq!(res.attribution.total_orders, 1);
    assert_eq!(res.attribution.filled_orders, 0);
    assert_eq!(res.attribution.partial_fill_orders, 1);
    assert_eq!(res.attribution.unfilled_orders, 0);
    assert!(res.attribution.fill_rate > 0.3 && res.attribution.fill_rate < 0.4);
    assert!((res.attribution.fill_rate + res.attribution.unfilled_ratio - 1.0).abs() < 1e-9);
}

#[test]
fn snapshot_sell_before_buy_and_fail_closed_missing_session() {
    // Synthetic fixture: AAA and BBB have snapshots; CCC has NO snapshots (must fail closed).
    let tbl = DataTable::try_new(vec![
        ("ts_code".into(), str_col(&["AAA", "BBB"])),
        ("trade_date".into(), str_col(&["2024-01-02", "2024-01-02"])),
        (
            "timestamp".into(),
            str_col(&["2024-01-02 09:30:00", "2024-01-02 09:30:00"]),
        ),
        ("bid_px_1".into(), f64_col(&[9.99, 9.99])),
        ("bid_sz_1".into(), f64_col(&[2_000.0, 2_000.0])),
        ("ask_px_1".into(), f64_col(&[10.01, 10.01])),
        ("ask_sz_1".into(), f64_col(&[2_000.0, 2_000.0])),
    ])
    .expect("build table");

    let src = table_source_from_datatable(&tbl);
    let idx = load_intraday_match_index(
        IntradayMatchMode::Snapshot,
        &src,
        None,
        d(2024, 1, 2),
        None,
        None,
    )
    .expect("load index");

    let syms = vec!["AAA".to_string(), "BBB".to_string(), "CCC".to_string()];
    let target_vals = vec![0.0, 5_000.0, 2_000.0];
    let fallback_px = vec![10.0, 10.0, 10.0];
    let can_buy = vec![true, true, true];
    let can_sell = vec![true, true, true];

    // sell_before_buy = true: AAA sells first -> cash funds BBB; CCC fails closed (0 fill).
    let mut shares_sbb = vec![1_000.0, 0.0, 0.0];
    let res_sbb = execute_intraday_rebalance_step(
        &idx,
        IntradayDayExecutionRequest {
            exec_date: d(2024, 1, 2),
            symbols: &syms,
            shares: &mut shares_sbb,
            cash: 0.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.001,
            sell_fee_rate: 0.001,
            lot_size: Some(100.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "open",
        },
    )
    .expect("execute sbb=true");

    assert!(shares_sbb[0].abs() < 1e-9, "AAA fully liquidated");
    assert!(
        (shares_sbb[1] - 500.0).abs() < 1e-9,
        "BBB funded by AAA proceeds"
    );
    assert!(
        shares_sbb[2].abs() < 1e-9,
        "CCC must fail closed with 0 fill"
    );
    assert_eq!(res_sbb.attribution.total_orders, 3);
    assert_eq!(res_sbb.attribution.filled_orders, 2);
    assert_eq!(res_sbb.attribution.unfilled_orders, 1);
    assert_eq!(res_sbb.attribution.matched_sessions, 2);
    assert!(res_sbb.new_cash > 0.0);

    // sell_before_buy = false with cash = 0: BBB cannot buy before AAA sells.
    let mut shares_bbs = vec![1_000.0, 0.0, 0.0];
    let res_bbs = execute_intraday_rebalance_step(
        &idx,
        IntradayDayExecutionRequest {
            exec_date: d(2024, 1, 2),
            symbols: &syms,
            shares: &mut shares_bbs,
            cash: 0.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.001,
            sell_fee_rate: 0.001,
            lot_size: Some(100.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: false,
            max_vals: None,
            exec_field: "open",
        },
    )
    .expect("execute sbb=false");

    assert!(shares_bbs[0].abs() < 1e-9, "AAA still sells in phase 2");
    assert!(shares_bbs[1].abs() < 1e-9, "BBB starved of cash in phase 1");
    assert!(shares_bbs[2].abs() < 1e-9, "CCC unfilled");
    assert_eq!(res_bbs.attribution.filled_orders, 1);
    assert_eq!(res_bbs.attribution.unfilled_orders, 2);
}

#[test]
fn snapshot_vwap_multi_slice_execution() {
    // Synthetic fixture: 4 snapshots each with 50 ask depth -> open fills 50, vwap fills 200.
    let tbl = DataTable::try_new(vec![
        ("ts_code".into(), str_col(&["AAA", "AAA", "AAA", "AAA"])),
        (
            "trade_date".into(),
            str_col(&["2024-01-02", "2024-01-02", "2024-01-02", "2024-01-02"]),
        ),
        (
            "timestamp".into(),
            str_col(&[
                "2024-01-02 09:30:00",
                "2024-01-02 10:30:00",
                "2024-01-02 13:30:00",
                "2024-01-02 14:30:00",
            ]),
        ),
        ("bid_px_1".into(), f64_col(&[9.99, 9.99, 9.99, 9.99])),
        ("bid_sz_1".into(), f64_col(&[100.0, 100.0, 100.0, 100.0])),
        ("ask_px_1".into(), f64_col(&[10.01, 10.02, 10.03, 10.04])),
        ("ask_sz_1".into(), f64_col(&[50.0, 50.0, 50.0, 50.0])),
    ])
    .expect("build vwap table");

    let src = table_source_from_datatable(&tbl);
    let idx = load_intraday_match_index(
        IntradayMatchMode::Snapshot,
        &src,
        None,
        d(2024, 1, 2),
        None,
        None,
    )
    .expect("load index");

    let syms = vec!["AAA".to_string()];
    let target_vals = vec![2_000.0]; // 200 shares
    let fallback_px = vec![10.0];
    let can_buy = vec![true];
    let can_sell = vec![true];

    let mut shares_open = vec![0.0];
    let res_open = execute_intraday_rebalance_step(
        &idx,
        IntradayDayExecutionRequest {
            exec_date: d(2024, 1, 2),
            symbols: &syms,
            shares: &mut shares_open,
            cash: 10_000.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.0,
            sell_fee_rate: 0.0,
            lot_size: None,
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "open",
        },
    )
    .expect("open exec");
    assert!((shares_open[0] - 50.0).abs() < 1e-9);
    assert_eq!(res_open.attribution.partial_fill_orders, 1);

    let mut shares_vwap = vec![0.0];
    let res_vwap = execute_intraday_rebalance_step(
        &idx,
        IntradayDayExecutionRequest {
            exec_date: d(2024, 1, 2),
            symbols: &syms,
            shares: &mut shares_vwap,
            cash: 10_000.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.0,
            sell_fee_rate: 0.0,
            lot_size: None,
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "vwap",
        },
    )
    .expect("vwap exec");
    assert!((shares_vwap[0] - 200.0).abs() < 1e-9);
    assert_eq!(res_vwap.attribution.filled_orders, 1);
    // 50*(10.01+10.02+10.03+10.04) = 2005.0
    assert!((res_vwap.total_traded_notional - 2_005.0).abs() < 1e-9);
}

#[test]
fn lob_fifo_queue_priority_cancel_and_partial_fill() {
    // Synthetic MBO fixture testing deterministic price-time FIFO queue priority:
    // Opening book: Bid 10.00 -> [id=1(100), id=2(200)]; Ask 10.02 -> [id=10(500)].
    // Our passive Buy (150 shares via exec_field="vwap") joins behind id=1 & id=2 (queue_ahead=300).
    // Then:
    //   1) Add Buy id=3 (500) @ 10.00 (behind us)
    //   2) Cancel id=1 (100) -> queue_ahead drops to 200
    //   3) Trade 200 @ 10.00 (bid_order_id=2) -> consumes id=2 ahead of us (OUR fill = 0)
    //   4) Trade 100 @ 10.00 (bid_order_id=3) -> queue_ahead == 0 -> OUR order fills 100 @ 10.00!
    //   5) Session ends -> remaining 50 cancelled -> partial fill (100/150).
    let tbl_with_cancel = DataTable::try_new(vec![
        ("ts_code".into(), str_col(&["AAA"; 7])),
        ("trade_date".into(), str_col(&["2024-01-02"; 7])),
        (
            "timestamp".into(),
            str_col(&[
                "2024-01-02 09:30:00.000",
                "2024-01-02 09:30:00.100",
                "2024-01-02 09:30:00.200",
                "2024-01-02 09:30:01.000",
                "2024-01-02 09:30:02.000",
                "2024-01-02 09:30:03.000",
                "2024-01-02 09:30:04.000",
            ]),
        ),
        (
            "event_type".into(),
            str_col(&["add", "add", "add", "cancel", "add", "trade", "trade"]),
        ),
        (
            "side".into(),
            str_col(&["buy", "buy", "sell", "buy", "buy", "sell", "sell"]),
        ),
        (
            "price".into(),
            f64_col(&[10.00, 10.00, 10.02, 10.00, 10.00, 10.00, 10.00]),
        ),
        (
            "qty".into(),
            f64_col(&[100.0, 200.0, 500.0, 100.0, 500.0, 200.0, 100.0]),
        ),
        ("order_id".into(), i64_col(&[1, 2, 10, 1, 3, 0, 0])),
        ("bid_order_id".into(), i64_col(&[0, 0, 0, 0, 0, 2, 3])),
        ("ask_order_id".into(), i64_col(&[0, 0, 0, 0, 0, 0, 0])),
    ])
    .expect("build mbo table");

    let src = table_source_from_datatable(&tbl_with_cancel);
    let idx = load_intraday_match_index(
        IntradayMatchMode::Lob,
        &src,
        None,
        d(2024, 1, 2),
        None,
        None,
    )
    .expect("load lob index");

    let syms = vec!["AAA".to_string()];
    let mut shares = vec![0.0];
    // Arrival mid = 10.01 -> target_val = 150 * 10.01 = 1501.5 -> intends 150 shares.
    let target_vals = vec![1_501.5];
    let fallback_px = vec![10.01];
    let can_buy = vec![true];
    let can_sell = vec![true];

    let res = execute_intraday_rebalance_step(
        &idx,
        IntradayDayExecutionRequest {
            exec_date: d(2024, 1, 2),
            symbols: &syms,
            shares: &mut shares,
            cash: 5_000.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.0,
            sell_fee_rate: 0.0,
            lot_size: None,
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "vwap",
        },
    )
    .expect("execute lob step");

    assert!((shares[0] - 100.0).abs() < 1e-6);
    assert!((res.total_traded_notional - 1_000.0).abs() < 1e-6);
    assert_eq!(res.attribution.total_orders, 1);
    assert_eq!(res.attribution.partial_fill_orders, 1);
    assert_eq!(res.attribution.filled_orders, 0);
    // Passive fill at 10.00 vs arrival mid 10.01 -> favorable negative slippage (-9.99 bps).
    assert!(res.attribution.total_slippage_bps < -9.0);

    // Now WITHOUT the cancel of id=1: queue_ahead = 300, trades total 300 (id=1:100 + id=2:200) -> 0 fill!
    let tbl_no_cancel = DataTable::try_new(vec![
        ("ts_code".into(), str_col(&["AAA"; 5])),
        ("trade_date".into(), str_col(&["2024-01-02"; 5])),
        (
            "timestamp".into(),
            str_col(&[
                "2024-01-02 09:30:00.000",
                "2024-01-02 09:30:00.100",
                "2024-01-02 09:30:00.200",
                "2024-01-02 09:30:02.000",
                "2024-01-02 09:30:03.000",
            ]),
        ),
        (
            "event_type".into(),
            str_col(&["add", "add", "add", "trade", "trade"]),
        ),
        (
            "side".into(),
            str_col(&["buy", "buy", "sell", "sell", "sell"]),
        ),
        (
            "price".into(),
            f64_col(&[10.00, 10.00, 10.02, 10.00, 10.00]),
        ),
        ("qty".into(), f64_col(&[100.0, 200.0, 500.0, 100.0, 200.0])),
        ("order_id".into(), i64_col(&[1, 2, 10, 0, 0])),
        ("bid_order_id".into(), i64_col(&[0, 0, 0, 1, 2])),
        ("ask_order_id".into(), i64_col(&[0, 0, 0, 0, 0])),
    ])
    .expect("build mbo no-cancel table");

    let src2 = table_source_from_datatable(&tbl_no_cancel);
    let idx2 = load_intraday_match_index(
        IntradayMatchMode::Lob,
        &src2,
        None,
        d(2024, 1, 2),
        None,
        None,
    )
    .expect("load lob index 2");

    let mut shares2 = vec![0.0];
    let res2 = execute_intraday_rebalance_step(
        &idx2,
        IntradayDayExecutionRequest {
            exec_date: d(2024, 1, 2),
            symbols: &syms,
            shares: &mut shares2,
            cash: 5_000.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.0,
            sell_fee_rate: 0.0,
            lot_size: None,
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "vwap",
        },
    )
    .expect("execute lob step 2");

    assert!(
        shares2[0].abs() < 1e-9,
        "queue ahead never exhausted -> 0 fill"
    );
    assert_eq!(res2.attribution.unfilled_orders, 1);
    assert!(res2.attribution.fill_rate.abs() < 1e-9);
}

#[test]
fn lob_aggressive_sweep_plus_passive_remainder() {
    // Synthetic MBO fixture: opening Ask has only 40 @ 10.02 + 30 @ 10.04; Bid has 100 @ 10.00.
    // Aggressive open Buy for 100 sweeps 70 across Asks, then rests 30 behind Bid 10.00.
    // Subsequent Trade of 130 @ 10.00 consumes Bid 100 and fills our resting 30 @ 10.00!
    let tbl = DataTable::try_new(vec![
        ("ts_code".into(), str_col(&["AAA"; 4])),
        ("trade_date".into(), str_col(&["2024-01-02"; 4])),
        (
            "timestamp".into(),
            str_col(&[
                "2024-01-02 09:30:00.000",
                "2024-01-02 09:30:00.100",
                "2024-01-02 09:30:00.200",
                "2024-01-02 09:31:00.000",
            ]),
        ),
        (
            "event_type".into(),
            str_col(&["add", "add", "add", "trade"]),
        ),
        ("side".into(), str_col(&["buy", "sell", "sell", "sell"])),
        ("price".into(), f64_col(&[10.00, 10.02, 10.04, 10.00])),
        ("qty".into(), f64_col(&[100.0, 40.0, 30.0, 130.0])),
        ("order_id".into(), i64_col(&[1, 2, 3, 0])),
    ])
    .expect("build mbo table");

    let src = table_source_from_datatable(&tbl);
    let idx = load_intraday_match_index(
        IntradayMatchMode::Lob,
        &src,
        None,
        d(2024, 1, 2),
        None,
        None,
    )
    .expect("load index");

    let syms = vec!["AAA".to_string()];
    let mut shares = vec![0.0];
    let target_vals = vec![1_001.0]; // 100 shares at mid 10.01
    let fallback_px = vec![10.01];
    let can_buy = vec![true];
    let can_sell = vec![true];

    let res = execute_intraday_rebalance_step(
        &idx,
        IntradayDayExecutionRequest {
            exec_date: d(2024, 1, 2),
            symbols: &syms,
            shares: &mut shares,
            cash: 5_000.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.0,
            sell_fee_rate: 0.0,
            lot_size: None,
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "open",
        },
    )
    .expect("execute");

    assert!((shares[0] - 100.0).abs() < 1e-6);
    // 40*10.02 + 30*10.04 + 30*10.00 = 400.8 + 301.2 + 300.0 = 1002.0
    assert!((res.total_traded_notional - 1_002.0).abs() < 1e-6);
    assert_eq!(res.attribution.filled_orders, 1);
}

#[test]
fn schema_validation_fails_closed() {
    // 1) Snapshot missing ask columns
    let bad_snap = DataTable::try_new(vec![
        ("ts_code".into(), str_col(&["AAA"])),
        ("trade_date".into(), str_col(&["2024-01-02"])),
        ("timestamp".into(), str_col(&["2024-01-02 09:30:00"])),
        ("bid_px_1".into(), f64_col(&[10.0])),
        ("bid_sz_1".into(), f64_col(&[100.0])),
    ])
    .expect("build bad snap");
    let err = load_intraday_match_index(
        IntradayMatchMode::Snapshot,
        &table_source_from_datatable(&bad_snap),
        None,
        d(2024, 1, 2),
        None,
        None,
    )
    .expect_err("missing ask columns must fail");
    assert!(matches!(err, LabError::Internal(ref msg) if msg.contains("ask_px_1")));

    // 2) Snapshot with invalid/empty timestamp
    let bad_ts = DataTable::try_new(vec![
        ("ts_code".into(), str_col(&["AAA"])),
        ("trade_date".into(), str_col(&["2024-01-02"])),
        ("timestamp".into(), str_col(&[""])),
        ("bid_px_1".into(), f64_col(&[9.99])),
        ("bid_sz_1".into(), f64_col(&[100.0])),
        ("ask_px_1".into(), f64_col(&[10.01])),
        ("ask_sz_1".into(), f64_col(&[100.0])),
    ])
    .expect("build bad ts");
    let err_ts = load_intraday_match_index(
        IntradayMatchMode::Snapshot,
        &table_source_from_datatable(&bad_ts),
        None,
        d(2024, 1, 2),
        None,
        None,
    )
    .expect_err("empty timestamp must fail");
    assert!(matches!(err_ts, LabError::Internal(ref msg) if msg.contains("timestamp")));

    // 3) LOB missing event_type / order_id
    let bad_lob = DataTable::try_new(vec![
        ("ts_code".into(), str_col(&["AAA"])),
        ("timestamp".into(), str_col(&["2024-01-02 09:30:00"])),
        ("side".into(), str_col(&["buy"])),
        ("price".into(), f64_col(&[10.0])),
        ("qty".into(), f64_col(&[100.0])),
    ])
    .expect("build bad lob");
    let err_lob = load_intraday_match_index(
        IntradayMatchMode::Lob,
        &table_source_from_datatable(&bad_lob),
        None,
        d(2024, 1, 2),
        None,
        None,
    )
    .expect_err("missing event_type must fail");
    assert!(matches!(err_lob, LabError::Internal(ref msg) if msg.contains("event_type")));
}

#[test]
fn pit_cutoff_enforcement_and_truncation_invariance() {
    // Synthetic 1-day vs 2-day TableSource; cutoff = 2024-01-02 must yield bit-exact results
    // and physically drop all 2024-01-03 rows (including cross-midnight night-session ticks!).
    let t_only = DataTable::try_new(vec![
        ("ts_code".into(), str_col(&["AAA"])),
        ("timestamp".into(), str_col(&["2024-01-02 09:30:00"])),
        ("bid_px_1".into(), f64_col(&[9.99])),
        ("bid_sz_1".into(), f64_col(&[500.0])),
        ("ask_px_1".into(), f64_col(&[10.01])),
        ("ask_sz_1".into(), f64_col(&[500.0])),
    ])
    .expect("t_only");

    let t_plus_future = DataTable::try_new(vec![
        ("ts_code".into(), str_col(&["AAA", "AAA", "AAA"])),
        (
            "timestamp".into(),
            str_col(&[
                "2024-01-02 09:30:00",
                "2024-01-02 21:00:00", // CnFutures night rollover -> trading_day = 2024-01-03!
                "2024-01-03 09:30:00",
            ]),
        ),
        ("bid_px_1".into(), f64_col(&[9.99, 12.00, 15.00])),
        ("bid_sz_1".into(), f64_col(&[500.0, 500.0, 500.0])),
        ("ask_px_1".into(), f64_col(&[10.01, 12.02, 15.02])),
        ("ask_sz_1".into(), f64_col(&[500.0, 500.0, 500.0])),
    ])
    .expect("t_plus_future");

    let cutoff = d(2024, 1, 2);
    let idx_trunc = load_intraday_match_index(
        IntradayMatchMode::Snapshot,
        &table_source_from_datatable(&t_only),
        None,
        cutoff,
        None,
        Some(SessionClock::CnFutures),
    )
    .expect("idx_trunc");

    let idx_full = load_intraday_match_index(
        IntradayMatchMode::Snapshot,
        &table_source_from_datatable(&t_plus_future),
        None,
        cutoff,
        None,
        Some(SessionClock::CnFutures),
    )
    .expect("idx_full");

    assert!(idx_full.has_session(d(2024, 1, 2), "AAA"));
    assert!(!idx_full.has_session(d(2024, 1, 3), "AAA"));
    assert_eq!(idx_trunc.event_count(), 1);
    assert_eq!(idx_full.event_count(), 1);

    let syms = vec!["AAA".to_string()];
    let target_vals = vec![2_000.0];
    let fallback_px = vec![10.0];
    let can_buy = vec![true];
    let can_sell = vec![true];

    let mut sh1 = vec![0.0];
    let r1 = execute_intraday_rebalance_step(
        &idx_trunc,
        IntradayDayExecutionRequest {
            exec_date: cutoff,
            symbols: &syms,
            shares: &mut sh1,
            cash: 5_000.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.0005,
            sell_fee_rate: 0.0005,
            lot_size: Some(100.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "vwap",
        },
    )
    .expect("exec trunc");

    let mut sh2 = vec![0.0];
    let r2 = execute_intraday_rebalance_step(
        &idx_full,
        IntradayDayExecutionRequest {
            exec_date: cutoff,
            symbols: &syms,
            shares: &mut sh2,
            cash: 5_000.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.0005,
            sell_fee_rate: 0.0005,
            lot_size: Some(100.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "vwap",
        },
    )
    .expect("exec full");

    assert_eq!(sh1[0].to_bits(), sh2[0].to_bits());
    assert_eq!(r1.new_cash.to_bits(), r2.new_cash.to_bits());
    assert_eq!(
        r1.total_traded_notional.to_bits(),
        r2.total_traded_notional.to_bits()
    );
    assert_eq!(
        r1.attribution.total_slippage_bps.to_bits(),
        r2.attribution.total_slippage_bps.to_bits()
    );

    // Executing on post-cutoff date must fail closed with Lookahead.
    let mut sh3 = vec![0.0];
    let err_lookahead = execute_intraday_rebalance_step(
        &idx_full,
        IntradayDayExecutionRequest {
            exec_date: d(2024, 1, 3),
            symbols: &syms,
            shares: &mut sh3,
            cash: 5_000.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.0,
            sell_fee_rate: 0.0,
            lot_size: None,
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "open",
        },
    )
    .expect_err("post-cutoff exec must fail closed");
    assert!(matches!(err_lookahead, LabError::Lookahead { .. }));
}

#[test]
fn merge_attribution_notional_weighted() {
    let mut acc = IntradayExecutionAttribution::default();
    let d1 = IntradayExecutionAttribution {
        total_intended_notional: 1_000.0,
        total_filled_notional: 1_000.0,
        fill_rate: 1.0,
        unfilled_ratio: 0.0,
        spread_cost_bps: 10.0,
        market_impact_bps: 5.0,
        total_slippage_bps: 15.0,
        total_orders: 1,
        filled_orders: 1,
        partial_fill_orders: 0,
        unfilled_orders: 0,
        matched_sessions: 1,
    };
    let d2 = IntradayExecutionAttribution {
        total_intended_notional: 4_000.0,
        total_filled_notional: 3_000.0,
        fill_rate: 0.75,
        unfilled_ratio: 0.25,
        spread_cost_bps: 20.0,
        market_impact_bps: 15.0,
        total_slippage_bps: 35.0,
        total_orders: 2,
        filled_orders: 1,
        partial_fill_orders: 1,
        unfilled_orders: 0,
        matched_sessions: 2,
    };
    merge_attribution(&mut acc, &d1);
    merge_attribution(&mut acc, &d2);

    assert!((acc.total_intended_notional - 5_000.0).abs() < 1e-9);
    assert!((acc.total_filled_notional - 4_000.0).abs() < 1e-9);
    assert!((acc.fill_rate - 0.8).abs() < 1e-9);
    assert!((acc.unfilled_ratio - 0.2).abs() < 1e-9);
    // Weighted spread = (1000*10 + 3000*20)/4000 = 17.5 bps
    assert!((acc.spread_cost_bps - 17.5).abs() < 1e-9);
    // Weighted impact = (1000*5 + 3000*15)/4000 = 12.5 bps
    assert!((acc.market_impact_bps - 12.5).abs() < 1e-9);
    // Weighted total = 30.0 bps
    assert!((acc.total_slippage_bps - 30.0).abs() < 1e-9);
    assert_eq!(acc.total_orders, 3);
    assert_eq!(acc.filled_orders, 2);
    assert_eq!(acc.partial_fill_orders, 1);
    assert_eq!(acc.matched_sessions, 3);
}

#[test]
fn real_data_cn_futures_l1_snapshot_schema() {
    let Some(base_dir) = std::env::var_os("ALFARS_INTRADAY_FIXTURE_DIR") else {
        return;
    };
    let path = std::path::PathBuf::from(base_dir).join("futures_l1_train_sample.parquet");
    if !path.exists() {
        return;
    }

    let mut targets = HashSet::new();
    targets.insert("IF2310".to_string());
    let src = TableSource::new(path).with_session_clock(SessionClock::CnFutures);
    let idx = load_intraday_match_index(
        IntradayMatchMode::Snapshot,
        &src,
        None,
        d(2023, 10, 18),
        Some(&targets),
        Some(SessionClock::CnFutures),
    )
    .expect("load real CN futures L1 parquet");

    assert!(idx.has_session(d(2023, 10, 18), "IF2310"));
    let evts = idx
        .snapshot_events(d(2023, 10, 18), "IF2310")
        .expect("IF2310 snapshots");
    assert!(!evts.is_empty());

    let syms = vec!["IF2310".to_string()];
    let mut shares = vec![0.0];
    let target_vals = vec![10_000.0];
    let fallback_px = vec![3_636.0];
    let can_buy = vec![true];
    let can_sell = vec![true];

    let res = execute_intraday_rebalance_step(
        &idx,
        IntradayDayExecutionRequest {
            exec_date: d(2023, 10, 18),
            symbols: &syms,
            shares: &mut shares,
            cash: 50_000.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.0001,
            sell_fee_rate: 0.0001,
            lot_size: Some(1.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "open",
        },
    )
    .expect("execute real futures snapshot step");

    assert!(shares[0] >= 1.0);
    assert!(res.new_cash >= 0.0);
    assert!(res.attribution.spread_cost_bps.is_finite());
    assert!(res.attribution.total_slippage_bps.is_finite());
}

#[test]
fn real_data_cn_ashare_wind_l2_snapshot_and_lob() {
    let Some(base_dir) = std::env::var_os("ALFARS_INTRADAY_FIXTURE_DIR") else {
        return;
    };
    let dir = std::path::PathBuf::from(base_dir).join("stock_l2_20170103");
    let snap_path = dir.join("l2_snapshot_20170103.parquet");
    let order_path = dir.join("l2_order_20170103.parquet");
    let trade_path = dir.join("l2_trade_20170103.parquet");
    if !snap_path.exists() || !order_path.exists() || !trade_path.exists() {
        return;
    }

    let mut targets = HashSet::new();
    targets.insert("000001.SZ".to_string());

    // 1) Wind L2 10-level snapshot with integer 1e-4 price scaling
    let snap_idx = load_intraday_match_index(
        IntradayMatchMode::Snapshot,
        &TableSource::new(&snap_path),
        None,
        d(2017, 1, 3),
        Some(&targets),
        Some(SessionClock::CnEquity),
    )
    .expect("load real Wind L2 snapshot");

    let snap_evts = snap_idx
        .snapshot_events(d(2017, 1, 3), "000001.SZ")
        .expect("000001.SZ L2 snapshots");
    assert!(!snap_evts.is_empty());
    let first_non_empty = snap_evts
        .iter()
        .find(|e| !e.bids.is_empty() && !e.asks.is_empty())
        .expect("at least one non-empty snapshot");
    // Verify 1e-4 integer scaling produced realistic ~9.10 RMB prices (not 91000!).
    assert!(first_non_empty.bids[0].price > 5.0 && first_non_empty.bids[0].price < 20.0);
    assert!(first_non_empty.asks[0].price > 5.0 && first_non_empty.asks[0].price < 20.0);

    let syms = vec!["000001.SZ".to_string()];
    let mut shares = vec![0.0];
    let target_vals = vec![50_000.0];
    let fallback_px = vec![9.10];
    let can_buy = vec![true];
    let can_sell = vec![true];

    let snap_res = execute_intraday_rebalance_step(
        &snap_idx,
        IntradayDayExecutionRequest {
            exec_date: d(2017, 1, 3),
            symbols: &syms,
            shares: &mut shares,
            cash: 100_000.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.0003,
            sell_fee_rate: 0.0013,
            lot_size: Some(100.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "vwap",
        },
    )
    .expect("execute Wind L2 snapshot");
    assert!(shares[0] > 0.0);
    assert!(snap_res.new_cash >= 0.0);
    assert!(snap_res.attribution.total_slippage_bps.is_finite());

    // 2) Paired Wind L2 MBO (l2_order + l2_trade) queue replay
    let lob_idx = load_intraday_match_index(
        IntradayMatchMode::Lob,
        &TableSource::new(&order_path),
        Some(&TableSource::new(&trade_path)),
        d(2017, 1, 3),
        Some(&targets),
        Some(SessionClock::CnEquity),
    )
    .expect("load real Wind L2 paired order+trade");

    assert!(lob_idx.has_session(d(2017, 1, 3), "000001.SZ"));
    let mbo_evts = lob_idx
        .mbo_events(d(2017, 1, 3), "000001.SZ")
        .expect("000001.SZ MBO events");
    assert!(mbo_evts.len() > 1_000);

    let mut lob_shares = vec![0.0];
    let lob_res = execute_intraday_rebalance_step(
        &lob_idx,
        IntradayDayExecutionRequest {
            exec_date: d(2017, 1, 3),
            symbols: &syms,
            shares: &mut lob_shares,
            cash: 100_000.0,
            target_vals: &target_vals,
            fallback_exec_px: &fallback_px,
            can_buy: &can_buy,
            can_sell: &can_sell,
            buy_fee_rate: 0.0003,
            sell_fee_rate: 0.0013,
            lot_size: Some(100.0),
            lot_rounding: LotRoundingPolicy::Floor,
            sell_before_buy: true,
            max_vals: None,
            exec_field: "open",
        },
    )
    .expect("execute Wind L2 LOB");
    assert!(lob_shares[0] > 0.0);
    assert!(lob_res.new_cash >= 0.0);
    assert!(lob_res.attribution.total_slippage_bps.is_finite());
}

#[test]
fn af151_clickhouse_visibility_breach_propagates_as_lookahead_error() {
    // Synthetic mathematical fixture: a ClickHouse intraday source whose returned rows
    // contain a post-cutoff trade_date must fail closed with `LabError::Lookahead`
    // (mapped to Python `alfars.LookaheadError`) rather than `LabError::Internal`.
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache_dir = tmp.path().join("ch_intraday_cache");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");

    let cutoff_naive = chrono::NaiveDate::from_ymd_opt(2024, 1, 5).expect("valid cutoff");
    let cutoff = d(2024, 1, 5);

    let ch_spec = ClickHouseTableSpec::new("l2_snapshot_1s")
        .with_columns(vec![
            "ts_code".into(),
            "trade_date".into(),
            "timestamp".into(),
            "bid_px_1".into(),
            "bid_sz_1".into(),
            "ask_px_1".into(),
            "ask_sz_1".into(),
        ])
        .with_date_format("ymd_str")
        .with_cache_dir(cache_dir.clone())
        .with_timeout_secs(5);

    let cache_key = compute_clickhouse_cache_key(
        &ch_spec,
        Some("ts_code"),
        Some("trade_date"),
        None,
        Some(cutoff_naive),
    );
    let cached_path = cache_dir.join(format!("ch_{cache_key}.parquet"));

    let leaky_tbl = DataTable::try_new(vec![
        ("ts_code".into(), str_col(&["000001.SZ", "000001.SZ"])),
        ("trade_date".into(), str_col(&["20240105", "20240110"])),
        (
            "timestamp".into(),
            str_col(&["2024-01-05 09:30:00", "2024-01-10 09:30:00"]),
        ),
        ("bid_px_1".into(), f64_col(&[9.99, 10.19])),
        ("bid_sz_1".into(), f64_col(&[100.0, 100.0])),
        ("ask_px_1".into(), f64_col(&[10.01, 10.21])),
        ("ask_sz_1".into(), f64_col(&[100.0, 100.0])),
    ])
    .expect("leaky synthetic snapshot table");
    write_table_parquet(&leaky_tbl, &cached_path, false).expect("write leaky cache parquet");

    let ch_src = TableSource::new(ch_spec);

    let snap_err = load_intraday_match_index(
        IntradayMatchMode::Snapshot,
        &ch_src,
        None,
        cutoff,
        None,
        Some(SessionClock::CnEquity),
    )
    .expect_err("leaky ClickHouse snapshot source must fail closed");
    match snap_err {
        LabError::Lookahead { ref detail } => {
            assert!(
                detail.contains("snapshot")
                    && detail.contains("2024-01-05")
                    && detail.contains("2024-01-10"),
                "expected snapshot lookahead detail with cutoff and leaky date, got: {detail}"
            );
        }
        other => panic!("expected LabError::Lookahead for snapshot, got {other:?}"),
    }

    let lob_err = load_intraday_match_index(
        IntradayMatchMode::Lob,
        &ch_src,
        None,
        cutoff,
        None,
        Some(SessionClock::CnEquity),
    )
    .expect_err("leaky ClickHouse LOB source must fail closed");
    match lob_err {
        LabError::Lookahead { ref detail } => {
            assert!(
                detail.contains("lob(mbo)")
                    && detail.contains("2024-01-05")
                    && detail.contains("2024-01-10"),
                "expected lob(mbo) lookahead detail with cutoff and leaky date, got: {detail}"
            );
        }
        other => panic!("expected LabError::Lookahead for lob, got {other:?}"),
    }
}
