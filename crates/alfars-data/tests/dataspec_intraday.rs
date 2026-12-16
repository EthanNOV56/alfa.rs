#![allow(clippy::unwrap_used, clippy::panic)]

//! Integration tests for v0.10.0 L1 DataSpec & DataEnv features:
//! - AF-082: Untruncated static exchange calendar for `DataSpec.derived` (`tol=0.0`)
//! - AF-084 / AF-085 / AF-090: Sub-daily `TableSource`, `SessionClock`, cross-midnight
//!   `trading_day=YYYYMMDD` Hive partition pruning, `IntradayRollupJoin`, and completed-session
//!   microstructure operators (`lag_g`, `group_cumsum`, `group_cummax`, `group_cumfrac_mask`,
//!   `vol_topq_mask`, `intraday_same_slot_agg`, `lob_ofi`)
//! - AF-086: Causal `FuturesRollJoin` (`decision_lag_td >= 1`, `monotonic_forward`,
//!   `confirm_days`, same-contract `roll_adj_ret`)
//! - AF-087: Single-date `OptionSurfaceJoin` (`dominant_oi` multiplier filter, BS IV/Delta,
//!   total-variance tenor interpolation, `rr25`/`bf25`/`term_slope`/`pc_*_ratio`)
//! - AF-088 / AF-089: Cross-asset `DataEnv` vocabulary (`futures`/`option`/`macro`, `1h`/`8h`),
//!   Tushare table manifest, and `opt_contract_adj` / `fund_nav_t1` PIT contracts
//!
//! All datasets in this suite are explicitly labeled synthetic mathematical/PIT verification
//! fixtures (never presented as real market validation).

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use alfars_core::time::Frequency;
use alfars_finmath::{bs_call_scalar, bs_put_scalar};
use arrow::array::{
    Array, Float64Array, Int64Array, StringArray, Time32SecondArray, TimestampSecondArray,
};
use arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use arrow::record_batch::RecordBatch;
use chrono::NaiveDate;
use parquet::arrow::ArrowWriter;
use tempfile::tempdir;

use alfars_data::panel::dataspec::{
    DataSpec, DataTable, FuturesRollJoin, IntradayRollupJoin, JoinSpec, OptionSurfaceJoin,
    SessionClock, TableSource, assemble_no_foreign, resolve_table_source_files,
};
use alfars_data::storage::sources::tushare::TushareProduct;
use alfars_data::{
    FUND_NAV_T1_REQUIRED_COLS, OPT_CONTRACT_ADJ_REQUIRED_COLS, catalog_frequency_label,
    frequency_from_catalog_label, from_config, fund_nav_t1_asof_join, opt_contract_adj_asof_join,
    validate_fund_nav_t1_columns, validate_opt_contract_adj_columns,
};

fn d(y: i32, m: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(y, m, day).unwrap()
}

fn write_batch_parquet(path: &Path, batch: &RecordBatch) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
}

fn f64_vec(table: &DataTable, col: &str) -> Vec<Option<f64>> {
    let c = table
        .column(col)
        .unwrap_or_else(|| panic!("missing col {col}"));
    let (v, m) = c.to_f64_with_valid();
    v.iter()
        .zip(m.iter())
        .map(|(&val, &mask)| (mask != 0 && val.is_finite()).then_some(val))
        .collect()
}

fn str_vec(table: &DataTable, col: &str) -> Vec<Option<String>> {
    let c = table
        .column(col)
        .unwrap_or_else(|| panic!("missing col {col}"));
    let arr = c.to_str_array();
    (0..arr.len())
        .map(|i| (!arr.is_null(i)).then(|| arr.value(i).to_string()))
        .collect()
}

fn assert_close(actual: Option<f64>, expected: f64, tol: f64) {
    let v = actual.unwrap_or_else(|| panic!("expected {expected}, got None/NaN"));
    assert!(
        (v - expected).abs() <= tol,
        "expected {expected} +- {tol}, got {v}"
    );
}

fn assert_exact_f64_opt_slice(a: &[Option<f64>], b: &[Option<f64>]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        match (x, y) {
            (None, None) => {}
            (Some(xv), Some(yv)) => assert_eq!(
                xv.to_bits(),
                yv.to_bits(),
                "mismatch at row {i}: {xv} vs {yv}"
            ),
            _ => panic!("null mismatch at row {i}: {x:?} vs {y:?}"),
        }
    }
}

fn make_calendar_batch(open_dates: &[&str]) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("cal_date", DataType::Utf8, false),
            Field::new("is_open", DataType::Int64, false),
        ])),
        vec![
            Arc::new(StringArray::from(open_dates.to_vec())),
            Arc::new(Int64Array::from(vec![1i64; open_dates.len()])),
        ],
    )
    .unwrap()
}

fn make_primary_batch(rows: &[(&str, &str, f64)]) -> RecordBatch {
    let syms: Vec<&str> = rows.iter().map(|r| r.0).collect();
    let dts: Vec<&str> = rows.iter().map(|r| r.1).collect();
    let closes: Vec<f64> = rows.iter().map(|r| r.2).collect();
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(syms)),
            Arc::new(StringArray::from(dts)),
            Arc::new(Float64Array::from(closes)),
        ],
    )
    .unwrap()
}

// ---------------------------------------------------------------------------
// 1. AF-082: Untruncated Static Calendar for DataSpec.derived
// ---------------------------------------------------------------------------

#[test]
fn test_af082_untruncated_derived_calendar_and_truncation_invariance() {
    let primary = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("td_num", DataType::Float64, false),
            Field::new("fut_num", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["A"; 6])),
            Arc::new(StringArray::from(vec![
                "20220104", "20220105", "20220106", "20220107", "20220110", "20220111",
            ])),
            Arc::new(Float64Array::from(vec![10.0; 6])),
            Arc::new(Float64Array::from(vec![
                20220104.0, 20220105.0, 20220106.0, 20220107.0, 20220110.0, 20220111.0,
            ])),
            Arc::new(Float64Array::from(vec![20220113.0; 6])),
        ],
    )
    .unwrap();

    let cal = make_calendar_batch(&[
        "20220104", "20220105", "20220106", "20220107", "20220110", "20220111", "20220112",
        "20220113", "20220114",
    ]);

    let mut spec = DataSpec::new(TableSource::new(primary));
    spec.calendar = Some(TableSource::new(cal));
    spec.derived = vec![
        (
            "td_to_lit".into(),
            "cal_trading_days_between(trade_date, \"20220113\")".into(),
        ),
        (
            "td_to_num".into(),
            "cal_trading_days_between(td_num, fut_num)".into(),
        ),
        (
            "td_std".into(),
            "trading_days_between(trade_date, \"20220113\")".into(),
        ),
    ];

    let full = assemble_no_foreign(&spec, Some(d(2022, 1, 11)), None).unwrap();
    let expected_full = vec![
        Some(7.0),
        Some(6.0),
        Some(5.0),
        Some(4.0),
        Some(3.0),
        Some(2.0),
    ];
    assert_exact_f64_opt_slice(&f64_vec(&full.table, "td_to_lit"), &expected_full);
    assert_exact_f64_opt_slice(&f64_vec(&full.table, "td_to_num"), &expected_full);
    assert_exact_f64_opt_slice(&f64_vec(&full.table, "td_std"), &expected_full);

    // Truncated at 2022-01-07: must match prefix bit-for-bit (tol = 0.0!)
    let trunc = assemble_no_foreign(&spec, Some(d(2022, 1, 7)), None).unwrap();
    let expected_trunc = vec![Some(7.0), Some(6.0), Some(5.0), Some(4.0)];
    assert_exact_f64_opt_slice(&f64_vec(&trunc.table, "td_to_lit"), &expected_trunc);
    assert_exact_f64_opt_slice(&f64_vec(&trunc.table, "td_to_num"), &expected_trunc);
    assert_exact_f64_opt_slice(&f64_vec(&trunc.table, "td_std"), &expected_trunc);
}

// ---------------------------------------------------------------------------
// 2. AF-084 & AF-085: IntradayRollupJoin & Completed-Session Microstructure Ops
// ---------------------------------------------------------------------------

#[test]
fn test_af084_af085_intraday_rollup_and_microstructure_ops() {
    let primary = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("daily_close_1500", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "000001.SZ",
                "000001.SZ",
                "000001.SZ",
            ])),
            Arc::new(StringArray::from(vec!["20240102", "20240103", "20240104"])),
            Arc::new(Float64Array::from(vec![10.4, 10.8, 11.2])),
            Arc::new(Float64Array::from(vec![10.4, 10.8, 11.2])),
        ],
    )
    .unwrap();

    // 3 days x 4 bars per day (2 AM + 2 PM) with LOB quotes across lunch gap 11:30 -> 13:05
    // Day 1 (20240102): AM vol = 15 + 25 = 40.0; PM vol = 10 + 50 = 60.0
    //   Bar0 09:35: bp=10.0, bv=100, ap=10.2, av=80 -> OFI = 0.0 (first bar)
    //   Bar1 11:30: bp=10.1, bv=50,  ap=10.2, av=75 -> d_vb = 50, d_va = -5 -> OFI = 55.0
    //   Bar2 13:05: bp=10.5, bv=999, ap=10.6, av=10 -> OFI = 0.0 (lunch gap reset!)
    //   Bar3 14:55: bp=10.5, bv=990, ap=10.7, av=20 -> d_vb = -9, d_va = -10 -> OFI = +1.0
    //   Sum OFI day 1 = 0 + 55 + 0 + 1 = 56.0
    // Day 2 (20240103): AM vol = 10 + 20 = 30.0; PM vol = 30 + 40 = 70.0
    // Day 3 (20240104): AM vol = 5 + 15 = 20.0; PM vol = 20 + 60 = 80.0
    let bars = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("bar_time", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("volume", DataType::Float64, false),
            Field::new("bp", DataType::Float64, false),
            Field::new("bv", DataType::Float64, false),
            Field::new("ap", DataType::Float64, false),
            Field::new("av", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000001.SZ"; 12])),
            Arc::new(StringArray::from(vec![
                "20240102", "20240102", "20240102", "20240102", "20240103", "20240103", "20240103",
                "20240103", "20240104", "20240104", "20240104", "20240104",
            ])),
            Arc::new(StringArray::from(vec![
                "09:35:00", "11:30:00", "13:05:00", "14:55:00", "09:35:00", "11:30:00", "13:05:00",
                "14:55:00", "09:35:00", "11:30:00", "13:05:00", "14:55:00",
            ])),
            Arc::new(Float64Array::from(vec![
                10.0, 10.2, 10.1, 10.4, 10.5, 10.6, 10.7, 10.8, 11.0, 11.1, 10.9, 11.2,
            ])),
            Arc::new(Float64Array::from(vec![
                15.0, 25.0, 10.0, 50.0, 10.0, 20.0, 30.0, 40.0, 5.0, 15.0, 20.0, 60.0,
            ])),
            Arc::new(Float64Array::from(vec![
                10.0, 10.1, 10.5, 10.5, 10.5, 10.5, 10.6, 10.6, 11.0, 11.0, 10.9, 10.9,
            ])),
            Arc::new(Float64Array::from(vec![
                100.0, 50.0, 999.0, 990.0, 100.0, 120.0, 200.0, 210.0, 50.0, 60.0, 80.0, 90.0,
            ])),
            Arc::new(Float64Array::from(vec![
                10.2, 10.2, 10.6, 10.7, 10.6, 10.6, 10.7, 10.7, 11.1, 11.1, 11.0, 11.0,
            ])),
            Arc::new(Float64Array::from(vec![
                80.0, 75.0, 10.0, 20.0, 90.0, 80.0, 100.0, 100.0, 40.0, 30.0, 50.0, 50.0,
            ])),
        ],
    )
    .unwrap();

    let bar_src = TableSource::new(bars.clone())
        .with_frequency("5m")
        .with_timestamp_col("bar_time")
        .with_session_clock(SessionClock::CnEquity);

    let mut rollup = IntradayRollupJoin::new(bar_src.clone());
    rollup.bar_derived = vec![
        ("prev_close".into(), "lag_g(close, 1)".into()),
        ("cum_vol".into(), "group_cumsum(volume)".into()),
        ("cum_max_px".into(), "group_cummax(close)".into()),
        (
            "top_vol_mask".into(),
            "vol_topq_mask(close, volume, 0.5, 1)".into(),
        ),
        (
            "slot_vol_mean_prev".into(),
            "intraday_same_slot_agg(volume, bar_time, 2, \"mean\", 1, 1)".into(),
        ),
        ("ofi".into(), "lob_ofi(bp, bv, ap, av)".into()),
    ];
    rollup.aggs = vec![
        (
            "am_vol".into(),
            "sum(where(le(bar_time, \"11:30:00\"), volume, 0.0))".into(),
        ),
        ("ofi_sum".into(), "sum(ofi)".into()),
        ("ofi_max".into(), "max(ofi)".into()),
        ("lag_sum".into(), "sum(prev_close)".into()),
        ("cum_vol_last".into(), "last(cum_vol)".into()),
        ("cum_max_last".into(), "last(cum_max_px)".into()),
        (
            "top_vol_sum".into(),
            "sum(mul(top_vol_mask, volume))".into(),
        ),
        ("slot_prev_first".into(), "first(slot_vol_mean_prev)".into()),
        ("px_q50".into(), "quantile(close, 0.5)".into()),
        ("bar_cnt".into(), "count()".into()),
        ("px_vol_corr".into(), "corr(close, volume)".into()),
    ];

    let mut spec = DataSpec::new(TableSource::new(primary.clone()));
    spec.joins.push(JoinSpec::IntradayRollup(rollup));

    let full = assemble_no_foreign(&spec, Some(d(2024, 1, 4)), None).unwrap();
    // Exact AM volumes: [40.0, 30.0, 20.0]
    assert_exact_f64_opt_slice(
        &f64_vec(&full.table, "am_vol"),
        &[Some(40.0), Some(30.0), Some(20.0)],
    );
    // Exact OFI day 1: [0.0, 55.0, 0.0 (lunch reset), 1.0] -> sum=56.0, max=55.0
    assert_close(f64_vec(&full.table, "ofi_sum")[0], 56.0, 1e-12);
    assert_close(f64_vec(&full.table, "ofi_max")[0], 55.0, 1e-12);
    // lag_g(close, 1) day 1 = [NaN, 10.0, 10.2, 10.1] -> sum = 30.3
    assert_close(f64_vec(&full.table, "lag_sum")[0], 30.3, 1e-12);
    // cumsum last = 100.0, cummax last = 10.4
    assert_close(f64_vec(&full.table, "cum_vol_last")[0], 100.0, 1e-12);
    assert_close(f64_vec(&full.table, "cum_max_last")[0], 10.4, 1e-12);
    // vol_topq_mask day 1: closes sorted desc = [10.4(v=50), 10.2(v=25), 10.1(v=10), 10.0(v=15)]
    // total_w=100, thr=0.5 -> only 10.4 (cum_prev=0 < 50) gets 1.0; next has cum_prev=50 -> 0.0!
    assert_close(f64_vec(&full.table, "top_vol_sum")[0], 50.0, 1e-12);
    // intraday_same_slot_agg(exclude_current=1) at 09:35:00:
    // day 1: None; day 2: mean([15.0]) = 15.0; day 3: mean([15.0, 10.0]) = 12.5
    assert_eq!(f64_vec(&full.table, "slot_prev_first")[0], None);
    assert_close(f64_vec(&full.table, "slot_prev_first")[1], 15.0, 1e-12);
    assert_close(f64_vec(&full.table, "slot_prev_first")[2], 12.5, 1e-12);
    assert_exact_f64_opt_slice(
        &f64_vec(&full.table, "bar_cnt"),
        &[Some(4.0), Some(4.0), Some(4.0)],
    );

    // Truncation invariance at cutoff = 2024-01-03 (tol = 0.0)
    let trunc = assemble_no_foreign(&spec, Some(d(2024, 1, 3)), None).unwrap();
    for col in [
        "am_vol",
        "ofi_sum",
        "lag_sum",
        "cum_vol_last",
        "top_vol_sum",
        "slot_prev_first",
        "px_q50",
        "px_vol_corr",
    ] {
        assert_exact_f64_opt_slice(&f64_vec(&trunc.table, col), &f64_vec(&full.table, col)[..2]);
    }

    // Negative lag_g(close, -1) MUST be rejected
    let mut bad_lag = IntradayRollupJoin::new(bar_src.clone());
    bad_lag.bar_derived = vec![("bad".into(), "lag_g(close, -1)".into())];
    bad_lag.aggs = vec![("s".into(), "sum(bad)".into())];
    let mut bad_spec = DataSpec::new(TableSource::new(primary.clone()));
    bad_spec.joins.push(JoinSpec::IntradayRollup(bad_lag));
    assert!(assemble_no_foreign(&bad_spec, None, None).is_err());

    // bar_cutoff_time="11:30:00" excludes PM bars and forbids referencing daily_close_1500
    let mut midday = IntradayRollupJoin::new(bar_src.clone());
    midday.bar_cutoff_time = Some("11:30:00".into());
    midday.aggs = vec![("tot_vol".into(), "sum(volume)".into())];
    let mut midday_spec = DataSpec::new(TableSource::new(primary.clone()));
    midday_spec.joins.push(JoinSpec::IntradayRollup(midday));
    let midday_out = assemble_no_foreign(&midday_spec, Some(d(2024, 1, 4)), None).unwrap();
    assert_exact_f64_opt_slice(
        &f64_vec(&midday_out.table, "tot_vol"),
        &[Some(40.0), Some(30.0), Some(20.0)],
    );

    let mut leaky = IntradayRollupJoin::new(bar_src);
    leaky.bar_cutoff_time = Some("11:30:00".into());
    leaky.aggs = vec![("leak".into(), "sum(daily_close_1500)".into())];
    let mut leaky_spec = DataSpec::new(TableSource::new(primary.clone()));
    leaky_spec.joins.push(JoinSpec::IntradayRollup(leaky));
    assert!(assemble_no_foreign(&leaky_spec, Some(d(2024, 1, 4)), None).is_err());

    // Native Arrow Time32SecondArray preservation (09:35:00 = 34500s, 13:05:00 = 47100s)
    let arrow_time_bars = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("bar_time", DataType::Time32(TimeUnit::Second), false),
            Field::new("volume", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000001.SZ", "000001.SZ"])),
            Arc::new(StringArray::from(vec!["20240102", "20240102"])),
            Arc::new(Time32SecondArray::from(vec![34_500, 47_100])),
            Arc::new(Float64Array::from(vec![40.0, 60.0])),
        ],
    )
    .unwrap();
    let mut arrow_rollup = IntradayRollupJoin::new(
        TableSource::new(arrow_time_bars)
            .with_timestamp_col("bar_time")
            .with_session_clock(SessionClock::CnEquity),
    );
    arrow_rollup.aggs = vec![(
        "am_vol".into(),
        "sum(where(le(bar_time, \"11:30:00\"), volume, 0.0))".into(),
    )];
    let mut arrow_spec = DataSpec::new(TableSource::new(primary));
    arrow_spec
        .joins
        .push(JoinSpec::IntradayRollup(arrow_rollup));
    let arrow_out = assemble_no_foreign(&arrow_spec, Some(d(2024, 1, 2)), None).unwrap();
    assert_exact_f64_opt_slice(&f64_vec(&arrow_out.table, "am_vol"), &[Some(40.0)]);
}

// ---------------------------------------------------------------------------
// 3. AF-090: Cross-Midnight trading_day=YYYYMMDD Hive Pruning & CnFutures Clock
// ---------------------------------------------------------------------------

#[test]
fn test_af090_cross_midnight_trading_day_hive_and_cn_futures_pruning() {
    let dir = tempdir().unwrap();
    let hive_root = dir.path().join("futures_5m");

    // Partition trading_day=20240102: day bars on 2024-01-02 (volume = 100)
    let p1 = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("bar_ts", DataType::Timestamp(TimeUnit::Second, None), false),
            Field::new("volume", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["RB.SHF"])),
            // 2024-01-02 09:05:00 UTC
            Arc::new(TimestampSecondArray::from(vec![1_704_186_300_i64])),
            Arc::new(Float64Array::from(vec![100.0])),
        ],
    )
    .unwrap();
    write_batch_parquet(&hive_root.join("trading_day=20240102/part.parquet"), &p1);

    // Partition trading_day=20240103: contains 2024-01-02 21:05:00 night bar (vol=77) + 2024-01-03 09:05:00 (vol=23)
    let p2 = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("bar_ts", DataType::Timestamp(TimeUnit::Second, None), false),
            Field::new("volume", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["RB.SHF", "RB.SHF"])),
            // 2024-01-02 21:05:00 and 2024-01-03 09:05:00
            Arc::new(TimestampSecondArray::from(vec![
                1_704_229_500_i64,
                1_704_272_700_i64,
            ])),
            Arc::new(Float64Array::from(vec![77.0, 23.0])),
        ],
    )
    .unwrap();
    write_batch_parquet(&hive_root.join("trading_day=20240103/part.parquet"), &p2);

    let hive_src = TableSource::new(&hive_root)
        .with_frequency("5m")
        .with_timestamp_col("bar_ts")
        .with_session_clock(SessionClock::CnFutures);

    // Physical Hive pruning MUST skip trading_day=20240103 when cutoff=2024-01-02
    let resolved_cut =
        resolve_table_source_files(&hive_src, Some(d(2024, 1, 2)), None, None, None, false)
            .unwrap();
    assert_eq!(resolved_cut.files.len(), 1);
    assert!(
        resolved_cut.files[0]
            .to_string_lossy()
            .contains("trading_day=20240102")
    );

    let primary = make_primary_batch(&[
        ("RB.SHF", "20240102", 4000.0),
        ("RB.SHF", "20240103", 4020.0),
    ]);
    let cal = make_calendar_batch(&["20240102", "20240103", "20240104"]);

    let mut rollup = IntradayRollupJoin::new(hive_src);
    rollup.aggs = vec![
        ("day_vol".into(), "sum(volume)".into()),
        ("first_vol".into(), "first(volume)".into()),
    ];
    let mut spec = DataSpec::new(TableSource::new(primary.clone()));
    spec.calendar = Some(TableSource::new(cal.clone()));
    spec.joins.push(JoinSpec::IntradayRollup(rollup));

    let full = assemble_no_foreign(&spec, Some(d(2024, 1, 3)), None).unwrap();
    // Day 20240102 -> 100.0; Day 20240103 -> 77.0 (night 21:05 first!) + 23.0 = 100.0
    assert_exact_f64_opt_slice(
        &f64_vec(&full.table, "day_vol"),
        &[Some(100.0), Some(100.0)],
    );
    assert_exact_f64_opt_slice(
        &f64_vec(&full.table, "first_vol"),
        &[Some(100.0), Some(77.0)],
    );

    let trunc = assemble_no_foreign(&spec, Some(d(2024, 1, 2)), None).unwrap();
    assert_exact_f64_opt_slice(&f64_vec(&trunc.table, "day_vol"), &[Some(100.0)]);

    // Part B: Flat table without pre-assigned trading_day column using CnFutures rollover
    let flat_bars = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("bar_time", DataType::Utf8, false),
            Field::new("volume", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["RB.SHF", "RB.SHF", "RB.SHF"])),
            Arc::new(StringArray::from(vec!["20240102", "20240102", "20240103"])),
            Arc::new(StringArray::from(vec!["09:05:00", "21:05:00", "09:05:00"])),
            Arc::new(Float64Array::from(vec![100.0, 77.0, 23.0])),
        ],
    )
    .unwrap();
    let flat_src = TableSource::new(flat_bars)
        .with_timestamp_col("bar_time")
        .with_session_clock(SessionClock::CnFutures);
    let mut flat_rollup = IntradayRollupJoin::new(flat_src);
    flat_rollup.aggs = vec![
        ("day_vol".into(), "sum(volume)".into()),
        ("first_vol".into(), "first(volume)".into()),
    ];
    let mut flat_spec = DataSpec::new(TableSource::new(primary));
    flat_spec.calendar = Some(TableSource::new(cal));
    flat_spec.joins.push(JoinSpec::IntradayRollup(flat_rollup));

    // At cutoff=2024-01-02, the 2024-01-02 21:05:00 bar belongs to 2024-01-03 and MUST be excluded!
    let flat_cut = assemble_no_foreign(&flat_spec, Some(d(2024, 1, 2)), None).unwrap();
    assert_exact_f64_opt_slice(&f64_vec(&flat_cut.table, "day_vol"), &[Some(100.0)]);

    // At cutoff=2024-01-03, the 21:05:00 bar rolls to 2024-01-03 and precedes 09:05:00!
    let flat_full = assemble_no_foreign(&flat_spec, Some(d(2024, 1, 3)), None).unwrap();
    assert_exact_f64_opt_slice(
        &f64_vec(&flat_full.table, "day_vol"),
        &[Some(100.0), Some(100.0)],
    );
    assert_exact_f64_opt_slice(
        &f64_vec(&flat_full.table, "first_vol"),
        &[Some(100.0), Some(77.0)],
    );
}

// ---------------------------------------------------------------------------
// 4. AF-086: Causal FuturesRollJoin
// ---------------------------------------------------------------------------

#[test]
fn test_af086_futures_roll_join_causal_lag_and_roll_adj_ret() {
    let primary = make_primary_batch(&[
        ("RB", "20240102", 4000.0),
        ("RB", "20240103", 4040.0),
        ("RB", "20240104", 3978.39),
    ]);

    // RB2405 (near, delist 20240515) vs RB2410 (next, delist 20241015)
    // Day 0 (20240102): RB2405 oi=500, close=4000; RB2410 oi=200, close=3900
    // Day 1 (20240103): RB2405 oi=400, close=4040 (+1%); RB2410 oi=600, close=3939 (+1%) -> overtakes OI!
    // Day 2 (20240104): RB2405 oi=300, close=4050; RB2410 oi=700, close=3978.39 (+1%) -> causal switch!
    let fut_contracts = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("fut_code", DataType::Utf8, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("delist_date", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("oi", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["RB"; 6])),
            Arc::new(StringArray::from(vec![
                "RB2405.SHF",
                "RB2410.SHF",
                "RB2405.SHF",
                "RB2410.SHF",
                "RB2405.SHF",
                "RB2410.SHF",
            ])),
            Arc::new(StringArray::from(vec![
                "20240102", "20240102", "20240103", "20240103", "20240104", "20240104",
            ])),
            Arc::new(StringArray::from(vec![
                "20240515", "20241015", "20240515", "20241015", "20240515", "20241015",
            ])),
            Arc::new(Float64Array::from(vec![
                4000.0, 3900.0, 4040.0, 3939.0, 4050.0, 3978.39,
            ])),
            Arc::new(Float64Array::from(vec![
                500.0, 200.0, 400.0, 600.0, 300.0, 700.0,
            ])),
        ],
    )
    .unwrap();

    // Hard PIT validation: decision_lag_td == 0 MUST be rejected
    let mut zero_lag = FuturesRollJoin::new(TableSource::new(fut_contracts.clone()));
    zero_lag.decision_lag_td = 0;
    let mut bad_spec = DataSpec::new(TableSource::new(primary.clone()));
    bad_spec.joins.push(JoinSpec::FuturesRoll(zero_lag));
    assert!(assemble_no_foreign(&bad_spec, None, None).is_err());

    let mut roll = FuturesRollJoin::new(TableSource::new(fut_contracts));
    roll.fields = vec!["close".into(), "oi".into()];
    roll.slots = vec!["dominant".into(), "near".into(), "next".into()];

    let mut spec = DataSpec::new(TableSource::new(primary));
    spec.joins.push(JoinSpec::FuturesRoll(roll));

    let full = assemble_no_foreign(&spec, Some(d(2024, 1, 4)), None).unwrap();
    assert_eq!(
        str_vec(&full.table, "dominant_contract"),
        vec![
            Some("RB2405.SHF".into()),
            Some("RB2405.SHF".into()),
            Some("RB2410.SHF".into()),
        ]
    );
    assert_exact_f64_opt_slice(
        &f64_vec(&full.table, "is_roll_day"),
        &[Some(0.0), Some(0.0), Some(1.0)],
    );
    let rets = f64_vec(&full.table, "roll_adj_ret");
    assert_eq!(rets[0], None);
    assert_close(rets[1], 0.01, 1e-12);
    // Clean same-contract return on roll day (3978.39 / 3939.0 - 1.0 = 0.01, NO gap jump!)
    assert_close(rets[2], 0.01, 1e-12);
    assert_exact_f64_opt_slice(
        &f64_vec(&full.table, "dominant_close"),
        &[Some(4000.0), Some(4040.0), Some(3978.39)],
    );

    // Truncation invariance at cutoff = 2024-01-03 (tol = 0.0)
    let trunc = assemble_no_foreign(&spec, Some(d(2024, 1, 3)), None).unwrap();
    assert_eq!(
        str_vec(&trunc.table, "dominant_contract"),
        vec![Some("RB2405.SHF".into()), Some("RB2405.SHF".into())]
    );
    assert_exact_f64_opt_slice(
        &f64_vec(&trunc.table, "roll_adj_ret"),
        &f64_vec(&full.table, "roll_adj_ret")[..2],
    );
}

// ---------------------------------------------------------------------------
// 5. AF-087: Single-Date OptionSurfaceJoin
// ---------------------------------------------------------------------------

#[test]
fn test_af087_option_surface_join_iv_smile_multiplier_and_truncation() {
    let primary = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("rf", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["510050.SH", "510050.SH"])),
            Arc::new(StringArray::from(vec!["20240102", "20240103"])),
            Arc::new(Float64Array::from(vec![2.50, 2.55])),
            Arc::new(Float64Array::from(vec![0.02, 0.02])),
        ],
    )
    .unwrap();

    // Synthetic BS chain on two dates, each with 20d and 50d expiries (bracketing 30d)
    // Standard per_unit=10000 (high OI=1000) vs adjusted per_unit=10157 decoy (low OI=50, bogus IV=0.80)
    let mut unds = Vec::new();
    let mut codes = Vec::new();
    let mut dts = Vec::new();
    let mut exps = Vec::new();
    let mut cps = Vec::new();
    let mut strikes = Vec::new();
    let mut prices = Vec::new();
    let mut vols = Vec::new();
    let mut ois = Vec::new();
    let mut mults = Vec::new();

    for &(trade_dt, spot, exp20, exp50, sig20, sig50) in &[
        (
            "20240102", 2.50_f64, "20240122", "20240221", 0.20_f64, 0.30_f64,
        ),
        (
            "20240103", 2.55_f64, "20240123", "20240222", 0.22_f64, 0.32_f64,
        ),
    ] {
        let rf = 0.02;
        for &(exp_dt, dte, sig_atm) in &[(exp20, 20_i64, sig20), (exp50, 50_i64, sig50)] {
            let tau = dte as f64 / 365.0;
            // ATM Call & Put at K = spot
            for &(cp, k, sig, vol, oi, mult, suffix) in &[
                ("C", spot, sig_atm, 100.0, 1000.0, 10000.0, "CA"),
                ("P", spot, sig_atm, 120.0, 1500.0, 10000.0, "PA"),
                // OTM 25d-ish Call (K = 1.04*spot, lower IV = sig_atm - 0.02)
                (
                    "C",
                    spot * 1.04,
                    sig_atm - 0.02,
                    50.0,
                    800.0,
                    10000.0,
                    "C25",
                ),
                // OTM 25d-ish Put (K = 0.96*spot, higher IV = sig_atm + 0.03)
                (
                    "P",
                    spot * 0.96,
                    sig_atm + 0.03,
                    60.0,
                    900.0,
                    10000.0,
                    "P25",
                ),
                // Decoy adjusted multiplier 10157 series with bogus 80% vol and tiny OI=50
                ("C", spot, 0.80, 10.0, 50.0, 10157.0, "DEC"),
            ] {
                let px = if cp == "C" {
                    bs_call_scalar(spot, k, tau, sig, rf, 0.0)
                } else {
                    bs_put_scalar(spot, k, tau, sig, rf, 0.0)
                };
                unds.push("510050.SH");
                codes.push(format!("OPT_{trade_dt}_{dte}_{suffix}"));
                dts.push(trade_dt);
                exps.push(exp_dt);
                cps.push(cp);
                strikes.push(k);
                prices.push(px);
                vols.push(vol);
                ois.push(oi);
                mults.push(mult);
            }
        }
    }

    let opt_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("underlying", DataType::Utf8, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("maturity_date", DataType::Utf8, false),
            Field::new("call_put", DataType::Utf8, false),
            Field::new("exercise_price", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
            Field::new("vol", DataType::Float64, false),
            Field::new("oi", DataType::Float64, false),
            Field::new("per_unit", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(unds)),
            Arc::new(StringArray::from(codes)),
            Arc::new(StringArray::from(dts)),
            Arc::new(StringArray::from(exps)),
            Arc::new(StringArray::from(cps)),
            Arc::new(Float64Array::from(strikes)),
            Arc::new(Float64Array::from(prices)),
            Arc::new(Float64Array::from(vols)),
            Arc::new(Float64Array::from(ois)),
            Arc::new(Float64Array::from(mults)),
        ],
    )
    .unwrap();

    // Validation guard: target_tenors_days <= 0 must be rejected
    let mut bad_opt = OptionSurfaceJoin::new(TableSource::new(opt_batch.clone()));
    bad_opt.target_tenors_days = vec![0];
    let mut bad_spec = DataSpec::new(TableSource::new(primary.clone()));
    bad_spec.joins.push(JoinSpec::OptionSurface(bad_opt));
    assert!(assemble_no_foreign(&bad_spec, None, None).is_err());

    let mut opt_join = OptionSurfaceJoin::new(TableSource::new(opt_batch));
    opt_join.target_tenors_days = vec![30, 50];
    opt_join.multiplier_policy = "dominant_oi".into();

    let mut spec = DataSpec::new(TableSource::new(primary));
    spec.joins.push(JoinSpec::OptionSurface(opt_join));

    let full = assemble_no_foreign(&spec, Some(d(2024, 1, 3)), None).unwrap();

    // Exact 30d total-variance oracle on day 0:
    // t1 = 20/365, t2 = 50/365, t_target = 30/365 -> alpha = 10/30 = 1/3
    let t1 = 20.0 / 365.0;
    let t2 = 50.0 / 365.0;
    let t30 = 30.0 / 365.0;
    let w1 = 0.20_f64.powi(2) * t1;
    let w2 = 0.30_f64.powi(2) * t2;
    let expected_iv30 = ((w1 + (1.0 / 3.0) * (w2 - w1)) / t30).sqrt();
    assert_close(f64_vec(&full.table, "atm_iv_30d")[0], expected_iv30, 1e-6);
    assert_close(f64_vec(&full.table, "atm_iv")[0], expected_iv30, 1e-6);
    assert_close(f64_vec(&full.table, "atm_iv_50d")[0], 0.30, 1e-6);
    // term_slope = atm_iv_50d - atm_iv_30d
    assert_close(
        f64_vec(&full.table, "term_slope")[0],
        0.30 - expected_iv30,
        1e-6,
    );
    // rr25 = iv_c25 - iv_p25 = (atm - 0.02) - (atm + 0.03) = -0.05
    assert_close(f64_vec(&full.table, "rr25_30d")[0], -0.05, 1e-5);
    // bf25 = 0.5 * ((atm - 0.02) + (atm + 0.03)) - atm = +0.005
    assert_close(f64_vec(&full.table, "bf25_30d")[0], 0.005, 1e-5);
    // pc_vol_ratio (excluding decoy 10157!): put_vol = 2*(120+60)=360, call_vol = 2*(100+50)=300 -> 1.2
    assert_close(f64_vec(&full.table, "pc_vol_ratio")[0], 1.2, 1e-12);
    // pc_oi_ratio: put_oi = 2*(1500+900)=4800, call_oi = 2*(1000+800)=3600 -> 4/3
    assert_close(f64_vec(&full.table, "pc_oi_ratio")[0], 4.0 / 3.0, 1e-12);

    // Truncation invariance at cutoff = 2024-01-02 (tol = 0.0)
    let trunc = assemble_no_foreign(&spec, Some(d(2024, 1, 2)), None).unwrap();
    for col in [
        "atm_iv_30d",
        "atm_iv_50d",
        "rr25_30d",
        "bf25_30d",
        "term_slope",
        "pc_vol_ratio",
        "pc_oi_ratio",
    ] {
        assert_exact_f64_opt_slice(&f64_vec(&trunc.table, col), &f64_vec(&full.table, col)[..1]);
    }
}

// ---------------------------------------------------------------------------
// 6. AF-088 & AF-089: Cross-Asset DataEnv Vocabulary, Tushare Manifest & PIT Contracts
// ---------------------------------------------------------------------------

#[test]
fn test_af088_af089_cross_asset_dataenv_tushare_tables_and_pit_contracts() {
    // Frequency::H8 round-trip
    assert_eq!(catalog_frequency_label(Frequency::H8), "8h");
    assert_eq!(frequency_from_catalog_label("8h"), Some(Frequency::H8));

    // TushareProduct::Futures / Option / Macro metadata & has_adj_table() == false
    assert!(!TushareProduct::Futures.has_adj_table());
    assert!(!TushareProduct::Option.has_adj_table());
    assert!(!TushareProduct::Macro.has_adj_table());
    assert_eq!(TushareProduct::Futures.daily_table(), "fut_daily");
    assert_eq!(TushareProduct::Option.daily_table(), "opt_daily");
    assert_eq!(TushareProduct::Macro.daily_table(), "shibor");

    // DataEnv from_config accepts futures/option/macro products and 1h/8h routes
    // (AF-088 Tushare fetch manifest checks moved to `alfars-cli::ingest::tushare::table`).
    let dir = tempdir().unwrap();
    let ts_root = dir.path().join("tushare");
    let hive = ts_root.join("hive");
    let pq_1h = dir.path().join("bars_1h");
    let pq_8h = dir.path().join("bars_8h");
    std::fs::create_dir_all(&hive).unwrap();
    std::fs::create_dir_all(&pq_1h).unwrap();
    std::fs::create_dir_all(&pq_8h).unwrap();

    let state_json = r#"{
        "tables": {
            "trade_cal": { "last_observed_at": "20240402T000000000000000Z" },
            "fut_daily": { "last_observed_at": "20240402T000000000000000Z" },
            "opt_daily": { "last_observed_at": "20240402T000000000000000Z" },
            "shibor": { "last_observed_at": "20240402T000000000000000Z" }
        }
    }"#;
    std::fs::write(ts_root.join("_fetch_state.json"), state_json).unwrap();
    write_batch_parquet(
        &hive.join("trade_cal").join("trade_cal.parquet"),
        &make_calendar_batch(&["20240401"]),
    );
    let dummy_daily = make_primary_batch(&[("RB.SHF", "20240401", 4000.0)]);
    write_batch_parquet(
        &hive
            .join("fut_daily")
            .join("trade_date=20240401")
            .join("20240401.parquet"),
        &dummy_daily,
    );
    write_batch_parquet(
        &hive
            .join("opt_daily")
            .join("trade_date=20240401")
            .join("20240401.parquet"),
        &dummy_daily,
    );
    write_batch_parquet(&hive.join("shibor").join("shibor.parquet"), &dummy_daily);
    let dummy_intraday = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("symbol", DataType::Utf8, false),
            Field::new("trade_date", DataType::Int64, false),
            Field::new("bar_time", DataType::Int64, false),
            Field::new("open", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
            Field::new("volume", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["RB.SHF"])),
            Arc::new(Int64Array::from(vec![20240401])),
            Arc::new(Int64Array::from(vec![100000])),
            Arc::new(Float64Array::from(vec![3990.0])),
            Arc::new(Float64Array::from(vec![4000.0])),
            Arc::new(Float64Array::from(vec![100.0])),
        ],
    )
    .unwrap();
    write_batch_parquet(&pq_1h.join("20240401.parquet"), &dummy_intraday);
    write_batch_parquet(&pq_8h.join("20240401.parquet"), &dummy_intraday);

    let toml_cfg = format!(
        r#"version = 1

[env]
scope = "research"

[instrument]
[[instrument.symbols]]
symbol = "RB.SHF"
asset_class = "future"

[[instrument.symbols]]
symbol = "510050.SH"
asset_class = "fund"

[data]
[data.routes]
"1h" = "crypto_1h"
"8h" = "funding_8h"

[[data.sources]]
name = "ts_fut"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{}", product = "futures" }}

[[data.sources]]
name = "ts_opt"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{}", product = "option" }}

[[data.sources]]
name = "ts_macro"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{}", product = "macro" }}

[[data.sources]]
name = "pq_1h"
kind = "parquet"
transport = "FileScan"
params = {{ root = "{}" }}

[data.sources.rename]
symbol = "symbol"
trade_date = "trade_date"
bar_time = "bar_time"
open = "open"
close = "close"
volume = "volume"

[[data.sources]]
name = "pq_8h"
kind = "parquet"
transport = "FileScan"
params = {{ root = "{}" }}

[data.sources.rename]
symbol = "symbol"
trade_date = "trade_date"
bar_time = "bar_time"
open = "open"
close = "close"
volume = "volume"

[[data.datasets]]
name = "crypto_1h"
source = "pq_1h"
frequency = "1h"

[[data.datasets]]
name = "funding_8h"
source = "pq_8h"
frequency = "8h"
"#,
        ts_root.display(),
        ts_root.display(),
        ts_root.display(),
        pq_1h.display(),
        pq_8h.display(),
    );
    let cfg_path = dir.path().join("env.toml");
    std::fs::write(&cfg_path, toml_cfg).unwrap();
    let env = from_config(&cfg_path).expect("cross-asset v0.10.0 DataEnv config should assemble");
    assert_eq!(
        env.tushare_products.get("ts_fut"),
        Some(&TushareProduct::Futures)
    );
    assert_eq!(
        env.tushare_products.get("ts_opt"),
        Some(&TushareProduct::Option)
    );
    assert_eq!(
        env.tushare_products.get("ts_macro"),
        Some(&TushareProduct::Macro)
    );

    // AF-089 schema contract validators
    let opt_cols: Vec<String> = OPT_CONTRACT_ADJ_REQUIRED_COLS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    assert!(validate_opt_contract_adj_columns(&opt_cols).is_ok());
    assert!(validate_opt_contract_adj_columns(&opt_cols[..3]).is_err());

    let nav_cols: Vec<String> = FUND_NAV_T1_REQUIRED_COLS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    assert!(validate_fund_nav_t1_columns(&nav_cols).is_ok());
    assert!(validate_fund_nav_t1_columns(&nav_cols[..2]).is_err());

    // AF-089 opt_contract_adj_asof_join: 10005776.SH pre-ex-div 10000 -> post-ex-div 10157 (tol=0.0)
    let opt_primary = make_primary_batch(&[
        ("10005776.SH", "20240617", 0.12),
        ("10005776.SH", "20240618", 0.11),
        ("10005776.SH", "20240619", 0.10),
    ]);
    let opt_adj = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("eff_date", DataType::Utf8, false),
            Field::new("vintage_date", DataType::Utf8, false),
            Field::new("exercise_price", DataType::Float64, false),
            Field::new("per_unit", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["10005776.SH", "10005776.SH"])),
            Arc::new(StringArray::from(vec!["20240101", "20240618"])),
            Arc::new(StringArray::from(vec!["20240101", "20240618"])),
            Arc::new(Float64Array::from(vec![2.80, 2.7567])),
            Arc::new(Float64Array::from(vec![10000.0, 10157.0])),
        ],
    )
    .unwrap();
    let mut opt_spec = DataSpec::new(TableSource::new(opt_primary));
    opt_spec
        .joins
        .push(JoinSpec::Asof(opt_contract_adj_asof_join(
            TableSource::new(opt_adj),
        )));
    let opt_full = assemble_no_foreign(&opt_spec, Some(d(2024, 6, 19)), None).unwrap();
    assert_exact_f64_opt_slice(
        &f64_vec(&opt_full.table, "per_unit"),
        &[Some(10000.0), Some(10157.0), Some(10157.0)],
    );
    let opt_trunc = assemble_no_foreign(&opt_spec, Some(d(2024, 6, 17)), None).unwrap();
    assert_exact_f64_opt_slice(&f64_vec(&opt_trunc.table, "per_unit"), &[Some(10000.0)]);

    // AF-089 fund_nav_t1_asof_join: strict T+1 (ann_date < trade_date), tol=0.0
    let fund_primary = make_primary_batch(&[
        ("110011.OF", "20240102", 1.0),
        ("110011.OF", "20240103", 1.0),
        ("110011.OF", "20240104", 1.0),
    ]);
    let fund_nav = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("nav_date", DataType::Utf8, false),
            Field::new("ann_date", DataType::Utf8, false),
            Field::new("unit_nav", DataType::Float64, false),
            Field::new("accum_nav", DataType::Float64, false),
            Field::new("adj_nav", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["110011.OF", "110011.OF"])),
            Arc::new(StringArray::from(vec!["20240102", "20240103"])),
            Arc::new(StringArray::from(vec!["20240102", "20240103"])),
            Arc::new(Float64Array::from(vec![1.50, 1.55])),
            Arc::new(Float64Array::from(vec![2.50, 2.55])),
            Arc::new(Float64Array::from(vec![3.50, 3.55])),
        ],
    )
    .unwrap();
    let mut fund_spec = DataSpec::new(TableSource::new(fund_primary));
    fund_spec
        .joins
        .push(JoinSpec::Asof(fund_nav_t1_asof_join(TableSource::new(
            fund_nav,
        ))));
    let fund_full = assemble_no_foreign(&fund_spec, Some(d(2024, 1, 4)), None).unwrap();
    assert_exact_f64_opt_slice(
        &f64_vec(&fund_full.table, "unit_nav"),
        &[None, Some(1.50), Some(1.55)],
    );
    let fund_trunc = assemble_no_foreign(&fund_spec, Some(d(2024, 1, 3)), None).unwrap();
    assert_exact_f64_opt_slice(&f64_vec(&fund_trunc.table, "unit_nav"), &[None, Some(1.50)]);
    assert_eq!(
        fund_nav_t1_asof_join(TableSource::new(make_primary_batch(&[]))).order_by,
        vec!["nav_date".to_string()]
    );
}

// ---------------------------------------------------------------------------
// 7. v0.10.0 Adversarial Review Regression Tests (BLOCKER #1 .. MINOR #10)
// ---------------------------------------------------------------------------

#[test]
fn test_v010_review_blocker1_bar_cutoff_missing_time_col_and_null_or_bad_ts_dropped() {
    let primary = make_primary_batch(&[("000001.SZ", "20240102", 10.0)]);

    // 1a. Missing timestamp/time column with bar_cutoff_time MUST fail closed.
    let bars_no_time = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("volume", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000001.SZ"])),
            Arc::new(StringArray::from(vec!["20240102"])),
            Arc::new(Float64Array::from(vec![100.0])),
        ],
    )
    .unwrap();
    let mut j_missing = IntradayRollupJoin::new(TableSource::new(bars_no_time));
    j_missing.bar_cutoff_time = Some("11:30:00".into());
    j_missing.aggs = vec![("vol_am".into(), "sum(volume)".into())];
    let mut spec_missing = DataSpec::new(TableSource::new(primary.clone()));
    spec_missing.joins.push(JoinSpec::IntradayRollup(j_missing));
    let err = assemble_no_foreign(&spec_missing, Some(d(2024, 1, 2)), None).unwrap_err();
    assert!(
        err.to_string().contains("bar_cutoff_time"),
        "expected fail-closed error when time col missing, got: {err}"
    );

    // 1b. Rows with null or unparseable bar_time MUST be dropped when bar_cutoff_time is set
    // (never silently coerced to 00:00:00 and kept).
    let bars_mixed_ts = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("bar_time", DataType::Utf8, true),
            Field::new("volume", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000001.SZ"; 4])),
            Arc::new(StringArray::from(vec!["20240102"; 4])),
            Arc::new(StringArray::from(vec![
                Some("09:35:00"),
                None,
                Some("not-a-time"),
                Some("14:55:00"),
            ])),
            Arc::new(Float64Array::from(vec![10.0, 200.0, 300.0, 400.0])),
        ],
    )
    .unwrap();
    let mut j_drop = IntradayRollupJoin::new(TableSource::new(bars_mixed_ts));
    j_drop.bar_cutoff_time = Some("11:30:00".into());
    j_drop.aggs = vec![
        ("vol_am".into(), "sum(volume)".into()),
        ("cnt_am".into(), "count(volume)".into()),
    ];
    let mut spec_drop = DataSpec::new(TableSource::new(primary));
    spec_drop.joins.push(JoinSpec::IntradayRollup(j_drop));
    let out = assemble_no_foreign(&spec_drop, Some(d(2024, 1, 2)), None).unwrap();
    assert_exact_f64_opt_slice(&f64_vec(&out.table, "vol_am"), &[Some(10.0)]);
    assert_exact_f64_opt_slice(&f64_vec(&out.table, "cnt_am"), &[Some(1.0)]);
}

#[test]
fn test_v010_review_major2_bar_cutoff_early_hive_prune_no_false_midday_lookahead() {
    let dir = tempdir().unwrap();
    let bars_root = dir.path().join("bars_hive");
    let bars_later = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("bar_time", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("volume", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000001.SZ"])),
            Arc::new(StringArray::from(vec!["20240110"])),
            Arc::new(StringArray::from(vec!["10:00:00"])),
            Arc::new(Float64Array::from(vec![11.0])),
            Arc::new(Float64Array::from(vec![50.0])),
        ],
    )
    .unwrap();
    write_batch_parquet(
        &bars_root.join("trade_date=20240110").join("part.parquet"),
        &bars_later,
    );

    // Primary table also has a `close` column; when early cutoff=2024-01-02 prunes all Hive
    // partitions, `src_filtered` is schema-less (`num_cols() == 0`). Referencing bar `close`
    // in `aggs` must NOT trigger a false "midday lookahead" error.
    let primary = make_primary_batch(&[("000001.SZ", "20240102", 10.0)]);
    let mut j = IntradayRollupJoin::new(TableSource::new(bars_root));
    j.bar_cutoff_time = Some("11:30:00".into());
    j.aggs = vec![
        ("am_last_close".into(), "last(close)".into()),
        ("am_cnt".into(), "count(close)".into()),
    ];
    let mut spec = DataSpec::new(TableSource::new(primary));
    spec.joins.push(JoinSpec::IntradayRollup(j));
    let out = assemble_no_foreign(&spec, Some(d(2024, 1, 2)), None).unwrap();
    assert_exact_f64_opt_slice(&f64_vec(&out.table, "am_last_close"), &[None]);
    assert_exact_f64_opt_slice(&f64_vec(&out.table, "am_cnt"), &[Some(0.0)]);
}

#[test]
fn test_v010_review_major3_cn_futures_friday_night_and_saturday_post_midnight_rollover() {
    // 2024-01-05 is Friday, 2024-01-06 is Saturday (non-trading), 2024-01-08 is Monday.
    let cal = make_calendar_batch(&["20240105", "20240108"]);
    let primary = make_primary_batch(&[
        ("RB.SHF", "20240105", 4000.0),
        ("RB.SHF", "20240108", 4050.0),
    ]);
    let bars = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("bar_time", DataType::Utf8, false),
            Field::new("volume", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["RB.SHF"; 4])),
            Arc::new(StringArray::from(vec![
                "20240105", // Friday daytime -> Friday
                "20240105", // Friday 21:05 -> Monday
                "20240106", // Saturday 01:05 (post-midnight night session) -> Monday
                "20240108", // Monday 09:05 -> Monday
            ])),
            Arc::new(StringArray::from(vec![
                "10:00:00", "21:05:00", "01:05:00", "09:05:00",
            ])),
            Arc::new(Float64Array::from(vec![10.0, 20.0, 30.0, 40.0])),
        ],
    )
    .unwrap();

    let mut j = IntradayRollupJoin::new(TableSource::new(bars));
    j.session_clock = Some(SessionClock::CnFutures);
    j.aggs = vec![
        ("vol_sum".into(), "sum(volume)".into()),
        ("bar_cnt".into(), "count(volume)".into()),
    ];
    let mut spec = DataSpec::new(TableSource::new(primary));
    spec.calendar = Some(TableSource::new(cal));
    spec.joins.push(JoinSpec::IntradayRollup(j));

    // At cutoff = Monday 2024-01-08: Friday gets 10.0 (1 bar), Monday gets 20+30+40=90.0 (3 bars).
    let full = assemble_no_foreign(&spec, Some(d(2024, 1, 8)), None).unwrap();
    assert_exact_f64_opt_slice(&f64_vec(&full.table, "vol_sum"), &[Some(10.0), Some(90.0)]);
    assert_exact_f64_opt_slice(&f64_vec(&full.table, "bar_cnt"), &[Some(1.0), Some(3.0)]);

    // At cutoff = Saturday 2024-01-06: both Friday 21:05 AND Saturday 01:05 belong to Monday
    // and are physically excluded; Friday row matches prefix bit-for-bit.
    let sat_cut = assemble_no_foreign(&spec, Some(d(2024, 1, 6)), None).unwrap();
    assert_exact_f64_opt_slice(&f64_vec(&sat_cut.table, "vol_sum"), &[Some(10.0)]);
    assert_exact_f64_opt_slice(&f64_vec(&sat_cut.table, "bar_cnt"), &[Some(1.0)]);
}

#[test]
fn test_v010_review_major4_negative_iso_tz_offset_and_strict_hhmmss() {
    let primary = make_primary_batch(&[("AAPL", "20240102", 185.0)]);
    let bars = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("bar_time", DataType::Utf8, false),
            Field::new("volume", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["AAPL"; 3])),
            Arc::new(StringArray::from(vec!["20240102"; 3])),
            Arc::new(StringArray::from(vec![
                "2024-01-02T10:30:00-05:00",
                "2024-01-02T14:55:00-05:00",
                "2024-01-02T15:30:00-05:00",
            ])),
            Arc::new(Float64Array::from(vec![100.0, 200.0, 500.0])),
        ],
    )
    .unwrap();
    let mut j = IntradayRollupJoin::new(TableSource::new(bars));
    j.bar_cutoff_time = Some("14:55:00".into());
    j.aggs = vec![
        ("vol_cut".into(), "sum(volume)".into()),
        ("cnt_cut".into(), "count(volume)".into()),
    ];
    let mut spec = DataSpec::new(TableSource::new(primary));
    spec.joins.push(JoinSpec::IntradayRollup(j));
    let out = assemble_no_foreign(&spec, Some(d(2024, 1, 2)), None).unwrap();
    // 10:30 and 14:55 are kept; 15:30 is pruned.
    assert_exact_f64_opt_slice(&f64_vec(&out.table, "vol_cut"), &[Some(300.0)]);
    assert_exact_f64_opt_slice(&f64_vec(&out.table, "cnt_cut"), &[Some(2.0)]);
}

#[test]
fn test_v010_review_major5_lag_g_huge_k_returns_clean_error_no_oom() {
    let primary = make_primary_batch(&[("000001.SZ", "20240102", 10.0)]);
    let bars = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("bar_time", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000001.SZ"; 2])),
            Arc::new(StringArray::from(vec!["20240102"; 2])),
            Arc::new(StringArray::from(vec!["09:35:00", "09:40:00"])),
            Arc::new(Float64Array::from(vec![10.0, 10.5])),
        ],
    )
    .unwrap();
    let mut j = IntradayRollupJoin::new(TableSource::new(bars));
    j.bar_derived = vec![(
        "bad_lag".into(),
        "lag_g(close, 10000000000000000000.0)".into(),
    )];
    j.aggs = vec![("x".into(), "last(bad_lag)".into())];
    let mut spec = DataSpec::new(TableSource::new(primary));
    spec.joins.push(JoinSpec::IntradayRollup(j));
    let err = assemble_no_foreign(&spec, Some(d(2024, 1, 2)), None).unwrap_err();
    assert!(
        err.to_string().contains("lag_g"),
        "expected clean lag_g range error, got: {err}"
    );
}

#[test]
fn test_v010_review_minor6_epoch_day_float_cal_trading_days_between() {
    use alfars_data::panel::dataspec::naive_date_to_epoch_days;

    let cur_dates = [
        d(2022, 1, 4),
        d(2022, 1, 5),
        d(2022, 1, 6),
        d(2022, 1, 7),
        d(2022, 1, 10),
        d(2022, 1, 11),
    ];
    let cur_epoch: Vec<f64> = cur_dates
        .iter()
        .map(|&dt| f64::from(naive_date_to_epoch_days(dt)))
        .collect();
    let mat_epoch_val = f64::from(naive_date_to_epoch_days(d(2022, 1, 13)));
    let primary = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("cur_epoch", DataType::Float64, false),
            Field::new("mat_epoch", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["A"; 6])),
            Arc::new(StringArray::from(vec![
                "20220104", "20220105", "20220106", "20220107", "20220110", "20220111",
            ])),
            Arc::new(Float64Array::from(vec![10.0; 6])),
            Arc::new(Float64Array::from(cur_epoch)),
            Arc::new(Float64Array::from(vec![mat_epoch_val; 6])),
        ],
    )
    .unwrap();
    let cal = make_calendar_batch(&[
        "20220104", "20220105", "20220106", "20220107", "20220110", "20220111", "20220112",
        "20220113", "20220114",
    ]);
    let mut spec = DataSpec::new(TableSource::new(primary));
    spec.calendar = Some(TableSource::new(cal));
    spec.derived = vec![
        (
            "td_epoch_cols".into(),
            "cal_trading_days_between(cur_epoch, mat_epoch)".into(),
        ),
        (
            "td_epoch_lit".into(),
            format!("cal_trading_days_between(cur_epoch, {mat_epoch_val})"),
        ),
    ];
    let out = assemble_no_foreign(&spec, Some(d(2022, 1, 11)), None).unwrap();
    let expected = vec![
        Some(7.0),
        Some(6.0),
        Some(5.0),
        Some(4.0),
        Some(3.0),
        Some(2.0),
    ];
    assert_exact_f64_opt_slice(&f64_vec(&out.table, "td_epoch_cols"), &expected);
    assert_exact_f64_opt_slice(&f64_vec(&out.table, "td_epoch_lit"), &expected);
}

#[test]
fn test_v010_review_minor8_minor9_futures_monotonic_halt_and_option_surface_dedup() {
    // MINOR #8: FuturesRollJoin preserves monotonic_forward when current dominant contract is
    // temporarily missing/halted on a day while unexpired.
    let fut_primary = make_primary_batch(&[
        ("IF", "20240102", 3500.0),
        ("IF", "20240103", 3510.0),
        ("IF", "20240104", 3520.0),
        ("IF", "20240105", 3530.0),
    ]);
    let fut_quotes = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("product", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("expiry_date", DataType::Utf8, false),
            Field::new("oi", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["IF"; 10])),
            Arc::new(StringArray::from(vec![
                "20240102", "20240102", "20240102", // day 0: all 3 listed
                "20240103", "20240103",
                "20240103", // day 1: IF2406 becomes dom (lag day 0 OI=500)
                "20240104",
                "20240104", // day 2: IF2406 missing/halted; IF2403 has huge lag OI but MUST NOT roll backward!
                "20240105", "20240105", // day 3: IF2409 stays forward
            ])),
            Arc::new(StringArray::from(vec![
                "IF2403", "IF2406", "IF2409", // day 0
                "IF2403", "IF2406", "IF2409", // day 1
                "IF2403", "IF2409", // day 2 (IF2406 missing)
                "IF2403", "IF2409", // day 3
            ])),
            Arc::new(StringArray::from(vec![
                "20240315", "20240621", "20240920", // day 0
                "20240315", "20240621", "20240920", // day 1
                "20240315", "20240920", // day 2
                "20240315", "20240920", // day 3
            ])),
            Arc::new(Float64Array::from(vec![
                100.0, 500.0, 200.0, // day 0 -> day 1 picks IF2406
                900.0, 500.0,
                200.0, // day 1 -> day 2 IF2406 missing; IF2403 blocked by monotonic_forward!
                900.0, 200.0, // day 2
                900.0, 200.0, // day 3
            ])),
            Arc::new(Float64Array::from(vec![3500.0; 10])),
        ],
    )
    .unwrap();
    let mut fr = FuturesRollJoin::new(TableSource::new(fut_quotes));
    fr.product_col = "product".into();
    fr.contract_col = "ts_code".into();
    fr.expiry_col = Some("expiry_date".into());
    fr.rank_by = "oi".into();
    fr.decision_lag_td = 1;
    fr.confirm_days = 1;
    fr.monotonic_forward = true;
    let mut fspec = DataSpec::new(TableSource::new(fut_primary));
    fspec.joins.push(JoinSpec::FuturesRoll(fr));
    let fout = assemble_no_foreign(&fspec, Some(d(2024, 1, 5)), None).unwrap();
    assert_eq!(
        str_vec(&fout.table, "dominant_contract"),
        vec![
            Some("IF2403".into()),
            Some("IF2406".into()),
            Some("IF2409".into()),
            Some("IF2409".into()),
        ]
    );

    // MINOR #9: OptionSurfaceJoin deduplicates duplicate (underlying, trade_date, contract_code)
    // rows (`keep last`) so volume/OI are never double-counted.
    let opt_primary = make_primary_batch(&[("510050.SH", "20240102", 2.5)]);
    let s = 2.5;
    let k = 2.5;
    let tau = 30.0 / 365.0;
    let c_px = bs_call_scalar(s, k, tau, 0.25, 0.02, 0.0);
    let p_px = bs_put_scalar(s, k, tau, 0.25, 0.02, 0.0);
    let opt_quotes = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("underlying", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("call_put", DataType::Utf8, false),
            Field::new("exercise_price", DataType::Float64, false),
            Field::new("maturity_date", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("vol", DataType::Float64, false),
            Field::new("oi", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["510050.SH"; 3])),
            Arc::new(StringArray::from(vec!["20240102"; 3])),
            Arc::new(StringArray::from(vec!["C1", "C1", "P1"])),
            Arc::new(StringArray::from(vec!["C", "C", "P"])),
            Arc::new(Float64Array::from(vec![k, k, k])),
            Arc::new(StringArray::from(vec!["20240201"; 3])),
            Arc::new(Float64Array::from(vec![c_px, c_px, p_px])),
            Arc::new(Float64Array::from(vec![999.0, 100.0, 50.0])),
            Arc::new(Float64Array::from(vec![888.0, 200.0, 100.0])),
        ],
    )
    .unwrap();
    let mut os = OptionSurfaceJoin::new(TableSource::new(opt_quotes));
    os.target_tenors_days = vec![30];
    let mut ospec = DataSpec::new(TableSource::new(opt_primary));
    ospec.joins.push(JoinSpec::OptionSurface(os));
    let oout = assemble_no_foreign(&ospec, Some(d(2024, 1, 2)), None).unwrap();
    // Deduplicated C1 keeps last (vol=100, oi=200), P1 (vol=50, oi=100) => ratios = 0.5 exactly!
    assert_close(f64_vec(&oout.table, "pc_vol_ratio")[0], 0.5, 1e-12);
    assert_close(f64_vec(&oout.table, "pc_oi_ratio")[0], 0.5, 1e-12);
}

// ---------------------------------------------------------------------------
// 8. AF-085: Numerical Stability & Edge Cases (`group_cumfrac_mask`, `std`, `cs_regresi`)
// ---------------------------------------------------------------------------

#[test]
fn test_af085_cumfrac_mask_thr_one_and_same_slot_std_cs_regresi_large_offset() {
    // Part A: Synthetic fixture for `group_cumfrac_mask` including `thr = 1.0` with a tiny
    // positive trailing weight (1e-13) and a zero-weight bar that must remain unselected.
    let primary_mask = make_primary_batch(&[("000001.SZ", "20240102", 10.0)]);
    let bars_mask = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("bar_time", DataType::Utf8, false),
            Field::new("score", DataType::Float64, false),
            Field::new("weight", DataType::Float64, false),
            Field::new("ones", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000001.SZ"; 4])),
            Arc::new(StringArray::from(vec!["20240102"; 4])),
            Arc::new(StringArray::from(vec![
                "09:35:00", "10:30:00", "13:30:00", "14:55:00",
            ])),
            Arc::new(Float64Array::from(vec![40.0, 10.0, 30.0, 20.0])),
            // Sorted desc by score: 40 (w=1.0), 30 (w=1.0), 20 (w=1e-13), 10 (w=0.0 excluded)
            Arc::new(Float64Array::from(vec![1.0, 0.0, 1.0, 1e-13])),
            Arc::new(Float64Array::from(vec![1.0, 1.0, 1.0, 1.0])),
        ],
    )
    .unwrap();

    let mut mask_rollup = IntradayRollupJoin::new(
        TableSource::new(bars_mask)
            .with_frequency("5m")
            .with_timestamp_col("bar_time")
            .with_session_clock(SessionClock::CnEquity),
    );
    mask_rollup.bar_derived = vec![
        (
            "m_all".into(),
            "group_cumfrac_mask(score, 1.0, weight, 1)".into(),
        ),
        (
            "m_none".into(),
            "group_cumfrac_mask(score, 0.0, weight, 1)".into(),
        ),
        (
            "m_top50_desc".into(),
            "group_cumfrac_mask(score, 0.5)".into(),
        ),
        (
            "m_top50_asc".into(),
            "group_cumfrac_mask(score, 0.5, ones, 0)".into(),
        ),
    ];
    mask_rollup.aggs = vec![
        ("all_cnt".into(), "sum(m_all)".into()),
        ("all_tail".into(), "last(m_all)".into()),
        ("none_cnt".into(), "sum(m_none)".into()),
        (
            "desc_score_sum".into(),
            "sum(mul(m_top50_desc, score))".into(),
        ),
        (
            "asc_score_sum".into(),
            "sum(mul(m_top50_asc, score))".into(),
        ),
    ];
    let mut mask_spec = DataSpec::new(TableSource::new(primary_mask));
    mask_spec.joins.push(JoinSpec::IntradayRollup(mask_rollup));
    let mask_out = assemble_no_foreign(&mask_spec, Some(d(2024, 1, 2)), None).unwrap();

    // All 3 positive-weight bars (including trailing 1e-13 at 14:55:00) must be selected;
    // the 0-weight bar at 10:30:00 must stay 0.0.
    assert_close(f64_vec(&mask_out.table, "all_cnt")[0], 3.0, 1e-12);
    assert_close(f64_vec(&mask_out.table, "all_tail")[0], 1.0, 1e-12);
    assert_close(f64_vec(&mask_out.table, "none_cnt")[0], 0.0, 1e-12);
    // Unweighted top 50% desc -> 40 + 30 = 70; asc -> 10 + 20 = 30.
    assert_close(f64_vec(&mask_out.table, "desc_score_sum")[0], 70.0, 1e-12);
    assert_close(f64_vec(&mask_out.table, "asc_score_sum")[0], 30.0, 1e-12);

    // Part B: Synthetic fixture for `intraday_same_slot_agg` with `std` and `cs_regresi`
    // under both unshifted `x` and large-offset `x_big = 1e8 + x` (catastrophic cancellation guard).
    let primary_agg = make_primary_batch(&[
        ("000001.SZ", "20240102", 10.0),
        ("000001.SZ", "20240103", 10.5),
        ("000001.SZ", "20240104", 11.0),
        ("000001.SZ", "20240105", 11.5),
    ]);
    let offset = 1e8_f64;
    let bars_agg = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("bar_time", DataType::Utf8, false),
            Field::new("val", DataType::Float64, false),
            Field::new("y", DataType::Float64, false),
            Field::new("x_base", DataType::Float64, false),
            Field::new("x_big", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000001.SZ"; 8])),
            Arc::new(StringArray::from(vec![
                "20240102", "20240102", "20240103", "20240103", "20240104", "20240104", "20240105",
                "20240105",
            ])),
            Arc::new(StringArray::from(vec![
                "09:35:00", "14:55:00", "09:35:00", "14:55:00", "09:35:00", "14:55:00", "09:35:00",
                "14:55:00",
            ])),
            // 09:35:00 val = [10, 12, 14, 20]; 14:55:00 val = [100, 100, 100, 100] (separate slot!)
            Arc::new(Float64Array::from(vec![
                10.0, 100.0, 12.0, 100.0, 14.0, 100.0, 20.0, 100.0,
            ])),
            // 09:35:00 y = [7.0, 9.5, 10.5, 14.0]
            Arc::new(Float64Array::from(vec![
                7.0, 0.0, 9.5, 0.0, 10.5, 0.0, 14.0, 0.0,
            ])),
            // 09:35:00 x_base = [1, 2, 3, 4]
            Arc::new(Float64Array::from(vec![
                1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0,
            ])),
            // 09:35:00 x_big = 1e8 + [1, 2, 3, 4]
            Arc::new(Float64Array::from(vec![
                offset + 1.0,
                offset + 1.0,
                offset + 2.0,
                offset + 1.0,
                offset + 3.0,
                offset + 1.0,
                offset + 4.0,
                offset + 1.0,
            ])),
        ],
    )
    .unwrap();

    let mut agg_rollup = IntradayRollupJoin::new(
        TableSource::new(bars_agg)
            .with_frequency("5m")
            .with_timestamp_col("bar_time")
            .with_session_clock(SessionClock::CnEquity),
    );
    agg_rollup.bar_derived = vec![
        (
            "slot_std_inc".into(),
            "intraday_same_slot_agg(val, bar_time, 3, \"std\", 2, 0)".into(),
        ),
        (
            "slot_std_ex".into(),
            "intraday_same_slot_agg(val, bar_time, 3, \"std\", 2, 1)".into(),
        ),
        (
            "reg_base_inc".into(),
            "intraday_same_slot_agg(y, bar_time, 4, \"cs_regresi\", 2, 0, x_base)".into(),
        ),
        (
            "reg_big_inc".into(),
            "intraday_same_slot_agg(y, bar_time, 4, \"cs_regresi\", 2, 0, x_big)".into(),
        ),
        (
            "reg_big_ex".into(),
            "intraday_same_slot_agg(y, bar_time, 4, \"cs_regresi\", 2, 1, x_big)".into(),
        ),
    ];
    agg_rollup.aggs = vec![
        ("std_inc".into(), "first(slot_std_inc)".into()),
        ("std_ex".into(), "first(slot_std_ex)".into()),
        ("reg_base".into(), "first(reg_base_inc)".into()),
        ("reg_big".into(), "first(reg_big_inc)".into()),
        ("reg_big_ex".into(), "first(reg_big_ex)".into()),
    ];

    let mut agg_spec = DataSpec::new(TableSource::new(primary_agg));
    agg_spec.joins.push(JoinSpec::IntradayRollup(agg_rollup));
    let full = assemble_no_foreign(&agg_spec, Some(d(2024, 1, 5)), None).unwrap();

    // Verify `std` (ddof=1) both inclusive and exclude_current=1:
    let std_inc = f64_vec(&full.table, "std_inc");
    assert_eq!(std_inc[0], None);
    assert_close(std_inc[1], 2.0_f64.sqrt(), 1e-12);
    assert_close(std_inc[2], 2.0, 1e-12);
    assert_close(std_inc[3], (52.0_f64 / 3.0).sqrt(), 1e-12);

    let std_ex = f64_vec(&full.table, "std_ex");
    assert_eq!(std_ex[0], None);
    assert_eq!(std_ex[1], None);
    assert_close(std_ex[2], 2.0_f64.sqrt(), 1e-12);
    assert_close(std_ex[3], 2.0, 1e-12);

    // Verify `cs_regresi` exact analytical OLS residuals for BOTH unshifted `x` and `1e8 + x`:
    let reg_base = f64_vec(&full.table, "reg_base");
    let reg_big = f64_vec(&full.table, "reg_big");
    assert_eq!(reg_base[0], None);
    assert_eq!(reg_big[0], None);
    for (idx, expected) in [(1usize, 0.0_f64), (2, -0.25), (3, 0.45)] {
        assert_close(reg_base[idx], expected, 1e-12);
        assert_close(reg_big[idx], expected, 1e-12);
        assert!(
            (reg_base[idx].unwrap() - reg_big[idx].unwrap()).abs() <= 1e-12,
            "large-offset cs_regresi drifted from unshifted at day {idx}: {:?} vs {:?}",
            reg_base[idx],
            reg_big[idx]
        );
    }

    let reg_big_ex = f64_vec(&full.table, "reg_big_ex");
    assert_eq!(reg_big_ex[0], None);
    assert_eq!(reg_big_ex[1], None);
    assert_close(reg_big_ex[2], -1.5, 1e-12);
    assert_close(reg_big_ex[3], 1.5, 1e-12);

    // Strict causal truncation invariance at cutoff = 2024-01-04 (tol = 0.0).
    let trunc = assemble_no_foreign(&agg_spec, Some(d(2024, 1, 4)), None).unwrap();
    for col in ["std_inc", "std_ex", "reg_base", "reg_big", "reg_big_ex"] {
        assert_exact_f64_opt_slice(&f64_vec(&trunc.table, col), &f64_vec(&full.table, col)[..3]);
    }
}
