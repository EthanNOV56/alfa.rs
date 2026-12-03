#![allow(clippy::unwrap_used, clippy::panic)]

//! Integration tests for v0.9.0 L1 DataSpec & DataEnv features:
//! - AF-075: `FundamentalAsofJoin` (restatement gating, YTD->SingleQ/TTM, quarter lags, tol=0.0 truncation invariance)
//! - AF-076: `EventStateJoin` (state machine + TTL/expiry + subkey sum/count), `EventAggJoin`
//!   (`dedup_by`, `revision_*`, dual-date `target_date` + `target_window_days`),
//!   `AsofJoin`/`DateAsofJoin` (`strict_after`, `date_offset_days`, `vintage_date`),
//!   `IntervalJoin` (`ann_date` gating), and `EventTriggerJoin` closed-mode guard
//! - AF-070 / AF-071 / AF-066: Stage-1 `DataSpec.derived` finmath ops & `cal_trading_days_between`
//! - AF-079 / AF-080: `TushareProduct::Cb` & `TushareProduct::Index`, `1m`/`5m` canonical catalog,
//!   Tushare CB + `moneyflow` table registry, and `derive_call_last_trading_date`
//!
//! All datasets in this suite are explicitly labeled synthetic mathematical/PIT verification
//! fixtures (never presented as real market validation).

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use chrono::NaiveDate;
use parquet::arrow::ArrowWriter;
use tempfile::tempdir;

use alfars_data::dataspec::{
    AsofJoin, ColumnData, DataSpec, DataTable, DateAsofJoin, DslEvalContext, EventAggJoin,
    EventStateJoinSpec, EventStateTransition, EventTriggerJoin, FundamentalAsofJoinSpec,
    FundamentalDedupMode, IntervalJoin, assemble_no_foreign, eval_dsl, naive_date_to_epoch_days,
};
use alfars_data::{
    DataSource, FieldDType, FieldName, Master, Pool, SchemaMapEntry, SourceId, SourceSchemaMap,
    SyncMode, derive_call_last_trading_date, from_config,
    tushare::{
        TushareHiveSource, TushareProduct,
        table::{AssetTarget, Group, lookup},
    },
};

fn d(y: i32, m: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(y, m, day).unwrap()
}

fn d32(y: i32, m: u32, day: u32) -> i32 {
    naive_date_to_epoch_days(d(y, m, day))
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
    (0..v.len())
        .map(|i| (m[i] != 0 && v[i].is_finite()).then_some(v[i]))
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

// ---------------------------------------------------------------------------
// 1. AF-075: FundamentalAsofJoin
// ---------------------------------------------------------------------------

#[test]
fn test_af075_fundamental_asof_join_ytd_ttm_lags_restatement_and_truncation_invariance() {
    // Synthetic financial fixture for two stocks:
    // - 000001.SZ: complete 5 quarters (2023Q1..2024Q1) + 2023Q4 restatement announced 20240520
    //   + 2024Q1 announced on Saturday 20240427 (mapped forward to Monday 20240429)
    // - 000002.SZ: skips 2023Q2 (has Q1 and Q3 only) -> Q3 single-Q & TTM must be NaN
    let cal = make_calendar_batch(&[
        "20230502", "20230825", "20231030", "20240320", "20240429", "20240510", "20240520",
        "20240603",
    ]);
    let primary = make_primary_batch(&[
        ("000001.SZ", "20230502", 10.0),
        ("000001.SZ", "20230825", 10.5),
        ("000001.SZ", "20231030", 11.0),
        ("000001.SZ", "20240320", 11.5),
        ("000001.SZ", "20240429", 12.0),
        ("000001.SZ", "20240510", 12.2),
        ("000001.SZ", "20240520", 12.5),
        ("000002.SZ", "20231030", 20.0),
    ]);

    let fund_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("ann_date", DataType::Utf8, true),
            Field::new("f_ann_date", DataType::Utf8, true),
            Field::new("update_flag", DataType::Utf8, true),
            Field::new("end_date", DataType::Utf8, false),
            Field::new("revenue", DataType::Float64, true),
            Field::new("total_assets", DataType::Float64, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "000001.SZ", // 2023Q1
                "000001.SZ", // 2023Q2
                "000001.SZ", // 2023Q3
                "000001.SZ", // non-standard period end -> must be dropped
                "000001.SZ", // 2023Q4 initial (update_flag=0, ann_date null -> f_ann_date=20240318)
                "000001.SZ", // 2024Q1 initial announced Saturday 20240427 -> next_open=20240429
                "000001.SZ", // 2023Q4 RESTATED on 20240520 (update_flag=1, max(20240318,20240520)=20240520)
                "000002.SZ", // 2023Q1
                "000002.SZ", // 2023Q3 (Q2 skipped!)
            ])),
            Arc::new(StringArray::from(vec![
                Some("20230428"),
                Some("20230824"),
                Some("20231028"),
                Some("20231115"),
                None,
                Some("20240427"),
                Some("20240318"),
                Some("20230428"),
                Some("20231028"),
            ])),
            Arc::new(StringArray::from(vec![
                Some("20230428"),
                Some("20230824"),
                Some("20231028"),
                Some("20231115"),
                Some("20240318"),
                Some("20240427"),
                Some("20240520"),
                Some("20230428"),
                Some("20231028"),
            ])),
            Arc::new(StringArray::from(vec![
                Some("0"),
                Some("0"),
                Some("0"),
                Some("0"),
                Some("0"),
                Some("0"),
                Some("1"),
                Some("0"),
                Some("0"),
            ])),
            Arc::new(StringArray::from(vec![
                "20230331", "20230630", "20230930", "20231031", "20231231", "20240331", "20231231",
                "20230331", "20230930",
            ])),
            Arc::new(Float64Array::from(vec![
                Some(100.0), // 2023Q1 ytd=100 -> q=100
                Some(250.0), // 2023Q2 ytd=250 -> q=150
                Some(450.0), // 2023Q3 ytd=450 -> q=200
                Some(999.0), // ignored non-quarter-end
                Some(700.0), // 2023Q4 ytd=700 -> q=250, ttm=700
                Some(120.0), // 2024Q1 ytd=120 -> q=120, ttm=150+200+250+120=720, lag4q=100
                Some(760.0), // 2023Q4 restated ytd=760 -> q=310, 2024Q1 ttm becomes 150+200+310+120=780
                Some(50.0),  // 000002.SZ Q1
                Some(180.0), // 000002.SZ Q3 (missing Q2 -> q=NaN, ttm=NaN)
            ])),
            Arc::new(Float64Array::from(vec![
                Some(1000.0),
                Some(1100.0),
                Some(1200.0),
                Some(9999.0),
                Some(1300.0),
                Some(1400.0),
                Some(1350.0),
                Some(500.0),
                Some(600.0),
            ])),
        ],
    )
    .unwrap();

    let build_spec = |mode: FundamentalDedupMode| {
        let mut fj = FundamentalAsofJoinSpec::new(fund_batch.clone());
        fj.dedup_mode = mode;
        fj.ytd_flow_fields = vec![("revenue".into(), "rev".into())];
        fj.stock_fields = vec![("total_assets".into(), "assets".into())];
        fj.quarter_lags =
            BTreeMap::from([("rev_q".into(), vec![1, 4]), ("assets".into(), vec![1])]);
        fj.expose_period_index = Some("q_idx".into());

        let mut spec = DataSpec::new(primary.clone());
        spec.calendar = Some(cal.clone().into());
        spec.joins.push(fj.into());
        spec
    };

    // --- Mode A: FirstFiling ---
    let full_ff = assemble_no_foreign(&build_spec(FundamentalDedupMode::FirstFiling), None, None)
        .unwrap()
        .table;
    let rev_q = f64_vec(&full_ff, "rev_q");
    let rev_ttm = f64_vec(&full_ff, "rev_ttm");
    let rev_q_lag1 = f64_vec(&full_ff, "rev_q_lag1q");
    let rev_q_lag4 = f64_vec(&full_ff, "rev_q_lag4q");
    let assets = f64_vec(&full_ff, "assets");
    let q_idx = f64_vec(&full_ff, "q_idx");

    // 000001.SZ rows (0..7)
    assert_close(rev_q[0], 100.0, 1e-12); // 20230502: 2023Q1
    assert!(rev_ttm[0].is_none());
    assert!(rev_q_lag1[0].is_none());
    assert_close(q_idx[0], 2023.0 * 4.0 + 1.0, 1e-12);

    assert_close(rev_q[1], 150.0, 1e-12); // 20230825: 2023Q2
    assert_close(rev_q_lag1[1], 100.0, 1e-12);

    assert_close(rev_q[2], 200.0, 1e-12); // 20231030: 2023Q3

    assert_close(rev_q[3], 250.0, 1e-12); // 20240320: 2023Q4
    assert_close(rev_ttm[3], 700.0, 1e-12);
    assert_close(assets[3], 1300.0, 1e-12);

    assert_close(rev_q[4], 120.0, 1e-12); // 20240429: 2024Q1 (mapped from Sat 20240427)
    assert_close(rev_ttm[4], 720.0, 1e-12);
    assert_close(rev_q_lag1[4], 250.0, 1e-12);
    assert_close(rev_q_lag4[4], 100.0, 1e-12);
    assert_close(q_idx[4], 2024.0 * 4.0 + 1.0, 1e-12);

    // On 20240520, FirstFiling ignores the restatement -> stays 720.0
    assert_close(rev_ttm[6], 720.0, 1e-12);

    // 000002.SZ row (7): skipped Q2 -> Q3 single-Q & TTM must be NaN, stock field still populated
    assert!(rev_q[7].is_none());
    assert!(rev_ttm[7].is_none());
    assert_close(assets[7], 600.0, 1e-12);

    // Truncation invariance tol=0.0 at cutoff=2024-05-10 for FirstFiling
    let cut_ff = assemble_no_foreign(
        &build_spec(FundamentalDedupMode::FirstFiling),
        Some(d(2024, 5, 10)),
        None,
    )
    .unwrap()
    .table;
    for col in [
        "rev_q",
        "rev_ttm",
        "rev_q_lag1q",
        "rev_q_lag4q",
        "assets",
        "q_idx",
    ] {
        let full_vals = f64_vec(&full_ff, col);
        let cut_vals = f64_vec(&cut_ff, col);
        // Compare rows 0..=5 (000001.SZ up to 20240510) + row 7 (000002.SZ on 20231030)
        let full_sub: Vec<Option<f64>> = [0, 1, 2, 3, 4, 5, 7]
            .iter()
            .map(|&i| full_vals[i])
            .collect();
        assert_exact_f64_opt_slice(&full_sub, &cut_vals);
    }

    // --- Mode B: LatestRestatement ---
    let full_lr = assemble_no_foreign(
        &build_spec(FundamentalDedupMode::LatestRestatement),
        None,
        None,
    )
    .unwrap()
    .table;
    let lr_ttm = f64_vec(&full_lr, "rev_ttm");
    let lr_lag1 = f64_vec(&full_lr, "rev_q_lag1q");
    // Before 20240520 restatement: ZERO leakage! Still sees initial 2023Q4 (250) & TTM (720)
    assert_close(lr_ttm[4], 720.0, 1e-12);
    assert_close(lr_ttm[5], 720.0, 1e-12);
    assert_close(lr_lag1[5], 250.0, 1e-12);
    // On 20240520 (restatement announcement date): picks up restated 2023Q4 (310) -> TTM=780
    assert_close(lr_ttm[6], 780.0, 1e-12);
    assert_close(lr_lag1[6], 310.0, 1e-12);

    // Truncation invariance tol=0.0 at cutoff=2024-05-10 for LatestRestatement
    let cut_lr = assemble_no_foreign(
        &build_spec(FundamentalDedupMode::LatestRestatement),
        Some(d(2024, 5, 10)),
        None,
    )
    .unwrap()
    .table;
    for col in [
        "rev_q",
        "rev_ttm",
        "rev_q_lag1q",
        "rev_q_lag4q",
        "assets",
        "q_idx",
    ] {
        let full_vals = f64_vec(&full_lr, col);
        let cut_vals = f64_vec(&cut_lr, col);
        let full_sub: Vec<Option<f64>> = [0, 1, 2, 3, 4, 5, 7]
            .iter()
            .map(|&i| full_vals[i])
            .collect();
        assert_exact_f64_opt_slice(&full_sub, &cut_vals);
    }

    // Validation rejects quarter_lags k == 0
    let mut bad_fj = FundamentalAsofJoinSpec::new(fund_batch);
    bad_fj.stock_fields = vec![("total_assets".into(), "assets".into())];
    bad_fj.quarter_lags = BTreeMap::from([("assets".into(), vec![0])]);
    let mut bad_spec = DataSpec::new(primary);
    bad_spec.joins.push(bad_fj.into());
    assert!(bad_spec.validate().is_err());
}

// ---------------------------------------------------------------------------
// 2. AF-076: EventStateJoin, EventAggJoin extensions, AsofJoin/DateAsofJoin/IntervalJoin
// ---------------------------------------------------------------------------

#[test]
fn test_af076_event_state_join_priority_ttl_expiry_and_subkey_modes() {
    let primary = make_primary_batch(&[
        ("110059.SH", "20240102", 120.0),
        ("110059.SH", "20240110", 122.0),
        ("110059.SH", "20240115", 125.0),
        ("110059.SH", "20240201", 126.0),
        ("110059.SH", "20240210", 128.0),
        ("110059.SH", "20240220", 130.0),
    ]);

    // CB call state machine events:
    // - 20240110: warning (priority=1, state=1.0)
    // - 20240115: SAME-DAY collision: warning (priority=1) + non-call pledge (priority=2, state=-1.0, expires 20240205)
    // - 20240210: terminal call (priority=3, state=2.0)
    let call_ev = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("ann_date", DataType::Utf8, false),
            Field::new("call_type", DataType::Utf8, false),
            Field::new("non_call_end", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "110059.SH",
                "110059.SH",
                "110059.SH",
                "110059.SH",
            ])),
            Arc::new(StringArray::from(vec![
                "20240110", "20240115", "20240115", "20240210",
            ])),
            Arc::new(StringArray::from(vec![
                "warning", "warning", "non_call", "call",
            ])),
            Arc::new(StringArray::from(vec![None, None, Some("20240205"), None])),
        ],
    )
    .unwrap();

    let mut es_cb = EventStateJoinSpec::new(call_ev);
    es_cb.alias = "cb_call_state".into();
    es_cb.initial_state = 0.0;
    es_cb.expiry_date_col = Some("non_call_end".into());
    es_cb.transitions = vec![
        EventStateTransition {
            predicate: "eq_str(call_type, 'warning')".into(),
            state_value: 1.0,
            priority: 1,
        },
        EventStateTransition {
            predicate: "eq_str(call_type, 'non_call')".into(),
            state_value: -1.0,
            priority: 2,
        },
        EventStateTransition {
            predicate: "eq_str(call_type, 'call')".into(),
            state_value: 2.0,
            priority: 3,
        },
    ];

    // TTL expiry test: warning on 20240110 with ttl_days = 7 -> active on 20240115 (+5d), expired on 20240201 (+22d)
    let ttl_ev = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("ann_date", DataType::Utf8, false),
            Field::new("flag", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["110059.SH"])),
            Arc::new(StringArray::from(vec!["20240110"])),
            Arc::new(Float64Array::from(vec![1.0])),
        ],
    )
    .unwrap();
    let mut es_ttl = EventStateJoinSpec::new(ttl_ev);
    es_ttl.alias = "ttl_state".into();
    es_ttl.ttl_days = Some(7);
    es_ttl.transitions = vec![EventStateTransition {
        predicate: "gt(flag, 0)".into(),
        state_value: 9.0,
        priority: 1,
    }];

    // Subkey mode: holder positions tracked per holder_id with sum & count + ttl_days=25
    let hold_ev = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("ann_date", DataType::Utf8, false),
            Field::new("holder_id", DataType::Utf8, false),
            Field::new("shares", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "110059.SH",
                "110059.SH",
                "110059.SH",
            ])),
            Arc::new(StringArray::from(vec!["20240110", "20240115", "20240201"])),
            Arc::new(StringArray::from(vec!["H1", "H2", "H1"])),
            Arc::new(Float64Array::from(vec![100.0, 50.0, 80.0])),
        ],
    )
    .unwrap();
    let mut es_sum = EventStateJoinSpec::new(hold_ev.clone());
    es_sum.alias = "hold_sum".into();
    es_sum.subkey = Some("holder_id".into());
    es_sum.subkey_value_col = Some("shares".into());
    es_sum.subkey_agg = Some("sum".into());
    es_sum.ttl_days = Some(25);

    let mut es_cnt = EventStateJoinSpec::new(hold_ev);
    es_cnt.alias = "hold_cnt".into();
    es_cnt.subkey = Some("holder_id".into());
    es_cnt.subkey_value_col = Some("shares".into());
    es_cnt.subkey_agg = Some("count".into());
    es_cnt.ttl_days = Some(25);

    let mut spec = DataSpec::new(primary.clone());
    spec.joins.push(es_cb.into());
    spec.joins.push(es_ttl.into());
    spec.joins.push(es_sum.into());
    spec.joins.push(es_cnt.into());

    let tbl = assemble_no_foreign(&spec, None, None).unwrap().table;
    let cb_state = f64_vec(&tbl, "cb_call_state");
    assert_close(cb_state[0], 0.0, 1e-12); // 20240102: initial
    assert_close(cb_state[1], 1.0, 1e-12); // 20240110: warning
    assert_close(cb_state[2], -1.0, 1e-12); // 20240115: non_call beats warning (priority 2 > 1)
    assert_close(cb_state[3], -1.0, 1e-12); // 20240201: still before non_call_end (20240205)
    assert_close(cb_state[4], 2.0, 1e-12); // 20240210: terminal call
    assert_close(cb_state[5], 2.0, 1e-12); // 20240220: stays terminal call

    let ttl_s = f64_vec(&tbl, "ttl_state");
    assert_close(ttl_s[0], 0.0, 1e-12); // 20240102
    assert_close(ttl_s[1], 9.0, 1e-12); // 20240110 (+0d)
    assert_close(ttl_s[2], 9.0, 1e-12); // 20240115 (+5d <= 7)
    assert_close(ttl_s[3], 0.0, 1e-12); // 20240201 (+22d > 7 -> expired to initial_state)

    let h_sum = f64_vec(&tbl, "hold_sum");
    let h_cnt = f64_vec(&tbl, "hold_cnt");
    assert!(h_sum[0].is_none()); // 20240102: no active subkeys -> NaN for sum
    assert_close(h_cnt[0], 0.0, 1e-12); // 0.0 for count
    assert_close(h_sum[1], 100.0, 1e-12); // 20240110: H1=100
    assert_close(h_cnt[1], 1.0, 1e-12);
    assert_close(h_sum[2], 150.0, 1e-12); // 20240115: H1=100 + H2=50
    assert_close(h_cnt[2], 2.0, 1e-12);
    assert_close(h_sum[3], 130.0, 1e-12); // 20240201: H1 updated to 80 + H2=50 (+17d <= 25)
    assert_close(h_cnt[3], 2.0, 1e-12);
    // 20240210: H2 is +26d > 25 (expired!), H1 is +9d <= 25 -> sum=80, cnt=1
    assert_close(h_sum[4], 80.0, 1e-12);
    assert_close(h_cnt[4], 1.0, 1e-12);

    // EventTriggerJoin remains strictly closed to mode == "ever_triggered"
    let mut bad_et = EventTriggerJoin::new(primary.clone());
    bad_et.mode = "state_machine".into();
    let mut bad_spec = DataSpec::new(primary);
    bad_spec.joins.push(bad_et.into());
    assert!(bad_spec.validate().is_err());
}

#[test]
fn test_af076_event_agg_dedup_revisions_and_dual_date_target_window() {
    let primary = make_primary_batch(&[
        ("000001.SZ", "20240401", 10.0),
        ("000001.SZ", "20240420", 10.5),
    ]);

    // Analyst EPS forecasts:
    // - Broker B1: 20240110 eps=1.0, 20240405 eps=1.1, 20240415 eps=1.4 (delta vs prev 1.1 = +0.3)
    // - Broker B2: 20240201 eps=2.0, 20240410 eps=1.8 (delta vs prev 2.0 = -0.2; note prev is outside 30d window!)
    // - Broker B3: 20240412 eps=1.5 (only 1 obs -> no revision delta)
    let rc_ev = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("ann_date", DataType::Utf8, false),
            Field::new("broker", DataType::Utf8, false),
            Field::new("eps", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "000001.SZ",
                "000001.SZ",
                "000001.SZ",
                "000001.SZ",
                "000001.SZ",
                "000001.SZ",
            ])),
            Arc::new(StringArray::from(vec![
                "20240110", "20240201", "20240405", "20240410", "20240412", "20240415",
            ])),
            Arc::new(StringArray::from(vec!["B1", "B2", "B1", "B2", "B3", "B1"])),
            Arc::new(Float64Array::from(vec![1.0, 2.0, 1.1, 1.8, 1.5, 1.4])),
        ],
    )
    .unwrap();

    let mut ea_rev = EventAggJoin::new(rc_ev.clone());
    ea_rev.window_days = Some(30);
    ea_rev.dedup_by = vec!["broker".into()];
    ea_rev.aggs = BTreeMap::from([
        ("active_brokers".into(), "count()".into()),
        ("eps_mean".into(), "mean(eps)".into()),
        ("rev_mean".into(), "revision_mean(eps)".into()),
        ("rev_med".into(), "revision_median(eps)".into()),
        ("rev_up".into(), "revision_up_ratio(eps)".into()),
    ]);

    // Dual-date forward scheduled lockup expiry events:
    // - Announced 20240315, unlocks 20240410 (100 shares) -> on 20240401 within [+0, +20]d
    // - Announced 20240410, unlocks 20240425 (250 shares) -> NOT visible on 20240401 (causal gate!); visible on 20240420
    // - Announced 20240301, unlocks 20240601 (500 shares) -> outside [+0, +20]d on both dates
    let unlock_ev = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("ann_date", DataType::Utf8, false),
            Field::new("float_date", DataType::Utf8, false),
            Field::new("float_share", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "000001.SZ",
                "000001.SZ",
                "000001.SZ",
            ])),
            Arc::new(StringArray::from(vec!["20240315", "20240410", "20240301"])),
            Arc::new(StringArray::from(vec!["20240410", "20240425", "20240601"])),
            Arc::new(Float64Array::from(vec![100.0, 250.0, 500.0])),
        ],
    )
    .unwrap();

    let mut ea_unlock = EventAggJoin::new(unlock_ev);
    ea_unlock.target_date = Some("float_date".into());
    ea_unlock.target_window_days = Some((0, 20));
    ea_unlock.aggs = BTreeMap::from([("unlock_20d".into(), "sum(float_share)".into())]);

    let mut spec = DataSpec::new(primary.clone());
    spec.joins.push(ea_rev.into());
    spec.joins.push(ea_unlock.into());

    let tbl = assemble_no_foreign(&spec, None, None).unwrap().table;
    // On 20240420: active brokers in [20240321, 20240420] after dedup_by=["broker"]:
    // B1 -> 1.4 (prev=1.1, delta=+0.3), B2 -> 1.8 (prev=2.0, delta=-0.2), B3 -> 1.5 (no prev)
    assert_close(f64_vec(&tbl, "active_brokers")[1], 3.0, 1e-12);
    assert_close(f64_vec(&tbl, "eps_mean")[1], (1.4 + 1.8 + 1.5) / 3.0, 1e-12);
    assert_close(f64_vec(&tbl, "rev_mean")[1], (0.3 - 0.2) / 2.0, 1e-12);
    assert_close(f64_vec(&tbl, "rev_med")[1], (0.3 - 0.2) / 2.0, 1e-12);
    assert_close(f64_vec(&tbl, "rev_up")[1], 0.5, 1e-12);

    let unlock = f64_vec(&tbl, "unlock_20d");
    assert_close(unlock[0], 100.0, 1e-12); // 20240401: only 20240315->20240410
    assert_close(unlock[1], 250.0, 1e-12); // 20240420: only 20240410->20240425

    // Validation checks:
    // 1) revision agg without dedup_by must fail
    let mut bad_rev = EventAggJoin::new(rc_ev);
    bad_rev.aggs = BTreeMap::from([("r".into(), "revision_mean(eps)".into())]);
    let mut s1 = DataSpec::new(primary.clone());
    s1.joins.push(bad_rev.into());
    assert!(s1.validate().is_err());

    // 2) target_date without target_window_days or lo > hi must fail
    let mut bad_td = EventAggJoin::new(primary.clone());
    bad_td.target_date = Some("float_date".into());
    bad_td.aggs = BTreeMap::from([("c".into(), "count()".into())]);
    let mut s2 = DataSpec::new(primary.clone());
    s2.joins.push(bad_td.into());
    assert!(s2.validate().is_err());

    let mut bad_lo_hi = EventAggJoin::new(primary.clone());
    bad_lo_hi.target_date = Some("float_date".into());
    bad_lo_hi.target_window_days = Some((10, 5));
    bad_lo_hi.aggs = BTreeMap::from([("c".into(), "count()".into())]);
    let mut s3 = DataSpec::new(primary);
    s3.joins.push(bad_lo_hi.into());
    assert!(s3.validate().is_err());
}

#[test]
fn test_af076_asof_date_asof_and_interval_causal_extensions() {
    let primary = make_primary_batch(&[
        ("000001.SZ", "20240301", 10.0),
        ("000001.SZ", "20240305", 10.1),
        ("000001.SZ", "20240310", 10.2),
        ("000001.SZ", "20240320", 10.3),
        ("000001.SZ", "20240415", 10.4),
    ]);

    // AsofJoin: event on 20240305 with strict_after=true -> invisible on 20240305, visible on 20240310
    // + date_offset_days=5 -> event 20240305 becomes 20240310, with strict_after=true visible on 20240320
    let ev = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("ann_date", DataType::Utf8, false),
            Field::new("sig", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000001.SZ"])),
            Arc::new(StringArray::from(vec!["20240305"])),
            Arc::new(Float64Array::from(vec![42.0])),
        ],
    )
    .unwrap();

    let mut aj_strict = AsofJoin::new(ev.clone());
    aj_strict.strict_after = true;
    aj_strict.aliases = BTreeMap::from([("sig".into(), "sig_strict".into())]);

    let mut aj_offset = AsofJoin::new(ev);
    aj_offset.date_offset_days = 5;
    aj_offset.aliases = BTreeMap::from([("sig".into(), "sig_off5".into())]);

    // DateAsofJoin with vintage_date (macro GDP revision):
    // event_date=20240301, vintage 20240305 -> val=5.0; revised vintage 20240401 -> val=5.3
    let macro_ev = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("release_date", DataType::Utf8, false),
            Field::new("gdp", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["20240301", "20240301"])),
            Arc::new(StringArray::from(vec!["20240305", "20240401"])),
            Arc::new(Float64Array::from(vec![5.0, 5.3])),
        ],
    )
    .unwrap();
    let mut da_vint = DateAsofJoin::new(macro_ev);
    da_vint.vintage_date = Some("release_date".into());

    // IntervalJoin with ann_date gating:
    // Row 0: start=20240301, ann=20240310, end=20240325 -> eff_start=20240310 (active 0310, 0320; NOT 0301/0305!)
    // Row 1: start=20240301, ann=NULL, end=20240430 -> conservatively excluded!
    let iv_ev = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("start_date", DataType::Utf8, false),
            Field::new("end_date", DataType::Utf8, true),
            Field::new("ann_date", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000001.SZ", "000001.SZ"])),
            Arc::new(StringArray::from(vec!["20240301", "20240301"])),
            Arc::new(StringArray::from(vec![Some("20240325"), Some("20240430")])),
            Arc::new(StringArray::from(vec![Some("20240310"), None])),
        ],
    )
    .unwrap();
    let mut iv = IntervalJoin::new(iv_ev);
    iv.ann_date = Some("ann_date".into());
    iv.alias = "in_st_pit".into();

    let mut spec = DataSpec::new(primary.clone());
    spec.joins.push(aj_strict.into());
    spec.joins.push(aj_offset.into());
    spec.joins.push(da_vint.into());
    spec.joins.push(iv.into());

    let full = assemble_no_foreign(&spec, None, None).unwrap().table;
    let s_strict = f64_vec(&full, "sig_strict");
    assert!(s_strict[0].is_none()); // 0301
    assert!(s_strict[1].is_none()); // 0305 (strict_after excludes same day!)
    assert_close(s_strict[2], 42.0, 1e-12); // 0310

    let s_off = f64_vec(&full, "sig_off5");
    assert!(s_off[1].is_none()); // 0305
    assert_close(s_off[2], 42.0, 1e-12); // 0310 == 0305 + 5d

    let gdp = f64_vec(&full, "gdp");
    assert!(gdp[0].is_none()); // 0301: before first vintage 0305
    assert_close(gdp[1], 5.0, 1e-12); // 0305: first vintage
    assert_close(gdp[3], 5.0, 1e-12); // 0320: still first vintage (no leakage from 0401 revision!)
    assert_close(gdp[4], 5.3, 1e-12); // 0415: revised vintage

    let in_st = f64_vec(&full, "in_st_pit");
    assert_close(in_st[0], 0.0, 1e-12); // 0301 < eff_start(0310)
    assert_close(in_st[1], 0.0, 1e-12); // 0305 < eff_start(0310)
    assert_close(in_st[2], 1.0, 1e-12); // 0310 == eff_start
    assert_close(in_st[3], 1.0, 1e-12); // 0320 <= 0325
    assert_close(in_st[4], 0.0, 1e-12); // 0415 > 0325 (and null-ann row excluded!)

    // Truncation invariance tol=0.0 at cutoff=2024-03-20
    let cut = assemble_no_foreign(&spec, Some(d(2024, 3, 20)), None)
        .unwrap()
        .table;
    for col in ["sig_strict", "sig_off5", "gdp", "in_st_pit"] {
        assert_exact_f64_opt_slice(&f64_vec(&full, col)[..4], &f64_vec(&cut, col));
    }

    // Validation MUST reject date_offset_days < 0 on both AsofJoin and DateAsofJoin
    let mut neg_aj = AsofJoin::new(primary.clone());
    neg_aj.date_offset_days = -1;
    let mut s_neg_a = DataSpec::new(primary.clone());
    s_neg_a.joins.push(neg_aj.into());
    assert!(s_neg_a.validate().is_err());

    let mut neg_da = DateAsofJoin::new(primary.clone());
    neg_da.date_offset_days = -2;
    let mut s_neg_d = DataSpec::new(primary);
    s_neg_d.joins.push(neg_da.into());
    assert!(s_neg_d.validate().is_err());
}

// ---------------------------------------------------------------------------
// 3. AF-070 / AF-071 / AF-066: DataSpec.derived finmath & calendar alias
// ---------------------------------------------------------------------------

#[test]
fn test_af070_af071_af066_dataspec_derived_finmath_and_cal_alias() {
    let cal_days = vec![
        d32(2024, 1, 2),
        d32(2024, 1, 3),
        d32(2024, 1, 4),
        d32(2024, 1, 5),
        d32(2024, 1, 8),
    ];
    let tbl = DataTable::try_new(vec![
        ("price".into(), ColumnData::f64_non_null(vec![96.0, 98.0])),
        ("rem".into(), ColumnData::f64_non_null(vec![2.0, 6.0])),
        (
            "redemp".into(),
            ColumnData::f64_non_null(vec![103.0, 110.0]),
        ),
        ("spot".into(), ColumnData::f64_non_null(vec![12.0, 12.0])),
        ("strike".into(), ColumnData::f64_non_null(vec![10.0, 10.0])),
        (
            "d1".into(),
            ColumnData::Date32 {
                values: vec![d32(2024, 1, 2), d32(2024, 1, 3)],
                valid: None,
            },
        ),
        (
            "d2".into(),
            ColumnData::Date32 {
                values: vec![d32(2024, 1, 8), d32(2024, 1, 5)],
                valid: None,
            },
        ),
    ])
    .unwrap();
    let ctx = DslEvalContext {
        calendar_dates: &cal_days,
        ..Default::default()
    };

    // bond_ytm with 6th arg redemption_inclusive=1 matching AF-070 Case 1 (0.042872)
    let y_incl = eval_dsl("bond_ytm(price, rem, redemp, 1.35, 0, 1)", &tbl, &ctx).unwrap();
    assert_close(Some(y_incl.data.to_f64_with_valid().0[0]), 0.042872, 1e-5);

    // cashflow_irr 6y stepped CB matching AF-070 Case 2 (0.027955)
    let irr = eval_dsl(
        "cashflow_irr(price, 0.3, 1.0, 0.5, 2.0, 1.0, 3.0, 1.5, 4.0, 2.0, 5.0, 110.0, 6.0)",
        &tbl,
        &ctx,
    )
    .unwrap();
    assert_close(Some(irr.data.to_f64_with_valid().0[1]), 0.027955, 1e-5);

    // Even arity cashflow_irr rejected
    assert!(eval_dsl("cashflow_irr(price, 100.0)", &tbl, &ctx).is_err());

    // tf_binomial_cb matching AF-071 oracle (125.998000)
    let tf = eval_dsl(
        "tf_binomial_cb(spot, strike, 100.0, 110.0, 3.0, 0.025, 0.35, 0.02, 50, 130.0, 0.0, 103.0, 1.0, 103.0, 0.015, 1.0)",
        &tbl,
        &ctx,
    )
    .unwrap();
    assert_close(Some(tf.data.to_f64_with_valid().0[0]), 125.998000, 1e-4);

    // BS analytical & Greeks (5-arg default q=0 and 6-arg with q)
    let bs_c = eval_dsl("bs_call(spot, strike, 3.0, 0.35, 0.025)", &tbl, &ctx).unwrap();
    let bs_p = eval_dsl("bs_put(spot, strike, 3.0, 0.35, 0.025, 0.0)", &tbl, &ctx).unwrap();
    let bs_d = eval_dsl("bs_delta(spot, strike, 3.0, 0.35, 0.025)", &tbl, &ctx).unwrap();
    let bs_g = eval_dsl("bs_gamma(spot, strike, 3.0, 0.35, 0.025)", &tbl, &ctx).unwrap();
    let bs_v = eval_dsl("bs_vega(spot, strike, 3.0, 0.35, 0.025)", &tbl, &ctx).unwrap();
    let bs_t = eval_dsl("bs_theta(spot, strike, 3.0, 0.35, 0.025)", &tbl, &ctx).unwrap();
    assert_close(Some(bs_c.data.to_f64_with_valid().0[0]), 4.111977, 1e-5);
    assert_close(Some(bs_d.data.to_f64_with_valid().0[0]), 0.766564, 1e-5);
    assert!(bs_p.data.to_f64_with_valid().0[0] > 0.0);
    assert!(bs_g.data.to_f64_with_valid().0[0] > 0.0);
    assert!(bs_v.data.to_f64_with_valid().0[0] > 0.0);
    assert!(bs_t.data.to_f64_with_valid().0[0] < 0.0);

    // black76_iv, bachelier_iv (including negative forward/strike), merton_dd, t_cdf, norm_inv
    let b76 = eval_dsl("black76_iv(2.5, spot, strike, 1.0, 0.025, 1)", &tbl, &ctx).unwrap();
    assert!(b76.data.to_f64_with_valid().0[0] > 0.1);
    let bach = eval_dsl("bachelier_iv(1.5, -2.0, -3.0, 1.0, 0.01, 1)", &tbl, &ctx).unwrap();
    assert!(bach.data.to_f64_with_valid().0[0] > 0.1);
    let mdd = eval_dsl("merton_dd(100.0, 60.0, 0.35, 0.025)", &tbl, &ctx).unwrap();
    let dd_val = mdd.data.to_f64_with_valid().0[0];
    assert!(dd_val > 3.0 && dd_val < 6.0);
    let tcdf = eval_dsl("t_cdf(0.0, 5.0)", &tbl, &ctx).unwrap();
    assert_close(Some(tcdf.data.to_f64_with_valid().0[0]), 0.5, 1e-12);
    let ninv = eval_dsl("norm_inv(0.975)", &tbl, &ctx).unwrap();
    assert_close(Some(ninv.data.to_f64_with_valid().0[0]), 1.95996398, 1e-6);

    // cal_trading_days_between aliases trading_days_between
    let td1 = eval_dsl("trading_days_between(d1, d2)", &tbl, &ctx).unwrap();
    let td2 = eval_dsl("cal_trading_days_between(d1, d2)", &tbl, &ctx).unwrap();
    assert_eq!(td1.data.to_f64_with_valid().0, vec![4.0, 2.0]);
    assert_eq!(
        td2.data.to_f64_with_valid().0,
        td1.data.to_f64_with_valid().0
    );
}

// ---------------------------------------------------------------------------
// 4. AF-079 & AF-080: DataEnv products (cb/index), 1m/5m catalog, call helper
// ---------------------------------------------------------------------------

#[test]
fn test_af079_af080_from_config_cb_index_intraday_and_call_last_td_helper() {
    // 1) derive_call_last_trading_date (both YYYYMMDD and Date32 epoch days)
    let cal_ymd = vec![
        20220728, 20220729, 20220801, 20220802, 20220803, 20220804, 20220805,
    ];
    // Explicit date always wins (even pre-2022-08-01)
    assert_eq!(
        derive_call_last_trading_date(20210510, Some(20210507), &cal_ymd),
        Some(20210507)
    );
    // Pre-2022-08-01 with no explicit date -> None (never returns call_reg_date)
    assert_eq!(
        derive_call_last_trading_date(20220729, None, &cal_ymd),
        None
    );
    // Post-2022-08-01: strictly prev_3td(20220805) == 20220802
    assert_eq!(
        derive_call_last_trading_date(20220805, None, &cal_ymd),
        Some(20220802)
    );
    // Insufficient calendar history -> None (never returns call_reg_date)
    assert_eq!(
        derive_call_last_trading_date(20220801, None, &cal_ymd),
        None
    );

    // Date32 epoch-day representation
    let cal_ep = vec![
        d32(2022, 8, 1),
        d32(2022, 8, 2),
        d32(2022, 8, 3),
        d32(2022, 8, 4),
    ];
    assert_eq!(
        derive_call_last_trading_date(d32(2022, 8, 4), None, &cal_ep),
        Some(d32(2022, 8, 1))
    );
    assert_eq!(
        derive_call_last_trading_date(d32(2022, 7, 29), None, &cal_ep),
        None
    );

    // 2) Tushare table registry has CB target & all AF-080 tables including moneyflow
    let cb_tables = AssetTarget::Cb.tables();
    for t in [
        "trade_cal",
        "cb_basic",
        "cb_issue",
        "cb_daily",
        "cb_call",
        "cb_price_chg",
        "cb_rate",
        "cb_share",
    ] {
        assert!(cb_tables.contains(&t), "CB target missing {t}");
        assert!(lookup(t).is_some(), "TABLES missing {t}");
    }
    assert_eq!(lookup("cb_daily").unwrap().group, Group::Cb);
    for t in [
        "index_member_all",
        "fina_mainbz",
        "fina_audit",
        "hk_hold",
        "stk_managers",
        "index_daily",
        "index_weight",
        "stk_holdernumber",
        "stk_holdertrade",
        "pledge_stat",
        "share_float",
        "repurchase",
        "top10_holders",
        "top10_floatholders",
        "dividend",
        "namechange",
        "moneyflow",
        "margin_detail",
        "block_trade",
        "top_list",
        "top_inst",
        "stk_limit",
        "suspend_d",
        "forecast",
        "express",
        "report_rc",
    ] {
        assert!(lookup(t).is_some(), "AF-080 table missing: {t}");
    }

    // 3) Synthetic mini Tushare lake for product="cb" and product="index" + 1m/5m parquet config
    let dir = tempdir().unwrap();
    let lake = dir.path().join("tushare_lake");
    let hive = lake.join("hive");
    std::fs::create_dir_all(&hive).unwrap();

    // _fetch_state.json
    let state_json = r#"{
        "tables": {
            "trade_cal": { "last_observed_at": "20240402T000000000000000Z" },
            "cb_daily": { "last_observed_at": "20240402T000000000000000Z" },
            "cb_basic": { "last_observed_at": "20240402T000000000000000Z" },
            "index_daily": { "last_observed_at": "20240402T000000000000000Z" }
        }
    }"#;
    std::fs::write(lake.join("_fetch_state.json"), state_json).unwrap();

    // trade_cal
    let cal_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("cal_date", DataType::Utf8, false),
            Field::new("is_open", DataType::Int64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["20240401"])),
            Arc::new(Int64Array::from(vec![1i64])),
        ],
    )
    .unwrap();
    write_batch_parquet(
        &hive.join("trade_cal").join("trade_cal.parquet"),
        &cal_batch,
    );

    // cb_basic
    let cb_basic = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("issue_size", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["110059.SH"])),
            Arc::new(Float64Array::from(vec![20.0])),
        ],
    )
    .unwrap();
    write_batch_parquet(&hive.join("cb_basic").join("cb_basic.parquet"), &cb_basic);

    // cb_daily partition
    let cb_daily = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("open", DataType::Float64, false),
            Field::new("high", DataType::Float64, false),
            Field::new("low", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
            Field::new("pre_close", DataType::Float64, false),
            Field::new("vol", DataType::Float64, false),
            Field::new("amount", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["110059.SH"])),
            Arc::new(StringArray::from(vec!["20240401"])),
            Arc::new(Float64Array::from(vec![118.0])),
            Arc::new(Float64Array::from(vec![121.0])),
            Arc::new(Float64Array::from(vec![117.5])),
            Arc::new(Float64Array::from(vec![120.0])),
            Arc::new(Float64Array::from(vec![118.5])),
            Arc::new(Float64Array::from(vec![100.0])),
            Arc::new(Float64Array::from(vec![1200.0])),
        ],
    )
    .unwrap();
    write_batch_parquet(
        &hive
            .join("cb_daily")
            .join("trade_date=20240401")
            .join("20240401.parquet"),
        &cb_daily,
    );

    // index_daily partition (amount=500.0 thousand CNY -> 500_000.0 CNY via schema_map unit conversion)
    let idx_daily = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("open", DataType::Float64, false),
            Field::new("high", DataType::Float64, false),
            Field::new("low", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
            Field::new("pre_close", DataType::Float64, false),
            Field::new("vol", DataType::Float64, false),
            Field::new("amount", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000300.SH"])),
            Arc::new(StringArray::from(vec!["20240401"])),
            Arc::new(Float64Array::from(vec![3500.0])),
            Arc::new(Float64Array::from(vec![3550.0])),
            Arc::new(Float64Array::from(vec![3490.0])),
            Arc::new(Float64Array::from(vec![3540.0])),
            Arc::new(Float64Array::from(vec![3510.0])),
            Arc::new(Float64Array::from(vec![1000.0])),
            Arc::new(Float64Array::from(vec![500.0])),
        ],
    )
    .unwrap();
    write_batch_parquet(
        &hive
            .join("index_daily")
            .join("trade_date=20240401")
            .join("20240401.parquet"),
        &idx_daily,
    );

    // Direct TushareHiveSource validation for Cb and Index
    let idx_src = TushareHiveSource::new(SourceId(1), &lake)
        .with_product(TushareProduct::Index)
        .with_schema_map(SourceSchemaMap {
            entries: vec![
                SchemaMapEntry {
                    source_column: "ts_code".into(),
                    field: FieldName::new("symbol"),
                    dtype: FieldDType::Text,
                    unit_from: None,
                    tz_from: None,
                },
                SchemaMapEntry {
                    source_column: "trade_date".into(),
                    field: FieldName::new("trade_date"),
                    dtype: FieldDType::Count,
                    unit_from: None,
                    tz_from: None,
                },
                SchemaMapEntry {
                    source_column: "close".into(),
                    field: FieldName::new("close"),
                    dtype: FieldDType::Price,
                    unit_from: None,
                    tz_from: None,
                },
                SchemaMapEntry {
                    source_column: "amount".into(),
                    field: FieldName::new("amount"),
                    dtype: FieldDType::Amount,
                    unit_from: None,
                    tz_from: None,
                },
            ],
        });
    assert!(idx_src.validate().is_ok());
    // Verify thousand CNY unit_from is attached for Index amount
    let caps = idx_src.capabilities();
    let amt_entry = caps
        .schema_map
        .entries
        .iter()
        .find(|e| e.source_column == "amount")
        .unwrap();
    assert_eq!(amt_entry.unit_from.as_deref(), Some("thousand CNY"));

    // from_config with product="cb"
    let lake_str = lake.to_string_lossy().replace('\\', "/");
    let cb_toml = format!(
        r#"version = 1

[env]
scope = "research"

[instrument]
[[instrument.symbols]]
symbol = "110059.SH"
asset_class = "bond"

[data]
[data.routes]
"1d" = "cb_1d"

[[data.sources]]
name = "ts_cb"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{lake_str}", product = "cb" }}

[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
open = "open"
high = "high"
low = "low"
close = "close"
pre_close = "prev_close"
vol = "volume"
amount = "amount"

[[data.datasets]]
name = "cb_1d"
source = "ts_cb"
frequency = "1d"
"#
    );
    let cb_cfg_path = dir.path().join("cb.toml");
    std::fs::write(&cb_cfg_path, &cb_toml).unwrap();
    let mut cb_env = from_config(&cb_cfg_path).unwrap();
    assert_eq!(
        cb_env.tushare_dataset_product("cb_1d"),
        Some(TushareProduct::Cb)
    );
    let cb_handle = cb_env.datasets[0].1;
    let cb_src_id = cb_env.sources[0].1;
    let cb_master = Master::new(&cb_env.archive, &cb_env.registry);
    let cb_pool = Pool::new(cb_env.archive.clone(), &cb_master, &cb_env.registry);
    let cb_report = cb_env
        .feed
        .sync(
            &cb_pool,
            &cb_src_id,
            &cb_handle,
            SyncMode::FullBaseline,
            None,
        )
        .unwrap();
    assert!(!cb_report.receipt.marks.is_empty());

    // from_config with product="index" (verifies index_daily read & amount * 1000.0 conversion)
    let idx_toml = format!(
        r#"version = 1

[env]
scope = "research"

[instrument]
[[instrument.symbols]]
symbol = "000300.SH"
asset_class = "macro"

[data]
[data.routes]
"1d" = "idx_1d"

[[data.sources]]
name = "ts_idx"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{lake_str}", product = "index" }}

[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
open = "open"
high = "high"
low = "low"
close = "close"
pre_close = "prev_close"
vol = "volume"
amount = "amount"

[[data.datasets]]
name = "idx_1d"
source = "ts_idx"
frequency = "1d"
"#
    );
    let idx_cfg_path = dir.path().join("idx.toml");
    std::fs::write(&idx_cfg_path, &idx_toml).unwrap();
    let mut idx_env = from_config(&idx_cfg_path).unwrap();
    assert_eq!(
        idx_env.tushare_dataset_product("idx_1d"),
        Some(TushareProduct::Index)
    );
    let idx_handle = idx_env.datasets[0].1;
    let idx_src_id = idx_env.sources[0].1;
    let idx_master = Master::new(&idx_env.archive, &idx_env.registry);
    let idx_pool = Pool::new(idx_env.archive.clone(), &idx_master, &idx_env.registry);
    let idx_report = idx_env
        .feed
        .sync(
            &idx_pool,
            &idx_src_id,
            &idx_handle,
            SyncMode::FullBaseline,
            None,
        )
        .unwrap();
    assert!(!idx_report.receipt.marks.is_empty());

    // from_config with frequency="1m" and frequency="5m" using canonical OHLCV catalog
    let bar_root = dir.path().join("bars");
    let bar_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("symbol", DataType::Utf8, false),
            Field::new("trade_date", DataType::Int64, false),
            Field::new("bar_time", DataType::Int64, false),
            Field::new("open", DataType::Float64, false),
            Field::new("high", DataType::Float64, false),
            Field::new("low", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
            Field::new("volume", DataType::Float64, false),
            Field::new("amount", DataType::Float64, false),
            Field::new("vwap", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000001.SZ"])),
            Arc::new(Int64Array::from(vec![20240401])),
            Arc::new(Int64Array::from(vec![93500])),
            Arc::new(Float64Array::from(vec![10.0])),
            Arc::new(Float64Array::from(vec![10.2])),
            Arc::new(Float64Array::from(vec![9.9])),
            Arc::new(Float64Array::from(vec![10.1])),
            Arc::new(Float64Array::from(vec![10000.0])),
            Arc::new(Float64Array::from(vec![101000.0])),
            Arc::new(Float64Array::from(vec![10.1])),
        ],
    )
    .unwrap();
    write_batch_parquet(&bar_root.join("20240401.parquet"), &bar_batch);
    let bar_root_str = bar_root.to_string_lossy().replace('\\', "/");
    for freq in ["1m", "5m"] {
        let bar_toml = format!(
            r#"version = 1

[env]
scope = "research"

[instrument]
[[instrument.symbols]]
symbol = "000001.SZ"
asset_class = "equity"

[data]
[data.routes]
"{freq}" = "bars"

[[data.sources]]
name = "local_bar"
kind = "parquet"
transport = "FileScan"
params = {{ root = "{bar_root_str}" }}

[data.sources.rename]
symbol = "symbol"
trade_date = "trade_date"
bar_time = "bar_time"
open = "open"
high = "high"
low = "low"
close = "close"
volume = "volume"
amount = "amount"
vwap = "vwap"

[[data.datasets]]
name = "bars"
source = "local_bar"
frequency = "{freq}"
"#
        );
        let cfg_path = dir.path().join(format!("bars_{freq}.toml"));
        std::fs::write(&cfg_path, &bar_toml).unwrap();
        let env = from_config(&cfg_path).unwrap();
        assert!(env.datasets.iter().any(|(name, _)| name == "bars"));
    }
}
