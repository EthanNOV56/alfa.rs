//! Comprehensive integration tests for the pure-Rust Stage-1 `DataSpec` engine (Phase 4A / L1).
//!
//! All datasets in this suite are explicitly labeled synthetic mathematical/PIT verification
//! fixtures (never presented as real market validation).

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{
    Array, Date32Array, Float32Array, Float64Array, Int64Array, NullArray, StringArray,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use chrono::NaiveDate;
use parquet::arrow::ArrowWriter;
use tempfile::tempdir;

use alfars_data::panel::dataspec::{
    AsofJoin, AssembledDataSpec, ColumnData, DataSpec, DataTable, DateAsofJoin, DslEvalContext,
    EventCountJoin, EventTriggerJoin, ForeignAsset, IntervalJoin, SanitizeAdjFactor, SourceRef,
    StaticJoin, TableJoin, TableSource, UniverseSpec, apply_post_derived_and_finalize,
    assemble_no_foreign, assemble_stage1_primary, compute_dataspec_cache_key,
    compute_safe_primary_min_date, eval_dsl, foreign_asset_needs_full_market,
    infer_foreign_asset_lookback_td, load_cached_table, load_calendar_dates, load_table_raw,
    naive_date_to_epoch_days, parse_dsl, partition_derived_expressions, read_cached_view,
    read_table_ipc, resolve_source_files, sanitize_adj_factor, slim_source_columns,
    write_cached_view_atomic, write_table_ipc,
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
    (0..v.len())
        .map(|i| (m[i] != 0 && v[i].is_finite()).then_some(v[i]))
        .collect()
}

fn str_vec(table: &DataTable, col: &str) -> Vec<Option<String>> {
    let arr = table
        .column(col)
        .unwrap_or_else(|| panic!("missing col {col}"))
        .to_str_array();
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

// ---------------------------------------------------------------------------
// 1. All 7 PIT Joins + PIT Causality (Parquet + In-Memory RecordBatch)
// ---------------------------------------------------------------------------

#[test]
fn test_all_seven_pit_joins_and_cutoff_causality() {
    let dir = tempdir().unwrap();
    let p = dir.path();

    // Primary daily panel: 110043.SH on 2024-12-30, 2024-12-31, 2025-01-02;
    // future symbol 119999.SH only on 2025-01-02 (must NEVER leak when cutoff=2024-12-31!)
    let primary_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("vol", DataType::Float64, false),
            Field::new("amount", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["20241230", "20241231", "20250102"])),
            Arc::new(StringArray::from(vec![
                "110043.SH",
                "110043.SH",
                "119999.SH",
            ])),
            Arc::new(Float64Array::from(vec![101.0, 102.0, 103.0])),
            Arc::new(Float64Array::from(vec![100.0, 200.0, 300.0])),
            Arc::new(Float64Array::from(vec![100.0, 204.0, 309.0])),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("daily.parquet"), &primary_batch);

    // 1) TableJoin: adj_factor with duplicate key (keep="last") + future row + string payload
    let tbl_join_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("adj_factor", DataType::Float64, false),
            Field::new("note", DataType::Utf8, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "20241230", "20241230", "20241231", "20250102",
            ])),
            Arc::new(StringArray::from(vec![
                "110043.SH",
                "110043.SH",
                "110043.SH",
                "110043.SH",
            ])),
            Arc::new(Float64Array::from(vec![1.0, 1.25, 1.5, 9.99])),
            Arc::new(StringArray::from(vec!["old", "latest", "ok", "future"])),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("adj.parquet"), &tbl_join_batch);

    // 2) StaticJoin: basic master with duplicate ts_code (keep="last")
    let basic_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("cb_type", DataType::Utf8, false),
            Field::new("stk_code", DataType::Utf8, false),
            Field::new("list_date", DataType::Utf8, false),
            Field::new("maturity_date", DataType::Utf8, false),
            Field::new("issue_size", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "110043.SH",
                "110043.SH",
                "119999.SH",
            ])),
            Arc::new(StringArray::from(vec!["EB", "CB", "CB"])),
            Arc::new(StringArray::from(vec![
                "000001.SZ",
                "600000.SH",
                "300001.SZ",
            ])),
            Arc::new(StringArray::from(vec!["20200101", "20200101", "20250102"])),
            Arc::new(StringArray::from(vec!["20260101", "20260101", "20310101"])),
            Arc::new(Float64Array::from(vec![5e8, 1e9, 5e8])),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("basic.parquet"), &basic_batch);

    // 3) AsofJoin: cb_share (in-memory RecordBatch!) with future row 20250102 & weekend announcement
    let share_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("publish_date", DataType::Utf8, false),
            Field::new("remain_size", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["110043.SH", "110043.SH"])),
            Arc::new(StringArray::from(vec!["20241229", "20250102"])), // 2024-12-29 is Sunday -> next_open=2024-12-30
            Arc::new(Float64Array::from(vec![8e8, 2e8])),
        ],
    )
    .unwrap();

    // 4) EventTriggerJoin: cb_call (only triggers on 20250102, which is > cutoff=20241231)
    let call_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("ann_date", DataType::Utf8, false),
            Field::new("is_call", DataType::Utf8, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["110043.SH", "110043.SH"])),
            Arc::new(StringArray::from(vec!["20241231", "20250102"])),
            Arc::new(StringArray::from(vec!["公告不强赎", "公告实施强赎"])),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("cb_call.parquet"), &call_batch);

    // 5) EventCountJoin: suspension events
    let susp_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("suspend_type", DataType::Utf8, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "110043.SH",
                "110043.SH",
                "110043.SH",
            ])),
            Arc::new(StringArray::from(vec!["20241230", "20241231", "20250102"])),
            Arc::new(StringArray::from(vec!["S", "S", "S"])),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("suspend.parquet"), &susp_batch);

    // 6) IntervalJoin: ST interval starting 2024-12-31 with future end_date 2025-01-05 (must be clamped open!)
    let iv_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("start_date", DataType::Utf8, false),
            Field::new("end_date", DataType::Utf8, true),
            Field::new("name", DataType::Utf8, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["110043.SH", "110043.SH"])),
            Arc::new(StringArray::from(vec!["20241231", "20250102"])),
            Arc::new(StringArray::from(vec![Some("20250105"), None])),
            Arc::new(StringArray::from(vec!["*ST测试", "正常"])),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("namechange.parquet"), &iv_batch);

    // 7) DateAsofJoin: china yield curve with filter + future row 20250102
    let yield_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("curve_name", DataType::Utf8, false),
            Field::new("y_1y", DataType::Float64, false),
            Field::new("y_5y", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["20241230", "20241230", "20250102"])),
            Arc::new(StringArray::from(vec![
                "其他曲线",
                "中债国债收益率曲线",
                "中债国债收益率曲线",
            ])),
            Arc::new(Float64Array::from(vec![9.0, 2.0, 5.0])),
            Arc::new(Float64Array::from(vec![9.5, 3.0, 6.0])),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("china_yield.parquet"), &yield_batch);

    // Tushare-style calendar: (exchange, cal_date, is_open, pretrade_date)
    let cal_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("exchange", DataType::Utf8, false),
            Field::new("cal_date", DataType::Int64, false),
            Field::new("is_open", DataType::Int64, false),
            Field::new("pretrade_date", DataType::Int64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["SSE", "SSE", "SSE", "SSE"])),
            Arc::new(Int64Array::from(vec![
                20241229, 20241230, 20241231, 20250102,
            ])),
            Arc::new(Int64Array::from(vec![0, 1, 1, 1])),
            Arc::new(Int64Array::from(vec![
                20241227, 20241227, 20241230, 20241231,
            ])),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("trade_cal.parquet"), &cal_batch);

    let mut tbl_j = TableJoin::new(p.join("adj.parquet"));
    tbl_j.fields = Some(vec!["adj_factor".into(), "note".into()]);
    tbl_j.aliases.insert("note".into(), "adj_note".into());

    let mut stat_j = StaticJoin::new(p.join("basic.parquet"));
    stat_j.fields = Some(vec![
        "cb_type".into(),
        "stk_code".into(),
        "list_date".into(),
        "maturity_date".into(),
        "issue_size".into(),
    ]);

    let mut asof_j = AsofJoin::new(SourceRef::Batch(Arc::new(share_batch)));
    asof_j.event_date = "publish_date".into();
    asof_j.fields = Some(vec!["remain_size".into()]);
    asof_j
        .aliases
        .insert("remain_size".into(), "cb_remain_size_yuan".into());
    asof_j.map_non_trading_to = Some("next_open".into());

    let mut trig_j = EventTriggerJoin::new(p.join("cb_call.parquet"));
    trig_j.predicate = Some(r#"eq_str(is_call, "公告实施强赎")"#.into());
    trig_j.alias = "is_called".into();

    let mut cnt_j = EventCountJoin::new(p.join("suspend.parquet"));
    cnt_j.predicate = Some("eq_str(suspend_type, 'S')".into());
    cnt_j.window_td = 20;
    cnt_j.alias = "susp_20d".into();

    let mut iv_j = IntervalJoin::new(p.join("namechange.parquet"));
    iv_j.predicate = Some("contains_str(name, 'ST')".into());
    iv_j.alias = "is_st".into();
    iv_j.fields = Some(vec!["name".into()]);
    iv_j.aliases.insert("name".into(), "st_label".into());

    let mut date_asof_j = DateAsofJoin::new(p.join("china_yield.parquet"));
    date_asof_j.filter = Some("contains_str(curve_name, '国债')".into());
    date_asof_j.fields = Some(vec!["y_1y".into(), "y_5y".into()]);

    let mut spec = DataSpec::new(p.join("daily.parquet"));
    spec.calendar = Some(TableSource::new(p.join("trade_cal.parquet")));
    spec.joins = vec![
        tbl_j.into(),
        stat_j.into(),
        asof_j.into(),
        trig_j.into(),
        cnt_j.into(),
        iv_j.into(),
        date_asof_j.into(),
    ];
    spec.row_filter = Some("or(is_nan(list_date), ge(trade_date, list_date), gt(vol, 0))".into());
    spec.derived = vec![
        (
            "vwap".into(),
            "where(and(gt(vol, 0), gt(amount, 0)), mul(div(amount, vol), 1000.0), nan)".into(),
        ),
        (
            "pit_remain_size".into(),
            "div(where(gt(cb_remain_size_yuan, 0), cb_remain_size_yuan, issue_size), 1e8)".into(),
        ),
        (
            "cb_remain_days".into(),
            "calendar_days_between(trade_date, maturity_date)".into(),
        ),
        ("remain_years".into(), "div(cb_remain_days, 365.0)".into()),
        (
            "rf".into(),
            "div(interp_curve(remain_years, 1.0, y_1y, 5.0, y_5y, 2.5), 100.0)".into(),
        ),
        ("listed_td_cnt".into(), "bar_index_since_listing()".into()),
        ("stk_board".into(), "str_slice(stk_code, 0, 3)".into()),
    ];

    let assembled = assemble_no_foreign(&spec, Some(d(2024, 12, 31)), None).unwrap();
    assert_eq!(assembled.avail_dates, vec!["2024-12-30", "2024-12-31"]);
    assert_eq!(assembled.avail_symbols, vec!["110043.SH"]);
    assert_eq!(
        assembled.calendar_dates,
        vec![d(2024, 12, 30), d(2024, 12, 31)]
    );

    let t = &assembled.table;
    assert_eq!(t.num_rows(), 2);
    // TableJoin keep="last" -> 1.25 on 2024-12-30, 1.5 on 2024-12-31
    assert_eq!(f64_vec(t, "adj_factor"), vec![Some(1.25), Some(1.5)]);
    assert_eq!(
        str_vec(t, "adj_note"),
        vec![Some("latest".into()), Some("ok".into())]
    );
    // StaticJoin keep="last" -> CB / 600000.SH
    assert_eq!(
        str_vec(t, "cb_type"),
        vec![Some("CB".into()), Some("CB".into())]
    );
    assert_eq!(
        str_vec(t, "stk_board"),
        vec![Some("600".into()), Some("600".into())]
    );
    // AsofJoin mapped Sunday 2024-12-29 -> Monday 2024-12-30, future 2025-01-02 did NOT leak!
    assert_eq!(f64_vec(t, "pit_remain_size"), vec![Some(8.0), Some(8.0)]);
    // EventTriggerJoin: 2025-01-02 call did NOT leak
    assert_eq!(f64_vec(t, "is_called"), vec![Some(0.0), Some(0.0)]);
    // EventCountJoin: 1 suspension on day 0, 2 on day 1
    assert_eq!(f64_vec(t, "susp_20d"), vec![Some(1.0), Some(2.0)]);
    // IntervalJoin: 0.0 on 2024-12-30, 1.0 on 2024-12-31 (future end_date clamped), payload projected!
    assert_eq!(f64_vec(t, "is_st"), vec![Some(0.0), Some(1.0)]);
    assert_eq!(str_vec(t, "st_label"), vec![None, Some("*ST测试".into())]);
    // DateAsofJoin + interp_curve: yield filtered to 国债 (y_1y=2.0, y_5y=3.0)
    assert_eq!(f64_vec(t, "y_1y"), vec![Some(2.0), Some(2.0)]);
    let rf = f64_vec(t, "rf");
    assert!(rf[0].unwrap() >= 0.02 && rf[0].unwrap() <= 0.03);
    assert_eq!(f64_vec(t, "listed_td_cnt"), vec![Some(1.0), Some(2.0)]);
}

#[test]
fn test_asof_freshness_and_event_count_sliding_window() {
    let dates = [
        d(2024, 1, 2),
        d(2024, 1, 3),
        d(2024, 1, 4),
        d(2024, 1, 5),
        d(2024, 1, 8),
    ];
    let prim_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Date32, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
        ])),
        vec![
            Arc::new(Date32Array::from(
                dates
                    .iter()
                    .map(|&x| naive_date_to_epoch_days(x))
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(vec!["A"; 5])),
            Arc::new(Float64Array::from(vec![10.0, 11.0, 12.0, 13.0, 14.0])),
        ],
    )
    .unwrap();

    // AsofJoin with freshness_days=2: event on 2024-01-02 valid on Jan 2,3,4; stale on Jan 5,8!
    let ev_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("ann_date", DataType::Utf8, false),
            Field::new("eps", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["A"])),
            Arc::new(StringArray::from(vec!["20240102"])),
            Arc::new(Float64Array::from(vec![42.0])),
        ],
    )
    .unwrap();

    // EventCountJoin with window_td=2: events on Jan 2 and Jan 4 -> counts [1, 1, 1, 1, 0]
    let cnt_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["A", "A"])),
            Arc::new(StringArray::from(vec!["20240102", "20240104"])),
        ],
    )
    .unwrap();

    // DateAsofJoin with freshness_days=1: macro point on Jan 2 -> valid Jan 2, 3; stale Jan 4, 5, 8
    let macro_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("rate", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["20240102"])),
            Arc::new(Float64Array::from(vec![2.5])),
        ],
    )
    .unwrap();

    let mut asof = AsofJoin::new(ev_batch);
    asof.freshness_days = Some(2);
    asof.fields = Some(vec!["eps".into()]);

    let mut ec = EventCountJoin::new(cnt_batch);
    ec.window_td = 2;
    ec.alias = "cnt2".into();

    let mut dasof = DateAsofJoin::new(macro_batch);
    dasof.freshness_days = Some(1);
    dasof.fields = Some(vec!["rate".into()]);

    let mut spec = DataSpec::new(prim_batch);
    spec.joins = vec![asof.into(), ec.into(), dasof.into()];

    let out = assemble_no_foreign(&spec, Some(d(2024, 1, 8)), None).unwrap();
    assert_eq!(
        f64_vec(&out.table, "eps"),
        vec![Some(42.0), Some(42.0), Some(42.0), None, None]
    );
    assert_eq!(
        f64_vec(&out.table, "cnt2"),
        vec![Some(1.0), Some(1.0), Some(1.0), Some(1.0), Some(0.0)]
    );
    assert_eq!(
        f64_vec(&out.table, "rate"),
        vec![Some(2.5), Some(2.5), None, None, None]
    );
}

// ---------------------------------------------------------------------------
// 2. All 45 Stage-1 DSL Operators + AF-036 Date Comparisons
// ---------------------------------------------------------------------------

#[test]
fn test_all_45_stage1_dsl_ops_and_symbol_isolation() {
    // 2 symbols x 3 dates, already sorted by (ts_code, trade_date)
    let dates = [d(2024, 1, 2), d(2024, 1, 3), d(2024, 1, 4)];
    let cal_i32: Vec<i32> = dates.iter().map(|&x| naive_date_to_epoch_days(x)).collect();

    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("list_date", DataType::Utf8, false),
            Field::new("a", DataType::Float64, true),
            Field::new("b", DataType::Float64, true),
            Field::new("y1", DataType::Float64, false),
            Field::new("y5", DataType::Float64, false),
            Field::new("tenor", DataType::Float64, true),
            Field::new("k1", DataType::Float64, false),
            Field::new("k2", DataType::Float64, false),
            Field::new("tag", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "600000.SH",
                "600000.SH",
                "600000.SH",
                "300001.SZ",
                "300001.SZ",
                "300001.SZ",
            ])),
            Arc::new(StringArray::from(vec![
                "20240102", "20240103", "20240104", "20240102", "20240103", "20240104",
            ])),
            Arc::new(StringArray::from(vec![
                "20240102", "20240102", "20240102", "20240103", "20240103", "20240103",
            ])),
            Arc::new(Float64Array::from(vec![
                Some(4.0),
                None,
                Some(-9.0),
                Some(16.0),
                Some(f64::NAN),
                Some(25.0),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(2.0),
                Some(0.0),
                Some(3.0),
                Some(4.0),
                Some(5.0),
                None,
            ])),
            Arc::new(Float64Array::from(vec![2.0; 6])),
            Arc::new(Float64Array::from(vec![3.0; 6])),
            Arc::new(Float64Array::from(vec![
                Some(3.0),
                Some(0.5),
                Some(8.0),
                Some(1.0),
                Some(5.0),
                None,
            ])),
            Arc::new(Float64Array::from(vec![1.0; 6])),
            Arc::new(Float64Array::from(vec![5.0; 6])),
            Arc::new(StringArray::from(vec![
                Some("CB_Alpha"),
                Some("EB_Beta"),
                None,
                Some("CB_Gamma"),
                Some("ST_Delta"),
                Some("CB_Zeta"),
            ])),
        ],
    )
    .unwrap();

    let tbl = DataTable::from_record_batch(&batch).unwrap();
    let parsed_dates = tbl.column("trade_date").unwrap().to_date32();
    let ctx = DslEvalContext {
        key_col: Some("ts_code"),
        date_col: Some("trade_date"),
        calendar_dates: &cal_i32,
        pruned_min_date: None,
        sorted_by_key_date: true,
        preparsed_dates: Some(&parsed_dates),
    };

    let run_f = |expr: &str| -> Vec<Option<f64>> {
        let r = eval_dsl(expr, &tbl, &ctx).unwrap_or_else(|e| panic!("expr {expr} failed: {e}"));
        let (v, m) = r.data.to_f64_with_valid();
        (0..v.len())
            .map(|i| (m[i] != 0 && v[i].is_finite()).then_some(v[i]))
            .collect()
    };

    // Arithmetic & math (14 ops): add, sub, mul, div, neg, abs, pow, power, min, max, log, log10, exp, sqrt
    assert_eq!(run_f("add(a, b)")[0], Some(6.0));
    assert_eq!(run_f("sub(a, b)")[0], Some(2.0));
    assert_eq!(run_f("mul(a, b)")[0], Some(8.0));
    assert_eq!(run_f("div(a, b)")[0], Some(2.0));
    assert_eq!(run_f("div(10.0, b)")[1], None); // div by 0 -> null
    assert_eq!(run_f("neg(a)")[2], Some(9.0));
    assert_eq!(run_f("abs(a)")[2], Some(9.0));
    assert_eq!(run_f("pow(a, b)")[0], Some(16.0));
    assert_eq!(run_f("power(b, 3)")[0], Some(8.0));
    assert_eq!(run_f("min(a, b)")[1], Some(0.0)); // horizontal min ignores null a[1]
    assert_eq!(run_f("max(a, b)")[5], Some(25.0)); // horizontal max ignores null b[5]
    assert_close(run_f("log(a)")[0], 4.0_f64.ln(), 1e-12);
    assert_eq!(run_f("log(a)")[2], None); // log(-9) -> null
    assert_close(run_f("log10(100.0)")[0], 2.0, 1e-12);
    assert_close(run_f("exp(1.0)")[0], std::f64::consts::E, 1e-12);
    assert_eq!(run_f("exp(800.0)")[0], None); // > 709 -> null
    assert_eq!(run_f("sqrt(a)")[0], Some(2.0));
    assert_eq!(run_f("sqrt(a)")[2], None); // sqrt(-9) -> null

    // Comparisons & logic (9 ops): gt, ge, lt, le, eq, ne, and, or, not + infix
    assert_eq!(run_f("gt(a, b)")[0], Some(1.0));
    assert_eq!(run_f("ge(a, 4.0)")[0], Some(1.0));
    assert_eq!(run_f("lt(a, 0)")[2], Some(1.0));
    assert_eq!(run_f("le(b, 0)")[1], Some(1.0));
    assert_eq!(run_f("eq(a, 4.0)")[0], Some(1.0));
    assert_eq!(run_f("ne(a, 4.0)")[2], Some(1.0));
    assert_eq!(run_f("ne(a, 4.0)")[1], Some(0.0)); // null comparison -> false
    assert_eq!(run_f("and(gt(a, 0), gt(b, 0), lt(b, 10))")[0], Some(1.0));
    assert_eq!(run_f("or(lt(a, 0), eq(b, 0))")[1], Some(1.0));
    assert_eq!(run_f("not(gt(a, 0))")[2], Some(1.0));
    assert_eq!(run_f("(a + b) * 2 - 1 > 10 & ~(b == 0)")[0], Some(1.0));

    // Null & conditional (9 ops): is_nan, isnan, is_finite, isfinite, where, if_else, if, fill_nan, coalesce
    assert_eq!(run_f("is_nan(a)")[1], Some(1.0));
    assert_eq!(run_f("isnan(a)")[4], Some(1.0));
    assert_eq!(run_f("is_finite(a)")[0], Some(1.0));
    assert_eq!(run_f("isfinite(a)")[4], Some(0.0));
    assert_eq!(run_f("where(gt(a, 0), a, 99.0)")[2], Some(99.0));
    assert_eq!(run_f("if_else(gt(a, 0), a, -1.0)")[1], Some(-1.0));
    assert_eq!(run_f("if(gt(a, 0), 10.0, 20.0)")[0], Some(10.0));
    assert_eq!(run_f("fill_nan(a, 77.0)")[4], Some(77.0));
    assert_eq!(run_f("coalesce(a, b, 55.0)")[1], Some(0.0));
    assert_eq!(run_f("coalesce(nan, a, 55.0)")[4], Some(55.0));

    // String ops (6 ops): eq_str, in_str, startswith, endswith, contains_str, str_slice
    assert_eq!(run_f("eq_str(tag, 'CB_Alpha')")[0], Some(1.0));
    assert_eq!(run_f("eq_str(tag, 'CB_Alpha')")[2], Some(0.0)); // null -> false
    assert_eq!(run_f("in_str(tag, 'CB_Alpha', 'EB_Beta')")[1], Some(1.0));
    assert_eq!(run_f("startswith(symbol, '300')")[3], Some(1.0)); // symbol alias -> ts_code
    assert_eq!(run_f("endswith(symbol, '.SH')")[0], Some(1.0));
    assert_eq!(run_f("contains_str(tag, 'ST')")[4], Some(1.0));
    let sliced = eval_dsl("str_slice(ts_code, 0, 3)", &tbl, &ctx).unwrap();
    let s_arr = sliced.data.to_str_array();
    assert_eq!(s_arr.value(0), "600");
    assert_eq!(s_arr.value(3), "300");
    let neg_slice = eval_dsl("str_slice(ts_code, -2, 2)", &tbl, &ctx).unwrap();
    assert_eq!(neg_slice.data.to_str_array().value(0), "SH");
    assert_eq!(neg_slice.data.to_str_array().value(3), "SZ");

    // Date & calendar ops (4 ops): calendar_days_between, trading_days_between, trading_days_since, bar_index_since_listing
    assert_eq!(
        run_f("calendar_days_between(list_date, trade_date)"),
        vec![
            Some(0.0),
            Some(1.0),
            Some(2.0),
            Some(-1.0),
            Some(0.0),
            Some(1.0)
        ]
    );
    assert_eq!(
        run_f("trading_days_between(list_date, trade_date)"),
        vec![
            Some(0.0),
            Some(1.0),
            Some(2.0),
            Some(-1.0),
            Some(0.0),
            Some(1.0)
        ]
    );
    assert_eq!(
        run_f("trading_days_since(list_date)"),
        vec![
            Some(1.0),
            Some(2.0),
            Some(3.0),
            Some(0.0),
            Some(1.0),
            Some(2.0)
        ]
    );
    assert_eq!(
        run_f("bar_index_since_listing()"),
        vec![
            Some(1.0),
            Some(2.0),
            Some(3.0),
            Some(1.0),
            Some(2.0),
            Some(3.0)
        ]
    );

    // interp_curve (constant knots + row-varying knots + clamping + fallback)
    let rf = run_f("interp_curve(tenor, 1.0, y1, 5.0, y5)");
    assert_close(rf[0], 2.5, 1e-12); // midpoint
    assert_close(rf[1], 2.0, 1e-12); // clamped low
    assert_close(rf[2], 3.0, 1e-12); // clamped high
    assert_eq!(rf[5], None);
    let rf_fb = run_f("interp_curve(tenor, 1.0, y1, 5.0, y5, 2.75)");
    assert_close(rf_fb[5], 2.75, 1e-12);
    let rf_var = run_f("interp_curve(tenor, k1, y1, k2, y5, 2.75)");
    assert_close(rf_var[0], 2.5, 1e-12);
    assert_close(rf_var[5], 2.75, 1e-12);

    // Per-symbol causal ffill & ts_delay (strictly isolated across symbol boundary!)
    assert_eq!(
        run_f("ffill(a)"),
        vec![
            Some(4.0),
            Some(4.0), // ffilled from row 0 of 600000.SH
            Some(-9.0),
            Some(16.0),
            Some(16.0), // ffilled from row 3 of 300001.SZ (NOT leaked from 600000.SH!)
            Some(25.0),
        ]
    );
    assert_eq!(
        run_f("ts_delay(a, 1)"),
        vec![
            None,
            Some(4.0),
            None,
            None, // row 3 is first row of 300001.SZ -> MUST be None, never -9.0 from 600000.SH!
            Some(16.0),
            None, // row 4 was NaN
        ]
    );
}

#[test]
fn test_af036_date_vs_literal_comparisons_and_errors() {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["20210531", "20210601", "20210602"])),
            Arc::new(StringArray::from(vec!["110043.SH"; 3])),
            Arc::new(Float64Array::from(vec![100.0, 101.0, 102.0])),
        ],
    )
    .unwrap();

    let mut spec = DataSpec::new(batch.clone());
    spec.row_filter = Some("ge(trade_date, '20210601')".into());
    spec.derived = vec![
        ("post_iso".into(), "ge(trade_date, '2021-06-02')".into()),
        ("post_int".into(), "ge(trade_date, 20210602)".into()),
        ("rev_cmp".into(), "lt('2021-06-01', trade_date)".into()),
        ("infix_cmp".into(), "trade_date >= '2021-06-02'".into()),
        (
            "days_to_ref".into(),
            "calendar_days_between(trade_date, '2021-06-05')".into(),
        ),
    ];

    let out = assemble_no_foreign(&spec, Some(d(2021, 6, 2)), None).unwrap();
    assert_eq!(out.avail_dates, vec!["2021-06-01", "2021-06-02"]);
    for col in ["post_iso", "post_int", "rev_cmp", "infix_cmp"] {
        assert_eq!(f64_vec(&out.table, col), vec![Some(0.0), Some(1.0)]);
    }
    assert_eq!(
        f64_vec(&out.table, "days_to_ref"),
        vec![Some(4.0), Some(3.0)]
    );

    // Invalid string date literal fails closed with clear message
    let mut bad_str = DataSpec::new(batch.clone());
    bad_str.row_filter = Some("ge(trade_date, 'not-a-date')".into());
    let err = assemble_no_foreign(&bad_str, Some(d(2021, 6, 2)), None).unwrap_err();
    assert!(
        err.to_string().contains("invalid date literal"),
        "unexpected error: {err}"
    );

    // Invalid non-integer numeric date literal fails closed
    let mut bad_num = DataSpec::new(batch);
    bad_num.row_filter = Some("ge(trade_date, 123.45)".into());
    let err2 = assemble_no_foreign(&bad_num, Some(d(2021, 6, 2)), None).unwrap_err();
    assert!(
        err2.to_string().contains("invalid numeric date literal"),
        "unexpected error: {err2}"
    );
}

// ---------------------------------------------------------------------------
// 3. Causal sanitize_adj_factor (ffill_or_one vs strict)
// ---------------------------------------------------------------------------

#[test]
fn test_sanitize_adj_factor_ffill_or_one_and_strict() {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("adj_factor", DataType::Float64, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "20240102", "20240103", "20240104", "20240102", "20240103", "20240104",
            ])),
            Arc::new(StringArray::from(vec![
                "600000.SH",
                "600000.SH",
                "600000.SH",
                "600001.SH",
                "600001.SH",
                "600001.SH",
            ])),
            // 600000.SH: [2.0, null, 0.0] -> [2.0, 2.0, 2.0]
            // 600001.SH: [null, 1.5, NaN] -> [1.0, 1.5, 1.5]
            Arc::new(Float64Array::from(vec![
                Some(2.0),
                None,
                Some(0.0),
                None,
                Some(1.5),
                Some(f64::NAN),
            ])),
        ],
    )
    .unwrap();

    // ffill_or_one
    let mut tbl = DataTable::from_record_batch(&batch).unwrap();
    sanitize_adj_factor(&mut tbl, "ts_code", SanitizeAdjFactor::FfillOrOne).unwrap();
    assert_eq!(
        f64_vec(&tbl, "adj_factor"),
        vec![
            Some(2.0),
            Some(2.0),
            Some(2.0),
            Some(1.0),
            Some(1.5),
            Some(1.5),
        ]
    );

    // strict rejects invalid adj_factor
    let mut tbl_strict = DataTable::from_record_batch(&batch).unwrap();
    let err =
        sanitize_adj_factor(&mut tbl_strict, "ts_code", SanitizeAdjFactor::Strict).unwrap_err();
    assert!(
        err.to_string().contains("invalid adj_factor"),
        "unexpected error: {err}"
    );
    // strict passes on already-sanitized table
    sanitize_adj_factor(&mut tbl, "ts_code", SanitizeAdjFactor::Strict).unwrap();
}

// ---------------------------------------------------------------------------
// 4. Hive Partition Pruning + bar_index_since_listing Offset + Schema Unification
// ---------------------------------------------------------------------------

#[test]
fn test_hive_pruning_bar_index_offset_and_schema_unification() {
    let dir = tempdir().unwrap();
    let p = dir.path();
    let hive_root = p.join("stk_hive");

    let dates_2020 = [
        ("20200102", d(2020, 1, 2)),
        ("20200103", d(2020, 1, 3)),
        ("20200106", d(2020, 1, 6)),
    ];
    let dates_2024 = [
        ("20240102", d(2024, 1, 2)),
        ("20240103", d(2024, 1, 3)),
        ("20240104", d(2024, 1, 4)),
    ];

    // Write 2020 partitions (schema uses Float32 + NullArray for extra_col)
    for (ds, _) in &dates_2020 {
        let part = hive_root.join("year=2020").join(format!("trade_date={ds}"));
        let b = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("close", DataType::Float32, false),
                Field::new("extra_col", DataType::Null, true),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["600000.SH"])),
                Arc::new(Float32Array::from(vec![10.0_f32])),
                Arc::new(NullArray::new(1)),
            ],
        )
        .unwrap();
        write_batch_parquet(&part.join("part-0.parquet"), &b);
    }

    // Write 2024 partitions (schema uses Float64 + Int64 for extra_col; NO trade_date inside file!)
    for (idx, (ds, _)) in dates_2024.iter().enumerate() {
        let part = hive_root.join("year=2024").join(format!("trade_date={ds}"));
        let b = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("close", DataType::Float64, false),
                Field::new("extra_col", DataType::Int64, true),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["600000.SH", "600001.SH"])),
                Arc::new(Float64Array::from(vec![
                    20.0 + idx as f64,
                    30.0 + idx as f64,
                ])),
                Arc::new(Int64Array::from(vec![Some(100 + idx as i64), None])),
            ],
        )
        .unwrap();
        write_batch_parquet(&part.join("part-0.parquet"), &b);
    }

    // Verify Hive pruning skips year=2020 completely when min_date=2024-01-02
    let (pruned, is_hive) =
        resolve_source_files(&hive_root, Some(d(2024, 1, 3)), Some(d(2024, 1, 2)), None).unwrap();
    assert!(is_hive);
    assert_eq!(pruned.len(), 2);
    assert!(
        pruned
            .iter()
            .all(|f| !f.to_string_lossy().contains("year=2020"))
    );

    // Verify schema unification when loading both 2020 (Float32+Null) and 2024 (Float64+Int64)
    let unified =
        load_table_raw(&TableSource::new(&hive_root), None, None, None, None, None).unwrap();
    assert_eq!(unified.num_rows(), 3 + 6);
    assert!(unified.has_column("trade_date")); // injected from Hive path!
    assert!(unified.has_column("year"));

    // Verify bar_index_since_listing() stays EXACT with Hive pruning + Tushare cal_date calendar!
    let all_cal_ints: Vec<i64> = vec![20200102, 20200103, 20200106, 20240102, 20240103, 20240104];
    let cal_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("exchange", DataType::Utf8, false),
            Field::new("cal_date", DataType::Int64, false),
            Field::new("is_open", DataType::Int64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["SSE"; all_cal_ints.len()])),
            Arc::new(Int64Array::from(all_cal_ints)),
            Arc::new(Int64Array::from(vec![1; 6])),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("trade_cal.parquet"), &cal_batch);
    let loaded_cal =
        load_calendar_dates(&TableSource::new(p.join("trade_cal.parquet")), None).unwrap();
    assert_eq!(loaded_cal.len(), 6);

    let basic_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("list_date", DataType::Utf8, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["600000.SH", "600001.SH"])),
            Arc::new(StringArray::from(vec!["20200102", "20240102"])),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("basic.parquet"), &basic_batch);

    let mut stat_j = StaticJoin::new(p.join("basic.parquet"));
    stat_j.fields = Some(vec!["list_date".into()]);

    let mut spec = DataSpec::new(&hive_root);
    spec.calendar = Some(TableSource::new(p.join("trade_cal.parquet")));
    spec.joins = vec![stat_j.into()];
    spec.derived = vec![("listed_td_cnt".into(), "bar_index_since_listing()".into())];

    assert_eq!(
        compute_safe_primary_min_date(&spec, Some(d(2024, 1, 2))),
        Some(d(2024, 1, 2))
    );

    // Pruned assembly (only reads 2024 partitions!) vs unpruned full-history assembly
    let pruned_out = assemble_no_foreign(&spec, Some(d(2024, 1, 4)), Some(d(2024, 1, 2))).unwrap();
    // 600000.SH listed 2020-01-02 (3 trading days in 2020) -> 2024 bars are [4, 5, 6]!
    // 600001.SH listed 2024-01-02 -> 2024 bars are [1, 2, 3]!
    assert_eq!(
        f64_vec(&pruned_out.table, "listed_td_cnt"),
        vec![
            Some(4.0),
            Some(5.0),
            Some(6.0),
            Some(1.0),
            Some(2.0),
            Some(3.0),
        ]
    );
}

// ---------------------------------------------------------------------------
// 5. Partition Derived Expressions, ForeignAsset Analysis, Fingerprints & Cache
// ---------------------------------------------------------------------------

#[test]
fn test_partition_derived_fingerprints_and_atomic_cache() {
    let dir = tempdir().unwrap();
    let p = dir.path();

    let prim_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("conv_val", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["20240102", "20240103"])),
            Arc::new(StringArray::from(vec!["110043.SH", "110043.SH"])),
            Arc::new(Float64Array::from(vec![100.0, 102.0])),
            Arc::new(Float64Array::from(vec![95.0, 96.0])),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("cb.parquet"), &prim_batch);

    let stk_spec = DataSpec::new(p.join("cb.parquet"));
    let mut fa = ForeignAsset::new(stk_spec);
    fa.project_fields = Some(vec![
        ("stk_close".into(), "close".into()),
        ("stk_vol".into(), "ts_std(close, 60, 40)".into()),
    ]);
    fa.project_universes = Some(vec!["u_top".into()]);

    let mut fa_map = BTreeMap::new();
    fa_map.insert("underlying".to_string(), fa.clone());

    let derived = vec![
        ("listed_td".into(), "bar_index_since_listing()".into()),
        (
            "conv_price".into(),
            "div(mul(100.0, stk_close), conv_val)".into(),
        ),
        (
            "conv_prem".into(),
            "sub(div(close, conv_price), 1.0)".into(),
        ),
        (
            "in_u".into(),
            "where(underlying.in_universe('u_top'), 1.0, 0.0)".into(),
        ),
    ];
    let (pre, post) = partition_derived_expressions(&derived, &fa_map, None);
    assert_eq!(pre.len(), 1);
    assert_eq!(pre[0].0, "listed_td");
    assert_eq!(
        post.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(),
        vec!["conv_price", "conv_prem", "in_u"]
    );

    // Dot-syntax AST lowering check
    let ast_ns = parse_dsl("underlying.stk_close").unwrap();
    assert_eq!(
        ast_ns,
        alfars_data::panel::dataspec::DslAst::Col("__fa__underlying__stk_close".into())
    );
    let ast_u = parse_dsl("underlying.in_universe('u_top')").unwrap();
    assert_eq!(
        ast_u,
        alfars_data::panel::dataspec::DslAst::Col("__fa_univ__underlying__u_top".into())
    );

    // ForeignAsset lookback inference & full-market detection & column slimming
    assert_eq!(infer_foreign_asset_lookback_td(&fa), 60);
    assert!(!foreign_asset_needs_full_market(&fa));
    let mut fa_cs = fa.clone();
    fa_cs.project_fields = Some(vec![("rk".into(), "cs_rank_pct(close)".into())]);
    assert!(foreign_asset_needs_full_market(&fa_cs));

    let df_cols: Vec<String> = vec![
        "ts_code".into(),
        "trade_date".into(),
        "close".into(),
        "adj_factor".into(),
        "unused_col".into(),
    ];
    let slim = slim_source_columns(
        &df_cols,
        "ts_code",
        "trade_date",
        &["ts_mean(close, 10)".into()],
        &DataSpec::new(p.join("cb.parquet")),
    );
    assert_eq!(slim, vec!["ts_code", "trade_date", "close", "adj_factor"]);

    // Deterministic UniverseSpec & DataSpec fingerprints & cache key
    let u1 = UniverseSpec::try_new("U0", "gt(close, 10)", None, Some("desc".into())).unwrap();
    let u2 = UniverseSpec::from_json(&u1.to_json(true).unwrap()).unwrap();
    assert_eq!(u1, u2);
    assert_eq!(u1.fingerprint(), u2.fingerprint());
    assert_eq!(u1.fingerprint().len(), 16);

    let mut spec = DataSpec::new(p.join("cb.parquet"));
    spec.universes = vec![u1];
    spec.derived = vec![("double_close".into(), "mul(close, 2.0)".into())];
    let fp1 = spec.fingerprint();
    let fp2 = spec.fingerprint();
    assert_eq!(fp1, fp2);
    assert_eq!(fp1.len(), 16);

    let ck1 = compute_dataspec_cache_key(&spec, Some(d(2024, 1, 3)), None, None, None).unwrap();
    let ck2 = compute_dataspec_cache_key(&spec, Some(d(2024, 1, 3)), None, None, None).unwrap();
    assert_eq!(ck1, ck2);
    assert_eq!(ck1.len(), 24);
    let ck_diff = compute_dataspec_cache_key(&spec, Some(d(2024, 1, 2)), None, None, None).unwrap();
    assert_ne!(ck1, ck_diff);

    // Stage1 -> inject synthetic foreign column -> apply_post_derived_and_finalize -> cache round-trip
    let mut spec_post = DataSpec::new(p.join("cb.parquet"));
    spec_post.post_derived = vec![(
        "conv_price".into(),
        "div(mul(100.0, stk_close), conv_val)".into(),
    )];
    let mut s1 = assemble_stage1_primary(&spec_post, Some(d(2024, 1, 3)), None).unwrap();
    s1.table
        .set_column("stk_close", ColumnData::f64_non_null(vec![19.0, 24.0]))
        .unwrap();
    let finalized = apply_post_derived_and_finalize(s1, &spec_post).unwrap();
    assert_eq!(
        f64_vec(&finalized.table, "conv_price"),
        vec![Some(20.0), Some(25.0)]
    );

    // Atomic disk cache write & read + Arrow IPC round-trip
    let cache_dir = p.join("cache");
    assert!(read_cached_view(&cache_dir, &ck1).unwrap().is_none());
    let (pq_path, _) = write_cached_view_atomic(&cache_dir, &ck1, &finalized, false).unwrap();
    let (hit_pq, hit_meta) = read_cached_view(&cache_dir, &ck1).unwrap().unwrap();
    assert_eq!(hit_pq, pq_path);
    assert_eq!(hit_meta.dates, vec!["2024-01-02", "2024-01-03"]);
    assert_eq!(hit_meta.symbols, vec!["110043.SH"]);

    let ipc_path = p.join("cache/view.arrow");
    write_table_ipc(&finalized.table, &ipc_path).unwrap();
    let ipc_back = read_table_ipc(&ipc_path).unwrap();
    assert_eq!(ipc_back.num_rows(), 2);
    assert_eq!(
        f64_vec(&ipc_back, "conv_price"),
        vec![Some(20.0), Some(25.0)]
    );
}

#[test]
fn test_dense_parallel_joins_55k_rows_exact_parity() {
    let dir = tempdir().unwrap();
    let p = dir.path();

    // Synthetic 250 symbols x 220 trading days = 55,000 rows (> 50k dense threshold)
    let n_syms = 250usize;
    let n_days = 220usize;
    let mut dates = Vec::with_capacity(n_days);
    let mut cur = d(2023, 1, 2);
    while dates.len() < n_days {
        use chrono::Datelike;
        if cur.weekday().num_days_from_monday() < 5 {
            dates.push(cur);
        }
        cur = cur.succ_opt().unwrap();
    }
    let syms: Vec<String> = (0..n_syms)
        .map(|i| format!("{:06}.SH", 600000 + i))
        .collect();

    let total = n_syms * n_days;
    let mut td_vec = Vec::with_capacity(total);
    let mut sc_vec = Vec::with_capacity(total);
    let mut cl_vec = Vec::with_capacity(total);
    let mut af_vec = Vec::with_capacity(total);
    for (si, sym) in syms.iter().enumerate() {
        for (di, dt) in dates.iter().enumerate() {
            td_vec.push(naive_date_to_epoch_days(*dt));
            sc_vec.push(sym.as_str());
            cl_vec.push(10.0 + si as f64 * 0.1 + di as f64 * 0.01);
            af_vec.push(1.0 + (si % 5) as f64 * 0.5);
        }
    }

    let prim_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Date32, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
        ])),
        vec![
            Arc::new(Date32Array::from(td_vec.clone())),
            Arc::new(StringArray::from(sc_vec.clone())),
            Arc::new(Float64Array::from(cl_vec)),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("prim.parquet"), &prim_batch);

    let af_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Date32, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("adj_factor", DataType::Float64, false),
        ])),
        vec![
            Arc::new(Date32Array::from(td_vec)),
            Arc::new(StringArray::from(sc_vec)),
            Arc::new(Float64Array::from(af_vec)),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("af.parquet"), &af_batch);

    let basic_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("board", DataType::Utf8, false),
        ])),
        vec![
            Arc::new(StringArray::from(
                syms.iter().map(String::as_str).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(vec!["MAIN"; n_syms])),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("basic.parquet"), &basic_batch);

    // ST interval on sym[0] for days [50..=100]
    let iv_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("start_date", DataType::Date32, false),
            Field::new("end_date", DataType::Date32, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![syms[0].as_str()])),
            Arc::new(Date32Array::from(vec![naive_date_to_epoch_days(dates[50])])),
            Arc::new(Date32Array::from(vec![naive_date_to_epoch_days(
                dates[100],
            )])),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("iv.parquet"), &iv_batch);

    // 3 suspension events on sym[1] at days 10, 11, 12
    let susp_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Date32, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![syms[1].as_str(); 3])),
            Arc::new(Date32Array::from(vec![
                naive_date_to_epoch_days(dates[10]),
                naive_date_to_epoch_days(dates[11]),
                naive_date_to_epoch_days(dates[12]),
            ])),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("susp.parquet"), &susp_batch);

    let mut tj = TableJoin::new(p.join("af.parquet"));
    tj.fields = Some(vec!["adj_factor".into()]);
    let mut sj = StaticJoin::new(p.join("basic.parquet"));
    sj.fields = Some(vec!["board".into()]);
    let mut ij = IntervalJoin::new(p.join("iv.parquet"));
    ij.alias = "is_st".into();
    let mut ej = EventCountJoin::new(p.join("susp.parquet"));
    ej.window_td = 5;
    ej.alias = "susp_5d".into();

    let mut spec = DataSpec::new(p.join("prim.parquet"));
    spec.joins = vec![tj.into(), sj.into(), ij.into(), ej.into()];

    let assembled = assemble_no_foreign(&spec, Some(*dates.last().unwrap()), None).unwrap();
    assert_eq!(assembled.table.num_rows(), total);

    let is_st = f64_vec(&assembled.table, "is_st");
    let susp = f64_vec(&assembled.table, "susp_5d");
    let af = f64_vec(&assembled.table, "adj_factor");
    // sym[0] occupies rows 0..n_days
    assert_eq!(is_st[49], Some(0.0));
    assert_eq!(is_st[50], Some(1.0));
    assert_eq!(is_st[100], Some(1.0));
    assert_eq!(is_st[101], Some(0.0));
    assert_eq!(af[0], Some(1.0));
    // sym[1] occupies rows n_days..2*n_days
    let off = n_days;
    assert_eq!(af[off], Some(1.5));
    assert_eq!(susp[off + 9], Some(0.0));
    assert_eq!(susp[off + 10], Some(1.0));
    assert_eq!(susp[off + 12], Some(3.0));
    assert_eq!(susp[off + 15], Some(2.0)); // day 10 rolled out of 5-day window (11..=15)
    assert_eq!(susp[off + 17], Some(0.0)); // all rolled out
}

#[test]
fn write_cached_view_atomic_concurrent_same_key_succeeds_without_corruption() {
    use std::path::PathBuf;
    use std::sync::Barrier;

    let dir = tempdir().unwrap();
    let cache_dir = dir.path().join("cache");
    let cache_key = "concurrent_same_key_test";

    let d1 = d(2024, 1, 2);
    let d2 = d(2024, 1, 3);
    let table = DataTable::try_new(vec![
        (
            "trade_date".into(),
            ColumnData::Date32 {
                values: vec![naive_date_to_epoch_days(d1), naive_date_to_epoch_days(d2)],
                valid: None,
            },
        ),
        (
            "ts_code".into(),
            ColumnData::Str(StringArray::from(vec!["000001.SZ", "000001.SZ"])),
        ),
        ("close".into(), ColumnData::f64_non_null(vec![10.5, 11.25])),
    ])
    .unwrap();
    let assembled = Arc::new(AssembledDataSpec {
        table,
        avail_dates: vec!["2024-01-02".into(), "2024-01-03".into()],
        avail_symbols: vec!["000001.SZ".into()],
        calendar_dates: vec![d1, d2],
    });

    let threads = 8usize;
    let rounds = 10usize;
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let dir_c = cache_dir.clone();
        let asm_c = Arc::clone(&assembled);
        let bar_c = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            bar_c.wait();
            for _ in 0..rounds {
                let (pq, cal) = write_cached_view_atomic(&dir_c, cache_key, &asm_c, true).unwrap();
                assert!(pq.is_file());
                assert!(cal.as_ref().is_some_and(|p| p.is_file()));
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let (hit_pq, meta) = read_cached_view(&cache_dir, cache_key).unwrap().unwrap();
    assert_eq!(meta.dates, vec!["2024-01-02", "2024-01-03"]);
    assert_eq!(meta.symbols, vec!["000001.SZ"]);
    let loaded = load_cached_table(&hit_pq).unwrap();
    assert_eq!(loaded.num_rows(), 2);
    assert_eq!(f64_vec(&loaded, "close"), vec![Some(10.5), Some(11.25)]);
    let cal_path = PathBuf::from(meta.calendar_path.expect("calendar path recorded"));
    let cal_tbl = load_cached_table(&cal_path).unwrap();
    assert_eq!(cal_tbl.num_rows(), 2);

    let leftover_tmps: Vec<_> = std::fs::read_dir(&cache_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.contains(".tmp."))
        .collect();
    assert!(
        leftover_tmps.is_empty(),
        "unexpected leftover temp files: {leftover_tmps:?}"
    );
}
