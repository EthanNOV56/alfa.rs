//! Integration tests for v0.8.0 Stage-1 `DataSpec` features and PIT fixes (L1):
//! - AF-038: `TableSource` glob patterns, explicit `SourceRef::Files`, `TableSource.glob`, and `YYYY` pruning
//! - AF-040: In-memory `RecordBatch` `TableJoin`
//! - AF-044: `AsofJoin` / `DateAsofJoin` deterministic `order_by` tie-breaker & truncation invariance
//! - AF-050 / AF-051: Stage-1 DSL `bs_implied_vol` and `bond_ytm` (including Rayon parallel path)
//! - AF-052: `EventCountJoin` forward non-trading-day mapping, dense==sparse parity & PIT causality
//! - AF-053: `EventAggJoin` rolling-window & cumulative event-stream aggregations + freshness
//! - AF-054: Cross-entity `left_on` / `right_on` join keys across all 5 event/interval joins
//! - AF-055: Empty 0-column placeholder parquet + `Null`/`Float64` shards in general & dense `TableJoin`
//!
//! All datasets in this suite are explicitly labeled synthetic mathematical/PIT verification
//! fixtures (never presented as real market validation).

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use alfars_finmath::bs_call_price_and_vega;
use arrow::array::{BooleanArray, Date32Array, Float64Array, Int64Array, NullArray, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use chrono::NaiveDate;
use parquet::arrow::ArrowWriter;
use tempfile::tempdir;

use alfars_data::panel::dataspec::{
    AsofJoin, ColumnData, DataSpec, DataTable, DateAsofJoin, DslEvalContext, EventAggJoin,
    EventCountJoin, EventTriggerJoin, IntervalJoin, SourceRef, TableJoin, TableSource,
    assemble_no_foreign, eval_dsl, fingerprint_source, load_table_raw, naive_date_to_epoch_days,
    resolve_table_source_files,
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

// ---------------------------------------------------------------------------
// AF-038: TableSource glob, file-list, YYYY partition pruning
// ---------------------------------------------------------------------------

#[test]
fn test_af038_glob_file_list_and_yyyy_pruning() {
    let dir = tempdir().unwrap();
    let p = dir.path();

    let make_year_batch = |dates: Vec<&str>, vals: Vec<f64>| {
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("trade_date", DataType::Utf8, false),
                Field::new("mf_val", DataType::Float64, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["000001.SZ"; dates.len()])),
                Arc::new(StringArray::from(dates)),
                Arc::new(Float64Array::from(vals)),
            ],
        )
        .unwrap()
    };

    write_batch_parquet(
        &p.join("moneyflow_2020.parquet"),
        &make_year_batch(vec!["20200601"], vec![20.0]),
    );
    write_batch_parquet(
        &p.join("moneyflow_2021.parquet"),
        &make_year_batch(vec!["20211230", "20220315"], vec![21.0, 21.5]),
    );
    write_batch_parquet(
        &p.join("moneyflow_2022.parquet"),
        &make_year_batch(vec!["20220401", "20220901"], vec![22.0, 22.9]),
    );
    write_batch_parquet(
        &p.join("moneyflow_2023.parquet"),
        &make_year_batch(vec!["20230201"], vec![23.0]),
    );
    // Unrelated file that must be excluded by glob
    write_batch_parquet(
        &p.join("other_2022.parquet"),
        &make_year_batch(vec!["20220402"], vec![999.0]),
    );

    // 1) Glob inside SourceRef::Path + YYYY pruning [min_date.year - 1, cutoff.year]
    let glob_src = TableSource::new(p.join("moneyflow_*.parquet"));
    let resolved = resolve_table_source_files(
        &glob_src,
        Some(d(2022, 6, 30)),
        Some(d(2022, 3, 1)),
        None,
        None,
        false,
    )
    .unwrap();
    let names: Vec<String> = resolved
        .files
        .iter()
        .map(|f| f.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        names,
        vec!["moneyflow_2021.parquet", "moneyflow_2022.parquet"]
    );

    // Row-level date filtering still applies inside retained YYYY shards
    let tbl = load_table_raw(
        &glob_src,
        Some(d(2022, 6, 30)),
        Some(d(2022, 3, 1)),
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(f64_vec(&tbl, "mf_val"), vec![Some(21.5), Some(22.0)]);

    // 2) TableSource.glob filter on directory scan
    let dir_glob_src = TableSource::new(p).with_glob("moneyflow_202[1-2].parquet");
    let resolved_dir =
        resolve_table_source_files(&dir_glob_src, None, None, None, None, false).unwrap();
    let names_dir: Vec<String> = resolved_dir
        .files
        .iter()
        .map(|f| f.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        names_dir,
        vec!["moneyflow_2021.parquet", "moneyflow_2022.parquet"]
    );

    // 3) Zero matches -> clear FileNotFound error; all-pruned-by-cutoff -> empty Ok
    let bad_glob = TableSource::new(p.join("does_not_exist_*.parquet"));
    let err = resolve_table_source_files(&bad_glob, None, None, None, None, false).unwrap_err();
    assert!(
        err.to_string().contains("FileNotFound"),
        "expected FileNotFound error, got {err}"
    );

    let all_pruned =
        resolve_table_source_files(&glob_src, Some(d(2018, 12, 31)), None, None, None, false)
            .unwrap();
    assert!(all_pruned.files.is_empty());

    // 4) Explicit SourceRef::Files (deterministic sorted order + validation + fingerprinting)
    let files_src = TableSource::new(SourceRef::Files(vec![
        p.join("moneyflow_2022.parquet"),
        p.join("moneyflow_2021.parquet"),
    ]));
    let res_files = resolve_table_source_files(&files_src, None, None, None, None, true).unwrap();
    let file_names: Vec<String> = res_files
        .files
        .iter()
        .map(|f| f.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        file_names,
        vec!["moneyflow_2021.parquet", "moneyflow_2022.parquet"]
    );
    assert_eq!(res_files.stats.len(), 2);
    let fp = fingerprint_source(&files_src, None, None, None).unwrap();
    assert_eq!(fp["kind"], "parquet");
    assert_eq!(fp["files"].as_array().unwrap().len(), 2);

    // Missing file in SourceRef::Files -> FileNotFound error
    let missing_files = TableSource::new(SourceRef::Files(vec![
        p.join("moneyflow_2021.parquet"),
        p.join("missing_2029.parquet"),
    ]));
    let err_missing =
        resolve_table_source_files(&missing_files, None, None, None, None, false).unwrap_err();
    assert!(err_missing.to_string().contains("FileNotFound"));

    // Empty file list -> FileNotFound error
    let empty_files = TableSource::new(SourceRef::Files(Vec::new()));
    let err_empty =
        resolve_table_source_files(&empty_files, None, None, None, None, false).unwrap_err();
    assert!(err_empty.to_string().contains("FileNotFound"));

    // 5) Recursive ** glob
    write_batch_parquet(
        &p.join("nested/a/report_rc_2021.parquet"),
        &make_year_batch(vec!["20210501"], vec![101.0]),
    );
    write_batch_parquet(
        &p.join("nested/b/c/report_rc_2022.parquet"),
        &make_year_batch(vec!["20220501"], vec![102.0]),
    );
    let rec_src = TableSource::new(p.join("nested/**/report_rc_*.parquet"));
    let rec_tbl = load_table_raw(&rec_src, None, None, None, None, None).unwrap();
    assert_eq!(f64_vec(&rec_tbl, "mf_val"), vec![Some(101.0), Some(102.0)]);
}

// ---------------------------------------------------------------------------
// AF-040: In-memory RecordBatch TableJoin
// ---------------------------------------------------------------------------

#[test]
fn test_af040_in_memory_table_join() {
    let primary_batch = Arc::new(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("trade_date", DataType::Utf8, false),
                Field::new("close", DataType::Float64, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec![
                    "000001.SZ",
                    "000001.SZ",
                    "000001.SZ",
                ])),
                Arc::new(StringArray::from(vec!["20240102", "20240103", "20240104"])),
                Arc::new(Float64Array::from(vec![10.0, 11.0, 12.0])),
            ],
        )
        .unwrap(),
    );

    let side_batch = Arc::new(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("trade_date", DataType::Utf8, false),
                Field::new("pe", DataType::Float64, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec![
                    "000001.SZ",
                    "000001.SZ",
                    "000001.SZ",
                    "000001.SZ",
                ])),
                Arc::new(StringArray::from(vec![
                    "20240102", "20240102", "20240103", "20240104",
                ])),
                Arc::new(Float64Array::from(vec![8.0, 8.5, 9.0, 99.0])),
            ],
        )
        .unwrap(),
    );

    let mut spec = DataSpec::new(primary_batch);
    spec.joins.push(TableJoin::new(side_batch).into());

    let out_trunc = assemble_no_foreign(&spec, Some(d(2024, 1, 3)), None).unwrap();
    assert_eq!(out_trunc.table.num_rows(), 2);
    // Duplicate key keeps last (8.5), future row 20240104 excluded
    assert_eq!(f64_vec(&out_trunc.table, "pe"), vec![Some(8.5), Some(9.0)]);
}

// ---------------------------------------------------------------------------
// AF-044: AsofJoin & DateAsofJoin deterministic order_by tie-breaker
// ---------------------------------------------------------------------------

#[test]
fn test_af044_asof_order_by_tie_breaker_and_truncation_invariance() {
    let primary_batch = Arc::new(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("trade_date", DataType::Utf8, false),
                Field::new("close", DataType::Float64, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec![
                    "000001.SZ",
                    "000001.SZ",
                    "000001.SZ",
                ])),
                Arc::new(StringArray::from(vec!["20240430", "20240502", "20240510"])),
                Arc::new(Float64Array::from(vec![10.0, 11.0, 12.0])),
            ],
        )
        .unwrap(),
    );

    // Same ann_date=20240430 with multiple (end_date, update_flag) rows in scrambled order,
    // including a null update_flag (nulls-first -> None < Some(0) < Some(1)).
    // Plus a future revision announced on 20240508 for truncation invariance test.
    let make_fin_batch = |order: &[usize]| {
        let ann = ["20240430", "20240430", "20240430", "20240430", "20240508"];
        let end = ["20240331", "20231231", "20240331", "20240331", "20240331"];
        let upd: [Option<i64>; 5] = [Some(0), Some(1), None, Some(1), Some(2)];
        let roe = [12.0, 10.0, 11.0, 15.0, 20.0];

        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("ann_date", DataType::Utf8, false),
                Field::new("end_date", DataType::Utf8, false),
                Field::new("update_flag", DataType::Int64, true),
                Field::new("roe", DataType::Float64, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["000001.SZ"; order.len()])),
                Arc::new(StringArray::from(
                    order.iter().map(|&i| ann[i]).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(
                    order.iter().map(|&i| end[i]).collect::<Vec<_>>(),
                )),
                Arc::new(Int64Array::from(
                    order.iter().map(|&i| upd[i]).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    order.iter().map(|&i| roe[i]).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap()
    };

    let build_spec = |perm: &[usize]| {
        let mut spec = DataSpec::new(primary_batch.clone());
        let mut aj = AsofJoin::new(Arc::new(make_fin_batch(perm)));
        aj.event_date = "ann_date".into();
        aj.fields = Some(vec!["roe".into()]);
        aj.order_by = vec!["end_date".into(), "update_flag".into()];
        spec.joins.push(aj.into());
        spec
    };

    // Permutation invariance across completely different input row orders
    let out_a =
        assemble_no_foreign(&build_spec(&[0, 1, 2, 3, 4]), Some(d(2024, 5, 10)), None).unwrap();
    let out_b =
        assemble_no_foreign(&build_spec(&[3, 2, 1, 0, 4]), Some(d(2024, 5, 10)), None).unwrap();
    // On 20240430 & 20240502: (20240331, Some(1)) => roe=15.0 wins!
    // On 20240510: future ann_date=20240508 => roe=20.0.
    assert_eq!(
        f64_vec(&out_a.table, "roe"),
        vec![Some(15.0), Some(15.0), Some(20.0)]
    );
    assert_eq!(f64_vec(&out_a.table, "roe"), f64_vec(&out_b.table, "roe"));

    // Truncation invariance at cutoff = 2024-05-02
    let out_trunc =
        assemble_no_foreign(&build_spec(&[3, 2, 1, 0, 4]), Some(d(2024, 5, 2)), None).unwrap();
    assert_eq!(
        f64_vec(&out_trunc.table, "roe"),
        vec![Some(15.0), Some(15.0)]
    );

    // DateAsofJoin with F64 + Bool order_by (nulls-first)
    let macro_batch = Arc::new(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("trade_date", DataType::Utf8, false),
                Field::new("rev", DataType::Float64, true),
                Field::new("is_final", DataType::Boolean, true),
                Field::new("rate", DataType::Float64, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["20240430", "20240430", "20240430"])),
                Arc::new(Float64Array::from(vec![Some(2.0), None, Some(2.0)])),
                Arc::new(BooleanArray::from(vec![
                    Some(true),
                    Some(true),
                    Some(false),
                ])),
                Arc::new(Float64Array::from(vec![2.75, 9.99, 2.50])),
            ],
        )
        .unwrap(),
    );
    let mut macro_spec = DataSpec::new(primary_batch);
    let mut daj = DateAsofJoin::new(macro_batch);
    daj.fields = Some(vec!["rate".into()]);
    daj.order_by = vec!["rev".into(), "is_final".into()];
    macro_spec.joins.push(daj.into());
    let macro_out = assemble_no_foreign(&macro_spec, Some(d(2024, 5, 10)), None).unwrap();
    assert_eq!(
        f64_vec(&macro_out.table, "rate"),
        vec![Some(2.75), Some(2.75), Some(2.75)]
    );
}

// ---------------------------------------------------------------------------
// AF-052: EventCountJoin forward non-trading-day mapping + dense/sparse parity
// ---------------------------------------------------------------------------

#[test]
fn test_af052_event_count_weekend_forward_mapping_dense_sparse_parity_and_pit() {
    // Trading calendar: Tue 2024-01-02 .. Fri 2024-01-05, Mon 2024-01-08 .. Fri 2024-01-12
    let cal_dates = vec![
        "20240102", "20240103", "20240104", "20240105", "20240108", "20240109", "20240110",
        "20240111", "20240112",
    ];
    let cal_batch = Arc::new(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "trade_date",
                DataType::Utf8,
                false,
            )])),
            vec![Arc::new(StringArray::from(cal_dates.clone()))],
        )
        .unwrap(),
    );

    // Events for target symbol 000001.SZ:
    // - 20200101 (ancient pre-calendar -> negative offset far away, must NOT collapse to pos 0)
    // - 20231231 (Sunday right before 20240102 -> neg offset -2, causal on 20240102 for window_td=3!)
    // - 20240104 (Thu trading day -> pos 2)
    // - 20240106 (Sat weekend -> MUST map forward to Mon 20240108 pos 4, NOT Fri 20240105!)
    // - 20240107 (Sun weekend -> MUST map forward to Mon 20240108 pos 4!)
    // - 20240113 (Sat strictly after calendar end -> dropped)
    let ev_batch = Arc::new(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("ev_date", DataType::Utf8, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["000001.SZ"; 6])),
                Arc::new(StringArray::from(vec![
                    "20200101", "20231231", "20240104", "20240106", "20240107", "20240113",
                ])),
            ],
        )
        .unwrap(),
    );

    // Sparse panel (1 symbol x 9 dates = 9 rows < 50k threshold)
    let sparse_primary = Arc::new(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("trade_date", DataType::Utf8, false),
                Field::new("close", DataType::Float64, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["000001.SZ"; cal_dates.len()])),
                Arc::new(StringArray::from(cal_dates.clone())),
                Arc::new(Float64Array::from(vec![10.0; cal_dates.len()])),
            ],
        )
        .unwrap(),
    );

    let make_spec = |primary: Arc<RecordBatch>| {
        let mut spec = DataSpec::new(primary);
        spec.calendar = Some(TableSource::new(cal_batch.clone()));
        let mut ec = EventCountJoin::new(ev_batch.clone());
        ec.date_col = "ev_date".into();
        ec.window_td = 3;
        ec.alias = "ev_cnt_3d".into();
        spec.joins.push(ec.into());
        spec
    };

    let sparse_full = assemble_no_foreign(
        &make_spec(sparse_primary.clone()),
        Some(d(2024, 1, 12)),
        None,
    )
    .unwrap();
    let sparse_vals = f64_vec(&sparse_full.table, "ev_cnt_3d");
    // Expected for window_td = 3 (pos in [d_pos - 2, d_pos]):
    // Event positions:
    //   20200101 -> far negative (out of window)
    //   20231231 -> delta = 2 days before 20240102 -> -((2*5+6)/7) = -2
    //   20240104 -> pos 2
    //   20240106 -> pos 4 (Mon 20240108)
    //   20240107 -> pos 4 (Mon 20240108)
    // d_pos=0 (01-02): [-2, 0] -> {20231231(-2)} => 1.0
    // d_pos=1 (01-03): [-1, 1] -> {} => 0.0
    // d_pos=2 (01-04): [0, 2]  -> {01-04(2)} => 1.0
    // d_pos=3 (01-05): [1, 3]  -> {01-04(2)} => 1.0 (NO weekend lookahead from 01-06/01-07!)
    // d_pos=4 (01-08): [2, 4]  -> {01-04(2), 01-06(4), 01-07(4)} => 3.0
    // d_pos=5 (01-09): [3, 5]  -> {01-06(4), 01-07(4)} => 2.0
    // d_pos=6 (01-10): [4, 6]  -> {01-06(4), 01-07(4)} => 2.0
    // d_pos=7 (01-11): [5, 7]  -> {} => 0.0
    // d_pos=8 (01-12): [6, 8]  -> {} => 0.0
    assert_eq!(
        sparse_vals,
        vec![
            Some(1.0),
            Some(0.0),
            Some(1.0),
            Some(1.0),
            Some(3.0),
            Some(2.0),
            Some(2.0),
            Some(0.0),
            Some(0.0),
        ]
    );

    // Truncation invariance at Friday 2024-01-05 (before weekend events 01-06 & 01-07)
    let sparse_trunc =
        assemble_no_foreign(&make_spec(sparse_primary), Some(d(2024, 1, 5)), None).unwrap();
    assert_eq!(
        f64_vec(&sparse_trunc.table, "ev_cnt_3d"),
        sparse_vals[..4].to_vec()
    );

    // Dense panel (6,000 symbols x 9 dates = 54,000 rows >= 50k threshold) -> dense == sparse bit-for-bit
    let n_syms = 6_000usize;
    let total = n_syms * cal_dates.len();
    let mut syms = Vec::with_capacity(total);
    let mut dts = Vec::with_capacity(total);
    for s in 0..n_syms {
        let code = if s == 0 {
            "000001.SZ".to_string()
        } else {
            format!("S{s:05}.SZ")
        };
        for &dt in &cal_dates {
            syms.push(code.clone());
            dts.push(dt);
        }
    }
    let dense_primary = Arc::new(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("trade_date", DataType::Utf8, false),
                Field::new("close", DataType::Float64, false),
            ])),
            vec![
                Arc::new(StringArray::from(syms)),
                Arc::new(StringArray::from(dts)),
                Arc::new(Float64Array::from(vec![10.0; total])),
            ],
        )
        .unwrap(),
    );

    let dense_full =
        assemble_no_foreign(&make_spec(dense_primary), Some(d(2024, 1, 12)), None).unwrap();
    // "000001.SZ" sorts first lexicographically (before "S00001.SZ")
    let dense_vals = f64_vec(&dense_full.table, "ev_cnt_3d");
    assert_eq!(
        dense_vals[..cal_dates.len()],
        sparse_vals[..],
        "dense and sparse EventCountJoin must match bit-for-bit on weekend & pre-calendar events"
    );
}

// ---------------------------------------------------------------------------
// AF-053: EventAggJoin rolling-window, cumulative, freshness, Date32, PIT
// ---------------------------------------------------------------------------

#[test]
fn test_af053_event_agg_join_rolling_cumulative_and_freshness() {
    let primary_batch = Arc::new(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("trade_date", DataType::Utf8, false),
                Field::new("close", DataType::Float64, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec![
                    "000001.SZ",
                    "000001.SZ",
                    "000001.SZ",
                    "000001.SZ",
                    "000002.SZ",
                ])),
                Arc::new(StringArray::from(vec![
                    "20240101", "20240110", "20240125", "20240220", "20240110",
                ])),
                Arc::new(Float64Array::from(vec![10.0, 11.0, 12.0, 13.0, 20.0])),
            ],
        )
        .unwrap(),
    );

    let ev_batch = Arc::new(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("ann_date", DataType::Date32, false),
                Field::new("eps", DataType::Float64, true),
                Field::new("broker", DataType::Utf8, true),
            ])),
            vec![
                Arc::new(StringArray::from(vec![
                    "000001.SZ",
                    "000001.SZ",
                    "000001.SZ",
                    "000001.SZ",
                    "000001.SZ",
                ])),
                Arc::new(Date32Array::from(vec![
                    d32(2023, 10, 1), // old event (cumulative only!)
                    d32(2024, 1, 5),
                    d32(2024, 1, 5), // same-day 2nd event
                    d32(2024, 1, 10),
                    d32(2024, 2, 15), // future relative to 01-25
                ])),
                Arc::new(Float64Array::from(vec![
                    Some(1.0),
                    Some(2.0),
                    None,
                    Some(4.0),
                    Some(10.0),
                ])),
                Arc::new(StringArray::from(vec![
                    Some("B0"),
                    Some("B1"),
                    Some("B1"),
                    Some("B2"),
                    Some("B3"),
                ])),
            ],
        )
        .unwrap(),
    );

    let mut aggs = BTreeMap::new();
    aggs.insert("cnt_30d".into(), "count()".into());
    aggs.insert("sum_30d".into(), "sum(eps)".into());
    aggs.insert("sum_sq_30d".into(), "sum_sq(eps)".into());
    aggs.insert("mean_30d".into(), "mean(eps)".into());
    aggs.insert("med_30d".into(), "median(eps)".into());
    aggs.insert("min_30d".into(), "min(eps)".into());
    aggs.insert("max_30d".into(), "max(eps)".into());
    aggs.insert("first_eps".into(), "first(eps)".into());
    aggs.insert("last_eps".into(), "last(eps)".into());
    aggs.insert("first_dt".into(), "first(ann_date)".into());
    aggs.insert("last_dt".into(), "last(ann_date)".into());
    aggs.insert("n_brokers".into(), "n_unique(broker)".into());

    let mut roll = EventAggJoin::new(ev_batch.clone());
    roll.window_days = Some(30);
    roll.aggs = aggs;

    let mut cum_aggs = BTreeMap::new();
    cum_aggs.insert("cum_cnt".into(), "count()".into());
    cum_aggs.insert("cum_sum".into(), "sum(eps)".into());
    let mut cum = EventAggJoin::new(ev_batch.clone());
    cum.window_days = None;
    cum.aggs = cum_aggs;

    let mut fresh_aggs = BTreeMap::new();
    fresh_aggs.insert("fresh_cnt".into(), "count()".into());
    fresh_aggs.insert("fresh_mean".into(), "mean(eps)".into());
    let mut fresh = EventAggJoin::new(ev_batch);
    fresh.window_days = Some(30);
    fresh.freshness_days = Some(7);
    fresh.aggs = fresh_aggs;

    let mut spec = DataSpec::new(primary_batch);
    spec.joins.push(roll.into());
    spec.joins.push(cum.into());
    spec.joins.push(fresh.into());

    let out = assemble_no_foreign(&spec, Some(d(2024, 2, 20)), None).unwrap();
    // Sorted order: 000001.SZ on 01-01 (row 0), 01-10 (row 1), 01-25 (row 2), 02-20 (row 3); 000002.SZ on 01-10 (row 4)
    assert_eq!(
        f64_vec(&out.table, "cnt_30d"),
        vec![Some(0.0), Some(3.0), Some(3.0), Some(1.0), Some(0.0)]
    );
    assert_eq!(
        f64_vec(&out.table, "sum_30d"),
        vec![None, Some(6.0), Some(6.0), Some(10.0), None]
    );
    assert_eq!(
        f64_vec(&out.table, "sum_sq_30d"),
        vec![None, Some(20.0), Some(20.0), Some(100.0), None]
    );
    assert_eq!(
        f64_vec(&out.table, "mean_30d"),
        vec![None, Some(3.0), Some(3.0), Some(10.0), None]
    );
    assert_eq!(
        f64_vec(&out.table, "med_30d"),
        vec![None, Some(3.0), Some(3.0), Some(10.0), None]
    );
    assert_eq!(
        f64_vec(&out.table, "min_30d"),
        vec![None, Some(2.0), Some(2.0), Some(10.0), None]
    );
    assert_eq!(
        f64_vec(&out.table, "max_30d"),
        vec![None, Some(4.0), Some(4.0), Some(10.0), None]
    );
    assert_eq!(
        f64_vec(&out.table, "first_eps"),
        vec![None, Some(2.0), Some(2.0), Some(10.0), None]
    );
    assert_eq!(
        f64_vec(&out.table, "last_eps"),
        vec![None, Some(4.0), Some(4.0), Some(10.0), None]
    );
    assert_eq!(
        f64_vec(&out.table, "n_brokers"),
        vec![Some(0.0), Some(2.0), Some(2.0), Some(1.0), Some(0.0)]
    );

    // Date32 preserved for first(ann_date) and last(ann_date)
    match out.table.column("first_dt").unwrap() {
        ColumnData::Date32 { values, valid } => {
            let v = valid.as_ref().unwrap();
            assert_eq!(v[0], 0);
            assert_eq!(v[1], 1);
            assert_eq!(values[1], d32(2024, 1, 5));
            assert_eq!(values[3], d32(2024, 2, 15));
            assert_eq!(v[4], 0);
        }
        other => panic!("expected Date32 for first(ann_date), got {other:?}"),
    }

    // Cumulative includes 2023-10-01 even when primary starts in 2024-01-01
    assert_eq!(
        f64_vec(&out.table, "cum_cnt"),
        vec![Some(1.0), Some(4.0), Some(4.0), Some(5.0), Some(0.0)]
    );
    assert_eq!(
        f64_vec(&out.table, "cum_sum"),
        vec![Some(1.0), Some(7.0), Some(7.0), Some(17.0), None]
    );

    // Freshness = 7 days:
    // row 0 (01-01): empty -> fresh_cnt=0.0, fresh_mean=None
    // row 1 (01-10): last ev 01-10 (delta=0 <= 7) -> 3.0, 3.0
    // row 2 (01-25): last ev 01-10 (delta=15 > 7) -> STALE -> None, None!
    // row 3 (02-20): last ev 02-15 (delta=5 <= 7) -> 1.0, 10.0
    assert_eq!(
        f64_vec(&out.table, "fresh_cnt"),
        vec![Some(0.0), Some(3.0), None, Some(1.0), Some(0.0)]
    );
    assert_eq!(
        f64_vec(&out.table, "fresh_mean"),
        vec![None, Some(3.0), None, Some(10.0), None]
    );

    // PIT truncation invariance at cutoff = 2024-01-25
    let out_trunc = assemble_no_foreign(&spec, Some(d(2024, 1, 25)), None).unwrap();
    assert_eq!(
        f64_vec(&out_trunc.table, "cum_sum")[..3],
        f64_vec(&out.table, "cum_sum")[..3]
    );

    // Validation rejects empty aggs and invalid primitive
    let mut bad_spec = DataSpec::new(TableSource::new("dummy.parquet"));
    bad_spec.joins.push(EventAggJoin::new("ev.parquet").into());
    assert!(bad_spec.validate().is_err());

    let mut bad_prim = EventAggJoin::new("ev.parquet");
    bad_prim.aggs.insert("x".into(), "bogus(eps)".into());
    let mut bad_spec2 = DataSpec::new(TableSource::new("dummy.parquet"));
    bad_spec2.joins.push(bad_prim.into());
    assert!(bad_spec2.validate().is_err());
}

// ---------------------------------------------------------------------------
// AF-054: Cross-entity left_on / right_on join keys
// ---------------------------------------------------------------------------

#[test]
fn test_af054_left_on_right_on_cross_entity_joins() {
    // Convertible bond primary keyed by ts_code="110043.SH", referencing underlying stk_code="600000.SH"
    let cb_primary = Arc::new(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("stk_code", DataType::Utf8, false),
                Field::new("trade_date", DataType::Utf8, false),
                Field::new("close", DataType::Float64, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["110043.SH", "110043.SH"])),
                Arc::new(StringArray::from(vec!["600000.SH", "600000.SH"])),
                Arc::new(StringArray::from(vec!["20240103", "20240110"])),
                Arc::new(Float64Array::from(vec![110.0, 112.0])),
            ],
        )
        .unwrap(),
    );

    let stk_events = Arc::new(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("stock_id", DataType::Utf8, false),
                Field::new("ann_date", DataType::Utf8, false),
                Field::new("end_date", DataType::Utf8, false),
                Field::new("roe", DataType::Float64, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["600000.SH", "600000.SH"])),
                Arc::new(StringArray::from(vec!["20240102", "20240108"])),
                Arc::new(StringArray::from(vec!["20240105", "20240115"])),
                Arc::new(Float64Array::from(vec![10.0, 20.0])),
            ],
        )
        .unwrap(),
    );

    let mut aj = AsofJoin::new(stk_events.clone());
    aj.left_on = Some("stk_code".into());
    aj.right_on = Some("stock_id".into());
    aj.fields = Some(vec!["roe".into()]);
    aj.aliases.insert("roe".into(), "stk_roe".into());

    let mut et = EventTriggerJoin::new(stk_events.clone());
    et.left_on = Some("stk_code".into());
    et.right_on = Some("stock_id".into());
    et.predicate = Some("roe >= 15".into());
    et.alias = "stk_high_roe".into();

    let mut ec = EventCountJoin::new(stk_events.clone());
    ec.left_on = Some("stk_code".into());
    ec.right_on = Some("stock_id".into());
    ec.date_col = "ann_date".into();
    ec.window_td = 10;
    ec.alias = "stk_ev_cnt".into();

    let mut iv = IntervalJoin::new(stk_events.clone());
    iv.left_on = Some("stk_code".into());
    iv.right_on = Some("stock_id".into());
    iv.start_date = "ann_date".into();
    iv.end_date = "end_date".into();
    iv.alias = "stk_in_iv".into();

    let mut ea = EventAggJoin::new(stk_events.clone());
    ea.left_on = Some("stk_code".into());
    ea.right_on = Some("stock_id".into());
    ea.window_days = Some(30);
    ea.aggs.insert("stk_roe_mean".into(), "mean(roe)".into());

    let mut spec = DataSpec::new(cb_primary.clone());
    spec.joins.push(aj.into());
    spec.joins.push(et.into());
    spec.joins.push(ec.into());
    spec.joins.push(iv.into());
    spec.joins.push(ea.into());

    let out = assemble_no_foreign(&spec, Some(d(2024, 1, 10)), None).unwrap();
    assert_eq!(f64_vec(&out.table, "stk_roe"), vec![Some(10.0), Some(20.0)]);
    assert_eq!(
        f64_vec(&out.table, "stk_high_roe"),
        vec![Some(0.0), Some(1.0)]
    );
    assert_eq!(
        f64_vec(&out.table, "stk_ev_cnt"),
        vec![Some(1.0), Some(2.0)]
    );
    assert_eq!(f64_vec(&out.table, "stk_in_iv"), vec![Some(1.0), Some(1.0)]);
    assert_eq!(
        f64_vec(&out.table, "stk_roe_mean"),
        vec![Some(10.0), Some(15.0)]
    );

    // Explicit missing left_on must error (never silently fall back to primary key)
    let mut bad_spec = DataSpec::new(cb_primary);
    let mut bad_aj = AsofJoin::new(stk_events);
    bad_aj.left_on = Some("missing_left_col".into());
    bad_aj.right_on = Some("stock_id".into());
    bad_spec.joins.push(bad_aj.into());
    assert!(assemble_no_foreign(&bad_spec, Some(d(2024, 1, 10)), None).is_err());
}

// ---------------------------------------------------------------------------
// AF-055: Empty 0-col parquet + Null/Float64 shards in general & dense TableJoin
// ---------------------------------------------------------------------------

#[test]
fn test_af055_empty_zero_col_parquet_and_null_float_shards() {
    let dir = tempdir().unwrap();
    let p = dir.path();

    // Shard 0: 0-column, 0-row empty placeholder parquet
    let empty_batch = RecordBatch::new_empty(Arc::new(Schema::empty()));
    write_batch_parquet(
        &p.join("side_empty_and_float/20240101.parquet"),
        &empty_batch,
    );
    write_batch_parquet(&p.join("side_mixed_null/20240101.parquet"), &empty_batch);

    // Shard 1 (mixed_null only): DataType::Null for `factor_x`
    let null_shard = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("factor_x", DataType::Null, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000001.SZ"])),
            Arc::new(StringArray::from(vec!["20240102"])),
            Arc::new(NullArray::new(1)),
        ],
    )
    .unwrap();
    write_batch_parquet(&p.join("side_mixed_null/20240102.parquet"), &null_shard);

    // Shard 2: DataType::Float64 for `factor_x`
    let float_shard = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("factor_x", DataType::Float64, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000001.SZ"])),
            Arc::new(StringArray::from(vec!["20240103"])),
            Arc::new(Float64Array::from(vec![Some(42.5)])),
        ],
    )
    .unwrap();
    write_batch_parquet(
        &p.join("side_empty_and_float/20240103.parquet"),
        &float_shard,
    );
    write_batch_parquet(&p.join("side_mixed_null/20240103.parquet"), &float_shard);

    // 1) General sparse TableJoin (fields = None)
    let small_primary = Arc::new(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("trade_date", DataType::Utf8, false),
                Field::new("close", DataType::Float64, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["000001.SZ"; 3])),
                Arc::new(StringArray::from(vec!["20240101", "20240102", "20240103"])),
                Arc::new(Float64Array::from(vec![10.0, 11.0, 12.0])),
            ],
        )
        .unwrap(),
    );

    let mut sparse_spec = DataSpec::new(small_primary);
    sparse_spec
        .joins
        .push(TableJoin::new(p.join("side_mixed_null")).into());
    let sparse_out = assemble_no_foreign(&sparse_spec, Some(d(2024, 1, 3)), None).unwrap();
    assert_eq!(
        f64_vec(&sparse_out.table, "factor_x"),
        vec![None, None, Some(42.5)]
    );

    // 2) Dense TableJoin (>= 50k rows, fields = None) on BOTH:
    //    (a) 0-col empty files[0] + Float64 files[1] (stays on dense fast path!)
    //    (b) 0-col empty files[0] + Null files[1] + Float64 files[2] (clean fallback!)
    let n_syms = 18_000usize; // 18k * 3 = 54k >= 50k dense threshold
    let dates = ["20240101", "20240102", "20240103"];
    let mut syms = Vec::with_capacity(n_syms * 3);
    let mut dts = Vec::with_capacity(n_syms * 3);
    for s in 0..n_syms {
        let code = if s == 0 {
            "000001.SZ".to_string()
        } else {
            format!("S{s:05}.SZ")
        };
        for &dt in &dates {
            syms.push(code.clone());
            dts.push(dt);
        }
    }
    let dense_primary = Arc::new(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("trade_date", DataType::Utf8, false),
                Field::new("close", DataType::Float64, false),
            ])),
            vec![
                Arc::new(StringArray::from(syms)),
                Arc::new(StringArray::from(dts)),
                Arc::new(Float64Array::from(vec![10.0; n_syms * 3])),
            ],
        )
        .unwrap(),
    );

    // (a) 0-col empty + Float64
    let mut dense_spec_a = DataSpec::new(dense_primary.clone());
    dense_spec_a
        .joins
        .push(TableJoin::new(p.join("side_empty_and_float")).into());
    let dense_out_a = assemble_no_foreign(&dense_spec_a, Some(d(2024, 1, 3)), None).unwrap();
    assert!(
        dense_out_a.table.has_column("factor_x"),
        "dense TableJoin must not skip join when files[0] is a 0-col empty parquet"
    );
    assert_eq!(
        f64_vec(&dense_out_a.table, "factor_x")[..3],
        vec![None, None, Some(42.5)]
    );

    // (b) 0-col empty + Null + Float64
    let mut dense_spec_b = DataSpec::new(dense_primary);
    dense_spec_b
        .joins
        .push(TableJoin::new(p.join("side_mixed_null")).into());
    let dense_out_b = assemble_no_foreign(&dense_spec_b, Some(d(2024, 1, 3)), None).unwrap();
    assert!(dense_out_b.table.has_column("factor_x"));
    assert_eq!(
        f64_vec(&dense_out_b.table, "factor_x")[..3],
        vec![None, None, Some(42.5)]
    );
}

// ---------------------------------------------------------------------------
// AF-050 & AF-051: Stage-1 DSL bs_implied_vol & bond_ytm
// ---------------------------------------------------------------------------

#[test]
fn test_af050_af051_stage1_dsl_bs_iv_and_bond_ytm() {
    let (px1, _) = bs_call_price_and_vega(100.0, 100.0, 0.025, 3.0, 0.25);
    let (px2, _) = bs_call_price_and_vega(120.0, 100.0, 0.03, 0.5, 0.35);
    let (px_oob, _) = bs_call_price_and_vega(100.0, 100.0, 0.02, 1.0, 0.80);

    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("opt_px", DataType::Float64, true),
            Field::new("spot", DataType::Float64, true),
            Field::new("strike", DataType::Float64, true),
            Field::new("rf", DataType::Float64, true),
            Field::new("tau", DataType::Float64, true),
            Field::new("bond_px", DataType::Float64, true),
            Field::new("remain_yr", DataType::Float64, true),
            Field::new("redemp", DataType::Float64, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["B1", "B2", "B3", "B4"])),
            Arc::new(StringArray::from(vec!["20240102"; 4])),
            Arc::new(Float64Array::from(vec![
                Some(px1),
                Some(px2),
                None,
                Some(px_oob),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(100.0),
                Some(120.0),
                Some(100.0),
                Some(100.0),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(100.0),
                Some(100.0),
                Some(100.0),
                Some(100.0),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(0.025),
                Some(0.03),
                Some(0.02),
                Some(0.02),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(3.0),
                Some(0.5),
                Some(1.0),
                Some(1.0),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(100.0),
                Some(95.0),
                None,
                Some(-5.0),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(3.0),
                Some(3.0),
                Some(3.0),
                Some(3.0),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(100.0),
                Some(110.0),
                Some(110.0),
                Some(110.0),
            ])),
        ],
    )
    .unwrap();

    let mut spec = DataSpec::new(Arc::new(batch));
    spec.derived.push((
        "iv_default".into(),
        "bs_implied_vol(opt_px, spot, strike, rf, tau)".into(),
    ));
    spec.derived.push((
        "iv_narrow".into(),
        "bs_implied_vol(opt_px, spot, strike, rf, tau, 0.10, 0.50)".into(),
    ));
    spec.derived.push((
        "ytm_par".into(),
        "bond_ytm(bond_px, remain_yr, redemp, 5.0)".into(),
    ));
    spec.derived.push((
        "ytm_zc_disc".into(),
        "bond_ytm(bond_px, remain_yr, redemp, 0.0, 0.0)".into(),
    ));
    spec.derived.push((
        "ytm_zc_cont".into(),
        "bond_ytm(bond_px, remain_yr, redemp, 0.0, 1.0)".into(),
    ));
    spec.derived.push((
        "ytm_3arg".into(),
        "bond_ytm(bond_px, remain_yr, redemp)".into(),
    ));

    let out = assemble_no_foreign(&spec, Some(d(2024, 1, 2)), None).unwrap();
    let iv_def = f64_vec(&out.table, "iv_default");
    assert_close(iv_def[0], 0.25, 1e-8);
    assert_close(iv_def[1], 0.35, 1e-8);
    assert!(iv_def[2].is_none());
    assert_close(iv_def[3], 0.80, 1e-8);

    // Narrow [0.10, 0.50] bracket rejects true_vol=0.80 as null
    let iv_nar = f64_vec(&out.table, "iv_narrow");
    assert_close(iv_nar[0], 0.25, 1e-8);
    assert_close(iv_nar[1], 0.35, 1e-8);
    assert!(iv_nar[2].is_none());
    assert!(iv_nar[3].is_none());

    // Par bond (price=100, T=3, redemp=100, c=5) -> 0.05
    let ytm_par = f64_vec(&out.table, "ytm_par");
    assert_close(ytm_par[0], 0.05, 1e-10);
    assert!(ytm_par[2].is_none());
    assert!(ytm_par[3].is_none());

    // Zero-coupon discrete vs continuous
    let ytm_disc = f64_vec(&out.table, "ytm_zc_disc");
    let ytm_cont = f64_vec(&out.table, "ytm_zc_cont");
    assert_close(ytm_disc[1], (110.0_f64 / 95.0).powf(1.0 / 3.0) - 1.0, 1e-12);
    assert_close(ytm_cont[1], (110.0_f64 / 95.0).ln() / 3.0, 1e-12);

    // 3-arg default (avg_coupon=1.0, discrete): par bond with c=1.0 -> 0.01
    let ytm_3 = f64_vec(&out.table, "ytm_3arg");
    assert_close(ytm_3[0], 0.01, 1e-10);

    // Rayon parallel path (n = 5000 >= 4096)
    let n = 5_000usize;
    let big_tbl = DataTable::try_new(vec![
        ("px".into(), ColumnData::f64_non_null(vec![px1; n])),
        ("s".into(), ColumnData::f64_non_null(vec![100.0; n])),
        ("k".into(), ColumnData::f64_non_null(vec![100.0; n])),
        ("r".into(), ColumnData::f64_non_null(vec![0.025; n])),
        ("t".into(), ColumnData::f64_non_null(vec![3.0; n])),
        ("bpx".into(), ColumnData::f64_non_null(vec![100.0; n])),
    ])
    .unwrap();
    let ctx = DslEvalContext::default();
    let iv_par = eval_dsl("bs_implied_vol(px, s, k, r, t)", &big_tbl, &ctx).unwrap();
    let (iv_v, iv_m) = iv_par.data.to_f64_with_valid();
    assert_eq!(iv_v.len(), n);
    assert!(iv_m.iter().all(|&m| m == 1));
    assert!((iv_v[0] - 0.25).abs() < 1e-8);
    assert!((iv_v[n - 1] - 0.25).abs() < 1e-8);

    let ytm_big = eval_dsl("bond_ytm(bpx, t, s, 5.0)", &big_tbl, &ctx).unwrap();
    let (yt_v, yt_m) = ytm_big.data.to_f64_with_valid();
    assert_eq!(yt_v.len(), n);
    assert!(yt_m.iter().all(|&m| m == 1));
    assert!((yt_v[0] - 0.05).abs() < 1e-10);
    assert!((yt_v[n - 1] - 0.05).abs() < 1e-10);
}
