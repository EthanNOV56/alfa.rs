//! Integration tests for Wave 1 Track A `alfars-data` capabilities:
//! - Zip-wrapped Parquet `TableSource` loading & fingerprinting with date/year pruning
//! - Streaming GB18030 charset-decoded CSV reader
//! - `EventAggJoin.window_offset_days` (`[t - hi, t - lo]`) + `Median`/`NUnique`
//! - Conditional `*_if` time-slice rollup aggs (`time_between`) + multi-year local streaming
//! - Declarative ClickHouse `GROUP BY` rollup SQL compilation & offline SHA-256 cache path

use std::collections::BTreeMap;
use std::sync::Arc;

use alfars_data::panel::dataspec::{
    ClickHouseTableSpec, DataSpec, EventAggJoin, IntradayRollupJoinSpec, TableSource,
    assemble_no_foreign,
};
use alfars_data::storage::io::{fingerprint_source, load_table_raw, write_table_parquet};
use alfars_data::storage::sources::clickhouse::rollup::{
    compute_clickhouse_rollup_cache_key, try_load_clickhouse_rollup_with_env,
};
use alfars_data::storage::sources::csv::{DecodedCsvConfig, stream_decoded_csv_file};
use alfars_data::testkit::write_test_zip_archive;
use arrow::array::{Float64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use chrono::NaiveDate;
use parquet::arrow::ArrowWriter;

fn parquet_bytes(batch: &RecordBatch) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut w = ArrowWriter::try_new(&mut buf, batch.schema(), None).unwrap();
    w.write(batch).unwrap();
    w.close().unwrap();
    buf
}

fn make_daily_batch(rows: &[(&str, &str, f64)]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts_code", DataType::Utf8, false),
        Field::new("trade_date", DataType::Utf8, false),
        Field::new("close", DataType::Float64, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                rows.iter().map(|r| r.2).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap()
}

#[test]
fn table_source_loads_and_fingerprints_yearly_zip_parquet_directory() {
    let tmp = tempfile::tempdir().unwrap();
    let b2023 = make_daily_batch(&[("A", "20231229", 9.0)]);
    let b2024a = make_daily_batch(&[("A", "20240102", 10.0)]);
    let b2024b = make_daily_batch(&[("A", "20240105", 12.0)]);

    write_test_zip_archive(
        &tmp.path().join("2023.zip"),
        &[("20231229.parquet", &parquet_bytes(&b2023))],
    )
    .unwrap();
    write_test_zip_archive(
        &tmp.path().join("2024.zip"),
        &[
            ("20240102.parquet", &parquet_bytes(&b2024a)),
            ("20240105.parquet", &parquet_bytes(&b2024b)),
        ],
    )
    .unwrap();

    let src = TableSource::new(tmp.path());
    let min_dt = NaiveDate::from_ymd_opt(2024, 1, 1);
    let cutoff = NaiveDate::from_ymd_opt(2024, 1, 3);

    let tbl = load_table_raw(&src, cutoff, min_dt, None, None, None).unwrap();
    assert_eq!(tbl.num_rows(), 1);
    let (vals, _) = tbl.column("close").unwrap().to_f64_with_valid();
    assert!((vals[0] - 10.0).abs() < 1e-12);

    let fp = fingerprint_source(&src, cutoff, min_dt, None).unwrap();
    assert_eq!(fp["kind"], "zip_parquet");
    assert_eq!(fp["files"].as_array().unwrap().len(), 1);
}

#[test]
fn streaming_csv_decodes_gb18030_with_utf8_parity() {
    let tmp = tempfile::tempdir().unwrap();
    let csv_path = tmp.path().join("gb18030_sample.csv");
    let utf8_text = "代码,时间,价格\n000001.SZ,09:30:00,10.25\n600000.SH,09:30:03,8.50\n";
    let (encoded, _, had_errors) = encoding_rs::GB18030.encode(utf8_text);
    assert!(!had_errors);
    std::fs::write(&csv_path, encoded.as_ref()).unwrap();

    let cfg = DecodedCsvConfig {
        charset: "gb18030".to_string(),
        delimiter: b',',
        has_headers: true,
        flexible: true,
    };
    let mut collected_headers = Vec::new();
    let mut rows = Vec::new();
    let n = stream_decoded_csv_file(&csv_path, &cfg, |headers, fields| {
        if collected_headers.is_empty() {
            collected_headers = headers.to_vec();
        }
        rows.push(fields.iter().map(|s| (*s).to_string()).collect::<Vec<_>>());
        Ok(())
    })
    .unwrap();
    assert_eq!(n, 2);
    assert_eq!(collected_headers, vec!["代码", "时间", "价格"]);
    assert_eq!(rows[0], vec!["000001.SZ", "09:30:00", "10.25"]);
    assert_eq!(rows[1], vec!["600000.SH", "09:30:03", "8.50"]);
}

#[test]
fn event_agg_join_window_offset_days_selects_lagged_window_and_keeps_median_nunique() {
    let primary = make_daily_batch(&[
        ("A", "20240110", 10.0),
        ("A", "20240115", 11.0),
        ("A", "20240120", 12.0),
    ]);

    // Events for A at Jan 02 (val=1, broker=B1), Jan 05 (val=10, broker=B2),
    // Jan 08 (val=3, broker=B1), Jan 12 (val=50, broker=B3), Jan 14 (val=100, broker=B4).
    let ev_schema = Arc::new(Schema::new(vec![
        Field::new("ts_code", DataType::Utf8, false),
        Field::new("ann_date", DataType::Utf8, false),
        Field::new("val", DataType::Float64, false),
        Field::new("broker", DataType::Utf8, false),
    ]));
    let ev_batch = RecordBatch::try_new(
        ev_schema,
        vec![
            Arc::new(StringArray::from(vec!["A", "A", "A", "A", "A"])),
            Arc::new(StringArray::from(vec![
                "20240102", "20240105", "20240108", "20240112", "20240114",
            ])),
            Arc::new(Float64Array::from(vec![1.0, 10.0, 3.0, 50.0, 100.0])),
            Arc::new(StringArray::from(vec!["B1", "B2", "B1", "B3", "B4"])),
        ],
    )
    .unwrap();

    // Lagged window [t - 10, t - 2]:
    // - t = Jan 10 -> [Dec 31, Jan 08]: Jan 02 (1, B1), Jan 05 (10, B2), Jan 08 (3, B1)
    //     count=3, sum=14, median=3, n_unique(broker)=2
    // - t = Jan 15 -> [Jan 05, Jan 13]: Jan 05 (10, B2), Jan 08 (3, B1), Jan 12 (50, B3)
    //     (Jan 14 is EXCLUDED because 15 - 14 = 1 < lo=2!)
    //     count=3, sum=63, median=10, n_unique(broker)=3
    // - t = Jan 20 -> [Jan 10, Jan 18]: Jan 12 (50, B3), Jan 14 (100, B4)
    //     count=2, sum=150, median=75, n_unique(broker)=2
    let mut ev_join = EventAggJoin::new(ev_batch.clone());
    ev_join.window_offset_days = Some((2, 10));
    ev_join.aggs = BTreeMap::from([
        ("ev_cnt".to_string(), "count()".to_string()),
        ("ev_sum".to_string(), "sum(val)".to_string()),
        ("ev_med".to_string(), "median(val)".to_string()),
        ("ev_nu".to_string(), "n_unique(broker)".to_string()),
    ]);

    let mut spec = DataSpec::new(primary.clone());
    spec.joins.push(ev_join.into());
    let assembled = assemble_no_foreign(&spec, None, None).unwrap().table;

    let (cnt, _) = assembled.column("ev_cnt").unwrap().to_f64_with_valid();
    let (sum, _) = assembled.column("ev_sum").unwrap().to_f64_with_valid();
    let (med, _) = assembled.column("ev_med").unwrap().to_f64_with_valid();
    let (nu, _) = assembled.column("ev_nu").unwrap().to_f64_with_valid();
    assert_eq!(cnt, vec![3.0, 3.0, 2.0]);
    assert_eq!(sum, vec![14.0, 63.0, 150.0]);
    assert_eq!(med, vec![3.0, 10.0, 75.0]);
    assert_eq!(nu, vec![2.0, 3.0, 2.0]);

    // Mutual exclusivity with window_days and lo > hi rejected fail-closed.
    let mut bad1 = EventAggJoin::new(ev_batch.clone());
    bad1.window_days = Some(5);
    bad1.window_offset_days = Some((1, 5));
    bad1.aggs = BTreeMap::from([("c".to_string(), "count()".to_string())]);
    let mut s1 = DataSpec::new(primary.clone());
    s1.joins.push(bad1.into());
    assert!(assemble_no_foreign(&s1, None, None).is_err());

    let mut bad2 = EventAggJoin::new(ev_batch);
    bad2.window_offset_days = Some((10, 2));
    bad2.aggs = BTreeMap::from([("c".to_string(), "count()".to_string())]);
    let mut s2 = DataSpec::new(primary);
    s2.joins.push(bad2.into());
    assert!(assemble_no_foreign(&s2, None, None).is_err());
}

#[test]
fn intraday_rollup_conditional_if_aggs_time_between_and_year_streaming() {
    let tmp = tempfile::tempdir().unwrap();
    let bar_root = tmp.path().join("bars");
    std::fs::create_dir_all(&bar_root).unwrap();

    // Two years (2023-12-29 and 2024-01-02) to exercise local year-streaming Parquet rollup!
    let primary = make_daily_batch(&[("A", "20231229", 10.0), ("A", "20240102", 11.0)]);

    let bar_schema = Arc::new(Schema::new(vec![
        Field::new("ts_code", DataType::Utf8, false),
        Field::new("trade_date", DataType::Utf8, false),
        Field::new("bar_time", DataType::Utf8, false),
        Field::new("ret", DataType::Float64, false),
        Field::new("vol", DataType::Float64, false),
    ]));
    // 2023-12-29: 4 AM bars (09:35..09:50) + 2 PM bars (13:05, 14:55)
    let b2023 = RecordBatch::try_new(
        Arc::clone(&bar_schema),
        vec![
            Arc::new(StringArray::from(vec!["A"; 6])),
            Arc::new(StringArray::from(vec!["20231229"; 6])),
            Arc::new(StringArray::from(vec![
                "09:35:00", "09:40:00", "09:45:00", "09:50:00", "13:05:00", "14:55:00",
            ])),
            Arc::new(Float64Array::from(vec![
                0.01, 0.02, -0.01, 0.04, 0.05, -0.02,
            ])),
            Arc::new(Float64Array::from(vec![
                10.0, 20.0, 5.0, 40.0, 100.0, 200.0,
            ])),
        ],
    )
    .unwrap();
    // 2024-01-02: 2 AM bars + 2 PM bars
    let b2024 = RecordBatch::try_new(
        Arc::clone(&bar_schema),
        vec![
            Arc::new(StringArray::from(vec!["A"; 4])),
            Arc::new(StringArray::from(vec!["20240102"; 4])),
            Arc::new(StringArray::from(vec![
                "09:35:00", "09:55:00", "13:10:00", "14:50:00",
            ])),
            Arc::new(Float64Array::from(vec![0.02, 0.06, -0.03, 0.01])),
            Arc::new(Float64Array::from(vec![15.0, 25.0, 50.0, 60.0])),
        ],
    )
    .unwrap();

    let t23 = alfars_data::panel::dataspec::table::DataTable::from_record_batch(&b2023).unwrap();
    let t24 = alfars_data::panel::dataspec::table::DataTable::from_record_batch(&b2024).unwrap();
    write_table_parquet(&t23, &bar_root.join("year=2023/20231229.parquet"), false).unwrap();
    write_table_parquet(&t24, &bar_root.join("year=2024/20240102.parquet"), false).unwrap();

    let bar_src = TableSource::new(&bar_root).with_timestamp_col("bar_time");
    let mut rollup = IntradayRollupJoinSpec::new(bar_src);
    rollup.aggs = vec![
        (
            "am_vol".into(),
            "sum_if(vol, time_between('09:30:00', '10:00:00'))".into(),
        ),
        (
            "pm_mean_ret".into(),
            "mean_if(ret, time_between('13:00:00', '15:00:00'))".into(),
        ),
        (
            "am_std_ret".into(),
            "std_if(ret, time_between('09:30:00', '10:00:00'))".into(),
        ),
        (
            "am_skew_ret".into(),
            "skew_if(ret, time_between('09:30:00', '10:00:00'))".into(),
        ),
        (
            "am_kurt_ret".into(),
            "kurt_if(ret, time_between('09:30:00', '10:00:00'))".into(),
        ),
        (
            "am_first_ret".into(),
            "first_if(ret, time_between('09:30:00', '10:00:00'))".into(),
        ),
        (
            "am_last_ret".into(),
            "last_if(ret, time_between('09:30:00', '10:00:00'))".into(),
        ),
        (
            "pm_min_vol".into(),
            "min_if(vol, time_between('13:00:00', '15:00:00'))".into(),
        ),
        (
            "pm_max_vol".into(),
            "max_if(vol, time_between('13:00:00', '15:00:00'))".into(),
        ),
        (
            "am_corr".into(),
            "corr_if(ret, vol, time_between('09:30:00', '10:00:00'))".into(),
        ),
        (
            "am_cnt".into(),
            "count_if(time_between('09:30:00', '10:00:00'))".into(),
        ),
    ];

    let mut spec = DataSpec::new(primary);
    spec.joins.push(rollup.into());
    let out = assemble_no_foreign(&spec, None, None).unwrap().table;

    let (am_vol, _) = out.column("am_vol").unwrap().to_f64_with_valid();
    let (pm_mean, _) = out.column("pm_mean_ret").unwrap().to_f64_with_valid();
    let (am_first, _) = out.column("am_first_ret").unwrap().to_f64_with_valid();
    let (am_last, _) = out.column("am_last_ret").unwrap().to_f64_with_valid();
    let (pm_min, _) = out.column("pm_min_vol").unwrap().to_f64_with_valid();
    let (pm_max, _) = out.column("pm_max_vol").unwrap().to_f64_with_valid();
    let (am_cnt, _) = out.column("am_cnt").unwrap().to_f64_with_valid();
    let (am_std, am_std_m) = out.column("am_std_ret").unwrap().to_f64_with_valid();
    let (am_skew, am_skew_m) = out.column("am_skew_ret").unwrap().to_f64_with_valid();
    let (am_kurt, am_kurt_m) = out.column("am_kurt_ret").unwrap().to_f64_with_valid();
    let (am_corr, _) = out.column("am_corr").unwrap().to_f64_with_valid();

    // 2023-12-29 AM vols = 10 + 20 + 5 + 40 = 75; 2024-01-02 AM vols = 15 + 25 = 40
    assert!((am_vol[0] - 75.0).abs() < 1e-12);
    assert!((am_vol[1] - 40.0).abs() < 1e-12);
    assert!((pm_mean[0] - 0.015).abs() < 1e-12);
    assert!((pm_mean[1] - (-0.01)).abs() < 1e-12);
    assert!((am_first[0] - 0.01).abs() < 1e-12);
    assert!((am_last[0] - 0.04).abs() < 1e-12);
    assert!((pm_min[0] - 100.0).abs() < 1e-12);
    assert!((pm_max[0] - 200.0).abs() < 1e-12);
    assert_eq!(am_cnt, vec![4.0, 2.0]);
    assert_eq!(am_std_m, vec![1, 1]);
    assert!(am_std[0] > 0.0);
    // 2023 has 4 AM bars -> skew & kurt valid; 2024 has only 2 AM bars -> skew & kurt null
    assert_eq!(am_skew_m, vec![1, 0]);
    assert_eq!(am_kurt_m, vec![1, 0]);
    assert!(am_skew[0].is_finite() && am_kurt[0].is_finite());
    // 2024 AM: ret=(0.02, 0.06), vol=(15, 25) -> perfect +1.0 correlation
    assert!((am_corr[1] - 1.0).abs() < 1e-12);
}

#[test]
fn clickhouse_rollup_loads_offline_from_sha256_local_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let cache_dir = tmp.path().join("ch_cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let ch = ClickHouseTableSpec::new("intraday_bars")
        .with_date_format("date")
        .with_cache_dir(&cache_dir);
    let ts = TableSource::new(ch.clone())
        .with_key("ts_code")
        .with_date_col("trade_date")
        .with_timestamp_col("bar_ts");
    let mut rollup = IntradayRollupJoinSpec::new(ts);
    rollup.aggs = vec![(
        "am_vol".to_string(),
        "sum_if(vol, time_between('09:30:00', '10:00:00'))".to_string(),
    )];

    let d0 = NaiveDate::from_ymd_opt(2024, 1, 2).unwrap();
    let d1 = NaiveDate::from_ymd_opt(2024, 1, 5).unwrap();
    let key = compute_clickhouse_rollup_cache_key(&rollup, &ch, Some(d0), Some(d1));

    let cached_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("am_vol", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["A"])),
            Arc::new(StringArray::from(vec!["2024-01-02"])),
            Arc::new(Float64Array::from(vec![1234.5])),
        ],
    )
    .unwrap();
    std::fs::write(
        cache_dir.join(format!("ch_rollup_{key}.parquet")),
        parquet_bytes(&cached_batch),
    )
    .unwrap();

    // Loads purely from local cache without any URL env var or network!
    let loaded = try_load_clickhouse_rollup_with_env(&rollup, &ch, Some(d0), Some(d1), |_| None)
        .unwrap()
        .expect("cache hit must return Some(DataTable)");
    assert_eq!(loaded.num_rows(), 1);
    let (v, _) = loaded.column("am_vol").unwrap().to_f64_with_valid();
    assert!((v[0] - 1234.5).abs() < 1e-12);
}
