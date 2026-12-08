//! Integration tests for `alfars_data::storage::parquet_filter`.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use alfars_data::storage::parquet_filter::{
    filter_calendar_parquet_physically, filter_parquet_physically,
};
use arrow::array::{
    Array, Date32Array, Date64Array, Float64Array, Int64Array, StringArray,
    TimestampMicrosecondArray,
};
use arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use arrow::record_batch::RecordBatch;
use chrono::{Datelike, NaiveDate};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use tempfile::tempdir;

const EPOCH_CE_DAYS: i32 = 719_163;

fn epoch_days(y: i32, m: u32, d: u32) -> i32 {
    NaiveDate::from_ymd_opt(y, m, d).unwrap().num_days_from_ce() - EPOCH_CE_DAYS
}

fn write_batch(path: &Path, batch: &RecordBatch) {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).unwrap();
    }
    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
}

fn read_all_batches(path: &Path) -> Vec<RecordBatch> {
    let file = File::open(path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    reader.map(|r| r.unwrap()).collect()
}

#[test]
fn filter_parquet_string_ymd_and_iso_dates() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("panel.parquet");
    let out = dir.path().join("trunc.parquet");

    let schema = Arc::new(Schema::new(vec![
        Field::new("trade_date", DataType::Utf8, true),
        Field::new("ts_code", DataType::Utf8, false),
        Field::new("close", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![
                Some("20240102"),
                Some("2024-01-03"),
                Some("20240104"),
                None,
            ])),
            Arc::new(StringArray::from(vec!["A", "A", "B", "C"])),
            Arc::new(Float64Array::from(vec![10.0, 11.0, 12.0, 13.0])),
        ],
    )
    .unwrap();
    write_batch(&src, &batch);

    let n = filter_parquet_physically(
        &src,
        "trade_date",
        NaiveDate::from_ymd_opt(2024, 1, 3).unwrap(),
        &out,
        &[],
    )
    .unwrap();
    assert_eq!(n, 2);
    let batches = read_all_batches(&out);
    assert_eq!(batches.len(), 1);
    let syms = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(syms.len(), 2);
    assert_eq!(syms.value(0), "A");
    assert_eq!(syms.value(1), "A");
}

#[test]
fn filter_parquet_date32_date64_timestamp_and_int() {
    let dir = tempdir().unwrap();
    let d0 = epoch_days(2024, 1, 2);
    let d1 = epoch_days(2024, 1, 5);
    let trunc = NaiveDate::from_ymd_opt(2024, 1, 3).unwrap();

    let src_d32 = dir.path().join("d32.parquet");
    let out_d32 = dir.path().join("d32_out.parquet");
    let b_d32 = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("dt", DataType::Date32, false)])),
        vec![Arc::new(Date32Array::from(vec![d0, d1]))],
    )
    .unwrap();
    write_batch(&src_d32, &b_d32);
    assert_eq!(
        filter_parquet_physically(&src_d32, "dt", trunc, &out_d32, &[]).unwrap(),
        1
    );

    let src_d64 = dir.path().join("d64.parquet");
    let out_d64 = dir.path().join("d64_out.parquet");
    let b_d64 = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("dt", DataType::Date64, false)])),
        vec![Arc::new(Date64Array::from(vec![
            i64::from(d0) * 86_400_000,
            i64::from(d1) * 86_400_000,
        ]))],
    )
    .unwrap();
    write_batch(&src_d64, &b_d64);
    assert_eq!(
        filter_parquet_physically(&src_d64, "dt", trunc, &out_d64, &[]).unwrap(),
        1
    );

    let src_ts = dir.path().join("ts.parquet");
    let out_ts = dir.path().join("ts_out.parquet");
    let b_ts = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "dt",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        )])),
        vec![Arc::new(TimestampMicrosecondArray::from(vec![
            i64::from(d0) * 86_400_000_000 + 3_600_000_000,
            i64::from(d1) * 86_400_000_000,
        ]))],
    )
    .unwrap();
    write_batch(&src_ts, &b_ts);
    assert_eq!(
        filter_parquet_physically(&src_ts, "dt", trunc, &out_ts, &[]).unwrap(),
        1
    );

    let src_int = dir.path().join("int.parquet");
    let out_int = dir.path().join("int_out.parquet");
    let b_int = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("dt", DataType::Int64, false)])),
        vec![Arc::new(Int64Array::from(vec![
            20240102, 20240103, 20240105,
        ]))],
    )
    .unwrap();
    write_batch(&src_int, &b_int);
    assert_eq!(
        filter_parquet_physically(&src_int, "dt", trunc, &out_int, &[]).unwrap(),
        2
    );
}

#[test]
fn filter_parquet_hive_partitioned_directory_prunes_and_materializes() {
    let dir = tempdir().unwrap();
    let hive = dir.path().join("lake");
    let out = dir.path().join("trunc.parquet");

    let schema = Arc::new(Schema::new(vec![
        Field::new("ts_code", DataType::Utf8, false),
        Field::new("close", DataType::Float64, false),
    ]));
    for (year, dt, sym, px) in [
        ("2023", "20231229", "600000.SH", 10.0),
        ("2024", "20240102", "600000.SH", 11.0),
        ("2024", "20240105", "600001.SH", 12.0),
        ("2025", "20250102", "600099.SH", 13.0),
    ] {
        let part = hive
            .join(format!("year={year}"))
            .join(format!("trade_date={dt}"))
            .join("part-0.parquet");
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![sym])),
                Arc::new(Float64Array::from(vec![px])),
            ],
        )
        .unwrap();
        write_batch(&part, &batch);
    }

    let n = filter_parquet_physically(
        &hive,
        "trade_date",
        NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(),
        &out,
        &["year".to_string(), "trade_date".to_string()],
    )
    .unwrap();
    assert_eq!(n, 2);

    let batches = read_all_batches(&out);
    let total: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total, 2);
    assert!(batches[0].schema().index_of("trade_date").is_ok());
}

#[test]
fn filter_parquet_fails_closed_on_missing_date_col_or_zero_rows() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("panel.parquet");
    let out = dir.path().join("trunc.parquet");

    let schema = Arc::new(Schema::new(vec![
        Field::new("trade_date", DataType::Utf8, false),
        Field::new("close", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec!["20240110", "20240111"])),
            Arc::new(Float64Array::from(vec![10.0, 11.0])),
        ],
    )
    .unwrap();
    write_batch(&src, &batch);

    let missing_err = filter_parquet_physically(
        &src,
        "nonexistent_date",
        NaiveDate::from_ymd_opt(2024, 1, 10).unwrap(),
        &out,
        &[],
    )
    .unwrap_err();
    assert!(format!("{missing_err:?}").contains("not found"));

    let empty_err = filter_parquet_physically(
        &src,
        "trade_date",
        NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
        &out,
        &[],
    )
    .unwrap_err();
    assert!(format!("{empty_err:?}").contains("0 rows"));
    assert!(!out.exists());
}

#[test]
fn filter_calendar_parquet_detects_cal_date() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("cal.parquet");
    let out = dir.path().join("cal_trunc.parquet");

    let schema = Arc::new(Schema::new(vec![
        Field::new("exchange", DataType::Utf8, false),
        Field::new("cal_date", DataType::Int64, false),
        Field::new("is_open", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec!["SSE", "SSE", "SSE"])),
            Arc::new(Int64Array::from(vec![20240102, 20240103, 20240104])),
            Arc::new(Int64Array::from(vec![1, 1, 1])),
        ],
    )
    .unwrap();
    write_batch(&src, &batch);

    let n = filter_calendar_parquet_physically(
        &src,
        NaiveDate::from_ymd_opt(2024, 1, 3).unwrap(),
        &out,
    )
    .unwrap();
    assert_eq!(n, 2);
}
