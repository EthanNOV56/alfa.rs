//! Pure-Rust physical Parquet truncation filter (`date_col <= trunc_date`) for
//! zero-lookahead PIT truncation auditing (L1, zero PyO3 / zero Polars).
//!
//! Supports single Parquet files and directories (including Hive-partitioned
//! layouts with `key=value` directory segments), all Arrow date/timestamp/int/
//! string representations (`Date32`, `Date64`, `Timestamp`, `Int*`/`UInt*` as
//! `YYYYMMDD`, `Utf8`/`LargeUtf8`/`Utf8View`/`Dictionary` as `YYYYMMDD` or
//! `YYYY-MM-DD`), and fails closed when `date_col` is missing or 0 rows remain.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BooleanArray, Date32Array, Date64Array, DictionaryArray, Int8Array,
    Int16Array, Int32Array, Int64Array, LargeStringArray, StringArray, StringViewArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow::compute::filter_record_batch;
use arrow::datatypes::{
    DataType, Field, Int8Type, Int16Type, Int32Type, Int64Type, Schema, SchemaRef, TimeUnit,
    UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow::record_batch::RecordBatch;
use chrono::{Datelike, NaiveDate};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::DataError;

const EPOCH_CE_DAYS: i32 = 719_163; // 1970-01-01 in chrono::Datelike::num_days_from_ce()

#[inline]
fn naive_date_to_ymd_i64(d: NaiveDate) -> i64 {
    i64::from(d.year()) * 10_000 + i64::from(d.month()) * 100 + i64::from(d.day())
}

#[inline]
fn naive_date_to_epoch_days(d: NaiveDate) -> i32 {
    d.num_days_from_ce() - EPOCH_CE_DAYS
}

/// Normalize a date string (`"YYYY-MM-DD"` or `"YYYYMMDD"` or general hyphenated)
/// by stripping `'-'` and comparing lexicographically against `ymd_str` (`"YYYYMMDD"`),
/// matching `pl.col(date_col).cast(pl.Utf8).str.replace_all("-", "") <= ymd_str`.
#[inline]
fn str_date_le_ymd(s: &str, ymd_str: &str) -> bool {
    if !s.contains('-') {
        return s <= ymd_str;
    }
    let normalized: String = s.chars().filter(|&c| c != '-').collect();
    normalized.as_str() <= ymd_str
}

/// Parse a `YYYYMMDD` or `YYYY-MM-DD` string into an integer `YYYYMMDD`.
fn parse_date_str_to_ymd(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() >= 8 && b[0..8].iter().all(u8::is_ascii_digit) {
        let mut v: i64 = 0;
        for &ch in &b[0..8] {
            v = v * 10 + i64::from(ch - b'0');
        }
        return Some(v);
    }
    if b.len() >= 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit)
    {
        let y = i64::from(b[0] - b'0') * 1000
            + i64::from(b[1] - b'0') * 100
            + i64::from(b[2] - b'0') * 10
            + i64::from(b[3] - b'0');
        let m = i64::from(b[5] - b'0') * 10 + i64::from(b[6] - b'0');
        let d = i64::from(b[8] - b'0') * 10 + i64::from(b[9] - b'0');
        return Some(y * 10_000 + m * 100 + d);
    }
    None
}

/// Recursively collect all `*.parquet` files under `dir`, sorted deterministically.
fn collect_parquet_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), DataError> {
    let entries = std::fs::read_dir(dir).map_err(|e| DataError::Storage {
        stage: "parquet_filter".into(),
        reason: format!("failed to read directory {}: {e}", dir.display()),
    })?;
    let mut children: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| DataError::Storage {
            stage: "parquet_filter".into(),
            reason: format!("failed to read directory entry in {}: {e}", dir.display()),
        })?;
        children.push(entry.path());
    }
    children.sort();
    for path in children {
        if path.is_dir() {
            collect_parquet_files(&path, out)?;
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("parquet"))
        {
            out.push(path);
        }
    }
    Ok(())
}

/// Extract Hive `key=value` directory segments from `file_path` relative to `root`.
fn extract_hive_kv(root: &Path, file_path: &Path) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let rel = file_path.strip_prefix(root).unwrap_or(file_path);
    if let Some(parent) = rel.parent() {
        for comp in parent.components() {
            if let Some(seg) = comp.as_os_str().to_str()
                && let Some((k, v)) = seg.split_once('=')
                && !k.is_empty()
            {
                map.insert(k.to_string(), v.to_string());
            }
        }
    }
    map
}

/// Check if a Hive-partitioned file can be skipped because its directory partition
/// is strictly after `trunc_date`.
fn hive_file_exceeds_trunc(
    hive_kv: &BTreeMap<String, String>,
    date_col: &str,
    trunc_date: NaiveDate,
    trunc_ymd: i64,
) -> bool {
    if let Some(val) = hive_kv.get(date_col)
        && let Some(ymd) = parse_date_str_to_ymd(val)
        && ymd > trunc_ymd
    {
        return true;
    }
    if let Some(y_str) = hive_kv.get("year")
        && let Ok(y) = y_str.parse::<i32>()
        && y > trunc_date.year()
    {
        return true;
    }
    false
}

/// Evaluate `col <= trunc_date` for any supported Arrow date/timestamp/int/string/dict column.
fn build_date_le_mask(
    col: &dyn Array,
    trunc_date: NaiveDate,
    trunc_days: i32,
    trunc_ymd: i64,
    ymd_str: &str,
) -> Result<BooleanArray, DataError> {
    let len = col.len();
    match col.data_type() {
        DataType::Date32 => {
            let arr =
                col.as_any()
                    .downcast_ref::<Date32Array>()
                    .ok_or_else(|| DataError::Contract {
                        detail: "failed to downcast Date32Array".into(),
                    })?;
            Ok((0..len)
                .map(|i| (!arr.is_null(i)).then(|| arr.value(i) <= trunc_days))
                .collect())
        }
        DataType::Date64 => {
            let arr =
                col.as_any()
                    .downcast_ref::<Date64Array>()
                    .ok_or_else(|| DataError::Contract {
                        detail: "failed to downcast Date64Array".into(),
                    })?;
            let td = i64::from(trunc_days);
            Ok((0..len)
                .map(|i| (!arr.is_null(i)).then(|| arr.value(i).div_euclid(86_400_000) <= td))
                .collect())
        }
        DataType::Timestamp(unit, _) => {
            let td = i64::from(trunc_days);
            match unit {
                TimeUnit::Second => {
                    let arr = col
                        .as_any()
                        .downcast_ref::<TimestampSecondArray>()
                        .ok_or_else(|| DataError::Contract {
                            detail: "failed to downcast TimestampSecondArray".into(),
                        })?;
                    Ok((0..len)
                        .map(|i| (!arr.is_null(i)).then(|| arr.value(i).div_euclid(86_400) <= td))
                        .collect())
                }
                TimeUnit::Millisecond => {
                    let arr = col
                        .as_any()
                        .downcast_ref::<TimestampMillisecondArray>()
                        .ok_or_else(|| DataError::Contract {
                            detail: "failed to downcast TimestampMillisecondArray".into(),
                        })?;
                    Ok((0..len)
                        .map(|i| {
                            (!arr.is_null(i)).then(|| arr.value(i).div_euclid(86_400_000) <= td)
                        })
                        .collect())
                }
                TimeUnit::Microsecond => {
                    let arr = col
                        .as_any()
                        .downcast_ref::<TimestampMicrosecondArray>()
                        .ok_or_else(|| DataError::Contract {
                            detail: "failed to downcast TimestampMicrosecondArray".into(),
                        })?;
                    Ok((0..len)
                        .map(|i| {
                            (!arr.is_null(i)).then(|| arr.value(i).div_euclid(86_400_000_000) <= td)
                        })
                        .collect())
                }
                TimeUnit::Nanosecond => {
                    let arr = col
                        .as_any()
                        .downcast_ref::<TimestampNanosecondArray>()
                        .ok_or_else(|| DataError::Contract {
                            detail: "failed to downcast TimestampNanosecondArray".into(),
                        })?;
                    Ok((0..len)
                        .map(|i| {
                            (!arr.is_null(i))
                                .then(|| arr.value(i).div_euclid(86_400_000_000_000) <= td)
                        })
                        .collect())
                }
            }
        }
        DataType::Int8 => {
            let arr =
                col.as_any()
                    .downcast_ref::<Int8Array>()
                    .ok_or_else(|| DataError::Contract {
                        detail: "failed to downcast Int8Array".into(),
                    })?;
            Ok((0..len)
                .map(|i| (!arr.is_null(i)).then(|| i64::from(arr.value(i)) <= trunc_ymd))
                .collect())
        }
        DataType::Int16 => {
            let arr =
                col.as_any()
                    .downcast_ref::<Int16Array>()
                    .ok_or_else(|| DataError::Contract {
                        detail: "failed to downcast Int16Array".into(),
                    })?;
            Ok((0..len)
                .map(|i| (!arr.is_null(i)).then(|| i64::from(arr.value(i)) <= trunc_ymd))
                .collect())
        }
        DataType::Int32 => {
            let arr =
                col.as_any()
                    .downcast_ref::<Int32Array>()
                    .ok_or_else(|| DataError::Contract {
                        detail: "failed to downcast Int32Array".into(),
                    })?;
            Ok((0..len)
                .map(|i| (!arr.is_null(i)).then(|| i64::from(arr.value(i)) <= trunc_ymd))
                .collect())
        }
        DataType::Int64 => {
            let arr =
                col.as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| DataError::Contract {
                        detail: "failed to downcast Int64Array".into(),
                    })?;
            Ok((0..len)
                .map(|i| (!arr.is_null(i)).then(|| arr.value(i) <= trunc_ymd))
                .collect())
        }
        DataType::UInt8 => {
            let arr =
                col.as_any()
                    .downcast_ref::<UInt8Array>()
                    .ok_or_else(|| DataError::Contract {
                        detail: "failed to downcast UInt8Array".into(),
                    })?;
            Ok((0..len)
                .map(|i| (!arr.is_null(i)).then(|| i64::from(arr.value(i)) <= trunc_ymd))
                .collect())
        }
        DataType::UInt16 => {
            let arr =
                col.as_any()
                    .downcast_ref::<UInt16Array>()
                    .ok_or_else(|| DataError::Contract {
                        detail: "failed to downcast UInt16Array".into(),
                    })?;
            Ok((0..len)
                .map(|i| (!arr.is_null(i)).then(|| i64::from(arr.value(i)) <= trunc_ymd))
                .collect())
        }
        DataType::UInt32 => {
            let arr =
                col.as_any()
                    .downcast_ref::<UInt32Array>()
                    .ok_or_else(|| DataError::Contract {
                        detail: "failed to downcast UInt32Array".into(),
                    })?;
            Ok((0..len)
                .map(|i| (!arr.is_null(i)).then(|| i64::from(arr.value(i)) <= trunc_ymd))
                .collect())
        }
        DataType::UInt64 => {
            let arr =
                col.as_any()
                    .downcast_ref::<UInt64Array>()
                    .ok_or_else(|| DataError::Contract {
                        detail: "failed to downcast UInt64Array".into(),
                    })?;
            let u_ymd = trunc_ymd as u64;
            Ok((0..len)
                .map(|i| (!arr.is_null(i)).then(|| arr.value(i) <= u_ymd))
                .collect())
        }
        DataType::Utf8 => {
            let arr =
                col.as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| DataError::Contract {
                        detail: "failed to downcast StringArray".into(),
                    })?;
            Ok((0..len)
                .map(|i| (!arr.is_null(i)).then(|| str_date_le_ymd(arr.value(i), ymd_str)))
                .collect())
        }
        DataType::LargeUtf8 => {
            let arr = col
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .ok_or_else(|| DataError::Contract {
                    detail: "failed to downcast LargeStringArray".into(),
                })?;
            Ok((0..len)
                .map(|i| (!arr.is_null(i)).then(|| str_date_le_ymd(arr.value(i), ymd_str)))
                .collect())
        }
        DataType::Utf8View => {
            let arr = col
                .as_any()
                .downcast_ref::<StringViewArray>()
                .ok_or_else(|| DataError::Contract {
                    detail: "failed to downcast StringViewArray".into(),
                })?;
            Ok((0..len)
                .map(|i| (!arr.is_null(i)).then(|| str_date_le_ymd(arr.value(i), ymd_str)))
                .collect())
        }
        DataType::Dictionary(key_ty, _) => {
            macro_rules! eval_dict {
                ($k:ty) => {{
                    let dict = col
                        .as_any()
                        .downcast_ref::<DictionaryArray<$k>>()
                        .ok_or_else(|| DataError::Contract {
                            detail: "failed to downcast DictionaryArray".into(),
                        })?;
                    let val_mask = build_date_le_mask(
                        dict.values().as_ref(),
                        trunc_date,
                        trunc_days,
                        trunc_ymd,
                        ymd_str,
                    )?;
                    let keys = dict.keys();
                    Ok((0..len)
                        .map(|i| {
                            if dict.is_null(i) {
                                None
                            } else {
                                let k = keys.value(i) as usize;
                                if val_mask.is_null(k) {
                                    None
                                } else {
                                    Some(val_mask.value(k))
                                }
                            }
                        })
                        .collect())
                }};
            }
            match key_ty.as_ref() {
                DataType::Int8 => eval_dict!(Int8Type),
                DataType::Int16 => eval_dict!(Int16Type),
                DataType::Int32 => eval_dict!(Int32Type),
                DataType::Int64 => eval_dict!(Int64Type),
                DataType::UInt8 => eval_dict!(UInt8Type),
                DataType::UInt16 => eval_dict!(UInt16Type),
                DataType::UInt32 => eval_dict!(UInt32Type),
                DataType::UInt64 => eval_dict!(UInt64Type),
                other => Err(DataError::Contract {
                    detail: format!(
                        "audit_truncation: unsupported dictionary key type {other:?} on date column"
                    ),
                }),
            }
        }
        other => Err(DataError::Contract {
            detail: format!("audit_truncation: unsupported Arrow date column type {other:?}"),
        }),
    }
}

/// Append Hive partition columns (from directory `key=val` segments) that are absent
/// from `batch` so the materialized output Parquet contains every partition column.
fn augment_batch_with_hive_cols(
    batch: RecordBatch,
    hive_kv: &BTreeMap<String, String>,
    hive_col_names: &[String],
) -> Result<RecordBatch, DataError> {
    if hive_col_names.is_empty() {
        return Ok(batch);
    }
    let orig_schema = batch.schema();
    let n_rows = batch.num_rows();
    let mut fields: Vec<Arc<Field>> = orig_schema.fields().iter().cloned().collect();
    let mut cols: Vec<ArrayRef> = batch.columns().to_vec();
    let mut changed = false;

    for col_name in hive_col_names {
        if orig_schema.index_of(col_name).is_ok() {
            continue;
        }
        let val = hive_kv.get(col_name).map(String::as_str);
        let arr: ArrayRef = match val {
            Some(v) => Arc::new(StringArray::from(vec![v; n_rows])),
            None => Arc::new(StringArray::from(vec![Option::<&str>::None; n_rows])),
        };
        fields.push(Arc::new(Field::new(
            col_name,
            DataType::Utf8,
            val.is_none(),
        )));
        cols.push(arr);
        changed = true;
    }

    if !changed {
        return Ok(batch);
    }
    let new_schema = Arc::new(Schema::new(fields));
    RecordBatch::try_new(new_schema, cols).map_err(|e| DataError::Storage {
        stage: "parquet_filter".into(),
        reason: format!("failed to materialize Hive partition columns: {e}"),
    })
}

/// Align `batch` columns to `target_schema` (reordering by field name and casting
/// if needed across multi-file Parquet datasets).
fn align_batch_to_schema(
    batch: &RecordBatch,
    target_schema: &SchemaRef,
) -> Result<RecordBatch, DataError> {
    if batch.schema().as_ref() == target_schema.as_ref() {
        return Ok(batch.clone());
    }
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(target_schema.fields().len());
    for field in target_schema.fields() {
        let idx = batch
            .schema()
            .index_of(field.name())
            .map_err(|e| DataError::Contract {
                detail: format!(
                    "audit_truncation: schema mismatch across Parquet files (missing column {:?}): {e}",
                    field.name()
                ),
            })?;
        let col = batch.column(idx);
        if col.data_type() == field.data_type() {
            cols.push(col.clone());
        } else {
            let casted =
                arrow::compute::cast(col, field.data_type()).map_err(|e| DataError::Storage {
                    stage: "parquet_filter".into(),
                    reason: format!(
                        "failed to cast column {:?} from {:?} to {:?}: {e}",
                        field.name(),
                        col.data_type(),
                        field.data_type()
                    ),
                })?;
            cols.push(casted);
        }
    }
    RecordBatch::try_new(target_schema.clone(), cols).map_err(|e| DataError::Storage {
        stage: "parquet_filter".into(),
        reason: format!("failed to align RecordBatch to output schema: {e}"),
    })
}

/// Core physical Parquet truncation engine.
///
/// Reads `src_path` (either a single `.parquet` file or a directory tree of
/// `.parquet` files, optionally Hive-partitioned), filters strictly to rows with
/// `date_col <= trunc_date`, and writes the result to `out_path`.
///
/// Fails closed if:
/// - `src_path` does not exist or contains no `.parquet` files,
/// - `date_col` is absent from the schema (including Hive partition keys),
/// - `allow_empty == false` and 0 rows remain after physical truncation.
///
/// Returns the number of rows written to `out_path`.
pub fn filter_parquet_physically_with_options(
    src_path: &Path,
    date_col: &str,
    trunc_date: NaiveDate,
    out_path: &Path,
    partition_keys: &[String],
    allow_empty: bool,
) -> Result<usize, DataError> {
    let iso_str = trunc_date.format("%Y-%m-%d").to_string();
    let trunc_days = naive_date_to_epoch_days(trunc_date);
    let trunc_ymd = naive_date_to_ymd_i64(trunc_date);
    let ymd_str = format!("{trunc_ymd:08}");

    let (files, is_dir): (Vec<PathBuf>, bool) = if src_path.is_file() {
        (vec![src_path.to_path_buf()], false)
    } else if src_path.is_dir() {
        let mut collected = Vec::new();
        collect_parquet_files(src_path, &mut collected)?;
        if collected.is_empty() {
            return Err(DataError::Contract {
                detail: format!(
                    "audit_truncation: no .parquet files found under {}",
                    src_path.display()
                ),
            });
        }
        (collected, true)
    } else {
        return Err(DataError::Contract {
            detail: format!(
                "audit_truncation: source path does not exist: {}",
                src_path.display()
            ),
        });
    };

    let use_hive = is_dir && !partition_keys.is_empty();
    let hive_col_names: Vec<String> = if use_hive {
        // Discover all Hive partition keys present across paths + explicit partition_keys.
        let mut names: Vec<String> = partition_keys.to_vec();
        for f in &files {
            let kv = extract_hive_kv(src_path, f);
            for k in kv.keys() {
                if !names.iter().any(|existing| existing == k) {
                    names.push(k.clone());
                }
            }
        }
        names
    } else {
        Vec::new()
    };

    // Inspect the first file's schema to validate `date_col` presence up front
    // (before pruning, so a missing column always fails closed with a clear message).
    let first_file = File::open(&files[0]).map_err(|e| DataError::Storage {
        stage: "parquet_filter".into(),
        reason: format!("failed to open {}: {e}", files[0].display()),
    })?;
    let first_builder =
        ParquetRecordBatchReaderBuilder::try_new(first_file).map_err(|e| DataError::Storage {
            stage: "parquet_filter".into(),
            reason: format!(
                "failed to read parquet metadata {}: {e}",
                files[0].display()
            ),
        })?;
    let first_schema = first_builder.schema().clone();
    let has_date_col = first_schema.index_of(date_col).is_ok()
        || (use_hive && hive_col_names.iter().any(|k| k == date_col));
    if !has_date_col {
        return Err(DataError::Contract {
            detail: format!(
                "audit_truncation: date column {:?} not found in {}",
                date_col,
                src_path.display()
            ),
        });
    }

    // Build unified output schema (original schema with nullable=true for any Hive cols).
    let mut out_fields: Vec<Arc<Field>> = first_schema.fields().iter().cloned().collect();
    for h_col in &hive_col_names {
        if first_schema.index_of(h_col).is_err() {
            out_fields.push(Arc::new(Field::new(h_col, DataType::Utf8, true)));
        }
    }
    let out_schema: SchemaRef = Arc::new(Schema::new(out_fields));

    let mut filtered_batches: Vec<RecordBatch> = Vec::new();
    let mut total_rows: usize = 0;

    for file_path in &files {
        let hive_kv = if use_hive {
            extract_hive_kv(src_path, file_path)
        } else {
            BTreeMap::new()
        };
        if use_hive && hive_file_exceeds_trunc(&hive_kv, date_col, trunc_date, trunc_ymd) {
            continue;
        }

        let file = File::open(file_path).map_err(|e| DataError::Storage {
            stage: "parquet_filter".into(),
            reason: format!("failed to open {}: {e}", file_path.display()),
        })?;
        let builder =
            ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| DataError::Storage {
                stage: "parquet_filter".into(),
                reason: format!("failed to read parquet {}: {e}", file_path.display()),
            })?;
        let reader = builder.build().map_err(|e| DataError::Storage {
            stage: "parquet_filter".into(),
            reason: format!(
                "failed to build parquet reader {}: {e}",
                file_path.display()
            ),
        })?;

        for batch_res in reader {
            let raw_batch = batch_res.map_err(|e| DataError::Storage {
                stage: "parquet_filter".into(),
                reason: format!("failed to read batch from {}: {e}", file_path.display()),
            })?;
            if raw_batch.num_rows() == 0 {
                continue;
            }
            let aug_batch = if use_hive {
                augment_batch_with_hive_cols(raw_batch, &hive_kv, &hive_col_names)?
            } else {
                raw_batch
            };
            let date_idx =
                aug_batch
                    .schema()
                    .index_of(date_col)
                    .map_err(|_| DataError::Contract {
                        detail: format!(
                            "audit_truncation: date column {:?} not found in {}",
                            date_col,
                            file_path.display()
                        ),
                    })?;
            let mask = build_date_le_mask(
                aug_batch.column(date_idx).as_ref(),
                trunc_date,
                trunc_days,
                trunc_ymd,
                &ymd_str,
            )?;
            let kept = filter_record_batch(&aug_batch, &mask).map_err(|e| DataError::Storage {
                stage: "parquet_filter".into(),
                reason: format!("failed to filter batch: {e}"),
            })?;
            if kept.num_rows() > 0 {
                let aligned = align_batch_to_schema(&kept, &out_schema)?;
                total_rows += aligned.num_rows();
                filtered_batches.push(aligned);
            }
        }
    }

    if total_rows == 0 && !allow_empty {
        return Err(DataError::Contract {
            detail: format!(
                "audit_truncation: physical truncation at {iso_str} left 0 rows in {}",
                src_path.display()
            ),
        });
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| DataError::Storage {
            stage: "parquet_filter".into(),
            reason: format!("failed to create output dir {}: {e}", parent.display()),
        })?;
    }

    let out_file = File::create(out_path).map_err(|e| DataError::Storage {
        stage: "parquet_filter".into(),
        reason: format!(
            "failed to create output parquet {}: {e}",
            out_path.display()
        ),
    })?;
    let mut writer = ArrowWriter::try_new(out_file, out_schema.clone(), None).map_err(|e| {
        DataError::Storage {
            stage: "parquet_filter".into(),
            reason: format!("failed to initialize Parquet writer: {e}"),
        }
    })?;
    if filtered_batches.is_empty() {
        let empty = RecordBatch::new_empty(out_schema);
        writer.write(&empty).map_err(|e| DataError::Storage {
            stage: "parquet_filter".into(),
            reason: format!("failed to write empty batch: {e}"),
        })?;
    } else {
        for batch in &filtered_batches {
            writer.write(batch).map_err(|e| DataError::Storage {
                stage: "parquet_filter".into(),
                reason: format!("failed to write filtered batch: {e}"),
            })?;
        }
    }
    writer.close().map_err(|e| DataError::Storage {
        stage: "parquet_filter".into(),
        reason: format!("failed to finalize output parquet: {e}"),
    })?;

    Ok(total_rows)
}

/// Physically filter a panel Parquet file or directory to strictly `date_col <= trunc_date`
/// (zero future rows / zero future symbols). Fails closed if `date_col` is missing or 0 rows remain.
pub fn filter_parquet_physically(
    src_path: &Path,
    date_col: &str,
    trunc_date: NaiveDate,
    out_path: &Path,
    partition_keys: &[String],
) -> Result<usize, DataError> {
    filter_parquet_physically_with_options(
        src_path,
        date_col,
        trunc_date,
        out_path,
        partition_keys,
        false,
    )
}

/// Physically truncate a calendar Parquet file to `<= trunc_date`, auto-detecting
/// the date column (`trade_date`, `cal_date`, `date`, or the first column).
pub fn filter_calendar_parquet_physically(
    src_path: &Path,
    trunc_date: NaiveDate,
    out_path: &Path,
) -> Result<usize, DataError> {
    let file = File::open(src_path).map_err(|e| DataError::Storage {
        stage: "parquet_filter".into(),
        reason: format!(
            "failed to open calendar parquet {}: {e}",
            src_path.display()
        ),
    })?;
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| DataError::Storage {
            stage: "parquet_filter".into(),
            reason: format!(
                "failed to read calendar parquet schema {}: {e}",
                src_path.display()
            ),
        })?;
    let schema = builder.schema();
    if schema.fields().is_empty() {
        return Err(DataError::Contract {
            detail: format!(
                "audit_truncation: calendar parquet {} has 0 columns",
                src_path.display()
            ),
        });
    }
    let cal_col = ["trade_date", "cal_date", "date"]
        .into_iter()
        .find(|c| schema.index_of(c).is_ok())
        .unwrap_or_else(|| schema.field(0).name().as_str())
        .to_string();

    filter_parquet_physically_with_options(src_path, &cal_col, trunc_date, out_path, &[], true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Date32Array, Date64Array, Float64Array, Int64Array, StringArray};
    use tempfile::tempdir;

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
        let d0 = naive_date_to_epoch_days(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap());
        let d1 = naive_date_to_epoch_days(NaiveDate::from_ymd_opt(2024, 1, 5).unwrap());
        let trunc = NaiveDate::from_ymd_opt(2024, 1, 3).unwrap();

        // Date32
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

        // Date64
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

        // Timestamp(Microsecond)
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

        // Int64 YYYYMMDD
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
        // Verify Hive partition column `trade_date` was materialized into output schema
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
}
