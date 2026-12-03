//! Parquet/hive I/O: JSON rows -> arrow batches, hive partition writing
//! (partition key stripped, `__empty__` for nulls, staging tmp + rename),
//! shard -> hive bootstrap migration with fail-closed row-count checks,
//! schema hash parity with the Python pipeline (`pyarrow` type names).

use crate::tushare::config::TushareConfig;
use crate::tushare::state::{self, FetchState, get_u64, set_bool, set_str, set_str_list, set_u64};
use crate::tushare::table::{TableKind, TableSpec, lookup};
use anyhow::{Context, Result, bail};
use arrow::array::{
    Array, ArrayRef, BooleanArray, BooleanBuilder, Float64Array, Float64Builder, Int64Array,
    Int64Builder, NullArray, StringArray, StringBuilder, UInt32Array,
};
use arrow::compute;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use chrono::{NaiveDate, NaiveDateTime, Utc};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const EMPTY_PART: &str = "__empty__";
const DATE_PARTITION_KEYS: [&str; 5] = [
    "trade_date",
    "ann_date",
    "end_date",
    "imp_date",
    "report_date",
];

/// Validate one filesystem path component against the portable Tushare
/// persistence policy. The policy is deliberately enforced on every host so
/// a dataset written on Unix remains movable to Windows.
pub fn validate_path_component(label: &str, value: &str) -> Result<()> {
    if value.is_empty()
        || matches!(value, "." | "..")
        || value.ends_with('.')
        || value.ends_with(' ')
        || value.chars().any(|character| {
            character <= '\u{1f}'
                || character == '\u{7f}'
                || matches!(
                    character,
                    '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*'
                )
        })
        || Path::new(value).components().count() != 1
        || is_windows_device_basename(value)
    {
        bail!("invalid {label} path component {value:?}")
    }
    Ok(())
}

fn is_windows_device_basename(value: &str) -> bool {
    // Win32 reserves these names even when an extension is present. It also
    // recognizes superscript 1, 2, and 3 as COM/LPT port digits.
    let basename = value
        .split('.')
        .next()
        .unwrap_or(value)
        .trim_end_matches(' ')
        .to_ascii_uppercase();
    if matches!(
        basename.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CLOCK$" | "CONIN$" | "CONOUT$"
    ) {
        return true;
    }
    ["COM", "LPT"].iter().any(|prefix| {
        basename.strip_prefix(prefix).is_some_and(|port| {
            matches!(
                port,
                "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            )
        })
    })
}

pub fn validate_date_component(label: &str, value: &str) -> Result<()> {
    validate_path_component(label, value)?;
    if !is_strict_yyyymmdd(value) {
        bail!("invalid {label} date component {value:?}; expected YYYYMMDD")
    }
    Ok(())
}

fn is_strict_yyyymmdd(value: &str) -> bool {
    value.len() == 8
        && value.bytes().all(|byte| byte.is_ascii_digit())
        && &value[..4] != "0000"
        && NaiveDate::parse_from_str(value, "%Y%m%d").is_ok()
}

fn is_strict_vendor_timestamp(value: &str) -> bool {
    let bytes = value.as_bytes();
    value.len() == 19
        && bytes.iter().enumerate().all(|(index, byte)| match index {
            4 | 7 => *byte == b'-',
            10 => *byte == b' ',
            13 | 16 => *byte == b':',
            _ => byte.is_ascii_digit(),
        })
        && &value[..4] != "0000"
        && NaiveDateTime::parse_from_str(value, "%Y-%m-%d %H:%M:%S").is_ok()
}

pub fn is_date_partition_key(key: &str) -> bool {
    DATE_PARTITION_KEYS.contains(&key)
}

/// Canonicalize one value used in a derived Hive/PIT partition identity.
/// `__empty__` is accepted here because callers may be addressing a sentinel
/// generated from a null/missing value. Vendor literals are rejected earlier
/// by `normalize_partition_col`, where provenance is still distinguishable.
pub fn canonical_partition_value(key: &str, value: &str) -> Result<String> {
    validate_path_component("partition key", key)?;
    if value == EMPTY_PART {
        return Ok(value.to_string());
    }
    if !is_date_partition_key(key) {
        validate_path_component("partition value", value)?;
        return Ok(value.to_string());
    }
    if is_strict_yyyymmdd(value) {
        validate_path_component("partition value", value)?;
        return Ok(value.to_string());
    }
    if is_strict_vendor_timestamp(value) {
        let timestamp = NaiveDateTime::parse_from_str(value, "%Y-%m-%d %H:%M:%S")?;
        let canonical = timestamp.date().format("%Y%m%d").to_string();
        validate_path_component("partition value", &canonical)?;
        return Ok(canonical);
    }
    bail!("invalid {key} partition value {value:?}; expected valid YYYYMMDD or YYYY-MM-DD HH:MM:SS")
}

pub fn checked_join_component(root: &Path, label: &str, component: &str) -> Result<PathBuf> {
    validate_path_component(label, component)?;
    Ok(root.join(component))
}

/// Product file for full tables: `hive/<table>/<table>.parquet`.
pub fn full_product(hive: &Path, name: &str) -> PathBuf {
    checked_full_product(hive, name).expect("invalid Tushare full-product path component")
}

pub fn checked_full_product(hive: &Path, name: &str) -> Result<PathBuf> {
    validate_path_component("table", name)?;
    let table_dir = checked_join_component(hive, "table", name)?;
    checked_join_component(&table_dir, "full product file", &format!("{name}.parquet"))
}

pub fn partition_dir(hive: &Path, table: &str, key: &str, value: &str) -> PathBuf {
    checked_partition_dir(hive, table, key, value)
        .expect("invalid Tushare partition-directory path component")
}

pub fn checked_partition_dir(hive: &Path, table: &str, key: &str, value: &str) -> Result<PathBuf> {
    validate_path_component("table", table)?;
    validate_path_component("partition key", key)?;
    let value = canonical_partition_value(key, value)?;
    let table_dir = checked_join_component(hive, "table", table)?;
    checked_join_component(&table_dir, "partition directory", &format!("{key}={value}"))
}

pub fn partition_file(hive: &Path, table: &str, key: &str, value: &str) -> PathBuf {
    checked_partition_file(hive, table, key, value)
        .expect("invalid Tushare partition-file path component")
}

pub fn checked_partition_file(hive: &Path, table: &str, key: &str, value: &str) -> Result<PathBuf> {
    let value = canonical_partition_value(key, value)?;
    let directory = checked_partition_dir(hive, table, key, &value)?;
    checked_join_component(&directory, "partition file", &format!("{value}.parquet"))
}

pub fn partition_exists(hive: &Path, table: &str, key: &str, value: &str) -> bool {
    partition_file(hive, table, key, value).exists()
}

pub fn checked_partition_exists(hive: &Path, table: &str, key: &str, value: &str) -> Result<bool> {
    Ok(checked_partition_file(hive, table, key, value)?.exists())
}

pub fn full_logical_path(table: &str) -> Result<PathBuf> {
    validate_path_component("table", table)?;
    let component = format!("{table}.parquet");
    validate_path_component("full logical file", &component)?;
    Ok(PathBuf::from(component))
}

pub fn partition_logical_path(key: &str, value: &str) -> Result<PathBuf> {
    let value = canonical_partition_value(key, value)?;
    let directory = format!("{key}={value}");
    let file = format!("{value}.parquet");
    validate_path_component("partition logical directory", &directory)?;
    validate_path_component("partition logical file", &file)?;
    Ok(PathBuf::from(directory).join(file))
}

pub fn checkpoint_logical_path(unit: &str) -> Result<PathBuf> {
    validate_path_component("checkpoint unit", unit)?;
    let file = format!("{unit}.parquet");
    validate_path_component("checkpoint logical file", &file)?;
    Ok(PathBuf::from("checkpoint").join(file))
}

pub fn partition_layout_is_canonical(root: &Path, key: &str) -> Result<bool> {
    if !root.is_dir() {
        return Ok(false);
    }
    let entries = std::fs::read_dir(root)
        .with_context(|| format!("cannot inspect partition layout {}", root.display()))?;
    let mut partitions = 0usize;
    for entry in entries {
        let entry = entry
            .with_context(|| format!("cannot inspect partition entry in {}", root.display()))?;
        let file_type = entry
            .file_type()
            .with_context(|| format!("cannot inspect {}", entry.path().display()))?;
        if !file_type.is_dir() {
            return Ok(false);
        }
        let directory = entry.file_name();
        let Some(directory) = directory.to_str() else {
            return Ok(false);
        };
        let Some((found_key, value)) = directory.split_once('=') else {
            return Ok(false);
        };
        if found_key != key
            || !matches!(
                canonical_partition_value(key, value).as_deref(),
                Ok(canonical) if canonical == value
            )
        {
            return Ok(false);
        }
        let expected = partition_logical_path(key, value)?;
        let mut children = std::fs::read_dir(entry.path()).with_context(|| {
            format!(
                "cannot inspect partition directory {}",
                entry.path().display()
            )
        })?;
        let Some(child) = children.next() else {
            return Ok(false);
        };
        let child = child.with_context(|| {
            format!(
                "cannot inspect partition file in {}",
                entry.path().display()
            )
        })?;
        if children.next().is_some()
            || !child
                .file_type()
                .with_context(|| format!("cannot inspect {}", child.path().display()))?
                .is_file()
            || child.path().strip_prefix(root)? != expected
        {
            return Ok(false);
        }
        partitions += 1;
    }
    Ok(partitions > 0)
}

/// A stable, lexicographically sortable UTC observation timestamp.
pub fn pit_observed_at() -> String {
    Utc::now().format("%Y%m%dT%H%M%S%fZ").to_string()
}

/// pyarrow-style type name (Python `_schema_hash` parity).
pub fn pyarrow_type_name(dt: &DataType) -> String {
    match dt {
        DataType::Null => "null".to_string(),
        DataType::Boolean => "bool".to_string(),
        DataType::Int8 => "int8".to_string(),
        DataType::Int16 => "int16".to_string(),
        DataType::Int32 => "int32".to_string(),
        DataType::Int64 => "int64".to_string(),
        DataType::UInt8 => "uint8".to_string(),
        DataType::UInt16 => "uint16".to_string(),
        DataType::UInt32 => "uint32".to_string(),
        DataType::UInt64 => "uint64".to_string(),
        DataType::Float16 => "halffloat".to_string(),
        DataType::Float32 => "float".to_string(),
        DataType::Float64 => "double".to_string(),
        DataType::Utf8 => "string".to_string(),
        DataType::LargeUtf8 => "large_string".to_string(),
        DataType::Date32 => "date32[day]".to_string(),
        DataType::Date64 => "date64[ms]".to_string(),
        DataType::Timestamp(unit, tz) => {
            let u = match unit {
                arrow::datatypes::TimeUnit::Second => "s",
                arrow::datatypes::TimeUnit::Millisecond => "ms",
                arrow::datatypes::TimeUnit::Microsecond => "us",
                arrow::datatypes::TimeUnit::Nanosecond => "ns",
            };
            match tz {
                Some(tz) => format!("timestamp[{u}, tz={tz}]"),
                None => format!("timestamp[{u}]"),
            }
        }
        other => format!("{other:?}").to_lowercase(),
    }
}

/// sha256 hex prefix 16 of `[["col","type"],...]` (Python `_schema_hash`).
pub fn schema_hash(fields: &[(String, DataType)]) -> String {
    // Python reference uses json.dumps(..., ensure_ascii=False,
    // sort_keys=True) with the default separators, including `, ` spaces.
    // Compact serde_json output hashes to a different value.
    let mut json = String::from("[");
    for (i, (name, data_type)) in fields.iter().enumerate() {
        if i > 0 {
            json.push_str(", ");
        }
        json.push('[');
        json.push_str(&serde_json::to_string(name).unwrap_or_default());
        json.push_str(", ");
        json.push_str(&serde_json::to_string(&pyarrow_type_name(data_type)).unwrap_or_default());
        json.push(']');
    }
    json.push(']');
    let digest = Sha256::digest(json.as_bytes());
    format!("{:x}", digest)[..16].to_string()
}

pub fn schema_hash_of(schema: &SchemaRef) -> String {
    schema_hash(
        &schema
            .fields()
            .iter()
            .map(|f| (f.name().clone(), f.data_type().clone()))
            .collect::<Vec<_>>(),
    )
}

// ---------------------------------------------------------------------------
// JSON rows -> arrow batch
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum ColType {
    Null,
    Bool,
    I64,
    F64,
    Utf8,
}

fn value_i64(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => s.parse::<i64>().ok(),
        _ => None,
    }
}

fn value_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => {
            let f = s.parse::<f64>().ok()?;
            if f.is_finite() { Some(f) } else { None }
        }
        _ => None,
    }
}

fn infer_col_type(values: &[&Value]) -> ColType {
    if values.iter().all(|v| v.is_null()) {
        return ColType::Null;
    }
    if values.iter().all(|v| v.is_null() || value_i64(v).is_some()) {
        return ColType::I64;
    }
    if values.iter().all(|v| v.is_null() || value_f64(v).is_some()) {
        return ColType::F64;
    }
    ColType::Utf8
}

fn build_col(values: &[&Value], ty: ColType) -> ArrayRef {
    match ty {
        ColType::Null => Arc::new(NullArray::new(values.len())),
        ColType::Bool => {
            let mut b = BooleanBuilder::new();
            for v in values {
                match v {
                    Value::Bool(x) => b.append_value(*x),
                    Value::String(s) if s == "1" || s.eq_ignore_ascii_case("true") => {
                        b.append_value(true)
                    }
                    Value::String(s) if s == "0" || s.eq_ignore_ascii_case("false") => {
                        b.append_value(false)
                    }
                    _ => b.append_null(),
                }
            }
            Arc::new(b.finish())
        }
        ColType::I64 => {
            let mut b = Int64Builder::new();
            for v in values {
                match value_i64(v) {
                    Some(x) => b.append_value(x),
                    None => b.append_null(),
                }
            }
            Arc::new(b.finish())
        }
        ColType::F64 => {
            let mut b = Float64Builder::new();
            for v in values {
                match value_f64(v) {
                    Some(x) => b.append_value(x),
                    None => b.append_null(),
                }
            }
            Arc::new(b.finish())
        }
        ColType::Utf8 => {
            let mut b = StringBuilder::new();
            for v in values {
                match v {
                    Value::Null => b.append_null(),
                    Value::String(s) => b.append_value(s),
                    Value::Number(n) => b.append_value(n.to_string()),
                    Value::Bool(x) => b.append_value(x.to_string()),
                    Value::Array(_) | Value::Object(_) => b.append_null(),
                }
            }
            Arc::new(b.finish())
        }
    }
}

/// Build a batch from tushare `{fields, items}` rows. `reference` (existing
/// parquet schema) wins by column name when every value converts; otherwise
/// the column falls back to value inference. Name-based matching also lets a
/// hive part schema omit its partition key while still anchoring every other
/// fetched column to the established Python-compatible types.
pub fn rows_to_batch(
    fields: Vec<String>,
    rows: Vec<Vec<Value>>,
    reference: Option<&SchemaRef>,
) -> Result<RecordBatch> {
    let mut types: Vec<ColType> = Vec::with_capacity(fields.len());
    for (i, name) in fields.iter().enumerate() {
        let values: Vec<&Value> = rows
            .iter()
            .map(|r| r.get(i).unwrap_or(&Value::Null))
            .collect();
        let inferred = infer_col_type(&values);
        let target = reference
            .and_then(|schema| schema.field_with_name(name).ok())
            .map(|field| {
                if field.data_type() == &DataType::Null {
                    inferred
                } else {
                    ref_type(field.data_type())
                }
            })
            .unwrap_or(inferred);
        let convertible = target == ColType::Null
            || values
                .iter()
                .all(|v| v.is_null() || value_convertible(v, target));
        types.push(if convertible { target } else { inferred });
    }
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(fields.len());
    for (i, _name) in fields.iter().enumerate() {
        let values: Vec<&Value> = rows
            .iter()
            .map(|r| r.get(i).unwrap_or(&Value::Null))
            .collect();
        arrays.push(build_col(&values, types[i]));
    }
    let schema = Arc::new(Schema::new(
        fields
            .iter()
            .zip(&arrays)
            .map(|(n, a)| Field::new(n, a.data_type().clone(), true))
            .collect::<Vec<_>>(),
    ));
    RecordBatch::try_new(schema, arrays).context("record batch construction failed")
}

fn ref_type(dt: &DataType) -> ColType {
    match dt {
        DataType::Boolean => ColType::Bool,
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => ColType::I64,
        DataType::Float16 | DataType::Float32 | DataType::Float64 => ColType::F64,
        DataType::Utf8 | DataType::LargeUtf8 => ColType::Utf8,
        _ => ColType::Utf8,
    }
}

fn value_convertible(v: &Value, ty: ColType) -> bool {
    match ty {
        ColType::Null => true,
        ColType::Bool => {
            matches!(v, Value::Bool(_))
                || matches!(v, Value::String(s) if s == "1" || s == "0"
                || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("false"))
        }
        ColType::I64 => value_i64(v).is_some(),
        ColType::F64 => value_f64(v).is_some(),
        ColType::Utf8 => true,
    }
}

// ---------------------------------------------------------------------------
// parquet read/write
// ---------------------------------------------------------------------------

pub fn write_parquet(path: &Path, batch: &RecordBatch) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("cannot create {}", parent.display()))?;
    }
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();
    let file = File::create(path).with_context(|| format!("cannot create {}", path.display()))?;
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props))
        .with_context(|| format!("cannot open parquet writer {}", path.display()))?;
    writer
        .write(batch)
        .with_context(|| format!("parquet write failed {}", path.display()))?;
    writer
        .close()
        .with_context(|| format!("parquet close failed {}", path.display()))?;
    Ok(())
}

pub fn read_parquet(path: &Path) -> Result<RecordBatch> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .with_context(|| format!("cannot read parquet {}", path.display()))?;
    let schema = builder.schema().clone();
    let reader = builder.build().context("parquet reader build failed")?;
    let batches: Vec<RecordBatch> = reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("parquet batch read failed")?;
    compute::concat_batches(&schema, &batches).context("parquet batch concat failed")
}

pub fn read_schema(path: &Path) -> Result<SchemaRef> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .with_context(|| format!("cannot read parquet {}", path.display()))?;
    Ok(builder.schema().clone())
}

pub fn count_rows(path: &Path) -> Result<u64> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .with_context(|| format!("cannot read parquet {}", path.display()))?;
    Ok(builder.metadata().file_metadata().num_rows() as u64)
}

/// Recursively count rows across all `*.parquet` under a directory
/// (hive tree; never follows staging since staging lives outside hive).
pub fn count_rows_tree(root: &Path) -> Result<u64> {
    let mut total = 0u64;
    for entry in walkdir_parquet(root) {
        total += count_rows(&entry)?;
    }
    Ok(total)
}

pub fn walkdir_parquet(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if !root.is_dir() {
        return out;
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().map(|x| x == "parquet").unwrap_or(false)
                && !p
                    .file_name()
                    .map(|n| n.to_string_lossy().contains(".tmp"))
                    .unwrap_or(false)
            {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

#[derive(Debug, Clone)]
pub struct PitSnapshot {
    /// UTC observation identifier (`YYYYMMDDTHHMMSSfffffffffZ`).
    pub observed_at: String,
    /// True when this version records deletion of the logical product.
    pub is_deleted: bool,
    /// Product rows for this observation; empty for a tombstone.
    pub batch: RecordBatch,
}

fn validate_logical_path(logical: &Path) -> Result<()> {
    if logical.as_os_str().is_empty() || logical.is_absolute() {
        bail!("PIT logical path must be non-empty and relative")
    }
    for component in logical.components() {
        let std::path::Component::Normal(component) = component else {
            bail!(
                "PIT logical path contains an unsafe component: {}",
                logical.display()
            )
        };
        let component = component
            .to_str()
            .context("PIT logical path components must be UTF-8")?;
        validate_path_component("PIT logical path", component)?;
    }
    Ok(())
}

/// Validate an exact table-owned logical shape and map the one
/// pre-portability date layout onto its canonical PIT identity. Newly produced
/// paths must already be portable; only an exact
/// `date_key=timestamp/timestamp.parquet` legacy spelling is canonicalized.
fn canonical_archive_logical_path(table: &str, logical: &Path) -> Result<PathBuf> {
    validate_path_component("PIT table", table)?;
    let Some(expected_key) = crate::tushare::table::partition_key(table) else {
        let expected = full_logical_path(table)?;
        if logical != expected {
            bail!(
                "unexpected full-table logical path for {table}: {}",
                logical.display()
            )
        }
        validate_logical_path(logical)?;
        return Ok(expected);
    };
    let mut components = logical.components();
    let (Some(std::path::Component::Normal(directory)), Some(std::path::Component::Normal(file))) =
        (components.next(), components.next())
    else {
        bail!(
            "unexpected partition logical path for {table}: {}",
            logical.display()
        )
    };
    if components.next().is_some() {
        bail!(
            "unexpected partition logical path for {table}: {}",
            logical.display()
        )
    }
    let directory = directory
        .to_str()
        .context("legacy PIT partition directory must be UTF-8")?;
    let file = file
        .to_str()
        .context("legacy PIT partition file must be UTF-8")?;
    let Some((key, value)) = directory.split_once('=') else {
        bail!(
            "unexpected partition logical path for {table}: {}",
            logical.display()
        )
    };
    if key != expected_key || file != format!("{value}.parquet") {
        bail!(
            "unexpected partition logical path for {table}: {}",
            logical.display()
        )
    }
    partition_logical_path(key, value)
}

fn validate_observed_at(observed_at: &str) -> Result<()> {
    NaiveDateTime::parse_from_str(observed_at, "%Y%m%dT%H%M%S%fZ")
        .with_context(|| format!("invalid PIT observed_at {observed_at:?}"))?;
    Ok(())
}

fn pit_logical_dir(pit: &Path, table: &str, logical: &Path) -> Result<PathBuf> {
    validate_path_component("PIT table", table)?;
    validate_logical_path(logical)?;
    let file = logical
        .file_name()
        .and_then(|name| name.to_str())
        .context("PIT logical file name must be UTF-8")?;
    let parent = logical.parent().unwrap_or_else(|| Path::new(""));
    let table_root = checked_join_component(pit, "PIT table", table)?;
    let logical_root = table_root.join(parent);
    checked_join_component(
        &logical_root,
        "PIT file projection",
        &format!("_file={file}"),
    )
}

pub fn pit_version_file(
    pit: &Path,
    table: &str,
    logical: &Path,
    observed_at: &str,
) -> Result<PathBuf> {
    validate_observed_at(observed_at)?;
    let logical_root = pit_logical_dir(pit, table, logical)?;
    let observation = checked_join_component(
        &logical_root,
        "PIT observation",
        &format!("observed_at={observed_at}"),
    )?;
    checked_join_component(&observation, "PIT data file", "data.parquet")
}

fn pit_versions(pit: &Path, table: &str, logical: &Path) -> Result<Vec<(String, PathBuf)>> {
    let root = pit_logical_dir(pit, table, logical)?;
    let mut versions = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return Ok(versions);
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(observed_at) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.strip_prefix("observed_at="))
            .map(str::to_string)
        else {
            continue;
        };
        if validate_observed_at(&observed_at).is_ok() {
            let file = path.join("data.parquet");
            if file.exists() {
                versions.push((observed_at, file));
            }
        }
    }
    versions.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(versions)
}

/// Return the newest durable observation timestamp for one logical product.
pub fn latest_pit_observed_at(pit: &Path, table: &str, logical: &Path) -> Result<Option<String>> {
    Ok(pit_versions(pit, table, logical)?
        .last()
        .map(|(observed_at, _)| observed_at.clone()))
}

fn batches_equal(left: &RecordBatch, right: &RecordBatch) -> bool {
    left.schema() == right.schema()
        && left.num_rows() == right.num_rows()
        && left
            .columns()
            .iter()
            .zip(right.columns())
            .all(|(a, b)| a.as_ref() == b.as_ref())
}

fn archive_pit_version(
    pit: &Path,
    table: &str,
    logical: &Path,
    observed_at: &str,
    batch: &RecordBatch,
) -> Result<bool> {
    if let Some((_, latest)) = pit_versions(pit, table, logical)?.last() {
        let previous = read_parquet(latest)?;
        if batches_equal(&previous, batch) {
            return Ok(false);
        }
    }
    let final_path = pit_version_file(pit, table, logical, observed_at)?;
    if final_path.exists() {
        let existing = read_parquet(&final_path)?;
        if batches_equal(&existing, batch) {
            return Ok(false);
        }
        bail!(
            "PIT timestamp collision for {table}/{} at {observed_at}",
            logical.display()
        )
    }
    let parent = final_path
        .parent()
        .context("PIT version path has no parent")?;
    std::fs::create_dir_all(parent)?;
    let tmp = parent.join(format!("data.parquet.tmp-{}", std::process::id()));
    if tmp.exists() {
        std::fs::remove_file(&tmp)?;
    }
    write_parquet(&tmp, batch)?;
    std::fs::rename(&tmp, &final_path)
        .with_context(|| format!("cannot publish PIT version {}", final_path.display()))?;
    Ok(true)
}

fn seed_current_batch_version(
    pit: &Path,
    table: &str,
    logical: &Path,
    observed_at: &str,
    batch: &RecordBatch,
) -> Result<()> {
    if pit_versions(pit, table, logical)?.is_empty() {
        // A filesystem mtime is not evidence that this system observed the
        // data at that time. The first trustworthy baseline is the explicit
        // bootstrap observation supplied by the caller.
        archive_pit_version(pit, table, logical, observed_at, batch)?;
    }
    Ok(())
}

pub fn seed_current_version(
    pit: &Path,
    table: &str,
    logical: &Path,
    current: &Path,
    observed_at: &str,
) -> Result<()> {
    if !current.exists() || !pit_versions(pit, table, logical)?.is_empty() {
        return Ok(());
    }
    let baseline = read_parquet(current)?;
    seed_current_batch_version(pit, table, logical, observed_at, &baseline)
}

/// Bootstrap a previously confirmed empty checkpoint into PIT using the
/// table's real observed schema.  This is a migration/fetch operation, not a
/// query fallback: runtime PIT consumers still reject an absent version.
pub fn seed_observed_empty_version(
    pit: &Path,
    table: &str,
    logical: &Path,
    schema_source: &Path,
    observed_at: &str,
) -> Result<()> {
    let versions = pit_versions(pit, table, logical)?;
    if versions
        .iter()
        .any(|(existing, _)| existing.as_str() <= observed_at)
    {
        return Ok(());
    }
    let empty = RecordBatch::new_empty(read_schema(schema_source)?);
    let final_path = pit_version_file(pit, table, logical, observed_at)?;
    if !final_path.exists() {
        let parent = final_path
            .parent()
            .context("empty PIT baseline has no parent")?;
        std::fs::create_dir_all(parent)?;
        let temporary = parent.join(format!("data.parquet.tmp-{}", std::process::id()));
        write_parquet(&temporary, &empty)?;
        std::fs::rename(temporary, final_path)?;
    }
    Ok(())
}

/// Publish a current Parquet product and retain every changed observation in
/// the immutable PIT tree. The logical path is relative to `hive/<table>`.
pub fn publish_file_versioned(
    current: &Path,
    pit: &Path,
    table: &str,
    logical: &Path,
    observed_at: &str,
    batch: &RecordBatch,
) -> Result<bool> {
    seed_current_version(pit, table, logical, current, observed_at)?;
    let changed = archive_pit_version(pit, table, logical, observed_at, batch)?;
    if current.exists() {
        let existing = read_parquet(current)?;
        if batches_equal(&existing, batch) {
            return Ok(changed);
        }
    }
    let parent = current
        .parent()
        .context("current product path has no parent")?;
    std::fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(
        "{}.tmp-{}",
        current
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("data.parquet"),
        std::process::id()
    ));
    if tmp.exists() {
        std::fs::remove_file(&tmp)?;
    }
    write_parquet(&tmp, batch)?;
    std::fs::rename(&tmp, current)
        .with_context(|| format!("cannot publish current product {}", current.display()))?;
    Ok(changed)
}

/// Publish an empty snapshot as a PIT tombstone, then remove the current
/// product. A missing product with no prior version is already empty.
pub fn delete_file_versioned(
    current: &Path,
    pit: &Path,
    table: &str,
    logical: &Path,
    observed_at: &str,
) -> Result<bool> {
    seed_current_version(pit, table, logical, current, observed_at)?;
    let latest = pit_versions(pit, table, logical)?.last().cloned();
    let Some((_, latest_path)) = latest else {
        return Ok(false);
    };
    let previous = read_parquet(&latest_path)?;
    let changed = if previous.num_rows() == 0 {
        false
    } else {
        archive_pit_version(
            pit,
            table,
            logical,
            observed_at,
            &RecordBatch::new_empty(previous.schema()),
        )?
    };
    if current.exists() {
        std::fs::remove_file(current)?;
    }
    Ok(changed)
}

/// Resolve before decoding so bounded Data callers can inspect actual metadata.
pub fn pit_file_as_of(
    pit: &Path,
    table: &str,
    logical: &Path,
    cutoff: &str,
) -> Result<Option<(String, PathBuf)>> {
    validate_observed_at(cutoff)?;
    Ok(pit_versions(pit, table, logical)?
        .into_iter()
        .rev()
        .find(|(observed_at, _)| observed_at.as_str() <= cutoff))
}

/// Resolve the last snapshot observed no later than `cutoff`. `None` means
/// the logical file had not yet been observed; `is_deleted` distinguishes a
/// tombstone from a live snapshot.
pub fn read_pit_as_of(
    pit: &Path,
    table: &str,
    logical: &Path,
    cutoff: &str,
) -> Result<Option<PitSnapshot>> {
    let selected = pit_file_as_of(pit, table, logical, cutoff)?;
    let Some((observed_at, path)) = selected else {
        return Ok(None);
    };
    let batch = read_parquet(&path)?;
    Ok(Some(PitSnapshot {
        observed_at,
        is_deleted: batch.num_rows() == 0,
        batch,
    }))
}

/// Capture all changed/new/deleted logical files before an atomic table
/// replacement. All files in one compaction share the same observation time.
pub fn archive_table_change_set(
    pit: &Path,
    table: &str,
    current_root: &Path,
    staging_root: &Path,
    observed_at: &str,
) -> Result<u64> {
    fn grouped_files(root: &Path, table: &str) -> Result<BTreeMap<PathBuf, Vec<PathBuf>>> {
        let mut groups: BTreeMap<PathBuf, Vec<PathBuf>> = BTreeMap::new();
        for path in walkdir_parquet(root) {
            let relative = path.strip_prefix(root)?;
            let logical = canonical_archive_logical_path(table, relative)?;
            groups.entry(logical).or_default().push(path);
        }
        for paths in groups.values_mut() {
            paths.sort();
        }
        Ok(groups)
    }

    fn grouped_batch(paths: &[PathBuf]) -> Result<RecordBatch> {
        let batches = paths
            .iter()
            .map(|path| read_parquet(path))
            .collect::<Result<Vec<_>>>()?;
        concat_batches(&batches)
    }

    fn preflight_group_schema(paths: &[PathBuf]) -> Result<()> {
        let mut schemas = paths.iter().map(|path| read_schema(path));
        let Some(first) = schemas.next() else {
            bail!("archive logical group must contain at least one file")
        };
        let first = first?;
        for schema in schemas {
            if schema? != first {
                bail!("archive logical group contains incompatible schemas")
            }
        }
        Ok(())
    }

    let current_files = grouped_files(current_root, table)?;
    let staged_files = grouped_files(staging_root, table)?;
    for paths in current_files.values().chain(staged_files.values()) {
        preflight_group_schema(paths)?;
    }
    let mut logical_files = BTreeSet::new();
    logical_files.extend(current_files.keys().cloned());
    logical_files.extend(staged_files.keys().cloned());
    // Reject a changed first observation before writing any PIT file. A
    // caller must seed the authoritative current baseline at its own earlier
    // observation before replacing it.
    for logical in &logical_files {
        let Some(current) = current_files.get(logical) else {
            continue;
        };
        if !pit_versions(pit, table, logical)?.is_empty() {
            continue;
        }
        let current = grouped_batch(current)?;
        let unchanged = staged_files
            .get(logical)
            .map(|staged| grouped_batch(staged))
            .transpose()?
            .is_some_and(|staged| batches_equal(&current, &staged));
        if !unchanged {
            bail!(
                "PIT baseline for {table}/{} must be seeded before a changed table swap",
                logical.display()
            )
        }
    }
    let mut changed = 0u64;
    for logical in logical_files {
        if let Some(paths) = current_files.get(&logical) {
            let baseline = grouped_batch(paths)?;
            seed_current_batch_version(pit, table, &logical, observed_at, &baseline)?;
        }
        if let Some(paths) = staged_files.get(&logical) {
            let batch = grouped_batch(paths)?;
            changed += archive_pit_version(pit, table, &logical, observed_at, &batch)? as u64;
        } else {
            let latest = pit_versions(pit, table, &logical)?.last().cloned();
            if let Some((_, latest_path)) = latest {
                let previous = read_parquet(&latest_path)?;
                if previous.num_rows() > 0 {
                    changed += archive_pit_version(
                        pit,
                        table,
                        &logical,
                        observed_at,
                        &RecordBatch::new_empty(previous.schema()),
                    )? as u64;
                }
            }
        }
    }
    Ok(changed)
}

/// Write one hive partition atomically: partition key column is stripped
/// from the file (design 08 F4); value lives only in the path. Null/empty
/// key values land in `__empty__` (F18).
pub fn write_partition(
    hive: &Path,
    pit: &Path,
    table: &str,
    key: &str,
    value: &str,
    observed_at: &str,
    batch: &RecordBatch,
) -> Result<bool> {
    validate_path_component("table", table)?;
    validate_path_component("partition key", key)?;
    let value = canonical_partition_value(key, value)?;
    let normalized = normalize_partition_col(batch, key)?;
    let buckets = bucket_indices(&normalized, key)?;
    if buckets.len() != 1 || !buckets.contains_key(&value) {
        bail!(
            "partition row/path identity mismatch for {table}.{key}: path={value:?}, rows={:?}",
            buckets.keys().collect::<Vec<_>>()
        )
    }
    let stripped = strip_partition_key(&normalized, key)?;
    let final_path = checked_partition_file(hive, table, key, &value)?;
    let logical = partition_logical_path(key, &value)?;
    publish_file_versioned(&final_path, pit, table, &logical, observed_at, &stripped)
}

/// Promote a fully verified staging directory while keeping recovery files
/// outside the hive tree. If a previous process stopped after moving the old
/// table aside, restore it before starting a new swap.
pub fn atomic_swap_table(staging: &Path, hive_dir: &Path, backup: &Path) -> Result<()> {
    if let Some(parent) = hive_dir.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if backup.exists() {
        if hive_dir.exists() {
            std::fs::remove_dir_all(backup)?;
        } else {
            std::fs::rename(backup, hive_dir).with_context(|| {
                format!(
                    "cannot recover {} from {}",
                    hive_dir.display(),
                    backup.display()
                )
            })?;
        }
    }
    if let Some(parent) = backup.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if hive_dir.exists() {
        std::fs::rename(hive_dir, backup)?;
    }
    if let Err(error) = std::fs::rename(staging, hive_dir) {
        if backup.exists() && !hive_dir.exists() {
            let _ = std::fs::rename(backup, hive_dir);
        }
        return Err(error).with_context(|| {
            format!(
                "cannot promote {} to {}",
                staging.display(),
                hive_dir.display()
            )
        });
    }
    if backup.exists() {
        std::fs::remove_dir_all(backup)?;
    }
    Ok(())
}

pub fn strip_partition_key(batch: &RecordBatch, key: &str) -> Result<RecordBatch> {
    let Some(idx) = batch.schema().index_of(key).ok() else {
        return Ok(batch.clone());
    };
    let schema = Arc::new(Schema::new(
        batch
            .schema()
            .fields()
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != idx)
            .map(|(_, f)| f.clone())
            .collect::<Vec<_>>(),
    ));
    let cols: Vec<ArrayRef> = batch
        .columns()
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != idx)
        .map(|(_, c)| c.clone())
        .collect();
    RecordBatch::try_new(schema, cols).context("strip partition key failed")
}

/// Bucket row indices by the partition key's normalized value.
pub fn bucket_indices(batch: &RecordBatch, key: &str) -> Result<BTreeMap<String, Vec<u32>>> {
    let mut out: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let Some(idx) = batch.schema().index_of(key).ok() else {
        out.insert(
            EMPTY_PART.to_string(),
            (0..batch.num_rows() as u32).collect(),
        );
        return Ok(out);
    };
    let col = compute::cast(batch.column(idx).as_ref(), &DataType::Utf8)
        .context("partition key cast to string failed")?;
    let arr = col
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("utf8 cast");
    for i in 0..batch.num_rows() {
        let raw = if arr.is_null(i) { "" } else { arr.value(i) };
        let value = if raw.is_empty() || raw == "nan" {
            EMPTY_PART.to_string()
        } else {
            canonical_partition_value(key, raw)?
        };
        out.entry(value).or_default().push(i as u32);
    }
    Ok(out)
}

pub fn select_rows(batch: &RecordBatch, indices: &[u32]) -> Result<RecordBatch> {
    let idx = UInt32Array::from(indices.to_vec());
    let cols = batch
        .columns()
        .iter()
        .map(|c| compute::take(c.as_ref(), &idx, None).context("row selection failed"))
        .collect::<Result<Vec<_>>>()?;
    RecordBatch::try_new(batch.schema().clone(), cols).context("selected batch construction failed")
}

pub fn concat_batches(batches: &[RecordBatch]) -> Result<RecordBatch> {
    match batches {
        [] => bail!("concat of empty batch list"),
        [b] => Ok(b.clone()),
        _ => {
            let schema = batches[0].schema().clone();
            compute::concat_batches(&schema, batches).context("batch concat failed")
        }
    }
}

// ---------------------------------------------------------------------------
// schema unification (bootstrap migrate)
// ---------------------------------------------------------------------------

fn common_type(types: &[DataType]) -> DataType {
    let non_null: Vec<&DataType> = types.iter().filter(|t| **t != DataType::Null).collect();
    if non_null.is_empty() {
        return DataType::Null;
    }
    let first = non_null[0];
    if non_null.iter().all(|t| **t == *first) {
        return first.clone();
    }
    let numeric = |t: &DataType| {
        matches!(
            t,
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Float16
                | DataType::Float32
                | DataType::Float64
        )
    };
    if non_null.iter().all(|t| numeric(t)) {
        DataType::Float64
    } else {
        DataType::Utf8
    }
}

pub fn unify_shard_schema(shards: &[PathBuf]) -> Result<SchemaRef> {
    let mut order: Vec<String> = Vec::new();
    let mut types: BTreeMap<String, Vec<DataType>> = BTreeMap::new();
    for s in shards {
        let sch = read_schema(s)?;
        for f in sch.fields() {
            if !order.iter().any(|n| n == f.name()) {
                order.push(f.name().clone());
            }
            types
                .entry(f.name().clone())
                .or_default()
                .push(f.data_type().clone());
        }
    }
    Ok(Arc::new(Schema::new(
        order
            .iter()
            .map(|n| {
                Field::new(
                    n,
                    common_type(types.get(n).map(|v| v.as_slice()).unwrap_or(&[])),
                    true,
                )
            })
            .collect::<Vec<_>>(),
    )))
}

pub fn normalize_to_schema(batch: &RecordBatch, target: &SchemaRef) -> Result<RecordBatch> {
    let mut cols = Vec::with_capacity(target.fields().len());
    for f in target.fields() {
        if let Ok(idx) = batch.schema().index_of(f.name()) {
            let c = batch.column(idx);
            if c.data_type() == f.data_type() {
                cols.push(c.clone());
            } else {
                cols.push(
                    compute::cast(c.as_ref(), f.data_type())
                        .with_context(|| format!("cast failed for {}", f.name()))?,
                );
            }
        } else {
            cols.push(null_array_of(f.data_type(), batch.num_rows()));
        }
    }
    RecordBatch::try_new(target.clone(), cols).context("normalize to schema failed")
}

fn null_array_of(dt: &DataType, len: usize) -> ArrayRef {
    match dt {
        DataType::Boolean => Arc::new(BooleanArray::from(vec![None; len])),
        DataType::Int64 => Arc::new(Int64Array::from(vec![None; len])),
        DataType::Float64 => Arc::new(Float64Array::from(vec![None; len])),
        _ => Arc::new(NullArray::new(len)),
    }
}

/// Normalize a vendor partition column before bucketing. Null/missing/empty/
/// NaN values produce `__empty__`; a literal vendor `__empty__` is rejected
/// so it cannot collide with that generated sentinel. Date keys additionally
/// canonicalize the two approved vendor shapes to valid `YYYYMMDD`.
pub fn normalize_partition_col(batch: &RecordBatch, key: &str) -> Result<RecordBatch> {
    validate_path_component("partition key", key)?;
    let nulls = Arc::new(StringArray::from(vec!["__empty__"; batch.num_rows()]));
    let Ok(idx) = batch.schema().index_of(key) else {
        let mut fields: Vec<arrow::datatypes::FieldRef> =
            batch.schema().fields().iter().cloned().collect();
        fields.push(Arc::new(Field::new(key, DataType::Utf8, true)));
        let mut cols = batch.columns().to_vec();
        cols.push(nulls);
        return RecordBatch::try_new(Arc::new(Schema::new(fields)), cols)
            .context("append partition key failed");
    };
    let col = compute::cast(batch.column(idx).as_ref(), &DataType::Utf8)
        .context("partition key cast failed")?;
    let arr = col
        .as_any()
        .downcast_ref::<StringArray>()
        .context("partition key cast did not produce StringArray")?;
    let mut b = StringBuilder::new();
    for i in 0..arr.len() {
        if arr.is_null(i) {
            b.append_value(EMPTY_PART);
        } else {
            let v = arr.value(i);
            if v.is_empty() || v == "nan" {
                b.append_value(EMPTY_PART);
            } else if v == EMPTY_PART {
                bail!("literal vendor partition value {EMPTY_PART:?} is reserved")
            } else {
                let canonical = canonical_partition_value(key, v)?;
                b.append_value(&canonical);
            }
        }
    }
    let mut fields: Vec<arrow::datatypes::FieldRef> =
        batch.schema().fields().iter().cloned().collect();
    fields[idx] = Arc::new(Field::new(key, DataType::Utf8, true));
    let mut cols = batch.columns().to_vec();
    cols[idx] = Arc::new(b.finish());
    RecordBatch::try_new(Arc::new(Schema::new(fields)), cols)
        .context("normalized partition batch failed")
}

// ---------------------------------------------------------------------------
// bootstrap migrate + verify (Phase 0)
// ---------------------------------------------------------------------------

pub const FULL_DAILY: [&str; 7] = [
    "trade_cal",
    "stock_basic",
    "shibor",
    "fund_basic",
    "etf_basic",
    "fut_basic",
    "opt_basic",
];
pub const FULL_WEEKLY: [&str; 6] = [
    "index_basic",
    "index_classify",
    "index_classify_sw2014",
    "bse_mapping",
    "new_share",
    "sge_basic",
];
pub const DATE_KIND_NAMES: [&str; 27] = [
    "daily",
    "adj_factor",
    "daily_basic",
    "top_list",
    "top_inst",
    "limit_list_d",
    "stk_limit",
    "suspend_d",
    "stock_st",
    "hsgt_top10",
    "ggt_top10",
    "hk_hold",
    "margin",
    "margin_detail",
    "margin_secs",
    "block_trade",
    "repurchase",
    "report_rc",
    "fund_daily",
    "fund_adj",
    "fund_share",
    "fut_daily",
    "fut_mapping",
    "fut_settle",
    "ft_limit",
    "sge_daily",
    "opt_daily",
];

/// Phase 0: build `hive/<table>` from shards/flat, update state. Local-only.
pub fn migrate_table(cfg: &TushareConfig, name: &str, state: &mut FetchState) -> Result<()> {
    validate_path_component("table", name)?;
    let spec = lookup(name).context("unknown table")?;
    let source_exists = match spec.kind {
        TableKind::Full => checked_join_component(
            &cfg.save_dir,
            "flat product file",
            &format!("{name}.parquet"),
        )?
        .exists(),
        _ => std::fs::read_dir(checked_join_component(&cfg.save_dir, "table", name)?)
            .map(|rd| {
                rd.flatten().any(|e| {
                    e.path()
                        .extension()
                        .map(|x| x == "parquet")
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false),
    };
    if !source_exists {
        tracing::info!("[{name}] migration source missing, skip");
        return Ok(());
    }
    let entry = state.entry(name);
    set_str(entry, "kind", kind_name(spec.kind));
    set_str(entry, "last_run", &state::now_iso());
    match spec.kind {
        TableKind::Full => migrate_full(cfg, spec, entry),
        TableKind::Classify => migrate_classify(cfg, spec, entry),
        _ => migrate_partitioned(cfg, spec, entry),
    }
}

fn kind_name(k: TableKind) -> &'static str {
    match k {
        TableKind::Full => "full",
        TableKind::Stock => "stock",
        TableKind::Date => "date",
        TableKind::Index => "index",
        TableKind::Classify => "classify",
        TableKind::IndexWeight => "index_weight",
        TableKind::Sellside => "date",
    }
}

fn migrate_full(
    cfg: &TushareConfig,
    spec: &TableSpec,
    entry: &mut serde_json::Map<String, Value>,
) -> Result<()> {
    let src = checked_join_component(
        &cfg.save_dir,
        "flat product file",
        &format!("{}.parquet", spec.name),
    )?;
    if !src.exists() {
        tracing::info!("[{}] flat missing, skip", spec.name);
        return Ok(());
    }
    let out = checked_full_product(&cfg.hive_dir(), spec.name)?;
    if out.exists() {
        let baseline_at = pit_observed_at();
        let current_root = out
            .parent()
            .context("full product has no table directory")?;
        archive_table_change_set(
            &cfg.pit_dir(),
            spec.name,
            current_root,
            current_root,
            &baseline_at,
        )?;
    }
    let batch = read_parquet(&src)?;
    let observed_at = pit_observed_at();
    publish_file_versioned(
        &out,
        &cfg.pit_dir(),
        spec.name,
        &full_logical_path(spec.name)?,
        &observed_at,
        &batch,
    )?;
    let sch = read_schema(&out)?;
    let rows = count_rows(&out)?;
    set_str(
        entry,
        "refresh_schedule",
        if FULL_DAILY.contains(&spec.name) {
            "daily"
        } else {
            "weekly"
        },
    );
    set_str(entry, "last_refresh", &state::today_yyyymmdd());
    set_str(entry, "schema_hash", &schema_hash_of(&sch));
    set_str(entry, "schema_hash_base", "product_file_schema");
    set_str(entry, "pit_policy", "immutable_partition_snapshots");
    set_bool(entry, "pit_bootstrapped", true);
    set_str(entry, "last_observed_at", &observed_at);
    set_u64(entry, "rows_total", rows);
    tracing::info!(
        "[{}] hive full -> {} ({} rows)",
        spec.name,
        out.display(),
        rows
    );
    Ok(())
}

fn migrate_classify(
    cfg: &TushareConfig,
    spec: &TableSpec,
    entry: &mut serde_json::Map<String, Value>,
) -> Result<()> {
    let observed_at = pit_observed_at();
    let checkpoint_root = checked_join_component(&cfg.save_dir, "table", spec.name)?;
    for current in walkdir_parquet(&checkpoint_root) {
        let Some(stem) = current.file_stem().and_then(|name| name.to_str()) else {
            continue;
        };
        let logical = checkpoint_logical_path(stem)?;
        let batch = read_parquet(&current)?;
        publish_file_versioned(
            &current,
            &cfg.pit_dir(),
            spec.name,
            &logical,
            &observed_at,
            &batch,
        )?;
    }
    set_str(entry, "kind", "classify");
    set_str(entry, "last_full_refresh", &state::today_yyyymmdd());
    set_str(entry, "pit_policy", "immutable_partition_snapshots");
    set_bool(entry, "pit_bootstrapped", true);
    set_str(entry, "last_observed_at", &observed_at);
    Ok(())
}

fn migrate_partitioned(
    cfg: &TushareConfig,
    spec: &TableSpec,
    entry: &mut serde_json::Map<String, Value>,
) -> Result<()> {
    let d = checked_join_component(&cfg.save_dir, "table", spec.name)?;
    let mut shards: Vec<PathBuf> = std::fs::read_dir(&d)
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().map(|x| x == "parquet").unwrap_or(false))
                .collect()
        })
        .unwrap_or_default();
    if shards.is_empty() {
        tracing::info!("[{}] no shards, skip", spec.name);
        return Ok(());
    }
    shards.sort();
    let key = crate::tushare::table::partition_key(spec.name)
        .context("partition key pending (Phase 3), state only")?;
    // Already migrated and verified -> skip (unless stale schema_hash base).
    let hive_dir = checked_join_component(&cfg.hive_dir(), "table", spec.name)?;
    if hive_dir.exists() {
        let baseline_at = pit_observed_at();
        archive_table_change_set(
            &cfg.pit_dir(),
            spec.name,
            &hive_dir,
            &hive_dir,
            &baseline_at,
        )?;
    }
    let partition_key_leaked = walkdir_parquet(&hive_dir)
        .first()
        .and_then(|path| read_schema(path).ok())
        .is_some_and(|schema| schema.index_of(key).is_ok());
    if hive_dir.exists()
        && !partition_key_leaked
        && partition_layout_is_canonical(&hive_dir, key)?
        && let Ok(n) = count_rows_tree(&hive_dir)
        && get_u64(entry, "rows_total") == Some(n)
    {
        let observed_at = pit_observed_at();
        set_str(entry, "pit_policy", "immutable_partition_snapshots");
        set_bool(entry, "pit_bootstrapped", true);
        set_str(entry, "last_observed_at", &observed_at);
        // Recompute even when the base label is already correct: older Rust
        // builds serialized the signature as compact JSON, which never
        // matched Python's json.dumps byte representation.
        refresh_hash_from_parts(entry, &hive_dir, key)?;
        tracing::info!("[{}] hive already migrated & verified, skip", spec.name);
        return Ok(());
    }
    let unified = unify_shard_schema(&shards)?;
    let file_schema = if unified.index_of(key).is_ok() {
        Arc::new(Schema::new(
            unified
                .fields()
                .iter()
                .filter(|f| f.name() != key)
                .cloned()
                .collect::<Vec<_>>(),
        ))
    } else {
        unified.clone()
    };
    let sig_hash = schema_hash_of(&file_schema);
    let staging =
        checked_join_component(&cfg.save_dir.join("_staging/migrate"), "table", spec.name)?;
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    let mut total_rows = 0u64;
    let mut inst_stats: BTreeMap<String, (String, String)> = BTreeMap::new();
    for shard in &shards {
        let shard_name = shard
            .file_name()
            .and_then(|name| name.to_str())
            .context("checkpoint file name must be UTF-8")?;
        validate_path_component("checkpoint file", shard_name)?;
        let batch = read_parquet(shard)?;
        total_rows += batch.num_rows() as u64;
        let batch = normalize_to_schema(&batch, &unified)?;
        let batch = normalize_partition_col(&batch, key)?;
        if spec.kind == TableKind::Index
            && let (Ok(Some(lo)), Ok(Some(hi))) = (
                min_str_col(&batch, "trade_date"),
                max_str_col(&batch, "trade_date"),
            )
        {
            let stem = shard
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            validate_path_component("checkpoint unit", &stem)?;
            inst_stats.insert(stem, (lo, hi));
        }
        for (value, idxs) in bucket_indices(&batch, key)? {
            let part = strip_partition_key(&select_rows(&batch, &idxs)?, key)?;
            let dir =
                checked_join_component(&staging, "partition directory", &format!("{key}={value}"))?;
            let stem = shard
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            validate_path_component("checkpoint unit", &stem)?;
            let temporary_name = format!("{stem}-{}.parquet", std::process::id());
            write_parquet(
                &checked_join_component(&dir, "staging partition file", &temporary_name)?,
                &part,
            )?;
        }
    }
    // Compact per partition: {value}.parquet (one file per partition).
    let mut partitions = 0u64;
    let mut max_date = String::new();
    for part_dir in std::fs::read_dir(&staging)? {
        let part_dir = part_dir?.path();
        if !part_dir.is_dir() {
            continue;
        }
        let value = part_dir
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.split_once('=').map(|(_, v)| v.to_string()))
            .unwrap_or_default();
        let value = canonical_partition_value(key, &value)?;
        let mut files: Vec<PathBuf> = std::fs::read_dir(&part_dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().map(|x| x == "parquet").unwrap_or(false))
            .collect();
        files.sort();
        let batches: Vec<RecordBatch> = files
            .iter()
            .map(|f| read_parquet(f))
            .collect::<Result<_>>()?;
        let merged = concat_batches(&batches)?;
        write_parquet(
            &checked_join_component(&part_dir, "partition file", &format!("{value}.parquet"))?,
            &merged,
        )?;
        for f in files {
            let _ = std::fs::remove_file(f);
        }
        partitions += 1;
        if value != EMPTY_PART
            && value.len() == 8
            && value.chars().all(|c| c.is_ascii_digit())
            && value > max_date
        {
            max_date = value.clone();
        }
    }
    // Fail-closed row-count check before touching the old hive.
    let stage_rows = count_rows_tree(&staging)?;
    if stage_rows != total_rows {
        bail!(
            "[{}] verify mismatch: staging={} source={}; old hive untouched, state NOT written",
            spec.name,
            stage_rows,
            total_rows
        );
    }
    let observed_at = pit_observed_at();
    archive_table_change_set(&cfg.pit_dir(), spec.name, &hive_dir, &staging, &observed_at)?;
    // Atomic swap; recovery artifacts stay outside the hive tree.
    let hive_root = cfg.hive_dir();
    std::fs::create_dir_all(&hive_root)?;
    let old_dir = checked_join_component(
        &cfg.save_dir.join("_staging/migrate"),
        "migration backup",
        &format!(".old-{}", spec.name),
    )?;
    atomic_swap_table(&staging, &hive_dir, &old_dir)?;
    set_str(entry, "schema_hash", &sig_hash);
    set_str(entry, "schema_hash_base", "part_file_schema");
    set_u64(entry, "rows_total", total_rows);
    set_u64(entry, "partitions_total", partitions);
    set_str(entry, "pit_policy", "immutable_partition_snapshots");
    set_bool(entry, "pit_bootstrapped", true);
    set_str(entry, "last_observed_at", &observed_at);
    if spec.kind == TableKind::Index {
        set_str(entry, "kind", "index_date");
        let insts = inst_stats
            .iter()
            .map(|(code, (lo, hi))| {
                let mut m = serde_json::Map::new();
                set_str(&mut m, "start", lo);
                set_str(&mut m, "merged_until", hi);
                set_str_list(&mut m, "empty_dates", &[]);
                set_str_list(&mut m, "trusted_empty_dates", &[]);
                (code.clone(), Value::Object(m))
            })
            .collect();
        entry.insert("instances".to_string(), Value::Object(insts));
        set_str(entry, "hive_partition_key", key);
    } else if DATE_KIND_NAMES.contains(&spec.name) {
        set_str(entry, "kind", "date");
        set_str(
            entry,
            "start",
            spec.start.unwrap_or(if spec.name == "report_rc" {
                "20100101"
            } else {
                "19700101"
            }),
        );
        set_str(entry, "end_date", spec.end.unwrap_or(""));
        let daily_expected = spec.name != "hk_hold";
        set_bool(entry, "daily_expected", daily_expected);
        set_str(entry, "merged_until", max_date.as_str());
        set_u64(entry, "lookback_days", 7);
        set_str(entry, "hive_partition_key", key);
        let trusted: Vec<String> = std::fs::read_dir(&d)
            .map(|rd| {
                rd.flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().map(|x| x == "empty").unwrap_or(false))
                    .filter_map(|p| p.file_stem().map(|s| s.to_string_lossy().to_string()))
                    .filter(|s| s.len() == 8 && s.chars().all(|c| c.is_ascii_digit()))
                    .collect()
            })
            .unwrap_or_default();
        set_str_list(entry, "trusted_empty_dates", &trusted);
        set_str_list(entry, "empty_dates", &[]);
        if spec.name == "hk_hold" {
            set_str(entry, "last_disclosure_date", &max_date);
        }
    } else if spec.kind == TableKind::Stock {
        set_str(entry, "refresh_strategy", "monthly_full");
        set_str(entry, "last_full_refresh", &state::today_yyyymmdd());
        set_str(entry, "hive_partition_key", key);
    } else if spec.kind == TableKind::IndexWeight {
        set_str(entry, "kind", "index_weight");
        set_str(entry, "last_full_refresh", &state::today_yyyymmdd());
        entry.insert("recent_refresh_until".to_string(), Value::Null);
        set_str(entry, "hive_partition_key", key);
    }
    tracing::info!(
        "[{}] hive {} partitions, {} rows -> {}",
        spec.name,
        partitions,
        total_rows,
        hive_dir.display()
    );
    Ok(())
}

fn refresh_hash_from_parts(
    entry: &mut serde_json::Map<String, Value>,
    hive_dir: &Path,
    key: &str,
) -> Result<()> {
    let parts: Vec<PathBuf> = walkdir_parquet(hive_dir);
    let sample = parts.first().context("no part files for hash refresh")?;
    let sch = read_schema(sample)?;
    let file_schema = if sch.index_of(key).is_ok() {
        Arc::new(Schema::new(
            sch.fields()
                .iter()
                .filter(|f| f.name() != key)
                .cloned()
                .collect::<Vec<_>>(),
        ))
    } else {
        sch
    };
    set_str(entry, "schema_hash", &schema_hash_of(&file_schema));
    set_str(entry, "schema_hash_base", "part_file_schema");
    Ok(())
}

fn min_str_col(batch: &RecordBatch, col: &str) -> Result<Option<String>> {
    let idx = batch.schema().index_of(col)?;
    let arr = compute::cast(batch.column(idx).as_ref(), &DataType::Utf8)?;
    let arr = arr.as_any().downcast_ref::<StringArray>().expect("utf8");
    Ok((0..arr.len())
        .filter(|i| !arr.is_null(*i))
        .map(|i| arr.value(i))
        .min()
        .map(String::from))
}

fn max_str_col(batch: &RecordBatch, col: &str) -> Result<Option<String>> {
    let idx = batch.schema().index_of(col)?;
    let arr = compute::cast(batch.column(idx).as_ref(), &DataType::Utf8)?;
    let arr = arr.as_any().downcast_ref::<StringArray>().expect("utf8");
    Ok((0..arr.len())
        .filter(|i| !arr.is_null(*i))
        .map(|i| arr.value(i))
        .max()
        .map(String::from))
}

/// Min/max string column values (e.g., trade_date bounds for instances).
pub fn col_min_max_str(batch: &RecordBatch, col: &str) -> Result<Option<(String, String)>> {
    let lo = min_str_col(batch, col)?;
    let hi = max_str_col(batch, col)?;
    Ok(match (lo, hi) {
        (Some(lo), Some(hi)) => Some((lo, hi)),
        _ => None,
    })
}

/// Mechanical check: hive row count == state `rows_total`.
pub fn verify_table(cfg: &TushareConfig, name: &str, state: &FetchState) -> Result<u64> {
    let spec = lookup(name).context("unknown table")?;
    let hive_dir = checked_join_component(&cfg.hive_dir(), "table", name)?;
    if !hive_dir.exists() {
        tracing::info!("[{}] no hive dir, verify skipped", name);
        return Ok(0);
    }
    let n = count_rows_tree(&hive_dir)?;
    let entry = state.tables.get(name).cloned().unwrap_or_default();
    let expect = get_u64(&entry, "rows_total");
    let ok = expect == Some(n);
    tracing::info!(
        "[{}] verify hive rows={} state={:?} match={}",
        name,
        n,
        expect,
        ok
    );
    if !ok {
        bail!("[{}] verify mismatch: hive={} state={:?}", name, n, expect);
    }
    // Read-check: every part parses as parquet (read_parquet already did).
    if spec.kind == TableKind::Full {
        let _ = read_schema(&checked_full_product(&cfg.hive_dir(), name)?)?;
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pit_batch(value: i64) -> RecordBatch {
        rows_to_batch(
            vec!["trade_date".to_string(), "value".to_string()],
            vec![vec![
                Value::String("20240102".to_string()),
                Value::Number(value.into()),
            ]],
            None,
        )
        .unwrap()
    }

    #[test]
    fn tushare_atomic_swap_recovers_interrupted_backup() {
        let dir = tempfile::tempdir().unwrap();
        let hive = dir.path().join("hive/table");
        let backup = dir.path().join("_staging/.old-table");
        let staging = dir.path().join("_staging/table");
        std::fs::create_dir_all(&backup).unwrap();
        std::fs::write(backup.join("old"), "old").unwrap();
        std::fs::create_dir_all(&staging).unwrap();
        std::fs::write(staging.join("new"), "new").unwrap();

        atomic_swap_table(&staging, &hive, &backup).unwrap();

        assert!(hive.join("new").exists());
        assert!(!hive.join("old").exists());
        assert!(!backup.exists());
    }

    #[test]
    fn tushare_vendor_path_components_fail_closed_before_write() {
        for value in ["", ".", "..", "../escape", "a/b", "a\\b", "bad\0value"] {
            assert!(validate_path_component("vendor value", value).is_err());
        }
        assert!(validate_path_component("vendor value", "000001.SZ").is_ok());
        assert!(validate_date_component("trade date", "20260815").is_ok());
        assert!(validate_date_component("trade date", "2026-08-15").is_err());

        let dir = tempfile::tempdir().unwrap();
        let escaped = dir.path().join("escape.parquet");
        let error = write_partition(
            &dir.path().join("hive"),
            &dir.path().join("pit"),
            "daily",
            "trade_date",
            "../escape",
            "20260815T000000000000000Z",
            &pit_batch(1),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid trade_date partition value")
        );
        assert!(!escaped.exists());
    }

    #[test]
    fn tushare_date_partition_real_observation_contract() {
        // Real retained stk_holdernumber observation from the 2026-08-20
        // checkpoint corpus; this is the vendor literal that triggered
        // Windows ERROR_INVALID_NAME during compaction.
        let observed = "2025-05-12 15:09:08";
        assert_eq!(
            canonical_partition_value("ann_date", observed).unwrap(),
            "20250512"
        );
        assert_eq!(
            canonical_partition_value("ann_date", "20250512").unwrap(),
            "20250512"
        );

        let batch = rows_to_batch(
            vec!["ann_date".to_string()],
            vec![
                vec![Value::String("20250512".to_string())],
                vec![Value::String(observed.to_string())],
                vec![Value::Null],
                vec![Value::String(String::new())],
                vec![Value::String("nan".to_string())],
            ],
            None,
        )
        .unwrap();
        let normalized = normalize_partition_col(&batch, "ann_date").unwrap();
        let buckets = bucket_indices(&normalized, "ann_date").unwrap();
        assert_eq!(buckets["20250512"].len(), 2);
        assert_eq!(buckets[EMPTY_PART].len(), 3);

        for malformed in [
            "20250229",
            "2025-02-29 15:09:08",
            "2025-05-12T15:09:08",
            "2025-05-12 15:09:08.000",
            "NaN",
        ] {
            assert!(canonical_partition_value("ann_date", malformed).is_err());
        }
        let literal_sentinel = rows_to_batch(
            vec!["ann_date".to_string()],
            vec![vec![Value::String(EMPTY_PART.to_string())]],
            None,
        )
        .unwrap();
        assert!(normalize_partition_col(&literal_sentinel, "ann_date").is_err());
    }

    #[test]
    fn tushare_partition_reader_path_value_identity() {
        let hive = Path::new("hive");
        let timestamp = "2025-05-12 15:09:08";
        let canonical = "20250512";
        assert_eq!(
            checked_partition_file(hive, "stk_holdernumber", "ann_date", timestamp).unwrap(),
            checked_partition_file(hive, "stk_holdernumber", "ann_date", canonical).unwrap()
        );
        assert_eq!(
            partition_logical_path("ann_date", timestamp).unwrap(),
            partition_logical_path("ann_date", canonical).unwrap()
        );
        assert_eq!(
            canonical_archive_logical_path(
                "stk_holdernumber",
                Path::new("ann_date=2025-05-12 15:09:08/2025-05-12 15:09:08.parquet")
            )
            .unwrap(),
            partition_logical_path("ann_date", canonical).unwrap()
        );
    }

    #[test]
    fn tushare_portable_path_component_policy() {
        for value in [
            "<bad>",
            "bad:name",
            "bad\"name",
            "bad|name",
            "bad?name",
            "bad*name",
            "bad\u{1f}name",
            "bad\u{7f}name",
            "trailing.",
            "trailing ",
            "CON",
            "con.parquet",
            "NUL.txt",
            "COM1",
            "com9.data",
            "LPT1",
            "COM¹.log",
            "lpt²",
            "LPT³.parquet",
        ] {
            assert!(
                validate_path_component("portable component", value).is_err(),
                "{value:?} must be rejected on every host"
            );
        }
        for value in ["000001.SZ", "report_rc", "上证指数", "alpha.beta"] {
            validate_path_component("portable component", value).unwrap();
        }
    }

    #[test]
    fn tushare_schema_hash_matches_python_json_dumps() {
        let fields = vec![
            ("ts_code".to_string(), DataType::Utf8),
            ("end_date".to_string(), DataType::Utf8),
            ("revenue".to_string(), DataType::Float64),
        ];
        // Parity anchor with the retired Python prototype's `_schema_hash`
        // semantics (69951d9:scripts/tushare_fetch.py):
        // json.dumps(sig, ensure_ascii=False, sort_keys=True).
        assert_eq!(schema_hash(&fields), "b46d2ddfde2dbf05");
    }

    #[test]
    fn tushare_pit_keeps_changed_versions_and_tombstone() {
        let dir = tempfile::tempdir().unwrap();
        let hive = dir.path().join("hive");
        let pit = dir.path().join("pit");
        let logical = Path::new("trade_date=20240102/20240102.parquet");
        let t1 = "20240103T010000000000000Z";
        let t2 = "20240103T020000000000000Z";
        let t3 = "20240103T030000000000000Z";
        let t4 = "20240103T040000000000000Z";

        assert!(
            write_partition(
                &hive,
                &pit,
                "daily",
                "trade_date",
                "20240102",
                t1,
                &pit_batch(10),
            )
            .unwrap()
        );
        assert!(
            !write_partition(
                &hive,
                &pit,
                "daily",
                "trade_date",
                "20240102",
                t2,
                &pit_batch(10),
            )
            .unwrap()
        );
        assert!(
            write_partition(
                &hive,
                &pit,
                "daily",
                "trade_date",
                "20240102",
                t3,
                &pit_batch(11),
            )
            .unwrap()
        );

        let current = partition_file(&hive, "daily", "trade_date", "20240102");
        assert!(delete_file_versioned(&current, &pit, "daily", logical, t4).unwrap());
        assert!(!current.exists());
        assert_eq!(pit_versions(&pit, "daily", logical).unwrap().len(), 3);

        let before = read_pit_as_of(&pit, "daily", logical, t2).unwrap().unwrap();
        assert!(!before.is_deleted);
        let value = before
            .batch
            .column_by_name("value")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(value.value(0), 10);

        let revised = read_pit_as_of(&pit, "daily", logical, t3).unwrap().unwrap();
        assert_eq!(revised.observed_at, t3);
        let value = revised
            .batch
            .column_by_name("value")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(value.value(0), 11);

        let deleted = read_pit_as_of(&pit, "daily", logical, t4).unwrap().unwrap();
        assert!(deleted.is_deleted);
        assert_eq!(deleted.batch.num_rows(), 0);
    }

    #[test]
    fn tushare_pit_seeds_preexisting_current_before_revision() {
        let dir = tempfile::tempdir().unwrap();
        let hive = dir.path().join("hive");
        let pit = dir.path().join("pit");
        let current = partition_file(&hive, "daily", "trade_date", "20240102");
        let old = strip_partition_key(&pit_batch(10), "trade_date").unwrap();
        write_parquet(&current, &old).unwrap();
        let baseline_at = "20240103T020000000000000Z";
        let revised_at = "20240103T030000000000000Z";

        archive_table_change_set(
            &pit,
            "daily",
            &hive.join("daily"),
            &hive.join("daily"),
            baseline_at,
        )
        .unwrap();

        write_partition(
            &hive,
            &pit,
            "daily",
            "trade_date",
            "20240102",
            revised_at,
            &pit_batch(11),
        )
        .unwrap();

        let logical = Path::new("trade_date=20240102/20240102.parquet");
        let versions = pit_versions(&pit, "daily", logical).unwrap();
        assert_eq!(versions.len(), 2);
        assert_eq!(versions[0].0, baseline_at);
        let baseline = read_pit_as_of(&pit, "daily", logical, &versions[0].0)
            .unwrap()
            .unwrap();
        let value = baseline
            .batch
            .column_by_name("value")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(value.value(0), 10);
    }

    #[test]
    fn tushare_pit_observation_timestamp_is_valid_and_sortable() {
        let observed_at = pit_observed_at();
        assert_eq!(observed_at.len(), 25);
        validate_observed_at(&observed_at).unwrap();
    }

    #[test]
    fn tushare_pit_change_set_archives_deletion_without_mutating_current() {
        let dir = tempfile::tempdir().unwrap();
        let current_root = dir.path().join("hive/income");
        let staging_root = dir.path().join("staging/income");
        let pit = dir.path().join("pit");
        let logical = Path::new("end_date=20231231/20231231.parquet");
        let current = current_root.join(logical);
        std::fs::create_dir_all(&staging_root).unwrap();
        write_parquet(
            &current,
            &strip_partition_key(&pit_batch(10), "trade_date").unwrap(),
        )
        .unwrap();
        let baseline_at = "20240103T040000000000000Z";
        let observed_at = "20240103T050000000000000Z";

        archive_table_change_set(&pit, "income", &current_root, &current_root, baseline_at)
            .unwrap();

        assert_eq!(
            archive_table_change_set(&pit, "income", &current_root, &staging_root, observed_at,)
                .unwrap(),
            1
        );
        assert!(current.exists());
        let deleted = read_pit_as_of(&pit, "income", logical, observed_at)
            .unwrap()
            .unwrap();
        assert!(deleted.is_deleted);
    }
}
