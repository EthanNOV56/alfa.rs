//! Write-side Tushare Hive/PIT mutators, JSON-to-Arrow ingestion, schema-hash
//! calculation (via L0a `Sha256Sink`), atomic table swaps, and `bak_basic`
//! backup-listing publication.
//!
//! Read-only Hive/PIT path validation, `read_parquet`, `count_rows`, and
//! `read_pit_as_of` live in L1 `alfars_data::storage::sources::tushare::hive`.
//! Bootstrap migration and table verification live in sibling `hive_migrate`.

use crate::ingest::tushare::table::partition_key;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::Sha256Hex;
use alfars_data::storage::sources::tushare::hive::{
    EMPTY_PART, archive_pit_version, batches_equal, bucket_indices, canonical_partition_value,
    checked_partition_file, concat_batches, count_rows, full_logical_path, partition_logical_path,
    pit_version_file, pit_versions, publish_file_versioned, read_parquet,
    seed_current_batch_version, validate_date_component, validate_logical_path,
    validate_path_component, write_parquet,
};
use alfars_data::storage::sources::tushare::source::required_date_text;
use anyhow::{Context, Result, bail};
use arrow::array::{
    Array, ArrayRef, BooleanArray, BooleanBuilder, Float64Array, Float64Builder, Int64Array,
    Int64Builder, LargeStringArray, NullArray, StringArray, StringBuilder,
};
use arrow::compute;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct SchemaHashTag;

pub(crate) fn partition_layout_is_canonical(root: &Path, key: &str) -> Result<bool> {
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

/// pyarrow-style type name (Python `_schema_hash` parity).
pub(crate) fn pyarrow_type_name(dt: &DataType) -> String {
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
pub(crate) fn schema_hash(fields: &[(String, DataType)]) -> String {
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
    let mut sink = Sha256Sink::new();
    let _ = sink.write_all(json.as_bytes());
    let (_, digest) = sink.finish();
    Sha256Hex::<SchemaHashTag>::from_bytes(digest).as_str()[..16].to_string()
}

pub(crate) fn schema_hash_of(schema: &SchemaRef) -> String {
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
pub(crate) fn rows_to_batch(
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
// parquet metadata & tree traversal (write/health/migrate)
// ---------------------------------------------------------------------------

pub(crate) fn read_schema(path: &Path) -> Result<SchemaRef> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .with_context(|| format!("cannot read parquet {}", path.display()))?;
    Ok(builder.schema().clone())
}

/// Recursively count rows across all `*.parquet` under a directory
/// (hive tree; never follows staging since staging lives outside hive).
pub(crate) fn count_rows_tree(root: &Path) -> Result<u64> {
    let mut total = 0u64;
    for entry in walkdir_parquet(root) {
        total += count_rows(&entry)?;
    }
    Ok(total)
}

pub(crate) fn walkdir_parquet(root: &Path) -> Vec<PathBuf> {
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

/// Validate an exact table-owned logical shape and map the one
/// pre-portability date layout onto its canonical PIT identity. Newly produced
/// paths must already be portable; only an exact
/// `date_key=timestamp/timestamp.parquet` legacy spelling is canonicalized.
fn canonical_archive_logical_path(table: &str, logical: &Path) -> Result<PathBuf> {
    validate_path_component("PIT table", table)?;
    let Some(expected_key) = partition_key(table) else {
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

/// Bootstrap a previously confirmed empty checkpoint into PIT using the
/// table's real observed schema. This is a migration/fetch operation, not a
/// query fallback: runtime PIT consumers still reject an absent version.
pub(crate) fn seed_observed_empty_version(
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

/// Capture all changed/new/deleted logical files before an atomic table
/// replacement. All files in one compaction share the same observation time.
pub(crate) fn archive_table_change_set(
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
pub(crate) fn write_partition(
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
pub(crate) fn atomic_swap_table(staging: &Path, hive_dir: &Path, backup: &Path) -> Result<()> {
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

pub(crate) fn strip_partition_key(batch: &RecordBatch, key: &str) -> Result<RecordBatch> {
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

// ---------------------------------------------------------------------------
// schema unification & normalization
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

pub(crate) fn unify_shard_schema(shards: &[PathBuf]) -> Result<SchemaRef> {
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

pub(crate) fn normalize_to_schema(batch: &RecordBatch, target: &SchemaRef) -> Result<RecordBatch> {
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
pub(crate) fn normalize_partition_col(batch: &RecordBatch, key: &str) -> Result<RecordBatch> {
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

/// Min/max string column values (e.g., trade_date bounds for instances).
pub(crate) fn col_min_max_str(batch: &RecordBatch, col: &str) -> Result<Option<(String, String)>> {
    let idx = batch.schema().index_of(col)?;
    let arr = compute::cast(batch.column(idx).as_ref(), &DataType::Utf8)?;
    let arr = arr
        .as_any()
        .downcast_ref::<StringArray>()
        .context("utf8 cast did not produce StringArray")?;
    let mut bounds: Option<(&str, &str)> = None;
    for i in 0..arr.len() {
        if arr.is_null(i) {
            continue;
        }
        let v = arr.value(i);
        bounds = Some(match bounds {
            Some((lo, hi)) => (lo.min(v), hi.max(v)),
            None => (v, v),
        });
    }
    Ok(bounds.map(|(lo, hi)| (lo.to_string(), hi.to_string())))
}

// ---------------------------------------------------------------------------
// Write-side `bak_basic` backup-listing publication (relocated from L1 legacy)
// ---------------------------------------------------------------------------

const BAK_BASIC_TABLE: &str = "bak_basic";
const BAK_MAX_DATES: usize = 64;
const BAK_MAX_VERSIONS: usize = 256;
const BAK_WORKSPACE: usize = 512 * 1024 + (7000 + 5000) * 256;
const BAK_PUBLISH_CAP: usize = 64 * 1024 * 1024;
const BAK_MAX_PATH_BYTES: usize = 4096;

fn check_bak_path_bound(path: &Path) -> Result<()> {
    if path.as_os_str().len() > BAK_MAX_PATH_BYTES {
        bail!("historical style listings: path exceeds {BAK_MAX_PATH_BYTES} bytes");
    }
    Ok(())
}

fn check_bak_timestamp(value: &str) -> Result<()> {
    let parsed = chrono::NaiveDateTime::parse_from_str(value, "%Y%m%dT%H%M%S%fZ")
        .with_context(|| format!("historical style listings: invalid timestamp {value:?}"))?;
    if parsed.format("%Y%m%dT%H%M%S%fZ").to_string() != value {
        bail!("historical style listings: noncanonical observation timestamp");
    }
    Ok(())
}

fn bak_read_dir_regular(path: &Path) -> Result<Option<std::fs::ReadDir>> {
    check_bak_path_bound(path)?;
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("historical style listings: {}", path.display())),
        Ok(meta) if !meta.file_type().is_dir() => {
            bail!("historical style listings: expected a regular directory")
        }
        Ok(_) => std::fs::read_dir(path)
            .map(Some)
            .with_context(|| format!("historical style listings: {}", path.display())),
    }
}

fn bak_only_child(parent: &Path, expected: &str, is_dir: bool) -> Result<PathBuf> {
    let mut entries = bak_read_dir_regular(parent)?
        .context("historical style listings: missing PIT directory")?;
    let entry = entries
        .next()
        .transpose()?
        .context("historical style listings: incomplete PIT revision")?;
    let kind = entry.file_type()?;
    let kind_ok = if is_dir {
        kind.is_dir()
    } else {
        kind.is_file()
    };
    if entry.file_name() != expected || !kind_ok || entries.next().transpose()?.is_some() {
        bail!("historical style listings: unexpected or incomplete PIT layout");
    }
    let path = entry.path();
    check_bak_path_bound(&path)?;
    Ok(path)
}

fn bak_partitions(root: &Path, cap: usize) -> Result<Vec<String>> {
    if cap < BAK_WORKSPACE {
        bail!("historical style listings: metadata workspace exceeds grant");
    }
    let mut dates = Vec::new();
    if let Some(entries) = bak_read_dir_regular(&root.join("pit").join(BAK_BASIC_TABLE))? {
        for entry in entries {
            if dates.len() == BAK_MAX_DATES {
                bail!("historical style listings: more than {BAK_MAX_DATES} snapshot dates");
            }
            let entry = entry?;
            check_bak_path_bound(&entry.path())?;
            if !entry.file_type()?.is_dir() {
                bail!("historical style listings: snapshot date is not a regular directory");
            }
            let name = entry.file_name();
            let day = name
                .to_str()
                .and_then(|s| s.strip_prefix("trade_date="))
                .context("historical style listings: invalid snapshot partition")?;
            validate_date_component("listing date", day)?;
            dates.push(day.to_owned());
        }
    }
    dates.sort();
    Ok(dates)
}

fn bak_latest_revision(
    root: &Path,
    day: &str,
    cutoff: &str,
    cap: usize,
) -> Result<(Option<(String, PathBuf)>, usize)> {
    if cap < BAK_WORKSPACE {
        bail!("historical style listings: metadata workspace exceeds grant");
    }
    validate_date_component("listing date", day)?;
    check_bak_timestamp(cutoff)?;
    let parent = root
        .join("pit")
        .join(BAK_BASIC_TABLE)
        .join(format!("trade_date={day}"));
    if bak_read_dir_regular(&parent)?.is_none() {
        return Ok((None, 0));
    }
    let version_root = bak_only_child(&parent, &format!("_file={day}.parquet"), true)?;
    let mut chosen: Option<(String, PathBuf)> = None;
    let mut count = 0usize;
    for entry in bak_read_dir_regular(&version_root)?
        .context("historical style listings: missing version directory")?
    {
        if count == BAK_MAX_VERSIONS {
            bail!("historical style listings: more than {BAK_MAX_VERSIONS} PIT revisions");
        }
        count += 1;
        let entry = entry?;
        check_bak_path_bound(&entry.path())?;
        if !entry.file_type()?.is_dir() {
            bail!("historical style listings: PIT revision is not a regular directory");
        }
        let name = entry.file_name();
        let observed = name
            .to_str()
            .and_then(|s| s.strip_prefix("observed_at="))
            .context("historical style listings: invalid PIT revision name")?;
        check_bak_timestamp(observed)?;
        let file = bak_only_child(&entry.path(), "data.parquet", false)?;
        if observed <= cutoff
            && chosen
                .as_ref()
                .is_none_or(|(prior, _)| observed > prior.as_str())
        {
            chosen = Some((observed.to_owned(), file));
        }
    }
    if count == 0 {
        bail!("historical style listings: empty PIT revision directory");
    }
    Ok((chosen, count))
}

fn bak_cell_str(batch: &RecordBatch, name: &str, row: usize) -> Option<String> {
    let array = batch.column_by_name(name)?;
    if array.is_null(row) {
        return None;
    }
    if let Some(a) = array.as_any().downcast_ref::<StringArray>() {
        return Some(a.value(row).to_string());
    }
    if let Some(a) = array.as_any().downcast_ref::<LargeStringArray>() {
        return Some(a.value(row).to_string());
    }
    None
}

fn validate_backup_listing_batch(batch: &RecordBatch, day: &str) -> Result<BTreeMap<String, i64>> {
    validate_date_component("listing date", day)?;
    if batch.num_rows() == 0 || batch.num_rows() >= 7000 {
        bail!("historical style listings: empty or possibly truncated backup listing response");
    }
    let mut rows = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for row in 0..batch.num_rows() {
        let symbol = bak_cell_str(batch, "ts_code", row)
            .context("historical style listings: listing row lacks symbol")?;
        if symbol.len() != 9
            || !symbol.as_bytes()[..6].iter().all(u8::is_ascii_digit)
            || ![".SH", ".SZ", ".BJ"].iter().any(|s| symbol.ends_with(s))
        {
            bail!("historical style listings: invalid listing symbol");
        }
        let observed = required_date_text(batch, "trade_date", row)
            .map_err(|detail| anyhow::anyhow!("historical style listings: {detail}"))?;
        if observed != day || !seen.insert(symbol.clone()) {
            bail!(
                "historical style listings: inconsistent snapshot date or duplicate listing symbol"
            );
        }
        if bak_cell_str(batch, "list_date", row).as_deref() == Some("0") {
            continue;
        }
        let listed = required_date_text(batch, "list_date", row)
            .map_err(|detail| anyhow::anyhow!("historical style listings: {detail}"))?;
        if listed.as_str() > day {
            bail!("historical style listings: listing or snapshot date is inconsistent");
        }
        let listed_i64: i64 = listed
            .parse()
            .context("historical style listings: invalid listing date integer")?;
        rows.insert(symbol, listed_i64);
    }
    Ok(rows)
}

fn read_bak_bounded(path: &Path, cap: usize, sink: &mut Sha256Sink) -> Result<RecordBatch> {
    check_bak_path_bound(path)?;
    let meta = std::fs::symlink_metadata(path)
        .with_context(|| format!("historical style listings: {}", path.display()))?;
    if !meta.file_type().is_file() {
        bail!("historical style listings: snapshot is not a regular file");
    }
    let grant = cap
        .checked_sub(BAK_WORKSPACE)
        .context("historical style listings: metadata exceeds grant")?;
    if meta.len() > grant as u64 {
        bail!("historical style listings: snapshot file exceeds grant");
    }
    let mut file = File::open(path)?;
    let mut buf = [0u8; 65_536];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total
            .checked_add(n as u64)
            .context("historical style listings: file length overflow")?;
        if total > grant as u64 {
            bail!("historical style listings: snapshot file exceeded grant while reading");
        }
        sink.write_all(&buf[..n])?;
    }
    let metadata = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    let rows = metadata.metadata().file_metadata().num_rows();
    if !(1..7000).contains(&rows) {
        bail!("historical style listings: snapshot row count outside 1..7000 before decode");
    }
    drop(metadata);
    read_parquet(path)
}

/// Publish one validated `bak_basic` historical listing snapshot into Hive and PIT.
pub(crate) fn publish_backup_listing(
    root: &Path,
    day: &str,
    observed: &str,
    batch: &RecordBatch,
) -> Result<()> {
    check_bak_timestamp(observed)?;
    validate_backup_listing_batch(batch, day)?;
    let dates = bak_partitions(root, BAK_PUBLISH_CAP)?;
    if !dates.iter().any(|date| date == day) && dates.len() == BAK_MAX_DATES {
        bail!("historical style listings: new snapshot would exceed {BAK_MAX_DATES} dates");
    }
    let (latest, count) =
        bak_latest_revision(root, day, "99991231T235959999999999Z", BAK_PUBLISH_CAP)?;
    let current = checked_partition_file(&root.join("hive"), BAK_BASIC_TABLE, "trade_date", day)?;
    let logical = partition_logical_path("trade_date", day)?;
    let mut sink = Sha256Sink::new();
    let prior = latest
        .as_ref()
        .map(|(_, path)| read_bak_bounded(path, BAK_PUBLISH_CAP / 2, &mut sink))
        .transpose()?;
    if let Some(prior) = &prior {
        validate_backup_listing_batch(prior, day)?;
    }
    if current.exists() {
        let existing = read_bak_bounded(&current, BAK_PUBLISH_CAP / 2, &mut sink)?;
        if prior.as_ref() != Some(&existing) {
            bail!("historical style listings: current backup listing differs from latest PIT");
        }
    }
    let _ = sink.finish();
    if prior.as_ref() != Some(batch) {
        if latest
            .as_ref()
            .is_some_and(|(at, _)| observed <= at.as_str())
        {
            bail!("historical style listings: changed observation timestamp must increase");
        }
        if count == BAK_MAX_VERSIONS {
            bail!(
                "historical style listings: new observation would exceed {BAK_MAX_VERSIONS} revisions"
            );
        }
    }
    publish_file_versioned(
        &current,
        &root.join("pit"),
        BAK_BASIC_TABLE,
        &logical,
        observed,
        batch,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_data::storage::sources::tushare::hive::{
        delete_file_versioned, partition_file, read_pit_as_of,
    };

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
    fn tushare_schema_hash_matches_python_json_dumps() {
        let fields = vec![
            ("ts_code".to_string(), DataType::Utf8),
            ("end_date".to_string(), DataType::Utf8),
            ("revenue".to_string(), DataType::Float64),
        ];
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
            archive_table_change_set(&pit, "income", &current_root, &staging_root, observed_at)
                .unwrap(),
            1
        );
        assert!(current.exists());
        let deleted = read_pit_as_of(&pit, "income", logical, observed_at)
            .unwrap()
            .unwrap();
        assert!(deleted.is_deleted);
    }

    #[test]
    fn publish_backup_listing_enforces_schema_and_monotonic_timestamp_synthetic() {
        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("name", DataType::Utf8, false),
            Field::new("list_date", DataType::Utf8, false),
        ]));
        let batch_a = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["20180102", "20180102"])),
                Arc::new(StringArray::from(vec!["000001.SZ", "603161.SH"])),
                Arc::new(StringArray::from(vec!["SYNTH_A", "SYNTH_B"])),
                Arc::new(StringArray::from(vec!["19910403", "0"])),
            ],
        )
        .unwrap();
        let batch_b = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["20180102"])),
                Arc::new(StringArray::from(vec!["000001.SZ"])),
                Arc::new(StringArray::from(vec!["SYNTH_A"])),
                Arc::new(StringArray::from(vec!["19910403"])),
            ],
        )
        .unwrap();

        let t1 = "20261001T010000000000000Z";
        let t2 = "20261002T010000000000000Z";
        publish_backup_listing(dir.path(), "20180102", t1, &batch_a).unwrap();
        // Unchanged content with earlier timestamp is idempotent.
        publish_backup_listing(
            dir.path(),
            "20180102",
            "20260930T010000000000000Z",
            &batch_a,
        )
        .unwrap();
        // Changed content with non-increasing timestamp fails closed.
        assert!(publish_backup_listing(dir.path(), "20180102", t1, &batch_b).is_err());
        // Changed content with strictly increasing timestamp succeeds.
        publish_backup_listing(dir.path(), "20180102", t2, &batch_b).unwrap();
        // Noncanonical timestamp rejected.
        assert!(
            publish_backup_listing(dir.path(), "20180102", "20261003T0100002Z", &batch_b).is_err()
        );
    }
}
