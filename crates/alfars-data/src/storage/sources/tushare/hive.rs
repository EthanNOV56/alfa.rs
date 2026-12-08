//! Read-side Tushare Hive/PIT Parquet I/O, portable path validation, and
//! versioned PIT observation resolution.
//!
//! Write-side fetchers, schema hashing, JSON-to-Arrow ingestion, and bootstrap
//! migration live in L4 `alfars-cli` (`alfars_cli::ingest::tushare::hive_write`).

use anyhow::{Context, Result, bail};
use arrow::array::{Array, StringArray, UInt32Array};
use arrow::compute;
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use chrono::{NaiveDate, NaiveDateTime, Utc};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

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
    checked_full_product(hive, name).expect("invalid Tushare full-product path component") // policy: allow-expect
}

pub fn checked_full_product(hive: &Path, name: &str) -> Result<PathBuf> {
    validate_path_component("table", name)?;
    let table_dir = checked_join_component(hive, "table", name)?;
    checked_join_component(&table_dir, "full product file", &format!("{name}.parquet"))
}

pub fn partition_dir(hive: &Path, table: &str, key: &str, value: &str) -> PathBuf {
    checked_partition_dir(hive, table, key, value)
        .expect("invalid Tushare partition-directory path component") // policy: allow-expect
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
        .expect("invalid Tushare partition-file path component") // policy: allow-expect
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

/// A stable, lexicographically sortable UTC observation timestamp.
pub fn pit_observed_at() -> String {
    Utc::now().format("%Y%m%dT%H%M%S%fZ").to_string()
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

pub fn count_rows(path: &Path) -> Result<u64> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .with_context(|| format!("cannot read parquet {}", path.display()))?;
    Ok(builder.metadata().file_metadata().num_rows() as u64)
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

pub fn validate_logical_path(logical: &Path) -> Result<()> {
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

pub fn pit_versions(pit: &Path, table: &str, logical: &Path) -> Result<Vec<(String, PathBuf)>> {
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

pub fn batches_equal(left: &RecordBatch, right: &RecordBatch) -> bool {
    left.schema() == right.schema()
        && left.num_rows() == right.num_rows()
        && left
            .columns()
            .iter()
            .zip(right.columns())
            .all(|(a, b)| a.as_ref() == b.as_ref())
}

pub fn archive_pit_version(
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

pub fn seed_current_batch_version(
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
        .context("utf8 cast did not produce StringArray")?;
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn tushare_pit_observation_timestamp_is_valid_and_sortable() {
        let observed_at = pit_observed_at();
        assert_eq!(observed_at.len(), 25);
        validate_observed_at(&observed_at).unwrap();
    }
}
