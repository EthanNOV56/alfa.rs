//! Strictly read-only Zip-wrapped Parquet archive enumeration, bounded streaming,
//! and `DataTable` loading with zip-bomb caps and date pruning (L1).
//!
//! Preserves `alfars-data ⊥ alfars-persistence`: never writes to disk. Write-side
//! migration callers (e.g. `alfars-cli::ingest::migrate`) stream entries through
//! [`stream_zip_parquet_entries`] and persist via `alfars-persistence`.

use std::collections::HashSet;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

use bytes::Bytes;
use chrono::{Datelike, NaiveDate};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::DataError;
use crate::panel::dataspec::table::{
    ColumnData, DataTable, naive_date_to_epoch_days, parse_date_str,
};
use crate::storage::fs_read::open_regular_nofollow;

/// Maximum number of archive entries allowed in one zip archive.
pub const MAX_ZIP_ENTRIES: usize = 1_024;
/// Maximum uncompressed size allowed for a single Parquet entry (512 MiB).
pub const MAX_ZIP_ENTRY_BYTES: u64 = 512 * 1024 * 1024;
/// Maximum cumulative uncompressed bytes read from one zip archive (8 GiB).
pub const MAX_ZIP_TOTAL_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Safety limits guarding against zip bombs and unsafe paths during read-only archive scans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZipLimits {
    pub max_entries: usize,
    pub max_entry_bytes: u64,
    pub max_total_bytes: u64,
    /// When `false` (strict flat-archive mode), any `/` or `\` inside entry names is rejected.
    /// When `true`, safe relative subpaths without `..`, leading `/`, `\`, or `\0` are allowed.
    pub allow_nested_paths: bool,
}

impl Default for ZipLimits {
    fn default() -> Self {
        Self {
            max_entries: MAX_ZIP_ENTRIES,
            max_entry_bytes: MAX_ZIP_ENTRY_BYTES,
            max_total_bytes: MAX_ZIP_TOTAL_BYTES,
            allow_nested_paths: false,
        }
    }
}

/// Metadata for a single `.parquet` entry inside a zip archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZipParquetEntry {
    pub archive_path: PathBuf,
    pub entry_name: String,
    pub date: Option<NaiveDate>,
    pub uncompressed_size: u64,
}

fn validate_entry_name(
    zip_path: &Path,
    name: &str,
    allow_nested_paths: bool,
) -> Result<(), DataError> {
    if name.is_empty() || name.contains('\0') || name.contains('\\') || name.contains("..") {
        return Err(DataError::Storage {
            stage: "zip_parquet".into(),
            reason: format!("unsafe zip entry path {name:?} in {}", zip_path.display()),
        });
    }
    if !allow_nested_paths && name.contains('/') {
        return Err(DataError::Storage {
            stage: "zip_parquet".into(),
            reason: format!("unsafe zip entry path {name:?} in {}", zip_path.display()),
        });
    }
    if name.starts_with('/') {
        return Err(DataError::Storage {
            stage: "zip_parquet".into(),
            reason: format!("unsafe zip entry path {name:?} in {}", zip_path.display()),
        });
    }
    for comp in Path::new(name).components() {
        if !matches!(comp, Component::Normal(_)) {
            return Err(DataError::Storage {
                stage: "zip_parquet".into(),
                reason: format!("unsafe zip entry path {name:?} in {}", zip_path.display()),
            });
        }
    }
    Ok(())
}

/// Parse an 8-digit `YYYYMMDD` or `YYYY-MM-DD` date from the filename stem of an entry.
fn parse_entry_date(entry_name: &str) -> Option<NaiveDate> {
    let file_name = entry_name.rsplit('/').next()?;
    let stem = file_name
        .strip_suffix(".parquet")
        .or_else(|| file_name.strip_suffix(".PARQUET"))?;
    let cleaned: String = stem.chars().filter(|&c| c != '-').collect();
    if cleaned.len() == 8 && cleaned.bytes().all(|b| b.is_ascii_digit()) {
        parse_date_str(&cleaned)
    } else {
        None
    }
}

/// Returns `true` iff `name` ends with `.parquet` (ASCII case-insensitive).
fn is_parquet_name(name: &str) -> bool {
    name.len() > 8 && name[name.len() - 8..].eq_ignore_ascii_case(".parquet")
}

/// Parse a 4-digit year (`YYYY`) from a `{YYYY}.zip` filename.
fn parse_zip_year(path: &Path) -> Option<i32> {
    let name = path.file_name()?.to_str()?;
    let stem = name
        .strip_suffix(".zip")
        .or_else(|| name.strip_suffix(".ZIP"))?;
    if stem.len() == 4 && stem.bytes().all(|b| b.is_ascii_digit()) {
        let y = stem.parse::<i32>().ok()?;
        (1900..=2100).contains(&y).then_some(y)
    } else {
        None
    }
}

/// Returns `true` if `path` is a `.zip` file or a directory containing at least one `.zip`
/// archive (and no direct `.parquet` files at top level).
pub fn is_zip_parquet_source(path: &Path) -> bool {
    if path.is_file() {
        return path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("zip"));
    }
    if path.is_dir()
        && let Ok(entries) = std::fs::read_dir(path)
    {
        let mut saw_zip = false;
        let mut saw_parquet_or_hive = false;
        for entry in entries.flatten() {
            let p = entry.path();
            if let Some(name) = entry.file_name().to_str() {
                if p.is_file() && name.to_ascii_lowercase().ends_with(".zip") {
                    saw_zip = true;
                } else if (p.is_file() && name.to_ascii_lowercase().ends_with(".parquet"))
                    || (p.is_dir()
                        && (name.contains('=')
                            || (name.len() == 4 && name.bytes().all(|b| b.is_ascii_digit()))))
                {
                    saw_parquet_or_hive = true;
                }
            }
        }
        return saw_zip && !saw_parquet_or_hive;
    }
    false
}

/// Discover sorted `.zip` archive paths for a single `.zip` file or directory of `{YYYY}.zip`
/// files, pruning yearly archives outside `[min_date.year(), cutoff.year()]`.
pub fn resolve_zip_archives(
    path: &Path,
    cutoff: Option<NaiveDate>,
    min_date: Option<NaiveDate>,
) -> Result<Vec<PathBuf>, DataError> {
    if !path.exists() {
        return Err(DataError::Storage {
            stage: "zip_parquet".into(),
            reason: format!(
                "FileNotFound: zip source path does not exist: {}",
                path.display()
            ),
        });
    }
    if path.is_file() {
        if let Some(year) = parse_zip_year(path)
            && (cutoff.is_some_and(|c| year > c.year())
                || min_date.is_some_and(|m| year < m.year()))
        {
            return Ok(Vec::new());
        }
        return Ok(vec![path.to_path_buf()]);
    }
    let mut zips = Vec::new();
    let entries = std::fs::read_dir(path).map_err(|e| DataError::Storage {
        stage: "zip_parquet".into(),
        reason: format!("failed to read zip directory {}: {e}", path.display()),
    })?;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| DataError::Storage {
            stage: "zip_parquet".into(),
            reason: format!("failed to read entry in {}: {e}", path.display()),
        })?;
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let is_zip = p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("zip"));
        if !is_zip {
            continue;
        }
        if let Some(year) = parse_zip_year(&p)
            && (cutoff.is_some_and(|c| year > c.year())
                || min_date.is_some_and(|m| year < m.year()))
        {
            continue;
        }
        zips.push(p);
    }
    zips.sort();
    Ok(zips)
}

/// Bounded streaming `Read` wrapper enforcing an exact uncompressed byte ceiling against zip bombs.
struct BoundedZipReader<'a, R: Read> {
    inner: &'a mut R,
    cap: u64,
    read_bytes: u64,
    exceeded: bool,
}

impl<'a, R: Read> BoundedZipReader<'a, R> {
    fn new(inner: &'a mut R, cap: u64) -> Self {
        Self {
            inner,
            cap,
            read_bytes: 0,
            exceeded: false,
        }
    }
}

impl<R: Read> Read for BoundedZipReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.exceeded {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "zip extraction exceeded byte cap",
            ));
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let remaining = self.cap.saturating_sub(self.read_bytes);
        // Probe up to remaining + 1 bytes so overflowing the exact cap is detected immediately.
        let allowed = usize::try_from(remaining.saturating_add(1))
            .unwrap_or(buf.len())
            .min(buf.len());
        let n = self.inner.read(&mut buf[..allowed])?;
        self.read_bytes = self.read_bytes.saturating_add(n as u64);
        if self.read_bytes > self.cap {
            self.exceeded = true;
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "zip extraction exceeded byte cap",
            ));
        }
        Ok(n)
    }
}

/// Enumerate `.parquet` entries inside `zip_path` without decompressing entry payloads.
/// Enforces entry-count and safe-path checks fail-closed.
pub fn list_zip_parquet_entries(
    zip_path: &Path,
    limits: &ZipLimits,
) -> Result<Vec<ZipParquetEntry>, DataError> {
    let file = open_regular_nofollow(zip_path)?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| DataError::Storage {
        stage: "zip_parquet".into(),
        reason: format!("failed to open zip archive {}: {e}", zip_path.display()),
    })?;
    if archive.len() > limits.max_entries {
        return Err(DataError::ResourceLimit {
            detail: format!(
                "zip archive {} has {} entries (limit {})",
                zip_path.display(),
                archive.len(),
                limits.max_entries
            ),
        });
    }
    let mut entries = Vec::new();
    for i in 0..archive.len() {
        let entry = archive.by_index(i).map_err(|e| DataError::Storage {
            stage: "zip_parquet".into(),
            reason: format!(
                "failed to inspect zip entry {i} in {}: {e}",
                zip_path.display()
            ),
        })?;
        let name = entry
            .name()
            .map_err(|e| DataError::Storage {
                stage: "zip_parquet".into(),
                reason: format!(
                    "invalid zip entry name at index {i} in {}: {e}",
                    zip_path.display()
                ),
            })?
            .into_owned();
        validate_entry_name(zip_path, &name, limits.allow_nested_paths)?;
        if entry.is_dir() || !is_parquet_name(&name) {
            continue;
        }
        entries.push(ZipParquetEntry {
            archive_path: zip_path.to_path_buf(),
            entry_name: name.clone(),
            date: parse_entry_date(&name),
            uncompressed_size: entry.size(),
        });
    }
    entries.sort_by(|a, b| a.entry_name.cmp(&b.entry_name));
    Ok(entries)
}

/// Stream matching `.parquet` entries inside `zip_path` through `on_entry` without writing to
/// disk, enforcing entry-count, safe-path, per-entry byte cap, cumulative byte cap, and
/// date-stem pruning `[min_date, cutoff]` before decompression.
pub fn stream_zip_parquet_entries<F>(
    zip_path: &Path,
    limits: &ZipLimits,
    cutoff: Option<NaiveDate>,
    min_date: Option<NaiveDate>,
    mut on_entry: F,
) -> Result<(), DataError>
where
    F: FnMut(&ZipParquetEntry, &mut dyn Read) -> Result<(), DataError>,
{
    let file = open_regular_nofollow(zip_path)?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| DataError::Storage {
        stage: "zip_parquet".into(),
        reason: format!("failed to open zip archive {}: {e}", zip_path.display()),
    })?;
    if archive.len() > limits.max_entries {
        return Err(DataError::ResourceLimit {
            detail: format!(
                "zip archive {} has {} entries (limit {})",
                zip_path.display(),
                archive.len(),
                limits.max_entries
            ),
        });
    }
    // Validate all entry names and collect matching indices sorted deterministically by name.
    let mut selected: Vec<(usize, ZipParquetEntry)> = Vec::new();
    for i in 0..archive.len() {
        let entry = archive.by_index(i).map_err(|e| DataError::Storage {
            stage: "zip_parquet".into(),
            reason: format!(
                "failed to inspect zip entry {i} in {}: {e}",
                zip_path.display()
            ),
        })?;
        let name = entry
            .name()
            .map_err(|e| DataError::Storage {
                stage: "zip_parquet".into(),
                reason: format!(
                    "invalid zip entry name at index {i} in {}: {e}",
                    zip_path.display()
                ),
            })?
            .into_owned();
        validate_entry_name(zip_path, &name, limits.allow_nested_paths)?;
        if entry.is_dir() || !is_parquet_name(&name) {
            continue;
        }
        let date = parse_entry_date(&name);
        if let Some(d) = date
            && (cutoff.is_some_and(|c| d > c) || min_date.is_some_and(|m| d < m))
        {
            continue;
        }
        selected.push((
            i,
            ZipParquetEntry {
                archive_path: zip_path.to_path_buf(),
                entry_name: name,
                date,
                uncompressed_size: entry.size(),
            },
        ));
    }
    selected.sort_by(|a, b| a.1.entry_name.cmp(&b.1.entry_name));

    let mut total_read = 0u64;
    for (idx, meta) in selected {
        let remaining = limits.max_total_bytes.saturating_sub(total_read);
        let entry_cap = limits.max_entry_bytes.min(remaining);
        let mut raw_entry = archive.by_index(idx).map_err(|e| DataError::Storage {
            stage: "zip_parquet".into(),
            reason: format!(
                "failed to open zip entry {} in {}: {e}",
                meta.entry_name,
                zip_path.display()
            ),
        })?;
        let mut bounded = BoundedZipReader::new(&mut raw_entry, entry_cap);
        let cb_res = on_entry(&meta, &mut bounded);
        if bounded.exceeded {
            return Err(DataError::ResourceLimit {
                detail: format!(
                    "zip extraction exceeded byte cap ({entry_cap} bytes) for entry {:?} in {}",
                    meta.entry_name,
                    zip_path.display()
                ),
            });
        }
        cb_res?;
        total_read = total_read.saturating_add(bounded.read_bytes);
    }
    Ok(())
}

fn filter_table_dates(
    table: DataTable,
    date_col: &str,
    min_date: Option<NaiveDate>,
    cutoff: Option<NaiveDate>,
) -> DataTable {
    if table.is_empty() || (min_date.is_none() && cutoff.is_none()) {
        return table;
    }
    let Some(col) = table.column(date_col) else {
        return table;
    };
    let (days, valid) = col.to_date32();
    let lo = min_date.map(naive_date_to_epoch_days);
    let hi = cutoff.map(naive_date_to_epoch_days);
    let mut all_keep = true;
    let mut keep = Vec::with_capacity(days.len());
    for (&d, &v) in days.iter().zip(valid.iter()) {
        let ok = v != 0 && lo.is_none_or(|m| d >= m) && hi.is_none_or(|c| d <= c);
        if !ok {
            all_keep = false;
        }
        keep.push(ok);
    }
    if all_keep {
        table
    } else {
        table.filter_mask(&keep)
    }
}

fn decode_parquet_bytes(
    payload: Vec<u8>,
    entry: &ZipParquetEntry,
    needed_cols: Option<&HashSet<String>>,
    date_col: Option<&str>,
    min_date: Option<NaiveDate>,
    cutoff: Option<NaiveDate>,
) -> Result<DataTable, DataError> {
    if payload.is_empty() {
        return Ok(DataTable::empty());
    }
    let builder = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(payload)).map_err(|e| {
        DataError::Storage {
            stage: "zip_parquet".into(),
            reason: format!(
                "failed to read parquet metadata for {}::{}: {e}",
                entry.archive_path.display(),
                entry.entry_name
            ),
        }
    })?;
    let arrow_schema = builder.schema().clone();
    if builder.metadata().file_metadata().num_rows() == 0 || arrow_schema.fields().is_empty() {
        return Ok(DataTable::empty());
    }
    let parquet_schema = builder.parquet_schema().clone();
    let reader = if let Some(wanted) = needed_cols {
        let mut proj_roots: Vec<usize> = Vec::new();
        for (idx, f) in arrow_schema.fields().iter().enumerate() {
            if wanted.contains(f.name()) || date_col.is_some_and(|dc| f.name() == dc) {
                proj_roots.push(idx);
            }
        }
        if proj_roots.is_empty() {
            proj_roots.push(0);
        }
        let mask = ProjectionMask::roots(&parquet_schema, proj_roots);
        builder
            .with_projection(mask)
            .with_batch_size(65_536)
            .build()
    } else {
        builder.with_batch_size(65_536).build()
    }
    .map_err(|e| DataError::Storage {
        stage: "zip_parquet".into(),
        reason: format!(
            "failed to build parquet reader for {}::{}: {e}",
            entry.archive_path.display(),
            entry.entry_name
        ),
    })?;

    let mut chunks = Vec::new();
    for batch_res in reader {
        let batch = batch_res.map_err(|e| DataError::Storage {
            stage: "zip_parquet".into(),
            reason: format!(
                "failed to read batch from {}::{}: {e}",
                entry.archive_path.display(),
                entry.entry_name
            ),
        })?;
        if batch.num_rows() == 0 {
            continue;
        }
        let mut tbl = DataTable::from_record_batch(&batch)?;
        if !tbl.has_column("trade_date")
            && !tbl.has_column("date")
            && let Some(stem_date) = entry.date
        {
            let day = naive_date_to_epoch_days(stem_date);
            let n = tbl.num_rows();
            tbl.set_column(
                "trade_date",
                ColumnData::Date32 {
                    values: vec![day; n],
                    valid: None,
                },
            )?;
        }
        if let Some(dc) = date_col
            && (cutoff.is_some() || min_date.is_some())
        {
            tbl = filter_table_dates(tbl, dc, min_date, cutoff);
        }
        if !tbl.is_empty() {
            chunks.push(tbl);
        }
    }
    DataTable::concat_tables(chunks)
}

/// Load a [`DataTable`] from a single `.zip` archive or a directory of `{YYYY}.zip` archives
/// containing `.parquet` entries, applying date pruning on both `{YYYY}.zip` archive names and
/// `{YYYYMMDD}.parquet` entry stems before decompression, plus column projection and row-level
/// `[min_date, cutoff]` filtering.
pub fn load_zip_parquet_table(
    path: &Path,
    limits: &ZipLimits,
    cutoff: Option<NaiveDate>,
    min_date: Option<NaiveDate>,
    date_col: Option<&str>,
    select_cols: Option<&[String]>,
) -> Result<DataTable, DataError> {
    let archives = resolve_zip_archives(path, cutoff, min_date)?;
    if archives.is_empty() {
        return Ok(DataTable::empty());
    }
    let needed_set: Option<HashSet<String>> = select_cols.and_then(|cols| {
        if cols.is_empty() {
            None
        } else {
            Some(cols.iter().cloned().collect())
        }
    });

    let mut tables = Vec::new();
    for archive_path in &archives {
        stream_zip_parquet_entries(archive_path, limits, cutoff, min_date, |entry, reader| {
            let mut buf = Vec::new();
            reader
                .read_to_end(&mut buf)
                .map_err(|e| DataError::Storage {
                    stage: "zip_parquet".into(),
                    reason: format!(
                        "failed to read entry {:?} from {}: {e}",
                        entry.entry_name,
                        archive_path.display()
                    ),
                })?;
            let tbl =
                decode_parquet_bytes(buf, entry, needed_set.as_ref(), date_col, min_date, cutoff)?;
            if !tbl.is_empty() {
                tables.push(tbl);
            }
            Ok(())
        })?;
    }
    if tables.is_empty() {
        return Ok(DataTable::empty());
    }
    DataTable::concat_tables(tables)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Float64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    fn parquet_bytes_for_day(date_str: &str, close: f64) -> Vec<u8> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("vol", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["000001.SZ"])),
                Arc::new(StringArray::from(vec![date_str])),
                Arc::new(Float64Array::from(vec![close])),
                Arc::new(Float64Array::from(vec![1000.0])),
            ],
        )
        .unwrap();
        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        buf
    }

    #[test]
    fn zip_parquet_lists_streams_and_prunes_dates_and_years() {
        let tmp = tempfile::tempdir().unwrap();
        let z2023 = tmp.path().join("2023.zip");
        let z2024 = tmp.path().join("2024.zip");

        let b23 = parquet_bytes_for_day("20231229", 9.5);
        let b24a = parquet_bytes_for_day("20240102", 10.0);
        let b24b = parquet_bytes_for_day("20240105", 11.0);

        crate::testkit::write_test_zip_archive(&z2023, &[("20231229.parquet", &b23)]).unwrap();
        crate::testkit::write_test_zip_archive(
            &z2024,
            &[
                ("20240102.parquet", &b24a),
                ("20240105.parquet", &b24b),
                ("readme.txt", b"ignored"),
            ],
        )
        .unwrap();

        let limits = ZipLimits::default();
        let listed = list_zip_parquet_entries(&z2024, &limits).unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].entry_name, "20240102.parquet");
        assert_eq!(listed[0].date, NaiveDate::from_ymd_opt(2024, 1, 2));

        // Directory load with cutoff 2024-01-03 prunes 20240105 without decompressing it,
        // and min_date 2024-01-01 prunes 2023.zip completely.
        let min_dt = NaiveDate::from_ymd_opt(2024, 1, 1);
        let cutoff = NaiveDate::from_ymd_opt(2024, 1, 3);
        let sel = vec!["ts_code".to_string(), "close".to_string()];
        let tbl = load_zip_parquet_table(
            tmp.path(),
            &limits,
            cutoff,
            min_dt,
            Some("trade_date"),
            Some(&sel),
        )
        .unwrap();
        assert_eq!(tbl.num_rows(), 1);
        let (vals, _) = tbl.column("close").unwrap().to_f64_with_valid();
        assert!((vals[0] - 10.0).abs() < 1e-12);
    }

    #[test]
    fn zip_parquet_enforces_zip_bomb_and_traversal_caps() {
        let tmp = tempfile::tempdir().unwrap();
        let bomb = tmp.path().join("bomb.zip");
        let payload = vec![0u8; 8192];
        crate::testkit::write_test_zip_archive(&bomb, &[("20240102.parquet", &payload)]).unwrap();

        let tight = ZipLimits {
            max_entries: 16,
            max_entry_bytes: 4096,
            max_total_bytes: 65536,
            allow_nested_paths: false,
        };
        let err = stream_zip_parquet_entries(&bomb, &tight, None, None, |_e, r| {
            let mut out = Vec::new();
            r.read_to_end(&mut out).map_err(|e| DataError::Storage {
                stage: "test".into(),
                reason: e.to_string(),
            })?;
            Ok(())
        })
        .unwrap_err();
        assert!(
            matches!(err, DataError::ResourceLimit { .. }),
            "got {err:?}"
        );

        // Entry count cap
        let count_cap = ZipLimits {
            max_entries: 0,
            ..tight
        };
        assert!(matches!(
            list_zip_parquet_entries(&bomb, &count_cap),
            Err(DataError::ResourceLimit { .. })
        ));

        // Traversal path rejected
        let trav = tmp.path().join("trav.zip");
        crate::testkit::write_test_zip_archive(&trav, &[("../20240102.parquet", b"evil")]).unwrap();
        let err_trav = list_zip_parquet_entries(&trav, &ZipLimits::default()).unwrap_err();
        assert!(err_trav.to_string().contains("unsafe zip entry path"));
    }
}
