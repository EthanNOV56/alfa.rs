//! Parquet lake layout migration — positional
//! `{year}/{YYYYMMDD}.parquet` directories or yearly `{year}.zip` archives
//! (legacy positional lake) → the hive layout family
//! `{out}/trade_date={YYYYMMDD}/{YYYYMMDD}.parquet` (single level, the §D
//! default). Copy semantics: the source tree is never destroyed. The
//! value-level comparison gate is the anti-halfway guard — a year only
//! reports success when every verified day is value-identical between the
//! pre- and post-migration files. All IO is streamed/chunked: zip entries
//! stream to disk, copies stream, and verification compares record batches
//! in lockstep — no full-table materialization anywhere (OOM discipline).

use alfars_persistence::PersistenceError;
use alfars_persistence::atomic::{AtomicWriteOptions, write_with_atomic};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Maximum number of archive entries allowed in one yearly zip archive.
pub const MAX_ZIP_ENTRIES: usize = 1_024;
/// Maximum uncompressed size allowed for a single day parquet entry (512 MiB).
pub const MAX_ZIP_ENTRY_BYTES: u64 = 512 * 1024 * 1024;
/// Maximum cumulative uncompressed bytes extracted from one yearly zip (8 GiB).
pub const MAX_ZIP_TOTAL_BYTES: u64 = 8 * 1024 * 1024 * 1024;

const ATOMIC_MIGRATE_OPTS: AtomicWriteOptions = AtomicWriteOptions {
    create_parents: true,
    unix_mode: Some(0o600),
    sync_parent: true,
};

/// Migration failure. `Mismatch` is the value-level gate: the migration is
/// blocked, the source tree untouched, the staging dir left in place as
/// evidence.
#[derive(Debug)]
pub enum MigrateError {
    Io { path: PathBuf, reason: String },
    Zip { path: PathBuf, reason: String },
    Parquet { path: PathBuf, reason: String },
    Layout { reason: String },
    Mismatch { day: String, detail: String },
}

impl fmt::Display for MigrateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, reason } => write!(f, "io {}: {reason}", path.display()),
            Self::Zip { path, reason } => write!(f, "zip {}: {reason}", path.display()),
            Self::Parquet { path, reason } => {
                write!(f, "parquet {}: {reason}", path.display())
            }
            Self::Layout { reason } => write!(f, "layout: {reason}"),
            Self::Mismatch { day, detail } => {
                write!(f, "value-level gate mismatch on {day}: {detail}")
            }
        }
    }
}

impl std::error::Error for MigrateError {}

/// How much of a year the value-level gate compares. `All` for the anchor
/// year, `Sample(n)` evenly-spaced days for the rest (the gate is a
/// migration guard, not a full re-read of the lake).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyMode {
    All,
    Sample(usize),
}

#[derive(Debug, Clone)]
pub struct YearReport {
    pub year: String,
    pub days: usize,
    pub rows: u64,
    pub bytes: u64,
    pub verified_days: usize,
    pub verified_rows: u64,
    pub elapsed: Duration,
}

#[derive(Debug, Clone)]
pub struct MigrationReport {
    pub years: Vec<YearReport>,
}

fn io_err(path: &Path) -> impl Fn(std::io::Error) -> MigrateError + '_ {
    move |e| MigrateError::Io {
        path: path.to_path_buf(),
        reason: e.to_string(),
    }
}

/// Validate a year argument strictly as 4 ASCII digits (`YYYY`) before
/// constructing any source or staging path.
pub fn validate_year(year: &str) -> Result<(), MigrateError> {
    if year.len() == 4 && year.bytes().all(|b| b.is_ascii_digit()) {
        Ok(())
    } else {
        Err(MigrateError::Layout {
            reason: format!("invalid year {year:?}: expected 4 ASCII digits (YYYY)"),
        })
    }
}

/// `{8 digits}.parquet` → the trade date; anything else is not a day file.
fn day_of_file(name: &str) -> Option<String> {
    let stem = name.strip_suffix(".parquet")?;
    if stem.len() == 8 && stem.bytes().all(|b| b.is_ascii_digit()) {
        Some(stem.to_string())
    } else {
        None
    }
}

/// Sorted `(day, path)` day files of an extracted/positional year dir.
fn list_day_files(dir: &Path) -> Result<Vec<(String, PathBuf)>, MigrateError> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(io_err(dir))? {
        let entry = entry.map_err(io_err(dir))?;
        let name = entry.file_name().to_string_lossy().to_string();
        if entry.path().is_file()
            && let Some(day) = day_of_file(&name)
        {
            out.push((day, entry.path()));
        }
    }
    out.sort();
    Ok(out)
}

/// Stream zip entries to disk with strict entry-count, path-traversal, and
/// per-entry / cumulative uncompressed byte caps (never loads full payloads
/// into memory and defends against zip-bomb extraction).
fn extract_zip(zip_path: &Path, staging: &Path) -> Result<(), MigrateError> {
    extract_zip_with_limits(
        zip_path,
        staging,
        MAX_ZIP_ENTRIES,
        MAX_ZIP_ENTRY_BYTES,
        MAX_ZIP_TOTAL_BYTES,
    )
}

fn extract_zip_with_limits(
    zip_path: &Path,
    staging: &Path,
    max_entries: usize,
    max_entry_bytes: u64,
    max_total_bytes: u64,
) -> Result<(), MigrateError> {
    let file = std::fs::File::open(zip_path).map_err(io_err(zip_path))?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| MigrateError::Zip {
        path: zip_path.to_path_buf(),
        reason: e.to_string(),
    })?;
    if archive.len() > max_entries {
        return Err(MigrateError::Zip {
            path: zip_path.to_path_buf(),
            reason: format!(
                "zip archive has {} entries (limit {max_entries})",
                archive.len()
            ),
        });
    }
    std::fs::create_dir_all(staging).map_err(io_err(staging))?;
    let mut total_extracted = 0u64;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| MigrateError::Zip {
            path: zip_path.to_path_buf(),
            reason: e.to_string(),
        })?;
        let name = entry
            .name()
            .map_err(|e| MigrateError::Zip {
                path: zip_path.to_path_buf(),
                reason: e.to_string(),
            })?
            .into_owned();
        if name.contains('/') || name.contains('\\') || name.contains("..") || name.contains('\0') {
            return Err(MigrateError::Zip {
                path: zip_path.to_path_buf(),
                reason: format!("unsafe zip entry path {name:?}"),
            });
        }
        let Some(day) = day_of_file(&name) else {
            continue; // archives may carry non-day payloads; skip, don't fail
        };
        let remaining = max_total_bytes.saturating_sub(total_extracted);
        let entry_cap = max_entry_bytes.min(remaining);
        let target = staging.join(format!("{day}.parquet"));
        let mut copied = 0u64;
        write_with_atomic(&target, &ATOMIC_MIGRATE_OPTS, |out| {
            let mut limited = (&mut entry).take(entry_cap.saturating_add(1));
            let n = std::io::copy(&mut limited, out)
                .map_err(|e| PersistenceError::Io(format!("zip extract write failed: {e}")))?;
            if n > entry_cap {
                return Err(PersistenceError::LimitExceeded(
                    "zip extraction exceeded byte cap".to_string(),
                ));
            }
            copied = n;
            Ok(())
        })
        .map_err(|err| match err {
            PersistenceError::LimitExceeded(reason) => MigrateError::Zip {
                path: zip_path.to_path_buf(),
                reason,
            },
            other => MigrateError::Io {
                path: target.clone(),
                reason: other.to_string(),
            },
        })?;
        total_extracted = total_extracted.saturating_add(copied);
    }
    Ok(())
}

/// Row count from parquet footer metadata alone (no data pages read).
fn parquet_num_rows(path: &Path) -> Result<u64, MigrateError> {
    let file = std::fs::File::open(path).map_err(io_err(path))?;
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| MigrateError::Parquet {
            path: path.to_path_buf(),
            reason: e.to_string(),
        })?;
    Ok(builder.metadata().file_metadata().num_rows() as u64)
}

/// Value-level identity of two parquet files: same row count, then record
/// batches compared in lockstep (arrow array equality is exact — no
/// tolerance, no in-day sampling). Readers stream; both files are walked
/// batch-by-batch with bounded memory.
fn parquet_value_identical(pre: &Path, post: &Path, day: &str) -> Result<u64, MigrateError> {
    let open =
        |p: &Path| -> Result<parquet::arrow::arrow_reader::ParquetRecordBatchReader, MigrateError> {
            let file = std::fs::File::open(p).map_err(io_err(p))?;
            ParquetRecordBatchReaderBuilder::try_new(file)
                .map_err(|e| MigrateError::Parquet {
                    path: p.to_path_buf(),
                    reason: e.to_string(),
                })?
                .build()
                .map_err(|e| MigrateError::Parquet {
                    path: p.to_path_buf(),
                    reason: e.to_string(),
                })
        };
    let pre_rows = parquet_num_rows(pre)?;
    let post_rows = parquet_num_rows(post)?;
    if pre_rows != post_rows {
        return Err(MigrateError::Mismatch {
            day: day.to_string(),
            detail: format!("row count {pre_rows} != {post_rows}"),
        });
    }
    let mut ra = open(pre)?;
    let mut rb = open(post)?;
    let mut rows = 0u64;
    loop {
        match (ra.next(), rb.next()) {
            (None, None) => break,
            (Some(a), Some(b)) => {
                let a = a.map_err(|e| MigrateError::Parquet {
                    path: pre.to_path_buf(),
                    reason: e.to_string(),
                })?;
                let b = b.map_err(|e| MigrateError::Parquet {
                    path: post.to_path_buf(),
                    reason: e.to_string(),
                })?;
                if a != b {
                    return Err(MigrateError::Mismatch {
                        day: day.to_string(),
                        detail: format!("record batch differs at row offset {rows}"),
                    });
                }
                rows += a.num_rows() as u64;
            }
            _ => {
                return Err(MigrateError::Mismatch {
                    day: day.to_string(),
                    detail: "batch stream length differs".to_string(),
                });
            }
        }
    }
    Ok(rows)
}

/// Evenly-spaced sample of `n` days out of the sorted day list (always
/// includes first and last when n >= 2).
fn sample_days(days: &[(String, PathBuf)], n: usize) -> Vec<usize> {
    if days.is_empty() || n == 0 {
        return Vec::new();
    }
    let n = n.min(days.len());
    (0..n)
        .map(|i| i * (days.len() - 1) / (n - 1).max(1))
        .collect()
}

/// Migrate one year: locate the input (`{src}/{year}/` dir, else extract
/// `{src}/{year}.zip` to a staging dir), copy every day file into the hive
/// layout under `out_root`, then run the value-level gate per `verify`.
/// Staging is removed on success, kept on gate failure (evidence).
pub fn migrate_year(
    src_root: &Path,
    out_root: &Path,
    year: &str,
    verify: VerifyMode,
) -> Result<YearReport, MigrateError> {
    validate_year(year)?;
    let started = Instant::now();
    let dir_year = src_root.join(year);
    let staging = out_root.join(".staging").join(year);
    let (day_dir, staged) = if dir_year.is_dir() {
        (dir_year, false)
    } else {
        let zip = src_root.join(format!("{year}.zip"));
        if !zip.is_file() {
            return Err(MigrateError::Layout {
                reason: format!(
                    "no {year}/ dir and no {year}.zip under {}",
                    src_root.display()
                ),
            });
        }
        extract_zip(&zip, &staging)?;
        (staging.clone(), true)
    };
    let days = list_day_files(&day_dir)?;
    if days.is_empty() {
        return Err(MigrateError::Layout {
            reason: format!("{}: no day files for year {year}", day_dir.display()),
        });
    }

    let mut rows = 0u64;
    let mut bytes = 0u64;
    for (day, src_file) in &days {
        let hive_dir = out_root.join(format!("trade_date={day}"));
        let target = hive_dir.join(format!("{day}.parquet"));
        let mut copied = 0u64;
        write_with_atomic(&target, &ATOMIC_MIGRATE_OPTS, |dst| {
            let mut src = std::fs::File::open(src_file).map_err(|e| {
                PersistenceError::Io(format!("open {} failed: {e}", src_file.display()))
            })?;
            copied = std::io::copy(&mut src, dst)
                .map_err(|e| PersistenceError::Io(format!("stream copy failed: {e}")))?;
            Ok(())
        })
        .map_err(|err| MigrateError::Io {
            path: target.clone(),
            reason: err.to_string(),
        })?;
        bytes += copied;
        rows += parquet_num_rows(src_file)?;
    }

    let verify_idx: Vec<usize> = match verify {
        VerifyMode::All => (0..days.len()).collect(),
        VerifyMode::Sample(n) => sample_days(&days, n),
    };
    let mut verified_rows = 0u64;
    for idx in &verify_idx {
        let (day, src_file) = &days[*idx];
        let target = out_root
            .join(format!("trade_date={day}"))
            .join(format!("{day}.parquet"));
        verified_rows += parquet_value_identical(src_file, &target, day)?;
    }

    if staged {
        std::fs::remove_dir_all(&staging).map_err(io_err(&staging))?;
        // Drop the `.staging` parent too once empty (remove_dir only
        // succeeds on empty dirs — a concurrent year keeps it).
        if let Some(parent) = staging.parent() {
            let _ = std::fs::remove_dir(parent);
        }
    }
    Ok(YearReport {
        year: year.to_string(),
        days: days.len(),
        rows,
        bytes,
        verified_days: verify_idx.len(),
        verified_rows,
        elapsed: started.elapsed(),
    })
}

/// Discover migratable years under the source root (`YYYY/` dirs and
/// `YYYY.zip` archives), sorted.
pub fn discover_years(src_root: &Path) -> Result<Vec<String>, MigrateError> {
    let mut years = Vec::new();
    for entry in std::fs::read_dir(src_root).map_err(io_err(src_root))? {
        let entry = entry.map_err(io_err(src_root))?;
        let name = entry.file_name().to_string_lossy().to_string();
        let year =
            if entry.path().is_dir() && name.len() == 4 && name.bytes().all(|b| b.is_ascii_digit())
            {
                Some(name.clone())
            } else {
                name.strip_suffix(".zip")
                    .filter(|stem| stem.len() == 4 && stem.bytes().all(|b| b.is_ascii_digit()))
                    .map(str::to_string)
            };
        if let Some(y) = year
            && !years.contains(&y)
        {
            years.push(y);
        }
    }
    years.sort();
    Ok(years)
}

/// Migrate every discovered year. `full_verify_years` get VerifyMode::All
/// (the gate anchor year), the rest VerifyMode::Sample(sample_days_per_year).
pub fn migrate_all(
    src_root: &Path,
    out_root: &Path,
    full_verify_years: &[String],
    sample_days_per_year: usize,
) -> Result<MigrationReport, MigrateError> {
    for year in full_verify_years {
        validate_year(year)?;
    }
    let mut years = Vec::new();
    for year in discover_years(src_root)? {
        let verify = if full_verify_years.iter().any(|y| y == &year) {
            VerifyMode::All
        } else {
            VerifyMode::Sample(sample_days_per_year)
        };
        years.push(migrate_year(src_root, out_root, &year, verify)?);
    }
    Ok(MigrationReport { years })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Float64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::io::Write;
    use std::sync::Arc;

    /// Deterministic synthetic day Parquet fixture (explicitly labeled synthetic
    /// for offline CI; never presented as live market evidence).
    fn write_synthetic_day_parquet(path: &Path, trade_date: &str, closes: &[f64]) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
        ]));
        let codes: Vec<String> = (0..closes.len())
            .map(|i| format!("{:06}.SZ", i + 1))
            .collect();
        let dates: Vec<&str> = vec![trade_date; closes.len()];
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(codes)),
                Arc::new(StringArray::from(dates)),
                Arc::new(Float64Array::from(closes.to_vec())),
            ],
        )
        .unwrap();
        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    fn synthetic_lake(root: &Path) -> PathBuf {
        let lake = root.join("synthetic_lake");
        std::fs::create_dir_all(&lake).unwrap();
        write_synthetic_day_parquet(
            &lake.join("20110104.parquet"),
            "20110104",
            &[10.5, 20.25, 30.0],
        );
        write_synthetic_day_parquet(
            &lake.join("20110105.parquet"),
            "20110105",
            &[10.75, 19.8, 31.2],
        );
        lake
    }

    /// Zip synthetic day parquet files into a `{year}.zip` sample archive.
    fn write_sample_zip(zip_path: &Path, files: &[PathBuf]) {
        let file = std::fs::File::create(zip_path).unwrap();
        let mut writer = zip::ZipWriter::new(file);
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        for src in files {
            let name = src.file_name().unwrap().to_string_lossy().to_string();
            writer.start_file(name, options).unwrap();
            let mut input = std::fs::File::open(src).unwrap();
            std::io::copy(&mut input, &mut writer).unwrap();
        }
        writer.finish().unwrap();
    }

    /// Migration anchor: a synthetic sample zip migrates into the hive layout
    /// and the value-level gate passes (pre/post identical).
    #[test]
    fn migrate_sample_zip_value_level_identical() {
        let tmp = tempfile::tempdir().unwrap();
        let lake = synthetic_lake(tmp.path());
        let src = tmp.path().join("src");
        let out = tmp.path().join("out");
        std::fs::create_dir_all(&src).unwrap();
        let days = ["20110104.parquet", "20110105.parquet"];
        let files: Vec<PathBuf> = days.iter().map(|d| lake.join(d)).collect();
        write_sample_zip(&src.join("2011.zip"), &files);

        let report = migrate_year(&src, &out, "2011", VerifyMode::All).unwrap();
        assert_eq!(report.days, 2);
        assert_eq!(report.verified_days, 2);
        assert_eq!(report.rows, 6);
        assert_eq!(report.rows, report.verified_rows);
        for day in ["20110104", "20110105"] {
            let migrated = out
                .join(format!("trade_date={day}"))
                .join(format!("{day}.parquet"));
            assert!(migrated.is_file(), "hive layout missing: {migrated:?}");
        }
        // Copy semantics: the source archive is untouched.
        assert!(src.join("2011.zip").is_file());
        // Successful migration cleans up staging.
        assert!(!out.join(".staging").exists());
    }

    /// Gate anchor: a post-migration file carrying DIFFERENT values (a
    /// different synthetic day, same schema) must fail the value-level gate.
    #[test]
    fn migrate_gate_blocks_value_divergence() {
        let tmp = tempfile::tempdir().unwrap();
        let lake = synthetic_lake(tmp.path());
        let src = tmp.path().join("src");
        let out = tmp.path().join("out");
        std::fs::create_dir_all(src.join("2011")).unwrap();
        std::fs::copy(
            lake.join("20110104.parquet"),
            src.join("2011/20110104.parquet"),
        )
        .unwrap();
        // Sabotage: pre-stage the hive target with the wrong day's values,
        // then verify without copying (the copy would overwrite the sabotage).
        let hive_dir = out.join("trade_date=20110104");
        std::fs::create_dir_all(&hive_dir).unwrap();
        std::fs::copy(
            lake.join("20110105.parquet"),
            hive_dir.join("20110104.parquet"),
        )
        .unwrap();
        let err = parquet_value_identical(
            &src.join("2011/20110104.parquet"),
            &hive_dir.join("20110104.parquet"),
            "20110104",
        )
        .unwrap_err();
        assert!(
            matches!(err, MigrateError::Mismatch { .. }),
            "value divergence must trip the gate: {err:?}"
        );
    }

    #[test]
    fn discover_years_finds_dirs_and_zips() {
        let tmp = tempfile::tempdir().unwrap();
        let lake = synthetic_lake(tmp.path());
        let root = tmp.path().join("discover");
        std::fs::create_dir_all(root.join("2026")).unwrap();
        write_sample_zip(&root.join("2011.zip"), &[lake.join("20110104.parquet")]);
        std::fs::write(root.join("notes.txt"), b"not a year").unwrap();
        let years = discover_years(&root).unwrap();
        assert_eq!(years, vec!["2011".to_string(), "2026".to_string()]);
    }

    #[test]
    fn validate_year_and_migrate_year_reject_path_traversal() {
        let tmp = tempfile::tempdir().unwrap();
        let victim = tmp.path().join("victim");
        std::fs::create_dir_all(&victim).unwrap();
        std::fs::write(victim.join("keep.txt"), b"do-not-delete").unwrap();

        let src = tmp.path().join("src");
        let out = tmp.path().join("out");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(&out).unwrap();

        for bad in [
            "../../victim",
            "../2011",
            "202a",
            "",
            "20261",
            "2011/..",
            "2011\\x",
        ] {
            assert!(
                matches!(validate_year(bad), Err(MigrateError::Layout { .. })),
                "expected Layout error for {bad:?}"
            );
            assert!(
                matches!(
                    migrate_year(&src, &out, bad, VerifyMode::All),
                    Err(MigrateError::Layout { .. })
                ),
                "migrate_year must reject {bad:?}"
            );
        }
        assert!(victim.join("keep.txt").is_file());
        assert!(!out.join(".staging").exists());
    }

    #[test]
    fn extract_zip_rejects_zip_bomb_caps_and_traversal_entries() {
        let tmp = tempfile::tempdir().unwrap();
        let staging = tmp.path().join("staging");

        // 1. Single entry exceeds byte cap (highly compressible zero payload).
        let bomb_zip = tmp.path().join("bomb.zip");
        {
            let file = std::fs::File::create(&bomb_zip).unwrap();
            let mut writer = zip::ZipWriter::new(file);
            let options = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            writer.start_file("20110104.parquet", options).unwrap();
            writer.write_all(&vec![0u8; 8192]).unwrap();
            writer.finish().unwrap();
        }
        let err = extract_zip_with_limits(&bomb_zip, &staging, 16, 4096, 65536).unwrap_err();
        assert!(
            matches!(err, MigrateError::Zip { ref reason, .. } if reason.contains("byte cap")),
            "expected byte-cap zip error, got {err:?}"
        );
        assert!(!staging.join("20110104.parquet").exists());

        // 2. Cumulative total bytes across multiple entries exceeds total cap.
        let total_zip = tmp.path().join("total.zip");
        {
            let file = std::fs::File::create(&total_zip).unwrap();
            let mut writer = zip::ZipWriter::new(file);
            let options = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            writer.start_file("20110104.parquet", options).unwrap();
            writer.write_all(&vec![1u8; 3000]).unwrap();
            writer.start_file("20110105.parquet", options).unwrap();
            writer.write_all(&vec![2u8; 3000]).unwrap();
            writer.finish().unwrap();
        }
        let staging2 = tmp.path().join("staging2");
        let err2 = extract_zip_with_limits(&total_zip, &staging2, 16, 4096, 4096).unwrap_err();
        assert!(
            matches!(err2, MigrateError::Zip { ref reason, .. } if reason.contains("byte cap")),
            "expected total byte-cap zip error, got {err2:?}"
        );
        assert!(!staging2.join("20110105.parquet").exists());

        // 3. Entry count cap.
        let staging3 = tmp.path().join("staging3");
        let err3 = extract_zip_with_limits(&total_zip, &staging3, 1, 4096, 65536).unwrap_err();
        assert!(
            matches!(err3, MigrateError::Zip { ref reason, .. } if reason.contains("entries")),
            "expected entry-count zip error, got {err3:?}"
        );

        // 4. Path-traversal entry name rejected before any write.
        let trav_zip = tmp.path().join("traversal.zip");
        {
            let file = std::fs::File::create(&trav_zip).unwrap();
            let mut writer = zip::ZipWriter::new(file);
            let options = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            writer.start_file("../20110104.parquet", options).unwrap();
            writer.write_all(b"evil").unwrap();
            writer.finish().unwrap();
        }
        let staging4 = tmp.path().join("staging4");
        let err4 = extract_zip_with_limits(&trav_zip, &staging4, 16, 4096, 65536).unwrap_err();
        assert!(
            matches!(err4, MigrateError::Zip { ref reason, .. } if reason.contains("unsafe zip entry")),
            "expected traversal zip error, got {err4:?}"
        );
    }
}
