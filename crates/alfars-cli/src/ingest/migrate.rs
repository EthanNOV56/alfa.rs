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

use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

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

/// Stream one zip entry to disk (chunked `io::copy`, never in memory).
fn extract_zip(zip_path: &Path, staging: &Path) -> Result<(), MigrateError> {
    let file = std::fs::File::open(zip_path).map_err(io_err(zip_path))?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| MigrateError::Zip {
        path: zip_path.to_path_buf(),
        reason: e.to_string(),
    })?;
    std::fs::create_dir_all(staging).map_err(io_err(staging))?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| MigrateError::Zip {
            path: zip_path.to_path_buf(),
            reason: e.to_string(),
        })?;
        let name = entry.name().to_string();
        let Some(day) = day_of_file(&name) else {
            continue; // archives may carry non-day payloads; skip, don't fail
        };
        let target = staging.join(format!("{day}.parquet"));
        let mut out = std::fs::File::create(&target).map_err(io_err(&target))?;
        std::io::copy(&mut entry, &mut out).map_err(io_err(&target))?;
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
        std::fs::create_dir_all(&hive_dir).map_err(io_err(&hive_dir))?;
        let target = hive_dir.join(format!("{day}.parquet"));
        bytes += std::fs::copy(src_file, &target).map_err(io_err(&target))?;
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

    /// Real 2011 lake extracted by the batch-3 config anchor (no synthetic
    /// data anywhere in this module's fixtures).
    fn real_lake() -> PathBuf {
        let lake =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp/cr057alpha_config_anchor/lake");
        assert!(
            lake.join("20110104.parquet").is_file(),
            "real 2011 lake missing (batch-3 anchor extracts it): {lake:?}"
        );
        lake
    }

    fn fixture_root(tag: &str) -> PathBuf {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/tmp/cr057alpha_migrate")
            .join(tag);
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    /// Zip two REAL day files into a `{year}.zip` sample archive.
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

    /// Migration anchor: a small sample zip migrates into the hive layout
    /// and the value-level gate passes (pre/post identical, row counts real).
    #[test]
    fn migrate_sample_zip_value_level_identical() {
        let lake = real_lake();
        let root = fixture_root("zip_sample");
        let src = root.join("src");
        let out = root.join("out");
        std::fs::create_dir_all(&src).unwrap();
        let days = ["20110104.parquet", "20110105.parquet"];
        let files: Vec<PathBuf> = days.iter().map(|d| lake.join(d)).collect();
        write_sample_zip(&src.join("2011.zip"), &files);

        let report = migrate_year(&src, &out, "2011", VerifyMode::All).unwrap();
        assert_eq!(report.days, 2);
        assert_eq!(report.verified_days, 2);
        assert!(report.rows > 0);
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
    /// different real day, same schema) must fail the value-level gate.
    #[test]
    fn migrate_gate_blocks_value_divergence() {
        let lake = real_lake();
        let root = fixture_root("gate");
        let src = root.join("src");
        let out = root.join("out");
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
        let root = fixture_root("discover");
        std::fs::create_dir_all(root.join("2026")).unwrap();
        write_sample_zip(
            &root.join("2011.zip"),
            &[real_lake().join("20110104.parquet")],
        );
        std::fs::write(root.join("notes.txt"), b"not a year").unwrap();
        let years = discover_years(&root).unwrap();
        assert_eq!(years, vec!["2011".to_string(), "2026".to_string()]);
    }
}
