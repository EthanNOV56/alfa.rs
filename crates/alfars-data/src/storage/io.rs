//! Native Arrow/Parquet I/O, Hive partition pruning, calendar loading, and source fingerprinting (L1).
//!
//! Zero Polars, zero PyO3, zero `unsafe`. Supports Rayon-parallel column-projected Parquet reading
//! with multi-file schema unification, exact Hive `year=`/`trade_date=`/`<date_col>=` pruning,
//! Arrow IPC/Parquet cache serialization, and deterministic source metadata fingerprinting.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use arrow::array::{Array, StringBuilder};
use arrow::ipc::reader::FileReader as IpcFileReader;
use arrow::ipc::writer::{FileWriter as IpcFileWriter, StreamWriter as IpcStreamWriter};
use chrono::{Datelike, NaiveDate};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;
use regex::Regex;
use serde_json::{Value, json};

use crate::DataError;

use crate::panel::dataspec::spec::{
    SourceRef, TableSource, normalize_path, path_to_posix, sha256_hex_prefix,
};
use crate::panel::dataspec::table::{
    ColumnData, ColumnKind, DataTable, epoch_days_to_naive_date, naive_date_to_epoch_days,
    parse_date_str,
};

/// File metadata tuple `(posix_path, size_bytes, mtime_ns)` for content-addressed caching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileStatEntry {
    pub path: String,
    pub size: u64,
    pub mtime_ns: i128,
}

/// Output of `resolve_source_files_with_meta`.
#[derive(Debug, Clone)]
pub struct ResolvedSourceFiles {
    pub root: PathBuf,
    pub files: Vec<PathBuf>,
    pub is_hive: bool,
    pub all_hive_date_bounded: bool,
    pub stats: Vec<FileStatEntry>,
}

/// Parse a time-of-day string or timestamp (`"HH:MM:SS"`, `"HH:MM:SS.fff"`, `"HH:MM"`,
/// `"YYYY-MM-DD HH:MM:SS"`, `"YYYY-MM-DDTHH:MM:SS"`, `"YYYY-MM-DDTHH:MM:SS-05:00"`, `"HHMMSS"`)
/// into seconds since midnight (`0..86400`).
pub(super) fn parse_time_of_day_str_sec(raw: &str) -> Option<i32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Extract trailing time part if preceded by date + space or 'T'
    let time_part = trimmed
        .rsplit_once(' ')
        .or_else(|| trimmed.rsplit_once('T'))
        .map_or(trimmed, |(_, t)| t);
    if time_part.contains(':') {
        // Strip fractional seconds or timezone suffix ('Z', 'z', '+', '-')
        let core = time_part
            .split(['.', 'Z', 'z', '+', '-'])
            .next()
            .unwrap_or(time_part)
            .trim();
        let mut parts = core.split(':');
        let h = parts.next()?.parse::<i32>().ok()?;
        let m = parts.next()?.parse::<i32>().ok()?;
        let s = match parts.next() {
            Some(ss) => ss.parse::<i32>().ok()?,
            None => 0,
        };
        if parts.next().is_some() {
            return None;
        }
        if (0..=23).contains(&h) && (0..=59).contains(&m) && (0..=59).contains(&s) {
            return Some(h * 3600 + m * 60 + s);
        }
        return None;
    }
    // Pure digit HHMMSS string (do not split on '-' so date-only strings like "2024-01-02" fail closed)
    let core = time_part
        .split(['.', 'Z', 'z', '+'])
        .next()
        .unwrap_or(time_part)
        .trim();
    if !core.is_empty()
        && core.bytes().all(|b| b.is_ascii_digit())
        && let Ok(val) = core.parse::<i64>()
    {
        return parse_time_of_day_i64_sec(val);
    }
    None
}

/// Parse a canonical integer `HHMMSS` (`0..=235_959`, e.g. `93500` or `145500`) into seconds
/// since midnight (`0..86400`).
pub(super) fn parse_time_of_day_i64_sec(v: i64) -> Option<i32> {
    if !(0..=235_959).contains(&v) {
        return None;
    }
    let h = (v / 10_000) as i32;
    let m = ((v / 100) % 100) as i32;
    let s = (v % 100) as i32;
    if (0..=23).contains(&h) && (0..=59).contains(&m) && (0..=59).contains(&s) {
        Some(h * 3600 + m * 60 + s)
    } else {
        None
    }
}

/// Extract per-row time-of-day in seconds since midnight (`0..86400`) from a column.
pub(crate) fn column_time_of_day_secs(col: &ColumnData) -> Vec<Option<i32>> {
    let n = col.len();
    match col {
        ColumnData::Str(arr) => (0..n)
            .map(|i| {
                (!arr.is_null(i))
                    .then(|| parse_time_of_day_str_sec(arr.value(i)))
                    .flatten()
            })
            .collect(),
        ColumnData::I64 { values, valid } => values
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if valid
                    .as_ref()
                    .is_some_and(|m| m.get(i).copied().unwrap_or(0) == 0)
                {
                    None
                } else {
                    parse_time_of_day_i64_sec(v)
                }
            })
            .collect(),
        ColumnData::F64 { values, valid } => values
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if valid
                    .as_ref()
                    .is_some_and(|m| m.get(i).copied().unwrap_or(0) == 0)
                    || !v.is_finite()
                {
                    None
                } else {
                    parse_time_of_day_i64_sec(v.round() as i64)
                }
            })
            .collect(),
        ColumnData::Date32 { .. } | ColumnData::Bool { .. } => vec![None; n],
    }
}

/// Parse a `YYYYMMDD` or `YYYY-MM-DD` segment from a Hive directory name or file stem.
fn parse_segment_date(raw: &str) -> Option<NaiveDate> {
    let cleaned: String = raw.chars().filter(|&c| c != '-').collect();
    if cleaned.len() == 8 && cleaned.bytes().all(|b| b.is_ascii_digit()) {
        parse_date_str(&cleaned)
    } else {
        None
    }
}

/// Extract a single unambiguous 4-digit year token (`1900..=2100`) bounded by non-digits
/// from a filename stem (e.g. `moneyflow_2022` -> `Some(2022)`, `report_rc_2021` -> `Some(2021)`,
/// `20240115` -> `None`, `span_2020_2024` -> `None`).
fn extract_filename_year_token(stem: &str) -> Option<i32> {
    let bytes = stem.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut found_year: Option<i32> = None;
    while i < n {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i - start == 4
                && let Ok(y) = stem[start..i].parse::<i32>()
                && (1900..=2100).contains(&y)
            {
                match found_year {
                    None => found_year = Some(y),
                    Some(prev) if prev == y => {}
                    Some(_) => return None,
                }
            }
        } else {
            i += 1;
        }
    }
    found_year
}

#[inline]
fn has_glob_meta(s: &str) -> bool {
    s.contains('*') || s.contains('?') || s.contains('[')
}

/// Compile a POSIX glob pattern (`**`, `*`, `?`, `[...]`) into an anchored `Regex`.
fn compile_glob_regex(pattern: &str) -> Result<Regex, DataError> {
    let norm = pattern.replace('\\', "/");
    let chars: Vec<char> = norm.chars().collect();
    let n = chars.len();
    let mut re = String::with_capacity(n * 2 + 4);
    re.push('^');
    let mut i = 0usize;
    while i < n {
        match chars[i] {
            '*' => {
                if i + 1 < n && chars[i + 1] == '*' {
                    if i + 2 < n && chars[i + 2] == '/' {
                        re.push_str("(?:.+/)?");
                        i += 3;
                    } else {
                        re.push_str(".*");
                        i += 2;
                    }
                } else {
                    re.push_str("[^/]*");
                    i += 1;
                }
            }
            '?' => {
                re.push_str("[^/]");
                i += 1;
            }
            '[' => {
                let mut j = i + 1;
                let mut negated = false;
                if j < n && (chars[j] == '!' || chars[j] == '^') {
                    negated = true;
                    j += 1;
                }
                let start_j = j;
                if j < n && chars[j] == ']' {
                    j += 1;
                }
                while j < n && chars[j] != ']' {
                    j += 1;
                }
                if j < n && chars[j] == ']' {
                    re.push('[');
                    if negated {
                        re.push('^');
                    }
                    for &c in &chars[start_j..j] {
                        if c == '\\' {
                            re.push_str("\\\\");
                        } else {
                            re.push(c);
                        }
                    }
                    re.push(']');
                    i = j + 1;
                } else {
                    re.push_str("\\[");
                    i += 1;
                }
            }
            c => {
                let mut buf = [0u8; 4];
                re.push_str(&regex::escape(c.encode_utf8(&mut buf)));
                i += 1;
            }
        }
    }
    re.push('$');
    Regex::new(&re).map_err(|e| DataError::Contract {
        detail: format!("invalid glob pattern {pattern:?}: {e}"),
    })
}

/// Split a glob-containing path into `(base_dir, rel_glob_pattern)`.
fn split_glob_base_and_pattern(path: &Path) -> (PathBuf, String) {
    let norm = normalize_path(path);
    let mut base = PathBuf::new();
    let mut rel_parts: Vec<String> = Vec::new();
    let mut in_glob = false;
    for comp in norm.components() {
        let seg = comp.as_os_str().to_string_lossy();
        if !in_glob && !has_glob_meta(&seg) {
            base.push(comp.as_os_str());
        } else {
            in_glob = true;
            rel_parts.push(seg.into_owned());
        }
    }
    if base.as_os_str().is_empty() {
        base = PathBuf::from(".");
    }
    if let Ok(canon) = std::fs::canonicalize(&base) {
        base = canon;
    }
    (base, rel_parts.join("/"))
}

/// Evaluate `YYYYMMDD` and `YYYY` filename date pruning for a parquet file stem.
/// Returns `(keep, is_exact_date_bounded, was_pruned_by_date)`.
fn check_file_date_pruning(
    stem: &str,
    parent_dated: bool,
    cutoff: Option<NaiveDate>,
    min_date: Option<NaiveDate>,
) -> (bool, bool, bool) {
    if parent_dated {
        return (true, true, false);
    }
    if let Some(f_date) = parse_segment_date(stem) {
        if cutoff.is_some_and(|c| f_date > c) || min_date.is_some_and(|m| f_date < m) {
            return (false, false, true);
        }
        return (true, true, false);
    }
    if let Some(file_year) = extract_filename_year_token(stem) {
        if cutoff.is_some_and(|c| file_year > c.year())
            || min_date.is_some_and(|m| file_year < m.year() - 1)
        {
            return (false, false, true);
        }
        return (true, false, false);
    }
    (true, false, false)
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

fn stat_file_entry(path: &Path) -> Result<(u64, i128), DataError> {
    let meta = std::fs::metadata(path).map_err(|e| DataError::Storage {
        stage: "dataspec.io".into(),
        reason: format!("failed to stat {}: {e}", path.display()),
    })?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as i128);
    Ok((meta.len(), mtime_ns))
}

/// Discover Parquet files under `path` (single file, glob pattern, or recursive directory / Hive layout),
/// optionally filtered by `glob_filter`, pruning `year=`, `trade_date=`, `<date_col>=`, `YYYYMMDD`, and
/// `YYYY` filename tokens outside `[min_date, cutoff]` (with `[min_date.year - 1, cutoff.year]` for `YYYY`)
/// in deterministic sorted order.
fn resolve_source_path_with_glob(
    path: &Path,
    glob_filter: Option<&str>,
    cutoff: Option<NaiveDate>,
    min_date: Option<NaiveDate>,
    partition_keys: Option<&[String]>,
    date_col: Option<&str>,
    collect_stats: bool,
) -> Result<ResolvedSourceFiles, DataError> {
    let raw_str = path.to_string_lossy();
    let path_is_glob = has_glob_meta(&raw_str);

    let (root_dir, path_glob_re, path_max_depth) = if path_is_glob {
        let (base, rel_pat) = split_glob_base_and_pattern(path);
        if !base.exists() || !base.is_dir() {
            return Err(DataError::Storage {
                stage: "dataspec.io".into(),
                reason: format!(
                    "FileNotFound: DataSpec glob base directory does not exist for pattern {}",
                    path.display()
                ),
            });
        }
        let re = compile_glob_regex(&rel_pat)?;
        let md = if rel_pat.contains("**") {
            None
        } else {
            Some(rel_pat.split('/').count())
        };
        (base, Some(re), md)
    } else {
        let resolved = normalize_path(path);
        if !resolved.exists() {
            return Err(DataError::Storage {
                stage: "dataspec.io".into(),
                reason: format!(
                    "FileNotFound: DataSpec source path does not exist: {}",
                    resolved.display()
                ),
            });
        }
        if resolved.is_file() {
            if let Some(g) = glob_filter.filter(|s| !s.trim().is_empty()) {
                let re = compile_glob_regex(g)?;
                let target = if g.contains('/') || g.contains('\\') {
                    path_to_posix(&resolved)
                } else {
                    resolved
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_string()
                };
                if !re.is_match(&target) {
                    return Err(DataError::Storage {
                        stage: "dataspec.io".into(),
                        reason: format!(
                            "FileNotFound: no files matched glob {g:?} for {}",
                            resolved.display()
                        ),
                    });
                }
            }
            let mut stats = Vec::new();
            if collect_stats {
                let (size, mtime_ns) = stat_file_entry(&resolved)?;
                stats.push(FileStatEntry {
                    path: path_to_posix(&resolved),
                    size,
                    mtime_ns,
                });
            }
            return Ok(ResolvedSourceFiles {
                root: resolved.clone(),
                files: vec![resolved],
                is_hive: false,
                all_hive_date_bounded: false,
                stats,
            });
        }
        (resolved, None, None)
    };

    let extra_glob: Option<(Regex, bool)> = match glob_filter.filter(|s| !s.trim().is_empty()) {
        Some(g) => Some((compile_glob_regex(g)?, g.contains('/') || g.contains('\\'))),
        None => None,
    };
    let effective_max_depth = match (path_max_depth, glob_filter.filter(|s| !s.trim().is_empty())) {
        (Some(d), _) => Some(d),
        (None, Some(g)) if (g.contains('/') || g.contains('\\')) && !g.contains("**") => {
            Some(g.replace('\\', "/").split('/').count())
        }
        _ => None,
    };

    let has_bounds = cutoff.is_some() || min_date.is_some();
    let mut is_hive = partition_keys.is_some_and(|ks| !ks.is_empty());
    let detect_hive = partition_keys.is_none();
    let custom_date_prefix = date_col
        .filter(|&c| c != "trade_date" && c != "year")
        .map(|c| format!("{c}="));

    let mut found: Vec<(String, PathBuf, u64, i128)> = Vec::new();
    let mut all_hive_date_bounded = true;
    let mut matched_before_pruning = 0usize;
    let mut pruned_by_date = false;

    // Stack entries: (dir_path, inherited_date_bounded, is_root, depth)
    let mut stack: Vec<(PathBuf, bool, bool, usize)> = vec![(root_dir.clone(), false, true, 0)];

    while let Some((cur_dir, parent_dated, is_root, depth)) = stack.pop() {
        let entries = std::fs::read_dir(&cur_dir).map_err(|e| DataError::Storage {
            stage: "dataspec.io".into(),
            reason: format!("failed to read directory {}: {e}", cur_dir.display()),
        })?;
        for entry_res in entries {
            let entry = entry_res.map_err(|e| DataError::Storage {
                stage: "dataspec.io".into(),
                reason: format!("failed to read entry in {}: {e}", cur_dir.display()),
            })?;
            let file_name = entry.file_name();
            let Some(name) = file_name.to_str() else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            let entry_path = entry.path();
            let meta = match std::fs::metadata(&entry_path) {
                Ok(m) => m,
                Err(_) => continue,
            };
            if meta.is_dir() {
                if is_root
                    && detect_hive
                    && (name.starts_with("trade_date=")
                        || name.starts_with("trading_day=")
                        || name.starts_with("year=")
                        || custom_date_prefix
                            .as_deref()
                            .is_some_and(|p| name.starts_with(p)))
                {
                    is_hive = true;
                }
                let mut child_dated = parent_dated;
                if let Some(raw_y) = name.strip_prefix("year=") {
                    if has_bounds
                        && raw_y.bytes().all(|b| b.is_ascii_digit())
                        && let Ok(y) = raw_y.parse::<i32>()
                    {
                        if cutoff.is_some_and(|c| y > c.year()) {
                            pruned_by_date = true;
                            continue;
                        }
                        if min_date.is_some_and(|m| y < m.year()) {
                            pruned_by_date = true;
                            continue;
                        }
                    }
                } else if let Some(raw_d) = name
                    .strip_prefix("trade_date=")
                    .or_else(|| name.strip_prefix("trading_day="))
                    .or_else(|| {
                        custom_date_prefix
                            .as_deref()
                            .and_then(|p| name.strip_prefix(p))
                    })
                    && let Some(d) = parse_segment_date(raw_d)
                {
                    if cutoff.is_some_and(|c| d > c) {
                        pruned_by_date = true;
                        continue;
                    }
                    if min_date.is_some_and(|m| d < m) {
                        pruned_by_date = true;
                        continue;
                    }
                    child_dated = true;
                }
                if effective_max_depth.is_none_or(|md| depth + 1 < md) {
                    stack.push((entry_path, child_dated, false, depth + 1));
                }
            } else if meta.is_file() && name.to_ascii_lowercase().ends_with(".parquet") {
                let rel_posix = entry_path
                    .strip_prefix(&root_dir)
                    .unwrap_or(&entry_path)
                    .to_string_lossy()
                    .replace('\\', "/");

                if let Some(re) = &path_glob_re
                    && !re.is_match(&rel_posix)
                {
                    continue;
                }
                if let Some((re, match_rel)) = &extra_glob {
                    let target = if *match_rel { rel_posix.as_str() } else { name };
                    if !re.is_match(target) {
                        continue;
                    }
                }
                matched_before_pruning += 1;

                let stem = &name[..name.len() - 8];
                let (keep, f_dated, was_pruned) =
                    check_file_date_pruning(stem, parent_dated, cutoff, min_date);
                if !keep {
                    if was_pruned {
                        pruned_by_date = true;
                    }
                    continue;
                }
                if !f_dated {
                    all_hive_date_bounded = false;
                }
                let posix = entry_path.to_string_lossy().replace('\\', "/");
                if collect_stats {
                    let mtime_ns = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map_or(0, |d| d.as_nanos() as i128);
                    found.push((posix, entry_path, meta.len(), mtime_ns));
                } else {
                    found.push((posix, entry_path, 0, 0));
                }
            }
        }
    }

    if (path_is_glob || extra_glob.is_some())
        && found.is_empty()
        && matched_before_pruning == 0
        && !pruned_by_date
    {
        return Err(DataError::Storage {
            stage: "dataspec.io".into(),
            reason: format!(
                "FileNotFound: no parquet files matched source {} (glob={glob_filter:?})",
                path.display()
            ),
        });
    }

    found.sort_by(|a, b| a.0.cmp(&b.0));
    let files: Vec<PathBuf> = found.iter().map(|t| t.1.clone()).collect();
    let stats: Vec<FileStatEntry> = if collect_stats {
        found
            .iter()
            .map(|t| FileStatEntry {
                path: t.0.clone(),
                size: t.2,
                mtime_ns: t.3,
            })
            .collect()
    } else {
        Vec::new()
    };
    let bounded = !files.is_empty() && is_hive && all_hive_date_bounded;

    Ok(ResolvedSourceFiles {
        root: root_dir,
        files,
        is_hive,
        all_hive_date_bounded: bounded,
        stats,
    })
}

/// Discover Parquet files under `path` (single file, glob pattern, or recursive directory / Hive layout),
/// pruning `year=`, `trade_date=`, `<date_col>=`, `YYYYMMDD.parquet`, and `YYYY` filename tokens outside
/// `[min_date, cutoff]` in deterministic sorted order, optionally collecting file stats.
pub fn resolve_source_files_with_meta(
    path: &Path,
    cutoff: Option<NaiveDate>,
    min_date: Option<NaiveDate>,
    partition_keys: Option<&[String]>,
    date_col: Option<&str>,
    collect_stats: bool,
) -> Result<ResolvedSourceFiles, DataError> {
    resolve_source_path_with_glob(
        path,
        None,
        cutoff,
        min_date,
        partition_keys,
        date_col,
        collect_stats,
    )
}

/// Resolve Parquet files for a [`TableSource`] supporting `SourceRef::Path` (file, dir, glob),
/// `SourceRef::Files` (explicit file list), and `TableSource.glob` filtering (AF-038).
pub fn resolve_table_source_files(
    source: &TableSource,
    cutoff: Option<NaiveDate>,
    min_date: Option<NaiveDate>,
    partition_keys_override: Option<&[String]>,
    date_col_override: Option<&str>,
    collect_stats: bool,
) -> Result<ResolvedSourceFiles, DataError> {
    let eff_pkeys = partition_keys_override.or(source.partition_keys.as_deref());
    let eff_date_col = date_col_override.or(Some(source.date_col.as_str()));
    match &source.source {
        SourceRef::Path(path) => resolve_source_path_with_glob(
            path,
            source.glob.as_deref(),
            cutoff,
            min_date,
            eff_pkeys,
            eff_date_col,
            collect_stats,
        ),
        SourceRef::Files(raw_files) => {
            if raw_files.is_empty() {
                return Err(DataError::Storage {
                    stage: "dataspec.io".into(),
                    reason: "FileNotFound: TableSource file list is empty".into(),
                });
            }
            let extra_glob: Option<(Regex, bool)> =
                match source.glob.as_deref().filter(|s| !s.trim().is_empty()) {
                    Some(g) => Some((compile_glob_regex(g)?, g.contains('/') || g.contains('\\'))),
                    None => None,
                };
            let mut found: Vec<(String, PathBuf, u64, i128)> = Vec::with_capacity(raw_files.len());
            let mut matched_before_pruning = 0usize;
            let mut pruned_by_date = false;
            let mut common_root: Option<PathBuf> = None;

            for raw in raw_files {
                let resolved = normalize_path(raw);
                if !resolved.exists() || !resolved.is_file() {
                    return Err(DataError::Storage {
                        stage: "dataspec.io".into(),
                        reason: format!(
                            "FileNotFound: DataSpec source file does not exist: {}",
                            resolved.display()
                        ),
                    });
                }
                if common_root.is_none() {
                    common_root = resolved.parent().map(Path::to_path_buf);
                }
                let posix = path_to_posix(&resolved);
                let name = resolved.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if let Some((re, match_full)) = &extra_glob {
                    let target = if *match_full { posix.as_str() } else { name };
                    if !re.is_match(target) {
                        continue;
                    }
                }
                matched_before_pruning += 1;

                let stem = resolved.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                let (keep, _, was_pruned) = check_file_date_pruning(stem, false, cutoff, min_date);
                if !keep {
                    if was_pruned {
                        pruned_by_date = true;
                    }
                    continue;
                }
                if collect_stats {
                    let (size, mtime_ns) = stat_file_entry(&resolved)?;
                    found.push((posix, resolved, size, mtime_ns));
                } else {
                    found.push((posix, resolved, 0, 0));
                }
            }

            if found.is_empty() && matched_before_pruning == 0 && !pruned_by_date {
                return Err(DataError::Storage {
                    stage: "dataspec.io".into(),
                    reason: format!(
                        "FileNotFound: no files in TableSource file list matched glob {:?}",
                        source.glob
                    ),
                });
            }

            found.sort_by(|a, b| a.0.cmp(&b.0));
            let files: Vec<PathBuf> = found.iter().map(|t| t.1.clone()).collect();
            let stats: Vec<FileStatEntry> = if collect_stats {
                found
                    .iter()
                    .map(|t| FileStatEntry {
                        path: t.0.clone(),
                        size: t.2,
                        mtime_ns: t.3,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let is_hive = eff_pkeys.is_some_and(|ks| !ks.is_empty());
            Ok(ResolvedSourceFiles {
                root: common_root.unwrap_or_else(|| PathBuf::from(".")),
                files,
                is_hive,
                all_hive_date_bounded: false,
                stats,
            })
        }
        SourceRef::Batch(_) => Err(DataError::Contract {
            detail: "cannot resolve disk files for in-memory RecordBatch TableSource".into(),
        }),
        SourceRef::ClickHouse(_) => Err(DataError::Contract {
            detail: "cannot resolve disk files for ClickHouse TableSource".into(),
        }),
    }
}

/// Convenience wrapper returning `(files, is_hive)` without collecting file stats.
pub fn resolve_source_files(
    path: &Path,
    cutoff: Option<NaiveDate>,
    min_date: Option<NaiveDate>,
    partition_keys: Option<&[String]>,
) -> Result<(Vec<PathBuf>, bool), DataError> {
    let res = resolve_source_files_with_meta(path, cutoff, min_date, partition_keys, None, false)?;
    Ok((res.files, res.is_hive))
}

/// Filter a `DataTable` to rows with non-null `date_col` within `[min_date, cutoff]`.
fn filter_table_date_bounds(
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
    for i in 0..days.len() {
        let ok =
            valid[i] != 0 && lo.is_none_or(|m| days[i] >= m) && hi.is_none_or(|c| days[i] <= c);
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

struct ParquetChunkReadOptions<'a> {
    root: &'a Path,
    is_hive: bool,
    needed_cols: Option<&'a HashSet<String>>,
    date_col: Option<&'a str>,
    min_date: Option<NaiveDate>,
    cutoff: Option<NaiveDate>,
    apply_row_date_filter: bool,
}

/// Read a single Parquet file with optional column projection and Hive partition column injection.
fn read_parquet_file_chunk(
    file_path: &Path,
    opts: &ParquetChunkReadOptions<'_>,
) -> Result<DataTable, DataError> {
    let root = opts.root;
    let is_hive = opts.is_hive;
    let needed_cols = opts.needed_cols;
    let date_col = opts.date_col;
    let min_date = opts.min_date;
    let cutoff = opts.cutoff;
    let apply_row_date_filter = opts.apply_row_date_filter;
    let file = File::open(file_path).map_err(|e| DataError::Storage {
        stage: "dataspec.io".into(),
        reason: format!("failed to open parquet {}: {e}", file_path.display()),
    })?;
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| DataError::Storage {
            stage: "dataspec.io".into(),
            reason: format!(
                "failed to read parquet metadata {}: {e}",
                file_path.display()
            ),
        })?;
    let arrow_schema = builder.schema().clone();
    if builder.metadata().file_metadata().num_rows() == 0 || arrow_schema.fields().is_empty() {
        return Ok(DataTable::empty());
    }
    let parquet_schema = builder.parquet_schema().clone();

    let hive_kv = if is_hive {
        extract_hive_kv(root, file_path)
    } else {
        BTreeMap::new()
    };

    let reader = if let Some(wanted) = needed_cols {
        let mut proj_roots: Vec<usize> = Vec::new();
        for (idx, f) in arrow_schema.fields().iter().enumerate() {
            if wanted.contains(f.name()) || date_col.is_some_and(|dc| f.name() == dc) {
                proj_roots.push(idx);
            }
        }
        if proj_roots.is_empty() && !arrow_schema.fields().is_empty() {
            // Keep column 0 if needed_cols didn't match file columns (e.g. only Hive cols requested)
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
        stage: "dataspec.io".into(),
        reason: format!(
            "failed to build parquet reader {}: {e}",
            file_path.display()
        ),
    })?;

    let mut chunks = Vec::new();
    for batch_res in reader {
        let batch = batch_res.map_err(|e| DataError::Storage {
            stage: "dataspec.io".into(),
            reason: format!("failed to read batch from {}: {e}", file_path.display()),
        })?;
        if batch.num_rows() == 0 {
            continue;
        }
        let mut tbl = DataTable::from_record_batch(&batch)?;
        if is_hive && !hive_kv.is_empty() {
            let n = tbl.num_rows();
            for (k, v) in &hive_kv {
                if !tbl.has_column(k)
                    && needed_cols.is_none_or(|w| {
                        w.contains(k) || date_col == Some(k.as_str()) || k == "trading_day"
                    })
                {
                    let mut b = StringBuilder::with_capacity(n, n * v.len());
                    for _ in 0..n {
                        b.append_value(v);
                    }
                    tbl.set_column(k.clone(), ColumnData::Str(b.finish()))?;
                }
            }
        }
        // Positional `YYYYMMDD.parquet` lakes may omit an internal date column;
        // synthesize `trade_date` from the filename stem when neither `trade_date` nor `date` exists.
        if !tbl.has_column("trade_date")
            && !tbl.has_column("date")
            && let Some(stem) = file_path.file_stem().and_then(|s| s.to_str())
            && let Some(stem_date) = parse_segment_date(stem)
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
        if apply_row_date_filter && let Some(dc) = date_col {
            tbl = filter_table_date_bounds(tbl, dc, min_date, cutoff);
        }
        if !tbl.is_empty() {
            chunks.push(tbl);
        }
    }

    DataTable::concat_tables(chunks)
}

/// Load a `TableSource` (Parquet file, Hive directory, or in-memory `RecordBatch`),
/// physically filtering `[min_date, cutoff]` on `date_col` and projecting `select_cols` when given.
pub fn load_table_raw(
    source: &TableSource,
    cutoff: Option<NaiveDate>,
    min_date: Option<NaiveDate>,
    date_col_override: Option<&str>,
    partition_keys_override: Option<&[String]>,
    select_cols: Option<&[String]>,
) -> Result<DataTable, DataError> {
    let eff_date_col = date_col_override.or(Some(source.date_col.as_str()));
    let eff_pkeys = partition_keys_override.or(source.partition_keys.as_deref());

    let mut table = match &source.source {
        SourceRef::Batch(batch) => {
            let tbl = DataTable::from_record_batch(batch)?;
            if let Some(dc) = eff_date_col
                && (cutoff.is_some() || min_date.is_some())
            {
                filter_table_date_bounds(tbl, dc, min_date, cutoff)
            } else {
                tbl
            }
        }
        SourceRef::ClickHouse(ch_spec) => super::sources::clickhouse::load_clickhouse_table(
            ch_spec,
            &source.key,
            eff_date_col,
            cutoff,
            min_date,
        )?,
        SourceRef::Path(path) if super::sources::zip_parquet::is_zip_parquet_source(path) => {
            super::sources::zip_parquet::load_zip_parquet_table(
                path,
                &super::sources::zip_parquet::ZipLimits {
                    allow_nested_paths: true,
                    ..super::sources::zip_parquet::ZipLimits::default()
                },
                cutoff,
                min_date,
                eff_date_col,
                select_cols,
            )?
        }
        SourceRef::Path(_) | SourceRef::Files(_) => {
            let resolved = resolve_table_source_files(
                source,
                cutoff,
                min_date,
                eff_pkeys,
                eff_date_col,
                false,
            )?;
            if resolved.files.is_empty() {
                return Ok(DataTable::empty());
            }
            let hive_bounded = resolved.all_hive_date_bounded
                && eff_date_col.is_some_and(|dc| dc == "trade_date" || resolved.is_hive);
            let apply_row_filter =
                (cutoff.is_some() || min_date.is_some()) && eff_date_col.is_some() && !hive_bounded;

            // Only push down select_cols into Parquet projection if we check all columns exist
            // (matching dataspec.py: if any requested col is missing, fall back to full columns so
            // downstream callers get the exact same column-not-found error or fallback).
            let needed_set: Option<HashSet<String>> = select_cols.and_then(|cols| {
                if cols.is_empty() {
                    None
                } else {
                    Some(cols.iter().cloned().collect())
                }
            });

            let chunk_opts = ParquetChunkReadOptions {
                root: &resolved.root,
                is_hive: resolved.is_hive,
                needed_cols: needed_set.as_ref(),
                date_col: eff_date_col,
                min_date,
                cutoff,
                apply_row_date_filter: apply_row_filter,
            };
            let tables: Result<Vec<DataTable>, DataError> = if resolved.files.len() == 1 {
                Ok(vec![read_parquet_file_chunk(
                    &resolved.files[0],
                    &chunk_opts,
                )?])
            } else {
                resolved
                    .files
                    .par_iter()
                    .map(|f| read_parquet_file_chunk(f, &chunk_opts))
                    .collect()
            };
            DataTable::concat_tables(tables?)?
        }
    };

    // AF-090: Enforce cross-midnight trading_day <= cutoff pruning when a session clock
    // defines a night-session rollover threshold (e.g., CnFutures >= 20:00 -> next trading day).
    if let (Some(c_dt), Some(roll_sec)) = (
        cutoff,
        source
            .session_clock
            .as_ref()
            .and_then(|c| c.night_rollover_sec()),
    ) && !table.is_empty()
    {
        let c_day = naive_date_to_epoch_days(c_dt);
        if let Some(td_col) = ["trading_day", "TradingDay", "trading_date", "TradingDate"]
            .into_iter()
            .find(|&c| table.has_column(c))
        {
            table = filter_table_date_bounds(table, td_col, None, Some(c_dt));
        } else {
            let date_src_col = eff_date_col.filter(|c| table.has_column(c)).or_else(|| {
                source
                    .timestamp_col
                    .as_deref()
                    .filter(|c| table.has_column(c))
            });
            let time_src_col = source
                .timestamp_col
                .as_deref()
                .filter(|c| table.has_column(c))
                .or_else(|| {
                    ["bar_time", "timestamp", "datetime", "time"]
                        .into_iter()
                        .find(|&c| table.has_column(c))
                });
            if let (Some(dc), Some(tc)) = (date_src_col, time_src_col)
                && let (Some(dcol), Some(tcol)) = (table.column(dc), table.column(tc))
            {
                let (days, valid) = dcol.to_date32();
                let secs = column_time_of_day_secs(tcol);
                let mut all_keep = true;
                let mut keep = Vec::with_capacity(days.len());
                for ((&d, &m), &sec_opt) in days.iter().zip(valid.iter()).zip(secs.iter()) {
                    let eff_day = if sec_opt.is_some_and(|s| s >= roll_sec) {
                        d.saturating_add(1)
                    } else {
                        d
                    };
                    let ok = m != 0 && eff_day <= c_day;
                    if !ok {
                        all_keep = false;
                    }
                    keep.push(ok);
                }
                if !all_keep {
                    table = table.filter_mask(&keep);
                }
            }
        }
    }

    if let Some(cols) = select_cols
        && !table.is_empty()
    {
        let mut dedup: Vec<String> = Vec::with_capacity(cols.len());
        for c in cols {
            if !dedup.iter().any(|x| x == c) {
                dedup.push(c.clone());
            }
        }
        if !dedup.is_empty() && dedup.iter().all(|c| table.has_column(c)) {
            table = table.select(&dedup)?;
        }
    }

    Ok(table)
}

/// Load a trading calendar source (prioritizing `trade_date`, `cal_date`, `date` before generic
/// `*_date` / `Date32` columns — preserving AF-035 `bar_index_since_listing()` exactness!).
pub fn load_calendar_dates(
    calendar_source: &TableSource,
    cutoff: Option<NaiveDate>,
) -> Result<Vec<NaiveDate>, DataError> {
    // Load without pre-filtering by date_col because Tushare trade_cal uses `cal_date`
    let raw_src = TableSource {
        source: calendar_source.source.clone(),
        key: calendar_source.key.clone(),
        date_col: String::new(),
        partition_keys: calendar_source.partition_keys.clone(),
        glob: calendar_source.glob.clone(),
        frequency: None,
        timestamp_col: None,
        session_clock: None,
    };
    let mut cal_df = match &raw_src.source {
        SourceRef::Batch(b) => DataTable::from_record_batch(b)?,
        SourceRef::ClickHouse(ch_spec) => {
            let cal_dc = (!calendar_source.date_col.trim().is_empty())
                .then_some(calendar_source.date_col.as_str());
            super::sources::clickhouse::load_clickhouse_table(ch_spec, "", cal_dc, cutoff, None)?
        }
        SourceRef::Path(_) | SourceRef::Files(_) => {
            let resolved = resolve_table_source_files(
                &raw_src,
                cutoff,
                None,
                raw_src.partition_keys.as_deref(),
                None,
                false,
            )?;
            if resolved.files.is_empty() {
                return Ok(Vec::new());
            }
            let chunk_opts = ParquetChunkReadOptions {
                root: &resolved.root,
                is_hive: resolved.is_hive,
                needed_cols: None,
                date_col: None,
                min_date: None,
                cutoff: None,
                apply_row_date_filter: false,
            };
            let tables: Result<Vec<DataTable>, DataError> = resolved
                .files
                .par_iter()
                .map(|f| read_parquet_file_chunk(f, &chunk_opts))
                .collect();
            DataTable::concat_tables(tables?)?
        }
    };

    if cal_df.is_empty() || cal_df.num_cols() == 0 {
        return Ok(Vec::new());
    }

    // Priority 1: explicit canonical calendar date column names
    let cal_col = ["trade_date", "cal_date", "date"]
        .into_iter()
        .find(|&c| cal_df.has_column(c))
        .map(str::to_string)
        // Priority 2: any `*_date` or `Date32` column
        .or_else(|| {
            cal_df
                .columns()
                .iter()
                .find(|(name, col)| name.ends_with("_date") || col.kind() == ColumnKind::Date32)
                .map(|(name, _)| name.clone())
        })
        // Priority 3: first column
        .unwrap_or_else(|| cal_df.columns()[0].0.clone());

    if let Some(open_col) = cal_df.column("is_open") {
        let keep: Vec<bool> = match open_col {
            ColumnData::I64 { values, valid } => (0..values.len())
                .map(|i| !valid.as_ref().is_some_and(|m| m[i] == 0) && values[i] == 1)
                .collect(),
            ColumnData::F64 { values, valid } => (0..values.len())
                .map(|i| !valid.as_ref().is_some_and(|m| m[i] == 0) && values[i] == 1.0)
                .collect(),
            ColumnData::Bool { values, valid } => (0..values.len())
                .map(|i| !valid.as_ref().is_some_and(|m| m[i] == 0) && values[i] != 0)
                .collect(),
            ColumnData::Str(arr) => (0..arr.len())
                .map(|i| !arr.is_null(i) && arr.value(i).trim() == "1")
                .collect(),
            ColumnData::Date32 { .. } => vec![true; cal_df.num_rows()],
        };
        cal_df = cal_df.filter_mask(&keep);
    }

    if cal_df.is_empty() {
        return Ok(Vec::new());
    }

    let (days, valid) = cal_df
        .column(&cal_col)
        .ok_or_else(|| DataError::Internal {
            reason: format!("calendar column {cal_col:?} missing after selection"),
        })?
        .to_date32();
    let hi_day = cutoff.map(naive_date_to_epoch_days);
    let mut uniq_days: Vec<i32> = Vec::with_capacity(days.len());
    for i in 0..days.len() {
        if valid[i] != 0 && hi_day.is_none_or(|c| days[i] <= c) {
            uniq_days.push(days[i]);
        }
    }
    uniq_days.sort_unstable();
    uniq_days.dedup();
    Ok(uniq_days
        .into_iter()
        .filter_map(epoch_days_to_naive_date)
        .collect())
}

/// Fingerprint a `TableSource` deterministically:
/// - Parquet/Hive path: `(posix_path, size_bytes, mtime_ns)` metadata list for files in `[min_date, cutoff]`.
/// - In-memory `RecordBatch`: SHA-256 (24 hex chars) of Arrow IPC stream bytes + shape.
pub fn fingerprint_source(
    source: &TableSource,
    cutoff: Option<NaiveDate>,
    min_date: Option<NaiveDate>,
    partition_keys_override: Option<&[String]>,
) -> Result<Value, DataError> {
    let eff_pkeys = partition_keys_override.or(source.partition_keys.as_deref());
    match &source.source {
        SourceRef::Path(path) if super::sources::zip_parquet::is_zip_parquet_source(path) => {
            let archives =
                super::sources::zip_parquet::resolve_zip_archives(path, cutoff, min_date)?;
            let mut entries = Vec::with_capacity(archives.len());
            for archive in &archives {
                let (size, mtime_ns) = stat_file_entry(archive)?;
                entries.push(json!([path_to_posix(archive), size, mtime_ns]));
            }
            Ok(json!({
                "files": entries,
                "glob": source.glob,
                "hive": false,
                "kind": "zip_parquet",
                "root": path_to_posix(path),
            }))
        }
        SourceRef::Path(_) | SourceRef::Files(_) => {
            let resolved = resolve_table_source_files(
                source,
                cutoff,
                min_date,
                eff_pkeys,
                Some(source.date_col.as_str()),
                true,
            )?;
            let entries: Vec<Value> = resolved
                .stats
                .iter()
                .map(|s| json!([s.path, s.size, s.mtime_ns]))
                .collect();
            Ok(json!({
                "files": entries,
                "glob": source.glob,
                "hive": resolved.is_hive,
                "kind": "parquet",
                "root": path_to_posix(&resolved.root),
            }))
        }
        SourceRef::Batch(batch) => {
            let mut buf: Vec<u8> = Vec::new();
            {
                let mut writer =
                    IpcStreamWriter::try_new(&mut buf, &batch.schema()).map_err(|e| {
                        DataError::Storage {
                            stage: "dataspec.io".into(),
                            reason: format!("failed to serialize batch for fingerprint: {e}"),
                        }
                    })?;
                writer.write(batch).map_err(|e| DataError::Storage {
                    stage: "dataspec.io".into(),
                    reason: format!("failed to write IPC batch for fingerprint: {e}"),
                })?;
                writer.finish().map_err(|e| DataError::Storage {
                    stage: "dataspec.io".into(),
                    reason: format!("failed to finish IPC stream for fingerprint: {e}"),
                })?;
            }
            let digest = sha256_hex_prefix(&buf, 24);
            Ok(json!({
                "kind": "memory",
                "sha256": digest,
                "shape": [batch.num_rows(), batch.num_columns()],
            }))
        }
        SourceRef::ClickHouse(ch) => Ok(json!({
            "columns": ch.columns,
            "cutoff": cutoff.map(|d| d.format("%Y-%m-%d").to_string()),
            "date_col": source.date_col,
            "date_format": ch.date_format,
            "dedup_order_by": ch.dedup_order_by,
            "final": ch.final_,
            "kind": "clickhouse",
            "max_rows": ch.max_rows,
            "min_date": min_date.map(|d| d.format("%Y-%m-%d").to_string()),
            "table": ch.table,
            "where_clause": ch.where_clause,
        })),
    }
}

/// Write a `DataTable` atomically to a Parquet file via `O_EXCL` temp file + `sync_all()` +
/// rename (LZ4 compressed when `compress` is true, else uncompressed).
pub fn write_table_parquet(
    table: &DataTable,
    path: &Path,
    compress: bool,
) -> Result<(), DataError> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    std::fs::create_dir_all(parent).map_err(|e| DataError::Storage {
        stage: "dataspec.io".into(),
        reason: format!("failed to create directory {}: {e}", parent.display()),
    })?;
    let batch = table.to_record_batch()?;
    let stem = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("table.parquet");
    let (file, guard) =
        crate::storage::fs_read::create_exclusive_temp(parent, stem, "dataspec.io")?;
    let props = WriterProperties::builder()
        .set_compression(if compress {
            Compression::LZ4_RAW
        } else {
            Compression::UNCOMPRESSED
        })
        .build();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props)).map_err(|e| {
        DataError::Storage {
            stage: "dataspec.io".into(),
            reason: format!("failed to init parquet writer {}: {e}", path.display()),
        }
    })?;
    writer.write(&batch).map_err(|e| DataError::Storage {
        stage: "dataspec.io".into(),
        reason: format!("failed to write parquet {}: {e}", path.display()),
    })?;
    let file = writer.into_inner().map_err(|e| DataError::Storage {
        stage: "dataspec.io".into(),
        reason: format!("failed to close parquet {}: {e}", path.display()),
    })?;
    file.sync_all().map_err(|e| DataError::Storage {
        stage: "dataspec.io".into(),
        reason: format!("failed to sync parquet {}: {e}", path.display()),
    })?;
    drop(file);
    guard.persist(path, "dataspec.io")
}

/// Read a single Parquet file into a `DataTable`.
pub fn read_table_parquet(path: &Path) -> Result<DataTable, DataError> {
    let src = TableSource::new(path);
    load_table_raw(&src, None, None, None, None, None)
}

/// Write a `DataTable` atomically to an Arrow IPC file via `O_EXCL` temp file + `sync_all()` +
/// rename (fast cache format).
pub fn write_table_ipc(table: &DataTable, path: &Path) -> Result<(), DataError> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    std::fs::create_dir_all(parent).map_err(|e| DataError::Storage {
        stage: "dataspec.io".into(),
        reason: format!("failed to create directory {}: {e}", parent.display()),
    })?;
    let batch = table.to_record_batch()?;
    let stem = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("table.ipc");
    let (file, guard) =
        crate::storage::fs_read::create_exclusive_temp(parent, stem, "dataspec.io")?;
    let mut writer =
        IpcFileWriter::try_new(file, &batch.schema()).map_err(|e| DataError::Storage {
            stage: "dataspec.io".into(),
            reason: format!("failed to init IPC writer {}: {e}", path.display()),
        })?;
    writer.write(&batch).map_err(|e| DataError::Storage {
        stage: "dataspec.io".into(),
        reason: format!("failed to write IPC batch {}: {e}", path.display()),
    })?;
    writer.finish().map_err(|e| DataError::Storage {
        stage: "dataspec.io".into(),
        reason: format!("failed to finish IPC file {}: {e}", path.display()),
    })?;
    let file = writer.into_inner().map_err(|e| DataError::Storage {
        stage: "dataspec.io".into(),
        reason: format!("failed to finalize IPC file {}: {e}", path.display()),
    })?;
    file.sync_all().map_err(|e| DataError::Storage {
        stage: "dataspec.io".into(),
        reason: format!("failed to sync IPC file {}: {e}", path.display()),
    })?;
    drop(file);
    guard.persist(path, "dataspec.io")
}

/// Read an Arrow IPC file into a `DataTable`.
pub fn read_table_ipc(path: &Path) -> Result<DataTable, DataError> {
    let file = File::open(path).map_err(|e| DataError::Storage {
        stage: "dataspec.io".into(),
        reason: format!("failed to open IPC file {}: {e}", path.display()),
    })?;
    let reader = IpcFileReader::try_new(file, None).map_err(|e| DataError::Storage {
        stage: "dataspec.io".into(),
        reason: format!("failed to read IPC file {}: {e}", path.display()),
    })?;
    let mut chunks = Vec::new();
    for batch_res in reader {
        let batch = batch_res.map_err(|e| DataError::Storage {
            stage: "dataspec.io".into(),
            reason: format!("failed to read IPC batch {}: {e}", path.display()),
        })?;
        chunks.push(DataTable::from_record_batch(&batch)?);
    }
    DataTable::concat_tables(chunks)
}
