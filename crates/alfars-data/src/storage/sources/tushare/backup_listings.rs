//! Historical exact listing evidence: observation support and missing-only
//! execution supplement. No terminal authority is supplied.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use arrow::record_batch::RecordBatch;

use super::hive;
use super::pit_helpers::{file_allocation, inspect_file, observed_at_micros};
use super::universe::types as universe;
use crate::{DataError, Sha256Hasher};

const TABLE: &str = "bak_basic";
const MAX_DATES: usize = 64;
const MAX_VERSIONS: usize = 256;
// Date/revision paths, strings, directory scratch and one decoded listing map.
const WORKSPACE: usize = 512 * 1024 + (7000 + 5000) * 256;

fn invalid(detail: impl std::fmt::Display) -> DataError {
    DataError::Contract {
        detail: format!("historical style listings: {detail}"),
    }
}

fn limited(detail: &str) -> DataError {
    DataError::ResourceLimit {
        detail: format!("historical style listings: {detail}"),
    }
}

fn path_bound(path: &Path) -> Result<(), DataError> {
    if path.as_os_str().len() > 4096 {
        return Err(limited("path exceeds 4096 bytes"));
    }
    Ok(())
}

fn date(value: &str) -> Result<(), DataError> {
    hive::validate_date_component("listing date", value).map_err(invalid)
}

fn timestamp(value: &str) -> Result<(), DataError> {
    let parsed =
        chrono::NaiveDateTime::parse_from_str(value, "%Y%m%dT%H%M%S%fZ").map_err(invalid)?;
    if parsed.format("%Y%m%dT%H%M%S%fZ").to_string() != value {
        return Err(invalid("noncanonical observation timestamp"));
    }
    Ok(())
}

fn directory(path: &Path) -> Result<Option<std::fs::ReadDir>, DataError> {
    path_bound(path)?;
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(invalid(e)),
        Ok(meta) if !meta.file_type().is_dir() => Err(invalid("expected a regular directory")),
        Ok(_) => std::fs::read_dir(path).map(Some).map_err(invalid),
    }
}

fn only_child(parent: &Path, expected: &str, is_dir: bool) -> Result<PathBuf, DataError> {
    let mut entries = directory(parent)?.ok_or_else(|| invalid("missing PIT directory"))?;
    let entry = entries
        .next()
        .transpose()
        .map_err(invalid)?
        .ok_or_else(|| invalid("incomplete PIT revision"))?;
    let kind = entry.file_type().map_err(invalid)?;
    if entry.file_name() != expected
        || (if is_dir {
            !kind.is_dir()
        } else {
            !kind.is_file()
        })
        || entries.next().transpose().map_err(invalid)?.is_some()
    {
        return Err(invalid("unexpected or incomplete PIT layout"));
    }
    let path = entry.path();
    path_bound(&path)?;
    Ok(path)
}

fn partitions(root: &Path, cap: usize) -> Result<Vec<String>, DataError> {
    if cap < WORKSPACE {
        return Err(limited("metadata workspace exceeds grant"));
    }
    let mut dates = Vec::new();
    if let Some(entries) = directory(&root.join("pit").join(TABLE))? {
        for entry in entries {
            if dates.len() == MAX_DATES {
                return Err(limited("more than 64 snapshot dates"));
            }
            let entry = entry.map_err(invalid)?;
            path_bound(&entry.path())?;
            if !entry.file_type().map_err(invalid)?.is_dir() {
                return Err(invalid("snapshot date is not a regular directory"));
            }
            let name = entry.file_name();
            let day = name
                .to_str()
                .and_then(|s| s.strip_prefix("trade_date="))
                .ok_or_else(|| invalid("invalid snapshot partition"))?;
            date(day)?;
            dates.push(day.to_owned());
        }
    }
    dates.sort();
    Ok(dates)
}

// Streaming selection avoids the generic PIT resolver's unbounded revision Vec.
fn revision(
    root: &Path,
    day: &str,
    cutoff: &str,
    cap: usize,
) -> Result<(Option<(String, PathBuf)>, usize), DataError> {
    if cap < WORKSPACE {
        return Err(limited("metadata workspace exceeds grant"));
    }
    date(day)?;
    timestamp(cutoff)?;
    let parent = root
        .join("pit")
        .join(TABLE)
        .join(format!("trade_date={day}"));
    if directory(&parent)?.is_none() {
        return Ok((None, 0));
    }
    let version_root = only_child(&parent, &format!("_file={day}.parquet"), true)?;
    let mut chosen: Option<(String, PathBuf)> = None;
    let mut count = 0;
    for entry in directory(&version_root)?.ok_or_else(|| invalid("missing version directory"))? {
        if count == MAX_VERSIONS {
            return Err(limited("more than 256 PIT revisions"));
        }
        count += 1;
        let entry = entry.map_err(invalid)?;
        path_bound(&entry.path())?;
        if !entry.file_type().map_err(invalid)?.is_dir() {
            return Err(invalid("PIT revision is not a regular directory"));
        }
        let name = entry.file_name();
        let observed = name
            .to_str()
            .and_then(|s| s.strip_prefix("observed_at="))
            .ok_or_else(|| invalid("invalid PIT revision name"))?;
        timestamp(observed)?;
        let file = only_child(&entry.path(), "data.parquet", false)?;
        if observed <= cutoff
            && chosen
                .as_ref()
                .is_none_or(|(prior, _)| observed > prior.as_str())
        {
            chosen = Some((observed.to_owned(), file));
        }
    }
    if count == 0 {
        return Err(invalid("empty PIT revision directory"));
    }
    Ok((chosen, count))
}

pub fn validate_batch(batch: &RecordBatch, day: &str) -> Result<BTreeMap<String, i64>, DataError> {
    date(day)?;
    if batch.num_rows() == 0 || batch.num_rows() >= 7000 {
        return Err(invalid(
            "empty or possibly truncated backup listing response",
        ));
    }
    let mut rows = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for row in 0..batch.num_rows() {
        let symbol = universe::cell_str(batch, "ts_code", row)
            .ok_or_else(|| invalid("listing row lacks symbol"))?;
        if symbol.len() != 9
            || !symbol.as_bytes()[..6].iter().all(u8::is_ascii_digit)
            || ![".SH", ".SZ", ".BJ"].iter().any(|s| symbol.ends_with(s))
        {
            return Err(invalid("invalid listing symbol"));
        }
        let observed =
            super::source::required_date_text(batch, "trade_date", row).map_err(invalid)?;
        if observed != day || !seen.insert(symbol.to_owned()) {
            return Err(invalid(
                "inconsistent snapshot date or duplicate listing symbol",
            ));
        }
        // Retain the provider's exact unknown-date placeholder in the source
        // snapshot; it supplies no listing date or before-listing inference.
        if universe::cell_str(batch, "list_date", row).as_deref() == Some("0") {
            continue;
        }
        let listed = super::source::required_date_text(batch, "list_date", row).map_err(invalid)?;
        if listed.as_str() > day {
            return Err(invalid("listing or snapshot date is inconsistent"));
        }
        rows.insert(symbol, listed.parse().map_err(invalid)?);
    }
    Ok(rows)
}

fn read_bounded(
    path: &Path,
    cap: usize,
    hash: &mut Sha256Hasher,
) -> Result<(RecordBatch, usize), DataError> {
    path_bound(path)?;
    if !std::fs::symlink_metadata(path)
        .map_err(invalid)?
        .file_type()
        .is_file()
    {
        return Err(invalid("snapshot is not a regular file"));
    }
    let grant = cap
        .checked_sub(WORKSPACE)
        .ok_or_else(|| limited("metadata exceeds grant"))?;
    let bytes = inspect_file(path, TABLE, hash, grant as u64)?;
    let metadata = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
        std::fs::File::open(path).map_err(invalid)?,
    )
    .map_err(invalid)?;
    let rows = metadata.metadata().file_metadata().num_rows();
    if !(1..7000).contains(&rows) {
        return Err(invalid("snapshot row count outside 1..7000 before decode"));
    }
    drop(metadata);
    Ok((
        hive::read_parquet(path).map_err(invalid)?,
        bytes as usize + WORKSPACE,
    ))
}

pub fn missing_listing_dates(
    root: &Path,
    cutoff: &str,
    missing: &BTreeSet<String>,
    cap: usize,
) -> Result<(BTreeMap<String, i64>, String, usize), DataError> {
    timestamp(cutoff)?;
    if missing.len() > 5000 {
        return Err(limited("more than 5000 requested symbols"));
    }
    let (found, identity, peak, _) =
        scan_listing_dates(root, cutoff, cap, |s| missing.contains(s))?;
    for symbol in missing {
        if !found.contains_key(symbol) {
            return Err(invalid(format!(
                "stock_basic and bak_basic lack listing date for {symbol}"
            )));
        }
    }
    Ok((found, identity, peak))
}

// Caches only absent primary symbols once per leased universe context.
// The existing strict style wrapper retains its exact digest and missing check.
pub(crate) fn scan_listing_dates(
    root: &Path,
    cutoff: &str,
    cap: usize,
    include: impl Fn(&String) -> bool,
) -> Result<(BTreeMap<String, i64>, String, usize, u64), DataError> {
    timestamp(cutoff)?;
    let mut found = BTreeMap::new();
    let mut hash = Sha256Hasher::new();
    hash.update(b"alfars.style-backup-listing.v1\0");
    let mut peak = WORKSPACE;
    let mut latest = 0;
    for day in partitions(root, cap)? {
        let (selected, _) = revision(root, &day, cutoff, cap)?;
        let Some((observed, path)) = selected else {
            continue;
        };
        let retained = found
            .len()
            .checked_mul(512)
            .ok_or_else(|| limited("listing map overflow"))?;
        let grant = cap
            .checked_sub(retained)
            .ok_or_else(|| limited("listing map exceeds grant"))?;
        let (batch, bound) = read_bounded(&path, grant, &mut hash)?;
        peak = peak.max(bound + retained);
        let rows = validate_batch(&batch, &day)?;
        latest = latest.max(observed_at_micros(&observed)?);
        hash.update(serde_json::to_vec(&(day, observed)).map_err(invalid)?);
        for (symbol, listed) in rows.into_iter().filter(|(s, _)| include(s)) {
            if (found.len() + 1)
                .checked_mul(512)
                .is_none_or(|n| n + bound > cap)
            {
                return Err(limited("supplementary listing map exceeds grant"));
            }
            if found
                .insert(symbol.clone(), listed)
                .is_some_and(|prior| prior != listed)
            {
                return Err(invalid(format!("conflicting listing dates for {symbol}")));
            }
        }
    }
    hash.update(serde_json::to_vec(&found).map_err(invalid)?);
    Ok((found, hash.finalize_hex(), peak, latest))
}

// Use the same bounded date/revision selectors as the real scan, retaining
// scalars only. A source-wide listing context supplies no symbol-count limit.
pub(crate) fn listing_workspace(
    root: &Path,
    cutoff: &str,
    symbol_limit: Option<usize>,
    cap: usize,
) -> Result<(u64, u64), DataError> {
    timestamp(cutoff)?;
    let mut rows = 0_u64;
    let mut decoder = 0_u64;
    let footer_grant = cap
        .checked_sub(WORKSPACE)
        .ok_or_else(|| limited("metadata workspace exceeds grant"))?;
    for day in partitions(root, cap)? {
        let (selected, _) = revision(root, &day, cutoff, cap)?;
        if let Some((_, path)) = selected {
            path_bound(&path)?;
            let (count, bound) = file_allocation(&path, TABLE, footer_grant as u64)?;
            if !(1..7000).contains(&count) {
                return Err(invalid("snapshot row count outside 1..7000 before decode"));
            }
            rows = rows
                .checked_add(count)
                .ok_or_else(|| limited("listing row bound overflow"))?;
            decoder = decoder.max(bound);
        }
    }
    let entries = symbol_limit.map_or(rows, |n| rows.min(n as u64));
    let retained = entries
        .checked_mul(512)
        .ok_or_else(|| limited("listing map overflow"))?;
    let peak = retained
        .checked_add(decoder)
        .and_then(|v| v.checked_add(WORKSPACE as u64))
        .ok_or_else(|| limited("listing workspace overflow"))?;
    Ok((retained, peak))
}
