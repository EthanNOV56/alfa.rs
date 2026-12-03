//! Historical exact listing evidence: CR-153 observation support and the
//! CR-178 missing-only execution supplement. No terminal authority is supplied.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use arrow::record_batch::RecordBatch;
use sha2::{Digest, Sha256};

use super::tushare::{TushareConfig, hive};
use super::{DataError, factor_coverage, universe};

const TABLE: &str = "bak_basic";
const MAX_DATES: usize = 64;
const MAX_VERSIONS: usize = 256;
// Date/revision paths, strings, directory scratch and one decoded listing map.
const WORKSPACE: usize = 512 * 1024 + (7000 + 5000) * 256;
const PUBLISH_CAP: usize = 64 * 1024 * 1024;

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
        let observed = super::tushare::source::required_date_text(batch, "trade_date", row)
            .map_err(invalid)?;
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
        let listed =
            super::tushare::source::required_date_text(batch, "list_date", row).map_err(invalid)?;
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
    hash: &mut Sha256,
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
    let bytes = factor_coverage::inspect_file(path, TABLE, hash, grant as u64)?;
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

// CR-163 caches only absent primary symbols once per leased universe context.
// The existing strict style wrapper retains its exact digest and missing check.
pub(super) fn scan_listing_dates(
    root: &Path,
    cutoff: &str,
    cap: usize,
    include: impl Fn(&String) -> bool,
) -> Result<(BTreeMap<String, i64>, String, usize, u64), DataError> {
    timestamp(cutoff)?;
    let mut found = BTreeMap::new();
    let mut hash = Sha256::new();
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
        latest = latest.max(super::account_market::observed_at_micros(&observed)?);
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
    Ok((found, format!("{:x}", hash.finalize()), peak, latest))
}

// Use the same bounded date/revision selectors as the real scan, retaining
// scalars only. A source-wide listing context supplies no symbol-count limit.
pub(super) fn listing_workspace(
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
            let (count, bound) =
                factor_coverage::file_allocation(&path, TABLE, footer_grant as u64)?;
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

pub fn publish(
    cfg: &TushareConfig,
    day: &str,
    observed: &str,
    batch: &RecordBatch,
) -> Result<(), DataError> {
    timestamp(observed)?;
    validate_batch(batch, day)?;
    let dates = partitions(&cfg.save_dir, PUBLISH_CAP)?;
    if !dates.iter().any(|date| date == day) && dates.len() == MAX_DATES {
        return Err(limited("new snapshot would exceed 64 dates"));
    }
    let (latest, count) = revision(&cfg.save_dir, day, "99991231T235959999999999Z", PUBLISH_CAP)?;
    let current = hive::partition_file(&cfg.hive_dir(), TABLE, "trade_date", day);
    let logical = hive::partition_logical_path("trade_date", day).map_err(invalid)?;
    let mut hash = Sha256::new();
    let prior = latest
        .as_ref()
        .map(|(_, path)| read_bounded(path, PUBLISH_CAP / 2, &mut hash).map(|p| p.0))
        .transpose()?;
    if let Some(prior) = &prior {
        validate_batch(prior, day)?;
    }
    if current.exists() {
        let (existing, _) = read_bounded(&current, PUBLISH_CAP / 2, &mut hash)?;
        if prior.as_ref() != Some(&existing) {
            return Err(invalid("current backup listing differs from latest PIT"));
        }
    }
    if prior.as_ref() != Some(batch) {
        if latest
            .as_ref()
            .is_some_and(|(at, _)| observed <= at.as_str())
        {
            return Err(invalid("changed observation timestamp must increase"));
        }
        if count == MAX_VERSIONS {
            return Err(limited("new observation would exceed 256 revisions"));
        }
    }
    hive::publish_file_versioned(&current, &cfg.pit_dir(), TABLE, &logical, observed, batch)
        .map_err(invalid)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn real_root() -> PathBuf {
        std::env::var_os("ALFARS_TEST_TUSHARE_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(".data/tushare"))
    }

    fn genuine() -> RecordBatch {
        hive::read_parquet(&hive::partition_file(
            &real_root().join("hive"),
            TABLE,
            "trade_date",
            "20180102",
        ))
        .expect("fetch the genuine 2018-01-02 backup listing snapshot first")
    }

    fn config(root: &Path) -> TushareConfig {
        let mut cfg = TushareConfig::load(None).unwrap();
        cfg.save_dir = root.to_owned();
        cfg
    }

    #[test]
    fn data_style_historical_listing_real() {
        let root = real_root();
        let requested = ["000022.SZ", "000043.SZ", "300114.SZ"]
            .map(str::to_owned)
            .into();
        let cutoff = hive::pit_observed_at();
        let (found, identity, _) =
            missing_listing_dates(&root, &cutoff, &requested, PUBLISH_CAP).unwrap();
        assert_eq!(found["000022.SZ"], 19930505);
        assert_eq!(found["000043.SZ"], 19940928);
        assert_eq!(found["300114.SZ"], 20100827);
        assert_eq!(
            identity,
            missing_listing_dates(&root, &cutoff, &requested, PUBLISH_CAP)
                .unwrap()
                .1
        );
        assert!(
            missing_listing_dates(&root, "20150101T000000000000000Z", &requested, PUBLISH_CAP)
                .is_err()
        );
        assert!(matches!(
            missing_listing_dates(&root, &cutoff, &requested, 1),
            Err(DataError::ResourceLimit { .. })
        ));
        let absent = tempfile::tempdir().unwrap();
        assert!(missing_listing_dates(absent.path(), &cutoff, &requested, PUBLISH_CAP).is_err());
    }

    #[test]
    fn tushare_backup_listing_real() {
        let batch = genuine();
        assert_eq!(
            batch.column_by_name("list_date").unwrap().data_type(),
            &arrow::datatypes::DataType::Utf8
        );
        let rows = validate_batch(&batch, "20180102").unwrap();
        assert_eq!(rows["000022.SZ"], 19930505);
        assert_eq!(rows["000043.SZ"], 19940928);
        assert_eq!(rows["300114.SZ"], 20100827);
        assert_eq!(batch.num_rows(), 3477);
        assert_eq!(rows.len(), 3467);
        assert!(!rows.contains_key("603161.SH"));
        let scratch = tempfile::tempdir().unwrap();
        let stamp = "20261002T010000000000000Z";
        publish(&config(scratch.path()), "20180102", stamp, &batch).unwrap();
        assert!(
            missing_listing_dates(
                scratch.path(),
                stamp,
                &["603161.SH".to_owned()].into(),
                PUBLISH_CAP
            )
            .unwrap_err()
            .to_string()
            .contains("lack listing date for 603161.SH")
        );
        assert!(validate_batch(&batch, "20180103").is_err());
        assert!(validate_batch(&batch.slice(0, 0), "20180102").is_err());
        let duplicate = hive::concat_batches(&[batch.slice(0, 1), batch.slice(0, 1)]).unwrap();
        assert!(
            validate_batch(&duplicate, "20180102")
                .unwrap_err()
                .to_string()
                .contains("duplicate")
        );
        assert_eq!(
            super::super::tushare::table::partition_key(TABLE),
            Some("trade_date")
        );
        assert!(super::super::tushare::table::lookup(TABLE).is_none());
    }

    #[test]
    fn data_style_listing_wire_types_real() {
        use super::super::tushare::{client::TableData, fetch::backup_listing_batch};
        let batch = genuine();
        let row = (0..batch.num_rows())
            .find(|&row| universe::cell_str(&batch, "ts_code", row).as_deref() == Some("603161.SH"))
            .unwrap();
        let fields = ["trade_date", "ts_code", "name", "list_date"]
            .map(str::to_owned)
            .to_vec();
        let values: Vec<_> = fields
            .iter()
            .map(|field| serde_json::Value::String(universe::cell_str(&batch, field, row).unwrap()))
            .collect();
        assert_eq!(values[3], serde_json::Value::String("0".into()));
        let genuine_response = || TableData {
            fields: fields.clone(),
            rows: vec![values.clone()],
        };
        let decoded = backup_listing_batch(genuine_response()).unwrap();
        assert!(validate_batch(&decoded, "20180102").unwrap().is_empty());
        // Representation/shape counterchecks around an authentic unavailable
        // observation; no replacement financial date or value is manufactured.
        let mut numeric = genuine_response();
        numeric.rows[0][3] =
            serde_json::Value::from(values[3].as_str().unwrap().parse::<i64>().unwrap());
        assert!(backup_listing_batch(numeric).is_err());
        let mut short = genuine_response();
        short.rows[0].pop();
        assert!(backup_listing_batch(short).is_err());
        let mut duplicate_header = genuine_response();
        duplicate_header.fields[3] = duplicate_header.fields[0].clone();
        assert!(backup_listing_batch(duplicate_header).is_err());
    }

    #[test]
    fn data_style_listing_revision_bounds() {
        let batch = genuine();
        let scratch = tempfile::tempdir().unwrap();
        // Structural over-limit file built exclusively from genuine rows.
        let too_many = hive::concat_batches(&vec![batch.slice(0, 1); 7000]).unwrap();
        let oversized = scratch.path().join("oversized.parquet");
        hive::write_parquet(&oversized, &too_many).unwrap();
        assert!(
            read_bounded(&oversized, PUBLISH_CAP, &mut Sha256::new())
                .unwrap_err()
                .to_string()
                .contains("before decode")
        );
        assert!(timestamp("20261001T0100002Z").is_err());
        assert!(timestamp("20261001T010000100000000Z").is_ok());
        let cfg = config(scratch.path());
        let stamp = "20261001T010000000000000Z";
        publish(&cfg, "20180102", stamp, &batch).unwrap();
        let (selected, _) = revision(scratch.path(), "20180102", stamp, PUBLISH_CAP).unwrap();
        let file = selected.unwrap().1;
        let version = file.parent().unwrap();
        let extra = version.join("unexpected");
        std::fs::write(&extra, "invalid structural entry").unwrap();
        assert!(revision(scratch.path(), "20180102", stamp, PUBLISH_CAP).is_err());
        std::fs::remove_file(extra).unwrap();
        std::fs::rename(&file, version.join("incomplete")).unwrap();
        assert!(revision(scratch.path(), "20180102", stamp, PUBLISH_CAP).is_err());
        std::fs::rename(version.join("incomplete"), &file).unwrap();
        let malformed = version.parent().unwrap().join("observed_at=bad");
        std::fs::create_dir(&malformed).unwrap();
        assert!(revision(scratch.path(), "20180102", stamp, PUBLISH_CAP).is_err());
        std::fs::remove_dir(malformed).unwrap();
        let noncanonical = version
            .parent()
            .unwrap()
            .join("observed_at=20261001T0100002Z");
        std::fs::create_dir(&noncanonical).unwrap();
        std::fs::copy(&file, noncanonical.join("data.parquet")).unwrap();
        assert!(revision(scratch.path(), "20180102", stamp, PUBLISH_CAP).is_err());
        std::fs::remove_file(noncanonical.join("data.parquet")).unwrap();
        std::fs::remove_dir(noncanonical).unwrap();
        assert!(revision(scratch.path(), "20180102", "20261001T0100002Z", PUBLISH_CAP).is_err());
        assert!(publish(&cfg, "20180102", "20261001T0100002Z", &batch).is_err());
        assert!(matches!(
            path_bound(Path::new(&"x".repeat(4097))),
            Err(DataError::ResourceLimit { .. })
        ));
        let partition_root = scratch.path().join("pit").join(TABLE);
        for offset in 0..64 {
            let day = chrono::NaiveDate::from_ymd_opt(2019, 1, 1).unwrap()
                + chrono::Duration::days(offset);
            std::fs::create_dir(
                partition_root.join(format!("trade_date={}", day.format("%Y%m%d"))),
            )
            .unwrap();
        }
        assert!(matches!(
            partitions(scratch.path(), PUBLISH_CAP),
            Err(DataError::ResourceLimit { .. })
        ));
    }

    #[test]
    fn tushare_backup_listing_publication_order() {
        let batch = genuine();
        // Two genuine row subsets exercise publication mechanics, without
        // manufacturing prices, listing dates or any replacement observations.
        let smaller = batch.slice(0, 1);
        let scratch = tempfile::tempdir().unwrap();
        let cfg = config(scratch.path());
        let stamp = "20261001T010000000000000Z";
        publish(&cfg, "20180102", stamp, &batch).unwrap();
        let current = hive::partition_file(&cfg.hive_dir(), TABLE, "trade_date", "20180102");
        let original = std::fs::read(&current).unwrap();
        for earlier in ["20260930T010000000000000Z", stamp] {
            assert!(
                publish(&cfg, "20180102", earlier, &smaller)
                    .unwrap_err()
                    .to_string()
                    .contains("timestamp must increase")
            );
            assert_eq!(std::fs::read(&current).unwrap(), original);
            assert_eq!(
                revision(scratch.path(), "20180102", stamp, PUBLISH_CAP)
                    .unwrap()
                    .1,
                1
            );
        }
        publish(&cfg, "20180102", "20260930T010000000000000Z", &batch).unwrap();
        assert_eq!(
            revision(scratch.path(), "20180102", stamp, PUBLISH_CAP)
                .unwrap()
                .1,
            1
        );
        let (latest, _) = revision(scratch.path(), "20180102", stamp, PUBLISH_CAP).unwrap();
        let file = latest.unwrap().1;
        let version_root = file.parent().unwrap().parent().unwrap();
        for revision_id in 1..=255 {
            let directory =
                version_root.join(format!("observed_at=20261001T010000{revision_id:09}Z"));
            std::fs::create_dir(&directory).unwrap();
            std::fs::copy(&file, directory.join("data.parquet")).unwrap();
        }
        assert!(
            publish(&cfg, "20180102", "20261002T010000000000000Z", &smaller)
                .unwrap_err()
                .to_string()
                .contains("256 revisions")
        );
        assert_eq!(std::fs::read(&current).unwrap(), original);
        let excess = version_root.join("observed_at=20261001T010000000000256Z");
        std::fs::create_dir(&excess).unwrap();
        std::fs::copy(&file, excess.join("data.parquet")).unwrap();
        assert!(matches!(
            revision(
                scratch.path(),
                "20180102",
                "20261002T010000000000000Z",
                PUBLISH_CAP
            ),
            Err(DataError::ResourceLimit { .. })
        ));
    }
}
