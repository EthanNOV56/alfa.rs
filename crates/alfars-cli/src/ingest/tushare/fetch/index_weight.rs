//! `index_weight` cap-halving fetch runner, targeted single-index refresh, and
//! targeted `bak_basic` historical listing snapshot publisher (Depth 3 of `fetch/`).

use super::compact::{compact_shards_to_hive, prune_stale_checkpoints};
use super::pit::{
    bootstrap_full_prerequisite, prepare_prerequisite_observation, read_str_col, trade_dates_static,
};
use super::state::{
    RunOptions, checkpoint_complete, checkpoint_path, clear_checkpoint_empty,
    confirm_checkpoint_empty, finalize_checkpoint_empty, has_checkpoint_confirmation,
    monthly_table_due, pending_marker,
};
use crate::ingest::tushare::client::{TableData, TushareClient, TushareError};
use crate::ingest::tushare::config::TushareConfig;
use crate::ingest::tushare::hive_write::rows_to_batch;
use crate::ingest::tushare::state::{
    self as tstate, WritableFetchState, get_str, log_fail, set_str, write_atomic_0600,
};
use crate::ingest::tushare::table::{TableSpec, prioritized_index_codes};
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_data::storage::sources::tushare::hive::{
    checked_join_component, checked_partition_file, checkpoint_logical_path, delete_file_versioned,
    full_product, latest_pit_observed_at, partition_logical_path, pit_observed_at,
    publish_file_versioned, read_parquet, seed_current_version, validate_date_component,
    validate_path_component,
};
use alfars_data::storage::sources::tushare::source::required_date_text;
use anyhow::{Context, Result, bail};
use arrow::array::{Array, Float64Array, LargeStringArray, StringArray};
use arrow::compute;
use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::RecordBatch;
use chrono::NaiveDate;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const INDEX_WEIGHT_CAP: usize = 7000;
const INDEX_WEIGHT_MAX_DEPTH: usize = 40;

/// Refresh one known index's checkpoint and PIT history. The caller must hold
/// the lake's `FetchLocks`. Whole-table state and Hive are deliberately untouched.
pub fn refresh_index_weight_code(
    cfg: &TushareConfig,
    client: &TushareClient,
    code: &str,
) -> Result<()> {
    validate_path_component("index code", code)?;
    let metadata = full_product(&cfg.hive_dir(), "index_basic")?;
    if !metadata.exists() {
        bail!("local index_basic is missing; fetch index_basic before using --index-code");
    }
    if !read_str_col(&metadata, "ts_code")?
        .iter()
        .any(|v| v == code)
    {
        bail!("index code {code:?} is not present in local index_basic");
    }
    let shard = checkpoint_path(&cfg.save_dir.join("index_weight"), code, "parquet")?;
    let logical = checkpoint_logical_path(code)?;
    let baseline_at = pit_observed_at();
    check_index_weight_observation(cfg, &logical, &baseline_at)?;
    seed_current_version(
        &cfg.pit_dir(),
        "index_weight",
        &logical,
        &shard,
        &baseline_at,
    )?;
    client.set_raw_dir(cfg.raw_dir())?;
    let data = fetch_index_weight(client, code)?;
    let batch = if data.is_empty() {
        None
    } else {
        Some(rows_to_batch(data.fields, data.rows, None)?)
    };
    publish_index_weight_code(cfg, code, batch.as_ref(), &pit_observed_at())?;
    tracing::info!(
        "[index_weight] refreshed {code}: {} rows; checkpoint/PIT only, whole-table state unchanged",
        batch.as_ref().map_or(0, RecordBatch::num_rows)
    );
    Ok(())
}

/// Publish one authentic `bak_basic` listing snapshot. The caller holds `FetchLocks`.
pub fn refresh_backup_listing_date(
    cfg: &TushareConfig,
    client: &TushareClient,
    trade_date: &str,
) -> Result<()> {
    validate_date_component("trade_date", trade_date)?;
    client.set_raw_dir(cfg.raw_dir())?;
    let params = [("trade_date".into(), Value::String(trade_date.into()))]
        .into_iter()
        .collect();
    let data = client.query(
        "bak_basic",
        params,
        Some("trade_date,ts_code,name,list_date"),
    )?;
    let batch = backup_listing_batch(data)?;
    publish_backup_listing(&cfg.save_dir, trade_date, &pit_observed_at(), &batch)?;
    tracing::info!(
        "[bak_basic] published {trade_date}: {} rows",
        batch.num_rows()
    );
    Ok(())
}

fn backup_listing_batch(data: TableData) -> Result<RecordBatch> {
    if data.is_empty() || data.len() >= 7000 {
        bail!("empty or possibly truncated bak_basic response");
    }
    let fields = ["trade_date", "ts_code", "name", "list_date"];
    if data.fields != fields
        || data
            .rows
            .iter()
            .any(|row| row.len() != fields.len() || row.iter().any(|v| !v.is_string()))
    {
        bail!("bak_basic response must retain the four requested text fields without coercion");
    }
    let schema = Arc::new(Schema::new(
        ["trade_date", "ts_code", "name", "list_date"]
            .map(|name| arrow::datatypes::Field::new(name, DataType::Utf8, true))
            .to_vec(),
    ));
    rows_to_batch(data.fields, data.rows, Some(&schema))
}

fn check_index_weight_observation(cfg: &TushareConfig, logical: &Path, at: &str) -> Result<()> {
    if let Some(latest) = latest_pit_observed_at(&cfg.pit_dir(), "index_weight", logical)?
        && at < latest.as_str()
    {
        bail!("index_weight observation {at} precedes latest PIT observation {latest}");
    }
    Ok(())
}

fn validate_index_weight_candidate(code: &str, batch: &RecordBatch) -> Result<()> {
    let mut text = Vec::new();
    for name in ["index_code", "con_code", "trade_date"] {
        let column = batch
            .column_by_name(name)
            .with_context(|| format!("missing {name}"))?;
        if column.null_count() != 0 {
            bail!("index_weight {name} contains null values");
        }
        text.push(compute::cast(column, &DataType::Utf8)?);
    }
    let columns: Vec<_> = text
        .iter()
        .map(|a| {
            a.as_any()
                .downcast_ref::<StringArray>()
                .context("expected Utf8 column after cast")
        })
        .collect::<Result<Vec<_>>>()?;
    let weights = batch.column_by_name("weight").context("missing weight")?;
    let weights = compute::cast(weights, &DataType::Float64)?;
    let weights = weights
        .as_any()
        .downcast_ref::<Float64Array>()
        .context("expected Float64 weight column after cast")?;
    let mut keys = BTreeSet::new();
    for row in 0..batch.num_rows() {
        let member = columns[1].value(row);
        let date = columns[2].value(row);
        if columns[0].value(row) != code || member.is_empty() {
            bail!("index_weight contains invalid index/constituent identity at row {row}");
        }
        validate_date_component("trade_date", date)?;
        if !keys.insert((member, date)) {
            bail!("index_weight has duplicate constituent/date key: {member} {date}");
        }
        if weights.is_null(row) || !weights.value(row).is_finite() || weights.value(row) < 0.0 {
            bail!("index_weight has null, nonfinite or negative weight at row {row}");
        }
    }
    Ok(())
}

fn publish_index_weight_code(
    cfg: &TushareConfig,
    code: &str,
    batch: Option<&RecordBatch>,
    observed_at: &str,
) -> Result<()> {
    let root = cfg.save_dir.join("index_weight");
    let shard = checkpoint_path(&root, code, "parquet")?;
    let empty = checkpoint_path(&root, code, "empty")?;
    let unsupported = checkpoint_path(&root, code, "unsupported")?;
    let logical = checkpoint_logical_path(code)?;
    check_index_weight_observation(cfg, &logical, observed_at)?;
    let batch = batch.filter(|b| b.num_rows() != 0);
    if let Some(batch) = batch {
        validate_index_weight_candidate(code, batch)?;
        publish_file_versioned(
            &shard,
            &cfg.pit_dir(),
            "index_weight",
            &logical,
            observed_at,
            batch,
        )?;
        if empty.exists() {
            std::fs::remove_file(&empty)?;
        }
        clear_checkpoint_empty(&shard)?;
    } else {
        std::fs::create_dir_all(&root)?;
        if !confirm_checkpoint_empty(&shard, &empty)? {
            bail!("empty index-weight checkpoint requires a second successful confirmation");
        }
        delete_file_versioned(
            &shard,
            &cfg.pit_dir(),
            "index_weight",
            &logical,
            observed_at,
        )?;
        finalize_checkpoint_empty(&shard, &empty)?;
    }
    if unsupported.exists() {
        std::fs::remove_file(unsupported)?;
    }
    Ok(())
}

pub(super) fn run_index_weight(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    opts: &RunOptions,
    state: &mut WritableFetchState,
) -> Result<bool> {
    let today = tstate::today_yyyymmdd();
    let entry = state.entry(spec.name);
    let d = checked_join_component(&cfg.save_dir, "table", spec.name)?;
    let has_pending_confirmation = has_checkpoint_confirmation(&d);
    let last_refresh = get_str(entry, "last_full_refresh").unwrap_or_default();
    let refresh_all = opts.force
        || (opts.incremental
            && (monthly_table_due(&last_refresh, &today, spec.name) || has_pending_confirmation));
    if opts.incremental
        && checked_join_component(&cfg.hive_dir(), "table", spec.name)?.exists()
        && !refresh_all
    {
        tracing::info!(
            "[{}] monthly PIT refresh is not due (last_full_refresh={})",
            spec.name,
            last_refresh
        );
        return Ok(true);
    }
    if opts.incremental && refresh_all && !opts.force {
        tracing::info!(
            "[{}] monthly PIT refresh is due (last_full_refresh={}, pending_confirmation={})",
            spec.name,
            last_refresh,
            has_pending_confirmation
        );
    }
    let f = full_product(&cfg.hive_dir(), "index_basic")?;
    if !f.exists() {
        tracing::info!("[bootstrap] index_basic missing -> fetching full index_basic first");
        bootstrap_full_prerequisite(cfg, client, "index_basic", &RunOptions::default(), state)?;
    }
    let source_observed_at =
        prepare_prerequisite_observation(cfg, client, state, &d, "index_basic")?;
    let codes = if f.exists() {
        read_str_col(&f, "ts_code")?
    } else {
        read_str_col(&cfg.save_dir.join("index_basic.parquet"), "ts_code")?
    };
    if codes.is_empty() {
        bail!("index_basic prerequisite contains no index codes")
    }
    for code in &codes {
        validate_path_component("index code", code)?;
    }
    let codes = prioritized_index_codes(&codes);
    std::fs::create_dir_all(&d)?;
    let resume_mode = std::fs::read_dir(&d)
        .map(|rd| {
            rd.flatten().any(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                n.ends_with(".parquet") || n.ends_with(".unsupported")
            })
        })
        .unwrap_or(false);
    let mut failed = 0usize;
    let mut unsupported = 0usize;
    for (i, code) in codes.iter().enumerate() {
        let shard = checkpoint_path(&d, code, "parquet")?;
        let empty = checkpoint_path(&d, code, "empty")?;
        let unmark = checkpoint_path(&d, code, "unsupported")?;
        let pending_confirmation = pending_marker(&shard).exists();
        if (checkpoint_complete(&shard, &empty) || (unmark.exists() && !pending_confirmation))
            && !refresh_all
        {
            continue;
        }
        if resume_mode
            && !refresh_all
            && !pending_confirmation
            && probe_capped(client, cfg, code, &today)?
        {
            let err = anyhow::anyhow!("recent month-end returns CAP (single-day truncated)");
            log_fail(&cfg.fail_log_path(), spec.name, code, &err)?;
            write_atomic_0600(&unmark, b"")?;
            unsupported += 1;
            continue;
        }
        match fetch_index_weight(client, code) {
            Ok(df) => {
                if df.is_empty() {
                    if !confirm_checkpoint_empty(&shard, &empty)? {
                        let err = anyhow::anyhow!(
                            "empty index-weight checkpoint requires a second successful confirmation"
                        );
                        log_fail(&cfg.fail_log_path(), spec.name, code, &err)?;
                        failed += 1;
                        continue;
                    }
                    let observed_at = pit_observed_at();
                    let logical = checkpoint_logical_path(code)?;
                    delete_file_versioned(
                        &shard,
                        &cfg.pit_dir(),
                        spec.name,
                        &logical,
                        &observed_at,
                    )?;
                    finalize_checkpoint_empty(&shard, &empty)?;
                } else {
                    let batch = rows_to_batch(df.fields, df.rows, None)?;
                    let observed_at = pit_observed_at();
                    let logical = checkpoint_logical_path(code)?;
                    if empty.exists() {
                        std::fs::remove_file(&empty)?;
                    }
                    publish_file_versioned(
                        &shard,
                        &cfg.pit_dir(),
                        spec.name,
                        &logical,
                        &observed_at,
                        &batch,
                    )?;
                    clear_checkpoint_empty(&shard)?;
                }
                if unmark.exists() {
                    std::fs::remove_file(&unmark)?;
                }
            }
            Err(e) => {
                if matches!(e.downcast_ref::<TushareError>(), Some(TushareError::Raw(_))) {
                    return Err(e);
                }
                let msg = e.to_string();
                log_fail(&cfg.fail_log_path(), spec.name, code, &e)?;
                if msg.contains("unsupported") {
                    write_atomic_0600(&unmark, b"")?;
                    unsupported += 1;
                } else {
                    failed += 1;
                }
            }
        }
        if (i + 1) % 500 == 0 {
            tracing::info!(
                "[{}] {}/{} (fail={} unsupported={})",
                spec.name,
                i + 1,
                codes.len(),
                failed,
                unsupported
            );
        }
    }
    let mut complete = failed == 0;
    if complete {
        for code in &codes {
            let shard = checkpoint_path(&d, code, "parquet")?;
            let empty = checkpoint_path(&d, code, "empty")?;
            let unsupported = checkpoint_path(&d, code, "unsupported")?;
            if !(checkpoint_complete(&shard, &empty)
                || (unsupported.exists() && !pending_marker(&shard).exists()))
            {
                complete = false;
                break;
            }
        }
    }
    if complete {
        let expected: BTreeSet<String> = codes.iter().cloned().collect();
        complete = prune_stale_checkpoints(
            cfg,
            spec,
            &d,
            &expected,
            &source_observed_at,
            &pit_observed_at(),
        )?;
    }
    if complete {
        compact_shards_to_hive(cfg, spec, state)?;
    } else {
        tracing::info!(
            "[{}] incomplete monthly refresh; hive/PIT publication deferred",
            spec.name
        );
    }
    let e = state.entry(spec.name);
    set_str(e, "kind", "index_weight");
    e.insert("recent_refresh_until".to_string(), Value::Null);
    if complete {
        set_str(e, "last_full_refresh", &today);
    } else {
        e.remove("last_full_refresh");
        tracing::info!(
            "[{}] incomplete checkpoints; last_full_refresh not advanced",
            spec.name
        );
    }
    tracing::info!(
        "[{}] DONE ({} codes, fail={}, unsupported={})",
        spec.name,
        codes.len(),
        failed,
        unsupported
    );
    Ok(complete)
}

fn probe_capped(
    client: &TushareClient,
    cfg: &TushareConfig,
    code: &str,
    today: &str,
) -> Result<bool> {
    let start = (NaiveDate::parse_from_str(today, "%Y%m%d")? - chrono::Duration::days(200))
        .format("%Y%m%d")
        .to_string();
    let days = trade_dates_static(cfg, &start, today)?;
    let mut by_month: BTreeMap<String, String> = BTreeMap::new();
    for d in days {
        by_month.insert(d[..6].to_string(), d);
    }
    let recent: Vec<String> = by_month.into_values().rev().take(3).collect();
    for day in recent {
        let mut params = Map::new();
        params.insert("index_code".to_string(), Value::String(code.to_string()));
        params.insert("start_date".to_string(), Value::String(day.clone()));
        params.insert("end_date".to_string(), Value::String(day.clone()));
        if client.call("index_weight", params, None, None)?.len() == INDEX_WEIGHT_CAP {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) fn fetch_index_weight(client: &TushareClient, code: &str) -> Result<TableData> {
    fn rec(
        client: &TushareClient,
        code: &str,
        a: NaiveDate,
        b: NaiveDate,
        depth: usize,
    ) -> Result<TableData> {
        let mut params = Map::new();
        params.insert("index_code".to_string(), Value::String(code.to_string()));
        params.insert(
            "start_date".to_string(),
            Value::String(a.format("%Y%m%d").to_string()),
        );
        params.insert(
            "end_date".to_string(),
            Value::String(b.format("%Y%m%d").to_string()),
        );
        let df = client.call("index_weight", params, None, None)?;
        if df.len() == INDEX_WEIGHT_CAP {
            if a == b {
                bail!(
                    "unsupported: single-day window {a} still returns {} rows (truncated)",
                    INDEX_WEIGHT_CAP
                );
            }
            if depth >= INDEX_WEIGHT_MAX_DEPTH {
                bail!("unsupported: cap persists at depth {depth} window {a}~{b}");
            }
            let mid = a + (b - a) / 2;
            let left = rec(client, code, a, mid, depth + 1)?;
            let right = rec(client, code, mid + chrono::Duration::days(1), b, depth + 1)?;
            return Ok(TableData::concat(vec![left, right]));
        }
        Ok(df)
    }
    let start = NaiveDate::from_ymd_opt(2004, 1, 1).context("invalid index_weight start date")?;
    let end = chrono::Local::now().date_naive();
    rec(client, code, start, end, 0)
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
fn publish_backup_listing(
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
    use crate::ingest::tushare::hive_write::seed_observed_empty_version;
    use alfars_data::storage::sources::tushare::PitQuery;
    use alfars_data::storage::sources::tushare::hive::write_parquet;
    use arrow::datatypes::Field;

    const CODE: &str = "000300.SH";
    const T1: &str = "20260920T010000000000000Z";
    const T2: &str = "20260920T020000000000000Z";
    const T3: &str = "20260920T030000000000000Z";

    fn real_root() -> PathBuf {
        std::env::var_os("ALFARS_TEST_TUSHARE_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(".data/tushare"))
    }

    fn real_config(root: &Path) -> TushareConfig {
        TushareConfig {
            endpoint: crate::ingest::tushare::config::DEFAULT_ENDPOINT.into(),
            token: None,
            save_dir: root.to_path_buf(),
            config_path: None,
        }
    }

    fn real_weights() -> RecordBatch {
        read_parquet(&real_root().join("index_weight/000300.SH.parquet"))
            .expect("fetch real CSI 300 weights before running this test")
    }

    #[test]
    fn tushare_backup_listing_batch_wire_shape_synthetic() {
        let fields = ["trade_date", "ts_code", "name", "list_date"]
            .map(str::to_owned)
            .to_vec();
        let row = vec![
            Value::String("20180102".into()),
            Value::String("603161.SH".into()),
            Value::String("SYNTH".into()),
            Value::String("0".into()),
        ];
        let valid = TableData {
            fields: fields.clone(),
            rows: vec![row.clone()],
        };
        let batch = backup_listing_batch(valid.clone()).unwrap();
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch.num_columns(), 4);

        let mut numeric = valid.clone();
        numeric.rows[0][3] = Value::from(0_i64);
        assert!(backup_listing_batch(numeric).is_err());

        let mut short = valid.clone();
        short.rows[0].pop();
        assert!(backup_listing_batch(short).is_err());

        let mut dup_header = valid;
        dup_header.fields[3] = dup_header.fields[0].clone();
        assert!(backup_listing_batch(dup_header).is_err());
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

    #[test]
    #[ignore = "requires local real Tushare lake via ALFARS_TEST_TUSHARE_ROOT"]
    fn tushare_targeted_real_publication_isolation_and_clock() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let cfg = real_config(temp.path());
        let real = real_weights();
        let baseline = real.slice(0, 1);
        let candidate = real.slice(0, 2);
        let shard = cfg.save_dir.join("index_weight/000300.SH.parquet");
        let other = cfg.save_dir.join("index_weight/000001.SH.parquet");
        std::fs::create_dir_all(shard.parent().unwrap())?;
        write_parquet(&shard, &baseline)?;
        std::fs::copy(real_root().join("index_weight/000001.SH.parquet"), &other)?;
        std::fs::copy(real_root().join("_fetch_state.json"), cfg.state_path())?;
        let state_before = std::fs::read(cfg.state_path())?;
        let other_before = std::fs::read(&other)?;
        let logical = checkpoint_logical_path(CODE)?;
        seed_current_version(&cfg.pit_dir(), "index_weight", &logical, &shard, T1)?;
        publish_index_weight_code(&cfg, CODE, Some(&candidate), T2)?;
        assert_eq!(read_parquet(&shard)?, candidate);
        let old = PitQuery::checkpoint("index_weight", CODE, T1)?
            .run(&cfg.save_dir)?
            .unwrap();
        assert_eq!(old.batch, baseline);
        publish_index_weight_code(&cfg, CODE, Some(&candidate), T3)?;
        assert_eq!(
            latest_pit_observed_at(&cfg.pit_dir(), "index_weight", &logical)?.as_deref(),
            Some(T2)
        );
        assert!(publish_index_weight_code(&cfg, CODE, Some(&baseline), T1).is_err());
        assert!(publish_index_weight_code(&cfg, CODE, Some(&baseline), T2).is_err());
        assert_eq!(read_parquet(&shard)?, candidate);
        assert_eq!(std::fs::read(cfg.state_path())?, state_before);
        assert_eq!(std::fs::read(&other)?, other_before);
        assert!(!cfg.hive_dir().exists());
        Ok(())
    }

    #[test]
    #[ignore = "requires local real Tushare lake via ALFARS_TEST_TUSHARE_ROOT"]
    fn tushare_targeted_real_invalid_candidates_preserve_checkpoint() -> Result<()> {
        let real = real_weights().slice(0, 2);
        let temp = tempfile::tempdir()?;
        let cfg = real_config(temp.path());
        publish_index_weight_code(&cfg, CODE, Some(&real), T1)?;
        let shard = cfg.save_dir.join("index_weight/000300.SH.parquet");
        let before = std::fs::read(&shard)?;
        let duplicate = compute::concat_batches(&real.schema(), [&real, &real])?;
        let missing = real.project(&[0, 1, 2])?;
        let wrong_index =
            read_parquet(&real_root().join("index_weight/000001.SH.parquet"))?.slice(0, 1);
        for invalid in [&duplicate, &missing, &wrong_index] {
            assert!(publish_index_weight_code(&cfg, CODE, Some(invalid), T2).is_err());
            assert_eq!(std::fs::read(&shard)?, before);
        }
        assert_eq!(
            PitQuery::checkpoint("index_weight", CODE, T3)?
                .run(&cfg.save_dir)?
                .unwrap()
                .observed_at,
            T1
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires local real Tushare lake via ALFARS_TEST_TUSHARE_ROOT"]
    fn tushare_targeted_real_empty_confirmation_and_recovery() -> Result<()> {
        let real = real_weights().slice(0, 2);
        let empty = RecordBatch::new_empty(real.schema());
        let temp = tempfile::tempdir()?;
        let cfg = real_config(temp.path());
        let shard = cfg.save_dir.join("index_weight/000300.SH.parquet");
        publish_index_weight_code(&cfg, CODE, Some(&real), T1)?;
        assert!(publish_index_weight_code(&cfg, CODE, Some(&empty), T2).is_err());
        assert_eq!(read_parquet(&shard)?, real);
        assert!(pending_marker(&shard).exists());
        publish_index_weight_code(&cfg, CODE, Some(&empty), T2)?;
        assert!(!shard.exists());
        assert!(shard.with_extension("empty").exists());
        assert!(
            PitQuery::checkpoint("index_weight", CODE, T2)?
                .run(&cfg.save_dir)?
                .unwrap()
                .is_deleted
        );
        assert_eq!(
            PitQuery::checkpoint("index_weight", CODE, T1)?
                .run(&cfg.save_dir)?
                .unwrap()
                .batch,
            real
        );
        std::fs::write(shard.with_extension("unsupported"), "")?;
        publish_index_weight_code(&cfg, CODE, Some(&real), T3)?;
        assert_eq!(read_parquet(&shard)?, real);
        for ext in ["empty", "empty-pending", "unsupported"] {
            assert!(!shard.with_extension(ext).exists());
        }

        let cold = tempfile::tempdir()?;
        let cfg = real_config(cold.path());
        assert!(publish_index_weight_code(&cfg, CODE, None, T1).is_err());
        publish_index_weight_code(&cfg, CODE, None, T2)?;
        assert!(
            PitQuery::checkpoint("index_weight", CODE, T3)?
                .run(&cfg.save_dir)?
                .is_none()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires local real Tushare lake via ALFARS_TEST_TUSHARE_ROOT"]
    fn tushare_targeted_real_empty_schema_bootstrap() -> Result<()> {
        let source = real_root().join("index_weight/000300.SH.parquet");
        let temp = tempfile::tempdir()?;
        let cfg = real_config(temp.path());
        let logical = checkpoint_logical_path(CODE)?;
        seed_observed_empty_version(&cfg.pit_dir(), "index_weight", &logical, &source, T1)?;
        seed_observed_empty_version(&cfg.pit_dir(), "index_weight", &logical, &source, T2)?;
        let snapshot = PitQuery::checkpoint("index_weight", CODE, T3)?
            .run(&cfg.save_dir)?
            .unwrap();
        assert!(snapshot.is_deleted);
        assert_eq!(snapshot.observed_at, T1);
        assert_eq!(snapshot.batch.schema(), read_parquet(&source)?.schema());
        Ok(())
    }
}
