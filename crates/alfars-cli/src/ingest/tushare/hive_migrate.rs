//! Bootstrap migration (`--migrate-hive`) and mechanical table verification
//! over the Tushare Hive/PIT layout (split from `hive_write.rs` in ADR-022 Stage 2).
//!
//! Dispatches refresh schedules and partition families strictly from
//! `table::TableSpec` metadata (zero drifted hardcoded table-name arrays).

use crate::ingest::tushare::config::TushareConfig;
use crate::ingest::tushare::hive_write::{
    archive_table_change_set, atomic_swap_table, col_min_max_str, count_rows_tree,
    normalize_partition_col, normalize_to_schema, partition_layout_is_canonical, read_schema,
    schema_hash_of, strip_partition_key, unify_shard_schema, walkdir_parquet,
};
use crate::ingest::tushare::state::{
    self as state, FetchState, WritableFetchState, get_u64, set_bool, set_str, set_str_list,
    set_u64,
};
use crate::ingest::tushare::table::{
    FullRefreshSchedule, TableKind, TableSpec, lookup, partition_key,
};
use alfars_data::storage::sources::tushare::hive::{
    EMPTY_PART, bucket_indices, canonical_partition_value, checked_full_product,
    checked_join_component, checkpoint_logical_path, concat_batches, count_rows, full_logical_path,
    pit_observed_at, publish_file_versioned, read_parquet, select_rows, validate_path_component,
    write_parquet,
};
use anyhow::{Context, Result, bail};
use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Phase 0: build `hive/<table>` from shards/flat, update state. Local-only.
pub(crate) fn migrate_table(
    cfg: &TushareConfig,
    name: &str,
    state: &mut WritableFetchState,
) -> Result<()> {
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
    let schedule = spec.refresh_schedule.unwrap_or(FullRefreshSchedule::Weekly);
    set_str(entry, "refresh_schedule", schedule.as_str());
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
    let key = partition_key(spec.name).context("partition key pending (Phase 3), state only")?;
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
            && let Ok(Some((lo, hi))) = col_min_max_str(&batch, "trade_date")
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
    atomic_swap_table(&cfg.save_dir, &staging, &hive_dir, &old_dir)?;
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
    } else if matches!(spec.kind, TableKind::Date | TableKind::Sellside) {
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

/// Mechanical check: hive row count == state `rows_total`.
pub(crate) fn verify_table(cfg: &TushareConfig, name: &str, state: &FetchState) -> Result<u64> {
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
    if spec.kind == TableKind::Full {
        let _ = read_schema(&checked_full_product(&cfg.hive_dir(), name)?)?;
    }
    Ok(n)
}
