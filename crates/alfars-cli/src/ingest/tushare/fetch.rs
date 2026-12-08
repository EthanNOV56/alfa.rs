//! Fetch runners: direct-to-hive date/full/index/sellside, checkpoint
//! shard + compact stock/index_weight, state-only classify, bootstrap
//! migrate, incremental window and sample diagnostics. Behavior ports the
//! reviewed Python prototype (69951d9:scripts/tushare_fetch.py, retired)
//! and design 08 v5.2.

use crate::ingest::tushare::client::{DEFAULT_SLEEP, TableData, TushareClient, TushareError};
use crate::ingest::tushare::config::TushareConfig;
use crate::ingest::tushare::hive_write::{
    FULL_DAILY, FULL_WEEKLY, archive_table_change_set, atomic_swap_table, col_min_max_str,
    count_rows_tree, migrate_table, normalize_partition_col, normalize_to_schema,
    partition_layout_is_canonical, read_schema, rows_to_batch, schema_hash_of,
    seed_observed_empty_version, strip_partition_key, unify_shard_schema, verify_table,
    walkdir_parquet, write_partition,
};
use crate::ingest::tushare::table::{
    AssetTarget, Group, TABLES, TableKind, TableSpec, full_calls, lookup, partition_key,
    prioritized_index_codes, stock_calls,
};
use alfars_data::legacy::research::lake_lock::{
    self as state, FetchState, get_bool, get_str, get_str_list, instances, log_fail, set_bool,
    set_str, set_str_list, set_u64,
};
#[cfg(test)]
use alfars_data::storage::sources::tushare::hive::partition_file;
use alfars_data::storage::sources::tushare::hive::{
    bucket_indices, canonical_partition_value, checked_join_component, checked_partition_dir,
    checked_partition_exists, checked_partition_file, checkpoint_logical_path, concat_batches,
    count_rows, delete_file_versioned, full_logical_path, full_product, latest_pit_observed_at,
    partition_logical_path, pit_observed_at, publish_file_versioned, read_parquet,
    seed_current_version, select_rows, validate_date_component, validate_path_component,
    write_parquet,
};
use anyhow::{Context, Result, bail};
use arrow::array::{Array, Float64Array, StringArray};
use arrow::compute;
use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::RecordBatch;
use chrono::{Datelike, Local, NaiveDate, Weekday};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const INDEX_WEIGHT_CAP: usize = 7000;
pub const INDEX_WEIGHT_MAX_DEPTH: usize = 40;
pub const REPORT_RC_PAGE: usize = 3000;
pub const REPORT_RC_QUOTA: u64 = 100_000;

#[cfg(test)]
#[path = "targeted_tests.rs"]
mod targeted_tests;

#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    pub sample: Option<usize>,
    pub raw_only: bool,
    pub force: bool,
    pub migrate: bool,
    pub incremental: bool,
    pub lookback: usize,
    pub start_date: Option<String>,
}

#[derive(Default)]
struct RawOnlyContext {
    tables: BTreeMap<&'static str, TableData>,
}

/// Resolve target (table | asset | group | all) to table names.
pub fn resolve_names(target: &str) -> Result<Vec<&'static str>> {
    if target == "all" {
        return Ok(TABLES.iter().map(|t| t.name).collect());
    }
    if let Some(asset) = AssetTarget::parse(target) {
        return Ok(asset.tables());
    }
    if let Some(g) = Group::parse(target) {
        return Ok(TABLES
            .iter()
            .filter(|t| t.group == g)
            .map(|t| t.name)
            .collect());
    }
    if let Some(t) = lookup(target) {
        return Ok(vec![t.name]);
    }
    bail!(
        "unknown target {target:?}; table|asset(stock,etf,commodity,option)|group(universe,market,fina,events,tradability,margin,index,sellside,macro,etf,commodity,option)|all"
    )
}

pub fn run_target(
    cfg: &TushareConfig,
    client: &TushareClient,
    target: &str,
    opts: &RunOptions,
    state: &mut FetchState,
) -> Result<()> {
    let names = resolve_names(target)?;
    run_resolved_targets(cfg, client, names, opts, state)
}

fn run_resolved_targets(
    cfg: &TushareConfig,
    client: &TushareClient,
    names: Vec<&'static str>,
    opts: &RunOptions,
    state: &mut FetchState,
) -> Result<()> {
    let tracked = opts.sample.is_none() && !opts.raw_only && !opts.migrate;
    let (preexisting_pending, registered) = if tracked {
        prepare_pending_runs(&names, state, opts)
    } else {
        (BTreeSet::new(), false)
    };
    if tracked {
        // Register the complete target set before the first API call. This
        // preserves force/incremental/lookback for tables that have not yet
        // started when an all/group run is interrupted.
        if registered {
            state.save(&cfg.state_path())?;
        }
    }
    let mut raw_context = RawOnlyContext::default();
    for name in names {
        let mut table_opts = opts.clone();
        if tracked && let Some(pending) = pending_run_options(state.entry(name), opts) {
            if preexisting_pending.contains(name) {
                tracing::warn!("[{name}] resuming durable pending run");
            }
            table_opts = pending;
        }
        run_table_with_context(cfg, client, name, &table_opts, state, &mut raw_context)?;
        // Keep each published table and its state metadata in the same
        // recovery boundary. A later table failure must not orphan earlier
        // hive products from their in-memory state updates.
        if tracked {
            let complete = get_bool(state.entry(name), "last_run_complete") == Some(true);
            if complete {
                state.entry(name).remove("pending_run");
                state.entry(name).remove("last_run_complete");
                set_str(state.entry(name), "last_run", &state::now_iso());
                let markers = refresh_marker_root(cfg, name)?;
                if markers.exists() {
                    std::fs::remove_dir_all(markers)?;
                }
            }
            state.save(&cfg.state_path())?;
        } else if opts.sample.is_none() && !opts.raw_only {
            set_str(state.entry(name), "last_run", &state::now_iso());
            state.save(&cfg.state_path())?;
        }
    }
    Ok(())
}

fn prepare_pending_runs(
    names: &[&'static str],
    state: &mut FetchState,
    opts: &RunOptions,
) -> (BTreeSet<&'static str>, bool) {
    let mut preexisting = BTreeSet::new();
    let mut registered = false;
    for name in names {
        if pending_run_options(state.entry(name), opts).is_some() {
            preexisting.insert(*name);
        } else {
            begin_pending_run(state.entry(name), opts);
            registered = true;
        }
    }
    (preexisting, registered)
}

#[cfg(test)]
fn run_table(
    cfg: &TushareConfig,
    client: &TushareClient,
    name: &str,
    opts: &RunOptions,
    state: &mut FetchState,
) -> Result<()> {
    let mut raw_context = RawOnlyContext::default();
    run_table_with_context(cfg, client, name, opts, state, &mut raw_context)
}

fn run_table_with_context(
    cfg: &TushareConfig,
    client: &TushareClient,
    name: &str,
    opts: &RunOptions,
    state: &mut FetchState,
    raw_context: &mut RawOnlyContext,
) -> Result<()> {
    let spec = lookup(name).with_context(|| format!("unknown table {name}"))?;
    client.set_min_interval(spec.min_interval.unwrap_or(DEFAULT_SLEEP));
    tracing::info!(
        "\n===== {name} (group={}, kind={:?}) =====",
        spec.group.as_str(),
        spec.kind
    );
    if opts.migrate {
        migrate_table(cfg, name, state)?;
        verify_table(cfg, name, state)?;
        ensure_checkpoint_pit_baseline(cfg, spec, state)?;
        return Ok(());
    }
    if opts.raw_only {
        run_raw_only(client, spec, raw_context)?;
        return Ok(());
    }
    if let Some(n) = opts.sample {
        run_sample(cfg, client, spec, n, false)?;
        return Ok(());
    }
    ensure_pit_baseline(cfg, spec, state)?;
    ensure_checkpoint_pit_baseline(cfg, spec, state)?;
    let complete = match spec.kind {
        TableKind::Full => run_full(cfg, client, spec, opts, state),
        TableKind::Date | TableKind::Sellside => {
            if spec.name == "report_rc" {
                run_report_rc(cfg, client, spec, opts, state)
            } else {
                run_date(cfg, client, spec, opts, state)
            }
        }
        TableKind::Index => run_index(cfg, client, spec, opts, state),
        TableKind::Stock => run_stock(cfg, client, spec, opts, state),
        TableKind::IndexWeight => run_index_weight(cfg, client, spec, opts, state),
        TableKind::Classify => run_classify(cfg, client, spec, opts, state),
    }?;
    set_bool(state.entry(name), "last_run_complete", complete);
    Ok(())
}

fn begin_pending_run(entry: &mut Map<String, Value>, opts: &RunOptions) {
    let mut obj = serde_json::json!({
        "run_id": pit_observed_at(),
        "force": opts.force,
        "incremental": opts.incremental,
        "lookback": opts.lookback,
    });
    if let Some(start_date) = &opts.start_date
        && let Some(map) = obj.as_object_mut()
    {
        map.insert("start_date".to_string(), Value::String(start_date.clone()));
    }
    entry.insert("pending_run".to_string(), obj);
    set_bool(entry, "last_run_complete", false);
}

fn pending_run_options(entry: &Map<String, Value>, fallback: &RunOptions) -> Option<RunOptions> {
    let pending = entry.get("pending_run")?.as_object()?;
    Some(RunOptions {
        force: pending
            .get("force")
            .and_then(Value::as_bool)
            .unwrap_or(fallback.force),
        incremental: pending
            .get("incremental")
            .and_then(Value::as_bool)
            .unwrap_or(fallback.incremental),
        lookback: pending
            .get("lookback")
            .and_then(Value::as_u64)
            .map(|value| value as usize)
            .unwrap_or(fallback.lookback),
        start_date: pending
            .get("start_date")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| fallback.start_date.clone()),
        ..fallback.clone()
    })
}

fn refresh_marker_root(cfg: &TushareConfig, table: &str) -> Result<PathBuf> {
    checked_join_component(&cfg.save_dir.join("_refresh"), "table", table)
}

fn pending_run_id(state: &mut FetchState, table: &str) -> Option<String> {
    state
        .entry(table)
        .get("pending_run")
        .and_then(Value::as_object)
        .and_then(|pending| pending.get("run_id"))
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn refresh_unit_marker(
    cfg: &TushareConfig,
    table: &str,
    run_id: &str,
    unit: &str,
) -> Result<PathBuf> {
    validate_path_component("refresh unit", unit)?;
    let root = refresh_marker_root(cfg, table)?;
    let run = checked_join_component(&root, "refresh run", run_id)?;
    checked_join_component(&run, "refresh unit marker", &format!("{unit}.done"))
}

fn checkpoint_path(root: &Path, unit: &str, extension: &str) -> Result<PathBuf> {
    validate_path_component("checkpoint unit", unit)?;
    validate_path_component("checkpoint extension", extension)?;
    checked_join_component(root, "checkpoint file", &format!("{unit}.{extension}"))
}

fn mark_refresh_unit(path: &Path) -> Result<()> {
    let parent = path.parent().context("refresh marker parent missing")?;
    std::fs::create_dir_all(parent)?;
    let temporary = path.with_extension("done.tmp");
    std::fs::write(&temporary, b"complete\n")?;
    std::fs::rename(temporary, path)?;
    Ok(())
}

fn ensure_checkpoint_pit_baseline(
    cfg: &TushareConfig,
    spec: &TableSpec,
    state: &mut FetchState,
) -> Result<()> {
    if !matches!(
        spec.kind,
        TableKind::Index | TableKind::Stock | TableKind::IndexWeight | TableKind::Classify
    ) {
        return Ok(());
    }
    let observed_at = if spec.name == "index_member" {
        // A newly confirmed empty unit cannot inherit a table bootstrap time
        // that predates its confirmation. Existing versions are left intact.
        pit_observed_at()
    } else {
        get_str(state.entry(spec.name), "pit_baseline_at")
            .or_else(|| get_str(state.entry(spec.name), "pit_checkpoint_baseline_at"))
            .unwrap_or_else(pit_observed_at)
    };
    let checkpoint_root = checked_join_component(&cfg.save_dir, "table", spec.name)?;
    let current_files = walkdir_parquet(&checkpoint_root);
    let schema_source = current_files.first().cloned();
    for current in current_files {
        let Some(stem) = current.file_stem().and_then(|name| name.to_str()) else {
            continue;
        };
        let logical = checkpoint_logical_path(stem)?;
        seed_current_version(&cfg.pit_dir(), spec.name, &logical, &current, &observed_at)?;
    }
    // Legacy industry empties are published from their confirmed API response.
    // An older marker without a version is re-fetched below, never backdated.
    if let Some(schema_source) = schema_source.filter(|_| spec.name != "index_member") {
        for entry in std::fs::read_dir(&checkpoint_root)?.flatten() {
            let path = entry.path();
            if path.extension().and_then(|value| value.to_str()) != Some("empty") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|value| value.to_str()) else {
                continue;
            };
            let logical = checkpoint_logical_path(stem)?;
            seed_observed_empty_version(
                &cfg.pit_dir(),
                spec.name,
                &logical,
                &schema_source,
                &observed_at,
            )?;
        }
    }
    let entry = state.entry(spec.name);
    set_bool(entry, "pit_checkpoints_bootstrapped", true);
    set_str(entry, "pit_checkpoint_baseline_at", &observed_at);
    Ok(())
}

fn ensure_pit_baseline(
    cfg: &TushareConfig,
    spec: &TableSpec,
    state: &mut FetchState,
) -> Result<()> {
    let current_root = if spec.kind == TableKind::Classify {
        checked_join_component(&cfg.save_dir, "table", spec.name)?
    } else {
        checked_join_component(&cfg.hive_dir(), "table", spec.name)?
    };
    if !matches!(spec.kind, TableKind::Full | TableKind::Classify) && current_root.exists() {
        let key = partition_key(spec.name).context("partition key required for PIT baseline")?;
        if !partition_layout_is_canonical(&current_root, key)? {
            bail!(
                "[{}] noncanonical Hive partition layout; run the explicit migration before a normal fetch",
                spec.name
            );
        }
    }
    let entry = state.entry(spec.name);
    let pit_table = checked_join_component(&cfg.pit_dir(), "PIT table", spec.name)?;
    if get_bool(entry, "pit_bootstrapped") == Some(true) && pit_table.exists() {
        return Ok(());
    }
    let observed_at = pit_observed_at();
    if current_root.exists() {
        if spec.kind == TableKind::Classify {
            for current in walkdir_parquet(&current_root) {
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
        } else {
            archive_table_change_set(
                &cfg.pit_dir(),
                spec.name,
                &current_root,
                &current_root,
                &observed_at,
            )?;
        }
    }
    let entry = state.entry(spec.name);
    set_bool(entry, "pit_bootstrapped", true);
    set_str(entry, "pit_policy", "immutable_partition_snapshots");
    set_str(entry, "pit_baseline_at", &observed_at);
    Ok(())
}

// ---------------------------------------------------------------------------
// universe helpers
// ---------------------------------------------------------------------------

pub fn universe_codes(
    cfg: &TushareConfig,
    client: &TushareClient,
    state: &mut FetchState,
) -> Result<Vec<String>> {
    let hive_f = full_product(&cfg.hive_dir(), "stock_basic");
    let flat_f = cfg.save_dir.join("stock_basic.parquet");
    let path = if hive_f.exists() {
        hive_f
    } else if flat_f.exists() {
        flat_f
    } else {
        tracing::info!("[bootstrap] stock_basic missing -> fetching full stock_basic first");
        run_target(cfg, client, "stock_basic", &RunOptions::default(), state)?;
        full_product(&cfg.hive_dir(), "stock_basic")
    };
    let codes = read_str_col(&path, "ts_code")?;
    if codes.is_empty() {
        bail!("stock_basic prerequisite contains no stock codes")
    }
    for code in &codes {
        validate_path_component("stock code", code)?;
    }
    Ok(codes)
}

fn universe_codes_static(cfg: &TushareConfig) -> Result<Vec<String>> {
    let hive_f = full_product(&cfg.hive_dir(), "stock_basic");
    let flat_f = cfg.save_dir.join("stock_basic.parquet");
    let path = if hive_f.exists() {
        hive_f
    } else if flat_f.exists() {
        flat_f
    } else {
        bail!("stock_basic prerequisite missing; sample mode never bootstraps or writes data")
    };
    read_str_col(&path, "ts_code")
}

fn full_or_flat_path(cfg: &TushareConfig, name: &str) -> Result<PathBuf> {
    let hive_f = full_product(&cfg.hive_dir(), name);
    let flat_f = checked_join_component(
        &cfg.save_dir,
        "flat product file",
        &format!("{name}.parquet"),
    )?;
    if hive_f.exists() {
        Ok(hive_f)
    } else if flat_f.exists() {
        Ok(flat_f)
    } else {
        bail!("{name} prerequisite missing; sample mode never bootstraps or writes data")
    }
}

pub fn trade_dates(
    cfg: &TushareConfig,
    client: &TushareClient,
    state: &mut FetchState,
    start: &str,
    end: &str,
) -> Result<Vec<String>> {
    ensure_calendar(cfg, client, state)?;
    let dates = trade_dates_static(cfg, start, end)?;
    if dates.is_empty() && trade_dates_static(cfg, "00000000", "99999999")?.is_empty() {
        bail!("trade_cal prerequisite contains no open dates")
    }
    Ok(dates)
}

/// Read-only calendar access (health / probes; never bootstraps).
pub fn trade_dates_static(cfg: &TushareConfig, start: &str, end: &str) -> Result<Vec<String>> {
    let hive_f = full_product(&cfg.hive_dir(), "trade_cal");
    let flat_f = cfg.save_dir.join("trade_cal.parquet");
    let path = if hive_f.exists() { hive_f } else { flat_f };
    let batch = read_parquet(&path)?;
    let open_idx = batch
        .schema()
        .index_of("is_open")
        .context("trade_cal column is_open missing")?;
    let is_open = compute::cast(batch.column(open_idx).as_ref(), &DataType::Int64)
        .context("trade_cal is_open is not integer-compatible")?;
    let is_open = is_open
        .as_any()
        .downcast_ref::<arrow::array::Int64Array>()
        .context("trade_cal is_open cast produced unexpected type")?;
    let dates = read_str_col(&path, "cal_date")?;
    let mut out = Vec::new();
    for (i, d) in dates.iter().enumerate() {
        validate_date_component("trade calendar", d)?;
        let open = !is_open.is_null(i) && is_open.value(i) == 1;
        if open && d.as_str() >= start && d.as_str() <= end {
            out.push(d.clone());
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

fn ensure_calendar(
    cfg: &TushareConfig,
    client: &TushareClient,
    state: &mut FetchState,
) -> Result<()> {
    let hive_f = full_product(&cfg.hive_dir(), "trade_cal");
    if !hive_f.exists() && !cfg.save_dir.join("trade_cal.parquet").exists() {
        tracing::info!("[bootstrap] trade_cal missing -> fetching full trade_cal first");
        run_target(cfg, client, "trade_cal", &RunOptions::default(), state)?;
    }
    Ok(())
}

fn prepare_prerequisite_observation(
    cfg: &TushareConfig,
    client: &TushareClient,
    state: &mut FetchState,
    checkpoint_root: &Path,
    name: &str,
) -> Result<String> {
    if get_str(state.entry(name), "last_observed_at").is_none() {
        run_target(cfg, client, name, &RunOptions::default(), state)?;
    }
    let before = get_str(state.entry(name), "last_observed_at")
        .with_context(|| format!("{name} prerequisite has no durable source observation"))?;
    let needs_independent_observation = std::fs::read_dir(checkpoint_root)
        .map(|entries| {
            entries.flatten().any(|entry| {
                let path = entry.path();
                if path.extension().and_then(|ext| ext.to_str()) != Some("stale-pending") {
                    return false;
                }
                std::fs::read_to_string(path)
                    .map(|value| value.trim().is_empty() || value.trim() == before)
                    .unwrap_or(true)
            })
        })
        .unwrap_or(false);
    if !needs_independent_observation {
        return Ok(before);
    }

    let force = RunOptions {
        force: true,
        ..Default::default()
    };
    // A pre-existing source transaction takes precedence over the requested
    // force. Give it one chance to finish, then start the independent force
    // observation if it completed without advancing the source id.
    for _ in 0..2 {
        run_target(cfg, client, name, &force, state)?;
        if state.entry(name).contains_key("pending_run") {
            bail!("{name} prerequisite refresh remains incomplete")
        }
        let after = get_str(state.entry(name), "last_observed_at")
            .with_context(|| format!("{name} refresh produced no source observation"))?;
        if after != before {
            return Ok(after);
        }
    }
    bail!("{name} prerequisite force refresh did not advance its observation id")
}

fn read_str_col(path: &Path, col: &str) -> Result<Vec<String>> {
    let batch = read_parquet(path)?;
    let idx = batch
        .schema()
        .index_of(col)
        .with_context(|| format!("column {col} missing in {}", path.display()))?;
    let arr = compute::cast(batch.column(idx).as_ref(), &DataType::Utf8)?;
    let arr = arr
        .as_any()
        .downcast_ref::<StringArray>()
        .context("utf8 cast did not produce StringArray")?;
    Ok((0..arr.len())
        .filter(|i| !arr.is_null(*i))
        .map(|i| arr.value(i).to_string())
        .collect())
}

// ---------------------------------------------------------------------------
// full family
// ---------------------------------------------------------------------------

fn run_full(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    opts: &RunOptions,
    state: &mut FetchState,
) -> Result<bool> {
    let today = state::today_yyyymmdd();
    let out = full_product(&cfg.hive_dir(), spec.name);
    let entry = state.entry(spec.name);
    if !full_should_fetch(opts, entry, spec.name, out.exists(), &today) {
        if out.exists() {
            restore_full_metadata(entry, spec, &out, &cfg.pit_dir())?;
        }
        tracing::info!(
            "[{}] product exists, skip (use --force to refetch)",
            spec.name
        );
        return Ok(true);
    }
    let ref_schema = if out.exists() {
        read_schema(&out).ok()
    } else {
        None
    };
    let calls = full_calls(spec, &today);
    let mut frames = Vec::new();
    for (params, fields) in &calls {
        let df = client.call(spec.api_name(), params.clone(), *fields, spec.page)?;
        let pj = serde_json::to_string(params).unwrap_or_default();
        tracing::info!("[{}] {pj}: {} rows", spec.name, df.len());
        frames.push(df);
    }
    let all = TableData::concat(frames);
    let batch = rows_to_batch(all.fields, all.rows, ref_schema.as_ref())?;
    if batch.num_rows() == 0 && !out.exists() {
        let err = anyhow::anyhow!(
            "cold-start full response is empty; refusing to publish an empty baseline"
        );
        log_fail(&cfg.fail_log_path(), spec.name, "full", &err)?;
        tracing::warn!("[{}] {err}; no current/PIT product published", spec.name);
        return Ok(false);
    }
    let replaces_nonempty =
        batch.num_rows() == 0 && out.exists() && read_parquet(&out)?.num_rows() > 0;
    if replaces_nonempty && get_bool(entry, "empty_replacement_pending") != Some(true) {
        set_bool(entry, "empty_replacement_pending", true);
        let err = anyhow::anyhow!(
            "empty replacement for a non-empty full product requires a second successful confirmation"
        );
        log_fail(&cfg.fail_log_path(), spec.name, "full", &err)?;
        tracing::info!("[{}] {err}; current/PIT data left untouched", spec.name);
        return Ok(false);
    }
    entry.remove("empty_replacement_pending");
    // The observation becomes available only after every API response has
    // completed and the replacement batch has been validated.
    let observed_at = pit_observed_at();
    publish_file_versioned(
        &out,
        &cfg.pit_dir(),
        spec.name,
        &full_logical_path(spec.name)?,
        &observed_at,
        &batch,
    )?;
    let rows = batch.num_rows() as u64;
    set_str(entry, "kind", "full");
    set_str(
        entry,
        "refresh_schedule",
        if FULL_DAILY.contains(&spec.name) {
            "daily"
        } else {
            "weekly"
        },
    );
    set_str(entry, "last_refresh", &today);
    set_str(entry, "schema_hash", &schema_hash_of(&batch.schema()));
    set_str(entry, "schema_hash_base", "product_file_schema");
    set_str(entry, "pit_policy", "immutable_partition_snapshots");
    set_str(entry, "last_observed_at", &observed_at);
    set_u64(entry, "rows_total", rows);
    tracing::info!("[{}] DONE -> {} ({} rows)", spec.name, out.display(), rows);
    Ok(true)
}

fn restore_full_metadata(
    entry: &mut Map<String, Value>,
    spec: &TableSpec,
    product: &Path,
    pit: &Path,
) -> Result<()> {
    let schema = read_schema(product)?;
    set_str(entry, "kind", "full");
    set_str(
        entry,
        "refresh_schedule",
        if FULL_DAILY.contains(&spec.name) {
            "daily"
        } else {
            "weekly"
        },
    );
    set_str(entry, "schema_hash", &schema_hash_of(&schema));
    set_str(entry, "schema_hash_base", "product_file_schema");
    set_u64(entry, "rows_total", count_rows(product)?);
    let logical = full_logical_path(spec.name)?;
    if let Some(observed_at) = latest_pit_observed_at(pit, spec.name, &logical)? {
        // A metadata-only recovery must not make an old product appear freshly
        // fetched. Advance last_refresh only when the durable PIT observation
        // is newer than the state we recovered from.
        if get_str(entry, "last_observed_at").as_deref() != Some(observed_at.as_str())
            && let Some(observed_date) = observed_at.get(..8)
        {
            set_str(entry, "last_refresh", observed_date);
        }
        set_str(entry, "last_observed_at", &observed_at);
    }
    Ok(())
}

/// Fetch gate for full tables (reject-2 F3): non-incremental fetches only
/// when the product is MISSING (Python semantics); incremental follows the
/// refresh schedule; --force always fetches.
fn full_should_fetch(
    opts: &RunOptions,
    entry: &Map<String, Value>,
    name: &str,
    out_exists: bool,
    today: &str,
) -> bool {
    if opts.force {
        return true;
    }
    if !out_exists {
        return true;
    }
    if opts.incremental {
        full_due(entry, name, today)
    } else {
        false
    }
}

fn full_due(entry: &Map<String, Value>, name: &str, today: &str) -> bool {
    if !FULL_DAILY.contains(&name) && !FULL_WEEKLY.contains(&name) {
        return true;
    }
    let last = state::norm_yyyymmdd(&get_str(entry, "last_refresh").unwrap_or_default());
    if FULL_DAILY.contains(&name) {
        return last != today;
    }
    // Weekly products refresh on Sunday only. A missing product is handled by
    // `full_should_fetch` before this schedule gate is consulted.
    NaiveDate::parse_from_str(today, "%Y%m%d")
        .map(|date| date.weekday() == Weekday::Sun && last != today)
        .unwrap_or(false)
}

// ---------------------------------------------------------------------------
// date family
// ---------------------------------------------------------------------------

fn run_date(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    opts: &RunOptions,
    state: &mut FetchState,
) -> Result<bool> {
    let today = state::today_yyyymmdd();
    let end: String = spec
        .end
        .map(str::to_string)
        .unwrap_or_else(|| today.clone());
    let key = partition_key(spec.name).context("date table without partition key")?;
    let full_revision_scan = date_full_revision_scan(spec, state.entry(spec.name), opts, &today);
    if full_revision_scan && opts.incremental && !opts.force {
        let reason = if matches!(spec.name, "adj_factor" | "fund_adj") {
            "revision scan runs every incremental run"
        } else {
            "monthly revision scan due"
        };
        tracing::info!(
            "[{}] {reason} (last_full_refresh={})",
            spec.name,
            get_str(state.entry(spec.name), "last_full_refresh").unwrap_or_default()
        );
    }
    let base_start = date_window_start(spec, state.entry(spec.name), opts, &today);
    let pending_before = get_str_list(state.entry(spec.name), "empty_dates");
    let start = include_pending_start(&base_start, &pending_before);
    let mut units = trade_dates(cfg, client, state, &start, &end)?;
    if opts.incremental {
        units.retain(|u| u.as_str() >= start.as_str());
    }
    let entry = state.entry(spec.name);
    refresh_partition_schema_baseline(entry, cfg, spec.name, key);
    // Single source of truth for the table schema within this run: starts at
    // the on-disk baseline and advances in memory after each promotion. Never
    // re-read per unit from disk — path ordering (newest date last) diverges
    // from fetch order and can resurrect a stale sparse schema mid-run.
    // Invariant: always the partition-key-stripped product schema — the shape
    // state hashes and on-disk part files use (review F-1).
    let mut current_schema = partition_reference_schema(cfg, spec.name);
    let mut empty_dates: Vec<String> = get_str_list(entry, "empty_dates");
    let mut trusted: Vec<String> = get_str_list(entry, "trusted_empty_dates");
    let mut fetched = 0usize;
    let previous_merged = get_str(entry, "merged_until").unwrap_or_default();
    let mut max_succeeded = previous_merged.clone();
    let mut failed = false;
    let mut last_observed_at: Option<String> = None;
    for (i, u) in units.iter().enumerate() {
        let skip = !opts.incremental
            && !opts.force
            && !empty_dates.contains(u)
            && (checked_partition_exists(&cfg.hive_dir(), spec.name, key, u)?
                || trusted.contains(u));
        if skip {
            if u.as_str() > max_succeeded.as_str() {
                max_succeeded = u.clone();
            }
            continue;
        }
        let mut params = Map::new();
        params.insert(
            spec.date_param.unwrap_or("trade_date").to_string(),
            Value::String(u.clone()),
        );
        match client.call(spec.name, params, None, spec.page) {
            Ok(df) => {
                if let Some(cap) = spec.cap
                    && df.len() == cap
                {
                    let err = anyhow::anyhow!("row count == server cap {cap}, possible truncation");
                    log_fail(&cfg.fail_log_path(), spec.name, u, &err)?;
                    failed = true;
                    continue;
                }
                let observed_at = pit_observed_at();
                last_observed_at = Some(observed_at.clone());
                if df.is_empty() {
                    let current_exists =
                        checked_partition_exists(&cfg.hive_dir(), spec.name, key, u)?;
                    if !confirm_empty_observation(&mut empty_dates, &mut trusted, u) {
                        failed = true;
                        let err = anyhow::anyhow!(
                            "empty partition observation requires a second successful confirmation"
                        );
                        log_fail(&cfg.fail_log_path(), spec.name, u, &err)?;
                        continue;
                    }
                    if current_exists {
                        remove_partition_if_exists(cfg, spec.name, key, u, &observed_at)?;
                    }
                    if u.as_str() > max_succeeded.as_str() {
                        max_succeeded = u.clone();
                    }
                    continue;
                }
                let batch = rows_to_batch(df.fields, df.rows, current_schema.as_ref())?;
                record_partition_schema(entry, &batch, key, spec.name, current_schema.as_ref())?;
                write_partition(
                    &cfg.hive_dir(),
                    &cfg.pit_dir(),
                    spec.name,
                    key,
                    u,
                    &observed_at,
                    &batch,
                )?;
                current_schema = Some(strip_partition_key(&batch, key)?.schema());
                empty_dates.retain(|d| d != u);
                trusted.retain(|t| t != u);
                fetched += 1;
                if u.as_str() > max_succeeded.as_str() {
                    max_succeeded = u.clone();
                }
                if spec.name == "hk_hold" {
                    set_str(entry, "last_disclosure_date", u);
                }
            }
            Err(e) => {
                if matches!(e, TushareError::Raw(_)) {
                    return Err(e.into());
                }
                log_fail(&cfg.fail_log_path(), spec.name, u, &e)?;
                failed = true;
            }
        }
        if (i + 1) % 200 == 0 {
            tracing::info!(
                "[{}] {}/{} (fetched={})",
                spec.name,
                i + 1,
                units.len(),
                fetched
            );
        }
    }
    let hive_dir = checked_join_component(&cfg.hive_dir(), "table", spec.name)?;
    let rows_total = count_rows_tree(&hive_dir)?;
    if !failed && !max_succeeded.is_empty() {
        set_str(entry, "merged_until", &max_succeeded);
    }
    set_str_list(entry, "empty_dates", &empty_dates);
    set_str_list(entry, "trusted_empty_dates", &trusted);
    set_str(entry, "kind", "date");
    set_str(entry, "start", spec.start.unwrap_or("19700101"));
    set_str(entry, "end_date", spec.end.unwrap_or(""));
    set_bool(entry, "daily_expected", spec.name != "hk_hold");
    set_u64(entry, "lookback_days", opts.lookback as u64);
    set_str(
        entry,
        "revision_scan_strategy",
        if matches!(spec.name, "adj_factor" | "fund_adj") {
            "every_incremental_run_full"
        } else {
            "monthly_full_with_correction_window"
        },
    );
    if !failed && full_revision_scan {
        set_str(entry, "last_full_refresh", &today);
    }
    set_str(entry, "pit_policy", "immutable_partition_snapshots");
    if let Some(observed_at) = last_observed_at {
        set_str(entry, "last_observed_at", &observed_at);
    }
    set_str(entry, "hive_partition_key", key);
    set_u64(entry, "rows_total", rows_total);
    set_u64(
        entry,
        "partitions_total",
        walkdir_parquet(&hive_dir).len() as u64,
    );
    tracing::info!(
        "[{}] loop end: fetched={} merged_until={} empties={} trusted={}",
        spec.name,
        fetched,
        if failed {
            previous_merged
        } else {
            max_succeeded
        },
        empty_dates.len(),
        trusted.len()
    );
    Ok(!failed)
}

fn record_partition_schema(
    entry: &mut Map<String, Value>,
    batch: &arrow::record_batch::RecordBatch,
    key: &str,
    name: &str,
    previous: Option<&arrow::datatypes::SchemaRef>,
) -> Result<()> {
    let product = strip_partition_key(batch, key)?;
    let hash = schema_hash_of(&product.schema());
    if let Some(expected) = get_str(entry, "schema_hash")
        && expected != hash
    {
        let previous = previous.context(format!(
            "[{name}] schema drift: state={expected} fetched={hash}, but no prior partition schema is available"
        ))?;
        let previous_hash = schema_hash_of(previous);
        if previous_hash != expected || !schema_is_safe_promotion(previous, &product.schema()) {
            bail!(
                "[{name}] schema drift: state={expected} fetched={hash}; partition not published"
            );
        }
        tracing::info!("[{name}] resolving sparse partition schema: {expected} -> {hash}");
    }
    set_str(entry, "schema_hash", &hash);
    set_str(entry, "schema_hash_base", "part_file_schema");
    Ok(())
}

fn schema_is_safe_promotion(
    previous: &arrow::datatypes::SchemaRef,
    incoming: &arrow::datatypes::SchemaRef,
) -> bool {
    if previous.fields().len() != incoming.fields().len() {
        return false;
    }
    previous
        .fields()
        .iter()
        .zip(incoming.fields())
        .all(|(old, new)| {
            old.name() == new.name()
                && (old.data_type() == new.data_type()
                    || old.data_type() == &arrow::datatypes::DataType::Null)
        })
}

fn partition_reference_schema(
    cfg: &TushareConfig,
    name: &str,
) -> Option<arrow::datatypes::SchemaRef> {
    let table_root = checked_join_component(&cfg.hive_dir(), "table", name).ok()?;
    walkdir_parquet(&table_root)
        .into_iter()
        .last()
        .and_then(|path| read_schema(&path).ok())
}

fn refresh_partition_schema_baseline(
    entry: &mut Map<String, Value>,
    cfg: &TushareConfig,
    name: &str,
    key: &str,
) {
    let Ok(table_root) = checked_join_component(&cfg.hive_dir(), "table", name) else {
        return;
    };
    let Some(schema) = walkdir_parquet(&table_root)
        .last()
        .and_then(|path| read_schema(path).ok())
    else {
        return;
    };
    let product_schema = Arc::new(Schema::new(
        schema
            .fields()
            .iter()
            .filter(|field| field.name() != key)
            .cloned()
            .collect::<Vec<_>>(),
    ));
    set_str(entry, "schema_hash", &schema_hash_of(&product_schema));
    set_str(entry, "schema_hash_base", "part_file_schema");
}

fn include_pending_start(window_start: &str, pending: &[String]) -> String {
    pending
        .iter()
        .filter(|date| date.len() == 8 && date.chars().all(|ch| ch.is_ascii_digit()))
        .min()
        .filter(|date| date.as_str() < window_start)
        .cloned()
        .unwrap_or_else(|| window_start.to_string())
}

/// Empty data is trusted only after two independent successful responses.
/// The first observation is persisted in `pending`; the second one may
/// remove current data and publish a PIT tombstone.
fn confirm_empty_observation(
    pending: &mut Vec<String>,
    trusted: &mut Vec<String>,
    unit: &str,
) -> bool {
    if trusted.iter().any(|value| value == unit) {
        pending.retain(|value| value != unit);
        return true;
    }
    if pending.iter().any(|value| value == unit) {
        pending.retain(|value| value != unit);
        if !trusted.iter().any(|value| value == unit) {
            trusted.push(unit.to_string());
        }
        trusted.sort();
        trusted.dedup();
        return true;
    }
    pending.push(unit.to_string());
    pending.sort();
    pending.dedup();
    trusted.retain(|value| value != unit);
    false
}

fn clear_empty_observation(pending: &mut Vec<String>, trusted: &mut Vec<String>, unit: &str) {
    pending.retain(|value| value != unit);
    trusted.retain(|value| value != unit);
}

fn pending_marker(path: &Path) -> PathBuf {
    path.with_extension("empty-pending")
}

fn checkpoint_complete(shard: &Path, empty: &Path) -> bool {
    (shard.exists() || empty.exists()) && !pending_marker(shard).exists()
}

fn confirm_checkpoint_empty(shard: &Path, empty: &Path) -> Result<bool> {
    let pending = pending_marker(shard);
    if shard.exists() && empty.exists() {
        bail!(
            "conflicting checkpoint state: both {} and {} exist",
            shard.display(),
            empty.display()
        );
    }
    if empty.exists() {
        clear_checkpoint_empty(shard)?;
        return Ok(true);
    }
    if pending.exists() {
        return Ok(true);
    }
    std::fs::write(pending, "")?;
    Ok(false)
}

fn finalize_checkpoint_empty(shard: &Path, empty: &Path) -> Result<()> {
    if shard.exists() {
        std::fs::remove_file(shard)?;
    }
    std::fs::write(empty, "")?;
    clear_checkpoint_empty(shard)
}

fn clear_checkpoint_empty(shard: &Path) -> Result<()> {
    let pending = pending_marker(shard);
    if pending.exists() {
        std::fs::remove_file(pending)?;
    }
    Ok(())
}

fn remove_partition_if_exists(
    cfg: &TushareConfig,
    name: &str,
    key: &str,
    value: &str,
    observed_at: &str,
) -> Result<()> {
    let dir = checked_partition_dir(&cfg.hive_dir(), name, key, value)?;
    let current = checked_partition_file(&cfg.hive_dir(), name, key, value)?;
    let logical = partition_logical_path(key, value)?;
    delete_file_versioned(&current, &cfg.pit_dir(), name, &logical, observed_at)?;
    if dir.exists() && std::fs::read_dir(&dir)?.next().is_none() {
        std::fs::remove_dir(&dir)
            .with_context(|| format!("cannot remove empty partition {}", dir.display()))?;
    }
    Ok(())
}

fn window_start_from_state(
    entry: &Map<String, Value>,
    fallback: &str,
    opts: &RunOptions,
) -> String {
    if opts.incremental
        && let Some(m) = get_str(entry, "merged_until")
    {
        let ws = window_start_str(&m, opts.lookback);
        if ws.as_str() > fallback {
            return ws;
        }
    }
    fallback.to_string()
}

fn monthly_due(last_refresh: &str, today: &str) -> bool {
    let last = state::norm_yyyymmdd(last_refresh);
    last.len() != 8 || today.len() != 8 || last[..6] != today[..6]
}

fn monthly_revision_day(name: &str) -> u32 {
    name.bytes().fold(0u32, |acc, value| {
        acc.wrapping_mul(31).wrapping_add(u32::from(value))
    }) % 28
        + 1
}

fn monthly_table_due(last_refresh: &str, today: &str, name: &str) -> bool {
    if !monthly_due(last_refresh, today) {
        return false;
    }
    NaiveDate::parse_from_str(today, "%Y%m%d")
        .map(|date| date.day() >= monthly_revision_day(name))
        .unwrap_or(false)
}

fn date_full_revision_scan(
    spec: &TableSpec,
    entry: &Map<String, Value>,
    opts: &RunOptions,
    today: &str,
) -> bool {
    opts.force
        || (opts.incremental
            && (matches!(spec.name, "adj_factor" | "fund_adj")
                || monthly_table_due(
                    &get_str(entry, "last_full_refresh").unwrap_or_default(),
                    today,
                    spec.name,
                )))
}

fn date_window_start(
    spec: &TableSpec,
    entry: &Map<String, Value>,
    opts: &RunOptions,
    today: &str,
) -> String {
    let base = if date_full_revision_scan(spec, entry, opts, today) {
        // Date endpoints can revise old observations. `adj_factor` and
        // `fund_adj` are scanned every run; other date tables receive a
        // monthly full-history scan in addition to their correction window.
        spec.start.unwrap_or("19901219").to_string()
    } else {
        window_start_from_state(entry, spec.start.unwrap_or("19700101"), opts)
    };
    match &opts.start_date {
        Some(override_start) if override_start.as_str() > base.as_str() => override_start.clone(),
        _ => base,
    }
}

pub fn window_start_str(merged_until: &str, lookback: usize) -> String {
    let Some(d) = NaiveDate::parse_from_str(merged_until, "%Y%m%d").ok() else {
        return merged_until.to_string();
    };
    let shifted = if lookback == 0 {
        d + chrono::Duration::days(1)
    } else {
        d - chrono::Duration::days((lookback - 1) as i64)
    };
    shifted.format("%Y%m%d").to_string()
}

// ---------------------------------------------------------------------------
// index family (index_daily/index_dailybasic)
// ---------------------------------------------------------------------------

fn run_index(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    opts: &RunOptions,
    state: &mut FetchState,
) -> Result<bool> {
    let today = state::today_yyyymmdd();
    let last_full_refresh =
        get_str(state.entry(spec.name), "last_full_refresh").unwrap_or_default();
    let refresh_all = opts.force
        || (opts.incremental && monthly_table_due(&last_full_refresh, &today, spec.name));
    if refresh_all && opts.incremental && !opts.force {
        tracing::info!(
            "[{}] monthly full revision scan due (last_full_refresh={})",
            spec.name,
            last_full_refresh
        );
    }
    let mut insts = instances(state.entry(spec.name));
    if insts.is_empty() {
        for c in spec.codes.unwrap_or_default() {
            insts.insert((*c).to_string(), Value::Object(Map::new()));
        }
    }
    let d = checked_join_component(&cfg.save_dir, "table", spec.name)?;
    std::fs::create_dir_all(&d)?;
    let mut fetched = 0usize;
    let mut failed = 0usize;
    for (code, inst) in insts {
        validate_path_component("index code", &code)?;
        let mut inst_map = inst.as_object().cloned().unwrap_or_default();
        let shard = checkpoint_path(&d, &code, "parquet")?;
        let empty = checkpoint_path(&d, &code, "empty")?;
        let checkpoint_exists = shard.exists() || empty.exists();
        if checkpoint_exists && get_str(&inst_map, "merged_until").is_none() && shard.exists() {
            let batch = read_parquet(&shard)?;
            if let Some((lo, hi)) = col_min_max_str(&batch, "trade_date")? {
                set_str(&mut inst_map, "start", &lo);
                set_str(&mut inst_map, "merged_until", &hi);
            }
        }
        let has_pending_empty = !get_str_list(&inst_map, "empty_dates").is_empty();
        if checkpoint_exists && !opts.incremental && !opts.force && !has_pending_empty {
            update_index_instance(state, spec.name, &code, inst_map);
            continue;
        }
        let base_start = get_str(&inst_map, "start").unwrap_or_else(|| "20040102".to_string());
        let base_query_start = if refresh_all {
            base_start.clone()
        } else if opts.incremental && checkpoint_exists {
            window_start_from_state(&inst_map, &base_start, opts)
        } else {
            base_start.clone()
        };
        let mut empty_dates = get_str_list(&inst_map, "empty_dates");
        let mut trusted = get_str_list(&inst_map, "trusted_empty_dates");
        let query_start = include_pending_start(&base_query_start, &empty_dates);
        let expected = trade_dates(cfg, client, state, &query_start, &today)?;
        let mut params = Map::new();
        params.insert("ts_code".to_string(), Value::String(code.clone()));
        params.insert("start_date".to_string(), Value::String(query_start.clone()));
        params.insert("end_date".to_string(), Value::String(today.clone()));
        let df = match client.call(spec.name, params, None, spec.page) {
            Ok(d) => d,
            Err(e) => {
                if matches!(e, TushareError::Raw(_)) {
                    return Err(e.into());
                }
                log_fail(&cfg.fail_log_path(), spec.name, &code, &e)?;
                failed += 1;
                continue;
            }
        };
        let existing = if shard.exists() {
            Some(read_parquet(&shard)?)
        } else {
            None
        };
        let incoming = if df.is_empty() {
            None
        } else {
            Some(rows_to_batch(
                df.fields,
                df.rows,
                existing.as_ref().map(|batch| batch.schema()).as_ref(),
            )?)
        };
        let present = incoming
            .as_ref()
            .map(index_trade_dates)
            .transpose()?
            .unwrap_or_default();
        let existing_dates = existing
            .as_ref()
            .map(index_trade_dates)
            .transpose()?
            .unwrap_or_default();
        let mut preserve_dates = BTreeSet::new();
        let mut needs_confirmation = false;
        for day in &expected {
            if present.contains(day) {
                clear_empty_observation(&mut empty_dates, &mut trusted, day);
            } else if !confirm_empty_observation(&mut empty_dates, &mut trusted, day) {
                needs_confirmation = true;
                if existing_dates.contains(day) {
                    preserve_dates.insert(day.clone());
                }
            }
        }
        if needs_confirmation {
            let err = anyhow::anyhow!(
                "missing index dates require a second successful confirmation; existing rows preserved"
            );
            log_fail(&cfg.fail_log_path(), spec.name, &code, &err)?;
            failed += 1;
            set_str_list(&mut inst_map, "empty_dates", &empty_dates);
            set_str_list(&mut inst_map, "trusted_empty_dates", &trusted);
            update_index_instance(state, spec.name, &code, inst_map);
            // Defer the entire candidate for this index until the missing
            // dates have an independent second successful observation. This
            // also makes a hard interruption safe because current/PIT has not
            // changed yet.
            continue;
        }
        let preserved = existing
            .as_ref()
            .map(|batch| filter_index_dates(batch, &preserve_dates))
            .transpose()?;
        let replacement_batches: Vec<arrow::record_batch::RecordBatch> =
            [incoming.clone(), preserved]
                .into_iter()
                .flatten()
                .filter(|batch| batch.num_rows() > 0)
                .collect();
        let effective_incoming = if replacement_batches.is_empty() {
            None
        } else {
            Some(concat_batches(&replacement_batches)?)
        };
        let merged = replace_index_window(
            existing.as_ref(),
            effective_incoming.as_ref(),
            &query_start,
            &today,
        )?;
        let mut actual_start = base_start.clone();
        let observed_at = pit_observed_at();
        let logical = checkpoint_logical_path(&code)?;
        if let Some(batch) = merged {
            if let Some((lo, _)) = col_min_max_str(&batch, "trade_date")? {
                actual_start = lo;
            }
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
        } else {
            delete_file_versioned(&shard, &cfg.pit_dir(), spec.name, &logical, &observed_at)?;
            finalize_checkpoint_empty(&shard, &empty)?;
        }
        fetched += 1;
        empty_dates.retain(|date| date >= &actual_start);
        trusted.retain(|date| date >= &actual_start);
        set_str(&mut inst_map, "start", &actual_start);
        if let Some(last) = expected.last() {
            set_str(&mut inst_map, "merged_until", last);
        }
        set_str_list(&mut inst_map, "empty_dates", &empty_dates);
        set_str_list(&mut inst_map, "trusted_empty_dates", &trusted);
        update_index_instance(state, spec.name, &code, inst_map);
    }
    if failed == 0 {
        compact_shards_to_hive(cfg, spec, state)?;
    } else {
        tracing::info!(
            "[{}] {} incomplete index observations; hive/PIT publication deferred",
            spec.name,
            failed
        );
    }
    let entry = state.entry(spec.name);
    set_str(entry, "kind", "index_date");
    set_str(entry, "hive_partition_key", "trade_date");
    set_str(
        entry,
        "revision_scan_strategy",
        "monthly_full_with_correction_window",
    );
    if refresh_all && failed == 0 {
        set_str(entry, "last_full_refresh", &today);
    }
    tracing::info!("[{}] DONE (fetched={})", spec.name, fetched);
    Ok(failed == 0)
}

fn update_index_instance(
    state: &mut FetchState,
    table: &str,
    code: &str,
    instance: Map<String, Value>,
) {
    let slot = state
        .entry(table)
        .entry("instances".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    if !slot.is_object() {
        *slot = Value::Object(Map::new());
    }
    if let Some(map) = slot.as_object_mut() {
        map.insert(code.to_string(), Value::Object(instance));
    }
}

fn index_trade_dates(batch: &arrow::record_batch::RecordBatch) -> Result<Vec<String>> {
    let idx = batch
        .schema()
        .index_of("trade_date")
        .context("index response missing trade_date")?;
    let values = compute::cast(batch.column(idx).as_ref(), &DataType::Utf8)?;
    let values = values
        .as_any()
        .downcast_ref::<StringArray>()
        .context("trade_date cast produced unexpected type")?;
    let mut dates: Vec<String> = (0..values.len())
        .filter(|i| !values.is_null(*i))
        .map(|i| values.value(i).to_string())
        .collect();
    dates.sort();
    dates.dedup();
    Ok(dates)
}

fn filter_index_dates(
    batch: &arrow::record_batch::RecordBatch,
    keep: &BTreeSet<String>,
) -> Result<arrow::record_batch::RecordBatch> {
    let idx = batch.schema().index_of("trade_date")?;
    let dates = compute::cast(batch.column(idx).as_ref(), &DataType::Utf8)?;
    let dates = dates
        .as_any()
        .downcast_ref::<StringArray>()
        .context("trade_date cast produced unexpected type")?;
    let mask = arrow::array::BooleanArray::from(
        (0..dates.len())
            .map(|i| !dates.is_null(i) && keep.contains(dates.value(i)))
            .collect::<Vec<_>>(),
    );
    compute::filter_record_batch(batch, &mask).context("filter preserved index dates failed")
}

fn replace_index_window(
    existing: Option<&arrow::record_batch::RecordBatch>,
    incoming: Option<&arrow::record_batch::RecordBatch>,
    start: &str,
    end: &str,
) -> Result<Option<arrow::record_batch::RecordBatch>> {
    let outside = existing
        .map(|batch| {
            let idx = batch.schema().index_of("trade_date")?;
            let dates = compute::cast(batch.column(idx).as_ref(), &DataType::Utf8)?;
            let dates = dates
                .as_any()
                .downcast_ref::<StringArray>()
                .context("existing index trade_date cast produced unexpected type")?;
            let mask = arrow::array::BooleanArray::from(
                (0..dates.len())
                    .map(|i| !dates.is_null(i) && (dates.value(i) < start || dates.value(i) > end))
                    .collect::<Vec<_>>(),
            );
            compute::filter_record_batch(batch, &mask).context("filter index window failed")
        })
        .transpose()?;
    let batches: Vec<arrow::record_batch::RecordBatch> = [outside, incoming.cloned()]
        .into_iter()
        .flatten()
        .filter(|batch| batch.num_rows() > 0)
        .collect();
    if batches.is_empty() {
        return Ok(None);
    }
    Ok(Some(concat_batches(&batches)?))
}

// ---------------------------------------------------------------------------
// stock family (checkpoint shards -> compact to hive)
// ---------------------------------------------------------------------------

fn has_checkpoint_confirmation(root: &Path) -> bool {
    std::fs::read_dir(root)
        .map(|entries| {
            entries.flatten().any(|entry| {
                matches!(
                    entry.path().extension().and_then(|ext| ext.to_str()),
                    Some("empty-pending" | "stale-pending")
                )
            })
        })
        .unwrap_or(false)
}

/// Concatenate the per-report-type responses of one stock into a single
/// product. Fields are unioned in first-seen order so an empty or differently
/// shaped response cannot drop a column from the others; missing cells become
/// null. Rows are appended in call order and duplicates are preserved exactly
/// as returned (never deduplicated across report types).
fn merge_stock_pages(pages: Vec<TableData>) -> TableData {
    let mut fields: Vec<String> = Vec::new();
    for page in &pages {
        for name in &page.fields {
            if !fields.iter().any(|field| field == name) {
                fields.push(name.clone());
            }
        }
    }
    let width = fields.len();
    let mut rows = Vec::new();
    for page in pages {
        let positions: Vec<Option<usize>> = page
            .fields
            .iter()
            .map(|name| fields.iter().position(|field| field == name))
            .collect();
        for row in page.rows {
            let mut aligned = vec![Value::Null; width];
            for (src, dst) in positions.iter().enumerate() {
                if let (Some(dst), Some(value)) = (*dst, row.get(src)) {
                    aligned[dst] = value.clone();
                }
            }
            rows.push(aligned);
        }
    }
    TableData { fields, rows }
}

/// CR-201 follow-up: Tushare pads some date values (`"20250512 "`), which the
/// partition validator rejects. Trim date-like string columns once, at ingest,
/// for every stock-family product; non-date text is left untouched.
fn trim_date_like_fields(page: &mut TableData) {
    let date_columns: Vec<usize> = page
        .fields
        .iter()
        .enumerate()
        .filter(|(_, name)| name.ends_with("date"))
        .map(|(index, _)| index)
        .collect();
    for row in &mut page.rows {
        for index in &date_columns {
            if let Some(Value::String(text)) = row.get_mut(*index) {
                let trimmed = text.trim();
                if trimmed.len() != text.len() {
                    *text = trimmed.to_string();
                }
            }
        }
    }
}

fn run_stock(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    opts: &RunOptions,
    state: &mut FetchState,
) -> Result<bool> {
    let entry = state.entry(spec.name);
    let today = state::today_yyyymmdd();
    let hive_dir = checked_join_component(&cfg.hive_dir(), "table", spec.name)?;
    let d = checked_join_component(&cfg.save_dir, "table", spec.name)?;
    let has_pending_confirmation = has_checkpoint_confirmation(&d);
    let last_refresh = get_str(entry, "last_full_refresh").unwrap_or_default();
    let refresh_all = opts.force
        || (opts.incremental
            && (monthly_table_due(&last_refresh, &today, spec.name) || has_pending_confirmation));
    if opts.incremental && hive_dir.exists() && !refresh_all {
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
    std::fs::create_dir_all(&d)?;
    let source_observed_at =
        prepare_prerequisite_observation(cfg, client, state, &d, "stock_basic")?;
    let units = universe_codes(cfg, client, state)?;
    let mut done = 0usize;
    let mut failed = 0usize;
    for (i, u) in units.iter().enumerate() {
        let shard = checkpoint_path(&d, u, "parquet")?;
        let empty = checkpoint_path(&d, u, "empty")?;
        if checkpoint_complete(&shard, &empty) && !refresh_all {
            done += 1;
            continue;
        }
        // CR-201 §3.1/§3.5: income/balancesheet/cashflow take five
        // report_type calls (1..=5); every other stock table keeps one
        // ts_code call. All five are attempted even when one is empty or
        // fails, so a partial response can never silently truncate the
        // per-stock product.
        let mut pages = Vec::new();
        let mut failure: Option<anyhow::Error> = None;
        for params in stock_calls(spec.name, u) {
            match client.call(spec.name, params, None, spec.page) {
                Ok(df) => {
                    if let Some(cap) = spec.cap
                        && df.len() == cap
                    {
                        failure = Some(anyhow::anyhow!(
                            "row count == server cap {cap}, possible truncation"
                        ));
                        continue;
                    }
                    pages.push(df);
                }
                Err(e) => {
                    if matches!(e, TushareError::Raw(_)) {
                        return Err(e.into());
                    }
                    failure.get_or_insert(e.into());
                }
            }
        }
        if let Some(err) = failure {
            log_fail(&cfg.fail_log_path(), spec.name, u, &err)?;
            failed += 1;
            continue;
        }
        let mut df = merge_stock_pages(pages);
        trim_date_like_fields(&mut df);
        if df.is_empty() {
            if !confirm_checkpoint_empty(&shard, &empty)? {
                let err = anyhow::anyhow!(
                    "empty stock checkpoint requires a second successful confirmation"
                );
                log_fail(&cfg.fail_log_path(), spec.name, u, &err)?;
                failed += 1;
                continue;
            }
            let observed_at = pit_observed_at();
            let logical = checkpoint_logical_path(u)?;
            delete_file_versioned(&shard, &cfg.pit_dir(), spec.name, &logical, &observed_at)?;
            finalize_checkpoint_empty(&shard, &empty)?;
        } else {
            let batch = rows_to_batch(df.fields, df.rows, None)?;
            let observed_at = pit_observed_at();
            let logical = checkpoint_logical_path(u)?;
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
        done += 1;
        if (i + 1) % 200 == 0 {
            tracing::info!(
                "[{}] {}/{} (done={} fail={})",
                spec.name,
                i + 1,
                units.len(),
                done,
                failed
            );
        }
    }
    tracing::info!("[{}] loop end: done={} fail={}", spec.name, done, failed);
    let mut complete = failed == 0;
    if complete {
        for unit in &units {
            let shard = checkpoint_path(&d, unit, "parquet")?;
            let empty = checkpoint_path(&d, unit, "empty")?;
            if !checkpoint_complete(&shard, &empty) {
                complete = false;
                break;
            }
        }
    }
    if complete {
        let expected: BTreeSet<String> = units.iter().cloned().collect();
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
    let entry = state.entry(spec.name);
    set_str(entry, "kind", "stock");
    set_str(entry, "refresh_strategy", "monthly_full");
    if complete {
        set_str(entry, "last_full_refresh", &today);
    } else {
        entry.remove("last_full_refresh");
        tracing::info!(
            "[{}] incomplete checkpoints; last_full_refresh not advanced",
            spec.name
        );
    }
    Ok(complete)
}

fn prune_stale_checkpoints(
    cfg: &TushareConfig,
    spec: &TableSpec,
    root: &Path,
    expected: &BTreeSet<String>,
    source_observed_at: &str,
    observed_at: &str,
) -> Result<bool> {
    if source_observed_at.is_empty() {
        bail!(
            "[{}] stale prune requires a source observation id",
            spec.name
        )
    }
    for unit in expected {
        let pending = checkpoint_path(root, unit, "stale-pending")?;
        if pending.exists() {
            std::fs::remove_file(pending)?;
        }
    }
    let Ok(entries) = std::fs::read_dir(root) else {
        return Ok(true);
    };
    let mut checkpoints: BTreeMap<String, PathBuf> = BTreeMap::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !matches!(
            path.extension().and_then(|ext| ext.to_str()),
            Some("parquet" | "empty" | "unsupported")
        ) {
            continue;
        }
        let Some(unit) = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .map(str::to_string)
        else {
            continue;
        };
        validate_path_component("checkpoint unit", &unit)?;
        if let Some(other) = checkpoints.insert(unit.clone(), path.clone()) {
            bail!(
                "[{}] conflicting classification checkpoints for {unit}: {} and {}",
                spec.name,
                other.display(),
                path.display()
            );
        }
    }
    let mut fully_confirmed = true;
    for (unit, path) in checkpoints {
        if expected.contains(&unit) {
            continue;
        }
        let pending = checkpoint_path(root, &unit, "stale-pending")?;
        let independently_confirmed = if pending.exists() {
            let previous = std::fs::read_to_string(&pending)?.trim().to_string();
            !previous.is_empty() && previous != source_observed_at
        } else {
            false
        };
        if !independently_confirmed {
            std::fs::write(&pending, format!("{source_observed_at}\n"))?;
            fully_confirmed = false;
            continue;
        }
        match path.extension().and_then(|ext| ext.to_str()) {
            Some("parquet") => {
                let logical = checkpoint_logical_path(&unit)?;
                delete_file_versioned(&path, &cfg.pit_dir(), spec.name, &logical, observed_at)?;
                std::fs::remove_file(pending)?;
            }
            Some("empty") => {
                std::fs::remove_file(&path)?;
                std::fs::remove_file(pending)?;
            }
            Some("unsupported") => {
                std::fs::remove_file(&path)?;
                std::fs::remove_file(pending)?;
            }
            _ => {}
        }
    }
    Ok(fully_confirmed)
}

/// Rebuild hive partitions from checkpoint shards (reject-2 F4: PURE
/// function of shards — never merges with the existing hive, so a rerun is
/// idempotent, matching Python `merge()`). Staging + fail-closed row-count
/// check + atomic swap. Shards stay as the per-unit checkpoint (Phase 2
/// monthly refresh will refine this contract).
pub fn compact_shards_to_hive(
    cfg: &TushareConfig,
    spec: &TableSpec,
    state: &mut FetchState,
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
        tracing::info!("[{}] compact: no shards, skip", spec.name);
        return Ok(());
    }
    shards.sort();
    let key = partition_key(spec.name).context("no partition key for compaction")?;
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
    let staging =
        checked_join_component(&cfg.save_dir.join("_staging/compact"), "table", spec.name)?;
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    let hive_root = cfg.hive_dir();
    std::fs::create_dir_all(&hive_root)?;
    let hive_dir = checked_join_component(&hive_root, "table", spec.name)?;
    let mut total_rows = 0u64;
    for (shard_index, shard) in shards.iter().enumerate() {
        let shard_name = shard
            .file_name()
            .and_then(|name| name.to_str())
            .context("checkpoint file name must be UTF-8")?;
        validate_path_component("checkpoint file", shard_name)?;
        let batch = read_parquet(shard)?;
        let batch = normalize_to_schema(&batch, &unified)?;
        let batch = normalize_partition_col(&batch, key)?;
        total_rows += batch.num_rows() as u64;
        for (value, idxs) in bucket_indices(&batch, key)? {
            let part = strip_partition_key(&select_rows(&batch, &idxs)?, key)?;
            let directory =
                checked_join_component(&staging, "partition directory", &format!("{key}={value}"))?;
            write_parquet(
                &checked_join_component(
                    &directory,
                    "staging partition file",
                    &format!(".__source-{shard_index}.parquet"),
                )?,
                &part,
            )?;
        }
    }
    // Compact per partition: {value}.parquet (one file per partition).
    let mut partitions = 0u64;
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
        let batches: Vec<arrow::record_batch::RecordBatch> = files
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
    }
    // Fail-closed row-count check before touching the old hive.
    let stage_rows = count_rows_tree(&staging)?;
    if stage_rows != total_rows {
        bail!(
            "[{}] compact verify mismatch: staging={} source={}; old hive untouched, state NOT written",
            spec.name,
            stage_rows,
            total_rows
        );
    }
    let observed_at = pit_observed_at();
    let changed_versions =
        archive_table_change_set(&cfg.pit_dir(), spec.name, &hive_dir, &staging, &observed_at)?;
    // Atomic swap; recovery artifacts stay outside the hive tree.
    let old_dir = checked_join_component(
        &cfg.save_dir.join("_staging/compact"),
        "compaction backup",
        &format!(".old-{}", spec.name),
    )?;
    atomic_swap_table(&staging, &hive_dir, &old_dir)?;
    let entry = state.entry(spec.name);
    set_u64(entry, "rows_total", total_rows);
    set_u64(entry, "partitions_total", partitions);
    set_str(entry, "schema_hash", &schema_hash_of(&file_schema));
    set_str(entry, "schema_hash_base", "part_file_schema");
    set_str(entry, "hive_partition_key", key);
    set_str(entry, "pit_policy", "immutable_partition_snapshots");
    set_str(entry, "last_observed_at", &observed_at);
    tracing::info!(
        "[{}] COMPACTED -> hive ({} rows, {} partitions, {} PIT changes)",
        spec.name,
        total_rows,
        partitions,
        changed_versions
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// index_weight
// ---------------------------------------------------------------------------

/// Refresh one known index's checkpoint and PIT history. The caller must hold
/// the lake's FetchLock. Whole-table state and Hive are deliberately untouched.
pub fn refresh_index_weight_code(
    cfg: &TushareConfig,
    client: &TushareClient,
    code: &str,
) -> Result<()> {
    validate_path_component("index code", code)?;
    let metadata = full_product(&cfg.hive_dir(), "index_basic");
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
    // A changed response must not share its observation with a legacy baseline.
    let baseline_at = pit_observed_at();
    check_index_weight_observation(cfg, &logical, &baseline_at)?;
    seed_current_version(
        &cfg.pit_dir(),
        "index_weight",
        &logical,
        &shard,
        &baseline_at,
    )?;
    client.set_raw_dir(cfg.raw_dir());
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

/// Publish one authentic listing snapshot. The caller holds the lake FetchLock.
pub fn refresh_backup_listing_date(
    cfg: &TushareConfig,
    client: &TushareClient,
    trade_date: &str,
) -> Result<()> {
    validate_date_component("trade_date", trade_date)?;
    client.set_raw_dir(cfg.raw_dir());
    let params = [("trade_date".into(), Value::String(trade_date.into()))]
        .into_iter()
        .collect();
    let data = client.query(
        "bak_basic",
        params,
        Some("trade_date,ts_code,name,list_date"),
    )?;
    let batch = backup_listing_batch(data)?;
    alfars_data::legacy::research::publish_backup_listing(
        &cfg.save_dir,
        trade_date,
        &pit_observed_at(),
        &batch,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    tracing::info!(
        "[bak_basic] published {trade_date}: {} rows",
        batch.num_rows()
    );
    Ok(())
}

pub fn backup_listing_batch(data: TableData) -> Result<RecordBatch> {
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
    // Preserve date text, including the exact unknown-date sentinel. Generic
    // numeric inference would collapse strings such as "0" and "00000000".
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

fn run_index_weight(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    opts: &RunOptions,
    state: &mut FetchState,
) -> Result<bool> {
    let today = state::today_yyyymmdd();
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
    let f = full_product(&cfg.hive_dir(), "index_basic");
    if !f.exists() {
        tracing::info!("[bootstrap] index_basic missing -> fetching full index_basic first");
        run_target(cfg, client, "index_basic", &RunOptions::default(), state)?;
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
    // Research-relevant indices first (named-universe bases + broad
    // benchmarks), then the rest in `index_basic` order. Ordering only:
    // the loop below still skips a completed checkpoint, so a resumed run
    // pays only for what is missing.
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
            std::fs::write(&unmark, "")?;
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
                    std::fs::write(&unmark, "")?;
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

fn fetch_index_weight(client: &TushareClient, code: &str) -> Result<TableData> {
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
// Industry membership: taxonomy-owned checkpoint units.
// ---------------------------------------------------------------------------

fn classification_source(spec: &TableSpec) -> &'static str {
    if spec.name == "index_member" {
        "index_classify_sw2014"
    } else {
        "index_classify"
    }
}

fn classification_rows(spec: &TableSpec, batch: &RecordBatch) -> Result<Vec<(String, String)>> {
    let text = |column: &str, row: usize| -> Result<String> {
        let array = batch
            .column_by_name(column)
            .with_context(|| format!("classification lacks {column}"))?;
        if array.is_null(row) {
            bail!("classification row {row} has null {column}")
        }
        Ok(arrow::util::display::array_value_to_string(
            array.as_ref(),
            row,
        )?)
    };
    let legacy = spec.name == "index_member";
    let mut rows = Vec::new();
    for row in 0..batch.num_rows() {
        let level = text("level", row)?.to_lowercase();
        let code = text("index_code", row)?;
        validate_path_component("classification level", &level)?;
        validate_path_component("classification code", &code)?;
        if legacy {
            if text("src", row)? != "SW2014"
                || !matches!(level.as_str(), "l1" | "l2" | "l3")
                || !code
                    .strip_suffix(".SI")
                    .is_some_and(|v| v.len() == 6 && v.bytes().all(|b| b.is_ascii_digit()))
            {
                bail!("invalid SW2014 taxonomy row {row}")
            }
            if level != "l2" {
                continue;
            }
        }
        rows.push((level, code));
    }
    if rows.is_empty() {
        bail!(
            "{} prerequisite has no classification units",
            classification_source(spec)
        )
    }
    if legacy {
        let mut codes = rows.into_iter().map(|(_, code)| code).collect();
        alfars_data::legacy::research::extend_legacy_industry_codes(&mut codes);
        rows = codes.into_iter().map(|code| ("l2".into(), code)).collect();
    }
    Ok(rows)
}

fn missing_retired_classifications(cfg: &TushareConfig, root: &Path) -> Result<bool> {
    for code in alfars_data::legacy::research::LEGACY_RETIRED_L2_CODES {
        for flag in ["N", "Y"] {
            let unit = format!("l2_{code}_{flag}");
            if !checkpoint_complete(
                &checkpoint_path(root, &unit, "parquet")?,
                &checkpoint_path(root, &unit, "empty")?,
            ) || latest_pit_observed_at(
                &cfg.pit_dir(),
                "index_member",
                &checkpoint_logical_path(&unit)?,
            )?
            .is_none()
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn fetch_classification(
    client: &TushareClient,
    spec: &TableSpec,
    level: &str,
    code: &str,
    is_new: &str,
) -> Result<TableData, TushareError> {
    let mut params = Map::new();
    let key = if spec.name == "index_member" {
        "index_code".to_string()
    } else {
        format!("{level}_code")
    };
    params.insert(key, Value::String(code.to_string()));
    params.insert("is_new".to_string(), Value::String(is_new.to_string()));
    let fields = (spec.name == "index_member")
        .then_some("index_code,index_name,con_code,con_name,in_date,out_date,is_new");
    client.call(spec.api_name(), params, fields, spec.page)
}

fn run_classify(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    opts: &RunOptions,
    state: &mut FetchState,
) -> Result<bool> {
    let today = state::today_yyyymmdd();
    let entry = state.entry(spec.name);
    let last_refresh = get_str(entry, "last_full_refresh").unwrap_or_default();
    let checkpoint_root = checked_join_component(&cfg.save_dir, "table", spec.name)?;
    let has_checkpoints = std::fs::read_dir(&checkpoint_root)
        .map(|entries| {
            entries.flatten().any(|entry| {
                matches!(
                    entry.path().extension().and_then(|ext| ext.to_str()),
                    Some("parquet" | "empty")
                )
            })
        })
        .unwrap_or(false);
    let mut has_pending_confirmation = has_checkpoint_confirmation(&checkpoint_root);
    if spec.name == "index_member" && checkpoint_root.exists() {
        for entry in std::fs::read_dir(&checkpoint_root)? {
            let path = entry?.path();
            if path.extension().and_then(|value| value.to_str()) == Some("empty") {
                let unit = path
                    .file_stem()
                    .and_then(|v| v.to_str())
                    .context("invalid empty checkpoint")?;
                if latest_pit_observed_at(
                    &cfg.pit_dir(),
                    spec.name,
                    &checkpoint_logical_path(unit)?,
                )?
                .is_none()
                {
                    has_pending_confirmation = true;
                }
            }
        }
    }
    let refresh_all = opts.force
        || (opts.incremental
            && (monthly_table_due(&last_refresh, &today, spec.name)
                || !has_checkpoints
                || has_pending_confirmation));
    // CR-165: a current monthly refresh predates the code-set extension. Fill
    // missing supplemental units without needlessly refreshing completed units.
    let missing_retired =
        spec.name == "index_member" && missing_retired_classifications(cfg, &checkpoint_root)?;
    if opts.incremental && !refresh_all && !missing_retired {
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
    let prerequisite = classification_source(spec);
    let f = full_product(&cfg.hive_dir(), prerequisite);
    if !f.exists() {
        tracing::info!("[bootstrap] {prerequisite} missing -> fetching full prerequisite first");
        run_target(cfg, client, prerequisite, &RunOptions::default(), state)?;
    }
    let source_observed_at =
        prepare_prerequisite_observation(cfg, client, state, &checkpoint_root, prerequisite)?;
    let path = if f.exists() {
        f
    } else {
        cfg.save_dir.join(format!("{prerequisite}.parquet"))
    };
    let rows = classification_rows(spec, &read_parquet(&path)?)?;
    let d = checked_join_component(&cfg.save_dir, "table", spec.name)?;
    std::fs::create_dir_all(&d)?;
    let mut done = 0usize;
    let mut failed = 0usize;
    let mut last_observed_at: Option<String> = None;
    for (level_code, code) in &rows {
        for is_new in ["Y", "N"] {
            let unit = format!("{level_code}_{code}_{is_new}");
            let shard = checkpoint_path(&d, &unit, "parquet")?;
            let empty = checkpoint_path(&d, &unit, "empty")?;
            if checkpoint_complete(&shard, &empty)
                && !refresh_all
                && (!matches!(spec.name, "index_member" | "index_member_all")
                    || latest_pit_observed_at(
                        &cfg.pit_dir(),
                        spec.name,
                        &checkpoint_logical_path(&unit)?,
                    )?
                    .is_some())
            {
                continue;
            }
            match fetch_classification(client, spec, level_code, code, is_new) {
                Ok(df) => {
                    let logical = checkpoint_logical_path(&unit)?;
                    if df.is_empty() {
                        if !confirm_checkpoint_empty(&shard, &empty)? {
                            let err = anyhow::anyhow!(
                                "empty classification checkpoint requires a second successful confirmation"
                            );
                            log_fail(&cfg.fail_log_path(), spec.name, &unit, &err)?;
                            failed += 1;
                            continue;
                        }
                        let observed_at = pit_observed_at();
                        let publish_cold_empty = spec.name == "index_member"
                            || (spec.name == "index_member_all"
                                && latest_pit_observed_at(&cfg.pit_dir(), spec.name, &logical)?
                                    .is_none());
                        if publish_cold_empty {
                            // Publish a cold empty observation too; deletion
                            // alone has no prior version to tombstone.
                            // Never expose both current checkpoint forms if
                            // interrupted between publication and finalize.
                            if empty.exists() {
                                std::fs::remove_file(&empty)?;
                            }
                            let batch = rows_to_batch(df.fields, df.rows, None)?;
                            publish_file_versioned(
                                &shard,
                                &cfg.pit_dir(),
                                spec.name,
                                &logical,
                                &observed_at,
                                &batch,
                            )?;
                        } else {
                            delete_file_versioned(
                                &shard,
                                &cfg.pit_dir(),
                                spec.name,
                                &logical,
                                &observed_at,
                            )?;
                        }
                        finalize_checkpoint_empty(&shard, &empty)?;
                        last_observed_at = Some(observed_at);
                    } else {
                        let batch = rows_to_batch(df.fields, df.rows, None)?;
                        let observed_at = pit_observed_at();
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
                        last_observed_at = Some(observed_at);
                    }
                    done += 1;
                }
                Err(e) => {
                    if matches!(e, TushareError::Raw(_)) {
                        return Err(e.into());
                    }
                    log_fail(&cfg.fail_log_path(), spec.name, &unit, &e)?;
                    failed += 1;
                }
            }
        }
    }
    let mut complete = failed == 0;
    if complete {
        'rows: for (level_code, code) in &rows {
            for is_new in ["Y", "N"] {
                let unit = format!("{level_code}_{code}_{is_new}");
                let shard = checkpoint_path(&d, &unit, "parquet")?;
                let empty = checkpoint_path(&d, &unit, "empty")?;
                if !checkpoint_complete(&shard, &empty) {
                    complete = false;
                    break 'rows;
                }
            }
        }
    }
    if complete {
        let expected: BTreeSet<String> = rows
            .iter()
            .flat_map(|(level_code, code)| {
                ["Y", "N"].map(|is_new| format!("{level_code}_{code}_{is_new}"))
            })
            .collect();
        let prune_observed_at = pit_observed_at();
        complete = prune_stale_checkpoints(
            cfg,
            spec,
            &d,
            &expected,
            &source_observed_at,
            &prune_observed_at,
        )?;
        last_observed_at = Some(prune_observed_at);
    }
    let entry = state.entry(spec.name);
    set_str(entry, "kind", "classify");
    set_str(entry, "pit_policy", "immutable_partition_snapshots");
    if let Some(observed_at) = last_observed_at {
        set_str(entry, "last_observed_at", &observed_at);
    }
    if complete {
        set_str(entry, "last_full_refresh", &today);
    } else {
        entry.remove("last_full_refresh");
        tracing::info!(
            "[{}] incomplete checkpoints; last_full_refresh not advanced",
            spec.name
        );
    }
    tracing::info!("[{}] DONE ({} codes, done={})", spec.name, rows.len(), done);
    Ok(complete)
}

// ---------------------------------------------------------------------------
// report_rc (slow track)
// ---------------------------------------------------------------------------

fn run_report_rc(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    opts: &RunOptions,
    state: &mut FetchState,
) -> Result<bool> {
    let today = state::today_yyyymmdd();
    let run_id = pending_run_id(state, spec.name);
    let key = "report_date";
    let base_start = {
        let entry = state.entry(spec.name);
        report_window_start(spec, entry, opts)
    };
    let pending_before = get_str_list(state.entry(spec.name), "empty_dates");
    let start = include_pending_start(&base_start, &pending_before);
    let quota_day = Local::now().format("%Y-%m-%d").to_string();
    let mut used = load_report_quota(&cfg.report_rc_state_path(), &quota_day)?;
    let quota = opts.sample.map(|n| n as u64).unwrap_or(REPORT_RC_QUOTA);
    let mut days = trade_dates(cfg, client, state, &start, &today)?;
    days.reverse(); // most recent first
    let mut fetched = 0usize;
    let entry = state.entry(spec.name);
    refresh_partition_schema_baseline(entry, cfg, spec.name, key);
    // Single source of truth for the table schema within this run: starts at
    // the on-disk baseline and advances in memory after each promotion. Never
    // re-read per unit from disk — days are fetched newest-first while
    // walkdir_parquet sorts oldest-first, so a stale sparse file would
    // otherwise resurrect as the reference after a mid-run promotion.
    // Invariant: always the partition-key-stripped product schema — the shape
    // state hashes and on-disk part files use (review F-1).
    let mut current_schema = partition_reference_schema(cfg, spec.name);
    let mut empty_dates: Vec<String> = get_str_list(entry, "empty_dates");
    let mut trusted: Vec<String> = get_str_list(entry, "trusted_empty_dates");
    let previous_merged = get_str(entry, "merged_until").unwrap_or_default();
    let mut max_succeeded = previous_merged.clone();
    let mut failed = false;
    let mut last_observed_at: Option<String> = None;
    for u in days {
        let refresh_marker = run_id
            .as_deref()
            .filter(|_| opts.force)
            .map(|run_id| refresh_unit_marker(cfg, spec.name, run_id, &u))
            .transpose()?;
        if refresh_marker.as_ref().is_some_and(|path| path.exists()) {
            if u.as_str() > max_succeeded.as_str() {
                max_succeeded = u.clone();
            }
            continue;
        }
        if !opts.incremental
            && !opts.force
            && !empty_dates.contains(&u)
            && (trusted.contains(&u)
                || checked_partition_exists(&cfg.hive_dir(), spec.name, key, &u)?)
        {
            if u.as_str() > max_succeeded.as_str() {
                max_succeeded = u.clone();
            }
            if let Some(marker) = &refresh_marker {
                mark_refresh_unit(marker)?;
            }
            continue;
        }
        let mut frames = Vec::new();
        let mut offset = 0usize;
        let mut ok = false;
        loop {
            if used >= quota {
                tracing::info!("[report_rc] daily quota reached ({used}/{quota}), resume tomorrow");
                failed = true;
                update_report_state(
                    entry,
                    &previous_merged,
                    &max_succeeded,
                    failed,
                    &empty_dates,
                    &trusted,
                );
                if let Some(observed_at) = &last_observed_at {
                    set_str(entry, "last_observed_at", observed_at);
                }
                update_partition_counts(entry, cfg, spec.name)?;
                tracing::info!("[report_rc] fetched {fetched} dates today");
                return Ok(false);
            }
            let mut params = Map::new();
            params.insert("report_date".to_string(), Value::String(u.clone()));
            params.insert(
                "limit".to_string(),
                Value::Number((REPORT_RC_PAGE as u64).into()),
            );
            params.insert("offset".to_string(), Value::Number((offset as u64).into()));
            let before = client.real_calls();
            let df = client.query(spec.name, params, None);
            used += client.real_calls() - before;
            save_report_quota(&cfg.report_rc_state_path(), &quota_day, used)?;
            let df = match df {
                Ok(d) => d,
                Err(e) => {
                    if matches!(e, TushareError::Raw(_)) {
                        return Err(e.into());
                    }
                    log_fail(&cfg.fail_log_path(), spec.name, &u, &e)?;
                    failed = true;
                    break;
                }
            };
            if offset > 0 && !df.is_empty() && frames.first() == Some(&df) {
                let err = anyhow::anyhow!("offset ignored (duplicate page), date incomplete");
                log_fail(&cfg.fail_log_path(), spec.name, &u, &err)?;
                failed = true;
                break;
            }
            let done = df.len() < REPORT_RC_PAGE;
            frames.push(df);
            if done {
                ok = true;
                break;
            }
            offset += REPORT_RC_PAGE;
        }
        if !ok {
            continue;
        }
        let all = TableData::concat(frames);
        let observed_at = pit_observed_at();
        last_observed_at = Some(observed_at.clone());
        if all.is_empty() {
            let current_exists = checked_partition_exists(&cfg.hive_dir(), spec.name, key, &u)?;
            if !confirm_empty_observation(&mut empty_dates, &mut trusted, &u) {
                failed = true;
                let err = anyhow::anyhow!(
                    "empty partition observation requires a second successful confirmation"
                );
                log_fail(&cfg.fail_log_path(), spec.name, &u, &err)?;
                continue;
            }
            if current_exists {
                remove_partition_if_exists(cfg, spec.name, key, &u, &observed_at)?;
            }
            if u.as_str() > max_succeeded.as_str() {
                max_succeeded = u.clone();
            }
            if let Some(marker) = &refresh_marker {
                mark_refresh_unit(marker)?;
            }
            continue;
        }
        let batch = rows_to_batch(all.fields, all.rows, current_schema.as_ref())?;
        record_partition_schema(entry, &batch, key, spec.name, current_schema.as_ref())?;
        write_partition(
            &cfg.hive_dir(),
            &cfg.pit_dir(),
            spec.name,
            key,
            &u,
            &observed_at,
            &batch,
        )?;
        current_schema = Some(strip_partition_key(&batch, key)?.schema());
        empty_dates.retain(|d| d != &u);
        trusted.retain(|t| t != &u);
        fetched += 1;
        if u.as_str() > max_succeeded.as_str() {
            max_succeeded = u.clone();
        }
        if let Some(marker) = &refresh_marker {
            mark_refresh_unit(marker)?;
        }
    }
    update_report_state(
        entry,
        &previous_merged,
        &max_succeeded,
        failed,
        &empty_dates,
        &trusted,
    );
    update_partition_counts(entry, cfg, spec.name)?;
    set_str(entry, "pit_policy", "immutable_partition_snapshots");
    if let Some(observed_at) = last_observed_at {
        set_str(entry, "last_observed_at", &observed_at);
    }
    tracing::info!("[report_rc] fetched {fetched} dates today (quota used {used}/{quota})");
    Ok(!failed)
}

fn report_window_start(spec: &TableSpec, entry: &Map<String, Value>, opts: &RunOptions) -> String {
    let start = spec.start.unwrap_or("20100101");
    if opts.force {
        start.to_string()
    } else {
        window_start_from_state(entry, start, opts)
    }
}

fn update_partition_counts(
    entry: &mut Map<String, Value>,
    cfg: &TushareConfig,
    name: &str,
) -> Result<()> {
    let hive_dir = checked_join_component(&cfg.hive_dir(), "table", name)?;
    set_u64(entry, "rows_total", count_rows_tree(&hive_dir)?);
    set_u64(
        entry,
        "partitions_total",
        walkdir_parquet(&hive_dir).len() as u64,
    );
    Ok(())
}

fn update_report_state(
    entry: &mut Map<String, Value>,
    previous_merged: &str,
    max_succeeded: &str,
    failed: bool,
    empty_dates: &[String],
    trusted: &[String],
) {
    if failed {
        if !previous_merged.is_empty() {
            set_str(entry, "merged_until", previous_merged);
        }
    } else if !max_succeeded.is_empty() {
        set_str(entry, "merged_until", max_succeeded);
    }
    set_str_list(entry, "empty_dates", empty_dates);
    set_str_list(entry, "trusted_empty_dates", trusted);
    set_str(entry, "kind", "date");
    set_str(entry, "start", "20100101");
    set_bool(entry, "daily_expected", true);
    set_u64(entry, "lookback_days", 7);
    set_str(entry, "hive_partition_key", "report_date");
}

fn load_report_quota(path: &Path, today: &str) -> Result<u64> {
    if !path.exists() {
        return Ok(0);
    }
    let value: Value = serde_json::from_str(&std::fs::read_to_string(path)?)
        .with_context(|| format!("report_rc quota state corrupt: {}", path.display()))?;
    if value.get("date").and_then(Value::as_str) == Some(today) {
        Ok(value.get("calls").and_then(Value::as_u64).unwrap_or(0))
    } else {
        Ok(0)
    }
}

fn save_report_quota(path: &Path, today: &str, calls: u64) -> Result<()> {
    let value = serde_json::json!({"date": today, "calls": calls});
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, format!("{}\n", serde_json::to_string(&value)?))?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// sample diagnostics (no state/hive writes; design 08 P3-2)
// ---------------------------------------------------------------------------

fn fetch_full_raw(client: &TushareClient, spec: &TableSpec) -> Result<TableData> {
    let today = state::today_yyyymmdd();
    let mut frames = Vec::new();
    for (params, fields) in full_calls(spec, &today) {
        let frame = client.call(spec.api_name(), params.clone(), fields, spec.page)?;
        let request = serde_json::to_string(&params).unwrap_or_default();
        tracing::info!("[{}] raw-only {request}: {} rows", spec.name, frame.len());
        frames.push(frame);
    }
    Ok(TableData::concat(frames))
}

impl RawOnlyContext {
    fn full_table(&mut self, client: &TushareClient, name: &'static str) -> Result<&TableData> {
        if !self.tables.contains_key(name) {
            let spec = lookup(name).with_context(|| format!("unknown raw prerequisite {name}"))?;
            if spec.kind != TableKind::Full {
                bail!("raw prerequisite {name} is not a full table")
            }
            let table = fetch_full_raw(client, spec)?;
            if table.is_empty() {
                bail!("raw prerequisite {name} is empty; dependent raw backfill is incomplete")
            }
            self.tables.insert(name, table);
        }
        self.tables.get(name).context("raw prerequisite inserted")
    }
}

fn raw_str_col(table: &TableData, column: &str) -> Result<Vec<String>> {
    let index = table
        .fields
        .iter()
        .position(|field| field == column)
        .with_context(|| format!("raw prerequisite column {column} missing"))?;
    let values: Vec<String> = table
        .rows
        .iter()
        .filter_map(|row| row.get(index).and_then(Value::as_str).map(str::to_string))
        .collect();
    for value in &values {
        validate_path_component(column, value)?;
    }
    Ok(values)
}

fn raw_trade_dates(table: &TableData, start: &str, end: &str) -> Result<Vec<String>> {
    let date_index = table
        .fields
        .iter()
        .position(|field| field == "cal_date")
        .context("raw trade_cal column cal_date missing")?;
    let open_index = table
        .fields
        .iter()
        .position(|field| field == "is_open")
        .context("raw trade_cal column is_open missing")?;
    for row in &table.rows {
        if let Some(date) = row.get(date_index).and_then(Value::as_str) {
            validate_date_component("raw trade calendar", date)?;
        }
    }
    let mut dates: Vec<String> = table
        .rows
        .iter()
        .filter_map(|row| {
            let date = row.get(date_index)?.as_str()?;
            let open = row
                .get(open_index)
                .is_some_and(|value| value.as_i64() == Some(1) || value.as_str() == Some("1"));
            (open && date >= start && date <= end).then(|| date.to_string())
        })
        .collect();
    dates.sort();
    dates.dedup();
    Ok(dates)
}

fn run_raw_only(
    client: &TushareClient,
    spec: &TableSpec,
    context: &mut RawOnlyContext,
) -> Result<()> {
    tracing::info!(
        "[{}] raw-only mode: raw archived, hive/pit/state untouched",
        spec.name,
    );
    match spec.kind {
        TableKind::Full => {
            let table = fetch_full_raw(client, spec)?;
            if table.is_empty() {
                bail!("[{}] raw-only full response is empty", spec.name)
            }
            if matches!(
                spec.name,
                "stock_basic"
                    | "trade_cal"
                    | "index_basic"
                    | "index_classify"
                    | "index_classify_sw2014"
            ) {
                context.tables.insert(spec.name, table);
            }
        }
        TableKind::Stock => {
            let codes = raw_str_col(context.full_table(client, "stock_basic")?, "ts_code")?;
            if codes.is_empty() {
                bail!("[{}] stock_basic yielded no stock codes", spec.name)
            }
            for code in codes {
                let mut params = Map::new();
                params.insert("ts_code".to_string(), Value::String(code.clone()));
                let frame = client.call(spec.name, params, None, spec.page)?;
                tracing::info!("[{}] raw-only {code}: {} rows", spec.name, frame.len());
            }
        }
        TableKind::Date | TableKind::Sellside => {
            let today = state::today_yyyymmdd();
            let end = spec.end.unwrap_or(&today);
            let dates = raw_trade_dates(
                context.full_table(client, "trade_cal")?,
                spec.start.unwrap_or("19700101"),
                end,
            )?;
            if dates.is_empty() {
                bail!("[{}] trade_cal yielded no open dates", spec.name)
            }
            if spec.kind == TableKind::Sellside {
                run_report_rc_raw(client, dates)?;
            } else {
                for date in dates {
                    let mut params = Map::new();
                    params.insert(
                        spec.date_param.unwrap_or("trade_date").to_string(),
                        Value::String(date.clone()),
                    );
                    let frame = client.call(spec.name, params, None, spec.page)?;
                    tracing::info!("[{}] raw-only {date}: {} rows", spec.name, frame.len());
                }
            }
        }
        TableKind::Index => {
            for code in spec.codes.unwrap_or_default() {
                let mut params = Map::new();
                params.insert("ts_code".to_string(), Value::String((*code).to_string()));
                let frame = client.call(spec.name, params, None, spec.page)?;
                tracing::info!("[{}] raw-only {code}: {} rows", spec.name, frame.len());
            }
        }
        TableKind::IndexWeight => {
            let codes = raw_str_col(context.full_table(client, "index_basic")?, "ts_code")?;
            if codes.is_empty() {
                bail!("[{}] index_basic yielded no index codes", spec.name)
            }
            for code in codes {
                let frame = fetch_index_weight(client, &code)?;
                tracing::info!("[{}] raw-only {code}: {} rows", spec.name, frame.len());
            }
        }
        TableKind::Classify => {
            let table = context.full_table(client, classification_source(spec))?;
            let batch = rows_to_batch(table.fields.clone(), table.rows.clone(), None)?;
            for (level, code) in classification_rows(spec, &batch)? {
                for is_new in ["Y", "N"] {
                    let frame = fetch_classification(client, spec, &level, &code, is_new)?;
                    tracing::info!(
                        "[{}] raw-only {level}/{code}/{is_new}: {} rows",
                        spec.name,
                        frame.len()
                    );
                }
            }
        }
    }
    Ok(())
}

fn run_report_rc_raw(client: &TushareClient, mut dates: Vec<String>) -> Result<()> {
    dates.reverse();
    for date in dates {
        let mut offset = 0usize;
        let mut first: Option<TableData> = None;
        loop {
            let mut params = Map::new();
            params.insert("report_date".to_string(), Value::String(date.clone()));
            params.insert(
                "limit".to_string(),
                Value::Number((REPORT_RC_PAGE as u64).into()),
            );
            params.insert("offset".to_string(), Value::Number((offset as u64).into()));
            let frame = client.query("report_rc", params, None)?;
            if offset > 0 && !frame.is_empty() && first.as_ref() == Some(&frame) {
                bail!("[report_rc] offset {offset} ignored for {date}; raw backfill incomplete");
            }
            tracing::info!(
                "[report_rc] raw-only {date} offset={offset}: {} rows",
                frame.len()
            );
            let done = frame.len() < REPORT_RC_PAGE;
            if first.is_none() {
                first = Some(frame);
            }
            if done {
                break;
            }
            offset += REPORT_RC_PAGE;
        }
    }
    Ok(())
}

fn run_sample(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    n: usize,
    raw_only: bool,
) -> Result<()> {
    let mode = if raw_only { "raw-only" } else { "sample" };
    tracing::info!(
        "[{}] {mode} mode: raw archived, hive/pit/state untouched",
        spec.name,
    );
    match spec.kind {
        TableKind::Full => {
            let today = state::today_yyyymmdd();
            let calls = full_calls(spec, &today);
            for (params, fields) in calls.iter().take(n) {
                let df = client.call(spec.api_name(), params.clone(), *fields, spec.page)?;
                let pj = serde_json::to_string(params).unwrap_or_default();
                tracing::info!("[{}] {mode} {pj}: {} rows", spec.name, df.len());
            }
        }
        TableKind::Stock => {
            let codes = universe_codes_static(cfg)?;
            for code in codes.iter().take(n) {
                let mut params = Map::new();
                params.insert("ts_code".to_string(), Value::String(code.clone()));
                let df = client.call(spec.name, params, None, spec.page)?;
                tracing::info!("[{}] {mode} {code}: {} rows", spec.name, df.len());
            }
        }
        TableKind::Date => {
            let today = state::today_yyyymmdd();
            let end: String = spec
                .end
                .map(str::to_string)
                .unwrap_or_else(|| today.clone());
            let mut days = trade_dates_static(cfg, spec.start.unwrap_or("19700101"), &end)?;
            days.reverse();
            for u in days.iter().take(n) {
                let mut params = Map::new();
                params.insert(
                    spec.date_param.unwrap_or("trade_date").to_string(),
                    Value::String(u.clone()),
                );
                let df = client.call(spec.name, params, None, spec.page)?;
                tracing::info!("[{}] {mode} {u}: {} rows", spec.name, df.len());
            }
        }
        TableKind::Index => {
            for code in spec.codes.unwrap_or_default().iter().take(n) {
                let mut params = Map::new();
                params.insert("ts_code".to_string(), Value::String((*code).to_string()));
                let df = client.call(spec.name, params, None, spec.page)?;
                tracing::info!("[{}] {mode} {code}: {} rows", spec.name, df.len());
            }
        }
        TableKind::Sellside => run_report_rc_sample(cfg, client, n, mode)?,
        TableKind::IndexWeight => {
            let codes = read_str_col(&full_or_flat_path(cfg, "index_basic")?, "ts_code")?;
            for code in codes.iter().take(n) {
                let df = fetch_index_weight(client, code)?;
                tracing::info!("[{}] {mode} {code}: {} rows", spec.name, df.len());
            }
        }
        TableKind::Classify => {
            let path = full_or_flat_path(cfg, classification_source(spec))?;
            for (level, code) in classification_rows(spec, &read_parquet(&path)?)?
                .iter()
                .take(n)
            {
                for is_new in ["Y", "N"] {
                    let df = fetch_classification(client, spec, level, code, is_new)?;
                    tracing::info!(
                        "[{}] {mode} {level}/{code}/{is_new}: {} rows",
                        spec.name,
                        df.len()
                    );
                }
            }
        }
    }
    Ok(())
}

fn run_report_rc_sample(
    cfg: &TushareConfig,
    client: &TushareClient,
    quota: usize,
    mode: &str,
) -> Result<()> {
    let today = state::today_yyyymmdd();
    let mut days = trade_dates_static(cfg, "20100101", &today)?;
    days.reverse();
    let before = client.real_calls();
    for day in days {
        let mut offset = 0usize;
        let mut first: Option<TableData> = None;
        loop {
            if client.real_calls() - before >= quota as u64 {
                tracing::info!("[report_rc] {mode} call quota reached ({quota})");
                return Ok(());
            }
            let mut params = Map::new();
            params.insert("report_date".to_string(), Value::String(day.clone()));
            params.insert(
                "limit".to_string(),
                Value::Number((REPORT_RC_PAGE as u64).into()),
            );
            params.insert("offset".to_string(), Value::Number((offset as u64).into()));
            let df = client.query("report_rc", params, None)?;
            if offset > 0 && !df.is_empty() && first.as_ref() == Some(&df) {
                bail!("[report_rc] offset {offset} ignored for {day}; sample incomplete");
            }
            tracing::info!(
                "[report_rc] {mode} {day} offset={offset}: {} rows",
                df.len()
            );
            let done = df.len() < REPORT_RC_PAGE;
            if first.is_none() {
                first = Some(df);
            }
            if done {
                break;
            }
            offset += REPORT_RC_PAGE;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread::JoinHandle;

    // These pre-existing wire fixtures cover the original manifest only.
    // CR-144 products are verified from genuine TuShare observations.
    fn legacy_fixture_names(target: &str) -> Vec<&'static str> {
        resolve_names(target)
            .unwrap()
            .into_iter()
            .filter(|name| !matches!(*name, "index_classify_sw2014" | "index_member"))
            .collect()
    }

    #[test]
    fn tushare_all_path_producers_enforce_portability() {
        let root = Path::new("tushare");
        let cutoff = "20260820T000000000000000Z";
        for invalid in ["CON", "bad:name", "trailing."] {
            assert!(checked_join_component(root, "table", invalid).is_err());
            assert!(
                alfars_data::storage::sources::tushare::hive::checked_full_product(root, invalid)
                    .is_err()
            );
            assert!(checked_partition_file(root, "daily", "trade_date", invalid).is_err());
            assert!(checkpoint_path(root, invalid, "parquet").is_err());
            assert!(refresh_marker_root(&test_config(root, "http://unused"), invalid).is_err());
            assert!(
                refresh_unit_marker(
                    &test_config(root, "http://unused"),
                    "daily",
                    invalid,
                    "20260820",
                )
                .is_err()
            );
            assert!(
                refresh_unit_marker(
                    &test_config(root, "http://unused"),
                    "daily",
                    "run-1",
                    invalid,
                )
                .is_err()
            );
            assert!(
                alfars_data::storage::sources::tushare::PitQuery::full(invalid, cutoff).is_err()
            );
            assert!(
                alfars_data::storage::sources::tushare::PitQuery::partition(
                    "daily",
                    "trade_date",
                    invalid,
                    cutoff,
                )
                .is_err()
            );
            assert!(
                alfars_data::storage::sources::tushare::PitQuery::checkpoint(
                    "income", invalid, cutoff
                )
                .is_err()
            );
        }
    }

    fn spawn_tushare_server(responses: Vec<String>) -> (String, Arc<AtomicUsize>, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let thread_calls = Arc::clone(&calls);
        let handle = std::thread::spawn(move || {
            for response in responses {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream);
                let mut content_length = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    if let Some((name, value)) = line.split_once(':')
                        && name.eq_ignore_ascii_case("content-length")
                    {
                        content_length = value.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0u8; content_length];
                reader.read_exact(&mut body).unwrap();
                assert!(
                    String::from_utf8(body)
                        .unwrap()
                        .contains("\"api_name\":\"shibor\"")
                );
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    response.len(),
                    response
                );
                reader.get_mut().write_all(reply.as_bytes()).unwrap();
                reader.get_mut().flush().unwrap();
                thread_calls.fetch_add(1, Ordering::SeqCst);
            }
        });
        (format!("http://{address}"), calls, handle)
    }

    fn spawn_all_tables_server(
        expected_calls: usize,
        derived_contract: bool,
        echo_token_on_call: Option<usize>,
        empty_api: Option<&'static str>,
    ) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            for call_number in 1..=expected_calls {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream);
                let mut content_length = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    if let Some((name, value)) = line.split_once(':')
                        && name.eq_ignore_ascii_case("content-length")
                    {
                        content_length = value.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0u8; content_length];
                reader.read_exact(&mut body).unwrap();
                let request: Value = serde_json::from_slice(&body).unwrap();
                let api = request["api_name"].as_str().unwrap();
                let (fields, mut items) = match api {
                    "stock_basic" => (
                        serde_json::json!(["ts_code"]),
                        if request["params"]["list_status"] == "L" {
                            serde_json::json!([["000001.SZ"]])
                        } else {
                            serde_json::json!([])
                        },
                    ),
                    "trade_cal" => (
                        serde_json::json!(["cal_date", "is_open"]),
                        serde_json::json!([["20240820", 1]]),
                    ),
                    "index_basic" => (
                        serde_json::json!(["ts_code"]),
                        serde_json::json!([["000001.SH"]]),
                    ),
                    "index_classify" => (
                        serde_json::json!(["level", "index_code"]),
                        serde_json::json!([["L1", "801010.SI"]]),
                    ),
                    _ if derived_contract => {
                        if let Some(key) = partition_key(api) {
                            let value = request["params"]
                                .get(key)
                                .and_then(Value::as_str)
                                .unwrap_or("20240820");
                            (
                                serde_json::json!([key, "source_value"]),
                                serde_json::json!([[value, api]]),
                            )
                        } else {
                            (
                                serde_json::json!(["source_value"]),
                                serde_json::json!([[api]]),
                            )
                        }
                    }
                    _ => (
                        serde_json::json!(["source_value"]),
                        serde_json::json!([[api]]),
                    ),
                };
                if empty_api == Some(api) {
                    items = serde_json::json!([]);
                }
                let mut response = serde_json::json!({
                    "code": 0,
                    "msg": null,
                    "data": {"fields": fields, "items": items},
                });
                if echo_token_on_call == Some(call_number) {
                    response["code"] = Value::from(-1);
                    response["msg"] =
                        Value::String("upstream proxy echoed credential test-token".to_string());
                }
                let response = response.to_string();
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    response.len(),
                    response
                );
                reader.get_mut().write_all(reply.as_bytes()).unwrap();
                reader.get_mut().flush().unwrap();
            }
        });
        (format!("http://{address}"), handle)
    }

    fn shibor_response(on: &str) -> String {
        format!(
            "{{\"code\":0,\"msg\":null,\"data\":{{\"fields\":[\"date\",\"on\",\"1w\"],\"items\":[[\"20260815\",{on},1.5000]]}}}}"
        )
    }

    fn shibor_two_row_response() -> String {
        r#"{"code":0,"msg":null,"data":{"fields":["date","on"],"items":[["20260815",2.3400],["20260814",2.3300]]}}"#.to_string()
    }

    fn test_config(root: &Path, endpoint: &str) -> TushareConfig {
        TushareConfig {
            endpoint: endpoint.to_string(),
            token: Some("test-token".to_string()),
            save_dir: root.join("data"),
            config_path: None,
        }
    }

    fn file_count(root: &Path) -> usize {
        let Ok(entries) = std::fs::read_dir(root) else {
            return 0;
        };
        entries
            .flatten()
            .map(|entry| {
                let path = entry.path();
                if path.is_dir() { file_count(&path) } else { 1 }
            })
            .sum()
    }

    #[test]
    fn tushare_window_start_lookback() {
        assert_eq!(window_start_str("20260813", 7), "20260807");
        assert_eq!(window_start_str("20260813", 1), "20260813");
        assert_eq!(window_start_str("20260813", 0), "20260814");
        assert_eq!(window_start_str("20260801", 7), "20260726");
    }

    #[test]
    fn tushare_pending_empty_extends_incremental_window_until_rechecked() {
        let pending = vec!["20260731".to_string(), "not-a-date".to_string()];
        assert_eq!(include_pending_start("20260807", &pending), "20260731");
        assert_eq!(include_pending_start("20260701", &pending), "20260701");
    }

    #[test]
    fn tushare_empty_observation_requires_two_successful_responses() {
        let mut pending = Vec::new();
        let mut trusted = Vec::new();
        assert!(!confirm_empty_observation(
            &mut pending,
            &mut trusted,
            "20260801"
        ));
        assert_eq!(pending, vec!["20260801"]);
        assert!(trusted.is_empty());

        assert!(confirm_empty_observation(
            &mut pending,
            &mut trusted,
            "20260801"
        ));
        assert!(pending.is_empty());
        assert_eq!(trusted, vec!["20260801"]);

        assert!(confirm_empty_observation(
            &mut pending,
            &mut trusted,
            "20260801"
        ));
        assert!(pending.is_empty());
        assert_eq!(trusted, vec!["20260801"]);

        clear_empty_observation(&mut pending, &mut trusted, "20260801");
        assert!(pending.is_empty());
        assert!(trusted.is_empty());
    }

    #[test]
    fn tushare_checkpoint_empty_confirmation_preserves_then_removes_current() {
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("000001.SZ.parquet");
        let empty = dir.path().join("000001.SZ.empty");
        write_parquet(
            &shard,
            &rows_to_batch(vec!["x".into()], vec![vec![1.into()]], None).unwrap(),
        )
        .unwrap();

        assert!(!confirm_checkpoint_empty(&shard, &empty).unwrap());
        assert!(shard.exists());
        assert!(pending_marker(&shard).exists());
        assert!(!empty.exists());
        assert!(!checkpoint_complete(&shard, &empty));

        assert!(confirm_checkpoint_empty(&shard, &empty).unwrap());
        assert!(shard.exists());
        finalize_checkpoint_empty(&shard, &empty).unwrap();
        assert!(!shard.exists());
        assert!(!pending_marker(&shard).exists());
        assert!(empty.exists());
        assert!(checkpoint_complete(&shard, &empty));

        let new_shard = dir.path().join("000002.SZ.parquet");
        let new_empty = dir.path().join("000002.SZ.empty");
        assert!(!confirm_checkpoint_empty(&new_shard, &new_empty).unwrap());
        assert!(!new_empty.exists());
        assert!(confirm_checkpoint_empty(&new_shard, &new_empty).unwrap());
        finalize_checkpoint_empty(&new_shard, &new_empty).unwrap();
        assert!(new_empty.exists());

        let conflict_shard = dir.path().join("000003.SZ.parquet");
        let conflict_empty = dir.path().join("000003.SZ.empty");
        write_parquet(
            &conflict_shard,
            &rows_to_batch(vec!["x".into()], vec![vec![1.into()]], None).unwrap(),
        )
        .unwrap();
        std::fs::write(&conflict_empty, "").unwrap();
        assert!(confirm_checkpoint_empty(&conflict_shard, &conflict_empty).is_err());
        assert!(conflict_shard.exists());
        assert!(conflict_empty.exists());
    }

    #[test]
    fn tushare_stock_pages_trim_padded_date_columns_only() {
        let mut page = TableData {
            fields: vec!["ts_code".into(), "ann_date".into(), "end_date".into()],
            rows: vec![vec![
                Value::String("000004.SZ ".into()),
                Value::String("20250512 ".into()),
                Value::String(" 20250331".into()),
            ]],
        };
        trim_date_like_fields(&mut page);
        assert_eq!(page.rows[0][1].as_str(), Some("20250512"));
        assert_eq!(page.rows[0][2].as_str(), Some("20250331"));
        assert_eq!(page.rows[0][0].as_str(), Some("000004.SZ "));
    }

    #[test]
    fn tushare_statement_pages_merge_all_types_and_preserve_duplicates() {
        let page = |report_type: i64| TableData {
            fields: vec!["ts_code".into(), "report_type".into(), "revenue".into()],
            rows: vec![
                vec![
                    Value::String("000001.SZ".into()),
                    Value::String(report_type.to_string()),
                    Value::from(report_type),
                ],
                vec![
                    Value::String("000001.SZ".into()),
                    Value::String(report_type.to_string()),
                    Value::from(report_type),
                ],
            ],
        };
        // Five attempted types: an empty response contributes no rows but
        // must not remove the other calls' fields or rows.
        let merged = merge_stock_pages(vec![
            page(1),
            TableData::default(),
            page(4),
            page(4),
            page(5),
        ]);
        assert_eq!(merged.fields, vec!["ts_code", "report_type", "revenue"]);
        assert_eq!(merged.rows.len(), 8);
        let report_types: Vec<&str> = merged
            .rows
            .iter()
            .map(|row| row[1].as_str().unwrap())
            .collect();
        assert_eq!(report_types, vec!["1", "1", "4", "4", "4", "4", "5", "5"]);
    }

    #[test]
    fn tushare_statement_pages_merge_aligns_differing_field_orders() {
        let merged = merge_stock_pages(vec![
            TableData {
                fields: vec!["a".into()],
                rows: vec![vec![Value::from(1)]],
            },
            TableData {
                fields: vec!["b".into(), "a".into()],
                rows: vec![vec![Value::from(2), Value::from(3)]],
            },
        ]);
        assert_eq!(merged.fields, vec!["a", "b"]);
        assert_eq!(
            merged.rows,
            vec![
                vec![Value::from(1), Value::Null],
                vec![Value::from(3), Value::from(2)],
            ]
        );
    }

    #[test]
    fn tushare_stock_pending_checkpoint_reentry_retries_only_pending_unit() {
        // Internal regression/lower-bound anchor: the first successful empty
        // response has already left the durable marker beside the old shard.
        let dir = tempfile::tempdir().unwrap();
        // income = five report_type calls for the one pending unit.
        let (endpoint, server) = spawn_all_tables_server(5, true, None, Some("income"));
        let cfg = test_config(dir.path(), &endpoint);
        write_parquet(
            &full_product(&cfg.hive_dir(), "stock_basic"),
            &rows_to_batch(
                vec!["ts_code".into()],
                vec![
                    vec![Value::String("000001.SZ".into())],
                    vec![Value::String("000002.SZ".into())],
                ],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let checkpoint_root = cfg.save_dir.join("income");
        let pending = checkpoint_root.join("000001.SZ.parquet");
        let complete = checkpoint_root.join("000002.SZ.parquet");
        let checkpoint = rows_to_batch(
            vec!["end_date".into(), "source_value".into()],
            vec![vec![
                Value::String("20241231".into()),
                Value::String("prior".into()),
            ]],
            None,
        )
        .unwrap();
        write_parquet(&pending, &checkpoint).unwrap();
        write_parquet(&complete, &checkpoint).unwrap();
        std::fs::write(pending_marker(&pending), "").unwrap();

        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_min_interval(0.0);
        client.set_raw_dir(cfg.raw_dir());
        let mut state = FetchState::default();
        set_str(
            state.entry("stock_basic"),
            "last_observed_at",
            "20260801T000000000000000Z",
        );

        run_target(&cfg, &client, "income", &RunOptions::default(), &mut state).unwrap();
        assert_eq!(client.real_calls(), 5);
        server.join().unwrap();
        assert!(!pending.exists());
        assert!(!pending_marker(&pending).exists());
        assert!(checkpoint_root.join("000001.SZ.empty").exists());
        assert!(complete.exists());
        assert!(cfg.hive_dir().join("income").exists());
        assert!(!state.tables["income"].contains_key("pending_run"));
        let snapshot = alfars_data::storage::sources::tushare::PitQuery::checkpoint(
            "income",
            "000001.SZ",
            "20990101T000000000000000Z",
        )
        .unwrap()
        .run(&cfg.save_dir)
        .unwrap()
        .unwrap();
        assert!(snapshot.is_deleted);
    }

    #[test]
    fn tushare_stock_pending_checkpoint_nonempty_reentry_restores_shard() {
        let dir = tempfile::tempdir().unwrap();
        // income = five report_type calls for the one unit.
        let (endpoint, server) = spawn_all_tables_server(5, true, None, None);
        let cfg = test_config(dir.path(), &endpoint);
        write_parquet(
            &full_product(&cfg.hive_dir(), "stock_basic"),
            &rows_to_batch(
                vec!["ts_code".into()],
                vec![vec![Value::String("000001.SZ".into())]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let shard = cfg.save_dir.join("income/000001.SZ.parquet");
        write_parquet(
            &shard,
            &rows_to_batch(
                vec!["end_date".into(), "source_value".into()],
                vec![vec![
                    Value::String("20231231".into()),
                    Value::String("prior".into()),
                ]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        std::fs::write(pending_marker(&shard), "").unwrap();

        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_min_interval(0.0);
        client.set_raw_dir(cfg.raw_dir());
        let mut state = FetchState::default();
        set_str(
            state.entry("stock_basic"),
            "last_observed_at",
            "20260801T000000000000000Z",
        );

        run_target(&cfg, &client, "income", &RunOptions::default(), &mut state).unwrap();
        assert_eq!(client.real_calls(), 5);
        server.join().unwrap();
        assert!(shard.exists());
        assert_eq!(read_parquet(&shard).unwrap().num_rows(), 5);
        assert_eq!(
            file_count(&cfg.raw_dir().join("income")),
            5,
            "one immutable raw archive write per report_type call"
        );
        assert!(!pending_marker(&shard).exists());
        assert!(!cfg.save_dir.join("income/000001.SZ.empty").exists());
        assert!(cfg.hive_dir().join("income").exists());
        assert!(!state.tables["income"].contains_key("pending_run"));
        let restored = read_parquet(&shard).unwrap();
        let source = restored
            .column_by_name("source_value")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(source.value(0), "income");
        let snapshot = alfars_data::storage::sources::tushare::PitQuery::checkpoint(
            "income",
            "000001.SZ",
            "20990101T000000000000000Z",
        )
        .unwrap()
        .run(&cfg.save_dir)
        .unwrap()
        .unwrap();
        assert!(!snapshot.is_deleted);
    }

    #[test]
    fn tushare_index_weight_pending_reentry_bypasses_unsupported_and_probe() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(1, true, None, Some("index_weight"));
        let cfg = test_config(dir.path(), &endpoint);
        write_parquet(
            &full_product(&cfg.hive_dir(), "index_basic"),
            &rows_to_batch(
                vec!["ts_code".into()],
                vec![
                    vec![Value::String("000001.SH".into())],
                    vec![Value::String("000002.SH".into())],
                ],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let checkpoint_root = cfg.save_dir.join("index_weight");
        let pending = checkpoint_root.join("000001.SH.parquet");
        let complete = checkpoint_root.join("000002.SH.parquet");
        let checkpoint = rows_to_batch(
            vec!["index_code".into(), "trade_date".into(), "weight".into()],
            vec![vec![
                Value::String("000001.SH".into()),
                Value::String("20260814".into()),
                Value::from(1.0),
            ]],
            None,
        )
        .unwrap();
        write_parquet(&pending, &checkpoint).unwrap();
        write_parquet(
            &complete,
            &rows_to_batch(
                vec!["index_code".into(), "trade_date".into(), "weight".into()],
                vec![vec![
                    Value::String("000002.SH".into()),
                    Value::String("20260814".into()),
                    Value::from(1.0),
                ]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        std::fs::write(pending_marker(&pending), "").unwrap();
        let unsupported = checkpoint_root.join("000001.SH.unsupported");
        std::fs::write(&unsupported, "").unwrap();

        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_min_interval(0.0);
        client.set_raw_dir(cfg.raw_dir());
        let mut state = FetchState::default();
        set_str(
            state.entry("index_basic"),
            "last_observed_at",
            "20260801T000000000000000Z",
        );

        run_target(
            &cfg,
            &client,
            "index_weight",
            &RunOptions::default(),
            &mut state,
        )
        .unwrap();
        assert_eq!(client.real_calls(), 1);
        server.join().unwrap();
        assert!(!pending.exists());
        assert!(!pending_marker(&pending).exists());
        assert!(checkpoint_root.join("000001.SH.empty").exists());
        assert!(!unsupported.exists());
        assert!(complete.exists());
        assert!(!full_product(&cfg.hive_dir(), "trade_cal").exists());
        assert!(cfg.hive_dir().join("index_weight").exists());
        assert!(!state.tables["index_weight"].contains_key("pending_run"));
    }

    #[test]
    fn tushare_classify_pending_checkpoint_reentry_retries_only_pending_unit() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(1, true, None, Some("index_member_all"));
        let cfg = test_config(dir.path(), &endpoint);
        write_parquet(
            &full_product(&cfg.hive_dir(), "index_classify"),
            &rows_to_batch(
                vec!["level".into(), "index_code".into()],
                vec![vec![
                    Value::String("L1".into()),
                    Value::String("801010.SI".into()),
                ]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let checkpoint_root = cfg.save_dir.join("index_member_all");
        let pending = checkpoint_root.join("l1_801010.SI_Y.parquet");
        let complete = checkpoint_root.join("l1_801010.SI_N.parquet");
        let checkpoint = rows_to_batch(
            vec!["index_code".into(), "is_new".into()],
            vec![vec![
                Value::String("801010.SI".into()),
                Value::String("Y".into()),
            ]],
            None,
        )
        .unwrap();
        write_parquet(&pending, &checkpoint).unwrap();
        write_parquet(
            &complete,
            &rows_to_batch(
                vec!["index_code".into(), "is_new".into()],
                vec![vec![
                    Value::String("801010.SI".into()),
                    Value::String("N".into()),
                ]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        std::fs::write(pending_marker(&pending), "").unwrap();

        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_min_interval(0.0);
        client.set_raw_dir(cfg.raw_dir());
        let mut state = FetchState::default();
        set_str(
            state.entry("index_classify"),
            "last_observed_at",
            "20260801T000000000000000Z",
        );

        run_target(
            &cfg,
            &client,
            "index_member_all",
            &RunOptions::default(),
            &mut state,
        )
        .unwrap();
        assert_eq!(client.real_calls(), 1);
        server.join().unwrap();
        assert!(!pending.exists());
        assert!(!pending_marker(&pending).exists());
        assert!(checkpoint_root.join("l1_801010.SI_Y.empty").exists());
        assert!(complete.exists());
        assert!(!state.tables["index_member_all"].contains_key("pending_run"));
        let snapshot = alfars_data::storage::sources::tushare::PitQuery::checkpoint(
            "index_member_all",
            "l1_801010.SI_Y",
            "20990101T000000000000000Z",
        )
        .unwrap()
        .run(&cfg.save_dir)
        .unwrap()
        .unwrap();
        assert!(snapshot.is_deleted);
    }

    #[test]
    fn tushare_checkpoint_baseline_self_heals_missing_unit_chain() {
        let dir = tempfile::tempdir().unwrap();
        let save = dir.path().join("data");
        let cfg = TushareConfig {
            endpoint: "http://unused".to_string(),
            token: None,
            save_dir: save.clone(),
            config_path: None,
        };
        let shard = save.join("income/000001.SZ.parquet");
        write_parquet(
            &shard,
            &rows_to_batch(vec!["value".into()], vec![vec![1.into()]], None).unwrap(),
        )
        .unwrap();
        let mut state = FetchState::default();
        let entry = state.entry("income");
        set_bool(entry, "pit_checkpoints_bootstrapped", true);

        ensure_checkpoint_pit_baseline(&cfg, lookup("income").unwrap(), &mut state).unwrap();

        let snapshot = alfars_data::storage::sources::tushare::PitQuery::checkpoint(
            "income",
            "000001.SZ",
            "20990101T000000000000000Z",
        )
        .unwrap()
        .run(&cfg.save_dir)
        .unwrap();
        assert!(snapshot.is_some());
    }

    #[test]
    fn tushare_adj_factor_incremental_scans_full_history_for_pit() {
        let mut entry = Map::new();
        set_str(&mut entry, "merged_until", "20260813");
        let opts = RunOptions {
            incremental: true,
            lookback: 7,
            ..Default::default()
        };
        assert_eq!(
            date_window_start(lookup("adj_factor").unwrap(), &entry, &opts, "20260814"),
            "19901219"
        );
        set_str(&mut entry, "last_full_refresh", "20260801");
        assert_eq!(
            date_window_start(lookup("daily").unwrap(), &entry, &opts, "20260814"),
            "20260807"
        );
        assert_eq!(
            date_window_start(lookup("daily").unwrap(), &entry, &opts, "20260928"),
            "19901219"
        );
    }

    #[test]
    fn tushare_monthly_refresh_gate() {
        assert!(!monthly_due("20260801", "20260831"));
        assert!(monthly_due("20260731", "20260801"));
        assert!(monthly_due("", "20260801"));

        let day = monthly_revision_day("daily");
        let before = format!("202608{:02}", day.saturating_sub(1).max(1));
        if day > 1 {
            assert!(!monthly_table_due("20260731", &before, "daily"));
        }
        let due = format!("202608{day:02}");
        assert!(monthly_table_due("20260731", &due, "daily"));
        assert!(!monthly_table_due(&due, &due, "daily"));
    }

    #[test]
    fn tushare_checkpoint_pit_keeps_observation_before_deferred_compaction() {
        let dir = tempfile::tempdir().unwrap();
        let save = dir.path().join("data");
        let cfg = TushareConfig {
            endpoint: "http://unused".to_string(),
            token: None,
            save_dir: save.clone(),
            config_path: None,
        };
        let shard = save.join("income/000001.SZ.parquet");
        let logical = Path::new("checkpoint/000001.SZ.parquet");
        let t1 = "20260801T010000000000000Z";
        let t2 = "20260801T020000000000000Z";
        let t3 = "20260801T030000000000000Z";
        let first = rows_to_batch(vec!["value".into()], vec![vec![1.into()]], None).unwrap();
        let second = rows_to_batch(
            vec!["value".into()],
            vec![vec![2.into()]],
            Some(&first.schema()),
        )
        .unwrap();
        let third = rows_to_batch(
            vec!["value".into()],
            vec![vec![3.into()]],
            Some(&first.schema()),
        )
        .unwrap();
        publish_file_versioned(&shard, &cfg.pit_dir(), "income", logical, t1, &first).unwrap();
        publish_file_versioned(&shard, &cfg.pit_dir(), "income", logical, t2, &second).unwrap();
        publish_file_versioned(&shard, &cfg.pit_dir(), "income", logical, t3, &third).unwrap();

        let snapshot =
            alfars_data::storage::sources::tushare::PitQuery::checkpoint("income", "000001.SZ", t2)
                .unwrap()
                .run(&cfg.save_dir)
                .unwrap()
                .unwrap();
        let values = snapshot
            .batch
            .column_by_name("value")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap();
        assert_eq!(values.value(0), 2);
    }

    #[test]
    fn tushare_partition_schema_resolves_all_null_column_without_false_drift() {
        let first = rows_to_batch(
            vec!["trade_date".into(), "volume_ratio".into()],
            vec![vec![Value::from("19901219"), Value::Null]],
            None,
        )
        .unwrap();
        let first_product = strip_partition_key(&first, "trade_date").unwrap();
        assert_eq!(first_product.schema().field(0).data_type(), &DataType::Null);

        let second = rows_to_batch(
            vec!["trade_date".into(), "volume_ratio".into()],
            vec![vec![Value::from("19901220"), Value::from(1.25)]],
            Some(&first_product.schema()),
        )
        .unwrap();
        assert_eq!(
            second
                .schema()
                .field_with_name("volume_ratio")
                .unwrap()
                .data_type(),
            &DataType::Float64
        );

        let mut entry = Map::new();
        set_str(
            &mut entry,
            "schema_hash",
            &schema_hash_of(&first_product.schema()),
        );
        record_partition_schema(
            &mut entry,
            &second,
            "trade_date",
            "daily_basic",
            Some(&first_product.schema()),
        )
        .unwrap();
        let second_product = strip_partition_key(&second, "trade_date").unwrap();
        assert_eq!(
            get_str(&entry, "schema_hash").as_deref(),
            Some(schema_hash_of(&second_product.schema()).as_str())
        );

        let dir = tempfile::tempdir().unwrap();
        let cfg = TushareConfig {
            endpoint: "http://unused".to_string(),
            token: None,
            save_dir: dir.path().to_path_buf(),
            config_path: None,
        };
        write_parquet(
            &partition_file(&cfg.hive_dir(), "daily_basic", "trade_date", "19901219"),
            &first_product,
        )
        .unwrap();
        write_parquet(
            &partition_file(&cfg.hive_dir(), "daily_basic", "trade_date", "19901220"),
            &second_product,
        )
        .unwrap();
        let reference = partition_reference_schema(&cfg, "daily_basic").unwrap();
        assert_eq!(reference, second_product.schema());

        // A force/monthly replay of the old sparse date must use the latest
        // resolved table schema, not regress to that partition's Null type.
        let replay = rows_to_batch(
            vec!["trade_date".into(), "volume_ratio".into()],
            vec![vec![Value::from("19901219"), Value::Null]],
            Some(&reference),
        )
        .unwrap();
        assert_eq!(
            replay
                .schema()
                .field_with_name("volume_ratio")
                .unwrap()
                .data_type(),
            &DataType::Float64
        );
        record_partition_schema(
            &mut entry,
            &replay,
            "trade_date",
            "daily_basic",
            Some(&reference),
        )
        .unwrap();
    }

    #[test]
    fn tushare_partition_schema_promotion_threaded_forward_survives_stale_sparse_file() {
        // Incident 2026-08-16 (report_rc): a newest-first replay promotes the
        // table schema on an older date (max_price Null -> double), but the
        // path-last on-disk file is still the stale sparse one. The run must
        // thread the promoted schema forward in memory; re-reading the
        // reference from disk per unit resurrects the sparse schema, flips
        // the hash back, and falsely trips the drift guard.
        let dir = tempfile::tempdir().unwrap();
        let cfg = TushareConfig {
            endpoint: "http://unused".to_string(),
            token: None,
            save_dir: dir.path().to_path_buf(),
            config_path: None,
        };
        let key = "report_date";

        // On-disk baseline: the newest partition (20260814) is sparse
        // (max_price never observed -> Null).
        let sparse = rows_to_batch(
            vec!["report_date".into(), "max_price".into()],
            vec![vec![Value::from("20260814"), Value::Null]],
            None,
        )
        .unwrap();
        let sparse_product = strip_partition_key(&sparse, key).unwrap();
        write_parquet(
            &partition_file(&cfg.hive_dir(), "report_rc", key, "20260814"),
            &sparse_product,
        )
        .unwrap();

        let mut entry = Map::new();
        set_str(
            &mut entry,
            "schema_hash",
            &schema_hash_of(&sparse_product.schema()),
        );
        let mut current_schema = partition_reference_schema(&cfg, "report_rc");

        // Replay reaches 20260811: max_price observed -> Null -> double
        // promotion, then the promoted product schema advances in memory.
        let promoted = rows_to_batch(
            vec!["report_date".into(), "max_price".into()],
            vec![vec![Value::from("20260811"), Value::from(20.5)]],
            current_schema.as_ref(),
        )
        .unwrap();
        record_partition_schema(
            &mut entry,
            &promoted,
            key,
            "report_rc",
            current_schema.as_ref(),
        )
        .unwrap();
        current_schema = Some(strip_partition_key(&promoted, key).unwrap().schema());
        write_parquet(
            &partition_file(&cfg.hive_dir(), "report_rc", key, "20260811"),
            &strip_partition_key(&promoted, key).unwrap(),
        )
        .unwrap();

        // 20260811 sorts before 20260814, so the path-last on-disk reference
        // is STILL the stale sparse file — the pre-fix per-unit disk re-read
        // would anchor the next unit to it.
        let on_disk = partition_reference_schema(&cfg, "report_rc").unwrap();
        assert_eq!(
            on_disk.field_with_name("max_price").unwrap().data_type(),
            &DataType::Null
        );

        // Replay reaches 20260810 (sparse again): anchored to the threaded
        // promoted schema, the all-null column stays double, the hash does
        // not flip back, and the drift guard stays quiet.
        let next = rows_to_batch(
            vec!["report_date".into(), "max_price".into()],
            vec![vec![Value::from("20260810"), Value::Null]],
            current_schema.as_ref(),
        )
        .unwrap();
        assert_eq!(
            next.schema()
                .field_with_name("max_price")
                .unwrap()
                .data_type(),
            &DataType::Float64
        );
        record_partition_schema(&mut entry, &next, key, "report_rc", current_schema.as_ref())
            .unwrap();
    }

    #[test]
    fn tushare_partition_schema_second_column_promotion_in_same_run_not_falsely_rejected() {
        // Review F-1: the threaded schema must be the partition-key-stripped
        // product schema — the shape state hashes and on-disk part files use.
        // Threading the key-carrying batch schema instead makes every SECOND
        // promotion in a run fail `previous_hash != expected`.
        let key = "report_date";
        let sparse = rows_to_batch(
            vec!["report_date".into(), "max_price".into(), "min_price".into()],
            vec![vec![Value::from("20260814"), Value::Null, Value::Null]],
            None,
        )
        .unwrap();
        let sparse_product = strip_partition_key(&sparse, key).unwrap();
        let mut entry = Map::new();
        set_str(
            &mut entry,
            "schema_hash",
            &schema_hash_of(&sparse_product.schema()),
        );
        let mut current_schema = Some(sparse_product.schema());

        // First promotion: max_price Null -> double.
        let first = rows_to_batch(
            vec!["report_date".into(), "max_price".into(), "min_price".into()],
            vec![vec![
                Value::from("20260811"),
                Value::from(20.5),
                Value::Null,
            ]],
            current_schema.as_ref(),
        )
        .unwrap();
        record_partition_schema(
            &mut entry,
            &first,
            key,
            "report_rc",
            current_schema.as_ref(),
        )
        .unwrap();
        current_schema = Some(strip_partition_key(&first, key).unwrap().schema());
        assert!(
            current_schema
                .as_ref()
                .unwrap()
                .field_with_name(key)
                .is_err()
        );

        // Second promotion in the same run: min_price Null -> double must
        // also pass — previous is now the threaded product schema.
        let second = rows_to_batch(
            vec!["report_date".into(), "max_price".into(), "min_price".into()],
            vec![vec![
                Value::from("20260810"),
                Value::Null,
                Value::from(15.0),
            ]],
            current_schema.as_ref(),
        )
        .unwrap();
        record_partition_schema(
            &mut entry,
            &second,
            key,
            "report_rc",
            current_schema.as_ref(),
        )
        .unwrap();
        let second_product = strip_partition_key(&second, key).unwrap();
        assert_eq!(
            get_str(&entry, "schema_hash").as_deref(),
            Some(schema_hash_of(&second_product.schema()).as_str())
        );
    }

    #[test]
    fn tushare_partition_schema_first_promotion_after_unchanged_unit_not_falsely_rejected() {
        // Review F-1 sub-scenario: a run whose first written unit has no hash
        // change still advances current_schema; a later unit's first legal
        // promotion must not be killed by a key-carrying previous schema.
        let key = "report_date";
        let sparse = rows_to_batch(
            vec!["report_date".into(), "max_price".into()],
            vec![vec![Value::from("20260814"), Value::Null]],
            None,
        )
        .unwrap();
        let sparse_product = strip_partition_key(&sparse, key).unwrap();
        let mut entry = Map::new();
        set_str(
            &mut entry,
            "schema_hash",
            &schema_hash_of(&sparse_product.schema()),
        );
        let mut current_schema = Some(sparse_product.schema());

        // First unit: sparse again — no drift branch, schema_hash unchanged.
        let unchanged = rows_to_batch(
            vec!["report_date".into(), "max_price".into()],
            vec![vec![Value::from("20260813"), Value::Null]],
            current_schema.as_ref(),
        )
        .unwrap();
        record_partition_schema(
            &mut entry,
            &unchanged,
            key,
            "report_rc",
            current_schema.as_ref(),
        )
        .unwrap();
        current_schema = Some(strip_partition_key(&unchanged, key).unwrap().schema());

        // Later unit: the run's first promotion must pass.
        let promoted = rows_to_batch(
            vec!["report_date".into(), "max_price".into()],
            vec![vec![Value::from("20260811"), Value::from(20.5)]],
            current_schema.as_ref(),
        )
        .unwrap();
        record_partition_schema(
            &mut entry,
            &promoted,
            key,
            "report_rc",
            current_schema.as_ref(),
        )
        .unwrap();
        let promoted_product = strip_partition_key(&promoted, key).unwrap();
        assert_eq!(
            get_str(&entry, "schema_hash").as_deref(),
            Some(schema_hash_of(&promoted_product.schema()).as_str())
        );
    }

    #[test]
    fn tushare_partition_schema_rejects_non_null_numeric_type_drift() {
        let integer = rows_to_batch(
            vec!["trade_date".into(), "value".into()],
            vec![vec![Value::from("20240101"), Value::from(1)]],
            None,
        )
        .unwrap();
        let integer_product = strip_partition_key(&integer, "trade_date").unwrap();
        let decimal = rows_to_batch(
            vec!["trade_date".into(), "value".into()],
            vec![vec![Value::from("20240102"), Value::from(1.25)]],
            Some(&integer_product.schema()),
        )
        .unwrap();
        let mut entry = Map::new();
        set_str(
            &mut entry,
            "schema_hash",
            &schema_hash_of(&integer_product.schema()),
        );
        let error = record_partition_schema(
            &mut entry,
            &decimal,
            "trade_date",
            "daily_basic",
            Some(&integer_product.schema()),
        )
        .unwrap_err();
        assert!(error.to_string().contains("schema drift"));
    }

    #[test]
    fn tushare_classify_baseline_and_stale_prune_share_one_pit_chain() {
        let dir = tempfile::tempdir().unwrap();
        let save = dir.path().join("data");
        let cfg = TushareConfig {
            endpoint: "http://example.invalid".to_string(),
            token: None,
            save_dir: save.clone(),
            config_path: None,
        };
        let root = save.join("index_member_all");
        let stale = root.join("l3_801010_SI_Y.parquet");
        let stale_empty = root.join("l3_801020_SI_N.empty");
        let batch = rows_to_batch(
            vec!["index_code".to_string()],
            vec![vec![Value::String("801010.SI".to_string())]],
            None,
        )
        .unwrap();
        write_parquet(&stale, &batch).unwrap();
        std::fs::write(&stale_empty, "").unwrap();

        let spec = lookup("index_member_all").unwrap();
        let mut state = FetchState::default();
        ensure_pit_baseline(&cfg, spec, &mut state).unwrap();
        let removed_at = "20990101T000000000000000Z";
        let source_one = "20260801T000000000000000Z";
        let source_two = "20260802T000000000000000Z";
        assert!(
            !prune_stale_checkpoints(&cfg, spec, &root, &BTreeSet::new(), source_one, removed_at,)
                .unwrap()
        );
        assert!(stale.exists());
        assert!(stale_empty.exists());
        assert!(
            !prune_stale_checkpoints(&cfg, spec, &root, &BTreeSet::new(), source_one, removed_at,)
                .unwrap()
        );
        assert!(stale.exists());
        assert!(stale_empty.exists());
        assert!(
            prune_stale_checkpoints(&cfg, spec, &root, &BTreeSet::new(), source_two, removed_at,)
                .unwrap()
        );

        assert!(!stale.exists());
        assert!(!stale_empty.exists());
        let snapshot = alfars_data::storage::sources::tushare::PitQuery::checkpoint(
            "index_member_all",
            "l3_801010_SI_Y",
            removed_at,
        )
        .unwrap()
        .run(&cfg.save_dir)
        .unwrap()
        .unwrap();
        assert!(snapshot.is_deleted);
    }

    #[test]
    fn tushare_stock_stale_confirmation_refreshes_source_before_pruning() {
        let dir = tempfile::tempdir().unwrap();
        // stock_basic uses three list-status calls; income then issues five
        // report_type calls for the restored stock.
        let (endpoint, server) = spawn_all_tables_server(8, true, None, None);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(cfg.raw_dir());

        // The first supplier observation omitted 000001.SZ, so the prior run
        // left its checkpoint pending stale confirmation.
        write_parquet(
            &full_product(&cfg.hive_dir(), "stock_basic"),
            &rows_to_batch(
                vec!["ts_code".into()],
                vec![vec![Value::String("000002.SZ".into())]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let checkpoint_root = cfg.save_dir.join("income");
        let restored = checkpoint_root.join("000001.SZ.parquet");
        write_parquet(
            &restored,
            &rows_to_batch(vec!["value".into()], vec![vec![Value::from(1)]], None).unwrap(),
        )
        .unwrap();
        let source_one = "20260801T000000000000000Z";
        std::fs::write(
            checkpoint_root.join("000001.SZ.stale-pending"),
            format!("{source_one}\n"),
        )
        .unwrap();
        let mut state = FetchState::default();
        set_str(state.entry("stock_basic"), "last_observed_at", source_one);

        run_target(
            &cfg,
            &client,
            "income",
            &RunOptions {
                incremental: true,
                ..Default::default()
            },
            &mut state,
        )
        .unwrap();
        server.join().unwrap();

        // The independent stock_basic response restored 000001.SZ. The
        // runner must recompute expected units from that new observation and
        // preserve the checkpoint instead of confirming a stale deletion.
        assert_eq!(client.real_calls(), 8);
        assert!(restored.exists());
        assert!(!checkpoint_root.join("000001.SZ.stale-pending").exists());
        assert_eq!(universe_codes_static(&cfg).unwrap(), vec!["000001.SZ"]);
        let snapshot = alfars_data::storage::sources::tushare::PitQuery::checkpoint(
            "income",
            "000001.SZ",
            "20990101T000000000000000Z",
        )
        .unwrap()
        .run(&cfg.save_dir)
        .unwrap()
        .unwrap();
        assert!(!snapshot.is_deleted);
    }

    #[test]
    fn tushare_resolve_names() {
        assert_eq!(resolve_names("all").unwrap().len(), 66);
        assert_eq!(
            resolve_names("market").unwrap(),
            vec!["daily", "adj_factor", "daily_basic"]
        );
        assert_eq!(resolve_names("fina").unwrap().len(), 10);
        assert_eq!(resolve_names("macro").unwrap(), vec!["shibor"]);
        assert_eq!(resolve_names("income").unwrap(), vec!["income"]);
        assert_eq!(
            resolve_names("etf").unwrap(),
            vec![
                "trade_cal",
                "fund_basic",
                "etf_basic",
                "fund_daily",
                "fund_adj",
                "fund_share",
            ]
        );
        assert_eq!(
            resolve_names("commodity").unwrap(),
            vec![
                "trade_cal",
                "fut_basic",
                "fut_daily",
                "fut_mapping",
                "fut_settle",
                "ft_limit",
                "sge_basic",
                "sge_daily",
            ]
        );
        assert_eq!(
            resolve_names("option").unwrap(),
            vec!["trade_cal", "opt_basic", "opt_daily"]
        );
        let stock = resolve_names("stock").unwrap();
        assert_eq!(stock.len(), 51);
        assert!(stock.contains(&"trade_cal") && stock.contains(&"daily"));
        assert!(!stock.contains(&"fund_daily") && !stock.contains(&"fut_daily"));
        assert!(resolve_names("nope").is_err());
    }

    #[test]
    fn tushare_shibor_reenters_after_publish_before_state_commit() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, calls, server) = spawn_tushare_server(vec![shibor_response("1.2300")]);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_min_interval(0.0);
        client.set_raw_dir(cfg.raw_dir());

        // First run publishes raw/current/PIT. Deliberately discard the
        // in-memory state to model interruption before state.save().
        let mut interrupted_state = FetchState::default();
        run_table(
            &cfg,
            &client,
            "shibor",
            &RunOptions::default(),
            &mut interrupted_state,
        )
        .unwrap();
        let product = full_product(&cfg.hive_dir(), "shibor");
        assert_eq!(read_parquet(&product).unwrap().num_rows(), 1);
        assert_eq!(file_count(&cfg.raw_dir().join("shibor")), 1);

        // A clean process with no committed state must recover from the
        // durable product and must not refetch or duplicate current rows.
        let mut recovered_state = FetchState::default();
        run_table(
            &cfg,
            &client,
            "shibor",
            &RunOptions::default(),
            &mut recovered_state,
        )
        .unwrap();
        assert_eq!(read_parquet(&product).unwrap().num_rows(), 1);
        assert_eq!(file_count(&cfg.raw_dir().join("shibor")), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            alfars_data::legacy::research::lake_lock::get_u64(
                recovered_state.tables.get("shibor").unwrap(),
                "rows_total"
            ),
            Some(1)
        );
        server.join().unwrap();
    }

    #[test]
    fn tushare_full_metadata_recovery_preserves_durable_observation_date() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = test_config(dir.path(), "http://unused");
        let spec = lookup("shibor").unwrap();
        let product = full_product(&cfg.hive_dir(), spec.name);
        let observed_at = "20200102T030405000000000Z";
        let batch = rows_to_batch(
            vec!["date".into(), "on".into()],
            vec![vec![Value::String("20200102".into()), Value::from(1.23)]],
            None,
        )
        .unwrap();
        publish_file_versioned(
            &product,
            &cfg.pit_dir(),
            spec.name,
            Path::new("shibor.parquet"),
            observed_at,
            &batch,
        )
        .unwrap();

        let mut entry = Map::new();
        restore_full_metadata(&mut entry, spec, &product, &cfg.pit_dir()).unwrap();
        assert_eq!(get_str(&entry, "last_refresh").as_deref(), Some("20200102"));
        assert_eq!(
            get_str(&entry, "last_observed_at").as_deref(),
            Some(observed_at)
        );

        // Re-reading the same durable product on a later day must not make it
        // look newly fetched.
        set_str(&mut entry, "last_refresh", "20200102");
        restore_full_metadata(&mut entry, spec, &product, &cfg.pit_dir()).unwrap();
        assert_eq!(get_str(&entry, "last_refresh").as_deref(), Some("20200102"));
    }

    #[test]
    fn tushare_cold_full_empty_response_never_publishes_baseline() {
        let dir = tempfile::tempdir().unwrap();
        let response =
            r#"{"code":0,"msg":null,"data":{"fields":["date","on"],"items":[]}}"#.to_string();
        let (endpoint, calls, server) = spawn_tushare_server(vec![response]);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(cfg.raw_dir());
        let mut state = FetchState::default();

        run_target(&cfg, &client, "shibor", &RunOptions::default(), &mut state).unwrap();
        assert!(!full_product(&cfg.hive_dir(), "shibor").exists());
        assert!(!cfg.pit_dir().join("shibor").exists());
        assert!(
            FetchState::load(&cfg.state_path()).unwrap().tables["shibor"]
                .contains_key("pending_run")
        );
        assert_eq!(file_count(&cfg.raw_dir().join("shibor")), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        server.join().unwrap();
    }

    #[test]
    fn tushare_full_force_interruption_with_old_state_resumes_durable_run() {
        let dir = tempfile::tempdir().unwrap();
        let revised = shibor_two_row_response();
        let (endpoint, calls, server) =
            spawn_tushare_server(vec![shibor_response("1.2300"), revised.clone(), revised]);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(cfg.raw_dir());
        let mut state = FetchState::default();

        run_target(&cfg, &client, "shibor", &RunOptions::default(), &mut state).unwrap();
        assert_eq!(
            state::get_u64(state.tables.get("shibor").unwrap(), "rows_total"),
            Some(1)
        );

        let force = RunOptions {
            force: true,
            ..Default::default()
        };
        begin_pending_run(state.entry("shibor"), &force);
        state.save(&cfg.state_path()).unwrap();
        run_table(&cfg, &client, "shibor", &force, &mut state).unwrap();
        assert_eq!(
            read_parquet(&full_product(&cfg.hive_dir(), "shibor"))
                .unwrap()
                .num_rows(),
            2
        );

        // Discard in-memory updates: the durable state still describes the
        // old product but carries the pending force transaction.
        let mut recovered = FetchState::load(&cfg.state_path()).unwrap();
        assert_eq!(
            state::get_u64(recovered.tables.get("shibor").unwrap(), "rows_total"),
            Some(1)
        );
        assert!(recovered.tables["shibor"].contains_key("pending_run"));
        run_target(
            &cfg,
            &client,
            "shibor",
            &RunOptions::default(),
            &mut recovered,
        )
        .unwrap();

        assert_eq!(
            state::get_u64(recovered.tables.get("shibor").unwrap(), "rows_total"),
            Some(2)
        );
        assert!(!recovered.tables["shibor"].contains_key("pending_run"));
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        server.join().unwrap();
    }

    #[test]
    fn tushare_pending_run_restores_options_for_every_registered_table() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("_fetch_state.json");
        let force = RunOptions {
            force: true,
            incremental: true,
            lookback: 19,
            ..Default::default()
        };
        let mut state = FetchState::default();
        for spec in TABLES {
            begin_pending_run(state.entry(spec.name), &force);
        }
        state.save(&path).unwrap();
        let mut recovered = FetchState::load(&path).unwrap();
        for spec in TABLES {
            let options =
                pending_run_options(recovered.entry(spec.name), &RunOptions::default()).unwrap();
            assert!(options.force, "{} lost force generation", spec.name);
            assert!(options.incremental, "{} lost incremental mode", spec.name);
            assert_eq!(options.lookback, 19, "{} lost lookback", spec.name);
        }
    }

    #[test]
    fn tushare_pending_log_only_marks_runs_that_preexisted_invocation() {
        let names = vec!["shibor"];
        let opts = RunOptions {
            incremental: true,
            lookback: 7,
            ..Default::default()
        };
        let mut state = FetchState::default();

        let (preexisting, registered) = prepare_pending_runs(&names, &mut state, &opts);
        assert!(registered);
        assert!(preexisting.is_empty());
        assert!(state.tables["shibor"].contains_key("pending_run"));

        let (preexisting, registered) = prepare_pending_runs(&names, &mut state, &opts);
        assert!(!registered);
        assert_eq!(preexisting, BTreeSet::from(["shibor"]));
    }

    #[test]
    fn tushare_legacy_group_force_registers_unstarted_tables_before_first_api_call() {
        let names = legacy_fixture_names("universe");
        let baseline_calls = names
            .iter()
            .map(|name| full_calls(lookup(name).unwrap(), "20260828").len())
            .sum::<usize>();
        let stock_basic_calls = full_calls(lookup("stock_basic").unwrap(), "20260828").len();
        let interrupted_calls = stock_basic_calls + 1;
        let resume_calls = baseline_calls - stock_basic_calls;
        let dir = tempfile::tempdir().unwrap();

        let (baseline_endpoint, baseline_server) =
            spawn_all_tables_server(baseline_calls, true, None, None);
        let cfg = test_config(dir.path(), &baseline_endpoint);
        let baseline_client = TushareClient::new(&baseline_endpoint, "test-token").unwrap();
        baseline_client.set_raw_dir(cfg.raw_dir());
        let mut state = FetchState::default();
        run_resolved_targets(
            &cfg,
            &baseline_client,
            names.clone(),
            &RunOptions::default(),
            &mut state,
        )
        .unwrap();
        baseline_server.join().unwrap();
        assert_eq!(baseline_client.real_calls(), baseline_calls as u64);

        // stock_basic consumes the first three calls. The fourth successful
        // response deliberately echoes the token, so raw-first publication
        // aborts while entering trade_cal.
        let (failure_endpoint, failure_server) =
            spawn_all_tables_server(interrupted_calls, true, Some(interrupted_calls), None);
        let failure_client = TushareClient::new(&failure_endpoint, "test-token").unwrap();
        failure_client.set_raw_dir(cfg.raw_dir());
        let requested = RunOptions {
            force: true,
            incremental: true,
            lookback: 19,
            ..Default::default()
        };
        assert!(
            run_resolved_targets(&cfg, &failure_client, names.clone(), &requested, &mut state)
                .is_err()
        );
        failure_server.join().unwrap();

        let mut recovered = FetchState::load(&cfg.state_path()).unwrap();
        assert!(!recovered.tables["stock_basic"].contains_key("pending_run"));
        for name in names.iter().copied().skip(1) {
            let pending =
                pending_run_options(recovered.tables.get(name).unwrap(), &RunOptions::default())
                    .unwrap();
            assert!(pending.force, "{name} lost force before it started");
            assert!(pending.incremental, "{name} lost incremental mode");
            assert_eq!(pending.lookback, 19, "{name} lost lookback");
        }

        // A plain group invocation must finish the original force generation.
        // stock_basic already committed, so it skips; every unstarted table
        // still refetches because its durable pending options win.
        let (resume_endpoint, resume_server) =
            spawn_all_tables_server(resume_calls, true, None, None);
        let resume_client = TushareClient::new(&resume_endpoint, "test-token").unwrap();
        resume_client.set_raw_dir(cfg.raw_dir());
        run_resolved_targets(
            &cfg,
            &resume_client,
            names.clone(),
            &RunOptions::default(),
            &mut recovered,
        )
        .unwrap();
        resume_server.join().unwrap();
        assert_eq!(resume_client.real_calls(), resume_calls as u64);
        for name in names {
            assert!(!recovered.tables[name].contains_key("pending_run"));
        }
    }

    #[test]
    fn tushare_shibor_force_rerun_is_current_view_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let body = shibor_response("1.2300");
        let (endpoint, calls, server) = spawn_tushare_server(vec![body.clone(), body]);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_min_interval(0.0);
        client.set_raw_dir(cfg.raw_dir());
        let mut state = FetchState::default();

        run_table(&cfg, &client, "shibor", &RunOptions::default(), &mut state).unwrap();
        run_table(
            &cfg,
            &client,
            "shibor",
            &RunOptions {
                force: true,
                ..Default::default()
            },
            &mut state,
        )
        .unwrap();

        let product = full_product(&cfg.hive_dir(), "shibor");
        assert_eq!(read_parquet(&product).unwrap().num_rows(), 1);
        assert_eq!(
            alfars_data::legacy::research::lake_lock::get_u64(
                state.tables.get("shibor").unwrap(),
                "rows_total"
            ),
            Some(1)
        );
        assert_eq!(file_count(&cfg.raw_dir().join("shibor")), 2);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        server.join().unwrap();
    }

    #[test]
    fn tushare_shibor_raw_only_never_mutates_current_pit_or_state() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, calls, server) = spawn_tushare_server(vec![shibor_response("1.2300")]);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_min_interval(0.0);
        client.set_raw_dir(cfg.raw_dir());
        let product = full_product(&cfg.hive_dir(), "shibor");
        write_parquet(
            &product,
            &rows_to_batch(
                vec!["date".into(), "on".into()],
                vec![vec![Value::String("20260814".into()), Value::from(9.0)]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let mut state = FetchState::default();

        run_table(
            &cfg,
            &client,
            "shibor",
            &RunOptions {
                raw_only: true,
                ..Default::default()
            },
            &mut state,
        )
        .unwrap();

        let current = read_parquet(&product).unwrap();
        let on = current
            .column_by_name("on")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();
        assert_eq!(current.num_rows(), 1);
        assert_eq!(on.value(0), 9.0);
        assert_eq!(file_count(&cfg.raw_dir().join("shibor")), 1);
        assert_eq!(file_count(&cfg.pit_dir().join("shibor")), 0);
        assert!(state.tables.is_empty());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        server.join().unwrap();
    }

    #[test]
    fn tushare_raw_archive_failure_aborts_date_runner_before_derived_write() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(1, true, None, None);
        let cfg = test_config(dir.path(), &endpoint);
        let calendar = rows_to_batch(
            vec!["cal_date".into(), "is_open".into()],
            vec![vec![Value::String("20240820".into()), Value::from(1)]],
            None,
        )
        .unwrap();
        write_parquet(&full_product(&cfg.hive_dir(), "trade_cal"), &calendar).unwrap();

        let occupied = dir.path().join("raw-is-a-file");
        std::fs::write(&occupied, b"not a directory").unwrap();
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(occupied);
        let mut state = FetchState::default();

        let error =
            run_target(&cfg, &client, "daily", &RunOptions::default(), &mut state).unwrap_err();
        assert!(error.to_string().contains("raw archive error"));
        assert!(!cfg.hive_dir().join("daily").exists());
        assert!(!cfg.pit_dir().join("daily").exists());
        let durable = FetchState::load(&cfg.state_path()).unwrap();
        assert!(durable.tables["daily"].contains_key("pending_run"));
        assert_eq!(client.real_calls(), 1);
        server.join().unwrap();
    }

    #[test]
    fn tushare_index_weight_probe_raw_failure_aborts_before_publication() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(1, true, Some(1), None);
        let cfg = test_config(dir.path(), &endpoint);
        write_parquet(
            &full_product(&cfg.hive_dir(), "index_basic"),
            &rows_to_batch(
                vec!["ts_code".into()],
                vec![
                    vec![Value::String("000000.SH".into())],
                    vec![Value::String("000001.SH".into())],
                ],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        write_parquet(
            &full_product(&cfg.hive_dir(), "trade_cal"),
            &rows_to_batch(
                vec!["cal_date".into(), "is_open".into()],
                vec![vec![Value::String("20260814".into()), Value::from(1)]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let checkpoint = cfg.save_dir.join("index_weight/000000.SH.parquet");
        write_parquet(
            &checkpoint,
            &rows_to_batch(
                vec!["index_code".into(), "trade_date".into(), "weight".into()],
                vec![vec![
                    Value::String("000000.SH".into()),
                    Value::String("20260814".into()),
                    Value::from(1.0),
                ]],
                None,
            )
            .unwrap(),
        )
        .unwrap();

        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(cfg.raw_dir());
        let mut state = FetchState::default();
        let error = run_target(
            &cfg,
            &client,
            "index_weight",
            &RunOptions::default(),
            &mut state,
        )
        .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<TushareError>(),
            Some(TushareError::Raw(_))
        ));
        assert!(!error.to_string().contains("test-token"));
        assert!(!cfg.save_dir.join("index_weight/000001.SH.parquet").exists());
        assert!(!cfg.hive_dir().join("index_weight").exists());
        assert!(!cfg.raw_dir().join("index_weight").exists());
        assert!(
            FetchState::load(&cfg.state_path()).unwrap().tables["index_weight"]
                .contains_key("pending_run")
        );
        assert_eq!(client.real_calls(), 1);
        server.join().unwrap();
    }

    #[test]
    fn tushare_raw_only_legacy_manifest_bootstraps_prerequisites_in_memory() {
        const EXPECTED_CALLS: usize = 61; // trade_cal covers both SSE and SZSE
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(EXPECTED_CALLS, false, None, None);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(cfg.raw_dir());
        let mut state = FetchState::default();

        run_resolved_targets(
            &cfg,
            &client,
            legacy_fixture_names("all"),
            &RunOptions {
                raw_only: true,
                ..Default::default()
            },
            &mut state,
        )
        .unwrap();

        server.join().unwrap();
        assert_eq!(client.real_calls(), EXPECTED_CALLS as u64);
        assert_eq!(
            std::fs::read_dir(cfg.raw_dir()).unwrap().count(),
            legacy_fixture_names("all")
                .iter()
                .map(|name| lookup(name).unwrap().api_name())
                .collect::<BTreeSet<_>>()
                .len()
        );
        assert!(!cfg.hive_dir().exists());
        assert!(!cfg.pit_dir().exists());
        assert!(!cfg.state_path().exists());
        assert!(state.tables.is_empty());
    }

    #[test]
    fn tushare_raw_only_all_rejects_empty_stock_prerequisite() {
        const STOCK_BASIC_CALLS: usize = 3;
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) =
            spawn_all_tables_server(STOCK_BASIC_CALLS, false, None, Some("stock_basic"));
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(cfg.raw_dir());
        let mut state = FetchState::default();

        let error = run_target(
            &cfg,
            &client,
            "all",
            &RunOptions {
                raw_only: true,
                ..Default::default()
            },
            &mut state,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("raw-only full response is empty")
        );
        server.join().unwrap();
        assert_eq!(client.real_calls(), STOCK_BASIC_CALLS as u64);
        assert_eq!(file_count(&cfg.raw_dir().join("stock_basic")), 3);
        assert!(!cfg.hive_dir().exists());
        assert!(!cfg.pit_dir().exists());
        assert!(!cfg.state_path().exists());
        assert!(state.tables.is_empty());
    }

    #[test]
    fn tushare_legacy_manifest_full_rerun_is_idempotent() {
        // 61 baseline calls + 4 extra report_type calls for each of the three
        // consolidated statement tables (income/balancesheet/cashflow).
        const EXPECTED_CALLS: usize = 73; // trade_cal covers both SSE and SZSE
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(EXPECTED_CALLS, true, None, None);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        let mut state = FetchState::default();

        run_resolved_targets(
            &cfg,
            &client,
            legacy_fixture_names("all"),
            &RunOptions::default(),
            &mut state,
        )
        .unwrap();
        server.join().unwrap();
        assert_eq!(client.real_calls(), EXPECTED_CALLS as u64);
        for name in legacy_fixture_names("all") {
            assert!(
                state.tables.contains_key(name),
                "{} missing committed state",
                name
            );
            assert!(
                !state.tables[name].contains_key("pending_run"),
                "{} left a pending generation",
                name
            );
        }

        // No server remains. Any accidental refetch would increment
        // real_calls and eventually fail; a complete rerun must be local-only.
        run_resolved_targets(
            &cfg,
            &client,
            legacy_fixture_names("all"),
            &RunOptions::default(),
            &mut state,
        )
        .unwrap();
        assert_eq!(client.real_calls(), EXPECTED_CALLS as u64);
        assert_eq!(
            FetchState::load(&cfg.state_path()).unwrap().tables.len(),
            50 // CR-113 adds CSI 300 prices
        );
    }

    #[test]
    fn tushare_full_due_logic() {
        let mut e = Map::new();
        set_str(&mut e, "last_refresh", "20260813");
        assert!(!full_due(&e, "trade_cal", "20260813"));
        assert!(full_due(&e, "trade_cal", "20260814"));
        assert!(!full_due(&e, "index_basic", "20260813"));
        assert!(full_due(&e, "index_basic", "20260816"));
        assert!(!full_due(&e, "index_basic", "20260817"));
    }

    /// reject-2 F3: non-incremental full fetch must fire when the product is
    /// MISSING (new bootstrap), skip when present; --force always fires.
    #[test]
    fn tushare_full_should_fetch_gate() {
        let mut e = Map::new();
        assert!(full_should_fetch(
            &RunOptions::default(),
            &e,
            "stock_basic",
            false,
            "20260814"
        ));
        assert!(!full_should_fetch(
            &RunOptions::default(),
            &e,
            "stock_basic",
            true,
            "20260814"
        ));
        let force = RunOptions {
            force: true,
            ..Default::default()
        };
        assert!(full_should_fetch(
            &force,
            &e,
            "stock_basic",
            true,
            "20260814"
        ));
        // incremental daily: stale -> fetch; fresh -> skip
        let inc = RunOptions {
            incremental: true,
            ..Default::default()
        };
        set_str(&mut e, "last_refresh", "20260813");
        assert!(full_should_fetch(&inc, &e, "trade_cal", true, "20260814"));
        assert!(!full_should_fetch(&inc, &e, "trade_cal", true, "20260813"));
        // incremental weekly: only Sunday refreshes
        set_str(&mut e, "last_refresh", "20260807");
        assert!(full_should_fetch(
            &inc,
            &e,
            "index_basic",
            false,
            "20260813"
        ));
        assert!(!full_should_fetch(
            &inc,
            &e,
            "index_basic",
            true,
            "20260813"
        ));
        assert!(full_should_fetch(&inc, &e, "index_basic", true, "20260816"));
        // ISO-form legacy state (reject-2 F4 aux) must be tolerated
        set_str(&mut e, "last_refresh", "2026-08-13");
        assert!(full_should_fetch(&inc, &e, "trade_cal", true, "20260814"));
    }

    /// reject-2 F4: compact is a pure function of shards — a second compact
    /// on identical shards must NOT double the hive row count.
    #[test]
    fn tushare_compact_shards_is_idempotent() {
        use crate::ingest::tushare::hive_write::{count_rows_tree, rows_to_batch};
        use alfars_data::legacy::research::lake_lock::FetchState;
        use alfars_data::storage::sources::tushare::hive::write_parquet;
        let dir = tempfile::tempdir().unwrap();
        let save = dir.path().join("data");
        let cfg = TushareConfig {
            endpoint: "http://unused".to_string(),
            token: None,
            save_dir: save.clone(),
            config_path: None,
        };
        let spec = lookup("income").unwrap();
        let shard_dir = save.join("income");
        std::fs::create_dir_all(&shard_dir).unwrap();
        let fields = vec![
            "ts_code".to_string(),
            "end_date".to_string(),
            "total_assets".to_string(),
        ];
        let rows_a = vec![
            vec![
                Value::String("000001.SZ".into()),
                Value::String("20231231".into()),
                Value::Number(100.into()),
            ],
            vec![
                Value::String("000002.SZ".into()),
                Value::String("20231231".into()),
                Value::Number(200.into()),
            ],
        ];
        let rows_b = vec![
            vec![
                Value::String("000003.SZ".into()),
                Value::String("20231231".into()),
                Value::Number(300.into()),
            ],
            vec![
                Value::String("000003.SZ".into()),
                Value::String("20240630".into()),
                Value::Number(400.into()),
            ],
        ];
        write_parquet(
            &shard_dir.join("a.parquet"),
            &rows_to_batch(fields.clone(), rows_a, None).unwrap(),
        )
        .unwrap();
        write_parquet(
            &shard_dir.join("b.parquet"),
            &rows_to_batch(fields, rows_b, None).unwrap(),
        )
        .unwrap();
        let mut state = FetchState::default();
        compact_shards_to_hive(&cfg, spec, &mut state).unwrap();
        let first = count_rows_tree(&save.join("hive/income")).unwrap();
        assert_eq!(first, 4);
        compact_shards_to_hive(&cfg, spec, &mut state).unwrap();
        let second = count_rows_tree(&save.join("hive/income")).unwrap();
        assert_eq!(
            first, second,
            "rerun compact must be idempotent (reject-2 F4)"
        );
        assert_eq!(
            alfars_data::legacy::research::lake_lock::get_u64(
                state.tables.get("income").unwrap(),
                "rows_total"
            ),
            Some(4)
        );
        let parts = walkdir_parquet(&save.join("hive/income"));
        let schema = read_schema(&parts[0]).unwrap();
        assert!(
            schema.index_of("end_date").is_err(),
            "hive partition key must live only in the directory path"
        );
        let entry = state.tables.get("income").unwrap();
        assert_eq!(
            alfars_data::legacy::research::lake_lock::get_str(entry, "schema_hash").as_deref(),
            Some(schema_hash_of(&schema).as_str())
        );
        assert!(
            alfars_data::legacy::research::lake_lock::get_str(entry, "last_full_refresh").is_none()
        );
    }

    #[test]
    #[ignore = "requires the repository-local real Tushare stk_holdernumber checkpoint corpus"]
    fn tushare_stk_holdernumber_real_corpus_compaction() {
        use alfars_data::legacy::research::lake_lock::get_u64;

        const TABLE: &str = "stk_holdernumber";
        const KEY: &str = "ann_date";
        const EXPECTED_SHARDS: usize = 5_591;
        const EXPECTED_EMPTY: usize = 295;
        const EXPECTED_ROWS: u64 = 570_382;
        const EXPECTED_YYYYMMDD: u64 = 562_230;
        const EXPECTED_TIMESTAMPS: u64 = 8_152;
        const TRIGGER: &str = "2025-05-12 15:09:08";
        const TRIGGER_DAY: &str = "20250512";

        fn strict_day(value: &str) -> Option<String> {
            if value.len() == 8
                && value.bytes().all(|byte| byte.is_ascii_digit())
                && chrono::NaiveDate::parse_from_str(value, "%Y%m%d").is_ok()
            {
                Some(value.to_string())
            } else {
                None
            }
        }

        fn strict_timestamp_day(value: &str) -> Option<String> {
            let bytes = value.as_bytes();
            if value.len() != 19
                || !bytes.iter().enumerate().all(|(index, byte)| match index {
                    4 | 7 => *byte == b'-',
                    10 => *byte == b' ',
                    13 | 16 => *byte == b':',
                    _ => byte.is_ascii_digit(),
                })
            {
                return None;
            }
            chrono::NaiveDateTime::parse_from_str(value, "%Y-%m-%d %H:%M:%S")
                .ok()
                .map(|timestamp| timestamp.date().format("%Y%m%d").to_string())
        }

        let authority =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(".data/tushare/stk_holdernumber");
        assert!(
            authority.is_dir(),
            "real checkpoint authority is required at {}",
            authority.display()
        );
        let mut parquet_files = Vec::new();
        let mut empty_files = Vec::new();
        for entry in std::fs::read_dir(&authority).expect("read real checkpoint authority") {
            let entry = entry.expect("read real checkpoint entry");
            let path = entry.path();
            assert!(
                entry
                    .file_type()
                    .expect("read checkpoint file type")
                    .is_file(),
                "unexpected non-file checkpoint entry {}",
                path.display()
            );
            match path.extension().and_then(|extension| extension.to_str()) {
                Some("parquet") => parquet_files.push(path),
                Some("empty") => empty_files.push(path),
                extension => panic!(
                    "unexpected checkpoint extension {extension:?} at {}",
                    path.display()
                ),
            }
        }
        parquet_files.sort();
        empty_files.sort();
        assert_eq!(parquet_files.len(), EXPECTED_SHARDS);
        assert_eq!(empty_files.len(), EXPECTED_EMPTY);

        let mut expected_rows_by_day: BTreeMap<String, u64> = BTreeMap::new();
        let mut yyyymmdd_rows = 0u64;
        let mut timestamp_rows = 0u64;
        let mut source_rows = 0u64;
        let mut saw_trigger = false;
        for path in &parquet_files {
            let batch = read_parquet(path).expect("read real checkpoint shard");
            let column = batch
                .column_by_name(KEY)
                .expect("real checkpoint shard has ann_date");
            let cast = arrow::compute::cast(column.as_ref(), &DataType::Utf8)
                .expect("cast real ann_date through the production Arrow seam");
            let values = cast
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("ann_date cast is Utf8");
            for row in 0..values.len() {
                assert!(!values.is_null(row), "real ann_date must be non-null");
                let value = values.value(row);
                let day = if let Some(day) = strict_day(value) {
                    yyyymmdd_rows += 1;
                    day
                } else if let Some(day) = strict_timestamp_day(value) {
                    timestamp_rows += 1;
                    saw_trigger |= value == TRIGGER;
                    day
                } else {
                    panic!("unexpected real ann_date value {value:?}")
                };
                assert_eq!(
                    canonical_partition_value(KEY, value)
                        .expect("production canonicalization accepts real ann_date"),
                    day
                );
                *expected_rows_by_day.entry(day).or_default() += 1;
                source_rows += 1;
            }
        }
        assert_eq!(source_rows, EXPECTED_ROWS);
        assert_eq!(yyyymmdd_rows, EXPECTED_YYYYMMDD);
        assert_eq!(timestamp_rows, EXPECTED_TIMESTAMPS);
        assert!(
            saw_trigger,
            "the retained Windows-failure literal must exist"
        );

        let directory = tempfile::tempdir().expect("create real-corpus staging directory");
        let cfg = TushareConfig {
            endpoint: "http://unused".to_string(),
            token: None,
            save_dir: directory.path().join("data"),
            config_path: None,
        };
        let staged_checkpoints = cfg.save_dir.join(TABLE);
        std::fs::create_dir_all(&staged_checkpoints)
            .expect("create isolated checkpoint staging directory");
        for source in parquet_files.iter().chain(&empty_files) {
            let destination = staged_checkpoints.join(
                source
                    .file_name()
                    .expect("real checkpoint has one file name"),
            );
            let copied = std::fs::copy(source, &destination)
                .expect("copy immutable checkpoint into isolated staging");
            assert_eq!(
                copied,
                source.metadata().expect("stat real checkpoint").len()
            );
        }

        let mut state = FetchState::default();
        compact_shards_to_hive(&cfg, lookup(TABLE).unwrap(), &mut state)
            .expect("compact the complete real checkpoint corpus");

        let table_root = cfg.hive_dir().join(TABLE);
        let mut actual_rows_by_day = BTreeMap::new();
        for path in walkdir_parquet(&table_root) {
            let relative = path
                .strip_prefix(&table_root)
                .expect("derived product stays under its table root");
            let mut components = relative.components();
            let (
                Some(std::path::Component::Normal(partition)),
                Some(std::path::Component::Normal(file)),
            ) = (components.next(), components.next())
            else {
                panic!("unexpected derived partition path {}", relative.display())
            };
            assert!(components.next().is_none());
            let partition = partition.to_str().expect("partition directory is UTF-8");
            let file = file.to_str().expect("partition file is UTF-8");
            let day = partition
                .strip_prefix("ann_date=")
                .expect("derived directory uses the approved partition key");
            assert_eq!(file, format!("{day}.parquet"));
            chrono::NaiveDate::parse_from_str(day, "%Y%m%d")
                .expect("derived partition value is a strict Gregorian date");
            let schema = read_schema(&path).expect("read derived partition schema");
            assert!(schema.index_of(KEY).is_err());
            assert!(
                actual_rows_by_day
                    .insert(
                        day.to_string(),
                        count_rows(&path).expect("count derived partition rows"),
                    )
                    .is_none(),
                "one canonical file per day"
            );
        }
        assert_eq!(actual_rows_by_day, expected_rows_by_day);
        assert_eq!(count_rows_tree(&table_root).unwrap(), EXPECTED_ROWS);
        let entry = state.tables.get(TABLE).expect("compaction state entry");
        assert_eq!(get_u64(entry, "rows_total"), Some(EXPECTED_ROWS));
        assert_eq!(
            get_u64(entry, "partitions_total"),
            Some(actual_rows_by_day.len() as u64)
        );

        for root in [cfg.hive_dir(), cfg.pit_dir()] {
            for path in walkdir_parquet(&root) {
                for component in path
                    .strip_prefix(&root)
                    .expect("derived product stays under its owner root")
                    .components()
                {
                    let std::path::Component::Normal(component) = component else {
                        panic!("non-normal derived path component")
                    };
                    assert!(
                        !component.to_string_lossy().contains(':'),
                        "derived path must be Windows-portable: {}",
                        path.display()
                    );
                }
            }
        }

        let cutoff = get_str(entry, "last_observed_at").expect("compaction observation time");
        let timestamp_query = alfars_data::storage::sources::tushare::PitQuery::partition(
            TABLE, KEY, TRIGGER, &cutoff,
        )
        .unwrap();
        let canonical_query = alfars_data::storage::sources::tushare::PitQuery::partition(
            TABLE,
            KEY,
            TRIGGER_DAY,
            &cutoff,
        )
        .unwrap();
        let expected_logical = PathBuf::from("ann_date=20250512/20250512.parquet");
        assert_eq!(timestamp_query.logical_path(), expected_logical);
        assert_eq!(canonical_query.logical_path(), expected_logical);
        let timestamp_snapshot = timestamp_query
            .run(&cfg.save_dir)
            .unwrap()
            .expect("timestamp-form PIT query resolves");
        let canonical_snapshot = canonical_query
            .run(&cfg.save_dir)
            .unwrap()
            .expect("canonical PIT query resolves");
        assert!(!timestamp_snapshot.is_deleted);
        assert!(!canonical_snapshot.is_deleted);
        assert_eq!(timestamp_snapshot.batch, canonical_snapshot.batch);
        let current = read_parquet(
            &checked_partition_file(&cfg.hive_dir(), TABLE, KEY, TRIGGER_DAY).unwrap(),
        )
        .unwrap();
        assert_eq!(timestamp_snapshot.batch, current);
        assert_eq!(current.num_rows() as u64, expected_rows_by_day[TRIGGER_DAY]);
        assert!(current.schema().index_of(KEY).is_err());

        assert!(partition_layout_is_canonical(&table_root, KEY).unwrap());
        let foreign = table_root.join("foreign-entry");
        std::fs::create_dir(&foreign).expect("create foreign derived entry in isolated tree");
        assert!(!partition_layout_is_canonical(&table_root, KEY).unwrap());
        let error = ensure_pit_baseline(&cfg, lookup(TABLE).unwrap(), &mut state).unwrap_err();
        assert!(error.to_string().contains("run the explicit migration"));
        std::fs::remove_dir(&foreign).expect("remove isolated foreign derived entry");
    }

    #[test]
    fn tushare_compact_stock_shard_does_not_collide_with_partition_filename() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = test_config(dir.path(), "http://unused");
        let spec = lookup("stock_company").unwrap();
        let shard = cfg.save_dir.join("stock_company/000001.SZ.parquet");
        let batch = rows_to_batch(
            vec!["ts_code".into(), "chairman".into()],
            vec![vec![
                Value::String("000001.SZ".into()),
                Value::String("source row".into()),
            ]],
            None,
        )
        .unwrap();
        write_parquet(&shard, &batch).unwrap();

        let mut state = FetchState::default();
        compact_shards_to_hive(&cfg, spec, &mut state).unwrap();
        let product = partition_file(&cfg.hive_dir(), "stock_company", "ts_code", "000001.SZ");
        assert!(product.exists());
        assert_eq!(read_parquet(&product).unwrap().num_rows(), 1);
    }

    #[test]
    fn tushare_index_window_replaces_existing_rows() {
        let fields = vec!["trade_date".to_string(), "close".to_string()];
        let existing = rows_to_batch(
            fields.clone(),
            vec![
                vec![Value::String("20260812".into()), Value::Number(1.into())],
                vec![Value::String("20260813".into()), Value::Number(2.into())],
            ],
            None,
        )
        .unwrap();
        let incoming = rows_to_batch(
            fields,
            vec![
                vec![Value::String("20260813".into()), Value::Number(20.into())],
                vec![Value::String("20260814".into()), Value::Number(30.into())],
            ],
            Some(&existing.schema()),
        )
        .unwrap();
        let merged = replace_index_window(Some(&existing), Some(&incoming), "20260813", "20260814")
            .unwrap()
            .unwrap();
        assert_eq!(merged.num_rows(), 3);
        assert_eq!(
            index_trade_dates(&merged).unwrap(),
            vec!["20260812", "20260813", "20260814"]
        );
    }

    #[test]
    fn tushare_index_first_empty_observation_does_not_publish_checkpoint() {
        const INDEX_CODES: usize = 6;
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) =
            spawn_all_tables_server(INDEX_CODES, true, None, Some("index_dailybasic"));
        let cfg = test_config(dir.path(), &endpoint);
        write_parquet(
            &full_product(&cfg.hive_dir(), "trade_cal"),
            &rows_to_batch(
                vec!["cal_date".into(), "is_open".into()],
                vec![vec![Value::String("20260814".into()), Value::from(1)]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(cfg.raw_dir());
        let mut state = FetchState::default();

        run_target(
            &cfg,
            &client,
            "index_dailybasic",
            &RunOptions::default(),
            &mut state,
        )
        .unwrap();
        server.join().unwrap();
        assert_eq!(client.real_calls(), INDEX_CODES as u64);
        assert!(walkdir_parquet(&cfg.save_dir.join("index_dailybasic")).is_empty());
        assert_eq!(
            std::fs::read_dir(cfg.save_dir.join("index_dailybasic"))
                .unwrap()
                .count(),
            0
        );
        assert!(!cfg.hive_dir().join("index_dailybasic").exists());
        assert!(!cfg.pit_dir().join("index_dailybasic").exists());
        let durable = FetchState::load(&cfg.state_path()).unwrap();
        assert!(durable.tables["index_dailybasic"].contains_key("pending_run"));
        for instance in instances(durable.tables.get("index_dailybasic").unwrap()).values() {
            assert_eq!(
                get_str_list(instance.as_object().unwrap(), "empty_dates"),
                vec!["20260814"]
            );
        }
    }

    #[test]
    fn tushare_report_state_does_not_advance_after_failure() {
        let mut entry = Map::new();
        set_str(&mut entry, "merged_until", "20260807");
        update_report_state(
            &mut entry,
            "20260807",
            "20260814",
            true,
            &["20260813".to_string()],
            &[],
        );
        assert_eq!(get_str(&entry, "merged_until").as_deref(), Some("20260807"));
    }

    #[test]
    fn tushare_report_force_overrides_incremental_window() {
        let mut entry = Map::new();
        set_str(&mut entry, "merged_until", "20260814");
        let spec = lookup("report_rc").unwrap();
        let opts = RunOptions {
            force: true,
            incremental: true,
            lookback: 7,
            ..Default::default()
        };
        assert_eq!(report_window_start(spec, &entry, &opts), "20100101");

        let incremental = RunOptions {
            incremental: true,
            lookback: 7,
            ..Default::default()
        };
        assert_eq!(report_window_start(spec, &entry, &incremental), "20260808");
    }

    #[test]
    fn tushare_report_quota_is_python_compatible() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("_report_rc_state.json");
        save_report_quota(&path, "2026-08-14", 17).unwrap();
        assert_eq!(load_report_quota(&path, "2026-08-14").unwrap(), 17);
        assert_eq!(load_report_quota(&path, "2026-08-15").unwrap(), 0);
        let value: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        assert_eq!(
            value,
            serde_json::json!({"date": "2026-08-14", "calls": 17})
        );
    }

    #[test]
    fn tushare_backup_listing_batch_wire_shape_synthetic() {
        // Synthetic representation/shape contract test for `backup_listing_batch`.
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
}
