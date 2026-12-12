//! PIT baseline seeding, full-table runner, prerequisite bootstrap, and
//! calendar/universe readers (Depth 1 of `fetch/`).
//!
//! Hosting `run_full` and `bootstrap_full_prerequisite` here keeps the `fetch/`
//! module graph strictly acyclic (`dispatch` never needs to be imported by
//! prerequisite helpers).

use super::state::{RunOptions, finish_tracked_table, pending_run_options, prepare_pending_runs};
use crate::ingest::tushare::client::{DEFAULT_SLEEP, TableData, TushareClient};
use crate::ingest::tushare::config::TushareConfig;
use crate::ingest::tushare::hive_write::{
    archive_table_change_set, partition_layout_is_canonical, read_schema, rows_to_batch,
    schema_hash_of, seed_observed_empty_version, walkdir_parquet,
};
use crate::ingest::tushare::state::{
    self as tstate, WritableFetchState, get_bool, get_str, log_fail, set_bool, set_str, set_u64,
};
use crate::ingest::tushare::table::{
    FullRefreshSchedule, TableKind, TableSpec, full_calls, lookup, partition_key,
};
use alfars_data::storage::sources::tushare::hive::{
    checked_join_component, checkpoint_logical_path, count_rows, full_logical_path, full_product,
    latest_pit_observed_at, pit_observed_at, publish_file_versioned, read_parquet,
    seed_current_version, validate_date_component, validate_path_component,
};
use anyhow::{Context, Result, bail};
use arrow::array::{Array, StringArray};
use arrow::compute;
use arrow::datatypes::DataType;
use chrono::{Datelike, NaiveDate, Weekday};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

pub(super) fn ensure_checkpoint_pit_baseline(
    cfg: &TushareConfig,
    spec: &TableSpec,
    state: &mut WritableFetchState,
) -> Result<()> {
    if !matches!(
        spec.kind,
        TableKind::Index | TableKind::Stock | TableKind::IndexWeight | TableKind::Classify
    ) {
        return Ok(());
    }
    let observed_at = if spec.name == "index_member" {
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

pub(super) fn ensure_pit_baseline(
    cfg: &TushareConfig,
    spec: &TableSpec,
    state: &mut WritableFetchState,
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
// Full-table runner & tracked prerequisite bootstrap
// ---------------------------------------------------------------------------

pub(super) fn run_full(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    opts: &RunOptions,
    state: &mut WritableFetchState,
) -> Result<bool> {
    let today = tstate::today_yyyymmdd();
    let out = full_product(&cfg.hive_dir(), spec.name)?;
    let entry = state.entry(spec.name);
    if !full_should_fetch(opts, entry, spec, out.exists(), &today) {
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
    let schedule = spec.refresh_schedule.unwrap_or(FullRefreshSchedule::Weekly);
    set_str(entry, "kind", "full");
    set_str(entry, "refresh_schedule", schedule.as_str());
    set_str(entry, "last_refresh", &today);
    set_str(entry, "schema_hash", &schema_hash_of(&batch.schema()));
    set_str(entry, "schema_hash_base", "product_file_schema");
    set_str(entry, "pit_policy", "immutable_partition_snapshots");
    set_str(entry, "last_observed_at", &observed_at);
    set_u64(entry, "rows_total", rows);
    tracing::info!("[{}] DONE -> {} ({} rows)", spec.name, out.display(), rows);
    Ok(true)
}

pub(super) fn bootstrap_full_prerequisite(
    cfg: &TushareConfig,
    client: &TushareClient,
    name: &'static str,
    opts: &RunOptions,
    state: &mut WritableFetchState,
) -> Result<()> {
    let spec = lookup(name).with_context(|| format!("unknown prerequisite table {name}"))?;
    if spec.kind != TableKind::Full {
        bail!("prerequisite {name} is not a Full table");
    }
    let (preexisting, registered) = prepare_pending_runs(&[name], state, opts);
    if registered {
        state.save(&cfg.state_path())?;
    }
    let mut table_opts = opts.clone();
    if let Some(pending) = pending_run_options(state.entry(name), opts) {
        if preexisting.contains(name) {
            tracing::warn!("[{name}] resuming durable pending run");
        }
        table_opts = pending;
    }
    let prev_interval = client.min_interval()?;
    client.set_min_interval(spec.min_interval.unwrap_or(DEFAULT_SLEEP))?;
    let outcome = (|| -> Result<bool> {
        ensure_pit_baseline(cfg, spec, state)?;
        run_full(cfg, client, spec, &table_opts, state)
    })();
    client.set_min_interval(prev_interval)?;
    let complete = outcome?;
    set_bool(state.entry(name), "last_run_complete", complete);
    finish_tracked_table(cfg, state, name)
}

fn restore_full_metadata(
    entry: &mut Map<String, Value>,
    spec: &TableSpec,
    product: &Path,
    pit: &Path,
) -> Result<()> {
    let schema = read_schema(product)?;
    let schedule = spec.refresh_schedule.unwrap_or(FullRefreshSchedule::Weekly);
    set_str(entry, "kind", "full");
    set_str(entry, "refresh_schedule", schedule.as_str());
    set_str(entry, "schema_hash", &schema_hash_of(&schema));
    set_str(entry, "schema_hash_base", "product_file_schema");
    set_u64(entry, "rows_total", count_rows(product)?);
    let logical = full_logical_path(spec.name)?;
    if let Some(observed_at) = latest_pit_observed_at(pit, spec.name, &logical)? {
        if get_str(entry, "last_observed_at").as_deref() != Some(observed_at.as_str())
            && let Some(observed_date) = observed_at.get(..8)
        {
            set_str(entry, "last_refresh", observed_date);
        }
        set_str(entry, "last_observed_at", &observed_at);
    }
    Ok(())
}

/// Fetch gate for full tables: non-incremental fetches only when the product is
/// MISSING; incremental follows the `TableSpec::refresh_schedule`; `--force`
/// always fetches.
fn full_should_fetch(
    opts: &RunOptions,
    entry: &Map<String, Value>,
    spec: &TableSpec,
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
        full_due(entry, spec, today)
    } else {
        false
    }
}

fn full_due(entry: &Map<String, Value>, spec: &TableSpec, today: &str) -> bool {
    let Some(schedule) = spec.refresh_schedule else {
        return true;
    };
    let last = tstate::norm_yyyymmdd(&get_str(entry, "last_refresh").unwrap_or_default());
    match schedule {
        FullRefreshSchedule::Daily => last != today,
        FullRefreshSchedule::Weekly => NaiveDate::parse_from_str(today, "%Y%m%d")
            .map(|date| date.weekday() == Weekday::Sun && last != today)
            .unwrap_or(false),
    }
}

// ---------------------------------------------------------------------------
// Universe & calendar prerequisite readers
// ---------------------------------------------------------------------------

pub(super) fn universe_codes(
    cfg: &TushareConfig,
    client: &TushareClient,
    state: &mut WritableFetchState,
) -> Result<Vec<String>> {
    let hive_f = full_product(&cfg.hive_dir(), "stock_basic")?;
    let flat_f = cfg.save_dir.join("stock_basic.parquet");
    let path = if hive_f.exists() {
        hive_f
    } else if flat_f.exists() {
        flat_f
    } else {
        tracing::info!("[bootstrap] stock_basic missing -> fetching full stock_basic first");
        bootstrap_full_prerequisite(cfg, client, "stock_basic", &RunOptions::default(), state)?;
        full_product(&cfg.hive_dir(), "stock_basic")?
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

pub(super) fn universe_codes_static(cfg: &TushareConfig) -> Result<Vec<String>> {
    let hive_f = full_product(&cfg.hive_dir(), "stock_basic")?;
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

pub(super) fn full_or_flat_path(cfg: &TushareConfig, name: &str) -> Result<PathBuf> {
    let hive_f = full_product(&cfg.hive_dir(), name)?;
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

pub(super) fn trade_dates(
    cfg: &TushareConfig,
    client: &TushareClient,
    state: &mut WritableFetchState,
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
pub(crate) fn trade_dates_static(
    cfg: &TushareConfig,
    start: &str,
    end: &str,
) -> Result<Vec<String>> {
    let hive_f = full_product(&cfg.hive_dir(), "trade_cal")?;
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
    state: &mut WritableFetchState,
) -> Result<()> {
    let hive_f = full_product(&cfg.hive_dir(), "trade_cal")?;
    if !hive_f.exists() && !cfg.save_dir.join("trade_cal.parquet").exists() {
        tracing::info!("[bootstrap] trade_cal missing -> fetching full trade_cal first");
        bootstrap_full_prerequisite(cfg, client, "trade_cal", &RunOptions::default(), state)?;
    }
    Ok(())
}

pub(super) fn prepare_prerequisite_observation(
    cfg: &TushareConfig,
    client: &TushareClient,
    state: &mut WritableFetchState,
    checkpoint_root: &Path,
    name: &'static str,
) -> Result<String> {
    if get_str(state.entry(name), "last_observed_at").is_none() {
        bootstrap_full_prerequisite(cfg, client, name, &RunOptions::default(), state)?;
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
    for _ in 0..2 {
        bootstrap_full_prerequisite(cfg, client, name, &force, state)?;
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

pub(super) fn read_str_col(path: &Path, col: &str) -> Result<Vec<String>> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_data::storage::sources::tushare::hive::write_parquet;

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
        let mut state = WritableFetchState::default();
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
    fn tushare_full_metadata_recovery_preserves_durable_observation_date() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = TushareConfig {
            endpoint: "http://unused".to_string(),
            token: Some(alfars_persistence::fs::credential::SecretBytes::from_bytes(
                b"test-token".to_vec(),
            )),
            save_dir: dir.path().join("data"),
            config_path: None,
        };
        let spec = lookup("shibor").unwrap();
        let product = full_product(&cfg.hive_dir(), spec.name).unwrap();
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

        set_str(&mut entry, "last_refresh", "20200102");
        restore_full_metadata(&mut entry, spec, &product, &cfg.pit_dir()).unwrap();
        assert_eq!(get_str(&entry, "last_refresh").as_deref(), Some("20200102"));
    }

    #[test]
    fn tushare_full_due_logic() {
        let mut e = Map::new();
        set_str(&mut e, "last_refresh", "20260813");
        let trade_cal = lookup("trade_cal").unwrap();
        let index_basic = lookup("index_basic").unwrap();
        assert!(!full_due(&e, trade_cal, "20260813"));
        assert!(full_due(&e, trade_cal, "20260814"));
        assert!(!full_due(&e, index_basic, "20260813"));
        assert!(full_due(&e, index_basic, "20260816"));
        assert!(!full_due(&e, index_basic, "20260817"));
    }

    #[test]
    fn tushare_full_should_fetch_gate() {
        let mut e = Map::new();
        let stock_basic = lookup("stock_basic").unwrap();
        let trade_cal = lookup("trade_cal").unwrap();
        let index_basic = lookup("index_basic").unwrap();
        assert!(full_should_fetch(
            &RunOptions::default(),
            &e,
            stock_basic,
            false,
            "20260814"
        ));
        assert!(!full_should_fetch(
            &RunOptions::default(),
            &e,
            stock_basic,
            true,
            "20260814"
        ));
        let force = RunOptions {
            force: true,
            ..Default::default()
        };
        assert!(full_should_fetch(&force, &e, stock_basic, true, "20260814"));
        let inc = RunOptions {
            incremental: true,
            ..Default::default()
        };
        set_str(&mut e, "last_refresh", "20260813");
        assert!(full_should_fetch(&inc, &e, trade_cal, true, "20260814"));
        assert!(!full_should_fetch(&inc, &e, trade_cal, true, "20260813"));
        set_str(&mut e, "last_refresh", "20260807");
        assert!(full_should_fetch(&inc, &e, index_basic, false, "20260813"));
        assert!(!full_should_fetch(&inc, &e, index_basic, true, "20260813"));
        assert!(full_should_fetch(&inc, &e, index_basic, true, "20260816"));
        set_str(&mut e, "last_refresh", "2026-08-13");
        assert!(full_should_fetch(&inc, &e, trade_cal, true, "20260814"));
    }
}
