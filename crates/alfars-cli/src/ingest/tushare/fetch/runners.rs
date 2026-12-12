//! Date, index-daily, per-stock, and industry-classification fetch runners
//! (Depth 3 of `fetch/`).

use super::compact::{
    compact_shards_to_hive, merge_stock_pages, prune_stale_checkpoints, trim_date_like_fields,
};
use super::pit::{
    bootstrap_full_prerequisite, prepare_prerequisite_observation, trade_dates, universe_codes,
};
use super::state::{
    RunOptions, checkpoint_complete, checkpoint_path, clear_checkpoint_empty,
    clear_empty_observation, confirm_checkpoint_empty, confirm_empty_observation,
    date_full_revision_scan, date_window_start, finalize_checkpoint_empty,
    has_checkpoint_confirmation, include_pending_start, monthly_table_due,
    partition_reference_schema, record_partition_schema, refresh_partition_schema_baseline,
    remove_partition_if_exists, window_start_from_state,
};
use crate::ingest::tushare::client::{TableData, TushareClient, TushareError};
use crate::ingest::tushare::config::TushareConfig;
use crate::ingest::tushare::hive_write::{
    col_min_max_str, count_rows_tree, rows_to_batch, strip_partition_key, walkdir_parquet,
    write_partition,
};
use crate::ingest::tushare::state::{
    self as tstate, WritableFetchState, get_str, get_str_list, instances, log_fail, set_bool,
    set_str, set_str_list, set_u64,
};
use crate::ingest::tushare::table::{TableSpec, partition_key, stock_calls};
use alfars_data::storage::sources::tushare::RETIRED_SW2014_L2_CODES;
use alfars_data::storage::sources::tushare::hive::{
    checked_join_component, checked_partition_exists, checkpoint_logical_path, concat_batches,
    delete_file_versioned, full_product, latest_pit_observed_at, pit_observed_at,
    publish_file_versioned, read_parquet, validate_path_component,
};
use anyhow::{Context, Result, bail};
use arrow::array::{Array, StringArray};
use arrow::compute;
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::path::Path;

// ---------------------------------------------------------------------------
// Date family
// ---------------------------------------------------------------------------

pub(super) fn run_date(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    opts: &RunOptions,
    state: &mut WritableFetchState,
) -> Result<bool> {
    let today = tstate::today_yyyymmdd();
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

// ---------------------------------------------------------------------------
// Index family (index_daily / index_dailybasic)
// ---------------------------------------------------------------------------

pub(super) fn run_index(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    opts: &RunOptions,
    state: &mut WritableFetchState,
) -> Result<bool> {
    let today = tstate::today_yyyymmdd();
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
            continue;
        }
        let preserved = existing
            .as_ref()
            .map(|batch| filter_index_dates(batch, &preserve_dates))
            .transpose()?;
        let replacement_batches: Vec<RecordBatch> = [incoming.clone(), preserved]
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
    state: &mut WritableFetchState,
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

fn index_trade_dates(batch: &RecordBatch) -> Result<Vec<String>> {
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

fn filter_index_dates(batch: &RecordBatch, keep: &BTreeSet<String>) -> Result<RecordBatch> {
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
    existing: Option<&RecordBatch>,
    incoming: Option<&RecordBatch>,
    start: &str,
    end: &str,
) -> Result<Option<RecordBatch>> {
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
    let batches: Vec<RecordBatch> = [outside, incoming.cloned()]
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
// Stock family (checkpoint shards -> compact to hive)
// ---------------------------------------------------------------------------

pub(super) fn run_stock(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    opts: &RunOptions,
    state: &mut WritableFetchState,
) -> Result<bool> {
    let entry = state.entry(spec.name);
    let today = tstate::today_yyyymmdd();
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

// ---------------------------------------------------------------------------
// Industry membership: taxonomy-owned checkpoint units
// ---------------------------------------------------------------------------

pub(super) fn classification_source(spec: &TableSpec) -> &'static str {
    if spec.name == "index_member" {
        "index_classify_sw2014"
    } else {
        "index_classify"
    }
}

pub(super) fn classification_rows(
    spec: &TableSpec,
    batch: &RecordBatch,
) -> Result<Vec<(String, String)>> {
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
        let mut codes: BTreeSet<String> = rows.into_iter().map(|(_, code)| code).collect();
        codes.extend(RETIRED_SW2014_L2_CODES.into_iter().map(str::to_owned));
        rows = codes.into_iter().map(|code| ("l2".into(), code)).collect();
    }
    Ok(rows)
}

fn missing_retired_classifications(cfg: &TushareConfig, root: &Path) -> Result<bool> {
    for code in RETIRED_SW2014_L2_CODES {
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

pub(super) fn fetch_classification(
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

pub(super) fn run_classify(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    opts: &RunOptions,
    state: &mut WritableFetchState,
) -> Result<bool> {
    let today = tstate::today_yyyymmdd();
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
    let f = full_product(&cfg.hive_dir(), prerequisite)?;
    if !f.exists() {
        tracing::info!("[bootstrap] {prerequisite} missing -> fetching full prerequisite first");
        bootstrap_full_prerequisite(cfg, client, prerequisite, &RunOptions::default(), state)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::tushare::table::lookup;
    use alfars_data::storage::sources::tushare::PitQuery;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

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
    #[ignore = "requires local real Tushare lake via ALFARS_TEST_TUSHARE_ROOT"]
    fn tushare_historical_suspension_range_real() -> Result<()> {
        let spec = lookup("suspend_d").unwrap();
        assert_eq!(spec.start, Some("20000103"));
        assert_eq!(spec.cap, Some(5000));
        assert_eq!(spec.page, None);
        let cfg = real_config(&real_root());
        let cutoff = "20261004T235959999999000Z";
        let archive = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            ".artifacts/verification/projected-daily-risk/suspension-history-probe/raw/suspend_d/observed_date=20261004",
        );
        let expected = BTreeMap::from([("20000104", 8), ("20081231", 60), ("20091231", 69)]);
        let mut seen = BTreeSet::new();
        for entry in std::fs::read_dir(archive)? {
            let path = entry?.path();
            let bytes = alfars_persistence::compress::read_stream_bounded(
                std::fs::File::open(path)?,
                64 * 1024 * 1024,
            )?;
            let text = String::from_utf8(bytes)?;
            let envelope: Value = serde_json::from_str(&text)?;
            let day = envelope["params"]["trade_date"].as_str().unwrap();
            let response: Value =
                serde_json::from_str(envelope["response_body"].as_str().unwrap())?;
            assert_eq!(response["code"], 0);
            let fields: Vec<String> = serde_json::from_value(response["data"]["fields"].clone())?;
            let rows: Vec<Vec<Value>> = serde_json::from_value(response["data"]["items"].clone())?;
            assert_eq!(rows.len(), expected[day]);
            assert!(seen.insert(day.to_owned()));
            let date_column = fields.iter().position(|f| f == "trade_date").unwrap();
            assert!(rows.iter().all(|row| row[date_column] == day));
            let snapshot = PitQuery::partition("suspend_d", "trade_date", day, cutoff)?
                .run(&cfg.save_dir)?
                .expect("authentic historical source publication");
            assert!(!snapshot.is_deleted);
            let reference = strip_partition_key(
                &rows_to_batch(fields, rows, Some(&snapshot.batch.schema()))?,
                "trade_date",
            )?;
            assert_eq!(reference, snapshot.batch);
            assert!(
                PitQuery::partition("suspend_d", "trade_date", day, "20261004T013927000000000Z")?
                    .run(&cfg.save_dir)?
                    .is_none()
            );
        }
        assert_eq!(seen, expected.keys().map(|d| (*d).to_owned()).collect());
        Ok(())
    }

    #[test]
    #[ignore = "requires local real Tushare lake via ALFARS_TEST_TUSHARE_ROOT"]
    fn tushare_retired_industry_roster_real() -> Result<()> {
        let cfg = real_config(&real_root());
        let cutoff = "20261004T013927000000000Z";
        let taxonomy = PitQuery::full("index_classify_sw2014", cutoff)?
            .run(&cfg.save_dir)?
            .unwrap();
        let rows = classification_rows(lookup("index_member").unwrap(), &taxonomy.batch)?;
        assert_eq!(rows.len(), 115);
        assert!(rows.iter().all(|(level, _)| level == "l2"));
        let codes: BTreeSet<_> = rows.into_iter().map(|(_, code)| code).collect();
        for code in RETIRED_SW2014_L2_CODES {
            assert!(codes.contains(code));
            for flag in ["N", "Y"] {
                let snapshot =
                    PitQuery::checkpoint("index_member", &format!("l2_{code}_{flag}"), cutoff)?
                        .run(&cfg.save_dir)?
                        .expect("independently observed supplemental unit");
                if flag == "Y" {
                    assert!(snapshot.is_deleted);
                    assert_eq!(snapshot.batch.num_rows(), 0);
                } else {
                    assert!(snapshot.batch.num_rows() > 0);
                }
            }
        }
        assert!(!missing_retired_classifications(
            &cfg,
            &cfg.save_dir.join("index_member")
        )?);
        let absent = tempfile::tempdir()?;
        assert!(missing_retired_classifications(
            &real_config(absent.path()),
            absent.path()
        )?);
        assert!(missing_retired_classifications(
            &real_config(absent.path()),
            &cfg.save_dir.join("index_member")
        )?);
        Ok(())
    }
}
