//! `report_rc` slow-track daily quota runner plus its raw-only and sample
//! helpers (Depth 3 of `fetch/`).

use super::pit::{trade_dates, trade_dates_static};
use super::state::{
    RunOptions, confirm_empty_observation, include_pending_start, mark_refresh_unit,
    partition_reference_schema, pending_run_id, record_partition_schema,
    refresh_partition_schema_baseline, refresh_unit_marker, remove_partition_if_exists,
    window_start_from_state,
};
use crate::ingest::tushare::client::{TableData, TushareClient, TushareError};
use crate::ingest::tushare::config::TushareConfig;
use crate::ingest::tushare::hive_write::{
    count_rows_tree, rows_to_batch, strip_partition_key, walkdir_parquet, write_partition,
};
use crate::ingest::tushare::state::{
    self as tstate, WritableFetchState, get_str, get_str_list, log_fail, set_bool, set_str,
    set_str_list, set_u64,
};
use crate::ingest::tushare::table::TableSpec;
use alfars_data::storage::sources::tushare::hive::{
    checked_join_component, checked_partition_exists, pit_observed_at,
};
use anyhow::{Context, Result, bail};
use chrono::Local;
use serde_json::{Map, Value};
use std::path::Path;

const REPORT_RC_PAGE: usize = 3000;
const REPORT_RC_QUOTA: u64 = 100_000;

pub(super) fn run_report_rc(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    opts: &RunOptions,
    state: &mut WritableFetchState,
) -> Result<bool> {
    let today = tstate::today_yyyymmdd();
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

pub(super) fn run_report_rc_raw(client: &TushareClient, mut dates: Vec<String>) -> Result<()> {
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

pub(super) fn run_report_rc_sample(
    cfg: &TushareConfig,
    client: &TushareClient,
    quota: usize,
    mode: &str,
) -> Result<()> {
    let today = tstate::today_yyyymmdd();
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
    use crate::ingest::tushare::table::lookup;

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
}
