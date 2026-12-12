//! Health check (`--health`): read-only, no run lock. Scope per design 08
//! v5.2 §5.4: date family + index_date + full family get real checks;
//! stock/index_weight/index_member_all report `n/a` with refresh age.

use crate::ingest::tushare::config::TushareConfig;
use crate::ingest::tushare::fetch::trade_dates_static;
use crate::ingest::tushare::hive_write::{read_schema, schema_hash_of, walkdir_parquet};
use crate::ingest::tushare::state::{
    self as state, FetchState, count_failures_24h_for, get_bool, get_str, get_str_list, get_u64,
    instances, write_atomic_0600,
};
use crate::ingest::tushare::table::{FullRefreshSchedule, TABLES, TableKind, TableSpec};
use alfars_data::storage::sources::tushare::hive::{
    EMPTY_PART, canonical_partition_value, checked_join_component, checked_partition_exists,
    count_rows, full_product,
};
use anyhow::Result;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize)]
pub struct HealthReport {
    pub generated_at: String,
    pub status: String,
    pub tables: BTreeMap<String, TableHealth>,
    pub alerts: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TableHealth {
    pub status: String,
    pub expected_last: Option<String>,
    pub actual_last: Option<String>,
    pub missing_dates: Vec<String>,
    pub schema_ok: bool,
    pub rows_7d_ok: bool,
    pub failures_24h: u64,
    pub last_full_refresh: Option<String>,
}

impl TableHealth {
    fn n_a(last_full_refresh: Option<String>) -> TableHealth {
        TableHealth {
            status: "n/a".to_string(),
            expected_last: None,
            actual_last: None,
            missing_dates: Vec::new(),
            schema_ok: true,
            rows_7d_ok: true,
            failures_24h: 0,
            last_full_refresh,
        }
    }
}

/// Evaluate lake health across all registered tables without acquiring run
/// locks, atomically publish `_health.json` (mode `0o600` via L1
/// `alfars-persistence`), and return the structured [`HealthReport`].
///
/// Printing the report to stdout is the caller binary's responsibility.
pub fn run_health(cfg: &TushareConfig, state: &FetchState) -> Result<HealthReport> {
    let mut report = HealthReport {
        generated_at: state::now_iso(),
        status: "ok".to_string(),
        tables: BTreeMap::new(),
        alerts: Vec::new(),
    };
    for spec in TABLES {
        let name = spec.name;
        let failures_24h = count_failures_24h_for(&cfg.fail_log_path(), Some(name));
        let entry = state.tables.get(name).cloned().unwrap_or_default();
        let last_full = get_str(&entry, "last_full_refresh");
        let h = match spec.kind {
            TableKind::Full => check_full(cfg, spec, &entry, failures_24h),
            TableKind::Date | TableKind::Sellside => check_date(cfg, spec, &entry, failures_24h)?,
            TableKind::Index => check_index_date(cfg, spec, &entry, failures_24h)?,
            _ => TableHealth::n_a(last_full),
        };
        if h.status == "degraded" {
            report.status = "degraded".to_string();
        }
        report.tables.insert(name.to_string(), h);
    }
    // Freshness is evaluated by the NEXT reader: `generated_at` older than
    // 26h is expired; we also surface current wall-clock context.
    if report.status == "degraded" {
        report
            .alerts
            .push("one or more tables degraded; status != ok".to_string());
    }
    let text = serde_json::to_string_pretty(&report)?;
    write_atomic_0600(&cfg.health_path(), format!("{text}\n").as_bytes())?;
    tracing::info!(health = %text, "health report");
    Ok(report)
}

fn check_full(
    cfg: &TushareConfig,
    spec: &TableSpec,
    entry: &serde_json::Map<String, Value>,
    failures_24h: u64,
) -> TableHealth {
    let Ok(product) = full_product(&cfg.hive_dir(), spec.name) else {
        return TableHealth {
            status: "degraded".to_string(),
            expected_last: None,
            actual_last: None,
            missing_dates: Vec::new(),
            schema_ok: false,
            rows_7d_ok: false,
            failures_24h,
            last_full_refresh: None,
        };
    };
    let exists = product.exists();
    let rows_ok = match count_rows(&product) {
        Ok(n) => get_u64(entry, "rows_total")
            .map(|e| e == n)
            .unwrap_or(false),
        Err(_) => false,
    };
    let schema_ok = read_schema(&product)
        .map(|s| {
            get_str(entry, "schema_hash")
                .map(|h| h == schema_hash_of(&s))
                .unwrap_or(false)
        })
        .unwrap_or(false);
    let last = state::norm_yyyymmdd(&get_str(entry, "last_refresh").unwrap_or_default());
    let today = state::today_yyyymmdd();
    let fresh = match spec.refresh_schedule {
        Some(FullRefreshSchedule::Daily) => last == today,
        Some(FullRefreshSchedule::Weekly) | None => weekly_fresh(&last, &today),
    };
    let ok = exists && rows_ok && schema_ok && fresh && failures_24h == 0;
    TableHealth {
        status: if ok { "ok" } else { "degraded" }.to_string(),
        expected_last: Some(today.clone()),
        actual_last: if last.is_empty() { None } else { Some(last) },
        missing_dates: Vec::new(),
        schema_ok,
        rows_7d_ok: rows_ok,
        failures_24h,
        last_full_refresh: None,
    }
}

/// Weekly freshness (reject-2 F5): fresh iff `last_refresh` is within the
/// last 7 calendar days of `today` (and non-empty). Empty/missing is stale.
fn weekly_fresh(last: &str, today: &str) -> bool {
    !last.is_empty() && crate::ingest::tushare::fetch::window_start_str(today, 8).as_str() <= last
}

fn check_date(
    cfg: &TushareConfig,
    spec: &TableSpec,
    entry: &serde_json::Map<String, Value>,
    failures_24h: u64,
) -> Result<TableHealth> {
    let today = state::today_yyyymmdd();
    let key = crate::ingest::tushare::table::partition_key(spec.name).unwrap_or("trade_date");
    let end: String = spec
        .end
        .map(str::to_string)
        .unwrap_or_else(|| today.clone());
    let start =
        get_str(entry, "start").unwrap_or_else(|| spec.start.unwrap_or("19700101").to_string());
    let trusted: Vec<String> = get_str_list(entry, "trusted_empty_dates");
    let daily_expected =
        get_bool(entry, "daily_expected").unwrap_or_else(|| spec.name != "hk_hold");
    let expected = if daily_expected {
        trade_dates_static(cfg, &start, &end)?
    } else {
        vec![get_str(entry, "last_disclosure_date").unwrap_or_default()]
            .into_iter()
            .filter(|d| !d.is_empty())
            .collect()
    };
    let mut actual = BTreeMap::new();
    let mut max_date = String::new();
    let table_root = checked_join_component(&cfg.hive_dir(), "table", spec.name)?;
    for part in walkdir_parquet(&table_root) {
        if let Some((_, v)) = part
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .and_then(|n| n.split_once('='))
        {
            let value = canonical_partition_value(key, v)?;
            let rows = count_rows(&part).unwrap_or(0);
            actual
                .entry(value.clone())
                .and_modify(|count| *count += rows)
                .or_insert(rows);
            if value != EMPTY_PART && value.as_str() > max_date.as_str() {
                max_date = value;
            }
        }
    }
    let mut missing: Vec<String> = expected
        .iter()
        .filter(|d| !actual.contains_key(*d) && !trusted.contains(*d))
        .cloned()
        .collect();
    missing.sort();
    let schema_ok = check_partition_schema(cfg, spec.name, entry, key);
    let rows_7d_ok = rows_7d_ok(&expected, &actual, &trusted);
    if !rows_7d_ok {
        let mut trailing: Vec<u64> = expected
            .iter()
            .rev()
            .take(30)
            .filter_map(|date| actual.get(date).copied())
            .collect();
        trailing.sort_unstable();
        let median = trailing.get(trailing.len() / 2).copied();
        let recent: Vec<_> = expected
            .iter()
            .rev()
            .take(7)
            .map(|date| (date, actual.get(date), trusted.contains(date)))
            .collect();
        tracing::warn!(
            table = spec.name,
            median_30d = ?median,
            recent = ?recent,
            "[health:{}] row-count alert: median_30d={median:?}, recent(date, rows, trusted_empty)={recent:?}; threshold=50%",
            spec.name
        );
    }
    let status = if missing.is_empty() && schema_ok && rows_7d_ok && failures_24h == 0 {
        "ok"
    } else {
        "degraded"
    };
    let merged = get_str(entry, "merged_until").unwrap_or_default();
    let actual_last = if max_date.is_empty() {
        merged
    } else {
        max_date
    };
    Ok(TableHealth {
        status: status.to_string(),
        expected_last: expected.last().cloned(),
        actual_last: if actual_last.is_empty() {
            None
        } else {
            Some(actual_last)
        },
        missing_dates: missing,
        schema_ok,
        rows_7d_ok,
        failures_24h,
        last_full_refresh: None,
    })
}

fn check_index_date(
    cfg: &TushareConfig,
    spec: &TableSpec,
    entry: &serde_json::Map<String, Value>,
    failures_24h: u64,
) -> Result<TableHealth> {
    let today = state::today_yyyymmdd();
    let key = "trade_date";
    let insts = instances(entry);
    let mut missing = Vec::new();
    let mut actual_last = String::new();
    let mut expected_last = String::new();
    for inst in insts.values() {
        let Some(inst) = inst.as_object() else {
            continue;
        };
        let start = get_str(inst, "start").unwrap_or_else(|| "20040102".to_string());
        let merged = state::norm_yyyymmdd(&get_str(inst, "merged_until").unwrap_or_default());
        let temporary_empty = get_str_list(inst, "empty_dates");
        let trusted_empty = get_str_list(inst, "trusted_empty_dates");
        if merged.as_str() > actual_last.as_str() {
            actual_last = merged.clone();
        }
        let expected = trade_dates_static(cfg, &start, &today)?;
        for d in &expected {
            let partition_exists = checked_partition_exists(&cfg.hive_dir(), spec.name, key, d)?;
            if temporary_empty.contains(d)
                || (!trusted_empty.contains(d)
                    && (d.as_str() > merged.as_str() || !partition_exists))
            {
                missing.push(d.clone());
            }
            if d.as_str() > expected_last.as_str() {
                expected_last = d.clone();
            }
        }
    }
    missing.sort();
    missing.dedup();
    let schema_ok = check_partition_schema(cfg, spec.name, entry, key);
    let status = if missing.is_empty() && schema_ok && failures_24h == 0 {
        "ok"
    } else {
        "degraded"
    };
    Ok(TableHealth {
        status: status.to_string(),
        expected_last: if expected_last.is_empty() {
            None
        } else {
            Some(expected_last)
        },
        actual_last: if actual_last.is_empty() {
            None
        } else {
            Some(actual_last)
        },
        missing_dates: missing,
        schema_ok,
        rows_7d_ok: true,
        failures_24h,
        last_full_refresh: None,
    })
}

fn check_partition_schema(
    cfg: &TushareConfig,
    name: &str,
    entry: &serde_json::Map<String, Value>,
    key: &str,
) -> bool {
    let Some(expected) = get_str(entry, "schema_hash") else {
        return false;
    };
    let Ok(table_root) = checked_join_component(&cfg.hive_dir(), "table", name) else {
        return false;
    };
    let parts = walkdir_parquet(&table_root);
    let Some(sample) = parts.last() else {
        return false;
    };
    let Ok(sch) = read_schema(sample) else {
        return false;
    };
    let sch = if sch.index_of(key).is_ok() {
        arrow::datatypes::Schema::new(
            sch.fields()
                .iter()
                .filter(|f| f.name() != key)
                .cloned()
                .collect::<Vec<_>>(),
        )
    } else {
        (*sch).clone()
    };
    let arc = std::sync::Arc::new(sch);
    expected == schema_hash_of(&arc)
}

fn rows_7d_ok(expected: &[String], actual: &BTreeMap<String, u64>, trusted: &[String]) -> bool {
    let recent: Vec<&String> = expected.iter().rev().take(7).collect();
    if recent.is_empty() {
        return true;
    }
    for d in &recent {
        if trusted.contains(*d) {
            continue;
        }
        if !actual.contains_key(*d) {
            return false;
        }
    }
    // Median of trailing 30 expected dates with data; ±50% deviation -> bad.
    let mut counts: Vec<u64> = expected
        .iter()
        .rev()
        .take(30)
        .filter_map(|d| actual.get(d).copied())
        .collect();
    if counts.len() < 3 {
        return true;
    }
    counts.sort_unstable();
    let med = counts[counts.len() / 2];
    if med == 0 {
        return true;
    }
    for d in &recent {
        if let Some(n) = actual.get(*d) {
            let dev = (*n as f64 - med as f64).abs() / med as f64;
            if dev > 0.5 {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// reject-2 F5: weekly freshness must go stale after 7 days and for
    /// missing/empty last_refresh.
    #[test]
    fn tushare_weekly_fresh_detects_stale() {
        assert!(!weekly_fresh("", "20260814"));
        assert!(weekly_fresh("20260814", "20260814"));
        assert!(weekly_fresh("20260807", "20260814"));
        assert!(!weekly_fresh("20260806", "20260814"));
        assert!(!weekly_fresh("20200101", "20260814"));
    }

    #[test]
    fn tushare_run_health_writes_atomic_health_json_without_stdout() {
        use crate::ingest::tushare::hive_write::rows_to_batch;
        use alfars_data::storage::sources::tushare::hive::write_parquet;

        let dir = tempfile::tempdir().unwrap();
        let cfg = TushareConfig {
            endpoint: crate::ingest::tushare::config::DEFAULT_ENDPOINT.to_string(),
            token: None,
            save_dir: dir.path().join("lake"),
            config_path: None,
        };
        let cal = rows_to_batch(
            vec!["cal_date".into(), "is_open".into()],
            vec![vec![Value::String("20260814".into()), Value::from(1)]],
            None,
        )
        .unwrap();
        write_parquet(&full_product(&cfg.hive_dir(), "trade_cal").unwrap(), &cal).unwrap();
        let state = FetchState::default();
        let report = run_health(&cfg, &state).unwrap();
        assert_eq!(report.tables.len(), TABLES.len());
        let health_path = cfg.health_path();
        assert!(health_path.is_file());
        let raw = std::fs::read_to_string(&health_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed["status"], report.status);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::symlink_metadata(&health_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "_health.json must be written with 0o600 mode");
        }
    }
}
