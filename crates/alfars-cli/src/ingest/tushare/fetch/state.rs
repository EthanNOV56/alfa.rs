//! Pending-run lifecycle, refresh markers, checkpoint empty-confirmation
//! markers, partition schema promotion guards, and incremental/monthly window
//! calculators (Depth 0 of `fetch/`).

use crate::ingest::tushare::config::TushareConfig;
use crate::ingest::tushare::hive_write::{
    read_schema, schema_hash_of, strip_partition_key, walkdir_parquet,
};
use crate::ingest::tushare::state::{
    self as tstate, WritableFetchState, get_bool, get_str, set_bool, set_str, write_atomic_0600,
};
use crate::ingest::tushare::table::TableSpec;
use alfars_data::storage::sources::tushare::hive::{
    checked_join_component, checked_partition_dir, checked_partition_file, delete_file_versioned,
    partition_logical_path, pit_observed_at, validate_path_component,
};
use anyhow::{Context, Result, bail};
use arrow::datatypes::Schema;
use chrono::{Datelike, NaiveDate};
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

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

pub(super) fn prepare_pending_runs(
    names: &[&'static str],
    state: &mut WritableFetchState,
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

pub(super) fn finish_tracked_table(
    cfg: &TushareConfig,
    state: &mut WritableFetchState,
    name: &str,
) -> Result<()> {
    let complete = get_bool(state.entry(name), "last_run_complete") == Some(true);
    if complete {
        state.entry(name).remove("pending_run");
        state.entry(name).remove("last_run_complete");
        set_str(state.entry(name), "last_run", &tstate::now_iso());
        let markers = refresh_marker_root(cfg, name)?;
        if markers.exists() {
            std::fs::remove_dir_all(markers)?;
        }
    }
    state.save(&cfg.state_path())
}

pub(super) fn begin_pending_run(entry: &mut Map<String, Value>, opts: &RunOptions) {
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

pub(super) fn pending_run_options(
    entry: &Map<String, Value>,
    fallback: &RunOptions,
) -> Option<RunOptions> {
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

pub(super) fn refresh_marker_root(cfg: &TushareConfig, table: &str) -> Result<PathBuf> {
    checked_join_component(&cfg.save_dir.join("_refresh"), "table", table)
}

pub(super) fn pending_run_id(state: &mut WritableFetchState, table: &str) -> Option<String> {
    state
        .entry(table)
        .get("pending_run")
        .and_then(Value::as_object)
        .and_then(|pending| pending.get("run_id"))
        .and_then(Value::as_str)
        .map(str::to_string)
}

pub(super) fn refresh_unit_marker(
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

pub(super) fn checkpoint_path(root: &Path, unit: &str, extension: &str) -> Result<PathBuf> {
    validate_path_component("checkpoint unit", unit)?;
    validate_path_component("checkpoint extension", extension)?;
    checked_join_component(root, "checkpoint file", &format!("{unit}.{extension}"))
}

pub(super) fn mark_refresh_unit(path: &Path) -> Result<()> {
    write_atomic_0600(path, b"complete\n")
}

pub(super) fn record_partition_schema(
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

pub(super) fn partition_reference_schema(
    cfg: &TushareConfig,
    name: &str,
) -> Option<arrow::datatypes::SchemaRef> {
    let table_root = checked_join_component(&cfg.hive_dir(), "table", name).ok()?;
    walkdir_parquet(&table_root)
        .into_iter()
        .last()
        .and_then(|path| read_schema(&path).ok())
}

pub(super) fn refresh_partition_schema_baseline(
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

pub(super) fn include_pending_start(window_start: &str, pending: &[String]) -> String {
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
pub(super) fn confirm_empty_observation(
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

pub(super) fn clear_empty_observation(
    pending: &mut Vec<String>,
    trusted: &mut Vec<String>,
    unit: &str,
) {
    pending.retain(|value| value != unit);
    trusted.retain(|value| value != unit);
}

pub(super) fn pending_marker(path: &Path) -> PathBuf {
    path.with_extension("empty-pending")
}

pub(super) fn checkpoint_complete(shard: &Path, empty: &Path) -> bool {
    (shard.exists() || empty.exists()) && !pending_marker(shard).exists()
}

pub(super) fn confirm_checkpoint_empty(shard: &Path, empty: &Path) -> Result<bool> {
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
    write_atomic_0600(&pending, b"")?;
    Ok(false)
}

pub(super) fn finalize_checkpoint_empty(shard: &Path, empty: &Path) -> Result<()> {
    if shard.exists() {
        std::fs::remove_file(shard)?;
    }
    write_atomic_0600(empty, b"")?;
    clear_checkpoint_empty(shard)
}

pub(super) fn clear_checkpoint_empty(shard: &Path) -> Result<()> {
    let pending = pending_marker(shard);
    if pending.exists() {
        std::fs::remove_file(pending)?;
    }
    Ok(())
}

pub(super) fn has_checkpoint_confirmation(root: &Path) -> bool {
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

pub(super) fn remove_partition_if_exists(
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

pub(super) fn window_start_from_state(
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

pub(super) fn monthly_due(last_refresh: &str, today: &str) -> bool {
    let last = tstate::norm_yyyymmdd(last_refresh);
    last.len() != 8 || today.len() != 8 || last[..6] != today[..6]
}

pub(super) fn monthly_revision_day(name: &str) -> u32 {
    name.bytes().fold(0u32, |acc, value| {
        acc.wrapping_mul(31).wrapping_add(u32::from(value))
    }) % 28
        + 1
}

pub(super) fn monthly_table_due(last_refresh: &str, today: &str, name: &str) -> bool {
    if !monthly_due(last_refresh, today) {
        return false;
    }
    NaiveDate::parse_from_str(today, "%Y%m%d")
        .map(|date| date.day() >= monthly_revision_day(name))
        .unwrap_or(false)
}

pub(super) fn date_full_revision_scan(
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

pub(super) fn date_window_start(
    spec: &TableSpec,
    entry: &Map<String, Value>,
    opts: &RunOptions,
    today: &str,
) -> String {
    let base = if date_full_revision_scan(spec, entry, opts, today) {
        spec.start.unwrap_or("19901219").to_string()
    } else {
        window_start_from_state(entry, spec.start.unwrap_or("19700101"), opts)
    };
    match &opts.start_date {
        Some(override_start) if override_start.as_str() > base.as_str() => override_start.clone(),
        _ => base,
    }
}

pub(crate) fn window_start_str(merged_until: &str, lookback: usize) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::tushare::hive_write::rows_to_batch;
    use crate::ingest::tushare::table::{TABLES, lookup};
    use alfars_data::storage::sources::tushare::hive::{partition_file, write_parquet};
    use arrow::datatypes::DataType;

    fn test_config(root: &Path) -> TushareConfig {
        TushareConfig {
            endpoint: "http://unused".to_string(),
            token: Some(alfars_persistence::fs::credential::SecretBytes::from_bytes(
                b"test-token".to_vec(),
            )),
            save_dir: root.join("data"),
            config_path: None,
        }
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
            assert!(refresh_marker_root(&test_config(root), invalid).is_err());
            assert!(refresh_unit_marker(&test_config(root), "daily", invalid, "20260820").is_err());
            assert!(refresh_unit_marker(&test_config(root), "daily", "run-1", invalid).is_err());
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
            &partition_file(&cfg.hive_dir(), "daily_basic", "trade_date", "19901219").unwrap(),
            &first_product,
        )
        .unwrap();
        write_parquet(
            &partition_file(&cfg.hive_dir(), "daily_basic", "trade_date", "19901220").unwrap(),
            &second_product,
        )
        .unwrap();
        let reference = partition_reference_schema(&cfg, "daily_basic").unwrap();
        assert_eq!(reference, second_product.schema());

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
        let dir = tempfile::tempdir().unwrap();
        let cfg = TushareConfig {
            endpoint: "http://unused".to_string(),
            token: None,
            save_dir: dir.path().to_path_buf(),
            config_path: None,
        };
        let key = "report_date";
        let sparse = rows_to_batch(
            vec!["report_date".into(), "max_price".into()],
            vec![vec![Value::from("20260814"), Value::Null]],
            None,
        )
        .unwrap();
        let sparse_product = strip_partition_key(&sparse, key).unwrap();
        write_parquet(
            &partition_file(&cfg.hive_dir(), "report_rc", key, "20260814").unwrap(),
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
            &partition_file(&cfg.hive_dir(), "report_rc", key, "20260811").unwrap(),
            &strip_partition_key(&promoted, key).unwrap(),
        )
        .unwrap();

        let on_disk = partition_reference_schema(&cfg, "report_rc").unwrap();
        assert_eq!(
            on_disk.field_with_name("max_price").unwrap().data_type(),
            &DataType::Null
        );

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
    fn tushare_pending_run_restores_options_for_every_registered_table() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("_fetch_state.json");
        let force = RunOptions {
            force: true,
            incremental: true,
            lookback: 19,
            ..Default::default()
        };
        let mut state = WritableFetchState::default();
        for spec in TABLES {
            begin_pending_run(state.entry(spec.name), &force);
        }
        state.save(&path).unwrap();
        let mut recovered = WritableFetchState::load(&path).unwrap();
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
        let mut state = WritableFetchState::default();

        let (preexisting, registered) = prepare_pending_runs(&names, &mut state, &opts);
        assert!(registered);
        assert!(preexisting.is_empty());
        assert!(state.tables["shibor"].contains_key("pending_run"));

        let (preexisting, registered) = prepare_pending_runs(&names, &mut state, &opts);
        assert!(!registered);
        assert_eq!(preexisting, BTreeSet::from(["shibor"]));
    }

    #[test]
    fn tushare_atomic_markers_create_0600_files_without_stray_temps() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("refresh/run1/20260814.done");
        mark_refresh_unit(&marker).unwrap();
        assert_eq!(std::fs::read_to_string(&marker).unwrap(), "complete\n");

        let shard = dir.path().join("checkpoints/000001.SZ.parquet");
        let empty = dir.path().join("checkpoints/000001.SZ.empty");
        assert!(!confirm_checkpoint_empty(&shard, &empty).unwrap());
        assert!(pending_marker(&shard).is_file());
        finalize_checkpoint_empty(&shard, &empty).unwrap();
        assert!(empty.is_file());
        assert!(!pending_marker(&shard).exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for path in [&marker, &empty] {
                let mode = std::fs::symlink_metadata(path)
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777;
                assert_eq!(mode, 0o600, "marker {} must be 0o600", path.display());
            }
        }
        // Verify no leftover temp files remain in the marker parent directory.
        let entries: Vec<_> = std::fs::read_dir(marker.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(entries, vec!["20260814.done"]);
    }
}
