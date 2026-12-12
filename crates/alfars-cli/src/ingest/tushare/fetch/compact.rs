//! Shard compaction into Hive partitions, stale-checkpoint pruning, and
//! stock-page alignment/trimming helpers (Depth 2 of `fetch/`).

use super::state::checkpoint_path;
use crate::ingest::tushare::client::TableData;
use crate::ingest::tushare::config::TushareConfig;
use crate::ingest::tushare::hive_write::{
    archive_table_change_set, atomic_swap_table, count_rows_tree, normalize_partition_col,
    normalize_to_schema, schema_hash_of, strip_partition_key, unify_shard_schema,
};
use crate::ingest::tushare::state::{WritableFetchState, set_str, set_u64, write_atomic_0600};
use crate::ingest::tushare::table::{TableSpec, partition_key};
use alfars_data::storage::sources::tushare::hive::{
    bucket_indices, canonical_partition_value, checked_join_component, checkpoint_logical_path,
    concat_batches, delete_file_versioned, pit_observed_at, read_parquet, select_rows,
    validate_path_component, write_parquet,
};
use anyhow::{Context, Result, bail};
use arrow::datatypes::Schema;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Concatenate the per-report-type responses of one stock into a single
/// product. Fields are unioned in first-seen order; missing cells become null.
/// Rows are appended in call order and duplicates are preserved verbatim.
pub(super) fn merge_stock_pages(pages: Vec<TableData>) -> TableData {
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

/// Trim padded date-like string columns once at ingest for stock-family products.
pub(super) fn trim_date_like_fields(page: &mut TableData) {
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

pub(super) fn prune_stale_checkpoints(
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
            write_atomic_0600(&pending, format!("{source_observed_at}\n").as_bytes())?;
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

/// Rebuild hive partitions from checkpoint shards (pure function of shards).
pub(super) fn compact_shards_to_hive(
    cfg: &TushareConfig,
    spec: &TableSpec,
    state: &mut WritableFetchState,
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
    let old_dir = checked_join_component(
        &cfg.save_dir.join("_staging/compact"),
        "compaction backup",
        &format!(".old-{}", spec.name),
    )?;
    atomic_swap_table(&cfg.save_dir, &staging, &hive_dir, &old_dir)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::tushare::fetch::pit::ensure_pit_baseline;
    use crate::ingest::tushare::hive_write::{
        partition_layout_is_canonical, read_schema, rows_to_batch, walkdir_parquet,
    };
    use crate::ingest::tushare::state::{get_str, get_u64};
    use crate::ingest::tushare::table::lookup;
    use alfars_data::storage::sources::tushare::hive::{
        checked_partition_file, count_rows, partition_file,
    };
    use arrow::array::{Array, StringArray};
    use arrow::datatypes::DataType;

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
        let mut state = WritableFetchState::default();
        ensure_pit_baseline(&cfg, spec, &mut state).unwrap();
        let removed_at = "20990101T000000000000000Z";
        let source_one = "20260801T000000000000000Z";
        let source_two = "20260802T000000000000000Z";
        assert!(
            !prune_stale_checkpoints(&cfg, spec, &root, &BTreeSet::new(), source_one, removed_at)
                .unwrap()
        );
        assert!(stale.exists());
        assert!(stale_empty.exists());
        assert!(
            !prune_stale_checkpoints(&cfg, spec, &root, &BTreeSet::new(), source_one, removed_at)
                .unwrap()
        );
        assert!(stale.exists());
        assert!(stale_empty.exists());
        assert!(
            prune_stale_checkpoints(&cfg, spec, &root, &BTreeSet::new(), source_two, removed_at)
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
    fn tushare_compact_shards_is_idempotent() {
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
        let mut state = WritableFetchState::default();
        compact_shards_to_hive(&cfg, spec, &mut state).unwrap();
        let first = count_rows_tree(&save.join("hive/income")).unwrap();
        assert_eq!(first, 4);
        compact_shards_to_hive(&cfg, spec, &mut state).unwrap();
        let second = count_rows_tree(&save.join("hive/income")).unwrap();
        assert_eq!(first, second, "rerun compact must be idempotent");
        assert_eq!(
            get_u64(state.tables.get("income").unwrap(), "rows_total"),
            Some(4)
        );
        let parts = walkdir_parquet(&save.join("hive/income"));
        let schema = read_schema(&parts[0]).unwrap();
        assert!(schema.index_of("end_date").is_err());
        let entry = state.tables.get("income").unwrap();
        assert_eq!(
            get_str(entry, "schema_hash").as_deref(),
            Some(schema_hash_of(&schema).as_str())
        );
        assert!(get_str(entry, "last_full_refresh").is_none());
    }

    #[test]
    fn tushare_compact_stock_shard_does_not_collide_with_partition_filename() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = TushareConfig {
            endpoint: "http://unused".to_string(),
            token: Some(alfars_persistence::fs::credential::SecretBytes::from_bytes(
                b"test-token".to_vec(),
            )),
            save_dir: dir.path().join("data"),
            config_path: None,
        };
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

        let mut state = WritableFetchState::default();
        compact_shards_to_hive(&cfg, spec, &mut state).unwrap();
        let product =
            partition_file(&cfg.hive_dir(), "stock_company", "ts_code", "000001.SZ").unwrap();
        assert!(product.exists());
        assert_eq!(read_parquet(&product).unwrap().num_rows(), 1);
    }

    #[test]
    #[ignore = "requires the repository-local real Tushare stk_holdernumber checkpoint corpus"]
    fn tushare_stk_holdernumber_real_corpus_compaction() {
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
        assert!(authority.is_dir());
        let mut parquet_files = Vec::new();
        let mut empty_files = Vec::new();
        for entry in std::fs::read_dir(&authority).expect("read real checkpoint authority") {
            let entry = entry.expect("read real checkpoint entry");
            let path = entry.path();
            assert!(entry.file_type().expect("file type").is_file());
            match path.extension().and_then(|extension| extension.to_str()) {
                Some("parquet") => parquet_files.push(path),
                Some("empty") => empty_files.push(path),
                extension => panic!("unexpected checkpoint extension {extension:?}"),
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
            let column = batch.column_by_name(KEY).expect("ann_date");
            let cast = arrow::compute::cast(column.as_ref(), &DataType::Utf8).expect("cast");
            let values = cast.as_any().downcast_ref::<StringArray>().expect("Utf8");
            for row in 0..values.len() {
                assert!(!values.is_null(row));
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
                assert_eq!(canonical_partition_value(KEY, value).expect("canon"), day);
                *expected_rows_by_day.entry(day).or_default() += 1;
                source_rows += 1;
            }
        }
        assert_eq!(source_rows, EXPECTED_ROWS);
        assert_eq!(yyyymmdd_rows, EXPECTED_YYYYMMDD);
        assert_eq!(timestamp_rows, EXPECTED_TIMESTAMPS);
        assert!(saw_trigger);

        let directory = tempfile::tempdir().expect("staging");
        let cfg = TushareConfig {
            endpoint: "http://unused".to_string(),
            token: None,
            save_dir: directory.path().join("data"),
            config_path: None,
        };
        let staged_checkpoints = cfg.save_dir.join(TABLE);
        std::fs::create_dir_all(&staged_checkpoints).expect("create staging");
        for source in parquet_files.iter().chain(&empty_files) {
            let destination = staged_checkpoints.join(source.file_name().expect("file_name"));
            std::fs::copy(source, &destination).expect("copy checkpoint");
        }

        let mut state = WritableFetchState::default();
        compact_shards_to_hive(&cfg, lookup(TABLE).unwrap(), &mut state).expect("compact");
        let table_root = cfg.hive_dir().join(TABLE);
        assert_eq!(count_rows_tree(&table_root).unwrap(), EXPECTED_ROWS);
        let entry = state.tables.get(TABLE).expect("state entry");
        assert_eq!(get_u64(entry, "rows_total"), Some(EXPECTED_ROWS));
        let cutoff = get_str(entry, "last_observed_at").expect("cutoff");
        let ts_q = alfars_data::storage::sources::tushare::PitQuery::partition(
            TABLE, KEY, TRIGGER, &cutoff,
        )
        .unwrap();
        let can_q = alfars_data::storage::sources::tushare::PitQuery::partition(
            TABLE,
            KEY,
            TRIGGER_DAY,
            &cutoff,
        )
        .unwrap();
        assert_eq!(ts_q.logical_path(), can_q.logical_path());
        let current = read_parquet(
            &checked_partition_file(&cfg.hive_dir(), TABLE, KEY, TRIGGER_DAY).unwrap(),
        )
        .unwrap();
        assert_eq!(
            count_rows(&checked_partition_file(&cfg.hive_dir(), TABLE, KEY, TRIGGER_DAY).unwrap())
                .unwrap(),
            expected_rows_by_day[TRIGGER_DAY]
        );
        assert_eq!(current.num_rows() as u64, expected_rows_by_day[TRIGGER_DAY]);
        assert!(partition_layout_is_canonical(&table_root, KEY).unwrap());
    }
}
