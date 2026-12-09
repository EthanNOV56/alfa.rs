//! Real-input regression anchors for CR-114. Only authentic observations are
//! copied; duplicate/deleted rows exercise rejection and absence semantics.
use super::*;
use crate::ingest::tushare::hive_write::seed_observed_empty_version;
use alfars_data::storage::sources::tushare::PitQuery;

const CODE: &str = "000300.SH";
const T1: &str = "20260920T010000000000000Z";
const T2: &str = "20260920T020000000000000Z";
const T3: &str = "20260920T030000000000000Z";

#[test]
fn tushare_historical_suspension_range_real() -> Result<()> {
    let spec = lookup("suspend_d").unwrap();
    // External anchor: https://tushare.pro/document/2?doc_id=214.
    assert_eq!(spec.start, Some("20000103"));
    assert_eq!(spec.cap, Some(5000));
    assert_eq!(spec.page, None);
    let cfg = config(&real_root());
    let cutoff = alfars_data::legacy::execution::compact_cutoff(
        alfars_core::time::Timestamp::from_civil_utc(2026, 10, 4, 23, 59, 59, 999_999)
            .unwrap()
            .micros(),
    )?;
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
        let response: Value = serde_json::from_str(envelope["response_body"].as_str().unwrap())?;
        assert_eq!(response["code"], 0);
        let fields: Vec<String> = serde_json::from_value(response["data"]["fields"].clone())?;
        let rows: Vec<Vec<Value>> = serde_json::from_value(response["data"]["items"].clone())?;
        assert_eq!(rows.len(), expected[day]);
        assert!(seen.insert(day.to_owned()));
        let date_column = fields.iter().position(|f| f == "trade_date").unwrap();
        assert!(rows.iter().all(|row| row[date_column] == day));
        let snapshot = PitQuery::partition("suspend_d", "trade_date", day, &cutoff)?
            .run(&cfg.save_dir)?
            .expect("authentic historical source publication");
        assert!(!snapshot.is_deleted);
        let reference = strip_partition_key(
            &rows_to_batch(fields, rows, Some(&snapshot.batch.schema()))?,
            "trade_date",
        )?;
        assert_eq!(
            reference, snapshot.batch,
            "exact source values and nulls for {day}"
        );
        assert!(
            PitQuery::partition("suspend_d", "trade_date", day, "20261004T013927000000000Z")?
                .run(&cfg.save_dir)?
                .is_none()
        );
        println!(
            "HISTORICAL_SOURCE date={day} rows={} observed={} exact_raw_match=true",
            snapshot.batch.num_rows(),
            snapshot.observed_at
        );
    }
    assert_eq!(seen, expected.keys().map(|d| (*d).to_owned()).collect());
    Ok(())
}

#[test]
fn tushare_retired_industry_roster_real() -> Result<()> {
    let cfg = config(&real_root());
    let cutoff = "20261004T013927000000000Z";
    let taxonomy = PitQuery::full("index_classify_sw2014", cutoff)?
        .run(&cfg.save_dir)?
        .unwrap();
    let rows = classification_rows(lookup("index_member").unwrap(), &taxonomy.batch)?;
    assert_eq!(rows.len(), 115);
    assert!(rows.iter().all(|(level, _)| level == "l2"));
    let codes: BTreeSet<_> = rows.into_iter().map(|(_, code)| code).collect();
    for code in alfars_data::legacy::research::LEGACY_RETIRED_L2_CODES {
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
        &config(absent.path()),
        absent.path()
    )?);
    // A complete current checkpoint is insufficient without its PIT observation.
    assert!(missing_retired_classifications(
        &config(absent.path()),
        &cfg.save_dir.join("index_member")
    )?);
    println!(
        "CR165 producer: 115 L2 codes; all22 retired PIT units; 11 observed empty; absent/PIT-less units require recovery"
    );
    Ok(())
}

fn real_root() -> PathBuf {
    alfars_data::testkit::require_tushare_root("tushare_targeted_real")
}

fn config(root: &Path) -> TushareConfig {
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
fn tushare_targeted_real_publication_isolation_and_clock() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let cfg = config(temp.path());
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
fn tushare_targeted_real_invalid_candidates_preserve_checkpoint() -> Result<()> {
    let real = real_weights().slice(0, 2);
    let temp = tempfile::tempdir()?;
    let cfg = config(temp.path());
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
fn tushare_targeted_real_empty_confirmation_and_recovery() -> Result<()> {
    let real = real_weights().slice(0, 2);
    let empty = RecordBatch::new_empty(real.schema());
    let temp = tempfile::tempdir()?;
    let cfg = config(temp.path());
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
    let cfg = config(cold.path());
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
fn tushare_targeted_real_empty_schema_bootstrap() -> Result<()> {
    let source = real_root().join("index_weight/000300.SH.parquet");
    let temp = tempfile::tempdir()?;
    let cfg = config(temp.path());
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

#[test]
fn tushare_targeted_real_universe_and_benchmark_owner() -> Result<()> {
    use alfars_core::time::{Date, ResearchCtx, ResearchCutoff, Timestamp, VisibilityCtx};
    use alfars_data::legacy::research::universe::{UniverseDefinition, UniverseLake};
    use alfars_data::{Archive, DatasetRegistry, Master, Pool, Store};

    let lake = UniverseLake::from_root(real_root());
    let definition = UniverseDefinition {
        name: "targeted-hs300".into(),
        base_alias: "hs300".into(),
        base: CODE.into(),
        excludes: Vec::new(),
        axis_fingerprint: String::new(),
        ingredients: BTreeMap::new(),
    };
    let selection = lake.resolve_selection(&definition)?;
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let registry = DatasetRegistry::new();
    let master = Master::new(&archive, &registry);
    let pool = Pool::new(archive, &master, &registry);
    // Research as known now, not a claim of ex-ante availability on this date.
    let research = VisibilityCtx::Research(ResearchCtx::new(
        ResearchCutoff::at(Timestamp::from_micros(
            chrono::Utc::now().timestamp_micros() as u64,
        )),
        0,
    ));
    let at = Timestamp::from_civil_utc(2026, 9, 18, 7, 0, 0, 0).unwrap();
    let owner = lake.benchmark_universe(&pool, &research, &selection, at)?;
    let real = real_weights();
    let dates = compute::cast(real.column_by_name("trade_date").unwrap(), &DataType::Utf8)?;
    let dates = dates.as_any().downcast_ref::<StringArray>().unwrap();
    let codes = real
        .column_by_name("con_code")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let weights = compute::cast(real.column_by_name("weight").unwrap(), &DataType::Float64)?;
    let weights = weights.as_any().downcast_ref::<Float64Array>().unwrap();
    let last = dates
        .iter()
        .flatten()
        .filter(|d| *d <= "20260918")
        .max()
        .unwrap();
    let mut expected = BTreeMap::new();
    let mut expected_codes = BTreeSet::new();
    for row in 0..real.num_rows() {
        if dates.value(row) == last {
            expected.insert(
                alfars_data::storage::sources::stable_instrument_id(codes.value(row)).as_u64(),
                weights.value(row).to_bits(),
            );
            expected_codes.insert(codes.value(row).to_string());
        }
    }
    let actual: BTreeMap<_, _> = owner
        .pool_snapshot()
        .members
        .iter()
        .zip(owner.benchmark().raw_percent_weights())
        .map(|(asset, weight)| (asset.as_u64(), weight.to_bits()))
        .collect();
    assert_eq!(actual, expected);
    assert_eq!(owner.industries().industries().len(), expected.len());
    assert_eq!(expected.len(), 300);
    let members: BTreeSet<_> = lake
        .members(CODE, &[], Date::from_civil(2026, 9, 18).unwrap())?
        .into_iter()
        .collect();
    assert_eq!(members, expected_codes);
    eprintln!(
        "CSI300 latest={last} members={} raw_sum={}",
        expected.len(),
        owner.benchmark().raw_sum()
    );
    Ok(())
}
