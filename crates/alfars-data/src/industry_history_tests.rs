//! Authentic TuShare histories, including a separate raw-response join.

use super::*;
use crate::tushare::{PitQuery, TushareConfig};
use crate::{Archive, DatasetRegistry, Master, Pool, Store};
use alfars_core::temporal::{ResearchCtx, ResearchCutoff, Timestamp, VisibilityCtx};
use std::io::Read as _;
use std::sync::Arc;

// Frozen after CR-165's genuine retired-unit publication and empty confirmation.
const CUTOFF: &str = "20261004T013927000000000Z";

#[test]
fn data_earlier_official_industry_gap_real() {
    let _guard = crate::factor_coverage::tests::REAL_LAKE.lock().unwrap();
    let (mut env, universe, root) = crate::factor_coverage::tests::configured_fixture();
    // Same exclusive Research cutoff as the failed finite campaign.
    let cutoff = Timestamp::from_micros(1_791_285_288_204_957);
    let ctx = VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::at(cutoff), 0));
    let asset = crate::sources::stable_instrument_id("601258.SH");
    assert_eq!(asset.as_u64(), 13_734_135_563_654_338_150);
    let symbols = [(asset.as_u64(), "601258.SH".to_owned())].into();
    let times =
        [27, 30, 31].map(|day| Timestamp::from_civil_utc(2019, 12, day, 1, 0, 0, 0).unwrap());
    let identity = super::super::pit_neutral_snapshots::PitSourceIdentity::from_official_history(
        "https://www.swsresearch.com/swindex/pdf/SwClass2021/StockClassifyUse_stock.xls#row=10013;symbol=601258.SH;effective=20140221;recorded_effective=2014-02-21 00:00:00;updated=2024-09-27 12:41:00".into(),
        "20261001T035056479705100Z".into(),
        "d99731a0413630e5cf90923e2bb73656208ab76269cab35609ce2795f4c0317c".into(),
    );
    {
        let _lease = crate::tushare::state::FetchLock::acquire(&root).unwrap();
        let lake = UniverseLake::from_root(root.clone());
        let official = super::super::official_industry::OfficialHistory::load(
            &root,
            "20261006T111448204956000Z",
        )
        .unwrap();
        let entry = official.entry("601258.SH", 20191230).unwrap();
        assert_eq!(entry.0, "280301");
        assert_eq!(entry.1, identity);
        assert!(
            official
                .optional_entry("601258.SH", 20110414)
                .unwrap()
                .is_none()
        );
        for (row, at) in times.iter().copied().enumerate() {
            let owner = lake.historical_industries(&ctx, at, &symbols).unwrap();
            assert_eq!(owner.asset_keys(), &[asset.as_u64()]);
            assert_eq!(owner.industries(), &["801092.SI"]);
            let primary =
                lake.industry_membership_with_policy(&ctx, at, &symbols, true, false, true);
            if row == 1 {
                assert_eq!(
                    primary.unwrap_err(),
                    UniverseError::Coverage {
                        detail: "SW2021-L2 membership must cover a nonempty exact asset axis"
                            .into(),
                    }
                );
                assert_eq!(owner.official_supplement_assets(), &[asset.as_u64()]);
                assert_eq!(
                    owner.source_revision(),
                    "SW2014-retired-L2-index-member-inclusive-v2+SW-official"
                );
                // Inspect the private source field without adding a public accessor.
                assert!(format!("{owner:?}").contains(&format!("{identity:?}")));
            } else {
                assert!(owner.official_supplement_assets().is_empty());
                assert_eq!(owner.fingerprint(), primary.unwrap().fingerprint());
            }
        }
        // Withhold genuine products only in an isolated copy; never fabricate rows.
        let temporary = tempfile::tempdir().unwrap();
        for relative in ["pit/index_classify_sw2014", "pit/index_member"] {
            copy_real_tree(&root.join(relative), &temporary.path().join(relative));
        }
        let altered = UniverseLake::from_root(temporary.path().to_path_buf());
        assert!(
            altered
                .historical_industries(&ctx, times[1], &symbols)
                .unwrap_err()
                .to_string()
                .contains("no completed observation visible")
        );
        let original = temporary
            .path()
            .join("pit/index_member/checkpoint/_file=l2_801092.SI_N.parquet");
        let withheld = temporary.path().join("withheld-membership");
        assert!(original.starts_with(temporary.path()) && withheld.starts_with(temporary.path()));
        std::fs::rename(&original, &withheld).unwrap();
        assert!(matches!(
            altered.historical_industries(&ctx, times[1], &symbols),
            Err(UniverseError::IngredientMissing { .. })
        ));
    }
    // The held flag is the real failed dependency, not an invented quantity.
    // Use a small genuine CSI300 source projection; full campaign parity is separate.
    const CAP: usize = 4 * 1024 * 1024 * 1024;
    let master = Master::new(&env.archive, &env.registry);
    let pool = env.pool(&master);
    let day = Date::from_civil(2019, 12, 27).unwrap();
    let window = alfars_core::temporal::DateRange::new(day, day).unwrap();
    let fields = [("close".to_owned(), "CNY".to_owned())].into();
    let as_of = Timestamp::from_micros(cutoff.micros() - 1);
    let coverage = env
        .daily_factor_coverage_as_of(&universe, &fields, window, CAP as u64, as_of)
        .unwrap();
    let registered = env
        .materialize_research_execution_inputs(
            &coverage,
            &fields,
            window,
            as_of,
            &ctx,
            CAP as u64,
            &["601258.SH".to_owned()].into(),
        )
        .unwrap();
    assert!(registered.instruments().contains(&asset));
    drop(registered);
    let history = env
        .daily_style_projection_history(&pool, &ctx, &universe, &times, 3, &[asset], CAP)
        .unwrap();
    let grant = CAP - history.retained_budget();
    for (row, _) in times.iter().enumerate() {
        let projected = history.projection(row, &[asset], grant).unwrap();
        let held_row = projected.held_rows()[0];
        assert_eq!(
            projected.observations().panel().instruments()[held_row],
            asset
        );
        assert_eq!(projected.observations().symbols()[held_row], "601258.SH");
        let owner = projected.industries();
        let column = owner.asset_keys().binary_search(&asset.as_u64()).unwrap();
        assert_eq!(owner.industries()[column], "801092.SI");
        assert_eq!(
            owner.official_supplement_assets().contains(&asset.as_u64()),
            row == 1
        );
        if row == 1 {
            assert!(format!("{owner:?}").contains(&format!("{identity:?}")));
        }
    }
    println!(
        "CR182_GENUINE_INDUSTRY asset=601258.SH gap=20191230 source_row=10013 L2=801092.SI held_projection=true neighboring_primary_identity=true missing_product_rejected=true no_entry_backdating=true retrospective_observation=20261001"
    );
}

#[test]
fn data_legacy_industry_inclusive_endpoint_real() {
    let root = crate::testkit::require_tushare_root("legacy inclusive industry endpoint");
    let cfg = TushareConfig {
        endpoint: String::new(),
        token: None,
        save_dir: root,
        config_path: None,
    };
    let interval = |table, unit, symbol_field, closed| {
        let snapshot = PitQuery::checkpoint(table, unit, CUTOFF)
            .unwrap()
            .run(&cfg)
            .unwrap()
            .unwrap();
        let row = (0..snapshot.batch.num_rows())
            .find(|&row| {
                cell_str(&snapshot.batch, symbol_field, row).as_deref() == Some("601212.SH")
                    && cell_date_ymd(&snapshot.batch, "out_date", row)
                        .unwrap()
                        .is_some()
                        == closed
            })
            .expect("authentic matching interval");
        (
            cell_date_ymd(&snapshot.batch, "in_date", row)
                .unwrap()
                .unwrap(),
            cell_date_ymd(&snapshot.batch, "out_date", row).unwrap(),
        )
    };
    let (start, end) = interval("index_member", "l2_801055.SI_N", "con_code", true);
    assert_eq!((start, end), (20170222, Some(20211210)));
    // These are selector boundaries from a real legacy interval. Its exit
    // follows the API's taxonomy switch; this is not a legacy dispatch claim.
    let legacy = [20170221, 20170222, 20211209, 20211210, 20211213]
        .map(|day| membership_active_on(start, end, day, true));
    assert_eq!(legacy, [false, true, true, true, false]);
    let (open_start, open_end) = interval("index_member", "l2_801055.SI_Y", "con_code", false);
    assert_eq!((open_start, open_end), (20230706, None));
    assert!(!membership_active_on(open_start, open_end, 20230705, true));
    assert!(membership_active_on(open_start, open_end, 20230706, true));
    assert!(membership_active_on(open_start, open_end, 20251231, true));

    let (modern_start, modern_end) =
        interval("index_member_all", "l2_801053.SI_N", "ts_code", true);
    let modern_exit = modern_end.expect("authentic closed SW2021 interval");
    assert!(modern_start < modern_exit);
    assert!(membership_active_on(
        modern_start,
        modern_end,
        modern_start,
        false
    ));
    assert!(!membership_active_on(
        modern_start,
        modern_end,
        modern_exit,
        false
    ));
    println!(
        "CR157_BOUNDARIES cutoff={CUTOFF}; legacy={start}/{end:?} {legacy:?}; open={open_start}/{open_end:?}; SW2021={modern_start}/{modern_exit} start=true exit=false"
    );
}

#[test]
fn data_official_industry_gaps_real() {
    let root = crate::testkit::require_tushare_root("official industry gaps");
    let lake = UniverseLake::from_root(root);
    let selection = lake
        .resolve_selection(&UniverseDefinition {
            name: "cr145-hs300".into(),
            base_alias: "hs300".into(),
            base: "000300.SH".into(),
            excludes: vec![],
            axis_fingerprint: String::new(),
            ingredients: BTreeMap::new(),
        })
        .unwrap();
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let registry = DatasetRegistry::new();
    let master = Master::new(&archive, &registry);
    let pool = Pool::new(archive, &master, &registry);
    let ctx = VisibilityCtx::Research(ResearchCtx::new(
        ResearchCutoff::at(Timestamp::from_civil_utc(2026, 10, 4, 1, 39, 27, 0).unwrap()),
        0,
    ));
    for (year, month, day, symbol, expected, supplemented) in [
        (2020, 12, 31, "688009.SH", "801076.SI", true),
        (2021, 7, 30, "603392.SH", "801153.SI", true),
        (2020, 1, 2, "002468.SZ", "801178.SI", false),
        (2024, 6, 17, "000001.SZ", "801783.SI", false),
    ] {
        let at = Timestamp::from_civil_utc(year, month, day, 1, 0, 0, 0).unwrap();
        let owner = lake
            .historical_benchmark_universe(&pool, &ctx, &selection, at)
            .unwrap();
        assert_eq!(owner.industries().asset_keys().len(), 300);
        let asset = crate::sources::stable_instrument_id(symbol).as_u64();
        let column = owner
            .industries()
            .asset_keys()
            .binary_search(&asset)
            .unwrap();
        assert_eq!(owner.industries().industries()[column], expected);
        assert_eq!(
            owner
                .industries()
                .official_supplement_assets()
                .contains(&asset),
            supplemented
        );
        let primary =
            lake.benchmark_universe_with_industry(&pool, &ctx, &selection, at, year == 2020, false);
        if supplemented {
            assert!(primary.is_err());
            assert!(
                owner
                    .industries()
                    .source_revision()
                    .ends_with("+SW-official")
            );
        } else {
            assert_eq!(primary.unwrap().fingerprint(), owner.fingerprint());
            assert!(owner.industries().official_supplement_assets().is_empty());
        }
        if year == 2024 {
            assert_eq!(
                lake.benchmark_universe(&pool, &ctx, &selection, at)
                    .unwrap()
                    .fingerprint(),
                owner.fingerprint()
            );
        }
    }
}

#[test]
fn data_historical_retired_industry_real() {
    let root = crate::testkit::require_tushare_root("historical retired industries");
    let cfg = TushareConfig {
        endpoint: String::new(),
        token: None,
        save_dir: root.clone(),
        config_path: None,
    };
    let lake = UniverseLake::from_root(root.clone());
    let selection = lake
        .resolve_selection(&UniverseDefinition {
            name: "cr165-hs300".into(),
            base_alias: "hs300".into(),
            base: "000300.SH".into(),
            excludes: vec![],
            axis_fingerprint: String::new(),
            ingredients: BTreeMap::new(),
        })
        .unwrap();
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let registry = DatasetRegistry::new();
    let master = Master::new(&archive, &registry);
    let pool = Pool::new(archive, &master, &registry);
    let context = VisibilityCtx::Research(ResearchCtx::new(
        ResearchCutoff::at(Timestamp::from_civil_utc(2026, 10, 4, 1, 39, 27, 0).unwrap()),
        0,
    ));
    let taxonomy = PitQuery::full("index_classify_sw2014", CUTOFF)
        .unwrap()
        .run(&cfg)
        .unwrap()
        .unwrap();
    let mut codes: BTreeSet<_> = (0..taxonomy.batch.num_rows())
        .filter(|&row| cell_str(&taxonomy.batch, "level", row).as_deref() == Some("L2"))
        .map(|row| cell_str(&taxonomy.batch, "index_code", row).unwrap())
        .collect();
    assert_eq!(codes.len(), 104);
    crate::legacy_industry::extend_codes(&mut codes);
    assert_eq!(codes.len(), 115);
    let weights = PitQuery::checkpoint("index_weight", "000300.SH", CUTOFF)
        .unwrap()
        .run(&cfg)
        .unwrap()
        .unwrap();
    let mut export = Vec::new();
    for (year, month, day) in [
        (2010, 1, 4),
        (2011, 1, 4),
        (2014, 1, 2),
        (2019, 12, 31),
        (2020, 1, 2),
        (2024, 6, 17),
    ] {
        let ymd = format!("{year:04}{month:02}{day:02}");
        println!("CR165 resolving {ymd}");
        let at = Timestamp::from_civil_utc(year, month, day, 1, 0, 0, 0).unwrap();
        let owner = lake
            .historical_benchmark_universe(&pool, &context, &selection, at)
            .unwrap();
        let reference = if year < 2021 {
            Some(raw_memberships(&root, &ymd, &codes))
        } else {
            None
        };
        if let Some(reference) = &reference {
            assert_eq!(
                owner.industries().source_revision(),
                crate::legacy_industry::REVISION
            );
            for (asset, industry) in owner
                .industries()
                .asset_keys()
                .iter()
                .zip(owner.industries().industries())
            {
                assert_eq!(
                    reference.get(asset),
                    Some(&BTreeSet::from([industry.clone()])),
                    "{ymd}/{asset}"
                );
            }
        } else {
            assert_eq!(
                owner.fingerprint(),
                lake.benchmark_universe(&pool, &context, &selection, at)
                    .unwrap()
                    .fingerprint()
            );
        }
        let source_day = (0..weights.batch.num_rows())
            .filter_map(|row| cell_date_ymd(&weights.batch, "trade_date", row).unwrap())
            .filter(|value| *value <= ymd.parse::<i64>().unwrap())
            .max()
            .unwrap();
        let original: BTreeMap<_, _> = (0..weights.batch.num_rows())
            .filter(|&row| {
                cell_date_ymd(&weights.batch, "trade_date", row).unwrap() == Some(source_day)
            })
            .map(|row| {
                let symbol = cell_str(&weights.batch, "con_code", row).unwrap();
                (
                    crate::sources::stable_instrument_id(&symbol).as_u64(),
                    (symbol, cell_f64(&weights.batch, "weight", row).unwrap()),
                )
            })
            .collect();
        assert_eq!(
            owner.benchmark().asset_keys(),
            original.keys().copied().collect::<Vec<_>>()
        );
        assert_eq!(owner.pool_snapshot().members.len(), original.len());
        let raw_weights = original
            .values()
            .map(|(_, weight)| *weight)
            .collect::<Vec<_>>();
        let sum: f64 = raw_weights.iter().sum();
        let mut units: Vec<_> = raw_weights
            .iter()
            .take(raw_weights.len() - 1)
            .map(|weight| *weight / sum)
            .collect();
        units.push(1.0 - units.iter().sum::<f64>());
        assert_eq!(
            owner
                .benchmark()
                .raw_percent_weights()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            raw_weights.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            owner
                .benchmark()
                .unit_weights()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            units.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            owner.fingerprint(),
            lake.historical_benchmark_universe(&pool, &context, &selection, at)
                .unwrap()
                .fingerprint()
        );
        export.push(serde_json::json!({"date":ymd,"source_date":source_day,"cutoff":CUTOFF,
            "symbols":original.values().map(|(symbol,_)|symbol).collect::<Vec<_>>(),
            "asset_keys":owner.industries().asset_keys(),"industries":owner.industries().industries(),
            "revision":owner.industries().source_revision(),"raw_weights":raw_weights,"unit_weights":units,
            "fingerprint":owner.fingerprint()}));
        println!(
            "CR165 {ymd}: {} authentic members, exact raw memberships and weight bits",
            original.len()
        );
    }
    let old = VisibilityCtx::Research(ResearchCtx::new(
        ResearchCutoff::at(Timestamp::from_civil_utc(2026, 10, 2, 0, 0, 0, 0).unwrap()),
        0,
    ));
    let at = Timestamp::from_civil_utc(2020, 1, 2, 1, 0, 0, 0).unwrap();
    let error = lake
        .historical_benchmark_universe(&pool, &old, &selection, at)
        .unwrap_err();
    assert!(matches!(error, UniverseError::IngredientMissing { .. }));
    assert!(error.to_string().contains("l2_801031.SI"), "{error}");
    let empty = PitQuery::checkpoint("index_member", "l2_801031.SI_Y", CUTOFF)
        .unwrap()
        .run(&cfg)
        .unwrap()
        .unwrap();
    assert!(empty.is_deleted);
    assert_eq!(empty.batch.num_rows(), 0);
    if let Some(path) = std::env::var_os("ALFARS_RETIRED_INDUSTRY_EXPORT") {
        std::fs::write(path, serde_json::to_vec_pretty(&export).unwrap()).unwrap();
    }
}

fn copy_real_tree(source: &Path, destination: &Path) {
    std::fs::create_dir_all(destination).unwrap();
    for entry in std::fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        let target = destination.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_real_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn raw_memberships(
    root: &Path,
    day: &str,
    l2: &BTreeSet<String>,
) -> BTreeMap<u64, BTreeSet<String>> {
    // Independently join source JSON, not the production parquet resolver.
    let mut pages = BTreeMap::new();
    for directory in std::fs::read_dir(root.join("raw/index_member")).unwrap() {
        for file in std::fs::read_dir(directory.unwrap().path()).unwrap() {
            let mut text = String::new();
            lz4::Decoder::new(std::fs::File::open(file.unwrap().path()).unwrap())
                .unwrap()
                .read_to_string(&mut text)
                .unwrap();
            let raw: serde_json::Value = serde_json::from_str(&text).unwrap();
            let at = raw["observed_at"].as_str().unwrap().to_string();
            if at.as_str() > CUTOFF {
                continue;
            }
            let Some(code) = raw["params"]["index_code"].as_str() else {
                continue;
            };
            if !l2.contains(code) {
                continue;
            }
            let key = (
                code.to_string(),
                raw["params"]["is_new"].as_str().unwrap().to_string(),
                raw["params"]["offset"].as_u64().unwrap_or(0),
            );
            if pages
                .get(&key)
                .is_none_or(|(old, _): &(String, serde_json::Value)| old < &at)
            {
                pages.insert(key, (at, raw));
            }
        }
    }
    let mut memberships: BTreeMap<u64, BTreeSet<String>> = BTreeMap::new();
    for code in l2 {
        for flag in ["N", "Y"] {
            let mut offset = 0;
            let first_at = &pages
                .get(&(code.clone(), flag.into(), 0))
                .expect("complete raw unit")
                .0;
            loop {
                let (observed_at, raw) = pages
                    .get(&(code.clone(), flag.into(), offset))
                    .expect("complete raw page");
                assert!(
                    observed_at >= first_at,
                    "refuse pages from an older refresh"
                );
                let response: serde_json::Value =
                    serde_json::from_str(raw["response_body"].as_str().unwrap()).unwrap();
                let fields = response["data"]["fields"].as_array().unwrap();
                let column = |name| {
                    fields
                        .iter()
                        .position(|v| v.as_str() == Some(name))
                        .unwrap()
                };
                for row in response["data"]["items"].as_array().unwrap() {
                    assert_eq!(row[column("index_code")].as_str().unwrap(), code);
                    let start = row[column("in_date")].as_str().unwrap();
                    let end = row[column("out_date")].as_str();
                    if start <= day && end.is_none_or(|end| end.is_empty() || day <= end) {
                        let symbol = row[column("con_code")].as_str().unwrap();
                        memberships
                            .entry(crate::sources::stable_instrument_id(symbol).as_u64())
                            .or_default()
                            .insert(code.clone());
                    }
                }
                if response["data"]["items"].as_array().unwrap().len() < 2000 {
                    break;
                }
                offset += 2000;
            }
        }
    }
    memberships
}

#[test]
fn data_historical_industry_membership_real() {
    let root = crate::testkit::require_tushare_root("data_historical_industry_membership_real");
    let lake = UniverseLake::from_root(root.clone());
    let selection = lake
        .resolve_selection(&UniverseDefinition {
            name: "cr144-hs300".into(),
            base_alias: "hs300".into(),
            base: "000300.SH".into(),
            excludes: vec![],
            axis_fingerprint: String::new(),
            ingredients: BTreeMap::new(),
        })
        .unwrap();
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let registry = DatasetRegistry::new();
    let master = Master::new(&archive, &registry);
    let pool = Pool::new(archive, &master, &registry);
    let context = VisibilityCtx::Research(ResearchCtx::new(
        ResearchCutoff::at(Timestamp::from_civil_utc(2026, 10, 4, 1, 39, 27, 0).unwrap()),
        0,
    ));
    let at = Timestamp::from_civil_utc(2020, 1, 2, 1, 0, 0, 0).unwrap();
    let owner = lake
        .historical_benchmark_universe(&pool, &context, &selection, at)
        .unwrap();
    assert_eq!(owner.pool_snapshot().members.len(), 300);
    assert_eq!(
        owner.industries().source_revision(),
        "SW2014-retired-L2-index-member-inclusive-v2"
    );
    let cfg = TushareConfig {
        endpoint: String::new(),
        token: None,
        save_dir: root.clone(),
        config_path: None,
    };
    let taxonomy = PitQuery::full("index_classify_sw2014", CUTOFF)
        .unwrap()
        .run(&cfg)
        .unwrap()
        .unwrap();
    let mut l2: BTreeSet<String> = (0..taxonomy.batch.num_rows())
        .filter(|&r| cell_str(&taxonomy.batch, "level", r).as_deref() == Some("L2"))
        .map(|r| cell_str(&taxonomy.batch, "index_code", r).unwrap())
        .collect();
    assert_eq!(l2.len(), 104);
    crate::legacy_industry::extend_codes(&mut l2);
    let reference = raw_memberships(&root, "20200102", &l2);
    for (asset, actual) in owner
        .industries()
        .asset_keys()
        .iter()
        .zip(owner.industries().industries())
    {
        assert_eq!(
            reference.get(asset),
            Some(&BTreeSet::from([actual.clone()])),
            "asset {asset}"
        );
    }
    let golden = crate::sources::stable_instrument_id("601212.SH").as_u64();
    let index = owner
        .industries()
        .asset_keys()
        .iter()
        .position(|v| *v == golden)
        .unwrap();
    assert_eq!(owner.industries().industries()[index], "801055.SI");
    let golden_snapshot = PitQuery::checkpoint("index_member", "l2_801055.SI_N", CUTOFF)
        .unwrap()
        .run(&cfg)
        .unwrap()
        .unwrap();
    let golden_row = (0..golden_snapshot.batch.num_rows())
        .find(|&r| {
            cell_str(&golden_snapshot.batch, "con_code", r).as_deref() == Some("601212.SH")
                && cell_date_ymd(&golden_snapshot.batch, "in_date", r).unwrap() == Some(20170222)
        })
        .unwrap();
    let start = cell_date_ymd(&golden_snapshot.batch, "in_date", golden_row)
        .unwrap()
        .unwrap();
    let end = cell_date_ymd(&golden_snapshot.batch, "out_date", golden_row).unwrap();
    assert_eq!(end, Some(20211210));
    assert!(!membership_active_on(start, end, 20170221, true));
    assert!(membership_active_on(start, end, 20170222, true));
    assert!(membership_active_on(start, end, 20211209, true));
    assert!(membership_active_on(start, end, 20211210, true));
    assert!(!membership_active_on(start, end, 20211213, true));
    let repeated = lake
        .historical_benchmark_universe(&pool, &context, &selection, at)
        .unwrap();
    assert_eq!(owner.fingerprint(), repeated.fingerprint());

    let last_legacy_at = Timestamp::from_civil_utc(2021, 7, 29, 1, 0, 0, 0).unwrap();
    // TuShare's legacy index record for 688009.SH starts20230925; its
    // classification record starts20190708. A21 forbids filling this gap
    // from the other endpoint before the cross-section's source switch.
    let last_legacy = lake
        .benchmark_universe_with_industry(&pool, &context, &selection, last_legacy_at, true, false)
        .unwrap_err();
    assert!(last_legacy.to_string().contains(
        "688009.SH has no active SW2014-retired-L2-index-member-inclusive-v2-L2 membership"
    ));

    // The old API remains available, and post-switch identities are exact.
    for (year, month, day) in [(2021, 7, 30), (2024, 6, 17)] {
        let at = Timestamp::from_civil_utc(year, month, day, 1, 0, 0, 0).unwrap();
        let old = lake.benchmark_universe(&pool, &context, &selection, at);
        let historical =
            lake.benchmark_universe_with_industry(&pool, &context, &selection, at, false, false);
        match (old, historical) {
            (Ok(old), Ok(historical)) => {
                assert_eq!(old.fingerprint(), historical.fingerprint());
                assert_eq!(old.benchmark(), historical.benchmark());
                assert_eq!(old.industries(), historical.industries());
            }
            (Err(old), Err(historical)) if year == 2021 => {
                // Existing SW2021 coverage has its own gap on the switch day.
                assert!(
                    old.to_string()
                        .contains("603392.SH has no active SW2021-L2 membership")
                );
                assert_eq!(old.to_string(), historical.to_string());
            }
            result => panic!("SW2021 owner parity: {result:?}"),
        }
    }
    let earlier = Timestamp::from_civil_utc(2019, 12, 31, 1, 0, 0, 0).unwrap();
    assert_eq!(
        lake.historical_benchmark_universe(&pool, &context, &selection, earlier)
            .unwrap()
            .pool_snapshot()
            .members
            .len(),
        300
    );
    let old_cutoff = VisibilityCtx::Research(ResearchCtx::new(
        ResearchCutoff::at(Timestamp::from_civil_utc(2026, 9, 30, 0, 0, 0, 0).unwrap()),
        0,
    ));
    assert!(matches!(
        lake.historical_benchmark_universe(&pool, &old_cutoff, &selection, at),
        Err(UniverseError::IngredientMissing { .. })
    ));

    let state = crate::tushare::FetchState::load(&cfg.state_path()).unwrap();
    let bootstrap_at = state.tables["index_member"]["pit_baseline_at"]
        .as_str()
        .unwrap();
    let cold_unit = "l2_801011.SI_Y";
    assert!(
        PitQuery::checkpoint("index_member", cold_unit, bootstrap_at)
            .unwrap()
            .run(&cfg)
            .unwrap()
            .is_none(),
        "confirmed empties must not be backdated to table bootstrap"
    );
    assert!(
        PitQuery::checkpoint("index_member", cold_unit, CUTOFF)
            .unwrap()
            .run(&cfg)
            .unwrap()
            .unwrap()
            .is_deleted
    );

    // Fault injection into an isolated copy of authentic observations. No
    // fabricated market rows or mutation of the configured lake.
    let temporary = tempfile::tempdir().unwrap();
    for relative in [
        "hive/trade_cal",
        "pit/index_classify_sw2014",
        "pit/index_member",
        "pit/index_weight/checkpoint/_file=000300.SH.parquet",
    ] {
        copy_real_tree(&root.join(relative), &temporary.path().join(relative));
    }
    let altered = UniverseLake::from_root(temporary.path().to_path_buf());
    let original_dir = temporary
        .path()
        .join("pit/index_member/checkpoint/_file=l2_801055.SI_N.parquet");
    let withheld_dir = temporary.path().join("withheld-membership");
    assert!(
        original_dir.starts_with(temporary.path()) && withheld_dir.starts_with(temporary.path())
    );
    std::fs::rename(&original_dir, &withheld_dir).unwrap();
    assert!(matches!(
        altered.historical_benchmark_universe(&pool, &context, &selection, at),
        Err(UniverseError::IngredientMissing { .. })
    ));
    std::fs::rename(&withheld_dir, &original_dir).unwrap();
    let current = temporary.path().join("index_member/l2_801055.SI_N.parquet");
    let logical = Path::new("checkpoint/l2_801055.SI_N.parquet");
    let publish = |batch: &RecordBatch, step| {
        crate::tushare::hive::publish_file_versioned(
            &current,
            &temporary.path().join("pit"),
            "index_member",
            logical,
            &format!("20261001T2359{step:02}000000000Z"),
            batch,
        )
        .unwrap();
    };
    let duplicate = arrow::compute::concat_batches(
        &golden_snapshot.batch.schema(),
        [&golden_snapshot.batch, &golden_snapshot.batch],
    )
    .unwrap();
    publish(&duplicate, 0);
    let deduplicated = altered
        .historical_benchmark_universe(&pool, &context, &selection, at)
        .unwrap();
    assert_eq!(
        deduplicated.industries().industries(),
        owner.industries().industries()
    );
    let wrong_unit = PitQuery::checkpoint("index_member", "l2_801053.SI_N", CUTOFF)
        .unwrap()
        .run(&cfg)
        .unwrap()
        .unwrap();
    assert!(wrong_unit.batch.num_rows() > 0);
    publish(&wrong_unit.batch, 1);
    assert!(
        altered
            .historical_benchmark_universe(&pool, &context, &selection, at)
            .unwrap_err()
            .to_string()
            .contains("wrong index_code")
    );
    publish(&golden_snapshot.batch, 2);
    crate::tushare::hive::delete_file_versioned(
        &current,
        &temporary.path().join("pit"),
        "index_member",
        logical,
        "20261001T235903000000000Z",
    )
    .unwrap();
    let tombstone_error = altered
        .benchmark_universe_with_industry(&pool, &context, &selection, at, true, false)
        .unwrap_err();
    assert!(matches!(tombstone_error, UniverseError::Coverage { .. }));
    assert!(tombstone_error.to_string().contains("no active"));
    assert!(
        altered
            .historical_benchmark_universe(&pool, &context, &selection, at)
            .unwrap_err()
            .to_string()
            .contains("no completed observation visible")
    );
    println!(
        "CR144: 300/300 authentic raw memberships match; golden601212=801055.SI; SW2021 parity and old-cutoff isolation exact"
    );
}
