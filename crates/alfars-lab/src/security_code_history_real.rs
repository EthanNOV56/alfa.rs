//! Genuine public-entry regression; isolated metadata store, no campaign run.
use super::*;
use alfars_audit::{AuditEngine, SignerHandle};
use alfars_core::ids::StorageHandle;
use alfars_core::time::{Date, DateRange, SystemClock, Timestamp};
use alfars_persistence::PersistenceStore;

#[test]
#[ignore = "Requires admitted issuer evidence and genuine TuShare/catalog configuration"]
fn security_code_history_lab_entry_real() {
    let _serial = alfars_data::legacy::research::factor_coverage::tests::REAL_LAKE
        .lock()
        .unwrap();
    let config_path =
        std::path::PathBuf::from(std::env::var_os("ALFARS_CODE_HISTORY_CONSUMER_CONFIG").unwrap());
    let output =
        std::path::PathBuf::from(std::env::var_os("ALFARS_CODE_HISTORY_CONSUMER_OUTPUT").unwrap());
    std::fs::create_dir(&output).unwrap();
    // The helper owns every case's Lab, source, coverage, and metadata. Its
    // return drops them before the next case admits the same 4 GiB plan.
    public_entry_case(&config_path, &output, false);
    let pair_output = output.join("pair");
    std::fs::create_dir(&pair_output).unwrap();
    public_entry_case(&config_path, &pair_output, true);
    AlfarsLab::verify_full_driver_startup(&output.join("full-driver-startup"));
}

fn public_entry_case(config_path: &std::path::Path, output: &std::path::Path, pair: bool) {
    let mut config = alfars_data::load_config(config_path).unwrap();
    assert_eq!(config.sources.len(), 1);
    assert_eq!(config.sources[0].name, "tushare_daily");
    assert!(
        !config.sources[0]
            .params
            .contains_key("security_code_history")
    );
    config.sources[0].params.insert(
        "security_code_history".into(),
        std::env::var("ALFARS_CODE_HISTORY_MANIFEST").unwrap(),
    );
    config.sources[0].params.insert(
        "security_code_history_sha256".into(),
        "cb3f466a3e4c9667539f7a9917bf18b082ad21174d26013ee5c8199608afbe29".into(),
    );
    assert!(
        !config.sources[0]
            .params
            .contains_key("security_code_history_second")
    );
    assert!(
        !config.sources[0]
            .params
            .contains_key("security_code_history_second_sha256")
    );
    if pair {
        config.sources[0].params.insert(
            "security_code_history_second".into(),
            std::env::var("ALFARS_CODE_HISTORY_SECOND_MANIFEST").unwrap(),
        );
        config.sources[0].params.insert(
            "security_code_history_second_sha256".into(),
            "918f4e4814aaf7341ae5189aec6ab1f45203c74e580b9e7ee3817083ef13ebb1".into(),
        );
    }
    let inclusive_cutoff = if pair {
        1_792_148_932_144_013_u64
    } else {
        1_791_285_288_204_956_u64
    };
    let exclusive_cutoff = inclusive_cutoff.checked_add(1).unwrap();
    let universe_name = if pair {
        "cr184-pair-entry"
    } else {
        "cr179-entry"
    };
    let env = alfars_data::assemble(&config).unwrap();
    let clock = Box::new(SystemClock::new());
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(0));
    let mut lab = AlfarsLab::new(
        clock,
        PersistenceStore::new(
            StorageHandle(0),
            if pair {
                "cr184-pair-public-entry"
            } else {
                "cr179-public-entry"
            }
            .into(),
        ),
        audit,
    );
    lab.bind_profile(&env.scope, None);
    lab.bind_data_env(env);
    let (mut warehouse, profile) = load_factor_warehouse_config(config_path).unwrap().unwrap();
    warehouse.root = output.join("warehouse");
    lab.bind_factor_warehouse(warehouse, profile).unwrap();
    let missing = lab
        .universe_define("missing-cutoff", "free_cap_top(4000)", vec![], None)
        .unwrap_err();
    assert!(format!("{missing:?}").contains("cutoff"));
    if pair {
        // Setting B to the second observation gives Data B-1, which must fail.
        // A later successful definition cannot excuse this rejected boundary.
        lab.set_cutoff(Timestamp::from_micros(inclusive_cutoff))
            .unwrap();
        let early = lab
            .universe_define("too-early-pair-cutoff", "free_cap_top(4000)", vec![], None)
            .unwrap_err();
        let detail = format!("{early:?}");
        assert!(
            detail.contains("observation") && detail.contains("cutoff"),
            "{detail}"
        );
    }
    // Lab's Instant boundary is exclusive; the Data snapshot receives B-1.
    lab.set_cutoff(Timestamp::from_micros(exclusive_cutoff))
        .unwrap();
    let definition = lab
        .universe_define(universe_name, "free_cap_top(4000)", vec![], None)
        .unwrap();
    assert!(!definition.axis_fingerprint.is_empty());
    // Alpha106 uses ts_delay(close,20). Keep genuine warm-up from the fixed
    // 2005-04-29 catalog start, matching the existing catalog source anchor.
    let day = Date::from_civil(2005, 6, 15).unwrap();
    let members = lab.universe_members(universe_name, day).unwrap();
    assert!(!members.is_empty());
    assert!(!members.iter().any(|symbol| symbol == "000043.SZ"));
    if pair {
        assert!(!members.iter().any(|symbol| symbol == "000022.SZ"));
        for canonical in ["001872.SZ", "001914.SZ"] {
            assert!(
                members.iter().any(|symbol| symbol == canonical),
                "missing {canonical}"
            );
        }
    }
    let id = "daily-v1-7ee6491ad91add07f59731e625689330979b644a3b588d27cfa5312f543e34fe";
    let minimum = lab
        .factor_definition(id)
        .unwrap()
        .warmup
        .minimum_observations;
    let plan = lab
        .plan_strat_catalog(
            universe_name,
            DateRange::new(day, day).unwrap(),
            Some(vec![id.into()]),
            4 * 1024 * 1024 * 1024,
            None,
        )
        .unwrap();
    let store = lab.factor_warehouse.as_ref().unwrap();
    let source = strat_catalog_source::CatalogSource::load(store, &plan.plan_id).unwrap();
    let coverage = source.inputs().coverage();
    assert_eq!(
        coverage.days.first().unwrap().date,
        Date::from_civil(2005, 4, 29).unwrap()
    );
    assert_eq!(coverage.days.last().unwrap().date, day);
    assert!(coverage.days.len() as u64 > minimum);
    let context = coverage.security_code_history.as_ref().unwrap();
    assert_eq!(context.run_cutoff_micros(), inclusive_cutoff);
    assert!(!coverage.symbols.contains(&"000043.SZ".into()));
    context.validate().unwrap();
    if pair {
        strat_catalog_source::verify_pair_context_metadata(context);
        assert!(matches!(
            context,
            alfars_data::legacy::research::SecurityCodeHistorySnapshot::Pair(_)
        ));
        assert_eq!(context.schema_version(), "security-code-history-context.v2");
        assert_eq!(context.source_name(), "tushare_daily");
        assert_eq!(context.profiles().len(), 2);
        for (profile, (canonical, previous)) in context
            .profiles()
            .iter()
            .zip([("001872.SZ", "000022.SZ"), ("001914.SZ", "000043.SZ")])
        {
            assert_eq!(profile.canonical_symbol(), canonical);
            assert_eq!(profile.previous_symbol(), previous);
            assert_eq!(profile.source_name(), context.source_name());
            assert_eq!(profile.run_cutoff_micros(), inclusive_cutoff);
            assert!(
                coverage.symbols.iter().any(|symbol| symbol == canonical),
                "missing {canonical}"
            );
            assert!(!coverage.symbols.iter().any(|symbol| symbol == previous));
        }
    } else {
        assert!(matches!(
            context,
            alfars_data::legacy::research::SecurityCodeHistorySnapshot::Legacy(_)
        ));
    }
    let operators = alfars_expr::OperatorRegistry::platform();
    let expression = alfars_expr::parse_checked_program("1d:close", &operators).unwrap();
    let days = coverage.days.len();
    let assets = coverage.symbols.len();
    let legacy_expression =
        scheduler::onboarding_expression_allocation(&expression, days, assets, 0, u64::MAX)
            .unwrap();
    let legacy_execution =
        scheduler::factor_allocation_plan_with_source(days, assets, 0, u64::MAX, None).unwrap();
    let mut allocation_checks = Vec::with_capacity(2);
    for snapshot in [None, Some(context)] {
        let exact = scheduler::onboarding_expression_allocation_with_code_history(
            &expression,
            days,
            assets,
            0,
            u64::MAX,
            snapshot,
        )
        .unwrap();
        assert_eq!(
            scheduler::onboarding_expression_allocation_with_code_history(
                &expression,
                days,
                assets,
                0,
                exact,
                snapshot
            )
            .unwrap(),
            exact
        );
        assert!(
            scheduler::onboarding_expression_allocation_with_code_history(
                &expression,
                days,
                assets,
                0,
                exact - 1,
                snapshot
            )
            .is_err()
        );
        let execution = scheduler::factor_allocation_plan_with_code_history(
            days,
            assets,
            0,
            u64::MAX,
            None,
            snapshot,
        )
        .unwrap();
        let exact_execution = execution.planned_peak_bytes;
        assert_eq!(
            scheduler::factor_allocation_plan_with_code_history(
                days,
                assets,
                0,
                exact_execution,
                None,
                snapshot
            )
            .unwrap()
            .planned_peak_bytes,
            exact_execution
        );
        assert!(
            scheduler::factor_allocation_plan_with_code_history(
                days,
                assets,
                0,
                exact_execution - 1,
                None,
                snapshot
            )
            .is_err()
        );
        if snapshot.is_none() {
            assert_eq!(exact, legacy_expression);
            assert_eq!(execution, legacy_execution);
        } else {
            assert!(exact > legacy_expression);
            assert!(exact_execution > legacy_execution.planned_peak_bytes);
        }
        allocation_checks.push(serde_json::json!({
            "context_present": snapshot.is_some(), "days": days, "assets": assets,
            "expression_exact": exact, "expression_one_byte_short": exact - 1,
            "execution_exact": exact_execution, "execution_one_byte_short": exact_execution - 1,
            "exact_passed": true, "one_byte_short_rejected": true
        }));
    }
    let result = serde_json::json!({"plan": plan, "definition": definition,
        "members": members, "context": context, "pair": pair,
        "inclusive_cutoff": inclusive_cutoff, "exclusive_cutoff": exclusive_cutoff,
        "allocation_checks": allocation_checks,
        "qualification": "One genuine selection day with required warm-up; public definition and planning only; no campaign or warehouse admission"});
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output.join("public-entry.json"))
        .unwrap();
    serde_json::to_writer_pretty(&file, &result).unwrap();
    file.sync_all().unwrap();
}
