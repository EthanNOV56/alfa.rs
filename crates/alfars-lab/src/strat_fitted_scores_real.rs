//! Test-only capture of genuine library inputs; no generic market-wide resync.
use super::*;
use alfars_audit::{AuditEngine, SignerHandle};
use alfars_core::ids::StorageHandle;
use alfars_core::time::{Date, SystemClock, Timestamp};
use alfars_persistence::PersistenceStore;

#[test]
#[ignore = "requires the genuine fitted-score plan, config and artifact directory"]
fn strat_fitted_catalog_inputs_real() {
    fitted_catalog_inputs_real();
}

fn fitted_catalog_inputs_real() {
    let directory =
        std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FITTED_ORACLE_DIR").unwrap());
    let real = directory.parent().unwrap();
    let plan: crate::factor_onboarding::OnboardingPlan =
        serde_json::from_slice(&std::fs::read(real.join("plan.json")).unwrap()).unwrap();
    let config = real.join("factor-warehouse.toml");
    let clock = Box::new(SystemClock::new());
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(0));
    let mut lab = AlfarsLab::new(
        clock,
        PersistenceStore::new(StorageHandle(0), "fitted-real-reference".into()),
        audit,
    );
    let env = alfars_data::from_config(&config).unwrap();
    lab.bind_profile(&env.scope, None);
    lab.bind_data_env(env);
    let (warehouse, profile) = crate::load_factor_warehouse_config(&config)
        .unwrap()
        .unwrap();
    lab.bind_factor_warehouse(warehouse, profile).unwrap();
    let cutoff = chrono::DateTime::parse_from_rfc3339("2026-10-02T02:50:13.636381Z")
        .unwrap()
        .timestamp_micros();
    lab.set_cutoff(Timestamp::from_micros(cutoff.try_into().unwrap()))
        .unwrap();
    let cap = 4 * 1024 * 1024 * 1024;
    let selection = lab.select_lgbm_catalog(&plan.plan_id, 0.70, cap).unwrap();
    assert_eq!(selection.summary().pool.len(), 3);
    assert_eq!(selection.summary().selected.len(), 3);
    let fit = DateRange::new(
        Date::from_civil(2019, 10, 8).unwrap(),
        Date::from_civil(2019, 12, 31).unwrap(),
    )
    .unwrap();
    let inference = DateRange::new(
        Date::from_civil(2020, 1, 2).unwrap(),
        Date::from_civil(2020, 1, 17).unwrap(),
    )
    .unwrap();
    let model = lab
        .research_lgbm_catalog(&selection, fit, inference, 6, 8, cap)
        .unwrap();
    let first = model
        .baseline()
        .signal
        .rows
        .iter()
        .position(|d| d.date() == fit.start)
        .unwrap();
    let begin = first * model.baseline().signal.instruments.len();
    let report = serde_json::json!({
        "selection": selection.summary(),
        "factor_fingerprints": model.baseline().factor_fingerprints,
        "input_version_fingerprints": model.baseline().input_version_fingerprints,
        "windows": model.windows(),
        "fitted_dates": model.fitted_dates(),
        "fitted_values": model.fitted_values(),
        "fitted_missing": model.fitted_missing(),
        "fitted_summary": model.fitted_summary(),
        "oos_values": &model.values()[begin..],
        "oos_missing": &model.missing()[begin..],
        "labels": &model.label().panel.values[begin..],
    });
    serde_json::to_writer(
        std::fs::File::create(directory.join("native-model.json")).unwrap(),
        &report,
    )
    .unwrap();
    println!(
        "FITTED_REAL_INPUTS dates={} assets={} features={} fit_cells={}",
        model.baseline().signal.rows.len() - first,
        model.baseline().signal.instruments.len(),
        selection.summary().selected.len(),
        model.fitted_values().len()
    );
}

#[test]
#[ignore = "requires original genuine CR-156 reference and a separate writable export directory"]
fn strat_library_disk_training_real() {
    fitted_catalog_inputs_real();
    let source =
        std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FITTED_REFERENCE_DIR").unwrap());
    let actual =
        std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FITTED_ORACLE_DIR").unwrap());
    assert_ne!(
        source.canonicalize().unwrap(),
        actual.canonicalize().unwrap()
    );
    let read = |root: &std::path::Path| -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(root.join("native-model.json")).unwrap()).unwrap()
    };
    let reference = read(&source);
    let output = read(&actual);
    for key in [
        "selection",
        "factor_fingerprints",
        "input_version_fingerprints",
        "fitted_dates",
        "fitted_values",
        "fitted_missing",
        "oos_values",
        "oos_missing",
        "labels",
    ] {
        assert_eq!(
            output[key], reference[key],
            "original dense consumer mismatch: {key}"
        );
    }
    // CR-167 changes only this explanatory capability qualification. Retain
    // every other fitted identity/mask/number in the original dense anchor.
    let mut actual_summary = output["fitted_summary"].clone();
    let mut prior_summary = reference["fitted_summary"].clone();
    assert_eq!(
        actual_summary
            .as_object_mut()
            .unwrap()
            .remove("qualification")
            .unwrap(),
        "Training-period diagnostic using the initial fitted model or weights and potentially full-fit feature selection; not OOS evidence, admission or standalone execution authority. The sealed parent may authorize retrospective research replay."
    );
    assert_eq!(
        prior_summary
            .as_object_mut()
            .unwrap()
            .remove("qualification")
            .unwrap(),
        "Training-period diagnostic using the initial fitted model or weights and potentially full-fit feature selection; not OOS evidence, admission or executable through existing research replay."
    );
    assert_eq!(actual_summary, prior_summary);
    assert_eq!(output["windows"].as_array().unwrap().len(), 2);
    for (left, right) in output["windows"]
        .as_array()
        .unwrap()
        .iter()
        .zip(reference["windows"].as_array().unwrap())
    {
        for key in [
            "training_start",
            "training_end",
            "inference_start",
            "inference_end",
            "training_samples",
            "feature_importance",
            "model_text",
        ] {
            assert_eq!(left[key], right[key], "original window mismatch: {key}");
        }
    }
    println!(
        "DISK_LIBRARY_REAL original_dense_fitted_oos_masks_labels_selection_exact=true windows=2"
    );
}

#[test]
#[ignore = "requires the actual disk-consumer output from strat_library_disk_training_real"]
fn strat_catalog_disk_selection_real() {
    let read = |name: &str| -> serde_json::Value {
        let root = std::path::PathBuf::from(std::env::var_os(name).unwrap());
        serde_json::from_slice(&std::fs::read(root.join("native-model.json")).unwrap()).unwrap()
    };
    let actual = read("ALFARS_TEST_FITTED_ORACLE_DIR");
    let reference = read("ALFARS_TEST_FITTED_REFERENCE_DIR");
    assert_eq!(actual["selection"], reference["selection"]);
    assert_eq!(actual["selection"]["correlation_comparisons"], 3);
    assert_eq!(actual["selection"]["pool"].as_array().unwrap().len(), 3);
    println!(
        "DISK_CATALOG_REAL original_greedy_order_strength_pair_counts_correlations_origins_exact=true"
    );
}
