//! Private full-period runner using the already verified native score-owner boundary.
//! Completed portfolio reuse is deliberately separate from factor/refit cache reuse.
use super::*;

fn bounded_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    assert!(std::fs::metadata(path).unwrap().len() <= 16 * 1024 * 1024);
    serde_json::from_reader(BufReader::new(File::open(path).unwrap())).unwrap()
}

#[test]
#[ignore = "full genuine research; requires accepted N3, complete terminal sources and final launch gates"]
fn native_full_campaign_real() {
    run_native_campaign(CampaignStage::Full);
}

#[test]
#[ignore = "genuine full498 selection and shared admission only; no model fitting or replay"]
fn native_selected_admission_real() {
    run_native_campaign(CampaignStage::SelectedAdmission);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CampaignStage {
    Full,
    SelectedAdmission,
}

fn run_native_campaign(stage: CampaignStage) {
    let _serial = alfars_data::legacy::research::factor_coverage::tests::REAL_LAKE
        .lock()
        .unwrap();
    let root = PathBuf::from(std::env::var_os("ALFARS_TEST_NATIVE_CAMPAIGN_ROOT").unwrap());
    let source_root =
        PathBuf::from(std::env::var_os("ALFARS_TEST_NATIVE_ALLOCATION_ROOT").unwrap());
    assert!(root.is_dir() && source_root.is_dir());
    assert!(std::env::var_os("ALFARS_TEST_FULL_REPLAY_DIR").is_none());
    assert!(std::env::var_os("ALFARS_TEST_FULL_OPT_DIR").is_none());
    let cache = PathBuf::from(std::env::var_os("ALFARS_RESEARCH_CACHE").unwrap());
    assert!(cache.is_absolute());
    let original: crate::StratCatalogPlanSummary = bounded_json(&PathBuf::from(
        std::env::var_os("ALFARS_TEST_ORIGINAL_SOURCE_PLAN").unwrap(),
    ));
    let plan: crate::StratCatalogPlanSummary =
        bounded_json(&source_root.join("corrected-plan.json"));
    let fit = window((2010, 1, 4), (2019, 12, 31));
    let inference = window((2020, 1, 2), (2025, 12, 31));
    let replay = window((2010, 1, 4), (2025, 12, 31));
    assert_eq!(original.definition_ids.len(), 498);
    assert_eq!(plan.definition_ids, original.definition_ids);
    assert_eq!(plan.library_version, "daily-v1-alpha190-domain-missing-v1");
    assert_eq!(plan.library_version, original.library_version);
    assert_eq!(plan.selection_window, fit);
    assert_eq!(original.selection_window, fit);
    assert_eq!(plan.calculation_window, original.calculation_window);
    assert_eq!(plan.universe.name, original.universe.name);
    assert_eq!(plan.universe.base_alias, original.universe.base_alias);
    assert_eq!(original.universe.base, "free_cap_top(4000)");
    assert_eq!(original.universe.excludes, ["listed_lt:2y"]);
    assert_eq!(plan.universe.base, "free_cap_top(4000)");
    assert_eq!(plan.universe.excludes, ["listed_lt:2y"]);
    let (mut lab, binding) = full_driver_lab(&source_root, false);
    lab.universe_define(
        &original.universe.name,
        &original.universe.base_alias,
        original.universe.excludes.clone(),
        None,
    )
    .unwrap();
    assert_eq!(
        lab.load_universes().unwrap().get(&plan.universe.name),
        Some(&plan.universe)
    );
    validate_replay_plan(&mut lab, &plan, EXCHANGE_CATALOG).unwrap();
    {
        let source = crate::strat_catalog_source::CatalogSource::load(
            lab.factor_warehouse.as_ref().unwrap(),
            &plan.plan_id,
        )
        .unwrap();
        validate_full_driver_source(&lab, binding, source.inputs());
    }
    let termination = lab
        .research_termination_source(CAP)
        .unwrap()
        .expect("full campaign requires an admitted full-coverage termination catalog");
    let output = root.join(match stage {
        CampaignStage::Full => "results",
        CampaignStage::SelectedAdmission => "selected-admission",
    });
    // A fresh attempt never overwrites or silently incorporates predecessor outputs.
    std::fs::create_dir(&output).unwrap();
    crate::research_termination::write_sidecar(
        &termination,
        &output.join("termination-policy.json"),
    )
    .unwrap();
    let history_context = lab
        .data_env
        .as_ref()
        .unwrap()
        .env
        .code_history_snapshot(
            "tushare_daily",
            Some(Timestamp::from_micros(
                binding.cutoff_exclusive().checked_sub(1).unwrap(),
            )),
        )
        .unwrap()
        .unwrap();
    write_new(
        &output.join("run.json"),
        &serde_json::json!({
            "schema":match stage {
                CampaignStage::Full => "private-native-full-campaign.v1",
                CampaignStage::SelectedAdmission => "private-native-selected-admission.v1",
            }, "run_id":uuid::Uuid::new_v4().to_string(),
            "compiled_source":alfars_core::provenance::source_build_id(), "plan":plan,
            "binding":binding,"cutoff":binding.cutoff_exclusive(),
            "security_code_history":&history_context,
            "binding_reservation_bytes":FULL_DRIVER_BINDING_BYTES,
            "fit_window":fit, "inference_window":inference, "replay_window":replay,
            "cadence_days":25, "n_estimators":64, "seed":17, "threads":1,
            "max_abs_spearman":0.70, "computation_family_budget_bytes":CAP,
            "cache_directory":cache, "termination_policy":crate::research_termination::tag(Some(&termination)),
            "restart":"Complete factor/refit units use validated cache keys; unfinished replay restarts. This entry does not mix or skip prior portfolio exports.",
            "qualification":match stage {
                CampaignStage::Full => "Genuine fitted IS2010-2019 and OOS2020-2025, single position lag and actual2019 carry; historical research, no financing or borrow model.",
                CampaignStage::SelectedAdmission => "Genuine selection and preparation admission only; no fitted scores, model, replay, carry or financial results are produced.",
            }
        }),
    );
    drop(history_context);
    let identity = digest(&output.join("run.json"));
    println!("NATIVE_CAMPAIGN_STAGE selection");
    let selection_driver = 128 * 1024 * 1024
        + FULL_DRIVER_BINDING_BYTES
        + 8 * alfars_core::codec::canonical_json::canonical_json_exact_len(&(&original, &plan))
            .expect("canonical json len") // policy: allow-expect
        + termination.estimated_allocation_bytes();
    let selection = lab
        .select_lgbm_catalog(
            &plan.plan_id,
            0.70,
            CAP.checked_sub(selection_driver).unwrap(),
        )
        .unwrap();
    write_new(&output.join("selection.json"), selection.summary());
    let selected: Vec<_> = selection
        .summary()
        .selected
        .iter()
        .map(|v| v.definition_id.clone())
        .collect();
    let driver_bytes = 128 * 1024 * 1024
        + FULL_DRIVER_BINDING_BYTES
        + 8 * alfars_core::codec::canonical_json::canonical_json_exact_len(&(&original, &plan, &selected, selection.summary()))
            .unwrap()
        + termination.estimated_allocation_bytes();
    let grant = CAP.checked_sub(driver_bytes).unwrap();
    let permit = NativeReplayPermit(());
    if stage == CampaignStage::SelectedAdmission {
        let admission = lab.admit_lgbm_catalog_with_projection(
            &selection,
            fit,
            inference,
            25,
            64,
            grant,
            super::super::super::ResearchProjection::Native(permit),
        );
        // Preserve a real rejection before the test exits. A successful receipt
        // still cannot stand in for full official-source or benchmark admission.
        write_new(
            &output.join("admission.json"),
            &serde_json::json!({
                "schema":"private-native-selected-admission-result.v1",
                "compiled_source":alfars_core::provenance::source_build_id(), "run_identity":identity,
                "binding":binding,"cutoff":binding.cutoff_exclusive(),
                "plan_id":plan.plan_id, "selected_count":selected.len(),
                "selected_definition_ids":selected,
                "selection_driver_bytes":selection_driver, "driver_bytes":driver_bytes,
                "caller_grant":grant, "termination_bytes":termination.estimated_allocation_bytes(),
                "termination_policy":crate::research_termination::tag(Some(&termination)),
                "preparation":admission.as_ref().ok(),
                "error":admission.as_ref().err().map(|error| format!("{error:?}")),
                "full_notice_coverage":"requires_separate_exact_catalog_acceptance",
                "benchmark_pair_admission":"separate_obligation",
                "financial_results_created":false,
                "qualification":"This genuine selection and admission bind only the actual catalog and grant recorded here; no full-campaign or final source-coverage acceptance."
            }),
        );
        admission.unwrap();
        println!("NATIVE_SELECTED_ADMISSION_COMPLETE no_fitting=true no_replay=true");
        return;
    }
    {
        println!("NATIVE_CAMPAIGN_STAGE lightgbm_features_and_refits");
        let model = lab
            .research_lgbm_catalog_with_projection(
                &selection,
                fit,
                inference,
                25,
                64,
                grant,
                super::super::super::ResearchProjection::Native(permit),
            )
            .unwrap();
        // Borrow model metadata for streaming; do not duplicate the score planes or model texts.
        write_new(&output.join("model-parameters.json"), &model.parameters);
        write_new(&output.join("model-windows.json"), &model.windows);
        for (method, range) in [("lgbm_raw", None), ("lgbm_opt", Some(replay))] {
            println!("NATIVE_CAMPAIGN_STAGE {method}");
            let result = lab
                .backtest_research_scores(model_view(&model), grant, range)
                .unwrap();
            export(&output, method, &identity, result);
        }
    }
    drop(selection);
    {
        println!("NATIVE_CAMPAIGN_STAGE factor_benchmarks");
        let pair = lab
            .research_factor_benchmarks_with_projection(
                &plan.plan_id,
                &selected,
                fit,
                inference,
                25,
                grant,
                super::super::super::ResearchProjection::Native(permit),
            )
            .unwrap();
        let equal = pair.equal_weight();
        let ic = pair.ic_weighted();
        let bytes =
            super::super::super::factor_benchmark_pair_native_retained_bytes(equal, ic).unwrap();
        assert_eq!(bytes, equal.retained_allocation_bytes);
        assert_eq!(bytes, ic.retained_allocation_bytes);
        for (name, score) in [("equal_weight", equal), ("ic_weighted", ic)] {
            for (kind, range) in [("raw", None), ("opt", Some(replay))] {
                let method = format!("{name}_{kind}");
                println!("NATIVE_CAMPAIGN_STAGE {method}");
                let result = lab
                    .backtest_research_scores(benchmark_view(score, bytes), grant, range)
                    .unwrap();
                export(&output, &method, &identity, result);
            }
        }
    }
    println!("NATIVE_CAMPAIGN_COMPLETE six_portfolios=true financial_acceptance_pending=true");
}
