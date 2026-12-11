//! Genuine-source owner and downstream consumer anchors (no invented observations).
use super::*;
use alfars_audit::{AuditEngine, SignerHandle};
use alfars_core::ids::StorageHandle;
use alfars_core::time::{SystemClock, Timestamp};
use alfars_persistence::PersistenceStore;

fn lab() -> AlfarsLab {
    let config =
        std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_RANKED_CATALOG_CONFIG").unwrap());
    let clock = Box::new(SystemClock::new());
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(0));
    let mut lab = AlfarsLab::new(
        clock,
        PersistenceStore::new(StorageHandle(0), "ranked-source-real".into()),
        audit,
    );
    let env = alfars_data::from_config(&config).unwrap();
    lab.bind_profile(&env.scope, None);
    lab.bind_data_env(env);
    let (warehouse, profile) = super::super::load_factor_warehouse_config(&config)
        .unwrap()
        .unwrap();
    lab.bind_factor_warehouse(warehouse, profile).unwrap();
    let cutoff = chrono::DateTime::parse_from_rfc3339("2026-10-03T00:00:00Z")
        .unwrap()
        .timestamp_micros();
    lab.set_cutoff(Timestamp::from_micros(cutoff.try_into().unwrap()))
        .unwrap();
    lab.universe_define("ranked-catalog-real", "free_cap_top(4000)", vec![], None)
        .unwrap();
    lab
}

fn output() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FITTED_ORACLE_DIR").unwrap())
}

fn window(a: (i32, u8, u8), b: (i32, u8, u8)) -> DateRange {
    DateRange::new(
        Date::from_civil(a.0, a.1, a.2).unwrap(),
        Date::from_civil(b.0, b.1, b.2).unwrap(),
    )
    .unwrap()
}

fn ids() -> Vec<String> {
    [
        "daily-v1-7ee6491ad91add07f59731e625689330979b644a3b588d27cfa5312f543e34fe",
        "daily-v1-d78eef04f54f0ee607d4d5165c602006851f5a8a9b2faa64ec5408109b4a9e71",
        "daily-v1-e48c218544939dd49f540fe0c0c3c81c7c84ea17521cf725c8ec11fd38a59f5f",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

const CAP: usize = 8 * 1024 * 1024 * 1024;

#[test]
#[ignore = "requires the preserved genuine full-period models.json"]
fn legacy_research_boosters_restore_real() {
    let path = std::env::var_os("ALFARS_TEST_LEGACY_MODELS").unwrap();
    let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let windows = saved["windows"].as_array().unwrap();
    assert_eq!(windows.len(), 59);
    for window in windows {
        let text = window["model_text"].as_str().unwrap();
        let features = window["feature_importance"].as_array().unwrap().len();
        assert_eq!(features, 189);
        let restored = alfars_strat::FittedLgbmPredictor::new(text.as_bytes(), features).unwrap();
        assert!(!restored.model_text().unwrap().is_empty());
    }
    println!(
        "LEGACY_BOOSTERS restored=59 features=189 trained=0 training_input_equivalence=not_tested"
    );
}

#[test]
#[ignore = "requires genuine TuShare inputs and a durable cache; run cold then require-hit in a fresh process"]
fn research_stage_cache_real() {
    assert!(std::env::var_os("ALFARS_RESEARCH_CACHE").is_some());
    let mut lab = lab();
    let plan = lab
        .plan_strat_catalog(
            "ranked-catalog-real",
            window((2005, 6, 15), (2005, 8, 31)),
            Some(ids()),
            CAP,
            None,
        )
        .unwrap();
    let selection = lab.select_lgbm_catalog(&plan.plan_id, 0.70, CAP).unwrap();
    std::fs::create_dir_all(output()).unwrap();
    serde_json::to_writer(
        std::fs::File::create(output().join("plan.json")).unwrap(),
        &plan,
    )
    .unwrap();
    let model = lab
        .research_lgbm_catalog(
            &selection,
            plan.selection_window,
            window((2005, 9, 1), (2005, 9, 14)),
            6,
            8,
            CAP,
        )
        .unwrap();
    let selected = selection
        .summary()
        .selected
        .iter()
        .map(|f| f.definition_id.clone())
        .collect::<Vec<_>>();
    let pair = lab
        .research_factor_benchmarks(
            &plan.plan_id,
            &selected,
            plan.selection_window,
            window((2005, 9, 1), (2005, 9, 14)),
            6,
            CAP,
        )
        .unwrap();
    let report = serde_json::json!({
        "selection": selection.summary(),
        "dates": model.baseline().signal.rows,
        "instruments": model.baseline().signal.instruments,
        "windows": model.windows(),
        "values": model.values(), "missing": model.missing(),
        "fitted_values": model.fitted_values(), "fitted_missing": model.fitted_missing(),
        "factor_fingerprints": model.baseline().factor_fingerprints,
        "input_versions": model.baseline().input_version_fingerprints,
        "equal": {"values": pair.equal_weight().values(), "missing": pair.equal_weight().missing(),
            "fitted": pair.equal_weight().fitted_values(), "fitted_missing": pair.equal_weight().fitted_missing(),
            "summary": pair.equal_weight().summary()},
        "ic": {"values": pair.ic_weighted().values(), "missing": pair.ic_weighted().missing(),
            "fitted": pair.ic_weighted().fitted_values(), "fitted_missing": pair.ic_weighted().fitted_missing(),
            "summary": pair.ic_weighted().summary()},
    });
    std::fs::create_dir_all(output()).unwrap();
    serde_json::to_writer(
        std::fs::File::create(output().join("cache-scores.json")).unwrap(),
        &report,
    )
    .unwrap();
    println!(
        "CACHE_REAL selected={} refits={} mode={}",
        selected.len(),
        model.windows().len(),
        std::env::var("ALFARS_RESEARCH_CACHE_MODE").unwrap_or_else(|_| "populate".into())
    );
}

#[test]
#[ignore = "requires the pinned genuine campaign catalog and complete training history"]
fn research_coverage_fingerprint_versions_real() {
    use alfars_data::legacy::research::factor_coverage::{
        DailyFactorCoverage, ExecutionFingerprintVersion,
    };

    let config =
        std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_RANKED_CATALOG_CONFIG").unwrap());
    let plan: StratCatalogPlanSummary = serde_json::from_slice(
        &std::fs::read(std::env::var_os("ALFARS_TEST_ALLOCATION_PLAN").unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        plan.plan_id,
        "catalog-research-v1-3075ca01e523686496b8cba2cfb75d74603675fbf72af21030b7b7125547ab58"
    );
    let (store_config, _) = crate::load_factor_warehouse_config(&config)
        .unwrap()
        .unwrap();
    let store = FactorWarehouseStore::open(&store_config).unwrap();
    // Load checks physical artifact, canonical bytes, checkpoint owner/version
    // and the pinned plan ID before any historical recipe is selected.
    let CatalogSource::Research(frozen) = CatalogSource::load(&store, &plan.plan_id).unwrap()
    else {
        panic!("expected the pinned catalog research source");
    };
    assert_eq!(
        frozen.source_build_id,
        "2af276b35971bc97a4d7f092ebca8d653d9b86599afef9105d01d8cfa94f8c92"
    );
    let old = &frozen.coverage;
    assert_eq!(
        old.execution_fingerprint_version,
        ExecutionFingerprintVersion::PrimaryV4
    );
    assert_eq!(old.days.len(), 3570);
    assert_eq!(old.symbols.len(), 3531);
    assert_eq!(
        old.content_fingerprint,
        "9bdf8b32df77b2e5f36998d6b9f6c0528dc0bebdd24f8a99a8849b780b264f30"
    );
    let old_bytes = serde_json::to_vec(old).unwrap();
    let mut wire = serde_json::to_value(old).unwrap();
    assert!(wire.get("execution_fingerprint_version").is_none());
    wire["execution_fingerprint_version"] = "primary_v4".into();
    let canonical: DailyFactorCoverage = serde_json::from_value(wire.clone()).unwrap();
    assert_eq!(serde_json::to_vec(&canonical).unwrap(), old_bytes);
    for invalid in [serde_json::Value::Null, "unknown_recipe".into()] {
        wire["execution_fingerprint_version"] = invalid;
        assert!(serde_json::from_value::<DailyFactorCoverage>(wire.clone()).is_err());
    }
    let mut changed = (*frozen).clone();
    changed.coverage.execution_fingerprint_version = ExecutionFingerprintVersion::HistoricalV5;
    assert!(changed.validate(&plan.plan_id).is_err());
    assert_eq!(frozen.identity().unwrap(), plan.plan_id);

    let env = alfars_data::from_config(&config).unwrap();
    let required = old
        .fields
        .iter()
        .map(|(name, field)| (name.clone(), field.unit.clone()))
        .collect();
    env.verify_daily_factor_coverage(old, &required, plan.calculation_window, CAP as u64)
        .unwrap();
    // Fresh Data inspection, not a replacement hash in the original owner.
    let current = env
        .daily_factor_coverage_as_of(
            &plan.universe,
            &required,
            plan.calculation_window,
            CAP as u64,
            old.listing_source.as_ref().unwrap().as_of,
        )
        .unwrap();
    assert_eq!(
        current.execution_fingerprint_version,
        ExecutionFingerprintVersion::HistoricalV5
    );
    assert_eq!(
        current.content_fingerprint,
        "57443c03312c7fc63a2fe841b6fe7bba36b47403ad63db67a4d187a7531a2082"
    );
    assert_eq!(current.calendar_fingerprint, old.calendar_fingerprint);
    assert_eq!(current.listing_source, old.listing_source);
    assert_eq!(current.observation_versions, old.observation_versions);
    assert_eq!(current.fields, old.fields);
    assert_eq!(current.symbols, old.symbols);
    assert_eq!(current.days.len(), old.days.len());
    for (before, after) in old.days.iter().zip(&current.days) {
        assert_eq!(before.date, after.date);
        assert_eq!(before.members, after.members);
        assert_eq!(before.raw_available, after.raw_available);
        assert_eq!(before.observed_fields, after.observed_fields);
    }
    let roundtrip: DailyFactorCoverage =
        serde_json::from_slice(&serde_json::to_vec(&current).unwrap()).unwrap();
    assert_eq!(current, roundtrip);
    assert_eq!(serde_json::to_vec(old).unwrap(), old_bytes);
    println!(
        "COVERAGE_VERSIONS old_plan_unchanged=true days=3570 symbols=3531 legacy={} current={} observed_factor_fields_equal=true",
        old.content_fingerprint, current.content_fingerprint
    );
}

#[test]
#[ignore = "requires authentic ranked Data; measures bit-exact bounded concurrency"]
fn research_parallel_features_real() {
    use super::super::strat_lgbm_research::library::calculate_library_feature;
    use super::super::strat_lgbm_research::parallel::{
        FeatureJob, ResearchPool, Workers, feature_batch, feature_stream,
    };
    use alfars_expr::OperatorRegistry;
    use std::time::Instant;

    let mut lab = lab();
    let names = [
        "alpha001", "alpha003", "alpha004", "alpha006", "alpha007", "alpha008", "alpha009",
        "alpha010", "alpha012", "alpha014", "alpha015", "alpha016", "alpha018",
    ];
    let ids = lab
        .factor_catalog(Some("ready"))
        .unwrap()
        .sources
        .into_iter()
        .filter(|source| names.contains(&source.name.as_str()))
        .flat_map(|source| source.definition_ids)
        .collect::<Vec<_>>();
    assert_eq!(ids.len(), names.len());
    let plan = lab
        .plan_strat_catalog(
            "ranked-catalog-real",
            window((2005, 6, 15), (2005, 8, 31)),
            Some(ids),
            CAP,
            None,
        )
        .unwrap();
    let source =
        CatalogSource::load(lab.factor_warehouse.as_ref().unwrap(), &plan.plan_id).unwrap();
    let frozen = source.inputs();
    let (_, declarations) = lab.catalog_declarations(frozen).unwrap();
    let reservations = declarations
        .iter()
        .map(|(index, _)| {
            lab.reserve_factor_candidate(&frozen.specifications()[*index])
                .unwrap()
        })
        .collect::<Vec<_>>();
    let jobs = declarations
        .iter()
        .zip(&reservations)
        .map(|((index, _), reservation)| FeatureJob {
            compatibility: None,
            candidate: &frozen.specifications()[*index],
            reservation,
            release: &lab
                .registry
                .stable_input_for_local(&reservation.local_factor_id)
                .unwrap()
                .release,
        })
        .collect::<Vec<_>>();
    let (as_of, visibility) =
        super::super::scheduler::research_panel_query(lab.research_ctx().unwrap()).unwrap();
    let env = &mut lab.data_env.as_mut().unwrap().env;
    let required = frozen
        .coverage()
        .fields
        .iter()
        .map(|(name, field)| (name.clone(), field.unit.clone()))
        .collect();
    let cells = frozen.coverage().days.len() * frozen.coverage().symbols.len();
    // Charge all retained serial witnesses as well as comparison scratch.
    let retained = (cells * jobs.len() * 80 + 64 * 1024 * 1024) as u64;
    let inputs = env
        .materialize_daily_factor_inputs(
            frozen.coverage(),
            &required,
            plan.calculation_window,
            as_of,
            &visibility,
            CAP as u64 - retained,
        )
        .unwrap();
    let operators = OperatorRegistry::platform();
    let shared = retained + inputs.retained_allocation_bytes;
    let serial_start = Instant::now();
    let serial = jobs
        .iter()
        .map(|job| {
            calculate_library_feature(
                job.candidate,
                job.reservation,
                job.release,
                env,
                &inputs,
                &operators,
                plan.calculation_window,
                retained,
                CAP as u64,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let serial_seconds = serial_start.elapsed().as_secs_f64();
    let pool = ResearchPool::new(Workers::for_test(8), shared, CAP as u64).unwrap();
    let started = Instant::now();
    let mut visited = Vec::new();
    let mut consume = |index: usize, factor: crate::records::FactorValueRecord| {
        let expected = &serial[index];
        assert_eq!(&factor, expected);
        assert!(
            factor
                .values()
                .iter()
                .zip(expected.values())
                .all(|(a, b)| a.map(f64::to_bits) == b.map(f64::to_bits))
        );
        visited.push(index);
        Ok(())
    };
    let first = feature_batch(
        &pool,
        &jobs,
        0,
        env,
        &inputs,
        &operators,
        plan.calculation_window,
        retained,
    )
    .unwrap()
    .pop()
    .unwrap()
    .unwrap();
    consume(0, first).unwrap();
    feature_stream(
        &pool,
        &jobs[1..],
        env,
        &inputs,
        &operators,
        plan.calculation_window,
        retained,
        |i, value| consume(i + 1, value),
    )
    .unwrap();
    let parallel_seconds = started.elapsed().as_secs_f64();
    let (peak_active, peak_grant) = pool.measurements();
    assert!(peak_active > 1);
    assert!(peak_grant <= CAP as u64);
    let peak_pending = pool.pending();
    let continuous_refills = pool.refills();
    assert!(continuous_refills > 0);
    assert!(peak_pending >= peak_active && peak_pending <= 16);
    assert_eq!(visited, (0..jobs.len()).collect::<Vec<_>>());
    // Metadata boundary probes use the measured real expression working sizes.
    let costs = jobs
        .iter()
        .map(|job| {
            let base =
                alfars_expr::parse_checked_program(&job.candidate.expression, &operators).unwrap();
            let expression = super::super::scheduler::factor_direction_expression(
                base,
                job.candidate.direction,
                &operators,
            )
            .unwrap();
            super::super::scheduler::onboarding_expression_allocation(
                &expression,
                inputs.dates().len(),
                inputs.instruments().len(),
                0,
                u64::MAX,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let overhead = pool.overhead();
    // Two independent local pool configurations coexist without changing globals.
    let serial_pool = ResearchPool::new(Workers::for_test(1), shared, shared + costs[0]).unwrap();
    assert_eq!(serial_pool.width(&costs).unwrap(), 1);
    assert_eq!(serial_pool.width(&[]).unwrap(), 0);
    drop(serial_pool);
    let exits = pool.exits();
    drop(pool);
    assert_eq!(exits.load(std::sync::atomic::Ordering::SeqCst), 8);
    let exact = shared + overhead + costs[0];
    let narrow = ResearchPool::new(Workers::for_test(8), shared, exact).unwrap();
    assert_eq!(narrow.width(&costs).unwrap(), 1);
    assert_eq!(narrow.measurements().1, exact);
    assert!(narrow.width(&[u64::MAX]).is_err());
    drop(narrow);
    let insufficient = ResearchPool::new(Workers::for_test(8), shared, exact - 1).unwrap();
    assert!(insufficient.width(&costs[..1]).is_err());
    drop(insufficient);
    assert!(ResearchPool::new(Workers::for_test(8), shared, shared + overhead - 1).is_err());
    assert!(ResearchPool::new(Workers::for_test(8), u64::MAX, u64::MAX).is_err());
    let stream_costs = costs.iter().copied().map(Ok).collect::<Vec<_>>();
    for workers in [1, 8] {
        let base = shared + if workers == 1 { 0 } else { overhead };
        let exact_pool =
            ResearchPool::new(Workers::for_test(workers), shared, base + costs[0]).unwrap();
        let mut visited = Vec::new();
        exact_pool
            .stream(
                &[Ok(costs[0]), Ok(costs[0])],
                |_, _| Ok(&serial[0]),
                |i, factor| {
                    assert_eq!(factor, &serial[0]);
                    visited.push(i);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(visited, vec![0, 1]);
        assert_eq!(exact_pool.measurements().0, 1);
        assert_eq!(exact_pool.measurements().1, base + costs[0]);
        let short =
            ResearchPool::new(Workers::for_test(workers), shared, base + costs[0] - 1).unwrap();
        assert!(
            short
                .stream(
                    &[Ok(costs[0])],
                    |_, _| -> Result<(), LabError> { panic!("must not evaluate") },
                    |_, _| Ok(())
                )
                .is_err()
        );
        let invalid_field = inputs
            .panel_bound(
                &env.registry,
                &[alfars_data::FieldName::new("absent_parallel_probe_field")],
                alfars_data::PanelPriceBasis::Raw,
                true,
                CAP as u64,
            )
            .unwrap_err();
        let earlier = resource(invalid_field);
        for later in [Ok(u64::MAX), Err(resource("later preparation metadata"))] {
            let failure = exact_pool
                .stream(
                    &[Ok(costs[0]), later.clone()],
                    |_, _| -> Result<(), LabError> { Err(earlier.clone()) },
                    |_, _| Ok(()),
                )
                .unwrap_err();
            assert_eq!(failure, earlier);
            let mut completed = 0;
            assert!(
                exact_pool
                    .stream(
                        &[Ok(costs[0]), later],
                        |_, _| Ok(&serial[0]),
                        |_, _| {
                            completed += 1;
                            Ok(())
                        }
                    )
                    .is_err()
            );
            assert_eq!(completed, 1);
        }
    }
    // A missing requested field is a genuine Data metadata failure, not an
    // invented market observation. A later failure must wait for its index;
    // an earlier consumer failure must join all work without visiting it.
    use std::sync::atomic::{AtomicUsize, Ordering};
    let registry = &env.registry;
    let symbols = &env.symbol_ids;
    for fail_consumer in [false, true] {
        let pool = ResearchPool::new(Workers::for_test(8), shared, CAP as u64).unwrap();
        let started = AtomicUsize::new(0);
        let finished = AtomicUsize::new(0);
        let mut consumed = Vec::new();
        let failure = pool
            .stream(
                &stream_costs,
                |i, cap| {
                    started.fetch_add(1, Ordering::SeqCst);
                    let job = &jobs[i];
                    let result =
                        crate::strat_lgbm_research::library::calculate_library_feature_bound(
                            job.compatibility,
                            job.candidate,
                            job.reservation,
                            job.release,
                            registry,
                            symbols,
                            &inputs,
                            &operators,
                            plan.calculation_window,
                            retained + pool.overhead(),
                            cap,
                        );
                    finished.fetch_add(1, Ordering::SeqCst);
                    let factor = result?;
                    if i == 2 {
                        inputs
                            .panel_bound(
                                registry,
                                &[alfars_data::FieldName::new("absent_parallel_probe_field")],
                                alfars_data::PanelPriceBasis::Raw,
                                true,
                                cap,
                            )
                            .map_err(resource)?;
                    }
                    Ok(factor)
                },
                |i, factor| {
                    assert_eq!(factor, serial[i]);
                    consumed.push(i);
                    if fail_consumer {
                        Err(resource("first visited consumer"))
                    } else {
                        Ok(())
                    }
                },
            )
            .unwrap_err();
        assert_eq!(
            started.load(Ordering::SeqCst),
            finished.load(Ordering::SeqCst)
        );
        assert_eq!(consumed, if fail_consumer { vec![0] } else { vec![0, 1] });
        assert_eq!(
            format!("{failure:?}").contains("first visited consumer"),
            fail_consumer
        );
        assert!(pool.pending() <= 16);
    }
    let report = serde_json::json!({"plan_id": plan.plan_id, "features": jobs.len(), "cells_per_feature": cells,
        "serial_seconds": serial_seconds, "parallel_seconds": parallel_seconds, "speedup": serial_seconds / parallel_seconds,
        "visited": visited, "peak_pending": peak_pending, "continuous_refills": continuous_refills, "peak_active": peak_active, "peak_grant": peak_grant, "cap": CAP,
        "working_bytes":costs,"finite_bits_masks_identity_exact":true,"idle_worker_stacks_charged":true});
    serde_json::to_writer_pretty(
        std::fs::File::create(output().join("parallel-features.json")).unwrap(),
        &report,
    )
    .unwrap();
    println!("PARALLEL_FEATURES_REAL {report}");
}

#[test]
#[ignore = "requires measured genuine coverage; metadata-only label admission boundaries"]
fn research_parallel_label_budget_real() {
    use super::super::strat_lgbm_research::library::{
        BenchmarkAllocation, ResearchAllocation, preflight_library_features,
    };
    use super::super::strat_lgbm_research::parallel::{ResearchPool, Workers};
    let plan: StratCatalogPlanSummary =
        serde_json::from_slice(&std::fs::read(output().join("plan.json")).unwrap()).unwrap();
    let lab = lab();
    let source =
        CatalogSource::load(lab.factor_warehouse.as_ref().unwrap(), &plan.plan_id).unwrap();
    let coverage = source.inputs().coverage();
    let start = coverage
        .days
        .iter()
        .position(|day| day.date == plan.selection_window.start)
        .unwrap();
    let model = ResearchAllocation::new(
        coverage,
        start,
        coverage.days.len() - 6,
        6,
        3,
        8,
        4 * 1024 * 1024,
    )
    .unwrap();
    let benchmark = BenchmarkAllocation::new(
        coverage,
        coverage.days.len() - start - 6,
        1,
        3,
        64 * 1024 * 1024,
    )
    .unwrap();
    let workers = Workers::for_test(8);
    for labels in [model.labels as u64, benchmark.labels as u64] {
        let exact = workers.admit(labels, u64::MAX).unwrap();
        assert_eq!(workers.admit(labels, exact).unwrap(), exact);
        assert!(workers.admit(labels, exact - 1).is_err());
        assert_eq!(Workers::for_test(1).admit(labels, labels).unwrap(), labels);
    }
    let members = coverage.days.iter().map(|d| d.members).sum();
    let data_bytes = alfars_data::legacy::research::factor_inputs::daily_factor_input_allocation(
        coverage.days.len(),
        coverage.symbols.len(),
        coverage.fields.len(),
        members,
        u64::MAX,
    )
    .unwrap();
    let selected_rows: usize = coverage
        .days
        .iter()
        .filter(|d| d.date >= plan.selection_window.start && d.date <= plan.selection_window.end)
        .map(|d| d.members)
        .sum();
    let selection_retained =
        selected_rows * 40 + coverage.days.len() * coverage.symbols.len() * 256 + 32 * 1024 * 1024;
    let operators = alfars_expr::OperatorRegistry::platform();
    let candidates = source.inputs().specifications();
    for (consumer, retained) in [
        ("selection", selection_retained),
        ("model", model.preparation_retained),
        ("benchmark", benchmark.preparation_retained),
    ] {
        let shared = data_bytes + retained as u64;
        for count in [1, 8] {
            let workers = Workers::for_test(count);
            let admitted = workers.admit(shared, u64::MAX).unwrap();
            let costs = candidates
                .iter()
                .map(|candidate| {
                    let base =
                        alfars_expr::parse_checked_program(&candidate.expression, &operators)
                            .unwrap();
                    let expression = super::super::scheduler::factor_direction_expression(
                        base,
                        candidate.direction,
                        &operators,
                    )
                    .unwrap();
                    super::super::scheduler::onboarding_expression_allocation(
                        &expression,
                        coverage.days.len(),
                        coverage.symbols.len(),
                        0,
                        u64::MAX,
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>();
            let work = *costs.iter().max().unwrap();
            let exact = admitted + work;
            assert_eq!(
                preflight_library_features(
                    candidates.iter(),
                    coverage,
                    coverage.fields.len(),
                    retained as u64,
                    workers,
                    exact
                )
                .unwrap(),
                exact
            );
            assert!(
                preflight_library_features(
                    candidates.iter(),
                    coverage,
                    coverage.fields.len(),
                    retained as u64,
                    workers,
                    exact - 1
                )
                .is_err()
            );
            {
                let pool = ResearchPool::new(workers, shared, exact).unwrap();
                assert_eq!(pool.width(&[work]).unwrap(), 1);
            }
            {
                let pool = ResearchPool::new(workers, shared, exact - 1).unwrap();
                assert!(pool.width(&[work]).is_err());
            }
            assert!(
                preflight_library_features(
                    candidates.iter(),
                    coverage,
                    coverage.fields.len(),
                    u64::MAX,
                    workers,
                    u64::MAX
                )
                .is_err()
            );
            println!(
                "PREFLIGHT_POOL_PARITY consumer={consumer} workers={count} exact={exact} one_byte_short_rejected=true"
            );
        }
    }
    println!(
        "PARALLEL_LABEL_ADMISSION model={} benchmark={} exact_and_one_byte_short=true",
        model.labels, benchmark.labels
    );
}

#[test]
#[ignore = "requires genuine saved catalog source and Data coverage; no full numerical planes"]
fn research_stage_allocation_real() {
    use super::super::strat_lgbm_research::library::{
        BenchmarkAllocation, ResearchAllocation, preflight_library_features,
    };
    let plan: StratCatalogPlanSummary = serde_json::from_slice(
        &std::fs::read(std::env::var_os("ALFARS_TEST_ALLOCATION_PLAN").unwrap()).unwrap(),
    )
    .unwrap();
    let mut lab = lab();
    lab.universe_define(
        &plan.universe.name,
        &plan.universe.base_alias,
        plan.universe.excludes.clone(),
        None,
    )
    .unwrap();
    let source =
        CatalogSource::load(lab.factor_warehouse.as_ref().unwrap(), &plan.plan_id).unwrap();
    let frozen = source.inputs();
    let (_, declarations) = lab.catalog_declarations(frozen).unwrap();
    let mut seen = std::collections::BTreeSet::new();
    let candidates = declarations
        .into_iter()
        .filter(|(_, definition)| seen.insert(definition.expression_key.clone()))
        .map(|(index, _)| &frozen.specifications()[index])
        .collect::<Vec<_>>();
    let full = candidates.len() > 3;
    let inference = if full {
        window((2020, 1, 2), (2025, 12, 31))
    } else {
        window((2005, 9, 1), (2005, 9, 14))
    };
    let required = frozen
        .coverage()
        .fields
        .iter()
        .map(|(name, field)| (name.clone(), field.unit.clone()))
        .collect();
    let coverage = lab
        .data_env
        .as_mut()
        .unwrap()
        .env
        .daily_factor_coverage(
            &frozen.coverage().universe,
            &required,
            DateRange::new(plan.calculation_window.start, inference.end).unwrap(),
            u64::MAX,
        )
        .unwrap();
    let row = |date| {
        coverage
            .days
            .iter()
            .position(|day| day.date == date)
            .unwrap()
    };
    let fit_start = row(plan.selection_window.start);
    let inference_start = row(inference.start);
    let cadence = if full { 25 } else { 6 };
    let windows = (coverage.days.len() - inference_start).div_ceil(cadence);
    let allocation = ResearchAllocation::new(
        &coverage,
        fit_start,
        inference_start,
        cadence,
        candidates.len(),
        32,
        windows * 4 * 1024 * 1024,
    )
    .unwrap();
    allocation.admit(allocation.peak()).unwrap();
    assert!(allocation.admit(allocation.peak() - 1).is_err());
    assert!(
        ResearchAllocation::new(
            &coverage,
            fit_start,
            inference_start,
            cadence,
            usize::MAX,
            32,
            0
        )
        .is_err()
    );
    assert!(
        ResearchAllocation::new(
            &coverage,
            fit_start,
            inference_start,
            0,
            candidates.len(),
            32,
            0
        )
        .is_err()
    );
    let actual_training_upper = (inference_start..coverage.days.len())
        .step_by(cadence)
        .map(|start| {
            coverage.days[fit_start..start]
                .iter()
                .map(|day| day.members)
                .sum::<usize>()
        })
        .max()
        .unwrap();
    assert_eq!(allocation.maximum_training_rows, actual_training_upper);
    assert!(actual_training_upper < coverage.days.iter().map(|day| day.members).sum());
    let feature_peak = preflight_library_features(
        candidates.iter().copied(),
        &coverage,
        required.len(),
        allocation.preparation_retained as u64,
        super::super::strat_lgbm_research::parallel::Workers::for_test(1),
        u64::MAX,
    )
    .unwrap();
    assert_eq!(
        preflight_library_features(
            candidates.iter().copied(),
            &coverage,
            required.len(),
            allocation.preparation_retained as u64,
            super::super::strat_lgbm_research::parallel::Workers::for_test(1),
            feature_peak
        )
        .unwrap(),
        feature_peak
    );
    assert!(
        preflight_library_features(
            candidates.iter().copied(),
            &coverage,
            required.len(),
            allocation.preparation_retained as u64,
            super::super::strat_lgbm_research::parallel::Workers::for_test(1),
            feature_peak - 1
        )
        .is_err()
    );
    let counts = [2, 182, 199, candidates.len()]
        .into_iter()
        .filter(|count| *count <= candidates.len())
        .collect::<std::collections::BTreeSet<_>>();
    let phases_by_feature_count = counts
        .into_iter()
        .map(|count| {
            (
                count,
                ResearchAllocation::new(
                    &coverage,
                    fit_start,
                    inference_start,
                    cadence,
                    count,
                    32,
                    windows * 4 * 1024 * 1024,
                )
                .unwrap(),
            )
        })
        .collect::<Vec<_>>();
    let benchmark_metadata = alfars_core::codec::canonical_json::canonical_json_exact_len(&(
        &plan, frozen, &coverage, &required,
    ))
    .expect("canonical json len") // policy: allow-expect
        * 2
        + 64 * 1024 * 1024;
    let benchmark = BenchmarkAllocation::new(
        &coverage,
        inference_start - fit_start,
        windows,
        candidates.len(),
        benchmark_metadata,
    )
    .unwrap();
    benchmark.admit(benchmark.peak()).unwrap();
    assert!(benchmark.admit(benchmark.peak() - 1).is_err());
    assert!(
        BenchmarkAllocation::new(
            &coverage,
            inference_start - fit_start,
            windows,
            usize::MAX,
            benchmark_metadata
        )
        .is_err()
    );
    let benchmark_feature_peak = preflight_library_features(
        candidates.iter().copied(),
        &coverage,
        required.len(),
        benchmark.preparation_retained as u64,
        super::super::strat_lgbm_research::parallel::Workers::for_test(1),
        u64::MAX,
    )
    .unwrap();
    assert_eq!(
        preflight_library_features(
            candidates.iter().copied(),
            &coverage,
            required.len(),
            benchmark.preparation_retained as u64,
            super::super::strat_lgbm_research::parallel::Workers::for_test(1),
            benchmark_feature_peak
        )
        .unwrap(),
        benchmark_feature_peak
    );
    assert!(
        preflight_library_features(
            candidates.iter().copied(),
            &coverage,
            required.len(),
            benchmark.preparation_retained as u64,
            super::super::strat_lgbm_research::parallel::Workers::for_test(1),
            benchmark_feature_peak - 1
        )
        .is_err()
    );
    serde_json::to_writer(
        std::fs::File::create(output().join("observed-coverage.json")).unwrap(),
        &coverage,
    )
    .unwrap();
    serde_json::to_writer_pretty(std::fs::File::create(output().join("research-allocation.json")).unwrap(),
        &serde_json::json!({"plan_id":plan.plan_id,"dates":coverage.days.len(),
            "instruments":coverage.symbols.len(),"fit_start":fit_start,"inference_start":inference_start,
            "cadence":cadence,"fields":required.len(),"windows":windows,"roster_features":candidates.len(),
            "membership_counts":coverage.days.iter().map(|d|d.members).collect::<Vec<_>>(),
            "allocation":allocation,"expression_peak_bytes":feature_peak,
            "maximum_bytes":allocation.peak().max(feature_peak as usize),
            "phases_by_feature_count":phases_by_feature_count,
            "benchmark":benchmark,"benchmark_expression_peak_bytes":benchmark_feature_peak})).unwrap();
    println!(
        "RESEARCH_STAGE_ALLOCATION_REAL features={} expression_peak={feature_peak} phase_peak={} max_training_rows={} exact_boundaries=true",
        candidates.len(),
        allocation.peak(),
        actual_training_upper
    );
}

#[test]
#[ignore = "requires saved genuine catalog source; full roster uses metadata only"]
fn catalog_expression_allocation_real() {
    use super::super::scheduler::{factor_direction_expression, onboarding_expression_allocation};
    use super::super::strat_lgbm_research::library::preflight_library_features;
    use alfars_expr::{OperatorRegistry, parse_checked_program};

    let plan_path = std::env::var_os("ALFARS_TEST_ALLOCATION_PLAN").unwrap();
    let plan: StratCatalogPlanSummary =
        serde_json::from_slice(&std::fs::read(plan_path).unwrap()).unwrap();
    let mut lab = lab();
    lab.universe_define(
        &plan.universe.name,
        &plan.universe.base_alias,
        plan.universe.excludes.clone(),
        None,
    )
    .unwrap();
    let source =
        CatalogSource::load(lab.factor_warehouse.as_ref().unwrap(), &plan.plan_id).unwrap();
    let frozen = source.inputs();
    let (_, declarations) = lab.catalog_declarations(frozen).unwrap();
    let mut seen = std::collections::BTreeSet::new();
    let candidates = declarations
        .into_iter()
        .filter(|(_, definition)| seen.insert(definition.expression_key.clone()))
        .map(|(index, _)| &frozen.specifications()[index])
        .collect::<Vec<_>>();
    let coverage = frozen.coverage();
    let days = coverage.days.len();
    let assets = coverage.symbols.len();
    let members: usize = coverage.days.iter().map(|d| d.members).sum();
    let selection_rows: usize = coverage
        .days
        .iter()
        .filter(|d| d.date >= plan.selection_window.start && d.date <= plan.selection_window.end)
        .map(|d| d.members)
        .sum();
    let retained = (selection_rows * 40 + days * assets * 256 + 32 * 1024 * 1024) as u64;
    let data_bytes = alfars_data::legacy::research::factor_inputs::daily_factor_input_allocation(
        days,
        assets,
        coverage.fields.len(),
        members,
        u64::MAX,
    )
    .unwrap();
    // The short genuine consumer also checks the acquired owner's charge,
    // independently of the preflight's metadata calculation.
    if candidates.len() <= 3 {
        let (as_of, visibility) =
            super::super::scheduler::research_panel_query(lab.research_ctx().unwrap()).unwrap();
        let required = coverage
            .fields
            .iter()
            .map(|(name, field)| (name.clone(), field.unit.clone()))
            .collect();
        let inputs = lab
            .data_env
            .as_mut()
            .unwrap()
            .env
            .materialize_daily_factor_inputs(
                coverage,
                &required,
                plan.calculation_window,
                as_of,
                &visibility,
                CAP as u64,
            )
            .unwrap();
        assert_eq!(inputs.retained_allocation_bytes, data_bytes);
        assert_eq!(inputs.dates().len(), days);
        assert_eq!(inputs.instruments().len(), assets);
    }
    let operators = OperatorRegistry::platform();
    let requirements = candidates
        .iter()
        .map(|candidate| {
            let base = parse_checked_program(&candidate.expression, &operators).unwrap();
            let expression =
                factor_direction_expression(base, candidate.direction, &operators).unwrap();
            let bytes = onboarding_expression_allocation(
                &expression,
                days,
                assets,
                data_bytes + retained,
                u64::MAX,
            )
            .unwrap();
            assert_eq!(
                onboarding_expression_allocation(
                    &expression,
                    days,
                    assets,
                    data_bytes + retained,
                    bytes,
                )
                .unwrap(),
                bytes
            );
            assert!(
                onboarding_expression_allocation(
                    &expression,
                    days,
                    assets,
                    data_bytes + retained,
                    bytes - 1,
                )
                .is_err()
            );
            (candidate.name.clone(), bytes)
        })
        .collect::<Vec<_>>();
    let maximum = requirements.iter().map(|(_, bytes)| *bytes).max().unwrap();
    assert_eq!(
        preflight_library_features(
            candidates.iter().copied(),
            coverage,
            coverage.fields.len(),
            retained,
            super::super::strat_lgbm_research::parallel::Workers::for_test(1),
            maximum,
        )
        .unwrap(),
        maximum
    );
    assert!(matches!(
        preflight_library_features(
            candidates.iter().copied(),
            coverage,
            coverage.fields.len(),
            retained,
            super::super::strat_lgbm_research::parallel::Workers::for_test(1),
            maximum - 1,
        ),
        Err(LabError::ResourceLimit { .. })
    ));
    if plan.definition_ids.len() == 498 {
        assert_eq!(candidates.len(), 482);
        assert_eq!(requirements[53].1, 12_887_494_430);
        assert!(requirements[53].0.contains("alpha177"));
        assert!(
            preflight_library_features(
                candidates.iter().copied(),
                coverage,
                coverage.fields.len(),
                retained,
                super::super::strat_lgbm_research::parallel::Workers::for_test(1),
                10 * 1024 * 1024 * 1024,
            )
            .is_err()
        );
    }
    serde_json::to_writer_pretty(
        std::fs::File::create(output().join("allocation.json")).unwrap(),
        &serde_json::json!({"plan_id":plan.plan_id,"dates":days,"instruments":assets,
            "members":members,"data_bytes":data_bytes,"retained_bytes":retained,
            "maximum_bytes":maximum,"requirements":requirements}),
    )
    .unwrap();
    println!(
        "CATALOG_ALLOCATION_REAL candidates={} maximum_bytes={maximum} dates={days} assets={assets} exact_guard_and_boundaries=true",
        candidates.len()
    );
}

#[test]
#[ignore = "requires retained genuine ranked declaration; mutates metadata only"]
fn strat_catalog_codec_real() {
    use sha2::{Digest, Sha256};
    let plan: StratCatalogPlanSummary =
        serde_json::from_slice(&std::fs::read(output().join("plan.json")).unwrap()).unwrap();
    let lab = lab();
    let store = lab.factor_warehouse.as_ref().unwrap();
    let CatalogSource::Research(original) = CatalogSource::load(store, &plan.plan_id).unwrap()
    else {
        panic!("genuine research owner expected");
    };
    let bytes = serde_json::to_vec(&original).unwrap();
    assert_eq!(
        hash(&original).unwrap(),
        format!("{:x}", Sha256::digest(&bytes))
    );
    let decoded = decode_catalog(&bytes, 0).unwrap();
    decoded.validate(&plan.plan_id).unwrap();
    assert_eq!(serde_json::to_vec(&decoded).unwrap(), bytes);
    assert!(matches!(
        decode_catalog(&bytes, METADATA_ALLOWANCE),
        Err(LabError::ResourceLimit { .. })
    ));
    let mut malformed = *original;
    // Protocol fault injection, not generated financial data. Empty strings
    // expose the false assumption that four wire bytes bound typed storage.
    malformed.candidates[0].source_ids = vec![String::new(); 524_288];
    let crowded = serde_json::to_vec(&malformed).unwrap();
    assert!(crowded.len() * 4 < METADATA_ALLOWANCE);
    assert!(matches!(
        decode_catalog(&crowded, 0),
        Err(LabError::ResourceLimit { .. })
    ));
    println!(
        "CATALOG_CODEC genuine_roundtrip=true identity_exact=true metadata_overflow_rejected=true bytes={}",
        bytes.len()
    );
}

fn admission_head(store: &FactorWarehouseStore) -> Option<String> {
    match store.committed_view() {
        Ok(view) => Some(view.head().deterministic_fingerprint.clone()),
        Err(alfars_persistence::PersistenceError::NotFound) => None,
        Err(error) => panic!("warehouse inspection failed: {error:?}"),
    }
}

#[test]
#[ignore = "requires the genuine ranked Data configuration and a durable oracle directory"]
fn strat_catalog_plan_real() {
    let mut lab = lab();
    let store = lab.factor_warehouse.as_ref().unwrap().clone();
    let before = admission_head(&store);
    let fit = window((2005, 6, 15), (2005, 8, 31));
    assert!(
        lab.plan_strat_catalog(
            "ranked-catalog-real",
            window((2019, 12, 31), (2020, 1, 2)),
            Some(ids()),
            CAP,
            None
        )
        .is_err()
    );
    assert!(
        lab.plan_strat_catalog("ranked-catalog-real", fit, Some(ids()), 1, None)
            .is_err()
    );
    assert!(
        lab.plan_strat_catalog("ranked-catalog-real", fit, Some(vec![]), CAP, None)
            .is_err()
    );
    let plan = lab
        .plan_strat_catalog("ranked-catalog-real", fit, Some(ids()), CAP, None)
        .unwrap();
    let repeated = lab
        .plan_strat_catalog("ranked-catalog-real", fit, Some(ids()), CAP, None)
        .unwrap();
    assert_eq!(plan.plan_id, repeated.plan_id);
    assert_eq!(plan.definition_ids, ids());
    assert_eq!(
        plan.calculation_window.start,
        Date::from_civil(2005, 4, 29).unwrap()
    );
    assert!(load_plan(&store, &plan.plan_id).is_err());
    assert!(
        lab.select_lgbm_factors(&plan.plan_id, 3, 0.70, CAP)
            .is_err()
    );
    assert!(CatalogSource::load(&store, "catalog-research-v1-missing").is_err());
    assert!(CatalogSource::load(&store, "catalog-research-v2-missing").is_err());
    let source = CatalogSource::load(&store, &plan.plan_id).unwrap();
    source.inputs().validate_context(&lab).unwrap();
    assert_eq!(source.inputs().execution().unwrap(), (5, 1_000_000.0));
    let CatalogSource::Research(original) = source else {
        panic!("wrong owner")
    };
    for kind in ["cutoff", "library", "unit", "warmup"] {
        let mut broken = (*original).clone();
        match kind {
            "cutoff" => broken.generation += 1,
            "library" => broken.summary.library_version.push_str("-changed"),
            "unit" => broken.coverage.fields.get_mut("close").unwrap().unit = "wrong".into(),
            "warmup" => {
                broken.summary.selection_window.start = broken.summary.calculation_window.start
            }
            _ => unreachable!(),
        }
        broken.summary.plan_id = broken.identity().unwrap();
        assert!(
            lab.catalog_declarations(CatalogInputs::Research(&broken))
                .is_err(),
            "{kind}"
        );
    }
    // Fault-inject checkpoint metadata only, never market observations or the good plan.
    let damaged_id = format!("{}-wrong-owner", plan.plan_id);
    let key = checkpoint(&damaged_id).unwrap();
    if store.checkpoint(&key).unwrap().is_none() {
        let bytes = serde_json::to_vec(&original).unwrap();
        let artifact = store
            .put_artifact(
                &BytesArtifactEncoder {
                    kind: "wrong-owner",
                    semantic_version: VERSION,
                    source_fingerprint: key.as_str(),
                    bytes: &bytes,
                },
                &ArtifactWriteContext {
                    attempted_at_micros: lab.clock.now().micros(),
                    code_git_hash: alfars_core::provenance::git_hash().into(),
                },
            )
            .unwrap();
        store.save_checkpoint(&key, None, &artifact, &[]).unwrap();
    }
    assert!(CatalogSource::load(&store, &damaged_id).is_err());
    assert_eq!(before, admission_head(&store));
    serde_json::to_writer_pretty(
        std::fs::File::create(output().join("plan.json")).unwrap(),
        &plan,
    )
    .unwrap();
    println!(
        "RANKED_PLAN genuine_definitions={} days={} union={} exact_retry=true admission_unchanged=true",
        original.candidates.len(),
        original.coverage.days.len(),
        original.coverage.symbols.len()
    );
}

#[test]
#[ignore = "requires strat_catalog_plan_real output and genuine Data; exports compact independent witnesses"]
fn strat_ranked_catalog_consumers_real() {
    let plan: StratCatalogPlanSummary =
        serde_json::from_slice(&std::fs::read(output().join("plan.json")).unwrap()).unwrap();
    let mut lab = lab();
    let store = lab.factor_warehouse.as_ref().unwrap().clone();
    let before = admission_head(&store);
    let selection = lab.select_lgbm_catalog(&plan.plan_id, 0.70, CAP).unwrap();
    assert_eq!(selection.summary().pool.len(), 3);
    assert!(selection.summary().selected.len() >= 2);
    let selected = selection
        .summary()
        .selected
        .iter()
        .map(|d| d.definition_id.clone())
        .collect::<Vec<_>>();
    let inference = window((2005, 9, 1), (2005, 9, 14));
    let model = lab
        .research_lgbm_catalog(&selection, plan.selection_window, inference, 6, 8, CAP)
        .unwrap();
    let benchmark = lab
        .research_factor_benchmarks(
            &plan.plan_id,
            &selected,
            plan.selection_window,
            inference,
            6,
            CAP,
        )
        .unwrap();
    // A native model is accepted as an origin, but the absent authentic merger
    // dependency still prevents execution; research planning is not readiness.
    let model_error = lab
        .backtest_lgbm_research(&model, CAP)
        .unwrap_err()
        .to_string();
    let benchmark_error = lab
        .backtest_factor_benchmark(benchmark.equal_weight(), CAP)
        .unwrap_err()
        .to_string();
    assert!(
        model_error.contains("registered merger catalog"),
        "{model_error}"
    );
    assert!(
        benchmark_error.contains("registered merger catalog"),
        "{benchmark_error}"
    );
    let report = serde_json::json!({
        "selection":selection.summary(),
        "dates":model.baseline().signal.rows,
        "instruments":model.baseline().signal.instruments,
        "windows":model.windows(),
        "values":model.values(),"missing":model.missing(),
        "fitted_dates":model.fitted_dates(),"fitted_values":model.fitted_values(),
        "fitted_missing":model.fitted_missing(),"fitted_summary":model.fitted_summary(),
        "labels":model.label().panel.values,"label_missing":model.label().panel.missing,
        "equal_values":benchmark.equal_weight().values(),
        "equal_missing":benchmark.equal_weight().missing(),
        "equal_summary":benchmark.equal_weight().summary(),
        "equal_fitted":benchmark.equal_weight().fitted_values(),
        "ic_values":benchmark.ic_weighted().values(),
        "ic_missing":benchmark.ic_weighted().missing(),
        "ic_summary":benchmark.ic_weighted().summary(),
        "ic_fitted":benchmark.ic_weighted().fitted_values(),
        "execution_rejections":[model_error,benchmark_error],
    });
    serde_json::to_writer(
        std::fs::File::create(output().join("native-model.json")).unwrap(),
        &report,
    )
    .unwrap();
    assert_eq!(before, admission_head(&store));
    println!(
        "RANKED_CONSUMERS pool=3 selected={} native_fits={} equal_ic=true admission_unchanged=true execution_dependency_rejected=true",
        selected.len(),
        model.windows().len()
    );
}
