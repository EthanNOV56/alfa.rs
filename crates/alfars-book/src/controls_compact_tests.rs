//! Same genuine owners and control scenarios through both QP representations.
use super::tests::controls;
use super::*;
use alfars_risk::{DailyStyleDeclaration, LedoitWolfDeclaration, RiskService};

const CAP: usize = 8 * 1024 * 1024 * 1024;

fn compare(complete: bool) {
    let data = if complete {
        alfars_data::legacy::research::daily_styles::tests::real_input()
    } else {
        alfars_data::legacy::research::daily_styles::tests::suspension_input()
    };
    let risk = RiskService::new();
    let support = risk
        .pure_style_portfolios_with_pins(
            data,
            &DailyStyleDeclaration {
                verified_suspensions: !complete,
                ..Default::default()
            },
            CAP,
        )
        .unwrap();
    let styles = support.supported_exposures().unwrap();
    let t = if complete { 2 } else { 60 };
    let returns = data
        .daily_returns_for_assets(styles.asset_keys(), t, t, CAP)
        .unwrap();
    let declaration = LedoitWolfDeclaration {
        lookback_sessions: t,
        minimum_observations: t,
    };
    let dense = risk
        .ledoit_wolf_covariance(&declaration, &returns, data.at())
        .unwrap();
    let compact = risk
        .compact_ledoit_wolf_covariance(&declaration, &returns, data.at(), CAP)
        .unwrap();
    let scores: Vec<_> = support
        .styles()
        .values()
        .chunks_exact(7)
        .map(|r| r[0].unwrap())
        .collect();
    let scores = super::tests::positions(&scores);
    let universe = data.benchmark_universe();
    let benchmark = universe.benchmark().unit_weights();
    // Declared carried-book scenario derived solely from genuine portfolios.
    let carried: Vec<_> = benchmark
        .iter()
        .zip(support.regression_weights())
        .map(|(b, q)| 0.9 * b + 0.1 * q)
        .collect();
    let cash: Vec<_> = benchmark.iter().map(|b| 0.95 * b).collect();
    let mut controls = controls();
    controls.solver.tolerance = 1e-8;
    for (name, previous) in [
        ("initial", None),
        ("carried", Some(carried.as_slice())),
        ("cash", Some(cash.as_slice())),
    ] {
        let old = LongOnlyControlInput {
            asset_keys: support.styles().asset_keys(),
            target_positions: &scores,
            previous_weights: previous,
            covariance: &dense,
            neutrality: NeutralityInputs {
                industries: universe.industries(),
                benchmark: universe.benchmark(),
                styles: &styles,
            },
            controls: &controls,
            max_task_allocation_bytes: CAP,
        };
        let new = CompactLongOnlyControlInput {
            asset_keys: old.asset_keys,
            target_positions: &scores,
            previous_weights: previous,
            covariance: &compact,
            neutrality: NeutralityInputs {
                industries: universe.industries(),
                benchmark: universe.benchmark(),
                styles: &styles,
            },
            controls: &controls,
            max_task_allocation_bytes: CAP,
        };
        let baseline = solve_long_only_controls_with_pins(&old, Some(&support)).unwrap();
        let actual = solve_compact_long_only_controls(&new, Some(&support)).unwrap();
        if previous.is_none() {
            let zero = LongOnlyControls {
                one_way_turnover_limit: 0.,
                ..controls.clone()
            };
            let mut reuse = CompactLongOnlyControlInput {
                previous_weights: Some(&actual.weights),
                controls: &zero,
                neutrality: NeutralityInputs {
                    industries: universe.industries(),
                    benchmark: universe.benchmark(),
                    styles: &styles,
                },
                ..new
            };
            let retained = solve_compact_long_only_controls(&reuse, Some(&support))
                .expect("zero turnover retains the actual compact initial portfolio");
            let identity_error = retained
                .weights
                .iter()
                .zip(&actual.weights)
                .map(|(w, h)| (w - h).abs())
                .fold(0., f64::max);
            assert!(
                retained
                    .weights
                    .iter()
                    .zip(&actual.weights)
                    .all(|(w, h)| w.to_bits() == h.to_bits())
            );
            assert_eq!(retained.iterations, 0);
            let zero_positions = vec![0.0; scores.len()];
            reuse.target_positions = &zero_positions;
            let changed = solve_compact_long_only_controls(&reuse, Some(&support)).unwrap();
            assert!(
                changed
                    .weights
                    .iter()
                    .zip(&actual.weights)
                    .all(|(w, h)| w.to_bits() == h.to_bits())
            );
            assert_eq!(changed.iterations, 0);
            assert_ne!(changed.objective.to_bits(), retained.objective.to_bits());
            assert!(retained.one_way_turnover.unwrap() <= zero.solver.tolerance);
            assert!(retained.max_constraint_violation <= zero.solver.tolerance);
            println!(
                "CR161 zero-turnover complete={complete} identity_error={identity_error} turnover={} violation={} prior_sum={:.17e}",
                retained.one_way_turnover.unwrap(),
                retained.max_constraint_violation,
                actual.weights.iter().sum::<f64>()
            );
        }
        let error = baseline
            .weights
            .iter()
            .zip(&actual.weights)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        assert!(error <= 1e-6, "weight error={error}");
        assert!((baseline.objective - actual.objective).abs() <= 1e-8);
        assert!(actual.max_constraint_violation <= 1e-8);
        for i in 0..scores.len() {
            if !support.supported_rows().contains(&i) {
                assert_eq!(actual.weights[i].to_bits(), benchmark[i].to_bits());
            }
        }
        let request = serde_json::json!({"kind":"opt","portfolio_scenario":name,
            "carried_construction":"90% genuine benchmark + 10% genuine root-cap, or 95% benchmark and cash; not observed execution",
            "asset_keys":old.asset_keys,"symbols":support.styles().symbols(),"z":support.styles().values(),
            "missing_reasons":support.styles().missing_reasons(),"supported":support.supported_rows(),
            "industry":support.industries(),"benchmark":benchmark,"target_positions":scores,"covariance":dense.covariance.data,
            "source":support.styles().input_fingerprint(),"support_fingerprint":support.fingerprint(),
            "returns_fingerprint":returns.fingerprint(),"compact_covariance_fingerprint":compact.version(),
            "previous":previous,"weights":actual.weights,"objective":actual.objective,"one_way_turnover":actual.one_way_turnover,
            "upper":controls.max_position,"turnover":controls.one_way_turnover_limit,"industry_bound":controls.industry_active_bound,
            "style_bound":controls.style_active_bound,"risk":controls.risk_aversion,
            "rho":controls.position_tracking_penalty,"penalty":controls.turnover_penalty});
        alfars_risk::pinning_reference(
            &request,
            &format!("cr170-positions-compact-{complete}-{name}"),
        );
        let under = CompactLongOnlyControlInput {
            max_task_allocation_bytes: actual.allocation_bytes - 1,
            ..new
        };
        assert!(matches!(
            solve_compact_long_only_controls(&under, Some(&support)),
            Err(FeasibilityError::ResourceLimit { .. })
        ));
        let exact = CompactLongOnlyControlInput {
            max_task_allocation_bytes: actual.allocation_bytes,
            ..under
        };
        let repeated = solve_compact_long_only_controls(&exact, Some(&support)).unwrap();
        assert_eq!(actual.weights, repeated.weights);
        println!(
            "CR161 complete={complete} scenario={name} assets={} supported={} T={t} max_weight_error={error} compact_bytes={} dense_bytes={}",
            scores.len(),
            styles.asset_keys().len(),
            actual.allocation_bytes,
            baseline.allocation_bytes
        );
    }
    for (name, c) in [
        (
            "zero-bands",
            LongOnlyControls {
                industry_active_bound: 0.,
                style_active_bound: 0.,
                ..controls.clone()
            },
        ),
        (
            "infeasible-cap",
            LongOnlyControls {
                max_position: 0.0001,
                ..controls.clone()
            },
        ),
        (
            "infeasible-turnover",
            LongOnlyControls {
                one_way_turnover_limit: 0.,
                ..controls.clone()
            },
        ),
    ] {
        let input = CompactLongOnlyControlInput {
            asset_keys: support.styles().asset_keys(),
            target_positions: &scores,
            previous_weights: if name == "infeasible-turnover" {
                Some(&carried)
            } else {
                None
            },
            covariance: &compact,
            neutrality: NeutralityInputs {
                industries: universe.industries(),
                benchmark: universe.benchmark(),
                styles: &styles,
            },
            controls: &c,
            max_task_allocation_bytes: CAP,
        };
        let result = solve_compact_long_only_controls(&input, Some(&support));
        if name.starts_with("infeasible") {
            assert!(result.is_err(), "{name}");
        } else {
            assert!(result.unwrap().max_constraint_violation <= 1e-8);
        }
    }
}

#[test]
fn opt_compact_controls_real_reference() {
    compare(false);
    compare(true);
}

#[test]
fn opt_compact_controls_reject_foreign_real() {
    let data = alfars_data::legacy::research::daily_styles::tests::real_input();
    let risk = RiskService::new();
    let support = risk
        .pure_style_portfolios_with_pins(data, &DailyStyleDeclaration::default(), CAP)
        .unwrap();
    let styles = support.supported_exposures().unwrap();
    let returns = data.daily_returns(2, 2, CAP).unwrap();
    let covariance = risk
        .compact_ledoit_wolf_covariance(
            &LedoitWolfDeclaration {
                lookback_sessions: 2,
                minimum_observations: 2,
            },
            &returns,
            data.at(),
            CAP,
        )
        .unwrap();
    let scores: Vec<_> = support
        .styles()
        .values()
        .chunks_exact(7)
        .map(|r| r[0].unwrap())
        .collect();
    let scores = super::tests::positions(&scores);
    let universe = data.benchmark_universe();
    let c = controls();
    let mut axis = styles.asset_keys().to_vec();
    axis.rotate_left(1);
    let mut request = CompactLongOnlyControlInput {
        asset_keys: &axis,
        target_positions: &scores,
        previous_weights: None,
        covariance: &covariance,
        neutrality: NeutralityInputs {
            industries: universe.industries(),
            benchmark: universe.benchmark(),
            styles: &styles,
        },
        controls: &c,
        max_task_allocation_bytes: CAP,
    };
    assert!(solve_compact_long_only_controls(&request, Some(&support)).is_err());
    request.asset_keys = &[];
    assert!(solve_compact_long_only_controls(&request, None).is_err());
    request.asset_keys = styles.asset_keys();
    let foreign = alfars_data::legacy::research::daily_styles::tests::suspension_input();
    request.neutrality.industries = foreign.benchmark_universe().industries();
    assert!(solve_compact_long_only_controls(&request, Some(&support)).is_err());
    request.neutrality.industries = universe.industries();
    request.neutrality.benchmark = foreign.benchmark_universe().benchmark();
    assert!(solve_compact_long_only_controls(&request, Some(&support)).is_err());
    println!(
        "CR161 compact entry rejects reordered/empty axis and foreign genuine industry/benchmark owners"
    );
}

#[test]
fn opt_compact_controls_resource_real() {
    use alfars_core::time::{Date, ResearchCtx, ResearchCutoff, Timestamp, VisibilityCtx};
    use alfars_data::legacy::research::universe::{UniverseDefinition, UniverseLake};
    use alfars_data::{Master, SyncMode};
    use alfars_risk::{ExposurePreprocessDeclaration, StyleExposureInput};
    let _guard = alfars_data::legacy::research::factor_coverage::tests::REAL_LAKE
        .lock()
        .unwrap();
    let lake = UniverseLake::from_root(alfars_data::testkit::require_tushare_root(
        "compact-resource",
    ));
    let day = Date::from_civil(2024, 6, 17).unwrap();
    let symbols = lake.members("000905.SH", &[], day).unwrap();
    assert!(symbols.len() > 300);
    let mut fixture = alfars_data::testkit::tushare_daily_symbols_window(
        "compact-resource",
        Date::from_civil(2024, 6, 10).unwrap(),
        Date::from_civil(2024, 6, 14).unwrap(),
        None,
        &symbols.iter().map(String::as_str).collect::<Vec<_>>(),
    );
    let pool = fixture
        .env
        .pool(&Master::new(&fixture.env.archive, &fixture.env.registry));
    fixture
        .env
        .feed
        .sync(
            &pool,
            &fixture.source,
            &fixture.table.1,
            SyncMode::FullBaseline,
            Some(fixture.window),
        )
        .unwrap();
    let at = Timestamp::from_civil_utc(2024, 6, 17, 7, 0, 0, 0).unwrap();
    let visibility = VisibilityCtx::Research(ResearchCtx::new(
        ResearchCutoff::at(Timestamp::from_civil_utc(2026, 9, 30, 0, 0, 0, 0).unwrap()),
        0,
    ));
    let selection = lake
        .resolve_selection(&UniverseDefinition {
            name: "cr161-resource-zz500".into(),
            base_alias: "zz500".into(),
            base: "000905.SH".into(),
            excludes: Vec::new(),
            axis_fingerprint: String::new(),
            ingredients: BTreeMap::new(),
        })
        .unwrap();
    let universe = lake
        .benchmark_universe(&pool, &visibility, &selection, at)
        .unwrap();
    let returns = pool
        .daily_simple_returns(&visibility, &fixture.table.1, &universe, at, 2, 2)
        .unwrap();
    let n = returns.asset_keys().len();
    assert!(n > 300);
    let raw = &returns.values()[returns.values().len() - n..];
    let positions = super::tests::positions(raw);
    let scores = positions.as_slice();
    // This resource probe is labelled as a return exposure. It never replaces
    // any of the seven production styles or creates market observations.
    let styles = RiskService::new()
        .style_exposures(
            StyleExposureInput::from_owner_values(
                alfars_data::legacy::research::universe::shanghai_trading_date(at).unwrap(),
                returns.asset_keys().to_vec(),
                vec!["real_last_return_resource_probe".into()],
                raw.to_vec(),
                vec![true; n],
                vec![returns.fingerprint().to_string()],
                vec![ExposurePreprocessDeclaration {
                    winsorize_quantile: None,
                    standardize: true,
                }],
            )
            .unwrap(),
            at,
        )
        .unwrap();
    let covariance = RiskService::new()
        .compact_ledoit_wolf_covariance(
            &LedoitWolfDeclaration {
                lookback_sessions: 2,
                minimum_observations: 2,
            },
            &returns,
            at,
            CAP,
        )
        .unwrap();
    let c = controls();
    let request = CompactLongOnlyControlInput {
        asset_keys: returns.asset_keys(),
        target_positions: scores,
        previous_weights: Some(universe.benchmark().unit_weights()),
        covariance: &covariance,
        neutrality: NeutralityInputs {
            industries: universe.industries(),
            benchmark: universe.benchmark(),
            styles: &styles,
        },
        controls: &c,
        max_task_allocation_bytes: CAP,
    };
    let output = solve_compact_long_only_controls(&request, None).unwrap();
    assert_eq!(output.weights.len(), n);
    let short = CompactLongOnlyControlInput {
        max_task_allocation_bytes: output.allocation_bytes - 1,
        ..request
    };
    assert!(matches!(
        solve_compact_long_only_controls(&short, None),
        Err(FeasibilityError::ResourceLimit { .. })
    ));
    let exact = CompactLongOnlyControlInput {
        max_task_allocation_bytes: output.allocation_bytes,
        ..short
    };
    assert_eq!(
        solve_compact_long_only_controls(&exact, None)
            .unwrap()
            .weights,
        output.weights
    );
    let report = serde_json::json!({"assets":n,"return_rows":2,"allocation_bytes":output.allocation_bytes,
        "cap":CAP,"index":"000905.SH","returns":returns.fingerprint(),"covariance":covariance.version(),
        "max_violation":output.max_constraint_violation,"qualification":"genuine larger-axis resource probe, not production style model or top4000 performance"});
    let folder = std::path::Path::new(".artifacts/verification/compact-controlled-risk");
    std::fs::create_dir_all(folder).unwrap();
    std::fs::write(
        folder.join("resource-real.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
    println!("{report}");
}
