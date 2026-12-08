use super::*;
use alfars_data::legacy::research::daily_styles::effective_channel;
use alfars_data::legacy::research::daily_styles::projection_tests::{CAP, real_projection};
use std::io::{BufWriter, Write};
use std::process::{Command, Stdio};
use std::sync::{Arc, OnceLock};

fn declaration() -> DailyStyleDeclaration {
    DailyStyleDeclaration {
        verified_suspensions: true,
        estimate_ipo_momentum: true,
        ..Default::default()
    }
}

fn report(year: i32) -> Arc<DailyStyleReport> {
    static EARLY: OnceLock<Arc<DailyStyleReport>> = OnceLock::new();
    static MODERN: OnceLock<Arc<DailyStyleReport>> = OnceLock::new();
    Arc::clone(
        (if year == 2010 { &EARLY } else { &MODERN }).get_or_init(|| {
            Arc::new(
                RiskService::new()
                    .projected_daily_styles(real_projection(year), &declaration(), CAP)
                    .unwrap(),
            )
        }),
    )
}

#[test]
fn risk_normalization_basis_real() {
    use alfars_core::ids::InstrumentId;
    use alfars_core::time::{ResearchCtx, ResearchCutoff, VisibilityCtx};
    use alfars_data::Master;
    let _guard = alfars_data::legacy::research::factor_coverage::tests::REAL_LAKE
        .lock()
        .unwrap();
    let (mut env, mut universe, _) =
        alfars_data::legacy::research::factor_coverage::tests::configured_fixture();
    universe.base = "free_cap_top(4000)".into();
    universe.base_alias = universe.base.clone();
    universe.excludes = vec!["listed_lt:2y".into()];
    universe.ingredients = env
        .universe_lake()
        .unwrap()
        .ingredient_fingerprints(&universe.base)
        .unwrap();
    let master = Master::new(&env.archive, &env.registry);
    let pool = env.pool(&master);
    let cutoff = alfars_data::legacy::research::daily_styles::projection_tests::projection_cutoff();
    let visibility = VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::at(cutoff), 0));
    let times = [
        Timestamp::from_civil_utc(2020, 1, 2, 1, 0, 0, 0).unwrap(),
        Timestamp::from_civil_utc(2020, 1, 3, 1, 0, 0, 0).unwrap(),
    ];
    // Reserve a genuine B-only dependency through the existing producer.
    let registration = env
        .daily_style_projection_history(&pool, &visibility, &universe, &times, 253, &[], CAP)
        .unwrap();
    let original = registration
        .projection(0, &[], CAP - registration.retained_budget())
        .unwrap();
    let held = original
        .benchmark_universe()
        .benchmark()
        .asset_keys()
        .iter()
        .copied()
        .find(|key| {
            let row = original
                .observations()
                .panel()
                .instruments()
                .binary_search(&InstrumentId::new(*key))
                .unwrap();
            !original.eligible_rows().contains(&row)
        })
        .map(InstrumentId::new)
        .unwrap();
    drop(original);
    drop(registration);
    let history = env
        .daily_style_projection_history(&pool, &visibility, &universe, &times, 253, &[held], CAP)
        .unwrap();
    let cap = CAP - history.retained_budget();
    let empty = history.projection(0, &[], cap).unwrap();
    let carried = history.projection(0, &[held], cap).unwrap();
    assert_ne!(empty.fingerprint(), carried.fingerprint());
    let risk = RiskService::new();
    let a = risk
        .projected_daily_styles(&empty, &declaration(), cap)
        .unwrap();
    let b = risk
        .projected_daily_styles(&carried, &declaration(), cap)
        .unwrap();
    assert_eq!(a.normalization_asset_keys(), b.normalization_asset_keys());
    assert_eq!(
        a.normalization_basis_fingerprint().unwrap(),
        b.normalization_basis_fingerprint().unwrap()
    );
    let later = history.projection(1, &[], cap).unwrap();
    let later = risk
        .projected_daily_styles(&later, &declaration(), cap)
        .unwrap();
    assert_ne!(
        a.normalization_basis_fingerprint().unwrap(),
        later.normalization_basis_fingerprint().unwrap()
    );
    println!("NORMALIZATION_BASIS_REAL equal_S_different_H=true different_date_distinct=true");
}

fn oracle(request: &serde_json::Value, script: &str) -> serde_json::Value {
    let python = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(if cfg!(windows) {
        ".venv/Scripts/python.exe"
    } else {
        ".venv/bin/python"
    });
    let mut child = Command::new(python)
        .arg(script)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = BufWriter::new(child.stdin.take().unwrap());
    serde_json::to_writer(&mut stdin, request).unwrap();
    stdin.flush().unwrap();
    drop(stdin);
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn risk_zero_liquidity_clip_real() {
    let input = real_projection(2010);
    let before = report(2010);
    let declared = DailyStyleDeclaration {
        clip_suspended_zero_liquidity: true,
        ..declaration()
    };
    let service = RiskService::new();
    let after = service
        .projected_daily_styles(input, &declared, CAP)
        .unwrap();
    assert!(service.projected_daily_styles(input, &declared, 1).is_err());
    for bad in [
        DailyStyleDeclaration {
            verified_suspensions: false,
            ..declared.clone()
        },
        DailyStyleDeclaration {
            winsorize_quantile: None,
            ..declared.clone()
        },
    ] {
        assert!(bad.history_sessions().is_err());
    }
    let mut old = serde_json::to_value(&declared).unwrap();
    old.as_object_mut()
        .unwrap()
        .remove("clip_suspended_zero_liquidity");
    let old: DailyStyleDeclaration = serde_json::from_value(old).unwrap();
    assert!(!old.clip_suspended_zero_liquidity);
    assert_eq!(before.raw_values(), after.raw_values());
    assert_eq!(before.observation_counts(), after.observation_counts());
    assert_eq!(
        before.suspension_derived_counts(),
        after.suspension_derived_counts()
    );
    assert_eq!(
        before.market_estimated_return_counts(),
        after.market_estimated_return_counts()
    );
    assert_ne!(before.fingerprint(), after.fingerprint());
    for (i, flag) in after.liquidity_clipped().iter().enumerate() {
        for k in 0..7 {
            let cell = i * 7 + k;
            if *flag && k == 5 {
                assert_eq!(before.missing_reasons()[cell], Some(UndefinedArithmetic));
                assert_eq!(after.missing_reasons()[cell], None);
                assert!(after.values()[cell].unwrap().is_finite());
            } else {
                assert_eq!(before.values()[cell], after.values()[cell]);
                assert_eq!(
                    before.missing_reasons()[cell],
                    after.missing_reasons()[cell]
                );
            }
        }
    }
    for name in ["600102.SH", "600022.SH"] {
        let i = after
            .symbols()
            .iter()
            .position(|symbol| symbol == name)
            .unwrap();
        assert!(after.liquidity_clipped()[i], "{name}");
        assert!(input.benchmark_weights()[i] > 0.0);
    }
    let selected = after
        .liquidity_clipped()
        .iter()
        .enumerate()
        .filter_map(|(i, clipped)| clipped.then_some(i))
        .collect::<Vec<_>>();
    let subset = after.project_rows(&selected).unwrap();
    assert!(subset.liquidity_clipped().iter().all(|v| *v));
    assert_eq!(
        after.normalization_basis_fingerprint().unwrap(),
        subset.normalization_basis_fingerprint().unwrap()
    );
    let observations = input.observations();
    let turnover = effective_channel(observations, "turnover_rate").unwrap();
    let support = observations.suspension_support().unwrap();
    let request = serde_json::json!({
        "symbols":after.symbols(),"asset_keys":after.asset_keys(),"population":input.eligible_rows(),
        "raw":after.raw_values(),"values":after.values(),"reasons":after.missing_reasons(),"clipped":after.liquidity_clipped(),
        "turnover":turnover.values,"missing":turnover.missing,"whole_day":support.whole_day,"before_listing":support.before_listing,
        "lookback":declared.liquidity_sessions,"quantile":declared.winsorize_quantile,
    });
    let checked = oracle(&request, "tests/oracles/zero_liquidity_reference.py");
    println!("ZERO_LIQUIDITY_CLIP_REAL {checked}");
}

fn directory() -> std::path::PathBuf {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(".artifacts/verification/historical-suspension-coverage");
    std::fs::create_dir_all(&path).unwrap();
    path
}

#[test]
fn risk_projected_daily_styles_real_reference() {
    for year in [2010, 2020] {
        let input = real_projection(year);
        assert!(
            RiskService::new()
                .projected_daily_styles(input, &DailyStyleDeclaration::default(), CAP)
                .is_err()
        );
        assert!(
            RiskService::new()
                .projected_daily_styles(input, &declaration(), 1)
                .is_err()
        );
        let report = report(year);
        let observations = input.observations();
        let support = observations.suspension_support().unwrap();
        let fields: std::collections::BTreeMap<_, _> = observations.panel().fields().iter().map(|f| {
            (f.as_str(), serde_json::json!({"values":observations.panel().field_values(f).unwrap(),
                "missing":observations.panel().field_missing(f).unwrap().iter().map(Option::is_some).collect::<Vec<_>>()}))
        }).collect();
        let mut request = serde_json::json!({"fields":fields,"index":observations.index_close(),
            "dates":observations.panel().dates(),"symbols":report.symbols(),"asset_keys":report.asset_keys(),
            "declaration":report.declaration(),"raw":report.raw_values(),"values":report.values(),
            "reasons":report.missing_reasons(),"counts":report.observation_counts(),
            "derived_counts":report.suspension_derived_counts(),"estimated_counts":report.market_estimated_return_counts(),
            "whole_day":support.whole_day,"before_listing":support.before_listing,"suspension_known":input.suspension_known(),
            "normalization_rows":input.eligible_rows(),"normalization_keys":report.normalization_asset_keys(),
            "industry_rows":input.industry_rows(),"industries":input.industries().industries(),"industry_revision":input.industries().source_revision(),
            "benchmark_keys":input.benchmark_universe().benchmark().asset_keys(),"benchmark_raw_weights":input.benchmark_universe().benchmark().raw_percent_weights(),
            "benchmark_weights":input.benchmark_weights(),"held_rows":input.held_rows(),"age_eligible":input.age_eligible(),
            "parent":input.fingerprint(),"report":report.fingerprint()});
        // Exercise the strict return subset independently of style availability.
        // This is a calculation witness, not a change to production C support.
        let channel =
            alfars_data::legacy::research::daily_styles::effective_channel(observations, "close")
                .unwrap();
        let n = observations.symbols().len();
        let h = observations.panel().dates().len();
        let return_rows: Vec<_> = (0..n)
            .filter(|&i| {
                (h - 61..h).all(|t| {
                    let j = t * n + i;
                    channel.missing[j].is_none()
                        && channel.values[j].is_finite()
                        && channel.values[j] > 0.0
                })
            })
            .collect();
        let keys: Vec<_> = return_rows
            .iter()
            .map(|&i| report.asset_keys()[i])
            .collect();
        let returns = input.daily_returns_for_assets(&keys, 60, 60, CAP).unwrap();
        assert_eq!(returns.parent_fingerprint(), Some(input.fingerprint()));
        assert_eq!(returns.asset_keys(), keys);
        assert_eq!(returns.dates(), &observations.panel().dates()[h - 60..]);
        assert!(input.daily_returns_for_assets(&keys, 60, 59, CAP).is_err());
        assert!(input.daily_returns_for_assets(&keys, 60, 60, 1).is_err());
        request["returns"] = serde_json::json!({"rows":return_rows,"keys":keys,"values":returns.values(),"derived":returns.suspension_derived()});
        serde_json::to_writer(
            BufWriter::new(
                std::fs::File::create(directory().join(format!("style-{year}.json"))).unwrap(),
            ),
            &request,
        )
        .unwrap();
        let result = oracle(&request, "tests/oracles/daily_styles_reference.py");
        std::fs::write(
            directory().join(format!("style-{year}-oracle.json")),
            serde_json::to_vec_pretty(&result).unwrap(),
        )
        .unwrap();
        let benchmark_rows: Vec<_> = input
            .benchmark_weights()
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| (w > 0.0).then_some(i))
            .collect();
        let complete = benchmark_rows
            .iter()
            .filter(|&&i| {
                report.values()[i * 7..i * 7 + 7]
                    .iter()
                    .all(Option::is_some)
            })
            .count();
        let unavailable: Vec<_> = benchmark_rows.iter().filter_map(|&i| {
            let reasons = &report.missing_reasons()[i * 7..i * 7 + 7];
            reasons.iter().any(Option::is_some).then(|| serde_json::json!({
                "symbol":report.symbols()[i], "weight":input.benchmark_weights()[i], "reasons":reasons
            }))
        }).collect();
        std::fs::write(directory().join(format!("benchmark-{year}.json")), serde_json::to_vec_pretty(
            &serde_json::json!({"year":year,"benchmark_rows":benchmark_rows.len(),"complete_styles":complete,"unavailable":unavailable})
        ).unwrap()).unwrap();
        println!(
            "HISTORICAL_BENCHMARK year={year} complete={complete}/{}",
            benchmark_rows.len()
        );
        println!("CR166_STYLE year={year} {result}");
    }
    assert!(report(2020).covariance_rows(real_projection(2010)).is_err());
    // Same population is the existing ordinary Risk route's numerical lower bound.
    let (mut env, universe, _) =
        alfars_data::legacy::research::factor_coverage::tests::configured_fixture();
    let master = alfars_data::Master::new(&env.archive, &env.registry);
    let pool = env.pool(&master);
    let visibility =
        alfars_core::time::VisibilityCtx::Research(alfars_core::time::ResearchCtx::new(
            alfars_core::time::ResearchCutoff::at(
                Timestamp::from_civil_utc(2026, 10, 4, 1, 39, 27, 0).unwrap(),
            ),
            0,
        ));
    let at = Timestamp::from_civil_utc(2024, 6, 17, 1, 0, 0, 0).unwrap();
    let history = env
        .daily_style_projection_history(&pool, &visibility, &universe, &[at], 253, &[], CAP)
        .unwrap();
    let input = history
        .projection(0, &[], CAP - history.retained_budget())
        .unwrap();
    assert_eq!(
        input.eligible_rows().len(),
        input.observations().symbols().len()
    );
    let ordinary = RiskService::new()
        .daily_styles_from_observations(input.observations(), &declaration(), CAP)
        .unwrap();
    let projected = RiskService::new()
        .projected_daily_styles(&input, &declaration(), CAP)
        .unwrap();
    assert_eq!(ordinary.raw_values(), projected.raw_values());
    assert_eq!(ordinary.values(), projected.values());
    assert_eq!(ordinary.missing_reasons(), projected.missing_reasons());
    assert_eq!(
        ordinary.observation_counts(),
        projected.observation_counts()
    );
    assert_eq!(
        ordinary.suspension_derived_counts(),
        projected.suspension_derived_counts()
    );
    assert_eq!(
        ordinary.market_estimated_return_counts(),
        projected.market_estimated_return_counts()
    );
}

#[test]
fn risk_projected_pure_styles_real_reference() {
    let input = real_projection(2020);
    let styles = report(2020);
    let covariance_rows = styles.covariance_rows(input).unwrap();
    let pure = RiskService::new()
        .projected_pure_style_portfolios(input, Arc::clone(&styles), CAP)
        .unwrap();
    let pure_keys = pure.styles().asset_keys();
    assert_eq!(
        pure.styles().normalization_asset_keys(),
        styles.normalization_asset_keys()
    );
    let expected: Vec<_> = input
        .eligible_rows()
        .iter()
        .filter(|i| covariance_rows.contains(i))
        .map(|&i| styles.asset_keys()[i])
        .collect();
    assert_eq!(pure_keys, expected);
    assert!(
        covariance_rows
            .iter()
            .any(|&i| pure_keys.binary_search(&styles.asset_keys()[i]).is_err())
    );
    for (i, key) in pure_keys.iter().enumerate() {
        let row = styles.asset_keys().binary_search(key).unwrap();
        assert_eq!(
            &pure.styles().values()[i * 7..i * 7 + 7],
            &styles.values()[row * 7..row * 7 + 7]
        );
    }
    let request = serde_json::json!({"asset_keys":pure_keys,"z":pure.styles().values(),"raw":pure.styles().raw_values(),
        "industry":pure.industries(),"industry_names":pure.industry_names(),"q":pure.regression_weights(),
        "weights":pure.weights(),"style_exposures":pure.style_exposures(),"industry_exposures":pure.industry_exposures(),
        "net":pure.net_weights(),"gross":pure.gross_weights()});
    serde_json::to_writer(
        BufWriter::new(std::fs::File::create(directory().join("pure-2020.json")).unwrap()),
        &request,
    )
    .unwrap();
    let result = oracle(&request, "tests/oracles/pure_style_portfolios_reference.py");
    std::fs::write(
        directory().join("pure-2020-oracle.json"),
        serde_json::to_vec_pretty(&result).unwrap(),
    )
    .unwrap();
    println!(
        "CR166_PURE C={} P={} {result}",
        covariance_rows.len(),
        pure_keys.len()
    );
    assert!(
        RiskService::new()
            .projected_pure_style_portfolios(real_projection(2010), styles, CAP)
            .is_err()
    );
    let keys: Vec<_> = covariance_rows
        .iter()
        .map(|&i| report(2020).asset_keys()[i])
        .collect();
    match input.daily_returns_for_assets(&keys, 60, 60, CAP) {
        Ok(returns) => {
            assert_eq!(returns.asset_keys(), keys);
            assert_eq!(returns.parent_fingerprint(), Some(input.fingerprint()));
            println!("CR166_RETURNS C={} complete suffix60", keys.len());
        }
        Err(error) => println!("CR166_RETURNS unavailable, strict rule retained: {error}"),
    }
}
