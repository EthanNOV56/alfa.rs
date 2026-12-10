//! Genuine Data/Risk owners; prior holdings are actual solved portfolios.
use super::*;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{ResearchCtx, ResearchCutoff, Timestamp, VisibilityCtx};
use alfars_data::Master;
use alfars_data::legacy::research::{DailyReturnSnapshot, DailyStyleProjection};
use alfars_risk::{DailyStyleDeclaration, LedoitWolfDeclaration, RiskService};
use std::io::{BufWriter, Write};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

const CAP: usize = 16 * 1024 * 1024 * 1024;

struct Case {
    projection: DailyStyleProjection,
    styles: DailyStyleReport,
    returns: DailyReturnSnapshot,
    covariance: CompactCovarianceView,
    target_positions: Vec<f64>,
    prices: Vec<Option<f64>>,
}

fn acquire(top: bool, age_filter: bool, modern: bool, held: &[InstrumentId]) -> Case {
    let _guard = alfars_data::legacy::research::factor_coverage::tests::REAL_LAKE
        .lock()
        .unwrap();
    let (mut env, mut universe, _) =
        alfars_data::legacy::research::factor_coverage::tests::configured_fixture();
    if top {
        universe.base = "free_cap_top(4000)".into();
        universe.base_alias = universe.base.clone();
        universe.ingredients = env
            .universe_lake()
            .unwrap()
            .ingredient_fingerprints(&universe.base)
            .unwrap();
    }
    universe.excludes = if age_filter {
        vec!["listed_lt:2y".into()]
    } else {
        vec![]
    };
    let master = Master::new(&env.archive, &env.registry);
    let pool = env.pool(&master);
    let cutoff = alfars_data::legacy::research::daily_styles::projection_tests::projection_cutoff();
    let visibility = VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::at(cutoff), 0));
    let at = if modern {
        Timestamp::from_civil_utc(2024, 6, 17, 1, 0, 0, 0).unwrap()
    } else {
        Timestamp::from_civil_utc(2020, 1, 2, 1, 0, 0, 0).unwrap()
    };
    if !held.is_empty() {
        // This test recreated Data after the initial solve. Register its
        // actual members through genuine acquisition before passing carried
        // IDs, as the continuous production environment already has done.
        let registration = env
            .daily_style_projection_history(&pool, &visibility, &universe, &[at], 2, &[], CAP)
            .unwrap();
        drop(registration);
    }
    let history = env
        .daily_style_projection_history(&pool, &visibility, &universe, &[at], 505, held, CAP)
        .unwrap();
    let projection = history
        .projection(0, held, CAP - history.retained_budget())
        .unwrap();
    drop(history);
    let risk = RiskService::new();
    let styles = risk
        .projected_daily_styles(
            &projection,
            &DailyStyleDeclaration {
                verified_suspensions: true,
                suspension_warmup_sessions: 252,
                estimate_ipo_momentum: true,
                ..Default::default()
            },
            CAP,
        )
        .unwrap();
    let covariance_rows = styles.covariance_rows(&projection).unwrap();
    let keys: Vec<_> = covariance_rows
        .iter()
        .map(|&i| styles.asset_keys()[i])
        .collect();
    let returns = projection
        .daily_returns_for_assets(&keys, 60, 60, CAP)
        .unwrap();
    let covariance = risk
        .compact_ledoit_wolf_covariance(
            &LedoitWolfDeclaration {
                lookback_sessions: 60,
                minimum_observations: 60,
            },
            &returns,
            at,
            CAP,
        )
        .unwrap();
    let n = styles.asset_keys().len();
    let channel = alfars_data::legacy::research::daily_styles::effective_channel(
        projection.observations(),
        "close",
    )
    .unwrap();
    let offset = channel.values.len() - n;
    let mut prices = vec![None; n];
    for &i in projection.eligible_rows() {
        assert!(channel.missing[offset + i].is_none());
        let price = channel.values[offset + i];
        assert!(price.is_finite() && price > 0.0);
        prices[i] = Some(price);
    }
    let labels = alfars_expr::kernels::cs::cs_qcut(&prices, 5).unwrap();
    assert!((0..5).all(|bin| labels.contains(&Some(bin))));
    let labels: Vec<_> = labels.into_iter().map(|v| v.map(|v| v as u32)).collect();
    let mut target_positions = vec![0.0; n];
    alfars_expr::legacy::qcut::signed_top_bottom_row(&labels, &mut target_positions, 4, 0).unwrap();
    Case {
        projection,
        styles,
        returns,
        covariance,
        target_positions,
        prices,
    }
}

fn small() -> &'static Case {
    static CASE: OnceLock<Case> = OnceLock::new();
    CASE.get_or_init(|| acquire(false, false, false, &[]))
}

fn controls() -> LongOnlyControls {
    LongOnlyControls {
        solver: ClarabelSolverDeclaration {
            tolerance: 1e-8,
            max_iterations: 500,
        },
        ..super::super::tests::controls()
    }
}

impl Case {
    fn request<'a>(
        &'a self,
        previous: Option<&'a [f64]>,
        controls: &'a LongOnlyControls,
    ) -> ProjectedLongOnlyControlInput<'a> {
        ProjectedLongOnlyControlInput {
            termination_notices: None,
            projection: &self.projection,
            styles: &self.styles,
            covariance_source: &self.returns,
            covariance: &self.covariance,
            target_positions: &self.target_positions,
            previous_weights: previous,
            controls,
            max_task_allocation_bytes: CAP,
        }
    }
}

fn reference(
    case: &Case,
    input: &ProjectedLongOnlyControlInput<'_>,
    output: &LongOnlyControlOutput,
    name: &str,
    solve: bool,
) {
    let n = case.styles.asset_keys().len();
    let mut industry = vec![None; n];
    for (&i, label) in case
        .projection
        .industry_rows()
        .iter()
        .zip(case.projection.industries().industries())
    {
        industry[i] = Some(label.as_str());
    }
    let c = input.controls;
    let b = case.projection.benchmark_universe().benchmark();
    let mut value = serde_json::json!({"asset_keys":case.styles.asset_keys(),"symbols":case.styles.symbols(),
        "benchmark":case.projection.benchmark_weights(),"benchmark_keys":b.asset_keys(),"benchmark_unit_weights":b.unit_weights(),
        "z":case.styles.values(),"reasons":case.styles.missing_reasons(),"eligible":case.projection.eligible_rows(),"held":case.projection.held_rows(),"age_eligible":case.projection.age_eligible(),"industry":industry,
        "covariance_rows":case.styles.covariance_rows(&case.projection).unwrap(),"returns":case.returns.values(),"centered":case.covariance.centered(),"covariance_scale":case.covariance.scale(),"covariance_diagonal":case.covariance.diagonal(),
        "target_positions":case.target_positions,"score_prices":case.prices,"previous":input.previous_weights,"weights":output.weights,"objective":output.objective,"one_way_turnover":output.one_way_turnover,"industry_active":output.industry_active,"style_active":output.style_active});
    let metadata = serde_json::json!({"upper":c.max_position,"turnover":c.one_way_turnover_limit,"industry_bound":c.industry_active_bound,"style_bound":c.style_active_bound,"risk":c.risk_aversion,"rho":c.position_tracking_penalty,"penalty":c.turnover_penalty,"tolerance":c.solver.tolerance,
        "parent":case.projection.fingerprint(),"style_source":case.styles.input_fingerprint(),"returns_parent":case.returns.parent_fingerprint(),"returns_fingerprint":case.returns.fingerprint(),"covariance_source":case.covariance.input_fingerprint(),"date":case.styles.at().micros(),"observation_end":case.styles.observation_end(),"solve_reference":solve,"allocation_bytes":output.allocation_bytes});
    value
        .as_object_mut()
        .unwrap()
        .extend(metadata.as_object().unwrap().clone());
    let dir = std::path::Path::new(".artifacts/verification/full-period-opt-consumer/projected");
    std::fs::create_dir_all(dir).unwrap();
    serde_json::to_writer(
        BufWriter::new(std::fs::File::create(dir.join(format!("{name}.json"))).unwrap()),
        &value,
    )
    .unwrap();
    let python = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(if cfg!(windows) {
        ".venv/Scripts/python.exe"
    } else {
        ".venv/bin/python"
    });
    let mut child = Command::new(python)
        .arg("tests/oracles/projected_controls_reference.py")
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = BufWriter::new(child.stdin.take().unwrap());
    serde_json::to_writer(&mut stdin, &value).unwrap();
    stdin.flush().unwrap();
    drop(stdin);
    let result = child.wait_with_output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    std::fs::write(dir.join(format!("{name}-oracle.json")), &result.stdout).unwrap();
    let mut summary: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    summary
        .as_object_mut()
        .unwrap()
        .remove("inequality_signed_residuals");
    println!("{name}: {summary}");
}

#[test]
fn opt_projected_controls_real_reference() {
    let case = small();
    let c = controls();
    let request = case.request(None, &c);
    let output = solve_projected_long_only_controls(&request).unwrap();
    reference(case, &request, &output, "small-initial", true);
    let held: Vec<_> = output
        .weights
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| (w != 0.0).then_some(InstrumentId::new(case.styles.asset_keys()[i])))
        .collect();
    let carried = acquire(false, false, false, &held);
    assert_eq!(carried.styles.asset_keys(), case.styles.asset_keys());
    let repeated = carried.request(Some(&output.weights), &c);
    let repeated_output = solve_projected_long_only_controls(&repeated).unwrap();
    reference(&carried, &repeated, &repeated_output, "small-carried", true);
    let zero = LongOnlyControls {
        one_way_turnover_limit: 0.0,
        ..c.clone()
    };
    let mut zero_input = carried.request(Some(&output.weights), &zero);
    let retained = solve_projected_long_only_controls(&zero_input).unwrap();
    assert!(
        retained
            .weights
            .iter()
            .zip(&output.weights)
            .all(|(w, h)| w.to_bits() == h.to_bits())
    );
    assert_eq!(retained.iterations, 0);
    assert!(retained.one_way_turnover.unwrap() <= zero.solver.tolerance);
    reference(
        &carried,
        &zero_input,
        &retained,
        "small-zero-turnover",
        true,
    );
    let zero_positions = vec![0.0; output.weights.len()];
    zero_input.target_positions = &zero_positions;
    let changed = solve_projected_long_only_controls(&zero_input).unwrap();
    assert_eq!(changed.iterations, 0);
    assert!(
        changed
            .weights
            .iter()
            .zip(&output.weights)
            .all(|(w, h)| w.to_bits() == h.to_bits())
    );
    assert_ne!(changed.objective.to_bits(), retained.objective.to_bits());

    let complete = acquire(false, false, true, &[]);
    let input = complete.request(None, &c);
    assert_eq!(
        complete.projection.eligible_rows().len(),
        complete.styles.asset_keys().len()
    );
    let styles = complete.styles.complete_exposures().unwrap();
    let scores = &complete.target_positions;
    let old = solve_compact_long_only_controls(
        &CompactLongOnlyControlInput {
            asset_keys: complete.styles.asset_keys(),
            target_positions: &scores,
            previous_weights: None,
            covariance: &complete.covariance,
            neutrality: NeutralityInputs {
                industries: complete.projection.industries(),
                benchmark: complete.projection.benchmark_universe().benchmark(),
                styles: &styles,
            },
            controls: &c,
            max_task_allocation_bytes: CAP,
        },
        None,
    )
    .unwrap();
    let new = solve_projected_long_only_controls(&input).unwrap();
    assert!(
        old.weights
            .iter()
            .zip(&new.weights)
            .all(|(a, b)| (a - b).abs() <= 1e-6)
    );
    assert!((old.objective - new.objective).abs() <= 1e-8);
    reference(&complete, &input, &new, "complete-lower-bound", true);
}

#[test]
fn opt_projected_controls_owner_real() {
    let case = small();
    let c = controls();
    let mut input = case.request(None, &c);
    let mut scores = case.target_positions.clone();
    scores[case.projection.eligible_rows()[0]] = f64::NAN;
    input.target_positions = &scores;
    assert!(
        solve_projected_long_only_controls(&input)
            .unwrap_err()
            .to_string()
            .contains("positions must be finite")
    );
    let previous = case.projection.benchmark_weights();
    input = case.request(Some(previous), &c);
    assert!(
        solve_projected_long_only_controls(&input)
            .unwrap_err()
            .to_string()
            .contains("held dependency support")
    );
    let other = case
        .projection
        .daily_returns_for_assets(case.returns.asset_keys(), 59, 59, CAP)
        .unwrap();
    input = case.request(None, &c);
    input.covariance_source = &other;
    assert!(
        solve_projected_long_only_controls(&input)
            .unwrap_err()
            .to_string()
            .contains("parent, date or ordered axis")
    );
    input = case.request(None, &c);
    input.max_task_allocation_bytes = 1;
    assert!(matches!(
        solve_projected_long_only_controls(&input),
        Err(FeasibilityError::ResourceLimit { .. })
    ));
}

#[test]
fn opt_projected_controls_resource_real() {
    let case = acquire(true, true, false, &[]);
    let c = controls();
    assert!(case.projection.eligible_rows().len() > 2000);
    let input = case.request(None, &c);
    let output = solve_projected_long_only_controls(&input).unwrap();
    let layout = prepare(&input).unwrap();
    assert!(
        layout
            .covariance_rows
            .iter()
            .any(|&i| layout.fixed[i] == Some(0.0) && case.projection.benchmark_weights()[i] > 0.0)
    );
    reference(&case, &input, &output, "top4000-resource", false);
    let under = ProjectedLongOnlyControlInput {
        max_task_allocation_bytes: output.allocation_bytes - 1,
        ..input
    };
    assert!(matches!(
        solve_projected_long_only_controls(&under),
        Err(FeasibilityError::ResourceLimit { .. })
    ));
    let exact = ProjectedLongOnlyControlInput {
        max_task_allocation_bytes: output.allocation_bytes,
        ..under
    };
    assert_eq!(
        solve_projected_long_only_controls(&exact).unwrap().weights,
        output.weights
    );
}
