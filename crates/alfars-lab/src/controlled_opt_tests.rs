//! Genuine-data witnesses; exported scores are validation probes, not model results.
use super::*;
use alfars_core::time::{Date, ResearchCutoff};
use alfars_data::legacy::research::factor_coverage::tests::{REAL_LAKE, configured_fixture};
use std::sync::OnceLock;

#[path = "controlled_opt_continuation_tests.rs"]
mod continuation;

#[path = "controlled_opt_stream_tests.rs"]
mod streamed;

#[path = "controlled_opt_pinned_tests.rs"]
mod pinned;

#[path = "controlled_opt_compact_tests.rs"]
mod compact;

const CAP: usize = 4 * 1024 * 1024 * 1024;

fn write_witness(name: &str, value: &serde_json::Value) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(".artifacts/verification/full-period-opt-consumer/replay");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join(name), serde_json::to_vec(value).unwrap()).unwrap();
}

#[test]
fn controlled_opt_real_inputs() {
    let strict = alfars_data::legacy::research::daily_styles::tests::real_input();
    // This strict June owner has authentic earlier suspension gaps. It must
    // reject L=60; its complete two-return suffix is a separate arithmetic anchor.
    assert!(strict.daily_returns(60, 60, CAP).is_err());
    let returns = strict.daily_returns(2, 2, CAP).unwrap();
    returns.validate_owner().unwrap();
    assert_eq!(returns.parent_fingerprint(), Some(strict.fingerprint()));
    let p = strict.panel();
    let n = p.instruments().len();
    let close = p.field_values(&FieldName::new("close")).unwrap();
    let first = p.dates().len() - 2;
    for t in first..p.dates().len() {
        for i in 0..n {
            let expected = close[t * n + i] / close[(t - 1) * n + i] - 1.0;
            assert!((returns.values()[(t - first) * n + i] - expected).abs() <= 1e-14);
        }
    }
    assert!(returns.suspension_derived().unwrap().iter().all(|v| !v));
    assert!(strict.daily_returns(60, 60, 1).is_err());
    assert!(strict.daily_returns(60, 59, CAP).is_err());
    let suspended = alfars_data::legacy::research::daily_styles::tests::suspension_input();
    let qualified = suspended.daily_returns(2, 2, CAP).unwrap();
    qualified.validate_owner().unwrap();
    assert!(qualified.suspension_derived().unwrap().iter().any(|v| *v));
    assert!(qualified.available_count() >= 2);
    assert!(
        qualified.available_count() < 252,
        "listing history is not fabricated"
    );
    write_witness(
        "return-inputs.json",
        &serde_json::json!({
            "strict_parent":strict.fingerprint(), "strict_returns":returns.fingerprint(),
            "strict_dates":returns.dates().iter().map(|d| d.days()).collect::<Vec<_>>(),
            "strict_values":returns.values(), "strict_assets":returns.asset_keys(),
            "suspended_parent":suspended.fingerprint(), "qualified_returns":qualified.fingerprint(),
            "qualified_values":qualified.values(), "derived":qualified.suspension_derived(),
            "available_count":qualified.available_count(),
        }),
    );
}

struct Pilot {
    dates: Vec<TradingDate>,
    axis: Vec<u64>,
    symbols: Vec<String>,
    close: Vec<f64>,
    execution: Vec<f64>,
    state: Vec<TradableState>,
    risk: Vec<RiskDay>,
    scales: Vec<f64>,
    price_parent: serde_json::Value,
}

fn pilot() -> &'static Pilot {
    static PILOT: OnceLock<Pilot> = OnceLock::new();
    PILOT.get_or_init(|| {
        make_pilot(
            DateRange::new(
                Date::from_civil(2024, 1, 2).unwrap(),
                Date::from_civil(2024, 12, 2).unwrap(),
            )
            .unwrap(),
            DateRange::new(
                Date::from_civil(2024, 8, 30).unwrap(),
                Date::from_civil(2024, 11, 29).unwrap(),
            )
            .unwrap(),
            false,
        )
    })
}

fn make_pilot(origin: DateRange, window: DateRange, benchmark_pins: bool) -> Pilot {
    let _guard = REAL_LAKE.lock().unwrap();
    let (env, universe, _) = configured_fixture();
    let mut env = crate::scheduler::LabDataEnv::new(env);
    let context = ResearchCtx::new(
        ResearchCutoff::at(Timestamp::from_civil_utc(2026, 10, 2, 0, 0, 0, 0).unwrap()),
        0,
    );
    let (as_of, visibility) = crate::scheduler::research_panel_query(context).unwrap();
    let required = [
        ("open", "CNY"),
        ("close", "CNY"),
        ("vwap", "CNY"),
        ("adj_factor", "1"),
    ]
    .into_iter()
    .map(|(a, b)| (a.into(), b.into()))
    .collect();
    let coverage = env
        .env
        .daily_factor_coverage(&universe, &required, origin, CAP as u64)
        .unwrap();
    eprintln!("CR150 pilot genuine market coverage acquired");
    let inputs = env
        .env
        .materialize_daily_factor_inputs(
            &coverage,
            &required,
            origin,
            as_of,
            &visibility,
            CAP as u64,
        )
        .unwrap();
    let dates: Vec<_> = inputs
        .dates()
        .iter()
        .copied()
        .filter(|d| d.date() >= window.start && d.date() <= window.end)
        .collect();
    let first = inputs
        .dates()
        .iter()
        .position(|d| d.date() == window.start)
        .unwrap();
    let instruments: Vec<_> = inputs.participation[first].iter().copied().collect();
    let axis: Vec<_> = instruments.iter().map(|i| i.as_u64()).collect();
    assert!(
        inputs.participation[first..first + dates.len()]
            .iter()
            .all(|row| row.iter().copied().collect::<Vec<_>>() == instruments)
    );
    let adjusted = PanelPriceBasis::BackwardAdjusted {
        anchor: AdjustmentAnchor::FirstValid,
    };
    // This is an interior projection; the old suffix-only route must still reject it.
    if !benchmark_pins {
        assert!(
            inputs
                .research_execution_panel(
                    &env.env,
                    &[FieldName::new("close")],
                    adjusted,
                    window,
                    &instruments,
                    CAP as u64
                )
                .is_err()
        );
    }
    let price_window = inputs
        .research_close_seed_window(window, &instruments)
        .unwrap();
    if !benchmark_pins {
        assert!(
            price_window.start < window.start,
            "real anchor suspension requires prelude"
        );
    }
    let price_first = inputs
        .dates()
        .iter()
        .position(|d| d.date() == price_window.start)
        .unwrap();
    let offset = first - price_first;
    let panel = |field: &str, basis| {
        let p = inputs
            .research_window_panel(
                &env.env,
                &[FieldName::new(field)],
                basis,
                price_window,
                &instruments,
                CAP as u64,
            )
            .unwrap();
        VersionedPanelInput {
            version: StablePanelVersion::from_runtime(
                p.version(),
                p.dates(),
                p.instruments(),
                &env.env.registry,
                "1d",
                None,
                Some("cr150-genuine-test".into()),
            )
            .unwrap(),
            core: p.core().clone(),
        }
    };
    let close = panel("close", adjusted);
    let execution = panel("vwap", adjusted);
    let raw_close = panel("close", PanelPriceBasis::Raw);
    let raw_execution = panel("vwap", PanelPriceBasis::Raw);
    let raw_open = panel("open", PanelPriceBasis::Raw);
    let scale = env
        .env
        .daily_share_scale(&raw_close, &raw_execution, &close, &execution, CAP)
        .unwrap();
    let m = axis.len();
    let scales: Vec<_> = (0..dates.len())
        .flat_map(|t| (0..m).map(move |i| (t, i)))
        .map(|(t, i)| scale.scale(t + offset, i).unwrap_or(f64::NAN))
        .collect();
    let states = env
        .env
        .daily_tradable_state_under_lease(
            &raw_open,
            &inputs.participation[price_first..first + dates.len()]
                .iter()
                .flat_map(|members| {
                    instruments.iter().map(move |id| {
                        if members.contains(id) {
                            ParticipationState::InUniverse
                        } else {
                            ParticipationState::OutsideParticipation
                        }
                    })
                })
                .collect::<Vec<_>>(),
            StateBenchmark::Open,
            CAP as u64,
            inputs.read_lease(),
        )
        .unwrap();
    let state = states
        .cells
        .iter()
        .skip(offset * m)
        .map(|cell| match cell.market.unwrap() {
            MarketTradableState::Normal => TradableState::Normal,
            MarketTradableState::Suspended => TradableState::Suspended,
            MarketTradableState::LimitUp => TradableState::LimitUp,
            MarketTradableState::LimitDown => TradableState::LimitDown,
            other => panic!("unsupported authentic state {other:?}"),
        })
        .collect();
    drop(inputs);
    let support = env
        .env
        .daily_style_suspensions(
            &coverage.source,
            close.core.dates(),
            scale.symbols(),
            as_of,
            CAP,
        )
        .unwrap();
    let parent_close = close.core.channel_values(0).unwrap();
    let parent_missing = close.core.channel_missing(0).unwrap();
    let anchor_hole = (offset * m..(offset + 1) * m).find(|j| parent_missing[*j].is_some());
    if !benchmark_pins {
        assert!(anchor_hole.is_some());
    }
    if let Some(anchor_hole) = anchor_hole {
        let mut broken_chain = support.whole_day.clone();
        broken_chain[anchor_hole] = false;
        assert!(
            effective_prices(&close, &execution, &broken_chain, m, offset).is_err(),
            "an ordinary anchor hole must not acquire a current-price fallback"
        );
    }
    let price_parent = serde_json::json!({
        "dates":close.core.dates().iter().map(|d| d.days()).collect::<Vec<_>>(),
        "slice_start":offset,"close":parent_close,"close_missing":parent_missing,
        "execution":execution.core.channel_values(0).unwrap(),
        "execution_missing":execution.core.channel_missing(0).unwrap(),
        "whole_day":support.whole_day,"suspension_source":support.fingerprint(),
        "close_source":close.version,"execution_source":execution.version,
    });
    let (close, execution) =
        effective_prices(&close, &execution, &support.whole_day, m, offset).unwrap();
    eprintln!(
        "CR150 pilot prices and corporate-action scales verified; preparing {} Risk dates",
        dates.len() - 1
    );
    let risk = if benchmark_pins {
        pinned::prepare_days(&mut env, context, &universe, &dates[1..], &axis)
    } else {
        risk_days(
            &mut env,
            context,
            &universe,
            &dates[1..],
            &axis,
            CAP - 64 * 1024 * 1024,
        )
        .expect("fixed pilot complete Risk inputs")
        .0
    };
    Pilot {
        dates,
        axis,
        symbols: scale.symbols().to_vec(),
        close,
        execution,
        state,
        risk,
        scales,
        price_parent,
    }
}

#[test]
fn controlled_opt_serial_real() {
    controlled_opt_serial_witness();
}

fn controlled_opt_serial_witness() -> &'static serde_json::Value {
    static WITNESS: OnceLock<serde_json::Value> = OnceLock::new();
    WITNESS.get_or_init(|| {
    let p = pilot();
    let m = p.axis.len();
    let n = p.dates.len();
    let cost = FactorCostProfile::AlphaBaseline.resolve();
    let control = controls();
    let mut solved_rows = Vec::new();
    let mut qp_witnesses = Vec::new();
    let mut calls = 0;
    let (result, trace) = alfars_executor::serial_matrix::serial_matrix_controlled(
        &p.close, &p.execution, &p.state, n, m, &cost, &mut |t, previous| {
            calls += 1;
            let risk = &p.risk[t-1];
            let styles = risk.pure.styles().complete_exposures().unwrap();
            // Published momentum is an authentic validation input, not a fitted strategy.
            let raw_scores = (0..m).map(|i| risk.pure.styles().values()[i*7+3].unwrap()).collect::<Vec<_>>();
            let scores = score_positions(&raw_scores).unwrap();
            let solved = solve_long_only_controls(&LongOnlyControlInput {
                asset_keys: &p.axis, target_positions: &scores, previous_weights: (t>1).then_some(previous),
                covariance: &risk.covariance, neutrality: NeutralityInputs {
                    industries: risk.universe.industries(), benchmark: risk.universe.benchmark(), styles: &styles },
                controls: &control, max_task_allocation_bytes: CAP-512*1024*1024,
            }).map_err(|e| {
                write_witness("failed-qp.json", &serde_json::json!({
                    "t":t,"date":p.dates[t].days(),"raw_scores":raw_scores,"target_positions":scores,
                    "previous":(t>1).then_some(previous), "benchmark":risk.universe.benchmark().unit_weights(),
                    "industries":risk.universe.industries().industries(),"styles":risk.pure.styles().values(),
                    "covariance":risk.covariance.covariance.as_slice(),"returns":risk.returns.values(),
                    "error":format!("{e:?}"),"assets":p.axis,
                }));
                alfars_executor::ExecError::Internal(format!("day {t}: {e:?}"))
            })?;
            if [1, 2, n-1].contains(&t) {
                qp_witnesses.push(serde_json::json!({"t":t,"raw_scores":raw_scores,"target_positions":scores,"previous":(t>1).then_some(previous),
                    "weights":solved.weights,"objective":solved.objective,
                    "benchmark":risk.universe.benchmark().unit_weights(),
                    "industries":risk.universe.industries().industries(),
                    "styles":risk.pure.styles().values(), "covariance":risk.covariance.covariance.as_slice(),
                    "returns":risk.returns.values(), "return_dates":risk.returns.dates().iter().map(|d| d.days()).collect::<Vec<_>>() }));
            }
            assert!(solved.max_constraint_violation <= control.solver.tolerance);
            if t>1 { assert!(solved.one_way_turnover.unwrap() <= 0.1+control.solver.tolerance); }
            solved_rows.push(solved.weights.clone());
            Ok(solved.weights)
        }).expect("genuine pilot dynamic replay");
    assert_eq!(calls, n - 1);
    assert!(trace.previous_weights[m..2 * m].iter().all(|v| *v == 0.0));
    assert!(
        trace.previous_weights[2 * m..3 * m]
            .iter()
            .any(|v| *v > 0.0)
    );
    let limit_cells = p
        .state
        .iter()
        .filter(|s| matches!(s, TradableState::LimitUp | TradableState::LimitDown))
        .count();
    assert!(limit_cells > 0, "actual limit-state witness required");
    let corporate_actions = (1..n)
        .flat_map(|t| (0..m).map(move |i| (t, i)))
        .filter(|(t, i)| {
            let (a, b) = (p.scales[(t - 1) * m + i], p.scales[t * m + i]);
            a.is_finite() && b.is_finite() && (a - b).abs() > 1e-10
        })
        .count();
    assert!(corporate_actions > 0, "actual adjustment boundary required");
    let (pure_pnl, pure_cumulative) = pure_style_pnl(&p.risk, &p.close, m);
    static_normal_lower_bound(p, &trace.targets, &cost);
    let witness = serde_json::json!({
            "qualification":"genuine market validation with momentum probe; not LightGBM strategy performance",
            "dates":p.dates.iter().map(|d| d.days()).collect::<Vec<_>>(),"assets":p.axis,
            "close":p.close,"execution":p.execution,"states":p.state,"scales":p.scales,
            "price_parent":p.price_parent,
            "targets":solved_rows,"cost":cost,"trace":trace,"net_pnl":result.pnl,
            "returns":result.ret,"turnover":result.turnover,"qp":qp_witnesses,
            "limit_cells":limit_cells,"corporate_action_cells":corporate_actions,
            "pure_weights":p.risk.iter().map(|r| r.pure.weights()).collect::<Vec<_>>(),
            "pure_pnl":pure_pnl,"pure_cumulative":pure_cumulative,
        });
    write_witness("serial-real.json", &witness);
    eprintln!(
        "CR150 genuine pilot {n} dates/{m} assets: {limit_cells} limit cells, {corporate_actions} adjustment cells"
    );
    witness
    })
}

fn static_normal_lower_bound(
    p: &Pilot,
    targets: &[f64],
    cost: &alfars_executor::serial_matrix::MatrixCostDecl,
) {
    use alfars_executor::serial_matrix::{
        DEFAULT_EPSILON, ExecutionBenchmark, OrderExecutionModel, RebalanceSchedule, SizingPolicy,
        serial_matrix_controlled, serial_matrix_t2,
    };
    let m = p.axis.len();
    let n = p.dates.len();
    // Project authentic all-Normal instruments, preserving each observed state
    // and price. No limit/suspension flag is overwritten for this lower bound.
    let columns: Vec<usize> = (0..m)
        .filter(|i| (0..n).all(|t| matches!(p.state[t * m + i], TradableState::Normal)))
        .collect();
    let k = columns.len();
    assert!(k >= 2);
    let project = |values: &[f64]| -> Vec<f64> {
        (0..n)
            .flat_map(|t| columns.iter().map(move |i| values[t * m + i]))
            .collect()
    };
    let close = project(&p.close);
    let execution = project(&p.execution);
    let mut weights = project(targets);
    for row in weights[k..].chunks_exact_mut(k) {
        let total: f64 = row.iter().sum();
        assert!(total > 0.0);
        row.iter_mut().for_each(|w| *w /= total);
    }
    let states: Vec<_> = (0..n)
        .flat_map(|t| columns.iter().map(move |i| p.state[t * m + i]))
        .collect();
    let mut sizing = close[..k].to_vec();
    sizing.extend_from_slice(&close[..(n - 1) * k]);
    let old = serial_matrix_t2(
        &weights,
        &close,
        Some(&sizing),
        &execution,
        &states,
        n,
        k,
        cost,
        &OrderExecutionModel {
            sizing: SizingPolicy::FixedAtDecision,
            benchmark: ExecutionBenchmark::CanonicalDailyVwap,
        },
        &RebalanceSchedule::Daily,
        1,
        DEFAULT_EPSILON,
        false,
        false,
    )
    .unwrap();
    let (new, _) =
        serial_matrix_controlled(&close, &execution, &states, n, k, cost, &mut |t, _| {
            Ok(weights[t * k..(t + 1) * k].to_vec())
        })
        .unwrap();
    for (a, b) in old
        .pnl
        .iter()
        .zip(&new.pnl)
        .chain(old.ret.iter().zip(&new.ret))
        .chain(old.turnover.iter().zip(&new.turnover))
    {
        assert!((a - b).abs() <= 1e-10 + 1e-10 * a.abs());
    }
    eprintln!(
        "CR150 static/dynamic lower bound: {k} authentic all-Normal instruments across {n} dates"
    );
}

#[test]
fn opt_long_only_controls_numerical_zero_real_data() {
    let p = pilot();
    let root = std::env::var_os("ALFARS_TEST_OPT_WITNESS_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(".artifacts/verification/controlled-opt-replay")
        });
    let read = |name: &str| -> serde_json::Value {
        serde_json::from_slice(
            &std::fs::read(root.join(name)).expect("retained genuine model witness required"),
        )
        .unwrap()
    };
    let values = |value: &serde_json::Value| -> Vec<f64> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    let model = read("model-target-scores.json");
    assert_eq!(model["assets"], serde_json::json!(p.axis));
    assert_eq!(
        model["dates"],
        serde_json::json!(p.dates[..3].iter().map(|d| d.days()).collect::<Vec<_>>())
    );
    let mut qp = read("model-target-day2-qp.json")["qp"][0].clone();
    let raw_result = read("model-target-day2-solver.json");
    assert_eq!(raw_result[0]["status"], "Solved");
    let raw = values(&raw_result[0]["weights"]);
    let risk = &p.risk[1];
    let styles = risk.pure.styles().complete_exposures().unwrap();
    assert_eq!(
        values(&qp["benchmark"]),
        risk.universe.benchmark().unit_weights()
    );
    let retained_styles = values(&qp["styles"]);
    assert_eq!(retained_styles.len(), styles.values().len());
    // Historical nonlinear-size recomputation can differ at rounding scale.
    // Use the declared descriptor tolerance; clamp bits and owner axes stay exact.
    for (&retained, &current) in retained_styles.iter().zip(styles.values()) {
        assert!(retained.is_finite() && current.is_finite());
        assert!((retained - current).abs() <= 1e-10 + 1e-10 * retained.abs());
    }
    assert_eq!(
        values(&qp["covariance"]),
        risk.covariance.covariance.as_slice()
    );
    assert_eq!(values(&qp["returns"]), risk.returns.values());
    assert_eq!(
        qp["industries"],
        serde_json::json!(risk.universe.industries().industries())
    );
    let scores = score_positions(&values(&model["raw_scores"][2])).unwrap();
    // Retained raw weights belong to the old objective; only clamp/feasibility
    // behavior is a lower bound, not their optimality under position tracking.
    assert!(qp["scores"].is_array());
    let previous = values(&qp["previous"]);
    let control = controls();
    let mut request = LongOnlyControlInput {
        asset_keys: &p.axis,
        target_positions: &scores,
        previous_weights: Some(&previous),
        covariance: &risk.covariance,
        neutrality: NeutralityInputs {
            industries: risk.universe.industries(),
            benchmark: risk.universe.benchmark(),
            styles: &styles,
        },
        controls: &control,
        max_task_allocation_bytes: CAP - 512 * 1024 * 1024,
    };
    let actual = alfars_book::test_finalize_controlled_weights(&request, raw.clone()).unwrap();
    assert_eq!(actual.numerical_zero_count, 10);
    let mass: f64 = raw.iter().filter(|w| **w < 0.0).map(|w| -w).sum();
    assert_eq!(actual.numerical_zero_mass, mass);
    for (&before, &after) in raw.iter().zip(&actual.weights) {
        assert_eq!(
            after.to_bits(),
            if before < 0.0 {
                0.0f64.to_bits()
            } else {
                before.to_bits()
            }
        );
    }
    let identity =
        alfars_book::test_finalize_controlled_weights(&request, actual.weights.clone()).unwrap();
    assert_eq!(identity.numerical_zero_count, 0);
    assert_eq!(identity.numerical_zero_mass, 0.0);
    assert!(
        identity
            .weights
            .iter()
            .zip(&actual.weights)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    let mut unchanged = raw.clone();
    assert!(alfars_book::test_numerical_zero(&mut unchanged, mass * 0.5).is_err());
    assert_eq!(unchanged, raw, "mass rejection must happen before mutation");
    let mut corrupted = raw.clone();
    corrupted[0] = f64::NAN;
    assert!(alfars_book::test_finalize_controlled_weights(&request, corrupted).is_err());

    // These are declaration scenarios on unchanged genuine observations and
    // genuine raw weights. Tightening the common style band straddles the
    // observed raw/effective exposure, testing both validation stages.
    let max_style = |weights: &[f64]| {
        (0..7)
            .map(|j| {
                weights
                    .iter()
                    .zip(risk.universe.benchmark().unit_weights())
                    .enumerate()
                    .map(|(i, (w, b))| (w - b) * styles.values()[i * 7 + j])
                    .sum::<f64>()
                    .abs()
            })
            .fold(0.0f64, f64::max)
    };
    let (raw_exposure, effective_exposure) = (max_style(&raw), max_style(&actual.weights));
    assert!(effective_exposure > raw_exposure);
    let mut tight = control.clone();
    tight.style_active_bound = (raw_exposure + effective_exposure) * 0.5 - control.solver.tolerance;
    request.controls = &tight;
    assert!(
        matches!(alfars_book::test_finalize_controlled_weights(&request, raw.clone()),
        Err(alfars_book::FeasibilityError::InfeasibleSet {reason}) if reason.contains("effective independently"))
    );
    let mut zero_band = control.clone();
    zero_band.style_active_bound = 0.0;
    request.controls = &zero_band;
    assert!(
        matches!(alfars_book::test_finalize_controlled_weights(&request, raw.clone()),
        Err(alfars_book::FeasibilityError::InfeasibleSet {reason}) if reason.contains("raw independently"))
    );
    request.controls = &control;
    let fresh = solve_long_only_controls(&request).unwrap();
    assert!(fresh.weights.iter().all(|w| *w >= 0.0));
    // A different optimum need not contain negative numerical zeros.
    qp.as_object_mut().unwrap().remove("scores");
    qp["target_positions"] = serde_json::json!(scores);
    qp["objective_kind"] = serde_json::json!("position-tracking");
    qp["weights"] = serde_json::json!(fresh.weights);
    qp["objective"] = serde_json::json!(fresh.objective);
    write_witness(
        "numerical-zero-real.json",
        &serde_json::json!({
            "raw_weight_qualification":"historical score-objective clamp witness; not the new optimum",
            "assets":p.axis, "raw_weights":raw, "effective_weights":actual.weights,
            "numerical_zero_count":actual.numerical_zero_count, "numerical_zero_mass":actual.numerical_zero_mass,
            "fresh_numerical_zero_count":fresh.numerical_zero_count, "fresh_numerical_zero_mass":fresh.numerical_zero_mass,
            "raw_style_exposure":raw_exposure, "effective_style_exposure":effective_exposure, "qp":[qp],
        }),
    );
}
