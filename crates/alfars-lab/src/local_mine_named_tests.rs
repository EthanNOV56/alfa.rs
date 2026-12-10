//! CR-193 focused genuine-data anchors. These exercise the numerical seam,
//! not durable capture admission, provider transport, or full-study resources.

use std::collections::{BTreeMap, BTreeSet};

use crate::scheduler;
use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, ResearchCtx, ResearchCutoff, Timestamp};
use alfars_data::legacy::research::factor_coverage::{DailyFactorCoverage, tests::REAL_LAKE};
use alfars_data::{AssembledDataEnv, FieldName, Panel, PanelPriceBasis};
use alfars_expr::eval::{EvalEngine, ExprInput, Participation, PreparedEvalRequest};
use alfars_expr::{CheckedExpr, OperatorRegistry, parse_checked_expression};
use alfars_mine::{CheckedFitnessEvaluator, MinePhase, MineRunRequest, MineRunSourceDecl};

use super::super::records::{NamedMineFirstRowPolicy, NamedMinePhaseV1};

const CAP: u64 = 4 * 1024 * 1024 * 1024;
const CACHE_CAP: u64 = 8 * 1024 * 1024;
// The same explicit research cutoff as the reviewed study declaration.
const CUTOFF: u64 = 1_792_368_000_000_000;

fn research_context() -> ResearchCtx {
    ResearchCtx::new(ResearchCutoff::Instant(Timestamp::from_micros(CUTOFF)), 1)
}

fn window(first: u8, last: u8) -> DateRange {
    DateRange::new(
        Date::from_civil(2012, 8, first).unwrap(),
        Date::from_civil(2012, 8, last).unwrap(),
    )
    .unwrap()
}

fn required_fields() -> BTreeMap<String, String> {
    BTreeMap::from([
        ("close".into(), "CNY".into()),
        ("prev_close".into(), "CNY".into()),
    ])
}

fn coverage_fixture(windows: &[DateRange]) -> (AssembledDataEnv, Vec<DailyFactorCoverage>) {
    let (env, mut universe, _) =
        alfars_data::legacy::research::factor_coverage::tests::configured_fixture();
    let lake = env.universe_lake().unwrap();
    universe.name = "named-mine-anniversary-real".into();
    universe.base = "free_cap_top(4000)".into();
    universe.base_alias = universe.base.clone();
    universe.ingredients = lake.ingredient_fingerprints(&universe.base).unwrap();
    universe.excludes = vec!["listed_lt:2y".into()];
    let (as_of, _) = scheduler::research_panel_query(research_context()).unwrap();
    let coverage = windows
        .iter()
        .map(|window| {
            println!("NAMED_PHASE_STAGE coverage window={window:?} as_of={as_of:?}");
            env.daily_factor_coverage_as_of(&universe, &required_fields(), *window, CAP, as_of)
                .unwrap()
        })
        .collect();
    (env, coverage)
}

fn request(
    train: DateRange,
    validation: DateRange,
    coverage: &[DailyFactorCoverage],
) -> MineRunRequest {
    let request = MineRunRequest {
        objective: "rank_ic".into(),
        universe: coverage
            .iter()
            .flat_map(|coverage| &coverage.symbols)
            .map(|symbol| alfars_data::storage::sources::stable_instrument_id(symbol).as_u64())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect(),
        operators: vec!["cs_rank".into()],
        fields: vec!["close".into(), "prev_close".into()],
        train,
        validation,
        test: None,
        budget: 6,
        max_task_allocation_bytes: CAP,
        source: MineRunSourceDecl::Gp,
    };
    request.validate().unwrap();
    request
}

/// Direct, small genuine fixture assembly intentionally does not authorize the
/// durable workflow's separately required codec/allocation admission.
fn capture(
    env: &mut AssembledDataEnv,
    request: &MineRunRequest,
    phase: MinePhase,
    coverage: &DailyFactorCoverage,
) -> (NamedMinePhaseV1, Panel) {
    let window = match phase {
        MinePhase::Train => request.train,
        MinePhase::Validation => request.validation,
    };
    let research = research_context();
    let (as_of, visibility) = scheduler::research_panel_query(research).unwrap();
    assert_eq!(as_of.micros(), CUTOFF - 1);
    println!("NAMED_PHASE_STAGE materialize phase={phase:?} window={window:?}");
    let dates = env
        .bound_calendar()
        .unwrap()
        .semantics()
        .trading_days_in(window);
    assert_eq!(
        dates.iter().map(|date| date.date()).collect::<Vec<_>>(),
        coverage.days.iter().map(|day| day.date).collect::<Vec<_>>()
    );
    let lake = env
        .universe_lake()
        .unwrap()
        .with_listing_cutoff(as_of, 512 * 1024 * 1024)
        .unwrap();
    let expected = coverage
        .days
        .iter()
        .map(|day| {
            (
                day.date,
                lake.members(
                    &coverage.universe.base,
                    &coverage.universe.excludes,
                    day.date,
                )
                .unwrap()
                .into_iter()
                .collect::<BTreeSet<_>>(),
            )
        })
        .collect::<Vec<_>>();
    let expected_fingerprint =
        alfars_data::legacy::research::universe::UniverseLake::participation_fingerprint(
            &coverage.universe.base,
            &coverage.universe.excludes,
            &expected,
        );
    drop(lake);
    let inputs = env
        .materialize_daily_factor_inputs(
            coverage,
            &required_fields(),
            window,
            as_of,
            &visibility,
            CAP,
        )
        .unwrap();
    assert_eq!(inputs.dates(), dates);
    assert_eq!(inputs.mask_fingerprint, expected_fingerprint);
    for ((_, symbols), members) in expected.iter().zip(&inputs.participation) {
        assert_eq!(
            *members,
            symbols
                .iter()
                .map(|symbol| alfars_data::storage::sources::stable_instrument_id(symbol))
                .collect::<BTreeSet<_>>()
        );
    }
    let fields = [FieldName::new("close"), FieldName::new("prev_close")];
    println!("NAMED_PHASE_STAGE panels phase={phase:?}");
    let panel = inputs
        .panel_bound(&env.registry, &fields, PanelPriceBasis::Raw, true, CAP)
        .unwrap();
    let label = inputs
        .panel_bound(&env.registry, &fields, PanelPriceBasis::Raw, true, CAP)
        .unwrap();
    let mask = Participation {
        members: inputs.participation.clone(),
        min_count: 0,
        fingerprint: inputs.mask_fingerprint.clone(),
    };
    let input = scheduler::assemble_named_mine_phase_panels(
        request,
        phase,
        &request.deterministic_fingerprint().unwrap(),
        &env.registry,
        research,
        panel.clone(),
        label,
        &mask,
    )
    .unwrap();
    assert_eq!(input.cutoff_micros, CUTOFF);
    assert_eq!(input.candidate_input_version.as_of_micros, CUTOFF - 1);
    assert_eq!(input.label_input_version.as_of_micros, CUTOFF - 1);
    input.assert_legacy_fingerprint_parity_for_test().unwrap();
    let (panel_hash, evidence_hash) = input.label_evidence.legacy_fingerprints_for_test().unwrap();
    assert_eq!(input.label_evidence.panel.payload_fingerprint, panel_hash);
    assert_eq!(
        input.label_evidence.deterministic_fingerprint,
        evidence_hash
    );
    println!("NAMED_PHASE_STAGE assembled phase={phase:?}");
    // Assembly must not replace present pre-entry observations with a mask.
    assert_eq!(input.candidate_panel, panel.core().to_wire());
    let phase = NamedMinePhaseV1 {
        format_version: 1,
        calculation_window: window,
        projection_window: window,
        score_window: window,
        first_row_policy: NamedMineFirstRowPolicy::ProjectionThenOneSessionLag,
        coverage: coverage.clone(),
        input,
        participation: mask.members,
        mask_fingerprint: mask.fingerprint,
        deterministic_fingerprint: String::new(),
    }
    .seal()
    .unwrap();
    drop(inputs);
    phase.validate(request, phase.input.phase).unwrap();
    (phase, panel)
}

fn phase_axis(phase: &NamedMinePhaseV1) -> BTreeSet<InstrumentId> {
    phase
        .input
        .candidate_panel
        .instruments
        .iter()
        .copied()
        .collect()
}

#[test]
fn named_mine_daily_participation_real() {
    let _guard = REAL_LAKE.lock().unwrap();
    let train_window = window(23, 24);
    let validation_window = window(27, 28);
    let (mut env, coverage) = coverage_fixture(&[train_window, validation_window]);
    let request = request(train_window, validation_window, &coverage);
    let (train, _) = capture(&mut env, &request, MinePhase::Train, &coverage[0]);
    let (validation, _) = capture(&mut env, &request, MinePhase::Validation, &coverage[1]);
    let entrant = alfars_data::storage::sources::stable_instrument_id("300114.SZ");
    // Genuine bak_basic listing date 2010-08-27: the civil two-year anniversary
    // is 2012-08-27. The source Data anchor is ranked_listing_consumers_real.
    assert!(!phase_axis(&train).contains(&entrant));
    assert!(phase_axis(&validation).contains(&entrant));
    assert!(
        validation
            .participation
            .iter()
            .all(|row| row.contains(&entrant))
    );
    assert_ne!(phase_axis(&train), phase_axis(&validation));
    assert_eq!(
        phase_axis(&train)
            .union(&phase_axis(&validation))
            .map(|id| id.as_u64())
            .collect::<Vec<_>>(),
        request.universe
    );
    assert_ne!(train.mask_fingerprint, validation.mask_fingerprint);
    assert_ne!(
        train.deterministic_fingerprint,
        validation.deterministic_fingerprint
    );
    assert_eq!(train.input.candidate_panel.dates.len(), 2);
    assert_eq!(validation.input.candidate_panel.dates.len(), 2);
    // A newly sealed authentic owner with crossed participation is still invalid.
    let mut crossed = validation.clone();
    crossed.participation[0].remove(&entrant);
    let crossed = crossed.seal().unwrap();
    assert!(crossed.validate(&request, MinePhase::Validation).is_err());
    let expression = parse_checked_expression("1d:close", &OperatorRegistry::platform()).unwrap();
    for phase in [&train, &validation] {
        let evaluator = super::named_mine_phase_evaluator(phase, &env.registry, 0).unwrap();
        let values = evaluator.lagged_panel_values(&expression).unwrap().unwrap();
        let width = phase.input.candidate_panel.instruments.len();
        assert!(values[..width].iter().all(Option::is_none));
        assert!(values[width..].iter().any(Option::is_some));
    }
    println!(
        "NAMED_PHASE_AXES train={} validation={} request_union={} train_owner={} validation_owner={}",
        train.input.candidate_panel.instruments.len(),
        validation.input.candidate_panel.instruments.len(),
        request.universe.len(),
        train.deterministic_fingerprint,
        validation.deterministic_fingerprint
    );
}

fn checked_request(
    panel: &Panel,
    phase: &NamedMinePhaseV1,
    expression: &CheckedExpr,
    operators: &OperatorRegistry,
) -> PreparedEvalRequest {
    PreparedEvalRequest::new(
        FactorId::unassigned(),
        expression.clone(),
        vec![ExprInput::panel(panel.clone())],
        "CN".into(),
        None,
        Some(Participation {
            members: phase.participation.clone(),
            min_count: 0,
            fingerprint: phase.mask_fingerprint.clone(),
        }),
        operators,
    )
    .unwrap()
}

fn bits(values: &[Option<f64>]) -> Vec<Option<u64>> {
    values.iter().map(|value| value.map(f64::to_bits)).collect()
}

#[test]
fn named_mine_masked_evaluator_cache_real() {
    let _guard = REAL_LAKE.lock().unwrap();
    let (mut env, coverage) = coverage_fixture(&[window(23, 28)]);
    // This isolated four-session numerical fixture captures only its declared
    // training phase; no validation/OOS data is acquired by this test.
    let request = request(window(23, 28), window(29, 30), &coverage);
    let (phase, panel) = capture(&mut env, &request, MinePhase::Train, &coverage[0]);
    let entrant = alfars_data::storage::sources::stable_instrument_id("300114.SZ");
    let column = panel.instruments().binary_search(&entrant).unwrap();
    let width = panel.instruments().len();
    let close = panel.field_values(&FieldName::new("close")).unwrap();
    let missing = panel.field_missing(&FieldName::new("close")).unwrap();
    assert_eq!(panel.dates().len(), 4);
    for row in 0..2 {
        assert!(close[row * width + column].is_finite());
        assert!(missing[row * width + column].is_none());
        assert!(!phase.participation[row].contains(&entrant));
    }
    for row in 2..4 {
        assert!(phase.participation[row].contains(&entrant));
    }
    let operators = OperatorRegistry::platform();
    let engine = EvalEngine::new(&operators);
    let terminal = parse_checked_expression("1d:close", &operators).unwrap();
    let direct = engine
        .evaluate_batch(&checked_request(&panel, &phase, &terminal, &operators))
        .unwrap();
    assert_eq!(direct.missing()[column], Some(MissingReason::NotInUniverse));
    assert_eq!(
        direct.values()[2 * width + column].to_bits(),
        close[2 * width + column].to_bits()
    );
    let uncached = super::named_mine_phase_evaluator(&phase, &env.registry, 0).unwrap();
    let cached = super::named_mine_phase_evaluator(&phase, &env.registry, CACHE_CAP).unwrap();
    let terminal_lagged = uncached.lagged_panel_values(&terminal).unwrap().unwrap();
    assert!(terminal_lagged[..width].iter().all(Option::is_none));
    assert!(terminal_lagged[2 * width + column].is_none());
    assert_eq!(
        terminal_lagged[3 * width + column].unwrap().to_bits(),
        close[2 * width + column].to_bits()
    );

    let ranked = parse_checked_expression("cs_rank(1d:close)", &operators).unwrap();
    let ranked_value = engine
        .evaluate_batch(&checked_request(&panel, &phase, &ranked, &operators))
        .unwrap_or_else(|error| {
            panic!("genuine masked cross-section is unavailable; retain original source reasons and DEBT-100, do not count this as parity: {error:?}")
        });
    assert_eq!(
        ranked_value.missing()[column],
        Some(MissingReason::NotInUniverse)
    );
    // This arithmetic witness is an internal regression check over genuine
    // Data membership/observations, not an independent financial oracle.
    let mut observed_membership_effect = false;
    for row in 0..panel.dates().len() {
        let present = panel
            .instruments()
            .iter()
            .enumerate()
            .filter_map(|(col, id)| {
                let value = close[row * width + col];
                (phase.participation[row].contains(id) && value.is_finite()).then_some((col, value))
            })
            .collect::<Vec<_>>();
        assert!(present.len() > 1);
        for &(col, value) in &present {
            let less = present.iter().filter(|(_, other)| *other < value).count() as f64;
            let equal = present.iter().filter(|(_, other)| *other == value).count() as f64;
            let expected = (less + (equal + 1.0) / 2.0 - 1.0) / (present.len() as f64 - 1.0);
            assert_eq!(
                ranked_value.values()[row * width + col].to_bits(),
                expected.to_bits()
            );
            let raw = &close[row * width..(row + 1) * width];
            let raw_count = raw.iter().filter(|value| value.is_finite()).count();
            let raw_less = raw
                .iter()
                .filter(|other| other.is_finite() && **other < value)
                .count() as f64;
            let raw_equal = raw
                .iter()
                .filter(|other| other.is_finite() && **other == value)
                .count() as f64;
            let without_mask =
                (raw_less + (raw_equal + 1.0) / 2.0 - 1.0) / (raw_count as f64 - 1.0);
            observed_membership_effect |= expected.to_bits() != without_mask.to_bits();
        }
    }
    assert!(
        observed_membership_effect,
        "present ineligible real observations must affect an unmasked rank"
    );
    for expression in [&terminal, &ranked] {
        let expected = uncached.lagged_panel_values(expression).unwrap().unwrap();
        let first = cached.lagged_panel_values(expression).unwrap().unwrap();
        let replay = cached.lagged_panel_values(expression).unwrap().unwrap();
        assert_eq!(bits(&first), bits(&expected));
        assert_eq!(bits(&replay), bits(&expected));
        let (uncached_score, uncached_dates) = uncached.fitness_evidence(expression).unwrap();
        let (cached_score, cached_dates) = cached.fitness_evidence(expression).unwrap();
        assert!(uncached_score.is_finite());
        assert_eq!(cached_score.to_bits(), uncached_score.to_bits());
        assert_eq!(cached_dates, uncached_dates);
        assert!(cached_dates > 0);
    }
    assert_eq!(
        cached
            .numeric_similarity(&terminal, &ranked)
            .unwrap()
            .map(f64::to_bits),
        uncached
            .numeric_similarity(&terminal, &ranked)
            .unwrap()
            .map(f64::to_bits)
    );
    let cold = uncached.cache_stats();
    let warm = cached.cache_stats();
    assert_eq!(cold.entries, 0);
    assert_eq!(cold.allocated_bytes, 0);
    assert_eq!(warm.entries, 2);
    assert_eq!(warm.evaluated_panels, 2);
    assert!(warm.cache_hits > 0);
    assert!(warm.allocated_bytes <= CACHE_CAP);
    assert!(warm.evaluated_panels < cold.evaluated_panels);
    println!(
        "NAMED_MASK_CACHE phase={} uncached={cold:?} cached={warm:?} complete_cs_rank_parity=true",
        phase.deterministic_fingerprint
    );
}
