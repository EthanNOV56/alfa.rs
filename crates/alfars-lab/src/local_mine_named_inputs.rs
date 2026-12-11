//! Data-owned phase capture for the explicitly invoked named research harness.

use std::collections::{BTreeMap, BTreeSet};

use crate::{AlfarsLab, FactorResearchProfile, LabError, scheduler};
use alfars_core::time::DateRange;
use alfars_data::legacy::research::factor_coverage::DailyFactorCoverage;
use alfars_data::{DatasetRegistry, FieldName, PanelPriceBasis};
use alfars_expr::eval::Participation;
use alfars_mine::{MinePhase, MineRunRequest, PanelFitnessEvaluator};

use super::records::{NamedMineFirstRowPolicy, NamedMineLimitsV1, NamedMinePhaseV1};

fn invalid(detail: impl Into<String>) -> LabError {
    LabError::Internal(format!("named Mine inputs: {}", detail.into()))
}

fn resource(detail: impl Into<String>) -> LabError {
    LabError::ResourceLimit {
        detail: format!("named Mine inputs: {}", detail.into()),
    }
}

fn phase_window(request: &MineRunRequest, phase: MinePhase) -> DateRange {
    match phase {
        MinePhase::Train => request.train,
        MinePhase::Validation => request.validation,
    }
}

/// Resolve complete phase axes before constructing the request identity.
/// The request union is metadata only; each numerical phase keeps its own axis.
pub(super) fn inspect_named_phases(
    lab: &mut AlfarsLab,
    profile: &FactorResearchProfile,
    request: &MineRunRequest,
    required_fields: &BTreeMap<String, String>,
    limits: &NamedMineLimitsV1,
) -> Result<(MineRunRequest, DailyFactorCoverage, DailyFactorCoverage), LabError> {
    lab.ensure_open()?;
    profile.validate()?;
    if request.test.is_some()
        || request.train.end >= request.validation.start
        || request.validation.end >= profile.final_holdout.start
        || request.train.start < profile.window.start
        || request.validation.end > profile.window.end
        || !profile.folds.iter().any(|fold| {
            fold.train.start.date() == request.train.start
                && fold.train.end.date() == request.train.end
                && fold.validation.start.date() == request.validation.start
                && fold.validation.end.date() == request.validation.end
        })
        || limits.max_task_allocation_bytes == 0
        || request.max_task_allocation_bytes != limits.max_task_allocation_bytes
    {
        return Err(invalid("phase windows or declared task cap differ"));
    }
    request
        .validate_operators()
        .map_err(|reason| LabError::DependencyFailed {
            task: "MineRun".into(),
            reason,
        })?;
    let research = lab
        .research_ctx()
        .ok_or_else(|| invalid("explicit cutoff required"))?;
    let (as_of, _) = scheduler::research_panel_query(research)?;
    let universe = lab
        .load_universes()?
        .get(&profile.universe)
        .cloned()
        .ok_or_else(|| invalid("named universe is not registered"))?;
    let env = &lab
        .data_env
        .as_ref()
        .ok_or_else(|| invalid("Data environment missing"))?
        .env;
    let inspect = |window| {
        env.daily_factor_coverage_as_of(
            &universe,
            required_fields,
            window,
            limits.max_task_allocation_bytes,
            as_of,
        )
        .map_err(|error| scheduler::data_resource_error("named phase coverage", error))
    };
    let train = inspect(request.train)?;
    let validation = inspect(request.validation)?;
    if train.source != validation.source
        || train.dataset != validation.dataset
        || train.universe != validation.universe
        || train.calendar_fingerprint != validation.calendar_fingerprint
        || train.listing_source != validation.listing_source
        || train.observation_versions != validation.observation_versions
    {
        return Err(invalid("source changed between phase inspections"));
    }
    let ids = train
        .symbols
        .iter()
        .chain(&validation.symbols)
        .map(|symbol| alfars_data::storage::sources::stable_instrument_id(symbol).as_u64())
        .collect::<BTreeSet<_>>();
    let symbols = train
        .symbols
        .iter()
        .chain(&validation.symbols)
        .collect::<BTreeSet<_>>();
    if ids.len() != symbols.len() {
        return Err(invalid("phase symbol identity collision"));
    }
    let mut resolved = request.clone();
    resolved.universe = ids.into_iter().collect();
    resolved.validate().map_err(invalid)?;
    Ok((resolved, train, validation))
}

/// Capture one phase so the caller can persist and release it before the next.
pub(super) fn capture_named_phase(
    lab: &mut AlfarsLab,
    request: &MineRunRequest,
    phase: MinePhase,
    coverage: &DailyFactorCoverage,
    limits: &NamedMineLimitsV1,
) -> Result<NamedMinePhaseV1, LabError> {
    lab.ensure_open()?;
    let research = lab
        .research_ctx()
        .ok_or_else(|| invalid("research cutoff missing"))?;
    let window = phase_window(request, phase);
    let (as_of, visibility) = scheduler::research_panel_query(research)?;
    let required = coverage
        .fields
        .iter()
        .map(|(name, field)| (name.clone(), field.unit.clone()))
        .collect::<BTreeMap<_, _>>();
    for field in request
        .fields
        .iter()
        .map(String::as_str)
        .chain(["close", "prev_close"])
    {
        if !required.contains_key(field) {
            return Err(invalid(
                "coverage lacks a required candidate or label field",
            ));
        }
    }
    let env = lab
        .data_env
        .as_mut()
        .ok_or_else(|| invalid("Data environment missing"))?;
    let expected_dates = env
        .env
        .bound_calendar()
        .map_err(|error| scheduler::data_resource_error("named calendar", error))?
        .semantics()
        .trading_days_in(window);
    if expected_dates
        .iter()
        .map(|day| day.date())
        .collect::<Vec<_>>()
        != coverage.days.iter().map(|day| day.date).collect::<Vec<_>>()
        || coverage
            .listing_source
            .as_ref()
            .is_some_and(|source| source.as_of != as_of)
    {
        return Err(invalid("coverage calendar or cutoff differs from phase"));
    }
    // The caller's codec admission covers phase/wire/validation overlap. Data's
    // independent retained and panel grants remain mandatory below.
    super::codec::admit_phase_capture(request, coverage, limits)?;
    let inputs = env
        .env
        .materialize_daily_factor_inputs(
            coverage,
            &required,
            window,
            as_of,
            &visibility,
            limits.max_task_allocation_bytes,
        )
        .map_err(|error| scheduler::data_resource_error("named phase materialization", error))?;
    let remaining = limits
        .max_task_allocation_bytes
        .checked_sub(inputs.retained_allocation_bytes)
        .ok_or_else(|| resource("retained inputs exhaust task cap"))?;
    let candidate_fields = request
        .fields
        .iter()
        .map(FieldName::new)
        .collect::<Vec<_>>();
    let candidate_grant =
        alfars_data::legacy::research::factor_inputs::daily_factor_panel_allocation(
            inputs.dates().len(),
            inputs.instruments().len(),
            candidate_fields.len(),
            candidate_fields.len(),
            PanelPriceBasis::Raw,
            remaining,
        )
        .map_err(|error| scheduler::data_resource_error("named candidate grant", error))?;
    let label_grant = remaining
        .checked_sub(candidate_grant)
        .ok_or_else(|| resource("candidate panel exhausts phase grant"))?;
    let candidate = inputs
        .panel_bound(
            &env.env.registry,
            &candidate_fields,
            PanelPriceBasis::Raw,
            true,
            candidate_grant,
        )
        .map_err(|error| scheduler::data_resource_error("named candidate panel", error))?;
    let label = inputs
        .panel_bound(
            &env.env.registry,
            &[FieldName::new("close"), FieldName::new("prev_close")],
            PanelPriceBasis::Raw,
            true,
            label_grant,
        )
        .map_err(|error| scheduler::data_resource_error("named label panel", error))?;
    let participation = Participation {
        members: inputs.participation.clone(),
        min_count: 0,
        fingerprint: inputs.mask_fingerprint.clone(),
    };
    let input = scheduler::assemble_named_mine_phase_panels(
        request,
        phase,
        &request.deterministic_fingerprint().map_err(invalid)?,
        &env.env.registry,
        research,
        candidate,
        label,
        &participation,
    )?;
    let result = NamedMinePhaseV1 {
        format_version: 1,
        calculation_window: window,
        projection_window: window,
        score_window: window,
        first_row_policy: NamedMineFirstRowPolicy::ProjectionThenOneSessionLag,
        coverage: coverage.clone(),
        input,
        participation: participation.members,
        mask_fingerprint: participation.fingerprint,
        deterministic_fingerprint: String::new(),
    }
    .seal()?;
    drop(inputs);
    result.validate(request, phase)?;
    Ok(result)
}

pub(super) fn validate_named_phase_mask(phase: &NamedMinePhaseV1) -> Result<(), LabError> {
    let symbols = phase
        .coverage
        .symbols
        .iter()
        .map(|symbol| {
            (
                alfars_data::storage::sources::stable_instrument_id(symbol),
                symbol.as_str(),
            )
        })
        .collect::<Vec<_>>();
    let mut excludes = phase.coverage.universe.excludes.clone();
    excludes.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    excludes.dedup();
    let actual =
        alfars_data::legacy::research::universe::UniverseLake::participation_fingerprint_rows(
            &phase.coverage.universe.base,
            &excludes,
            phase
                .input
                .candidate_panel
                .dates
                .iter()
                .zip(&phase.participation)
                .map(|(day, members)| {
                    (
                        day.date(),
                        symbols
                            .iter()
                            .filter(move |(id, _)| members.contains(id))
                            .map(|(_, symbol)| *symbol),
                    )
                }),
        );
    if actual != phase.mask_fingerprint {
        return Err(invalid("Data participation fingerprint differs"));
    }
    Ok(())
}

pub(super) fn named_mine_phase_evaluator(
    phase: &NamedMinePhaseV1,
    registry: &DatasetRegistry,
    max_cache_bytes: u64,
) -> Result<PanelFitnessEvaluator, LabError> {
    phase.verify_fingerprint()?;
    validate_named_phase_mask(phase)?;
    scheduler::named_mine_phase_evaluator_bound(
        &phase.input,
        registry,
        Participation {
            members: phase.participation.clone(),
            min_count: 0,
            fingerprint: phase.mask_fingerprint.clone(),
        },
        max_cache_bytes,
    )
}

#[cfg(test)]
#[path = "local_mine_named_tests.rs"]
mod tests;
