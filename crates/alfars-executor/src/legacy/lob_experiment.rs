//! Quarantined CN L2 assumption-labelled order-book audit & matching harness (ADR-015 Stage 1a).

pub mod corpus;
pub mod engine;
mod native;

use corpus::CorpusCase;
use native::{PrefixAudit, Variant, error, limits_valid, reconstruct, validate_case};

pub use native::{
    AddLocation, COMMAND_SELECTION, CalibrationStatus, CaseReport, CounterMetadataExample,
    DerivedPrice, ExperimentError, ExperimentLimits, FindingExample, FindingSummary,
    FixedOffsetDiagnostics, LogicalPrefix, MatchingFill, MatchingReport, MissingAddCoverage,
    MissingAddExample, MissingAddGroup, OffsetInterval, PROFILE_ID, PrefixCertificate,
    PrefixDiagnostics, ReconstructionAvailability, ReconstructionReport, SnapshotDifference,
    SourceEndpoint, TargetCommand, TargetDisposition, TargetOutcome, TimingDiagnostics,
    diagnostic_commands,
};

type Result<T> = std::result::Result<T, ExperimentError>;

pub fn run_case(case: &CorpusCase) -> Result<CaseReport> {
    run_case_with_limits(case, ExperimentLimits::default())
}

fn run_case_with_limits(case: &CorpusCase, limits: ExperimentLimits) -> Result<CaseReport> {
    limits_valid(limits)?;
    validate_case(case)?;
    let mut audit = PrefixAudit::new(case, limits)?;
    let mut variants =
        vec![reconstruct(case, Variant::Default, limits, 0, Some(&mut audit))?.report];
    for variant in [
        Variant::OrdersFirst,
        Variant::TradesFirst,
        Variant::CancelRemaining,
    ] {
        variants.push(reconstruct(case, variant, limits, 0, None)?.report);
    }
    if let Some(offset) = audit.report.fixed_offset.selected_offset_ms {
        let replay = reconstruct(case, Variant::Default, limits, offset, None)?;
        let fixed = &mut audit.report.fixed_offset;
        fixed.eligible_quotes = replay.report.eligible_quotes;
        fixed.invalid_depth_quotes = replay.report.invalid_quotes;
        fixed.compared_quotes = replay.report.compared_quotes;
        fixed.exact_depth_quotes = replay.report.exact_quotes;
        fixed.exact_counter_quotes = replay.exact_counter_quotes;
        fixed.exact_joint_quotes = replay.exact_joint_quotes;
        fixed.consistent =
            fixed.compared_quotes > 0 && fixed.exact_joint_quotes == fixed.compared_quotes;
        fixed.first_differences = replay.report.first_differences;
    }
    let timing = audit.finish(case)?;
    let commands = diagnostic_commands(case, limits.command_budget)?;
    let mut matching = run_matching(case, &commands, limits)?;
    matching.command_basis = "diagnostic absolute targets derived from genuine source orders; no cash account, fees, T+1 or returns";
    Ok(CaseReport {
        profile_id: PROFILE_ID,
        selection: case.selection.clone(),
        availability: variants[0].availability,
        invariants_ok: variants.iter().all(|r| r.invariants_ok) && matching.invariants_ok,
        reconstruction_consistent: variants[0].reconstruction_consistent,
        variants,
        timing,
        matching,
    })
}

fn run_matching(
    case: &CorpusCase,
    commands: &[TargetCommand],
    limits: ExperimentLimits,
) -> Result<MatchingReport> {
    limits_valid(limits)?;
    validate_case(case)?;
    if commands.len() > limits.command_budget {
        return Err(error("command input exceeds explicit budget"));
    }
    let max_source_rows = [
        case.quotes.len(),
        case.orders.as_ref().map_or(0, Vec::len),
        case.trades.len(),
        case.queues.as_ref().map_or(0, Vec::len),
    ]
    .into_iter()
    .try_fold(0usize, |sum, rows| {
        sum.checked_add(rows)
            .ok_or_else(|| error("source row bound overflow"))
    })?;
    let max_fills = case
        .quotes
        .len()
        .checked_add(commands.len())
        .and_then(|bound| bound.checked_mul(20))
        .ok_or_else(|| error("matching fill bound overflow"))?;
    let mut engine = engine::SnapshotMatchEngine::try_new_diagnostic(
        case,
        engine::EngineLimits {
            max_source_rows,
            command_budget: limits.command_budget,
            examples_per_category: limits.examples_per_category,
            max_fills,
        },
    )?;
    for command in commands {
        engine.try_submit(command.clone())?;
    }
    engine.try_finish()
}
