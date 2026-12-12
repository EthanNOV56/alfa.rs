//! CR-124 bounded genuine library preparation and expanding native research fits.
use std::collections::BTreeMap;
use std::sync::Arc;

use super::super::catalog::StratCatalogSelection;
use super::super::feature_columns::FeatureColumns;
use super::super::library::StratLibrarySelection;
use super::super::research_termination_source;
use super::parallel::{FeatureJob, feature_batch, feature_stream};
use super::{
    FittedScores, PREDICTION_ROWS, StratLgbmResearch, StratResearchWindow,
    check_label_version_lineage, declaration, factor_label_to_core_evidence,
    validate_research_selection,
};
use crate::dataspec::factor_record::{FactorPanelLineage, OnboardingPanelProvider};
use crate::error::LabError;
use crate::legacy::factor_warehouse::{
    self, FactorCandidateSpec, LegacyLabWarehouseExt, LegacyOnboardingPanelProvider,
    LegacyWarehouseState,
};
use crate::legacy::task_graph::lab_methods::{LegacyLabTaskGraphExt, LegacyTaskGraphState};
use crate::legacy::task_graph::records::{
    FactorValueRecord, StableCalendarLineage, stage_cache, to_legacy_stable_panel_version,
};
use crate::legacy::task_graph::{research_stage_cache, scheduler};
use crate::modeling::preview::StratPreview;
use crate::parallel::{ResearchPool, Workers};
use crate::session::AlfarsLab;
use alfars_contracts::alpha::signal::SignalValues;
use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::DateRange;
use alfars_data::legacy::research::LegacyResearchEnvExt;
use alfars_data::{FieldName, PanelPriceBasis};
use alfars_diag::legacy::factor_evidence::{
    FactorLabelEvidence, LabelCaliber, build_factor_label_evidence,
};
use alfars_expr::eval::{EvalEngine, ExprInput, PreparedEvalRequest, ScalarPartition};
use alfars_expr::kernels::cs::{CsStandardizeMode, standardize_row_in_place};
use alfars_expr::{OperatorRegistry, parse_checked_program};
use alfars_strat::{fit_native_columns, native_lightgbm_parameters};

mod allocation;
pub(crate) use allocation::{BenchmarkAllocation, ResearchAllocation};

mod spill;
use spill::{LabelSpill, PredictionSpill};

fn invalid(detail: impl Into<String>) -> LabError {
    LabError::Strat(alfars_strat::StratError::InvalidRequest {
        detail: format!("LightGBM library research: {}", detail.into()),
    })
}
pub(super) fn resource(detail: impl std::fmt::Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("LightGBM library research: {detail}"),
    }
}
fn filled<T: Clone>(count: usize, value: T) -> Result<Vec<T>, LabError> {
    let mut output = Vec::new();
    output.try_reserve_exact(count).map_err(resource)?;
    output.resize(count, value);
    Ok(output)
}

// Research-only owner bound. Preserve full input/participation/output reserves;
// only DAG temporaries become slices. This does not call estimate_memory or
// repay its separately tracked general-estimator debt.
#[allow(clippy::too_many_arguments)]
pub(crate) fn partitioned_feature_allocation(
    candidate: &FactorCandidateSpec,
    expression: &alfars_expr::CheckedExpr,
    operators: &OperatorRegistry,
    dates: usize,
    assets: usize,
    retained: u64,
    cap: u64,
    context: Option<&alfars_data::legacy::research::SecurityCodeHistorySnapshot>,
) -> Result<(ScalarPartition, u64), LabError> {
    let warmup = factor_warehouse::candidate_warmup(candidate)?;
    let partition = ScalarPartition::new(
        expression,
        operators,
        warmup.minimum_observations,
        warmup.all_available_history,
    )
    .map_err(|error| scheduler::factor_resource_error("partition", error))?;
    let (rows, columns) = partition.peak_shape(dates, assets);
    let slots = alfars_expr::eval::scalar_cache_slots(expression)
        .map_err(|error| scheduler::factor_resource_error("partition slots", error))?;
    let context_bytes = if let Some(context) = context {
        context
            .validate()
            .map_err(|error| scheduler::data_resource_error("partition context", error))?;
        (8 * alfars_data::legacy::research::SNAPSHOT_OWNER_MAX_BYTES
            + 2 * alfars_data::legacy::research::SNAPSHOT_DECODE_BYTES) as u64
    } else {
        0
    };
    let peak = (|| {
        let cells = dates.checked_mul(assets)?;
        let input_cell = expression.referenced_fields().len().checked_mul(
            std::mem::size_of::<f64>() + std::mem::size_of::<Option<MissingReason>>(),
        )?;
        // Preserve eight fixed scratch planes and the existing 64-byte owner
        // reserve at complete geometry, plus the assembled f64 output. Only
        // the proven DAG cache is reduced to the current partition geometry.
        let full = cells.checked_mul(input_cell.checked_add(136)?)?;
        let slice = rows
            .checked_mul(columns)?
            .checked_mul(slots.checked_mul(8)?)?;
        // Column kernels encode finite f64 dyadics and moments. Allow 4 KiB
        // per row beyond the eight full matrix scratch slots, including Vec owners.
        let kernel = rows.checked_mul(4096)?.checked_add(1024 * 1024)?;
        let expression_owners = expression.structural().unique_nodes().checked_mul(512)?;
        retained.checked_add(context_bytes)?.checked_add(
            u64::try_from(
                full.checked_add(slice)?
                    .checked_add(kernel)?
                    .checked_add(expression_owners)?,
            )
            .ok()?,
        )
    })();
    match peak {
        Some(bytes) if bytes <= cap => Ok((partition, bytes)),
        _ => Err(resource(format!(
            "partitioned feature requires {peak:?} bytes; cap {cap}"
        ))),
    }
}

// Measure the actual directed roster with the same guards used below, before
// acquiring full Data planes or evaluating any feature.
pub(crate) fn preflight_library_features<'a>(
    candidates: impl Iterator<Item = &'a FactorCandidateSpec>,
    coverage: &alfars_data::legacy::research::factor_coverage::DailyFactorCoverage,
    fields: usize,
    retained_bytes: u64,
    workers: Workers,
    allocation_cap: u64,
) -> Result<u64, LabError> {
    let members = coverage
        .days
        .iter()
        .try_fold(0usize, |n, day| n.checked_add(day.members))
        .ok_or_else(|| resource("preflight membership size overflow"))?;
    let data_bytes = alfars_data::legacy::research::factor_inputs::daily_factor_input_allocation(
        coverage.days.len(),
        coverage.symbols.len(),
        fields,
        members,
        u64::MAX,
    )
    .map_err(|e| scheduler::data_resource_error("feature preflight", e))?;
    // Assembly admits the evidence owner under 512 KiB; its recheck uses
    // another 512 KiB. Match the five-snapshot Data acquisition reservation.
    let context_bytes = if coverage.security_code_history.is_some() {
        (1024 * 1024
            + 5 * alfars_data::legacy::research::SNAPSHOT_OWNER_MAX_BYTES
            + alfars_data::legacy::research::SNAPSHOT_DECODE_BYTES) as u64
    } else {
        0
    };
    let retained = data_bytes
        .checked_add(context_bytes)
        .ok_or_else(|| resource("preflight context allocation overflow"))?
        .checked_add(retained_bytes)
        .ok_or_else(|| resource("preflight retained allocation overflow"))?;
    let retained = workers.admit(retained, allocation_cap)?;
    let operators = OperatorRegistry::platform();
    let mut maximum = None;
    let mut count = 0;
    for candidate in candidates {
        let base = parse_checked_program(&candidate.expression, &operators)
            .map_err(|e| invalid(format!("checked definition {}: {e:?}", candidate.name)))?;
        let expression =
            scheduler::factor_direction_expression(base, candidate.direction, &operators)?;
        let (_, bytes) = partitioned_feature_allocation(
            candidate,
            &expression,
            &operators,
            coverage.days.len(),
            coverage.symbols.len(),
            retained,
            u64::MAX,
            coverage.security_code_history.as_ref(),
        )?;
        if maximum.is_none_or(|(prior, _)| bytes > prior) {
            maximum = Some((bytes, candidate.name.as_str()));
        }
        count += 1;
    }
    let (bytes, name) = maximum.ok_or_else(|| invalid("feature preflight roster is empty"))?;
    eprintln!(
        "FEATURE_ALLOCATION candidates={count} maximum_bytes={bytes} factor={name} cap={allocation_cap} scope=cold_preflight_cache_cost_admitted_before_dispatch"
    );
    if bytes > allocation_cap {
        return Err(resource(format!(
            "whole-roster Expr allowance requires {bytes} bytes for {name}; cap {allocation_cap}"
        )));
    }
    Ok(bytes)
}

// Shared preparation preserves the existing full-history, Data-projected,
// exactly-once-lagged FactorRun path used by library model fitting.
pub(crate) fn factor_cache_unit(
    job: &FeatureJob<'_>,
    inputs: &alfars_data::legacy::research::factor_inputs::DailyFactorInputs,
    symbols: &BTreeMap<u64, String>,
    calculation_window: DateRange,
) -> Result<Option<research_stage_cache::Unit>, LabError> {
    let direction = match job.candidate.direction {
        FactorDirection::Long => "long",
        FactorDirection::Reverse => "reverse",
    };
    research_stage_cache::Unit::optional(
        "factor",
        &(
            job.candidate,
            (
                &job.reservation.local_factor_id,
                &job.release.id,
                &job.release.evaluation_id,
                job.release.revision,
                job.release.format_version,
            ),
            calculation_window,
            inputs.research_cache_identity(),
            inputs.dates(),
            inputs.instruments(),
            inputs.security_code_history(),
            symbols,
            direction,
            1_u8,
        ),
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "test helper matching library feature signature"
)]
#[cfg(test)]
pub(crate) fn calculate_library_feature(
    candidate: &FactorCandidateSpec,
    reservation: &alfars_expr::legacy::registry::FactorReservation,
    release: &alfars_expr::legacy::factor_warehouse::FactorRelease,
    env: &alfars_data::AssembledDataEnv,
    inputs: &alfars_data::legacy::research::factor_inputs::DailyFactorInputs,
    operators: &OperatorRegistry,
    calculation_window: DateRange,
    retained_bytes: u64,
    allocation_cap: u64,
) -> Result<FactorValueRecord, LabError> {
    calculate_library_feature_bound(
        candidate,
        reservation,
        release,
        &env.registry,
        &env.symbol_ids,
        inputs,
        operators,
        calculation_window,
        retained_bytes,
        allocation_cap,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "bounded library feature evaluation inputs"
)]
pub(crate) fn calculate_library_feature_bound(
    candidate: &FactorCandidateSpec,
    reservation: &alfars_expr::legacy::registry::FactorReservation,
    release: &alfars_expr::legacy::factor_warehouse::FactorRelease,
    registry: &alfars_data::DatasetRegistry,
    symbols: &BTreeMap<u64, String>,
    inputs: &alfars_data::legacy::research::factor_inputs::DailyFactorInputs,
    operators: &OperatorRegistry,
    calculation_window: DateRange,
    retained_bytes: u64,
    allocation_cap: u64,
) -> Result<FactorValueRecord, LabError> {
    let started = std::time::Instant::now();
    let date_count = inputs.dates().len();
    let assets = inputs.instruments().len();
    let remaining = allocation_cap
        .checked_sub(retained_bytes)
        .and_then(|bytes| bytes.checked_sub(inputs.retained_allocation_bytes))
        .ok_or_else(|| resource("feature preparation exceeds allocation cap"))?;
    let base = parse_checked_program(&candidate.expression, operators)
        .map_err(|e| invalid(format!("checked definition: {e:?}")))?;
    let direction = match candidate.direction {
        FactorDirection::Long => "long",
        FactorDirection::Reverse => "reverse",
    };
    let expression = scheduler::factor_direction_expression(base, candidate.direction, operators)?;
    let (partition, _) = partitioned_feature_allocation(
        candidate,
        &expression,
        operators,
        date_count,
        assets,
        inputs.retained_allocation_bytes + retained_bytes,
        allocation_cap,
        inputs.security_code_history(),
    )?;
    let cache = factor_cache_unit(
        &FeatureJob {
            candidate,
            reservation,
            release,
        },
        inputs,
        symbols,
        calculation_window,
    )?;
    if let Some((unit, path)) = cache
        .as_ref()
        .and_then(|unit| unit.completed().map(|p| (unit, p)))
    {
        let factor = stage_cache::read_stage_cache(path, registry, remaining)
            .map_err(|e| scheduler::data_resource_error("factor cache", e))?;
        unit.check_payload(factor.deterministic_fingerprint())?;
        let (expected_dates, expected_instruments) = inputs
            .research_cache_axes(symbols, calculation_window)
            .map_err(|e| scheduler::data_resource_error("factor cache axes", e))?;
        if factor.id() != reservation.local_factor_id.as_u64()
            || factor.stable_release_id() != Some(release.id.as_str())
            || factor.stable_evaluation_id() != Some(release.evaluation_id.as_str())
            || factor.expression() != candidate.expression
            || factor.direction() != direction
            || factor.dates() != expected_dates
            || factor.instruments() != expected_instruments
            || to_legacy_stable_panel_version(factor.stable_input_version())
                .map_err(|e| scheduler::data_resource_error("factor cache lineage", e))?
                .security_code_history
                .as_ref()
                != inputs.security_code_history()
        {
            return Err(invalid("cached factor binding differs"));
        }
        unit.log_hit("factor");
        eprintln!("RESEARCH_CACHE_HIT kind=factor name={}", candidate.name);
        return Ok(factor);
    }
    if std::env::var("ALFARS_RESEARCH_CACHE_MODE").as_deref() == Ok("require-hit") {
        return Err(invalid("factor evaluation forbidden in require-hit mode"));
    }
    let fields = expression
        .referenced_fields()
        .iter()
        .map(|field| FieldName::new(alfars_expr::ast::split_field(field.as_str()).1))
        .collect::<Vec<_>>();
    let panel = inputs
        .panel_bound(registry, &fields, PanelPriceBasis::Raw, true, remaining)
        .map_err(|e| scheduler::data_resource_error("factor input panel", e))?;
    let panel_done = started.elapsed().as_secs_f64();
    let request = PreparedEvalRequest::new(
        reservation.local_factor_id.clone(),
        expression,
        vec![ExprInput::panel(panel)],
        "CN".into(),
        None,
        Some(alfars_expr::eval::Participation {
            members: inputs.participation.clone(),
            min_count: 0,
            fingerprint: inputs.mask_fingerprint.clone(),
        }),
        operators,
    )
    .map_err(|e| scheduler::factor_resource_error("factor preparation", e))?;
    let prepared = started.elapsed().as_secs_f64();
    let mut value = EvalEngine::new(operators)
        .evaluate_partitioned(&request, &partition)
        .map_err(|e| scheduler::factor_resource_error("factor evaluation", e))?;
    drop(request);
    let evaluated = started.elapsed().as_secs_f64();
    let (panel, version, mask) = inputs
        .project_factor_bound(
            registry,
            symbols,
            value.panel(),
            &value.input_version,
            value.mask_fingerprint.as_deref(),
            calculation_window,
            remaining,
        )
        .map_err(|e| scheduler::data_resource_error("Data projection", e))?;
    value = alfars_expr::eval::FactorValue::try_new(
        value.id,
        value.expression,
        value.market,
        value.version,
        panel,
        version,
        value.marks,
        Some(mask),
    )
    .map_err(|e| scheduler::factor_resource_error("factor owner", e))?;
    let stable = FactorPanelLineage::from_runtime(
        &value.input_version,
        value.dates(),
        value.instruments(),
        registry,
        "1d",
        value.mask_fingerprint(),
        None,
    )
    .map_err(|e| scheduler::data_resource_error("stable Data version", e))?;
    let projected = started.elapsed().as_secs_f64();
    let mut factor = FactorValueRecord::from_value(
        &value,
        stable,
        registry,
        direction.into(),
        candidate.expression.clone(),
        if direction == "reverse" {
            "neg(expr)".into()
        } else {
            String::new()
        },
        Some((&release.id, &release.evaluation_id)),
    )
    .map_err(|e| scheduler::data_resource_error("one-lag factor record", e))?;
    drop(value);
    if let Some(cache) = cache {
        cache.publish(|path| {
            stage_cache::write_stage_cache(&mut factor, path)
                .map_err(|e| scheduler::data_resource_error("factor cache", e))?;
            Ok(factor.deterministic_fingerprint().to_owned())
        })?;
        eprintln!(
            "RESEARCH_CACHE_PUBLISHED kind=factor name={}",
            candidate.name
        );
    }
    eprintln!(
        "FEATURE_TIMING name={} panel={:.6} prepare={:.6} evaluate={:.6} project_bind={:.6} record={:.6} total={:.6}",
        candidate.name,
        panel_done,
        prepared - panel_done,
        evaluated - prepared,
        projected - evaluated,
        started.elapsed().as_secs_f64() - projected,
        started.elapsed().as_secs_f64()
    );
    Ok(factor)
}

pub(crate) fn library_labels(
    env: &mut scheduler::LabDataEnv,
    inputs: &Arc<alfars_data::legacy::research::factor_inputs::DailyFactorInputs>,
    factor: &FactorValueRecord,
    calculation_window: DateRange,
    remaining: u64,
    context: alfars_core::time::ResearchCtx,
) -> Result<FactorLabelEvidence, LabError> {
    let provider: Arc<dyn OnboardingPanelProvider> =
        Arc::new(LegacyOnboardingPanelProvider(Arc::clone(inputs)));
    env.set_onboarding_inputs(Some(provider));
    env.onboarding_execution_window = Some(calculation_window);
    let source = scheduler::assemble_factor_label_source(env, factor, remaining, context);
    env.set_onboarding_inputs(None);
    env.onboarding_execution_window = None;
    build_factor_label_evidence(&source?, LabelCaliber::SameDateCloseOverExRightPrevClose)
        .map_err(|e| invalid(format!("label evidence: {e:?}")))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn dump_catalog_oracle(
    selection: &super::ResearchSelection,
    feature: usize,
    factor: &FactorValueRecord,
    inputs: &alfars_data::legacy::research::factor_inputs::DailyFactorInputs,
    env: &alfars_data::AssembledDataEnv,
    calculation_window: DateRange,
    inference_window: DateRange,
    fit_window: DateRange,
    remaining: u64,
) -> Result<(), LabError> {
    use std::fs::File;
    use std::io::{BufWriter, Write};
    use std::path::Path;

    let super::ResearchSelection::Catalog(catalog) = selection else {
        return Ok(());
    };
    let compact = std::env::var_os("ALFARS_TEST_FITTED_ORACLE_DIR");
    let Some(directory) = compact
        .clone()
        .or_else(|| std::env::var_os("ALFARS_TEST_LGBM_CATALOG_ORACLE_DIR"))
    else {
        return Ok(());
    };
    if Some(inference_window.end()) != alfars_core::time::Date::from_civil(2020, 1, 17)
        && std::env::var_os("ALFARS_TEST_RANKED_CATALOG_CONFIG").is_none()
    {
        return Ok(());
    }
    let io_error = |error: std::io::Error| invalid(format!("test oracle export: {error}"));
    let directory = Path::new(&directory).canonicalize().map_err(io_error)?;
    let target = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(if compact.is_some() {
            ".artifacts"
        } else {
            "target"
        })
        .canonicalize()
        .map_err(io_error)?;
    if !directory.starts_with(target) {
        return Err(invalid(
            "test oracle export must be inside its ignored artifact root",
        ));
    }
    let first = if compact.is_some() {
        inputs
            .dates()
            .iter()
            .position(|day| day.date() == fit_window.start)
            .ok_or_else(|| invalid("test oracle fit start absent"))?
    } else {
        0
    };
    let offset = first * inputs.instruments().len();
    let writer = |name: &str| -> Result<BufWriter<File>, LabError> {
        Ok(BufWriter::new(
            File::create(directory.join(name)).map_err(io_error)?,
        ))
    };
    let json = |name: &str, value: serde_json::Value| -> Result<(), LabError> {
        let mut output = writer(name)?;
        serde_json::to_writer_pretty(&mut output, &value).map_err(|e| invalid(e.to_string()))?;
        output.flush().map_err(io_error)
    };
    let plane = |stem: &str,
                 values: &mut dyn Iterator<Item = f64>,
                 missing: &[Option<MissingReason>]|
     -> Result<(), LabError> {
        let mut numbers = writer(&format!("{stem}.f64"))?;
        for value in values.skip(offset) {
            numbers.write_all(&value.to_le_bytes()).map_err(io_error)?;
        }
        numbers.flush().map_err(io_error)?;
        let mut masks = writer(&format!("{stem}.missing.u8"))?;
        for reason in &missing[offset..] {
            let code = match reason {
                None => 0,
                Some(MissingReason::Missing) => 1,
                Some(MissingReason::NotTradable) => 2,
                Some(MissingReason::Zero) => 3,
                Some(MissingReason::NotInUniverse) => 4,
            };
            masks.write_all(&[code]).map_err(io_error)?;
        }
        masks.flush().map_err(io_error)
    };
    if feature == 0 {
        let manifest = directory.join("metadata.json");
        if manifest.exists() {
            std::fs::remove_file(manifest).map_err(io_error)?;
        }
        let mut membership = writer("participation.u8")?;
        for members in &inputs.participation[first..] {
            for instrument in inputs.instruments() {
                membership
                    .write_all(&[u8::from(members.contains(instrument))])
                    .map_err(io_error)?;
            }
        }
        membership.flush().map_err(io_error)?;
        drop(membership);
        for name in ["close", "prev_close"] {
            let field = FieldName::new(name);
            let raw = inputs
                .panel(
                    env,
                    std::slice::from_ref(&field),
                    PanelPriceBasis::Raw,
                    true,
                    remaining,
                )
                .map_err(|e| scheduler::data_resource_error("test oracle raw panel", e))?;
            plane(
                name,
                &mut raw
                    .field_values(&field)
                    .map_err(|e| invalid(format!("test raw values: {e:?}")))?
                    .iter()
                    .copied(),
                raw.field_missing(&field)
                    .map_err(|e| invalid(format!("test raw masks: {e:?}")))?,
            )?;
        }
    }
    let stem = format!("factor-{feature:03}");
    plane(
        &stem,
        &mut factor
            .values()
            .iter()
            .map(|value| value.unwrap_or(f64::NAN)),
        &factor.panel().missing,
    )?;
    json(
        &format!("{stem}.json"),
        serde_json::json!({
            "definition_id": catalog.summary.selected[feature].definition_id,
            "index": feature,
            "direction": factor.direction(),
            "stable_input_version": factor.stable_input_version(),
            "factor_fingerprint": factor.deterministic_fingerprint(),
            "release_id": factor.stable_release_id(),
        }),
    )?;
    if feature + 1 == catalog.summary.selected.len() {
        let features = catalog
            .summary
            .selected
            .iter()
            .enumerate()
            .map(|(index, selected)| {
                serde_json::json!({
                    "definition_id": selected.definition_id,
                    "values_file": format!("factor-{index:03}.f64"),
                    "missing_file": format!("factor-{index:03}.missing.u8"),
                    "metadata_file": format!("factor-{index:03}.json"),
                })
            })
            .collect::<Vec<_>>();
        json(
            "metadata.json",
            serde_json::json!({
                "format_version": 1,
                "origin": catalog.summary.origin,
                "plan_id": catalog.summary.plan_id,
                "library_version": catalog.summary.library_version,
                "cutoff_fingerprint": catalog.summary.cutoff_fingerprint,
                "source_identity": catalog.summary.source_identity,
                "selection_source_content_fingerprint": catalog.summary.source_content_fingerprint,
                "calculation_source_content_fingerprint": inputs.observation_fingerprint,
                "selection_window": catalog.summary.selection_window,
                "calculation_window": calculation_window,
                "inference_window": inference_window,
                "lag_sessions": 1,
                "layout": "date_instrument_c",
                "dates": factor.dates()[first..].iter().map(|d| d.days()).collect::<Vec<_>>(),
                "full_dates": factor.dates().iter().map(|d| d.days()).collect::<Vec<_>>(),
                "first_row": first,
                "previous_participation": first.checked_sub(1).map(|t| inputs.instruments().iter().map(|i| inputs.participation[t].contains(i)).collect::<Vec<_>>()),
                "instruments": factor.instruments().iter().map(|i| i.as_u64()).collect::<Vec<_>>(),
                "selected_definition_ids": catalog.summary.selected.iter().map(|s| &s.definition_id).collect::<Vec<_>>(),
                "features": features,
                "raw_fields": {
                    "close": {"values_file": "close.f64", "missing_file": "close.missing.u8"},
                    "prev_close": {"values_file": "prev_close.f64", "missing_file": "prev_close.missing.u8"},
                },
                "participation_file": "participation.u8",
                "missing_codes": {"present": 0, "Missing": 1, "NotTradable": 2, "Zero": 3, "NotInUniverse": 4},
            }),
        )?;
    }
    Ok(())
}

// Own the genuine selection and its preparation evidence, never a borrow into
// that selection. Both fitting and the private admission probe use this boundary.
struct PreparedLibraryResearch {
    selection: super::ResearchSelection,
    termination_notices: Option<Arc<alfars_data::legacy::research::TerminationNoticeSnapshot>>,
    termination_bytes: usize,
    max_task_allocation_bytes: usize,
    workers: Workers,
    features: usize,
    operators: OperatorRegistry,
    declarations: Vec<(
        FactorCandidateSpec,
        alfars_expr::legacy::registry::FactorReservation,
    )>,
    required: BTreeMap<String, String>,
    calculation_window: DateRange,
    context: alfars_core::time::ResearchCtx,
    as_of: alfars_core::time::Timestamp,
    visibility: alfars_core::time::VisibilityCtx,
    coverage: alfars_data::legacy::research::factor_coverage::DailyFactorCoverage,
    date_count: usize,
    assets: usize,
    cells: usize,
    member_rows: usize,
    fit_start: usize,
    inference_start: usize,
    windows_count: usize,
    training: alfars_strat::LgbmTrainingDecl,
    allocation: ResearchAllocation,
    data_budget: usize,
    feature_peak: u64,
}

fn validate_catalog_windows(
    selection: &StratCatalogSelection,
    fit_window: DateRange,
    inference_window: DateRange,
) -> Result<(), LabError> {
    if fit_window.end() < selection.summary.selection_window.end()
        || inference_window.start() <= selection.summary.selection_window.end()
    {
        return Err(invalid(
            "catalog selection window must end before inference and no later than fit end",
        ));
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "legacy W2 library LightGBM research preserves exact window and cadence parameters"
)]
pub(in crate::legacy::strat_legacy) fn research_lgbm_library_impl(
    lab: &mut AlfarsLab,
    selection: &StratLibrarySelection,
    fit_window: DateRange,
    inference_window: DateRange,
    cadence_days: usize,
    n_estimators: usize,
    max_task_allocation_bytes: usize,
) -> Result<StratLgbmResearch, LabError> {
    lab.research_lgbm_library_inner(
        selection,
        fit_window,
        inference_window,
        cadence_days,
        n_estimators,
        max_task_allocation_bytes,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "legacy W2 catalog LightGBM research preserves exact window and cadence parameters"
)]
pub(in crate::legacy::strat_legacy) fn research_lgbm_catalog_impl(
    lab: &mut AlfarsLab,
    selection: &StratCatalogSelection,
    fit_window: DateRange,
    inference_window: DateRange,
    cadence_days: usize,
    n_estimators: usize,
    max_task_allocation_bytes: usize,
) -> Result<StratLgbmResearch, LabError> {
    lab.research_lgbm_catalog_inner(
        selection,
        fit_window,
        inference_window,
        cadence_days,
        n_estimators,
        max_task_allocation_bytes,
    )
}

#[cfg(test)]
#[allow(
    clippy::too_many_arguments,
    reason = "legacy W2 catalog research projection helper preserves exact window and cadence parameters"
)]
pub(in crate::legacy::strat_legacy::lgbm_research) fn research_lgbm_catalog_with_projection(
    lab: &mut AlfarsLab,
    selection: &StratCatalogSelection,
    fit_window: DateRange,
    inference_window: DateRange,
    cadence_days: usize,
    n_estimators: usize,
    max_task_allocation_bytes: usize,
    projection: super::ResearchProjection,
) -> Result<StratLgbmResearch, LabError> {
    lab.research_lgbm_catalog_with_projection_inner(
        selection,
        fit_window,
        inference_window,
        cadence_days,
        n_estimators,
        max_task_allocation_bytes,
        projection,
    )
}

#[cfg(test)]
#[allow(
    clippy::too_many_arguments,
    reason = "legacy W2 catalog admission test helper preserves exact window and cadence parameters"
)]
pub(in crate::legacy::strat_legacy::lgbm_research) fn admit_lgbm_catalog_with_projection(
    lab: &mut AlfarsLab,
    selection: &StratCatalogSelection,
    fit_window: DateRange,
    inference_window: DateRange,
    cadence_days: usize,
    n_estimators: usize,
    max_task_allocation_bytes: usize,
    projection: super::ResearchProjection,
) -> Result<usize, LabError> {
    lab.admit_lgbm_catalog_with_projection_inner(
        selection,
        fit_window,
        inference_window,
        cadence_days,
        n_estimators,
        max_task_allocation_bytes,
        projection,
    )
}

trait LgbmLibraryInternalExt {
    #[allow(
        clippy::too_many_arguments,
        reason = "legacy W2 library LightGBM research preserves exact window and cadence parameters"
    )]
    fn research_lgbm_library_inner(
        &mut self,
        selection: &StratLibrarySelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLgbmResearch, LabError>;
    #[allow(
        clippy::too_many_arguments,
        reason = "legacy W2 catalog LightGBM research preserves exact window and cadence parameters"
    )]
    fn research_lgbm_catalog_inner(
        &mut self,
        selection: &StratCatalogSelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLgbmResearch, LabError>;
    #[allow(
        clippy::too_many_arguments,
        reason = "legacy W2 catalog research projection helper preserves exact window and cadence parameters"
    )]
    fn research_lgbm_catalog_with_projection_inner(
        &mut self,
        selection: &StratCatalogSelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
        projection: super::ResearchProjection,
    ) -> Result<StratLgbmResearch, LabError>;
    #[cfg(test)]
    #[allow(
        clippy::too_many_arguments,
        reason = "legacy W2 catalog admission test helper preserves exact window and cadence parameters"
    )]
    fn admit_lgbm_catalog_with_projection_inner(
        &mut self,
        selection: &StratCatalogSelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
        projection: super::ResearchProjection,
    ) -> Result<usize, LabError>;
    #[allow(
        clippy::too_many_arguments,
        reason = "legacy W2 LightGBM preparation preserves exact window, cadence, and cap parameters"
    )]
    fn prepare_lgbm_selected(
        &mut self,
        selection: super::ResearchSelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
        projection: super::ResearchProjection,
    ) -> Result<PreparedLibraryResearch, LabError>;
    fn research_lgbm_prepared(
        &mut self,
        prepared: PreparedLibraryResearch,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
    ) -> Result<StratLgbmResearch, LabError>;
    #[allow(
        clippy::too_many_arguments,
        reason = "legacy W2 LightGBM research preserves exact window, cadence, and cap parameters"
    )]
    fn research_lgbm_selected(
        &mut self,
        selection: super::ResearchSelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
        projection: super::ResearchProjection,
    ) -> Result<StratLgbmResearch, LabError>;
}

impl LgbmLibraryInternalExt for AlfarsLab {
    fn research_lgbm_library_inner(
        &mut self,
        selection: &StratLibrarySelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLgbmResearch, LabError> {
        self.research_lgbm_selected(
            super::ResearchSelection::Admitted(Box::new(selection.clone())),
            fit_window,
            inference_window,
            cadence_days,
            n_estimators,
            max_task_allocation_bytes,
            super::ResearchProjection::Public,
        )
    }

    fn research_lgbm_catalog_inner(
        &mut self,
        selection: &StratCatalogSelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLgbmResearch, LabError> {
        self.research_lgbm_catalog_with_projection_inner(
            selection,
            fit_window,
            inference_window,
            cadence_days,
            n_estimators,
            max_task_allocation_bytes,
            super::ResearchProjection::Public,
        )
    }

    fn research_lgbm_catalog_with_projection_inner(
        &mut self,
        selection: &StratCatalogSelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
        projection: super::ResearchProjection,
    ) -> Result<StratLgbmResearch, LabError> {
        validate_catalog_windows(selection, fit_window, inference_window)?;
        self.research_lgbm_selected(
            super::ResearchSelection::Catalog(Box::new(selection.clone())),
            fit_window,
            inference_window,
            cadence_days,
            n_estimators,
            max_task_allocation_bytes,
            projection,
        )
    }

    // The diagnostic retains the authentic selection through the same preparation
    // checks as production, then drops it without acquiring a panel or fitting.
    #[cfg(test)]
    fn admit_lgbm_catalog_with_projection_inner(
        &mut self,
        selection: &StratCatalogSelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
        projection: super::ResearchProjection,
    ) -> Result<serde_json::Value, LabError> {
        validate_catalog_windows(selection, fit_window, inference_window)?;
        let prepared = self.prepare_lgbm_selected(
            super::ResearchSelection::Catalog(Box::new(selection.clone())),
            fit_window,
            inference_window,
            cadence_days,
            n_estimators,
            max_task_allocation_bytes,
            projection,
        )?;
        // Regression anchor on genuine measured geometry. This tests the phase
        // admission boundary, not a one-byte-tight full Data/feature grant.
        let phase_peak = prepared.allocation.peak();
        prepared.allocation.admit(phase_peak)?;
        let short = prepared.allocation.admit(phase_peak - 1);
        if !matches!(short, Err(LabError::ResourceLimit { .. })) {
            return Err(invalid(
                "phase admission did not reject a one-byte short grant",
            ));
        }
        Ok(serde_json::json!({
            "schema": "selected-library-preparation-admission.v1",
            "compiled_source": alfars_core::provenance::source_build_id(),
            "plan_id": selection.summary.plan_id,
            "selected_definition_ids": selection.summary.selected.iter()
                .map(|entry| &entry.definition_id).collect::<Vec<_>>(),
            "selected_count": prepared.features,
            "calculation_window": prepared.calculation_window,
            "fit_window": fit_window, "inference_window": inference_window,
            "coverage_content_fingerprint": prepared.coverage.content_fingerprint,
            "calendar_fingerprint": prepared.coverage.calendar_fingerprint,
            "observation_versions": prepared.coverage.observation_versions,
            "required_fields": prepared.required,
            "date_count": prepared.date_count, "assets": prepared.assets,
            "member_rows": prepared.member_rows, "windows_count": prepared.windows_count,
            "fit_start": prepared.fit_start, "inference_start": prepared.inference_start,
            "caller_grant": max_task_allocation_bytes,
            "effective_grant": prepared.max_task_allocation_bytes,
            "termination_bytes": prepared.termination_bytes,
            "termination_policy": super::super::research_termination::tag(
                prepared.termination_notices.as_deref()),
            "allocation": prepared.allocation, "feature_peak": prepared.feature_peak,
            "phase_exact_grant": phase_peak, "phase_one_byte_short_rejected": true,
            "status": "shared_preparation_admitted_no_materialization_or_fitting",
            "qualification": "Admission binds this exact selected source and caller grant; source coverage, benchmark pair and campaign launch acceptance remain separate."
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_lgbm_selected(
        &mut self,
        selection: super::ResearchSelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
        projection: super::ResearchProjection,
    ) -> Result<PreparedLibraryResearch, LabError> {
        let termination_notices = research_termination_source(self, max_task_allocation_bytes)?;
        let termination_bytes = termination_notices
            .as_ref()
            .map_or(0, |s| s.estimated_allocation_bytes());
        let max_task_allocation_bytes = max_task_allocation_bytes
            .checked_sub(termination_bytes)
            .ok_or_else(|| resource("termination source exceeds research grant"))?;
        // Data coverage has this fixed minimum before it can inspect inputs.
        let workers = Workers::from_env()?;
        // Reject an insufficient caller budget before reserving any features.
        if max_task_allocation_bytes < 64 * 1024 * 1024 {
            return Err(resource("Data coverage requires at least 64 MiB"));
        }
        validate_research_selection(self, &selection)?;
        let features = selection.count();
        if features < 2 || cadence_days == 0 || n_estimators == 0 {
            return Err(invalid(
                "at least two selected factors and positive cadence/trees are required",
            ));
        }
        let frozen = selection.inputs();
        let universe = &frozen.coverage().universe;
        self.universe_define(
            &universe.name,
            &universe.base_alias,
            universe.excludes.clone(),
            None,
        )?;
        let indices = match &selection {
            super::ResearchSelection::Catalog(catalog) => catalog.selected_indices.clone(),
            super::ResearchSelection::CatalogRoster(_) => {
                return Err(invalid(
                    "explicit benchmark roster does not authorize LightGBM fitting",
                ));
            }
            super::ResearchSelection::Admitted(admitted) => admitted
                .summary
                .selected
                .iter()
                .map(|selected| {
                    frozen
                        .candidates()
                        .position(|candidate| {
                            candidate.definition_id == &selected.definition_id
                                && candidate.release_id == &selected.release_id
                                && candidate.direction == selected.direction
                        })
                        .ok_or_else(|| invalid("selected release is absent from its frozen roster"))
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        let operators = OperatorRegistry::platform();
        let mut declarations = Vec::new();
        let mut required = BTreeMap::from([
            ("close".to_string(), "CNY".to_string()),
            ("prev_close".to_string(), "CNY".to_string()),
        ]);
        let mut calculation_start = fit_window.start();
        let mut maximum_warmup = 0_u64;
        for index in indices {
            let selected = frozen.candidate(index);
            let definition = self.factor_definition(selected.definition_id)?;
            if definition.warmup.all_available_history
                && matches!(selection, super::ResearchSelection::Admitted(_))
            {
                return Err(invalid(format!(
                    "{} requires recursive/all-history preparation",
                    selected.definition_id
                )));
            }
            maximum_warmup = maximum_warmup.max(definition.warmup.minimum_observations);
            calculation_start = calculation_start.min(selected.calculation_window.start());
            let saved = &frozen.specifications()[index];
            let candidate = self.factor_library_candidate(
                selected.definition_id,
                &saved.universe,
                selected.direction,
            )?;
            if candidate.expression != saved.expression
                || candidate.market != saved.market
                || candidate.universe != saved.universe
                || candidate.direction != saved.direction
            {
                return Err(invalid(
                    "current definition differs from admitted expression or scope",
                ));
            }
            for field in &definition.required_fields {
                let name = field
                    .name
                    .strip_prefix("1d:")
                    .ok_or_else(|| invalid("selected definition contains a nondaily field"))?;
                if required
                    .insert(name.into(), field.unit.clone())
                    .is_some_and(|unit| unit != field.unit)
                {
                    return Err(invalid("selected definitions disagree on field units"));
                }
            }
            // Construction evidence is part of the admitted release identity.
            // Validate today's factory above, then retain the authentic frozen
            // declaration instead of issuing a new release for this model build.
            let candidate = saved.clone();
            let reservation = self.reserve_factor_candidate(&candidate)?;
            if &reservation.release_id != selected.release_id {
                return Err(invalid(
                    "selected definition resolves to a different release",
                ));
            }
            declarations.push((candidate, reservation));
        }
        if let super::ResearchSelection::Catalog(catalog) = &selection {
            calculation_start = catalog.summary.calculation_window.start();
        }
        let calculation_window = DateRange::new(calculation_start, inference_window.end())
            .ok_or_else(|| invalid("calculation window is empty"))?;
        let context = self
            .research_ctx()
            .ok_or_else(|| invalid("research cutoff is required"))?;
        let (as_of, visibility) = scheduler::research_panel_query(context)?;
        let env = self
            .data_env_mut()
            .ok_or_else(|| invalid("configured Data is required"))?;
        if env.has_onboarding_inputs() {
            return Err(invalid("another bounded preparation is active on this Lab"));
        }
        eprintln!(
            "LightGBM Data preparation: {} features; {:?} through {:?}",
            features,
            calculation_window.start(),
            calculation_window.end()
        );
        let coverage = env
            .env
            .daily_factor_coverage_as_of(
                &frozen.coverage().universe,
                &required,
                calculation_window,
                max_task_allocation_bytes as u64,
                as_of,
            )
            .map_err(|e| scheduler::data_resource_error("Data coverage", e))?;
        if coverage.listing_source != frozen.coverage().listing_source
            || coverage.security_code_history != frozen.coverage().security_code_history
        {
            return Err(invalid(
                "listing or code-history evidence differs from the selected research source",
            ));
        }
        for (key, version) in &coverage.observation_versions {
            if frozen
                .coverage()
                .observation_versions
                .get(key)
                .is_some_and(|prior| prior != version)
            {
                return Err(invalid(format!(
                    "admitted historical source revision changed: {key}"
                )));
            }
        }
        let date_count = coverage.days.len();
        let assets = coverage.symbols.len();
        let cells = date_count
            .checked_mul(assets)
            .ok_or_else(|| resource("shape overflow"))?;
        let member_rows = coverage
            .days
            .iter()
            .try_fold(0usize, |n, day| n.checked_add(day.members))
            .ok_or_else(|| resource("membership size overflow"))?;
        let row_of = |day| {
            coverage
                .days
                .iter()
                .position(|record| record.date == day)
                .ok_or_else(|| invalid("window endpoint is not an observed trading date"))
        };
        let fit_start = row_of(fit_window.start())?;
        let fit_end = row_of(fit_window.end())?;
        let inference_start = row_of(inference_window.start())?;
        let inference_end = row_of(inference_window.end())?;
        if fit_start > fit_end
            || fit_end + 1 != inference_start
            || inference_end + 1 != date_count
            || (fit_start as u64) < maximum_warmup
        {
            return Err(invalid(
                "insufficient warm-up or nonadjacent fit/inference windows",
            ));
        }
        let windows_count = (date_count - inference_start).div_ceil(cadence_days);
        let model_bytes = windows_count
            .checked_mul(4 * 1024 * 1024)
            .ok_or_else(|| resource("model byte overflow"))?;
        let training = declaration(cadence_days, n_estimators, model_bytes)?;
        let allocation = projection.model(ResearchAllocation::new(
            &coverage,
            fit_start,
            inference_start,
            cadence_days,
            features,
            training.histogram_pool_size_mb,
            model_bytes,
        )?);
        allocation.admit(max_task_allocation_bytes)?;
        workers.admit(allocation.labels as u64, max_task_allocation_bytes as u64)?;
        let retained = allocation.preparation_retained;
        let data_budget = max_task_allocation_bytes
            .checked_sub(retained)
            .filter(|n| *n > 0)
            .ok_or_else(|| resource("preparation owners exceed cap"))?;
        let feature_peak = preflight_library_features(
            declarations.iter().map(|(candidate, _)| candidate),
            &coverage,
            required.len(),
            retained as u64,
            workers,
            max_task_allocation_bytes as u64,
        )?;
        let estimate = allocation.peak().max(feature_peak as usize);
        eprintln!(
            "LightGBM allocation: preparation={} expression_peak={feature_peak} labels={} training={} prediction={} projection={} maximum={estimate}",
            retained,
            allocation.labels,
            allocation.training,
            allocation.prediction,
            allocation.projection,
        );
        Ok(PreparedLibraryResearch {
            selection,
            termination_notices,
            termination_bytes,
            max_task_allocation_bytes,
            workers,
            features,
            operators,
            declarations,
            required,
            calculation_window,
            context,
            as_of,
            visibility,
            coverage,
            date_count,
            assets,
            cells,
            member_rows,
            fit_start,
            inference_start,
            windows_count,
            training,
            allocation,
            data_budget,
            feature_peak,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn research_lgbm_selected(
        &mut self,
        selection: super::ResearchSelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
        projection: super::ResearchProjection,
    ) -> Result<StratLgbmResearch, LabError> {
        let prepared = self.prepare_lgbm_selected(
            selection,
            fit_window,
            inference_window,
            cadence_days,
            n_estimators,
            max_task_allocation_bytes,
            projection,
        )?;
        self.research_lgbm_prepared(prepared, fit_window, inference_window, cadence_days)
    }

    fn research_lgbm_prepared(
        &mut self,
        prepared: PreparedLibraryResearch,
        _fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
    ) -> Result<StratLgbmResearch, LabError> {
        let PreparedLibraryResearch {
            selection,
            termination_notices,
            termination_bytes,
            max_task_allocation_bytes,
            workers,
            features,
            operators,
            declarations,
            required,
            calculation_window,
            context,
            as_of,
            visibility,
            coverage,
            date_count,
            assets,
            cells,
            member_rows,
            fit_start,
            inference_start,
            windows_count,
            training,
            allocation,
            data_budget,
            feature_peak,
        } = prepared;
        let frozen = selection.inputs();
        let (data_env, slots) = self.data_env_mut_and_legacy_slots();
        let env = data_env.ok_or_else(|| invalid("configured Data is required"))?;
        let retained = allocation.preparation_retained;
        let mut estimate = allocation.peak().max(feature_peak as usize);
        let inputs = Arc::new(
            env.env
                .materialize_research_execution_inputs_with_histories(
                    &coverage,
                    &required,
                    calculation_window,
                    as_of,
                    &visibility,
                    data_budget as u64,
                    &std::collections::BTreeSet::new(),
                    &[frozen.coverage()],
                )
                .map_err(|e| scheduler::data_resource_error("Data materialization", e))?,
        );
        if inputs.dates().len() != date_count || inputs.instruments().len() != assets {
            return Err(invalid("materialized axes differ from measured coverage"));
        }
        inputs
            .verify_admitted_history(
                &env.env,
                frozen.coverage(),
                data_budget as u64 - inputs.retained_allocation_bytes,
            )
            .map_err(|e| scheduler::data_resource_error("admitted historical content", e))?;
        let dates = inputs.dates().to_vec();
        let instruments = inputs.instruments().to_vec();
        let mut row_cells = Vec::new();
        row_cells.try_reserve_exact(member_rows).map_err(resource)?;
        let mut day_offsets = Vec::with_capacity(date_count + 1);
        for (t, members) in inputs.participation.iter().enumerate() {
            day_offsets.push(row_cells.len());
            for instrument in members {
                let i = instruments
                    .binary_search(instrument)
                    .map_err(|_| invalid("member is absent from Data axis"))?;
                row_cells.push(t * assets + i);
            }
        }
        day_offsets.push(row_cells.len());
        if row_cells.len() != member_rows {
            return Err(invalid(
                "materialized membership differs from measured coverage",
            ));
        }
        let warehouse_root = slots
            .get::<LegacyWarehouseState>()
            .and_then(|s| s.factor_warehouse.as_ref())
            .ok_or_else(|| invalid("configured warehouse is required for private staging"))?
            .config()
            .root
            .clone();
        let mut columns =
            FeatureColumns::new(&warehouse_root, member_rows, features).map_err(LabError::Strat)?;
        let mut hard = filled(cells, None)?;
        let mut has_feature = filled(member_rows, false)?;
        let mut zero_reason = filled(cells, false)?;
        let mut rank_sum = filled(cells, 0.0)?;
        let mut rank_count = filled(cells, 0_usize)?;
        let mut factor_fingerprints = Vec::new();
        let mut input_version_fingerprints = Vec::new();
        let pool = ResearchPool::new(
            workers,
            inputs
                .retained_allocation_bytes
                .checked_add(retained as u64)
                .ok_or_else(|| resource("feature shared overflow"))?,
            max_task_allocation_bytes as u64,
        )?;
        let registry = slots.get::<LegacyTaskGraphState>().map(|s| &s.registry);
        let jobs = declarations
            .iter()
            .map(|(candidate, reservation)| {
                let release = registry
                    .and_then(|r| r.stable_input_for_local(&reservation.local_factor_id))
                    .ok_or_else(|| invalid("reserved factor lost its stable binding"))?;
                Ok(FeatureJob {
                    candidate,
                    reservation,
                    release: &release.release,
                })
            })
            .collect::<Result<Vec<_>, LabError>>()?;
        let first = feature_batch(
            &pool,
            &jobs,
            0,
            &env.env,
            &inputs,
            &operators,
            calculation_window,
            retained as u64,
        )?
        .pop()
        .ok_or_else(|| invalid("no feature for label acquisition"))??;
        if first.dates() != dates || first.instruments() != instruments {
            return Err(invalid("factor axes differ from prepared Data"));
        }
        let remaining = (data_budget as u64)
            .checked_sub(inputs.retained_allocation_bytes)
            .and_then(|n| n.checked_sub(pool.overhead()))
            .ok_or_else(|| resource("feature labels exceed cap"))?;
        let label = library_labels(env, &inputs, &first, calculation_window, remaining, context)?;
        let mut consume = |feature: usize,
                           factor: crate::legacy::task_graph::records::FactorValueRecord|
         -> Result<(), LabError> {
            eprintln!("LightGBM feature {}/{}", feature + 1, features);
            if factor.dates() != dates || factor.instruments() != instruments {
                return Err(invalid("factor axes differ from prepared Data"));
            }
            #[cfg(test)]
            dump_catalog_oracle(
                &selection,
                feature,
                &factor,
                &inputs,
                &env.env,
                calculation_window,
                inference_window,
                fit_window,
                remaining,
            )?;

            check_label_version_lineage(
                &label.source_input_version,
                factor.stable_input_version(),
            )?;
            let mut ranks = filled(assets, f64::NAN)?;
            let rank_mode = CsStandardizeMode::Rank {
                lo: 0.0,
                hi: 1.0,
                singleton_zero: false,
            };
            for t in 0..date_count {
                for (i, slot) in ranks.iter_mut().enumerate().take(assets) {
                    let cell = t * assets + i;
                    match factor.panel().missing[cell] {
                        Some(MissingReason::NotTradable) => {
                            hard[cell] = Some(MissingReason::NotTradable)
                        }
                        Some(MissingReason::NotInUniverse)
                            if hard[cell] != Some(MissingReason::NotTradable) =>
                        {
                            hard[cell] = Some(MissingReason::NotInUniverse)
                        }
                        Some(MissingReason::Zero) => zero_reason[cell] = true,
                        _ => {}
                    }
                    *slot = factor.values()[cell].unwrap_or(f64::NAN);
                }
                standardize_row_in_place(&mut ranks, rank_mode, None);
                for (i, rank) in ranks.iter().enumerate() {
                    if rank.is_finite() {
                        rank_sum[t * assets + i] += rank;
                        rank_count[t * assets + i] += 1;
                    }
                }
            }
            columns
                .write_column(
                    feature,
                    row_cells.iter().enumerate().map(|(row, &cell)| {
                        if let Some(value) = factor.values()[cell] {
                            has_feature[row] = true;
                            value
                        } else {
                            f64::NAN
                        }
                    }),
                )
                .map_err(LabError::Strat)?;
            factor_fingerprints.push(factor.deterministic_fingerprint().into());
            input_version_fingerprints.push(factor.stable_input_version().fingerprint.clone());
            Ok(())
        };
        consume(0, first)?;
        feature_stream(
            &pool,
            &jobs[1..],
            &env.env,
            &inputs,
            &operators,
            calculation_window,
            retained as u64,
            |i, factor| consume(i + 1, factor),
        )?;
        estimate = estimate.max(pool.peak_allocation() as usize);
        drop(pool);
        columns.seal().map_err(LabError::Strat)?;
        drop(inputs);
        let mut baseline_values = filled(cells, f64::NAN)?;
        let mut baseline_missing = filled(cells, Some(MissingReason::Missing))?;
        for cell in 0..cells {
            let value = if rank_count[cell] > 0 {
                rank_sum[cell] / rank_count[cell] as f64 - 0.5
            } else {
                f64::NAN
            };
            baseline_missing[cell] = hard[cell].clone().or_else(|| {
                if value.is_finite() {
                    None
                } else if zero_reason[cell] {
                    Some(MissingReason::Zero)
                } else {
                    Some(MissingReason::Missing)
                }
            });
            if baseline_missing[cell].is_none() {
                baseline_values[cell] = value;
            }
        }
        let baseline = StratPreview {
            method: "rank_average".into(),
            factor_fingerprints,
            input_version_fingerprints,
            signal: SignalValues::new(
                dates.clone(),
                instruments,
                baseline_values,
                baseline_missing,
            )
            .map_err(|e| LabError::Strat(e.into()))?,
            lag_sessions: 1,
            estimated_allocation_bytes: estimate + termination_bytes,
            market: label.source_input_version.market.clone(),
            as_of_micros: label.source_input_version.as_of_micros,
            calendar: StableCalendarLineage {
                source: label.source_input_version.calendar.source_name.clone(),
                market: label.source_input_version.calendar.market.clone(),
                kind: label.source_input_version.calendar.calendar_kind.clone(),
                version: label.source_input_version.calendar.version_code.clone(),
                published_at_micros: label.source_input_version.calendar.published_at_micros,
                rule_schema: label.source_input_version.calendar.rule_schema.clone(),
                content_fingerprint: label
                    .source_input_version
                    .calendar
                    .content_fingerprint
                    .clone(),
            },
        };
        drop((rank_sum, rank_count, zero_reason));
        let mut windows = Vec::with_capacity(windows_count);
        let fit_context_inputs = if std::env::var_os("ALFARS_RESEARCH_CACHE").is_some() {
            Some((
                native_lightgbm_parameters(&training).map_err(LabError::Strat)?,
                &baseline.factor_fingerprints,
                &baseline.input_version_fingerprints,
                &label.deterministic_fingerprint,
                &label.source_input_version,
                &dates,
                &baseline.signal.instruments,
                &row_cells,
            ))
        } else {
            None
        };
        let fit_cache_context = fit_context_inputs
            .as_ref()
            .map(research_stage_cache::key)
            .transpose()?;
        // Preserve full evidence on a held private file and retain only member
        // targets across Dataset construction. Keep f64 until the original
        // per-window predicate/cast, including its failure timing.
        let mut targets = filled(member_rows, f64::NAN)?;
        for (row, &cell) in row_cells.iter().enumerate() {
            if let Some(value) = label.panel.values[cell].filter(|v| v.is_finite()) {
                targets[row] = value;
            }
        }
        let label_spill = LabelSpill::new(&columns, label)?;
        let mut prediction_spill = PredictionSpill::new(&columns)?;
        for start in (inference_start..date_count).step_by(cadence_days) {
            let end = (start + cadence_days).min(date_count);
            let mut training_rows = Vec::new();
            let mut y = Vec::new();
            training_rows
                .try_reserve_exact(day_offsets[start] - day_offsets[fit_start])
                .map_err(resource)?;
            y.try_reserve_exact(day_offsets[start] - day_offsets[fit_start])
                .map_err(resource)?;
            for row in day_offsets[fit_start]..day_offsets[start] {
                let cell = row_cells[row];
                if !has_feature[row] || hard[cell].is_some() {
                    continue;
                }
                if targets[row].is_finite() {
                    let target = targets[row] as f32;
                    if !target.is_finite() {
                        return Err(invalid("label exceeds finite f32 range"));
                    }
                    training_rows.push(row);
                    y.push(target);
                }
            }
            if y.is_empty() {
                return Err(invalid("refit has no observed training rows"));
            }
            eprintln!(
                "LightGBM refit {}/{}: {} training rows; inference {:?} through {:?}",
                windows.len() + 1,
                windows_count,
                y.len(),
                dates[start],
                dates[end - 1]
            );
            let fitted = research_stage_cache::fit(
                &(
                    &fit_cache_context,
                    &training_rows,
                    &y,
                    (day_offsets[start], day_offsets[end]),
                ),
                day_offsets[end] - day_offsets[start],
                features,
                || {
                    fit_native_columns(
                        &training,
                        &columns,
                        &training_rows,
                        &y,
                        day_offsets[start]..day_offsets[end],
                    )
                    .map_err(LabError::Strat)
                },
            )?;
            prediction_spill.append(&fitted.predictions)?;
            windows.push(StratResearchWindow {
                training_start: dates[fit_start].days(),
                training_end: dates[start - 1].days(),
                inference_start: dates[start].days(),
                inference_end: dates[end - 1].days(),
                training_samples: y.len(),
                model_text: String::from_utf8(fitted.model_bytes)
                    .map_err(|e| invalid(e.to_string()))?,
                feature_importance: fitted.feature_importance,
            });
        }
        columns.validate().map_err(LabError::Strat)?;
        drop(targets);
        let label = label_spill.restore()?;
        let mut values = filled(cells, f64::NAN)?;
        let mut missing = filled(cells, Some(MissingReason::Missing))?;
        for cell in inference_start * assets..cells {
            missing[cell] = hard[cell].clone().or(Some(MissingReason::Missing));
        }
        prediction_spill.read(
            day_offsets[date_count] - day_offsets[inference_start],
            |offset, prediction| {
                let row = day_offsets[inference_start] + offset;
                let cell = row_cells[row];
                // Prediction masks remain independent of label availability.
                if has_feature[row] && hard[cell].is_none() {
                    values[cell] = prediction;
                    missing[cell] = None;
                }
            },
        )?;
        let fitted_origin = if matches!(selection, super::ResearchSelection::Catalog(_)) {
            "experimental_unadmitted_catalog"
        } else {
            "admitted_library_research"
        };
        let mut fitted_scores = FittedScores::new(
            &dates[fit_start..inference_start],
            assets,
            "lightgbm",
            fitted_origin,
        )?;
        for (local, cell) in (fit_start * assets..inference_start * assets).enumerate() {
            fitted_scores.missing[local] = hard[cell].clone().or(Some(MissingReason::Missing));
        }
        // Reopen the same first booster only after every Dataset has been
        // released; retain the original IS row order and prediction blocks.
        let predictor =
            alfars_strat::FittedLgbmPredictor::new(windows[0].model_text.as_bytes(), features)
                .map_err(LabError::Strat)?;
        for begin in (day_offsets[fit_start]..day_offsets[inference_start]).step_by(PREDICTION_ROWS)
        {
            let stop = (begin + PREDICTION_ROWS).min(day_offsets[inference_start]);
            let block_rows: Vec<_> = (begin..stop).collect();
            let block = columns.read_rows(&block_rows).map_err(LabError::Strat)?;
            for (offset, prediction) in predictor
                .predict(&block)
                .map_err(LabError::Strat)?
                .into_iter()
                .enumerate()
            {
                let row = begin + offset;
                let cell = row_cells[row];
                let local = cell - fit_start * assets;
                if has_feature[row] && hard[cell].is_none() {
                    fitted_scores.values[local] = prediction;
                    fitted_scores.missing[local] = None;
                }
            }
        }
        let library_selection = match &selection {
            super::ResearchSelection::Admitted(value) => Some(
                serde_json::to_value(&value.summary)
                    .map_err(|e| invalid(format!("library selection json: {e}")))?,
            ),
            super::ResearchSelection::Catalog(_) | super::ResearchSelection::CatalogRoster(_) => {
                None
            }
        };
        let catalog_selection = match &selection {
            super::ResearchSelection::Catalog(value) => Some(
                serde_json::to_value(&value.summary)
                    .map_err(|e| invalid(format!("catalog selection json: {e}")))?,
            ),
            super::ResearchSelection::Admitted(_) | super::ResearchSelection::CatalogRoster(_) => {
                None
            }
        };
        let core_label = factor_label_to_core_evidence(label)?;
        let origin = Arc::new(super::LibraryExecutionOrigin {
            termination_notices,
            selection,
            coverage,
            required_fields: required,
            calculation_window,
            inference_window,
        });
        Ok(StratLgbmResearch::from_legacy_parts(
            fitted_scores,
            baseline,
            library_selection,
            catalog_selection,
            values,
            missing,
            core_label,
            native_lightgbm_parameters(&training).map_err(LabError::Strat)?,
            windows,
            (0..features).map(|i| format!("f{i}")).collect(),
            estimate + termination_bytes,
            Some(origin),
        ))
    }
}
