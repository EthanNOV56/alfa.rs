//! Shared-panel parallel factor matrix evaluation (`run_factor_matrix`).

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

use alfars_contracts::domain_ids::expr::{FactorDirection, FactorId};
use alfars_core::time::Frequency;
use alfars_data::{FieldName, catalog_frequency_label};
use alfars_expr::eval::{EvalEngine, ExprInput, PreparedEvalRequest, scalar_cache_slots};
use alfars_expr::{CheckedExpr, OperatorRegistry, parse_checked_program};

use super::types::{
    FactorMatrixOutcome, FactorMatrixPanelMeta, FactorMatrixRequest, FactorMatrixResource,
    FactorMatrixTimings, FactorMatrixValue, FactorMatrixValueMeta, ValidCandidate, checked_add,
    checked_mul, class_of, direction_label, direction_of, failure, matrix_value_fingerprint,
    panel_bytes, panel_datasets, planned_panel_bytes, reject_label_only_ops, union_field_name,
    union_field_name_count, window_of,
};
use super::universe::{
    build_dynamic_participation_chain, build_inline_universe_plan, compute_primary_row_presence,
    inject_inline_universe_channels, mask_factor_value_by_primary_presence,
    resolve_effective_universe_and_mask_chain,
};
use crate::data::data_env::parse_date;
use crate::data::factor_record::FactorValueRecord;
use crate::data::panel_assembly::{
    FactorPanelAssembly, assemble_factor_panel, factor_direction_expression,
    resolve_factor_panel_inputs_key,
};
use crate::data::panel_lineage::FactorPanelLineage;
use crate::error::LabError;
use crate::factors::cache as factor_cache;
use crate::parallel::{ResearchPool, Workers};
use crate::session::AlfarsLab;

/// Evaluate N checked expressions against one shared panel.
///
/// Request-level validation errors (empty/duplicate keys, mixed frequency,
/// no valid expression, cap refusal, panel/ref assembly failure) are `Err`
/// and produce no values. Expression-level parse/contract/prepare/evaluate/
/// record failures are collected in `failures`; the remaining expressions
/// still run. The caller receives each successful matrix in `emit` and must
/// write/drop it; the core retains only metadata.
pub fn run_factor_matrix(
    lab: &mut AlfarsLab,
    request: &FactorMatrixRequest<'_>,
    emit: &mut dyn FnMut(FactorMatrixValue) -> Result<(), LabError>,
) -> Result<FactorMatrixOutcome, LabError> {
    let started = Instant::now();
    if request.candidates.is_empty() {
        return Err(LabError::Internal(
            "factor matrix requires at least one candidate".into(),
        ));
    }
    for cand in request.candidates {
        reject_label_only_ops(&cand.expression)?;
    }
    if request.max_task_allocation_bytes == 0 {
        return Err(LabError::ResourceLimit {
            detail: "factor matrix max_task_allocation_bytes must be non-zero".into(),
        });
    }
    if request.market != "CN" {
        return Err(LabError::Internal(
            "factor matrix market must be exactly \"CN\"".into(),
        ));
    }
    if !matches!(request.frequency, Frequency::D1 | Frequency::Q1) {
        return Err(LabError::Internal(format!(
            "factor matrix frequency {:?} is not executable (accepts 1d and 1q)",
            request.frequency
        )));
    }
    if lab.data_env().is_none_or(|env| env.has_onboarding_inputs()) {
        return Err(LabError::Internal(
            "factor evaluation requires a configured data environment — construct with \
             AlfarsLab.from_config(toml_path), AlfarsLab.from_parquet(path), or \
             AlfarsLab.from_dataframe(df) (AlfarsLab.from_env() has no bound data sources)"
                .into(),
        ));
    }

    let operators = OperatorRegistry::platform();
    let mut keys = BTreeSet::new();
    let mut valid = Vec::new();
    let mut failures = Vec::new();
    let mut union_fields: Vec<FieldName> = Vec::new();
    let mut union_seen = BTreeSet::new();

    for candidate in request.candidates {
        if candidate.key.trim().is_empty() {
            return Err(LabError::Internal(
                "factor matrix candidate key must be non-empty".into(),
            ));
        }
        if !keys.insert(candidate.key.clone()) {
            return Err(LabError::Internal(format!(
                "factor matrix duplicate candidate key {:?}",
                candidate.key
            )));
        }
        if candidate.name.trim().is_empty() {
            return Err(LabError::Internal(format!(
                "factor matrix candidate {:?} has an empty name",
                candidate.key
            )));
        }
        let direction = match direction_of(candidate) {
            Ok(direction) => direction,
            Err(error) => {
                failures.push(failure(candidate, "validate", format!("{error:?}")));
                continue;
            }
        };
        let base_expr = match parse_checked_program(&candidate.expression, &operators) {
            Ok(expr) => expr,
            Err(error) => {
                failures.push(failure(candidate, "validate", format!("{error:?}")));
                continue;
            }
        };
        if base_expr.root_frequency() != request.frequency {
            failures.push(failure(
                candidate,
                "validate",
                format!(
                    "expression frequency {:?} does not match request frequency {:?}",
                    base_expr.root_frequency(),
                    request.frequency
                ),
            ));
            continue;
        }
        let factor_id = match candidate.factor_id {
            Some(id) => match FactorId::from_persisted(id) {
                Some(fid) => {
                    if let Err(reason) = lab.validate_reserved_factor_id(
                        fid.as_u64(),
                        base_expr.key().0.as_str(),
                        request.market,
                    ) {
                        failures.push(failure(candidate, "validate", reason));
                        continue;
                    }
                    fid
                }
                None => {
                    failures.push(failure(
                        candidate,
                        "validate",
                        "factor id must be non-zero".to_string(),
                    ));
                    continue;
                }
            },
            None => FactorId::unassigned(),
        };
        let checked = match factor_direction_expression(base_expr, direction, &operators) {
            Ok(checked) => checked,
            Err(error) => {
                failures.push(failure(candidate, "validate", format!("{error:?}")));
                continue;
            }
        };
        let expression_key = checked.key().0.clone();
        let referenced_fields = checked.referenced_fields().to_vec();
        if referenced_fields.is_empty() {
            failures.push(failure(
                candidate,
                "validate",
                "expression references no panel fields".to_string(),
            ));
            continue;
        }
        for field in &referenced_fields {
            let name = union_field_name(field);
            if union_seen.insert(name) {
                union_fields.push(field.clone());
            }
        }
        valid.push(ValidCandidate {
            candidate: candidate.clone(),
            factor_id,
            checked,
            direction,
            normalization: if direction == FactorDirection::Reverse {
                "neg(expr)".to_string()
            } else {
                String::new()
            },
            expression_key,
            referenced_fields,
            raw_cache_key: None,
        });
    }

    if valid.is_empty() {
        let details = failures
            .iter()
            .map(|failure| format!("{} [{}]: {}", failure.key, failure.stage, failure.message))
            .collect::<Vec<_>>()
            .join("; ");
        return Err(LabError::Internal(format!(
            "factor matrix has no valid expressions ({} validation failure(s)): {details}",
            failures.len()
        )));
    }
    // Resolve dynamic field-mask universes (defined via `lab.universe.from_field`
    // or cascading `lab.universe.register(UniverseSpec(...))`) and/or explicit
    // `request.mask` predicate so `ts_*` runs on full continuous history while
    // `cs_*` and output scoping restrict to active parent/child mask cells.
    let (effective_universe, mask_step_specs) =
        resolve_effective_universe_and_mask_chain(lab, request.universe, request.mask);
    let mut mask_steps: Vec<(String, String, CheckedExpr)> =
        Vec::with_capacity(mask_step_specs.len());
    for (step_label, mask_src) in mask_step_specs {
        let parsed = parse_checked_program(&mask_src, &operators).map_err(|error| {
            LabError::Internal(format!(
                "mask expression {mask_src:?} parse failed: {error:?}"
            ))
        })?;
        if parsed.root_frequency() != request.frequency {
            return Err(LabError::Internal(format!(
                "mask expression frequency {:?} does not match request frequency {:?}",
                parsed.root_frequency(),
                request.frequency
            )));
        }
        for field in parsed.referenced_fields() {
            let name = union_field_name(field);
            if union_seen.insert(name) {
                union_fields.push(field.clone());
            }
        }
        mask_steps.push((step_label, mask_src, parsed));
    }

    union_fields.sort_by(|left, right| left.as_str().cmp(right.as_str()));
    union_fields.dedup_by(|left, right| left.as_str() == right.as_str());

    let inline_plan =
        build_inline_universe_plan(lab, &union_fields, request.frequency, &operators)?;
    if !inline_plan.is_empty() {
        for cand in &mut valid {
            cand.referenced_fields = inline_plan.expand_fields(&cand.referenced_fields);
        }
        union_fields = inline_plan.physical_union_fields.clone();
    }

    let research_ctx = lab.research_ctx().ok_or_else(|| {
        LabError::Internal("factor matrix requires set_cutoff (research epoch)".into())
    })?;
    let refs_started = Instant::now();
    let mut refs =
        lab.factor_run_data_refs_for_fields(&union_fields, request.frequency, effective_universe)?;
    let refs_seconds = refs_started.elapsed().as_secs_f64();

    let (window_start, window_end) = window_of(&refs)?;
    let window_start_date = parse_date(&window_start)?;
    let window_end_date = parse_date(&window_end)?;
    let window = alfars_core::time::DateRange::new(window_start_date, window_end_date)
        .ok_or_else(|| LabError::Internal("factor matrix window start > end".into()))?;

    let cutoff_micros = match research_ctx.cutoff() {
        alfars_core::time::ResearchCutoff::Instant(ts) => ts.micros(),
        alfars_core::time::ResearchCutoff::Date(td) => {
            td.days().saturating_add(1).saturating_mul(86_400_000_000)
        }
    };

    // Optional content-addressed raw factor disk cache lookup BEFORE any
    // Pool materialization or panel assembly. When an explicit dynamic mask or
    // inline universe predicate is supplied, skip unmasked cache lookup so
    // masked/universe-conditioned values never collide with stale caches.
    let mut cached_values: Vec<FactorMatrixValueMeta> = Vec::new();
    let mut emitted_retained_bytes: u64 = 0;
    if let Some(cache_dir) = request.cache_dir
        && mask_steps.is_empty()
        && inline_plan.is_empty()
    {
        let mut misses: Vec<ValidCandidate> = Vec::with_capacity(valid.len());
        let orig_valid_len = valid.len();
        for mut cand in valid {
            let key = factor_cache::compute_raw_factor_cache_key(
                lab,
                &cand.expression_key,
                &cand.candidate.expression,
                direction_label(cand.direction),
                &cand.normalization,
                cand.factor_id.as_u64(),
                request.market,
                request.frequency,
                window,
                cutoff_micros,
                &refs,
                &cand.referenced_fields,
                request.max_threads,
            )?;
            if let Some(ref cache_key) = key {
                let path = factor_cache::cache_file_path(cache_dir, "raw", cache_key);
                if path.exists() {
                    let mut live_bytes = lab
                        .data_env()
                        .map_or(0, |e| e.pool.retained_data_bytes())
                        .saturating_add(lab.retained_session_cache_bytes())
                        .saturating_add(request.caller_retained_bytes)
                        .saturating_add(emitted_retained_bytes);
                    if live_bytes >= request.max_task_allocation_bytes
                        && (lab.market_cache().is_some() || lab.postprocess_cache().is_some())
                    {
                        lab.evict_market_cache();
                        lab.evict_postprocess_cache();
                        live_bytes = lab
                            .data_env()
                            .map_or(0, |e| e.pool.retained_data_bytes())
                            .saturating_add(lab.retained_session_cache_bytes())
                            .saturating_add(request.caller_retained_bytes)
                            .saturating_add(emitted_retained_bytes);
                    }
                    let record = factor_cache::read_cached_factor(
                        &path,
                        cache_key,
                        request.max_task_allocation_bytes,
                        live_bytes,
                    )?;
                    let record_heap = record.estimated_heap_bytes();
                    if live_bytes.saturating_add(record_heap) > request.max_task_allocation_bytes {
                        return Err(LabError::ResourceLimit {
                            detail: format!(
                                "factor matrix cached output requires {} bytes (live {live_bytes} + record {record_heap}) > max_task_allocation_bytes ({})",
                                live_bytes.saturating_add(record_heap),
                                request.max_task_allocation_bytes
                            ),
                        });
                    }
                    emitted_retained_bytes = emitted_retained_bytes.saturating_add(record_heap);
                    let meta = FactorMatrixValueMeta {
                        key: cand.candidate.key.clone(),
                        aliases: cand.candidate.aliases.clone(),
                        name: cand.candidate.name.clone(),
                        expression: cand.candidate.expression.clone(),
                        direction: direction_label(cand.direction).to_string(),
                        normalization: cand.normalization.clone(),
                        class: class_of(&cand.candidate, &cand.checked),
                        factor_id: cand.factor_id.as_u64(),
                        frequency_code: record.frequency_code().to_string(),
                        lag_sessions: record.lag_sessions(),
                        expression_key: cand.expression_key.clone(),
                        input_version_fingerprint: record.input_version().fingerprint.clone(),
                        stable_input_version_fingerprint: record
                            .stable_input_version()
                            .fingerprint
                            .clone(),
                        factor_value_fingerprint: record.raw_factor_fingerprint().to_string(),
                        matrix_value_fingerprint: matrix_value_fingerprint(
                            &record,
                            &refs,
                            &cand.referenced_fields,
                            cand.expression_key.as_str(),
                            direction_label(cand.direction),
                            request.market,
                        )?,
                        factor_run_equivalent_fingerprint: record
                            .deterministic_fingerprint()
                            .to_string(),
                        panel_fingerprint: record.input_version().fingerprint.clone(),
                        mask_fingerprint: record.mask_fingerprint(),
                        datasets: record.datasets(),
                        dates: record.dates().len(),
                        instruments: record.instruments().len(),
                        finite_cells: record
                            .values()
                            .iter()
                            .filter(|value| value.is_some())
                            .count(),
                        eval_seconds: 0.0,
                        record_seconds: 0.0,
                    };
                    emit(FactorMatrixValue {
                        meta: meta.clone(),
                        record,
                    })?;
                    cached_values.push(meta);
                    continue;
                }
            }
            cand.raw_cache_key = key;
            misses.push(cand);
        }
        if misses.is_empty() {
            let first = cached_values.first();
            let retained_now = lab
                .data_env()
                .map_or(0, |e| e.pool.retained_data_bytes())
                .saturating_add(lab.retained_session_cache_bytes());
            let total_seconds = started.elapsed().as_secs_f64();
            return Ok(FactorMatrixOutcome {
                panel: FactorMatrixPanelMeta {
                    panel_fingerprint: first
                        .map(|m| m.panel_fingerprint.clone())
                        .unwrap_or_default(),
                    mask_fingerprint: first.and_then(|m| m.mask_fingerprint.clone()),
                    field_union: union_fields
                        .iter()
                        .map(|f| f.as_str().to_string())
                        .collect(),
                    dates: first.map_or(0, |m| m.dates),
                    instruments: first.map_or(0, |m| m.instruments),
                    datasets: first.map(|m| m.datasets.clone()).unwrap_or_default(),
                    as_of_micros: cutoff_micros,
                    frequency_code: catalog_frequency_label(request.frequency).to_string(),
                    window: [window_start, window_end],
                    assembly_seconds: 0.0,
                    panel_bytes: 0,
                },
                values: cached_values,
                failures,
                resource: FactorMatrixResource {
                    max_task_allocation_bytes: request.max_task_allocation_bytes,
                    retained_data_bytes: retained_now,
                    panel_bytes: 0,
                    assembly_transient_bytes: 0,
                    eval_scratch_bytes: 0,
                    output_bytes: 0,
                    fixed_slack_bytes: 0,
                    planned_peak_bytes: retained_now,
                    peak_bytes: retained_now,
                },
                timings: FactorMatrixTimings {
                    refs_seconds,
                    data_seconds: 0.0,
                    panel_seconds: 0.0,
                    assembly_seconds: 0.0,
                    eval_seconds: 0.0,
                    record_seconds: 0.0,
                    write_seconds: 0.0,
                    total_seconds,
                },
            });
        }
        if misses.len() < orig_valid_len {
            let mut narrowed_seen = BTreeSet::new();
            let mut narrowed_fields: Vec<FieldName> = Vec::new();
            for cand in &misses {
                for field in &cand.referenced_fields {
                    let name = union_field_name(field);
                    if narrowed_seen.insert(name) {
                        narrowed_fields.push(field.clone());
                    }
                }
            }
            narrowed_fields.sort_by(|left, right| left.as_str().cmp(right.as_str()));
            narrowed_fields.dedup_by(|left, right| left.as_str() == right.as_str());
            union_fields = narrowed_fields;
            refs = lab.factor_run_data_refs_for_fields(
                &union_fields,
                request.frequency,
                request.universe,
            )?;
        }
        valid = misses;
    }

    let env = lab.data_env().ok_or_else(|| {
        LabError::Internal("factor matrix requires a config-assembled data environment".into())
    })?;
    let calendar = env
        .env
        .bound_calendar()
        .map_err(|error| LabError::Internal(format!("factor matrix calendar: {error:?}")))?;
    let date_count = calendar.semantics().trading_days_in(window).len() as u64;
    let instrument_count = refs
        .inputs
        .iter()
        .map(|input| input.pool.instrument.as_str())
        .collect::<BTreeSet<_>>()
        .len() as u64;
    if date_count == 0 || instrument_count == 0 {
        return Err(LabError::Internal(
            "factor matrix panel group has an empty date/instrument axis".into(),
        ));
    }
    let field_count = union_field_name_count(&union_fields) as u64;
    let cells = checked_mul(date_count, instrument_count, "panel cells")?;
    let panel_plan = planned_panel_bytes(date_count, instrument_count, field_count)?;
    let assembly_transient = checked_mul(panel_plan, 2, "assembly transient")?;
    let live_slots_of = |checked: &CheckedExpr| -> u64 {
        let unique = checked.structural().unique_nodes().max(1);
        scalar_cache_slots(checked)
            .map(|peak| peak.max(1).saturating_add(1).min(unique))
            .unwrap_or(unique) as u64
    };
    let min_slots = valid
        .iter()
        .map(|candidate| live_slots_of(&candidate.checked))
        .min()
        .unwrap_or(1);
    let max_slots = valid
        .iter()
        .map(|candidate| live_slots_of(&candidate.checked))
        .max()
        .unwrap_or(1);
    let min_eval_scratch = checked_add(
        checked_mul(
            checked_mul(cells, min_slots.max(1), "eval cells")?,
            8,
            "eval scratch",
        )?,
        4 * 1024 * 1024,
        "eval scratch",
    )?;
    let max_eval_scratch = checked_add(
        checked_mul(
            checked_mul(cells, max_slots.max(1), "eval cells")?,
            8,
            "eval scratch",
        )?,
        4 * 1024 * 1024,
        "eval scratch",
    )?;
    let output_bytes = checked_mul(cells, 9, "output")?;
    let fixed_slack = 64 * 1024 * 1024;
    let caller_plus_emitted = request
        .caller_retained_bytes
        .saturating_add(emitted_retained_bytes);
    let pool_retained_before = env
        .pool
        .retained_data_bytes()
        .saturating_add(caller_plus_emitted);
    let mut session_retained_before = lab.retained_session_cache_bytes();
    let tentative_base = pool_retained_before
        .saturating_add(session_retained_before)
        .saturating_add(assembly_transient)
        .saturating_add(output_bytes)
        .saturating_add(fixed_slack);
    if tentative_base > request.max_task_allocation_bytes
        && (lab.market_cache().is_some() || lab.postprocess_cache().is_some())
    {
        // Evict session market/postprocess caches proactively when factor assembly needs headroom.
        lab.evict_market_cache();
        lab.evict_postprocess_cache();
        session_retained_before = lab.retained_session_cache_bytes();
    }
    let retained_before = pool_retained_before
        .checked_add(session_retained_before)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "factor matrix retained bytes overflow".into(),
        })?;
    let base_peak = retained_before
        .checked_add(assembly_transient)
        .and_then(|value| value.checked_add(output_bytes))
        .and_then(|value| value.checked_add(fixed_slack))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "factor matrix base peak overflow".into(),
        })?;
    // A single pathological expression must fail its own cap check, not reject
    // the whole matrix batch. The base (panel + assembly) must fit; each
    // expression's scratch is checked individually before evaluation.
    if base_peak > request.max_task_allocation_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "factor matrix base peak {base_peak} bytes exceeds max_task_allocation_bytes {} (retained Data {retained_before}, panel plan {panel_plan}, assembly transient {assembly_transient}, output {output_bytes}, slack {fixed_slack})",
                request.max_task_allocation_bytes
            ),
        });
    }
    let planned_peak =
        base_peak
            .checked_add(max_eval_scratch)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "factor matrix planned peak overflow".into(),
            })?;

    let data_started = Instant::now();
    let resolved = {
        let (env_mut, audit_mut) = lab
            .data_env_and_audit_mut("factor matrix requires a config-assembled data environment")?;
        resolve_factor_panel_inputs_key(
            env_mut,
            &refs,
            &union_fields,
            request.frequency,
            audit_mut,
            "factor-matrix",
            research_ctx,
            Some(request.max_task_allocation_bytes),
            true,
            request.max_threads,
        )?
    };
    let data_seconds = data_started.elapsed().as_secs_f64();
    let mut retained_after_probe = lab
        .data_env()
        .map(|env| env.pool.retained_data_bytes())
        .unwrap_or(0)
        .saturating_add(lab.retained_session_cache_bytes())
        .saturating_add(caller_plus_emitted);
    let mut pre_panel_peak = retained_after_probe
        .checked_add(assembly_transient)
        .and_then(|value| value.checked_add(min_eval_scratch))
        .and_then(|value| value.checked_add(output_bytes))
        .and_then(|value| value.checked_add(fixed_slack))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "factor matrix pre-panel peak overflow".into(),
        })?;
    if pre_panel_peak > request.max_task_allocation_bytes
        && (lab.market_cache().is_some() || lab.postprocess_cache().is_some())
    {
        lab.evict_market_cache();
        lab.evict_postprocess_cache();
        retained_after_probe = lab
            .data_env()
            .map(|env| env.pool.retained_data_bytes())
            .unwrap_or(0)
            .saturating_add(lab.retained_session_cache_bytes());
        pre_panel_peak = retained_after_probe
            .checked_add(assembly_transient)
            .and_then(|value| value.checked_add(min_eval_scratch))
            .and_then(|value| value.checked_add(output_bytes))
            .and_then(|value| value.checked_add(fixed_slack))
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "factor matrix pre-panel peak overflow".into(),
            })?;
    }
    if pre_panel_peak > request.max_task_allocation_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "factor matrix pre-panel peak {pre_panel_peak} bytes exceeds max_task_allocation_bytes {} after Data materialization (retained {retained_after_probe})",
                request.max_task_allocation_bytes
            ),
        });
    }
    let panel_budget = request
        .max_task_allocation_bytes
        .checked_sub(
            retained_after_probe
                .checked_add(min_eval_scratch)
                .and_then(|value| value.checked_add(output_bytes))
                .and_then(|value| value.checked_add(fixed_slack))
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "factor matrix panel budget overflow".into(),
                })?,
        )
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "factor matrix has no panel budget after retained Data".into(),
        })?;
    let panel_started = Instant::now();
    let assembly = {
        let env_mut = lab.data_env_mut().ok_or_else(|| {
            LabError::Internal("factor matrix requires a config-assembled data environment".into())
        })?;
        assemble_factor_panel(
            env_mut,
            &refs,
            resolved,
            request.market,
            request.frequency,
            research_ctx,
            Some(panel_budget),
        )?
    };
    let panel_seconds = panel_started.elapsed().as_secs_f64();
    let assembly_seconds = data_seconds + panel_seconds;
    let FactorPanelAssembly {
        panel,
        mut participation,
        window: assembled_window,
        ..
    } = assembly;
    let calendar_days = lab.full_trading_calendar_days();
    let primary_present = compute_primary_row_presence(
        lab,
        &panel,
        request.frequency,
        request.market,
        research_ctx,
        Some(panel_budget),
    )?;
    let engine = EvalEngine::new(&operators);
    let shared = inject_inline_universe_channels(
        panel,
        &inline_plan,
        request.market,
        &operators,
        &engine,
        participation.as_ref(),
        calendar_days.as_ref(),
    )?;
    if !mask_steps.is_empty() {
        participation = Some(build_dynamic_participation_chain(
            &shared,
            &mask_steps,
            request.market,
            &operators,
            &engine,
            participation,
            calendar_days.as_ref(),
        )?);
    }
    let ExprInput::Panel(panel_ref) = &shared[0] else {
        return Err(LabError::Internal(
            "shared factor matrix input missing primary panel".into(),
        ));
    };
    let panel_fingerprint = panel_ref.version().fingerprint().to_string();
    let mask_fingerprint = participation
        .as_ref()
        .map(|mask| mask.fingerprint.clone())
        .or_else(|| refs.mask.as_ref().map(|mask| mask.fingerprint.clone()));
    let panel_actual = panel_bytes(panel_ref)?;
    let retained_after = lab
        .data_env()
        .map(|env| env.pool.retained_data_bytes())
        .unwrap_or(0)
        .saturating_add(lab.retained_session_cache_bytes())
        .saturating_add(caller_plus_emitted);
    let peak_check = retained_after
        .checked_add(panel_actual)
        .and_then(|value| value.checked_add(min_eval_scratch))
        .and_then(|value| value.checked_add(output_bytes))
        .and_then(|value| value.checked_add(fixed_slack))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "factor matrix peak accounting overflow".into(),
        })?;
    if peak_check > request.max_task_allocation_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "factor matrix assembled peak {peak_check} bytes exceeds max_task_allocation_bytes {} (retained {retained_after}, panel {panel_actual})",
                request.max_task_allocation_bytes
            ),
        });
    }
    // Group-level Inf hygiene: the shared union panel is one input carrier,
    // so an infinite cell fails the group before any expression can be
    // attributed a misleading evaluation error. This is the same
    // fail-closed posture as EvalEngine::entry_hygiene, just attributed to
    // the panel rather than to an arbitrary expression.
    for field in panel_ref.fields() {
        let values = panel_ref.field_values(field).map_err(|error| {
            LabError::Internal(format!(
                "factor matrix panel field {:?}: {error:?}",
                field.as_str()
            ))
        })?;
        if values.iter().any(|value| value.is_infinite()) {
            return Err(LabError::Internal(format!(
                "factor matrix union panel contains Inf in field {:?}",
                field.as_str()
            )));
        }
    }
    let datasets = panel_datasets(lab, panel_ref)?;
    let panel_meta = FactorMatrixPanelMeta {
        panel_fingerprint,
        mask_fingerprint,
        field_union: panel_ref
            .fields()
            .iter()
            .map(|field| field.as_str().to_string())
            .collect(),
        dates: panel_ref.dates().len(),
        instruments: panel_ref.instruments().len(),
        datasets,
        as_of_micros: panel_ref.version().as_of().micros(),
        frequency_code: catalog_frequency_label(request.frequency).to_string(),
        window: [
            chrono::NaiveDate::try_from(assembled_window.start())
                .map_err(|e| LabError::Internal(format!("factor matrix invalid start date: {e}")))?
                .format("%Y-%m-%d")
                .to_string(),
            chrono::NaiveDate::try_from(assembled_window.end())
                .map_err(|e| LabError::Internal(format!("factor matrix invalid end date: {e}")))?
                .format("%Y-%m-%d")
                .to_string(),
        ],
        assembly_seconds,
        panel_bytes: panel_actual,
    };

    let mut values = Vec::new();
    let mut eval_seconds_total = 0.0;
    let mut record_seconds_total = 0.0;
    let mut max_scratch = 0_u64;

    struct AdmittedCandidate {
        candidate: ValidCandidate,
        prepared: PreparedEvalRequest,
        scratch: u64,
    }
    let shared_eval_base = retained_after
        .checked_add(panel_actual)
        .and_then(|value| value.checked_add(fixed_slack))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "factor matrix shared eval base overflow".into(),
        })?;
    let mut admitted: Vec<AdmittedCandidate> = Vec::with_capacity(valid.len());
    for candidate in valid {
        let prepared = match PreparedEvalRequest::new_shared(
            candidate.factor_id.clone(),
            candidate.checked.clone(),
            Arc::clone(&shared),
            request.market.to_string(),
            None,
            participation.clone(),
            &operators,
        ) {
            Ok(prepared) => prepared.with_calendar_days(calendar_days.clone()),
            Err(error) => {
                failures.push(failure(
                    &candidate.candidate,
                    "prepare",
                    format!("{error:?}"),
                ));
                continue;
            }
        };
        let scratch = match engine.estimate_memory(&prepared) {
            Ok(scratch) => scratch as u64,
            Err(error) => {
                failures.push(failure(
                    &candidate.candidate,
                    "prepare",
                    format!("{error:?}"),
                ));
                continue;
            }
        };
        let expression_peak = shared_eval_base
            .checked_add(scratch)
            .and_then(|value| value.checked_add(output_bytes))
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "factor matrix expression peak overflow".into(),
            })?;
        if expression_peak > request.max_task_allocation_bytes {
            failures.push(failure(
                &candidate.candidate,
                "cap",
                format!(
                    "expression peak {expression_peak} exceeds max_task_allocation_bytes {}",
                    request.max_task_allocation_bytes
                ),
            ));
            continue;
        }
        max_scratch = max_scratch.max(scratch);
        admitted.push(AdmittedCandidate {
            candidate,
            prepared,
            scratch,
        });
    }

    if !admitted.is_empty() {
        let job_costs: Vec<Result<u64, LabError>> = admitted
            .iter()
            .map(|item| {
                item.scratch
                    .checked_add(output_bytes)
                    .ok_or_else(|| LabError::ResourceLimit {
                        detail: "factor matrix job cost overflow".into(),
                    })
            })
            .collect();
        let max_job_cost = job_costs
            .iter()
            .filter_map(|r| r.as_ref().ok().copied())
            .max()
            .unwrap_or(0);
        let mut workers =
            Workers::resolve(request.max_threads, true)?.capped(admitted.len().max(1));
        // Ensure even the heaviest admitted job fits alongside worker stacks;
        // single-candidate requests keep workers=1 with zero pool spawn cost.
        while workers.count() > 1 {
            let needed = shared_eval_base
                .saturating_add(workers.overhead()?)
                .saturating_add(max_job_cost);
            if needed <= request.max_task_allocation_bytes {
                break;
            }
            workers = workers.capped(workers.count() - 1);
        }
        let pool = ResearchPool::new(workers, shared_eval_base, request.max_task_allocation_bytes)?;
        let registry = &lab
            .data_env()
            .ok_or_else(|| {
                LabError::Internal(
                    "factor matrix requires a config-assembled data environment".into(),
                )
            })?
            .env
            .registry;

        enum WorkerOutcome {
            EvalErr {
                eval_seconds: f64,
                message: String,
            },
            RecordErr {
                eval_seconds: f64,
                record_seconds: f64,
                message: String,
            },
            Ready {
                eval_seconds: f64,
                record_seconds: f64,
                record: Box<FactorValueRecord>,
                meta: Box<FactorMatrixValueMeta>,
            },
        }
        let panel_fp_shared = &panel_meta.panel_fingerprint;
        let market_shared = request.market;
        let frequency_shared = request.frequency;
        let refs_shared = &refs;
        let primary_present_ref = primary_present.as_deref();

        pool.stream(
            &job_costs,
            |idx, _grant| {
                let candidate = &admitted[idx].candidate;
                let eval_started = Instant::now();
                let eval_res = engine.evaluate_batch(&admitted[idx].prepared);
                let eval_seconds = eval_started.elapsed().as_secs_f64();
                let mut value = match eval_res {
                    Ok(value) => value,
                    Err(error) => {
                        return Ok(WorkerOutcome::EvalErr {
                            eval_seconds,
                            message: format!("{error:?}"),
                        });
                    }
                };
                if let Some(present) = primary_present_ref {
                    match mask_factor_value_by_primary_presence(&value, present) {
                        Ok(Some(masked)) => value = masked,
                        Ok(None) => {}
                        Err(error) => {
                            return Ok(WorkerOutcome::RecordErr {
                                eval_seconds,
                                record_seconds: 0.0,
                                message: format!("{error}"),
                            });
                        }
                    }
                }
                // Run per-expression version projection, 1-session lag, record
                // fingerprinting, and matrix metadata construction in parallel
                // inside the worker pool instead of serially on the main thread.
                let record_started = Instant::now();
                let wrapped = (|| -> Result<(FactorValueRecord, FactorMatrixValueMeta), LabError> {
                    let projected_version = value
                        .input_version()
                        .project_for_fields(
                            &candidate.referenced_fields,
                            value.dates(),
                            value.instruments(),
                            registry,
                        )
                        .map_err(|error| {
                            LabError::Internal(format!(
                                "factor matrix per-expression PanelVersion projection failed: {error:?}"
                            ))
                        })?;
                    value
                        .rebind_projected_input_version(projected_version)
                        .map_err(|error| {
                            LabError::Internal(format!(
                                "factor matrix projected FactorValue binding failed: {error:?}"
                            ))
                        })?;
                    let wire = FactorPanelLineage::from_runtime(
                        value.input_version(),
                        value.dates(),
                        value.instruments(),
                        registry,
                        catalog_frequency_label(frequency_shared),
                        value.mask_fingerprint(),
                        None,
                    )
                    .map_err(|error| {
                        LabError::Internal(format!(
                            "factor matrix stable panel-version projection failed: {error:?}"
                        ))
                    })?;
                    let record = FactorValueRecord::from_value(
                        &value,
                        wire,
                        registry,
                        direction_label(candidate.direction).to_string(),
                        candidate.candidate.expression.clone(),
                        candidate.normalization.clone(),
                        None,
                    )
                    .map_err(|error| {
                        LabError::Internal(format!("factor matrix value record invalid: {error:?}"))
                    })?;
                    let record_seconds = record_started.elapsed().as_secs_f64();
                    let mfp = matrix_value_fingerprint(
                        &record,
                        refs_shared,
                        &candidate.referenced_fields,
                        candidate.expression_key.as_str(),
                        direction_label(candidate.direction),
                        market_shared,
                    )?;
                    let finite_cells = record
                        .values()
                        .iter()
                        .filter(|v| v.is_some())
                        .count();
                    let meta = FactorMatrixValueMeta {
                        key: candidate.candidate.key.clone(),
                        aliases: candidate.candidate.aliases.clone(),
                        name: candidate.candidate.name.clone(),
                        expression: candidate.candidate.expression.clone(),
                        direction: direction_label(candidate.direction).to_string(),
                        normalization: candidate.normalization.clone(),
                        class: class_of(&candidate.candidate, &candidate.checked),
                        factor_id: candidate.factor_id.as_u64(),
                        frequency_code: record.frequency_code().to_string(),
                        lag_sessions: record.lag_sessions(),
                        expression_key: candidate.expression_key.clone(),
                        input_version_fingerprint: record.input_version().fingerprint.clone(),
                        stable_input_version_fingerprint: record
                            .stable_input_version()
                            .fingerprint
                            .clone(),
                        factor_value_fingerprint: value.instance_fingerprint().to_string(),
                        matrix_value_fingerprint: mfp,
                        factor_run_equivalent_fingerprint: record
                            .deterministic_fingerprint()
                            .to_string(),
                        panel_fingerprint: panel_fp_shared.clone(),
                        mask_fingerprint: record.mask_fingerprint(),
                        datasets: record.datasets(),
                        dates: record.dates().len(),
                        instruments: record.instruments().len(),
                        finite_cells,
                        eval_seconds,
                        record_seconds,
                    };
                    Ok((record, meta))
                })();
                match wrapped {
                    Ok((record, meta)) => Ok(WorkerOutcome::Ready {
                        eval_seconds,
                        record_seconds: meta.record_seconds,
                        record: Box::new(record),
                        meta: Box::new(meta),
                    }),
                    Err(error) => Ok(WorkerOutcome::RecordErr {
                        eval_seconds,
                        record_seconds: record_started.elapsed().as_secs_f64(),
                        message: format!("{error}"),
                    }),
                }
            },
            |idx, outcome| {
                let candidate = &admitted[idx].candidate;
                match outcome {
                    WorkerOutcome::EvalErr {
                        eval_seconds,
                        message,
                    } => {
                        eval_seconds_total += eval_seconds;
                        failures.push(failure(&candidate.candidate, "evaluate", message));
                    }
                    WorkerOutcome::RecordErr {
                        eval_seconds,
                        record_seconds,
                        message,
                    } => {
                        eval_seconds_total += eval_seconds;
                        record_seconds_total += record_seconds;
                        failures.push(failure(&candidate.candidate, "record", message));
                    }
                    WorkerOutcome::Ready {
                        eval_seconds,
                        record_seconds,
                        record,
                        meta,
                    } => {
                        eval_seconds_total += eval_seconds;
                        record_seconds_total += record_seconds;
                        if let Some(cache_dir) = request.cache_dir
                            && let Some(cache_key) = candidate.raw_cache_key.as_deref()
                        {
                            let path = factor_cache::cache_file_path(cache_dir, "raw", cache_key);
                            factor_cache::write_cached_factor(&path, cache_key, &record, None)?;
                        }
                        emit(FactorMatrixValue {
                            meta: (*meta).clone(),
                            record: *record,
                        })?;
                        values.push(*meta);
                    }
                }
                Ok(())
            },
        )?;
    }
    let peak_bytes = retained_after
        .checked_add(panel_actual)
        .and_then(|value| value.checked_add(max_scratch.max(output_bytes)))
        .and_then(|value| value.checked_add(fixed_slack))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "factor matrix observed peak overflow".into(),
        })?;
    let total_seconds = started.elapsed().as_secs_f64();
    let timings = FactorMatrixTimings {
        refs_seconds,
        data_seconds,
        panel_seconds,
        assembly_seconds,
        eval_seconds: eval_seconds_total,
        record_seconds: record_seconds_total,
        write_seconds: 0.0,
        total_seconds,
    };
    let mut all_values = cached_values;
    all_values.extend(values);
    Ok(FactorMatrixOutcome {
        panel: panel_meta,
        values: all_values,
        failures,
        resource: FactorMatrixResource {
            max_task_allocation_bytes: request.max_task_allocation_bytes,
            retained_data_bytes: retained_after.max(retained_before),
            panel_bytes: panel_actual,
            assembly_transient_bytes: assembly_transient,
            eval_scratch_bytes: max_scratch,
            output_bytes,
            fixed_slack_bytes: fixed_slack,
            planned_peak_bytes: planned_peak,
            peak_bytes,
        },
        timings,
    })
}
