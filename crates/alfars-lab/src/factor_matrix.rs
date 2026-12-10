//! Research-only factor matrix (plan option C0): one shared `Panel`, N
//! checked expressions.
//!
//! This module is deliberately internal. It adds no `TaskKind`, `Report`,
//! PyClass, pyi/`__all__`, `FactorSet`, Cargo feature or frozen-doc surface.
//! The factor-sweep research workspace drives it through the `#[cfg(test)]`
//! harness at the bottom (a `cargo test --lib` ignored test), so the core can
//! stay `pub`.
//!
//! The path reuses the frozen `FactorRun` seams, not a parallel evaluator:
//! `AlfarsLab::factor_run_data_refs_for_fields` injects the union field refs
//! once, `resolve_factor_panel_inputs` performs the ordinary ref validation
//! and one-probe-per-dataset materialization, `assemble_factor_panel`
//! assembles the single panel/participation carrier, and each expression is
//! then evaluated through the CR-190 shared-input
//! `PreparedEvalRequest::new_shared` path. Values are published through
//! `FactorValueRecord::from_value`, so the D1 lag / Q1 no-lag semantics are
//! the same code as `FactorRun`.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_contracts::domain_ids::expr::FactorId;
use alfars_core::time::Frequency;
use alfars_data::legacy::research::StablePanelVersion;
use alfars_data::{FieldName, Panel, catalog_frequency_label};
use alfars_expr::eval::{
    EvalEngine, ExprInput, Participation, PreparedEvalRequest, scalar_cache_slots,
};
use alfars_expr::{CheckedExpr, OperatorRegistry, parse_checked_program};

use super::error::LabError;
use super::factor_cache;
use super::records::FactorValueRecord;
use super::scheduler;
use super::strat_lgbm_research::parallel::{ResearchPool, Workers};

/// One expression in a matrix request. `factor_id` is the process-local
/// reservation id when the driver reserved the candidate; it never enters a
/// cohort-independent value identity (the lib already treats local ids as
/// process-local).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorMatrixCandidate {
    pub key: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    pub name: String,
    pub expression: String,
    #[serde(default = "default_direction")]
    pub direction: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factor_id: Option<u64>,
}

fn default_direction() -> String {
    "long".to_string()
}

fn direction_label(direction: FactorDirection) -> &'static str {
    match direction {
        FactorDirection::Long => "long",
        FactorDirection::Reverse => "reverse",
    }
}

/// The request-level group key: one panel per `(window, universe, frequency,
/// dataset field union)`. Mixed frequency is a group validation error; the
/// sweep must split it into separate requests.
pub struct FactorMatrixRequest<'a> {
    pub universe: Option<&'a str>,
    /// Optional dynamic per-(date, symbol) PIT universe mask (field name or
    /// Expr DSL predicate, e.g. `"u2_q85"` or `"and(u1_hard, gt(cb_amount, 0))"`).
    /// Pure `ts_*` operators still read continuous history while `cs_*` and
    /// output scoping restrict to `mask == True` cells (`NotInUniverse` otherwise).
    pub mask: Option<&'a str>,
    pub frequency: Frequency,
    pub market: &'a str,
    pub candidates: &'a [FactorMatrixCandidate],
    pub max_task_allocation_bytes: u64,
    pub max_threads: Option<usize>,
    pub cache_dir: Option<&'a Path>,
    /// Bytes already retained by the caller (e.g. Python `factors_dict` across
    /// `eval_many` chunks when `on_result=None`), added to live memory accounting.
    pub caller_retained_bytes: u64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FactorMatrixPanelMeta {
    pub panel_fingerprint: String,
    pub mask_fingerprint: Option<String>,
    pub field_union: Vec<String>,
    pub dates: usize,
    pub instruments: usize,
    pub datasets: Vec<String>,
    pub as_of_micros: u64,
    pub frequency_code: String,
    pub window: [String; 2],
    pub assembly_seconds: f64,
    pub panel_bytes: u64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FactorMatrixValueMeta {
    pub key: String,
    pub aliases: Vec<String>,
    pub name: String,
    pub expression: String,
    pub direction: String,
    pub normalization: String,
    pub class: String,
    pub factor_id: u64,
    pub frequency_code: String,
    pub lag_sessions: u8,
    pub expression_key: String,
    pub input_version_fingerprint: String,
    pub stable_input_version_fingerprint: String,
    pub factor_value_fingerprint: String,
    /// Cohort-independent identity: canonical expression/direction/market,
    /// the source versions of only the datasets this expression reads, the
    /// calendar lineage, the participation-mask fingerprint and the canonical
    /// published full-matrix bytes. Unlike `factor_run_equivalent_fingerprint`
    /// it is stable across different union field sets/cohorts.
    pub matrix_value_fingerprint: String,
    /// The exact `FactorValueRecord` deterministic fingerprint (cohort/
    /// input-panel dependent: it includes the union `PanelVersion` and the
    /// process-local factor id).
    pub factor_run_equivalent_fingerprint: String,
    pub panel_fingerprint: String,
    pub mask_fingerprint: Option<String>,
    pub datasets: Vec<String>,
    pub dates: usize,
    pub instruments: usize,
    pub finite_cells: usize,
    pub eval_seconds: f64,
    pub record_seconds: f64,
}

/// A published expression matrix. The driver writes this immediately and
/// drops it so N value matrices are never retained simultaneously.
pub struct FactorMatrixValue {
    pub meta: FactorMatrixValueMeta,
    pub record: FactorValueRecord,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FactorMatrixFailure {
    pub key: String,
    pub name: String,
    pub expression: String,
    pub stage: String,
    pub message: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FactorMatrixResource {
    pub max_task_allocation_bytes: u64,
    pub retained_data_bytes: u64,
    pub panel_bytes: u64,
    pub assembly_transient_bytes: u64,
    pub eval_scratch_bytes: u64,
    pub output_bytes: u64,
    pub fixed_slack_bytes: u64,
    pub planned_peak_bytes: u64,
    /// Logical post-assembly simultaneous peak (retained Data + panel +
    /// max(eval scratch, output) + fixed slack). This is an accounting
    /// bound, not allocator RSS; the plan asks for both planned and observed
    /// logical peaks.
    pub peak_bytes: u64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FactorMatrixTimings {
    pub refs_seconds: f64,
    /// Ref validation + the one-probe-per-dataset Data materialization
    /// (includes cold DataSync on a fresh window).
    pub data_seconds: f64,
    /// Panel + participation assembly (excludes the Data probe).
    pub panel_seconds: f64,
    pub assembly_seconds: f64,
    pub eval_seconds: f64,
    pub record_seconds: f64,
    pub write_seconds: f64,
    pub total_seconds: f64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FactorMatrixOutcome {
    pub panel: FactorMatrixPanelMeta,
    pub values: Vec<FactorMatrixValueMeta>,
    pub failures: Vec<FactorMatrixFailure>,
    pub resource: FactorMatrixResource,
    pub timings: FactorMatrixTimings,
}

struct ValidCandidate {
    candidate: FactorMatrixCandidate,
    factor_id: FactorId,
    checked: CheckedExpr,
    direction: FactorDirection,
    normalization: String,
    expression_key: String,
    referenced_fields: Vec<FieldName>,
    raw_cache_key: Option<String>,
}

fn direction_of(candidate: &FactorMatrixCandidate) -> Result<FactorDirection, LabError> {
    match candidate.direction.as_str() {
        "long" => Ok(FactorDirection::Long),
        "reverse" => Ok(FactorDirection::Reverse),
        other => Err(LabError::Internal(format!(
            "factor matrix direction must be \"long\"|\"reverse\" (got {other:?})"
        ))),
    }
}

fn class_of(candidate: &FactorMatrixCandidate, checked: &CheckedExpr) -> String {
    if let Some(class) = &candidate.class
        && !class.is_empty()
    {
        return class.clone();
    }
    let names: Vec<String> = checked
        .normalized()
        .operators()
        .into_iter()
        .map(|id| id.0)
        .collect();
    if names
        .iter()
        .any(|name| name.starts_with("cs_") || name.starts_with("group_"))
    {
        "cs".to_string()
    } else if names.iter().any(|name| name.starts_with("ts_")) {
        "ts".to_string()
    } else {
        "ew".to_string()
    }
}

fn checked_mul(left: u64, right: u64, what: &str) -> Result<u64, LabError> {
    left.checked_mul(right)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: format!("factor matrix {what} accounting overflow"),
        })
}

fn checked_add(left: u64, right: u64, what: &str) -> Result<u64, LabError> {
    left.checked_add(right)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: format!("factor matrix {what} accounting overflow"),
        })
}

/// Conservative panel plan, mirroring the Q1 assembler's own cell accounting
/// (8-byte value + missing marker + layout slack = 32 B/cell) and adding one
/// spare plane for assembly scratch.
fn planned_panel_bytes(dates: u64, instruments: u64, fields: u64) -> Result<u64, LabError> {
    let cells = checked_mul(dates, instruments, "panel cells")?;
    let planes = checked_add(fields, 1, "panel planes")?;
    let matrix = checked_mul(cells, planes, "panel matrix")?;
    let matrix_bytes = checked_mul(matrix, 32, "panel matrix bytes")?;
    let axes = checked_mul(
        checked_add(dates, instruments, "panel axes")?,
        2048,
        "panel axes bytes",
    )?;
    checked_add(
        checked_add(matrix_bytes, axes, "panel bytes")?,
        65_536,
        "panel bytes",
    )
}

fn panel_bytes(panel: &Panel) -> Result<u64, LabError> {
    planned_panel_bytes(
        panel.dates().len() as u64,
        panel.instruments().len() as u64,
        panel.version().fields().len() as u64,
    )
}

fn union_field_name(field: &FieldName) -> String {
    let (_, name) = alfars_expr::ast::split_field(field.as_str());
    name.to_string()
}

fn failure(
    candidate: &FactorMatrixCandidate,
    stage: &str,
    message: impl Into<String>,
) -> FactorMatrixFailure {
    FactorMatrixFailure {
        key: candidate.key.clone(),
        name: candidate.name.clone(),
        expression: candidate.expression.clone(),
        stage: stage.to_string(),
        message: message.into(),
    }
}

fn window_of(refs: &scheduler::FactorDataRefs) -> Result<(String, String), LabError> {
    let first = refs
        .inputs
        .first()
        .ok_or_else(|| LabError::Internal("factor matrix refs contain no inputs".into()))?;
    Ok(first.pool.window.clone())
}

/// Evaluate N checked expressions against one shared panel.
///
/// Request-level validation errors (empty/duplicate keys, mixed frequency,
/// no valid expression, cap refusal, panel/ref assembly failure) are `Err`
/// and produce no values. Expression-level parse/contract/prepare/evaluate/
/// record failures are collected in `failures`; the remaining expressions
/// still run. The caller receives each successful matrix in `emit` and must
/// write/drop it; the core retains only metadata.
pub fn run_factor_matrix(
    lab: &mut super::AlfarsLab,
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
        super::strat_label::reject_label_only_ops(&cand.expression)?;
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
    if lab
        .data_env
        .as_ref()
        .is_none_or(|env| env.onboarding_inputs.is_some())
    {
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
                    let Some(contract) = lab.registry.get(&fid) else {
                        failures.push(failure(
                            candidate,
                            "validate",
                            "factor id is not reserved in this lab".to_string(),
                        ));
                        continue;
                    };
                    if base_expr.key() != &contract.expression.key() {
                        failures.push(failure(
                            candidate,
                            "validate",
                            "expression does not match the reserved factor contract".to_string(),
                        ));
                        continue;
                    }
                    if contract.market_params.markets.len() != 1
                        || contract.market_params.markets[0].market != request.market
                    {
                        failures.push(failure(
                            candidate,
                            "validate",
                            "market does not match the reserved factor contract".to_string(),
                        ));
                        continue;
                    }
                    if lab.registry.stable_input_for_local(&fid).is_some() {
                        // Fail closed instead of bypassing the stable release
                        // scope check that run_factor_run owns. The research
                        // sweep reserves fresh candidate releases, so this is
                        // not a supported matrix input.
                        failures.push(failure(
                            candidate,
                            "validate",
                            "factor matrix does not support stable-release/warehouse factors"
                                .to_string(),
                        ));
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
        let checked = match scheduler::factor_direction_expression(base_expr, direction, &operators)
        {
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
    let window_start_date = scheduler::parse_date(&window_start)?;
    let window_end_date = scheduler::parse_date(&window_end)?;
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
                        .data_env
                        .as_ref()
                        .map_or(0, |e| e.pool.retained_data_bytes())
                        .saturating_add(lab.retained_session_cache_bytes())
                        .saturating_add(request.caller_retained_bytes)
                        .saturating_add(emitted_retained_bytes);
                    if live_bytes >= request.max_task_allocation_bytes
                        && (lab.market_cache.is_some() || lab.postprocess_cache.is_some())
                    {
                        lab.evict_market_cache();
                        lab.evict_postprocess_cache();
                        live_bytes = lab
                            .data_env
                            .as_ref()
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
                .data_env
                .as_ref()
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

    let env = lab.data_env.as_ref().ok_or_else(|| {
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
        && (lab.market_cache.is_some() || lab.postprocess_cache.is_some())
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

    let task_id = scheduler::TaskId::new("factor-matrix");
    let data_started = Instant::now();
    let resolved = {
        let env_mut = lab.data_env.as_mut().ok_or_else(|| {
            LabError::Internal("factor matrix requires a config-assembled data environment".into())
        })?;
        scheduler::resolve_factor_panel_inputs_projected(
            env_mut,
            &refs,
            &union_fields,
            request.frequency,
            &mut lab.audit,
            &task_id,
            research_ctx,
            Some(request.max_task_allocation_bytes),
            request.max_threads,
        )?
    };
    let data_seconds = data_started.elapsed().as_secs_f64();
    let mut retained_after_probe = lab
        .data_env
        .as_ref()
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
        && (lab.market_cache.is_some() || lab.postprocess_cache.is_some())
    {
        lab.evict_market_cache();
        lab.evict_postprocess_cache();
        retained_after_probe = lab
            .data_env
            .as_ref()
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
        let env_mut = lab.data_env.as_mut().ok_or_else(|| {
            LabError::Internal("factor matrix requires a config-assembled data environment".into())
        })?;
        scheduler::assemble_factor_panel(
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
    let scheduler::FactorPanelAssembly {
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
        unreachable!()
    };
    let panel_fingerprint = panel_ref.version().fingerprint().to_string();
    let mask_fingerprint = participation
        .as_ref()
        .map(|mask| mask.fingerprint.clone())
        .or_else(|| refs.mask.as_ref().map(|mask| mask.fingerprint.clone()));
    let panel_actual = panel_bytes(panel_ref)?;
    let retained_after = lab
        .data_env
        .as_ref()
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
            .data_env
            .as_ref()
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
                    let wire = StablePanelVersion::from_runtime(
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
                    value.bind_input_version_wire(wire).map_err(|error| {
                        LabError::Internal(format!(
                            "factor matrix stable panel-version binding failed: {error:?}"
                        ))
                    })?;
                    let record = FactorValueRecord::from_value(
                        &value,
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

/// Unlagged (`lag_sessions = 0`) raw expression evaluation output for
/// mathematical parity verification against Stage-3 reference oracles.
/// Intentionally NOT a `FactorValueRecord` so it can never bypass the
/// `lag_sessions == 1` anti-lookahead guard on backtest / strat / warehouse.
pub struct RawFactorMatrixOutput {
    pub dates: Vec<alfars_core::time::TradingDate>,
    pub instruments: Vec<alfars_core::ids::InstrumentId>,
    pub codes: Vec<String>,
    pub values: Vec<f64>,
    pub expression: String,
    pub direction: String,
}

const INLINE_UNIV_PREFIX: &str = "__univ__";

const PRIMARY_OHLCV_FIELDS: &[&str] = &[
    "close", "open", "high", "low", "vol", "volume", "amount", "turnover",
];

/// Compute output-boundary primary-row existence mask (`AF-142`) for a D1 panel.
///
/// Returns `Ok(Some(present))` (length `n_dates * n_instr`) whenever the D1 dataset
/// schema defines at least one standard primary OHLCV field (`close`, `open`,
/// `high`, `low`, `vol`, `volume`, `amount`, `turnover`), where `present[idx]` is
/// `true` iff at least one primary OHLCV anchor or physical D1 bar field is finite
/// at `(date, instrument)`.
///
/// Returns `Ok(None)` for non-D1 panels (e.g., `Q1`) or purely synthetic custom-only
/// panels that define no standard OHLCV columns so synthetic fixtures preserve full
/// IEEE semantics without masking.
fn compute_primary_row_presence(
    lab: &mut super::AlfarsLab,
    panel: &Panel,
    frequency: Frequency,
    market: &str,
    research_ctx: alfars_core::time::ResearchCtx,
    budget: Option<u64>,
) -> Result<Option<Vec<bool>>, LabError> {
    if frequency != Frequency::D1 {
        return Ok(None);
    }
    let dates = panel.dates();
    let instruments = panel.instruments();
    let n_dates = dates.len();
    let n_instr = instruments.len();
    let total_cells = n_dates.saturating_mul(n_instr);
    if total_cells == 0 {
        return Ok(None);
    }

    let Some(env) = lab.data_env.as_mut() else {
        return Ok(None);
    };
    let Some(ds_name) = env.env.routes.get("1d").cloned() else {
        return Ok(None);
    };
    let Ok(dataset) = env.env.registry.resolve(&ds_name) else {
        return Ok(None);
    };
    let Ok(meta) = env.env.registry.panel_metadata(&dataset) else {
        return Ok(None);
    };
    let Some(anchor) = PRIMARY_OHLCV_FIELDS
        .iter()
        .copied()
        .find(|&f| meta.contract.fields.iter().any(|cf| cf.name.as_str() == f))
    else {
        return Ok(None);
    };

    let mut present = vec![false; total_cells];
    let mut panel_has_anchor = false;
    let mut panel_has_any_primary = false;

    for (ch_idx, field) in panel.fields().iter().enumerate() {
        let raw_name = field.as_str();
        if raw_name.starts_with("1q:") {
            continue;
        }
        let bare = union_field_name(field);
        if bare.ends_with("_asof") || bare.starts_with(INLINE_UNIV_PREFIX) {
            continue;
        }
        if bare == anchor {
            panel_has_anchor = true;
        }
        if PRIMARY_OHLCV_FIELDS.contains(&bare.as_str()) {
            panel_has_any_primary = true;
        }
        if let Ok(vals) = panel.core.channel_values(ch_idx) {
            for (dst, &v) in present.iter_mut().zip(vals.iter()) {
                if v.is_finite() {
                    *dst = true;
                }
            }
        }
    }

    if !panel_has_anchor {
        let window = alfars_core::time::DateRange::new(
            alfars_core::time::Date::from_days(dates[0].days() as u32),
            alfars_core::time::Date::from_days(dates[n_dates - 1].days() as u32),
        )
        .ok_or_else(|| LabError::Internal("primary-presence window invalid".into()))?;
        let mat_res = scheduler::materialize_dataset_columns_on_demand(
            env,
            &ds_name,
            window,
            &[anchor.to_string()],
            None,
            budget,
            None,
        );
        match mat_res {
            Ok(_) => {
                if let (Ok(calendar), Ok((as_of, ctx))) = (
                    env.env.bound_calendar(),
                    scheduler::research_panel_query(research_ctx),
                ) {
                    let fields = vec![FieldName::new(anchor)];
                    let inputs: Vec<alfars_data::PanelInput> = instruments
                        .iter()
                        .map(|inst| alfars_data::PanelInput::new(dataset, *inst, fields.clone()))
                        .collect();
                    if let Ok(spec) = alfars_data::PanelSpec::try_new(
                        &env.env.registry,
                        &env.env.symbol_ids,
                        market.to_string(),
                        inputs,
                        fields,
                        window,
                        as_of,
                        Frequency::D1,
                        None,
                        alfars_data::Usage::Research,
                        alfars_data::PanelPriceBasis::Raw,
                    ) {
                        match env.factor_panel(&ctx, &calendar, &spec, budget) {
                            Ok(anchor_panel) => {
                                if anchor_panel.dates() == dates
                                    && anchor_panel.instruments() == instruments
                                    && let Ok(vals) = anchor_panel.core().channel_values(0)
                                {
                                    for (dst, &v) in present.iter_mut().zip(vals.iter()) {
                                        if v.is_finite() {
                                            *dst = true;
                                        }
                                    }
                                }
                            }
                            Err(alfars_data::DataError::ResourceLimit { .. })
                                if panel_has_any_primary => {}
                            Err(alfars_data::DataError::ResourceLimit { detail }) => {
                                return Err(LabError::ResourceLimit { detail });
                            }
                            Err(err) => {
                                return Err(LabError::Internal(format!(
                                    "primary-presence anchor panel failed: {err}"
                                )));
                            }
                        }
                    }
                }
            }
            Err(LabError::ResourceLimit { .. }) if panel_has_any_primary => {}
            Err(err) => return Err(err),
        }
    }

    Ok(Some(present))
}

/// Mask any finite values emitted on absent/unlisted cells (`!primary_present[idx]`)
/// back to `NaN` + `MissingReason::Missing` (preserving `NotInUniverse`/`NotTradable`),
/// rebuilding `FactorValue` only when at least one cell actually changes (`AF-142`).
fn mask_factor_value_by_primary_presence(
    value: &alfars_expr::FactorValue,
    primary_present: &[bool],
) -> Result<Option<alfars_expr::FactorValue>, LabError> {
    let src_vals = value.values();
    let src_miss = value.missing();
    if src_vals.len() != primary_present.len() || src_miss.len() != primary_present.len() {
        return Ok(None);
    }
    let needs_mask = primary_present
        .iter()
        .enumerate()
        .any(|(i, &p)| !p && (src_vals[i].is_finite() || src_miss[i].is_none()));
    if !needs_mask {
        return Ok(None);
    }
    let mut new_vals = src_vals.to_vec();
    let mut new_miss = src_miss.to_vec();
    for (i, &p) in primary_present.iter().enumerate() {
        if !p {
            new_vals[i] = f64::NAN;
            if new_miss[i].is_none() {
                new_miss[i] = Some(alfars_contracts::market::missing::MissingReason::Missing);
            }
        }
    }
    let masked_core = alfars_data::PanelCore::try_new(
        1,
        value.dates().to_vec(),
        value.instruments().to_vec(),
        new_vals,
        new_miss,
    )
    .map_err(|error| {
        LabError::Internal(format!(
            "factor matrix primary-presence mask PanelCore failed: {error:?}"
        ))
    })?;
    let masked = value
        .with_panel(masked_core, value.marks.clone())
        .map_err(|error| {
            LabError::Internal(format!(
                "factor matrix primary-presence mask FactorValue failed: {error:?}"
            ))
        })?;
    Ok(Some(masked))
}

struct InlineUniverseNode {
    label: String,
    expr: String,
    checked: CheckedExpr,
    parent: Option<usize>,
}

struct InlineUniverseWave {
    nodes: Vec<InlineUniverseNode>,
    targets: Vec<(String, usize)>,
}

struct InlineUniversePlan {
    physical_union_fields: Vec<FieldName>,
    waves: Vec<InlineUniverseWave>,
    physical_deps_by_channel: std::collections::HashMap<String, Vec<FieldName>>,
}

impl InlineUniversePlan {
    fn is_empty(&self) -> bool {
        self.waves.is_empty()
    }

    fn expand_fields(&self, fields: &[FieldName]) -> Vec<FieldName> {
        if self.physical_deps_by_channel.is_empty() {
            return fields.to_vec();
        }
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for f in fields {
            let bare = union_field_name(f);
            if let Some(deps) = self.physical_deps_by_channel.get(&bare) {
                for dep in deps {
                    let key = union_field_name(dep);
                    if seen.insert(key) {
                        out.push(dep.clone());
                    }
                }
            } else if seen.insert(bare) {
                out.push(f.clone());
            }
        }
        out.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        out.dedup_by(|a, b| a.as_str() == b.as_str());
        out
    }
}

fn dataset_physical_field_names(lab: &super::AlfarsLab, frequency: Frequency) -> BTreeSet<String> {
    let Some(env) = lab.data_env.as_ref() else {
        return BTreeSet::new();
    };
    let route_key = catalog_frequency_label(frequency);
    env.env
        .routes
        .get(route_key)
        .and_then(|ds_name| env.env.registry.resolve(ds_name).ok())
        .and_then(|handle| env.env.registry.panel_metadata(&handle).ok())
        .map(|meta| {
            meta.contract
                .fields
                .iter()
                .map(|f| f.name.as_str().to_string())
                .collect()
        })
        .unwrap_or_default()
}

fn classify_inline_universe(
    lab: &super::AlfarsLab,
    bare: &str,
    physical_catalog: &BTreeSet<String>,
) -> Result<Option<String>, LabError> {
    if bare == "symbol" || bare.ends_with("_asof") {
        return Ok(None);
    }
    if let Some(uname) = bare.strip_prefix(INLINE_UNIV_PREFIX) {
        if lab.field_universe_chain(uname).is_some() {
            return Ok(Some(uname.to_string()));
        }
        return Err(LabError::Universe {
            detail: format!("unknown universe {uname:?} referenced in in_universe(...)"),
        });
    }
    if !physical_catalog.contains(bare) && lab.field_universe_chain(bare).is_some() {
        return Ok(Some(bare.to_string()));
    }
    Ok(None)
}

/// Inspect `requested_fields` for references to registered `UniverseSpec` names
/// (either bare `U_hold` when not shadowed by a physical column, or explicit
/// `in_universe('U_hold')`), expand their cascading parent chains into
/// topologically ordered evaluation waves, and return the real physical fields
/// to load from the data pool (AF-049).
fn build_inline_universe_plan(
    lab: &super::AlfarsLab,
    requested_fields: &[FieldName],
    frequency: Frequency,
    operators: &OperatorRegistry,
) -> Result<InlineUniversePlan, LabError> {
    let physical_catalog = dataset_physical_field_names(lab, frequency);

    struct TargetInfo {
        channel_name: String,
        chain_steps: Vec<(String, String, CheckedExpr)>,
        inline_deps: BTreeSet<String>,
        direct_physical: Vec<FieldName>,
    }

    let mut targets: std::collections::BTreeMap<String, TargetInfo> =
        std::collections::BTreeMap::new();
    let mut pending: std::collections::VecDeque<(String, String)> =
        std::collections::VecDeque::new();
    let mut base_physical: Vec<FieldName> = Vec::new();
    let mut base_physical_seen: BTreeSet<String> = BTreeSet::new();

    for f in requested_fields {
        let bare = union_field_name(f);
        if let Some(uname) = classify_inline_universe(lab, &bare, &physical_catalog)? {
            if !targets.contains_key(&bare) {
                pending.push_back((bare, uname));
            }
        } else if base_physical_seen.insert(bare) {
            base_physical.push(f.clone());
        }
    }

    if pending.is_empty() {
        return Ok(InlineUniversePlan {
            physical_union_fields: requested_fields.to_vec(),
            waves: Vec::new(),
            physical_deps_by_channel: std::collections::HashMap::new(),
        });
    }

    while let Some((channel_name, uname)) = pending.pop_front() {
        if targets.contains_key(&channel_name) {
            continue;
        }
        let chain = lab
            .field_universe_chain(&uname)
            .ok_or_else(|| LabError::Universe {
                detail: format!("unknown universe {uname:?}"),
            })?;
        let mut chain_steps: Vec<(String, String, CheckedExpr)> = Vec::with_capacity(chain.len());
        let mut inline_deps: BTreeSet<String> = BTreeSet::new();
        let mut direct_physical: Vec<FieldName> = Vec::new();
        let mut phys_seen: BTreeSet<String> = BTreeSet::new();

        for def in chain {
            let parsed = parse_checked_program(&def.expr, operators).map_err(|error| {
                LabError::Universe {
                    detail: format!(
                        "universe {:?} mask expression {:?} parse failed: {error:?}",
                        def.name, def.expr
                    ),
                }
            })?;
            for rf in parsed.referenced_fields() {
                let dep_bare = union_field_name(rf);
                if let Some(dep_uname) =
                    classify_inline_universe(lab, &dep_bare, &physical_catalog)?
                {
                    if dep_bare == channel_name {
                        return Err(LabError::Universe {
                            detail: format!(
                                "cyclic inline universe reference in {uname:?} (self-reference {dep_bare:?})"
                            ),
                        });
                    }
                    inline_deps.insert(dep_bare.clone());
                    if !targets.contains_key(&dep_bare) {
                        pending.push_back((dep_bare, dep_uname));
                    }
                } else if phys_seen.insert(dep_bare) {
                    direct_physical.push(rf.clone());
                }
            }
            chain_steps.push((def.name, def.expr, parsed));
        }

        targets.insert(
            channel_name.clone(),
            TargetInfo {
                channel_name,
                chain_steps,
                inline_deps,
                direct_physical,
            },
        );
    }

    let mut resolved: BTreeSet<String> = BTreeSet::new();
    let mut waves: Vec<InlineUniverseWave> = Vec::new();
    let mut physical_deps_by_channel: std::collections::HashMap<String, Vec<FieldName>> =
        std::collections::HashMap::new();

    while resolved.len() < targets.len() {
        let ready_keys: Vec<String> = targets
            .iter()
            .filter(|(k, info)| {
                !resolved.contains(*k) && info.inline_deps.iter().all(|d| resolved.contains(d))
            })
            .map(|(k, _)| k.clone())
            .collect();
        if ready_keys.is_empty() {
            let stuck: Vec<&str> = targets
                .keys()
                .filter(|k| !resolved.contains(*k))
                .map(String::as_str)
                .collect();
            return Err(LabError::Universe {
                detail: format!("cyclic inline universe reference among: {stuck:?}"),
            });
        }

        let mut nodes: Vec<InlineUniverseNode> = Vec::new();
        let mut node_index: std::collections::HashMap<(Option<usize>, String, String), usize> =
            std::collections::HashMap::new();
        let mut wave_targets: Vec<(String, usize)> = Vec::with_capacity(ready_keys.len());

        for key in &ready_keys {
            let Some(info) = targets.get(key) else {
                continue;
            };
            let mut parent_idx: Option<usize> = None;
            for (label, expr_src, checked) in &info.chain_steps {
                let nkey = (parent_idx, label.clone(), expr_src.clone());
                let cur_idx = if let Some(&existing) = node_index.get(&nkey) {
                    existing
                } else {
                    let idx = nodes.len();
                    nodes.push(InlineUniverseNode {
                        label: label.clone(),
                        expr: expr_src.clone(),
                        checked: checked.clone(),
                        parent: parent_idx,
                    });
                    node_index.insert(nkey, idx);
                    idx
                };
                parent_idx = Some(cur_idx);
            }
            if let Some(final_idx) = parent_idx {
                wave_targets.push((info.channel_name.clone(), final_idx));
            }

            let mut full_phys: Vec<FieldName> = Vec::new();
            let mut full_seen: BTreeSet<String> = BTreeSet::new();
            for pf in &info.direct_physical {
                if full_seen.insert(union_field_name(pf)) {
                    full_phys.push(pf.clone());
                }
            }
            for dep in &info.inline_deps {
                if let Some(dep_phys) = physical_deps_by_channel.get(dep) {
                    for pf in dep_phys {
                        if full_seen.insert(union_field_name(pf)) {
                            full_phys.push(pf.clone());
                        }
                    }
                }
            }
            full_phys.sort_by(|a, b| a.as_str().cmp(b.as_str()));
            physical_deps_by_channel.insert(info.channel_name.clone(), full_phys);
        }

        for key in ready_keys {
            resolved.insert(key);
        }
        waves.push(InlineUniverseWave {
            nodes,
            targets: wave_targets,
        });
    }

    for deps in physical_deps_by_channel.values() {
        for pf in deps {
            if base_physical_seen.insert(union_field_name(pf)) {
                base_physical.push(pf.clone());
            }
        }
    }
    base_physical.sort_by(|a, b| a.as_str().cmp(b.as_str()));
    base_physical.dedup_by(|a, b| a.as_str() == b.as_str());

    Ok(InlineUniversePlan {
        physical_union_fields: base_physical,
        waves,
        physical_deps_by_channel,
    })
}

/// Evaluate any inline registered `UniverseSpec` channels planned by
/// `build_inline_universe_plan` in topological wave order and inject their
/// causal `1.0 / 0.0` channels directly into the shared `Panel` with zero panel
/// clones.
#[allow(clippy::too_many_arguments)]
fn inject_inline_universe_channels(
    panel: Panel,
    plan: &InlineUniversePlan,
    market: &str,
    operators: &OperatorRegistry,
    engine: &EvalEngine,
    base_participation: Option<&Participation>,
    calendar_days: Option<&Arc<[i32]>>,
) -> Result<Arc<[ExprInput]>, LabError> {
    let n_dates = panel.dates().len();
    let n_instr = panel.instruments().len();
    let total_cells = n_dates * n_instr;

    // AF-100: Record primary bar presence per `(date, instrument)` cell across all loaded
    // physical channels BEFORE injecting derived inline-universe channels so `in_universe(...)`
    // emits `NaN` on not-yet-listed / delisted cells rather than finite `0.0`.
    let present: Vec<bool> = if plan.is_empty() {
        Vec::new()
    } else {
        let mut p = vec![false; total_cells];
        for ch_idx in 0..panel.fields().len() {
            if let Ok(vals) = panel.core.channel_values(ch_idx) {
                for (dst, &v) in p.iter_mut().zip(vals.iter()) {
                    if v.is_finite() {
                        *dst = true;
                    }
                }
            }
        }
        p
    };

    let base_bits: Option<(Arc<Vec<u8>>, usize, String)> = if plan.is_empty() {
        None
    } else {
        base_participation.map(|bp| {
            let mut bits = vec![0u8; total_cells];
            if n_instr > 0 {
                for (row_set, row_bits) in bp.members.iter().zip(bits.chunks_exact_mut(n_instr)) {
                    for (inst, bit) in panel.instruments().iter().zip(row_bits.iter_mut()) {
                        if row_set.contains(inst) {
                            *bit = 1;
                        }
                    }
                }
            }
            (Arc::new(bits), bp.min_count, bp.fingerprint.clone())
        })
    };

    let mut shared: Arc<[ExprInput]> = Arc::from(vec![ExprInput::panel(panel)]);
    if plan.is_empty() {
        return Ok(shared);
    }

    for wave in &plan.waves {
        let mut node_bits: Vec<(Arc<Vec<u8>>, usize, String)> =
            Vec::with_capacity(wave.nodes.len());
        for node in &wave.nodes {
            let parent_dense: Option<(Arc<Vec<u8>>, usize, String)> = match node.parent {
                Some(p_idx) => Some(
                    node_bits
                        .get(p_idx)
                        .ok_or_else(|| {
                            LabError::Internal(format!(
                                "inline universe parent node index {p_idx} out of bounds"
                            ))
                        })?
                        .clone(),
                ),
                None => base_bits.clone(),
            };
            let prepared = PreparedEvalRequest::new_shared_with_dense_mask(
                FactorId::unassigned(),
                node.checked.clone(),
                Arc::clone(&shared),
                market.to_string(),
                None,
                parent_dense.clone(),
                operators,
            )
            .map_err(|error| {
                LabError::Internal(format!(
                    "inline universe {:?} prepare failed: {error:?}",
                    node.label
                ))
            })?
            .with_calendar_days(calendar_days.cloned());
            let mask_vals = engine.evaluate_raw_matrix(&prepared).map_err(|error| {
                LabError::Internal(format!(
                    "inline universe {:?} evaluate failed: {error:?}",
                    node.label
                ))
            })?;

            let mut cur_bits = vec![0u8; total_cells];
            if let Some((ref pb, _, _)) = parent_dense {
                for ((&p, &v), dst) in pb.iter().zip(mask_vals.iter()).zip(cur_bits.iter_mut()) {
                    if p != 0 && v.is_finite() && v != 0.0 {
                        *dst = 1;
                    }
                }
            } else {
                for (&v, dst) in mask_vals.iter().zip(cur_bits.iter_mut()) {
                    if v.is_finite() && v != 0.0 {
                        *dst = 1;
                    }
                }
            }

            let min_cnt = parent_dense.as_ref().map_or(0, |(_, mc, _)| *mc);
            let fp = format!("inline-univ:{}:{}", node.label, node.expr.len());
            node_bits.push((Arc::new(cur_bits), min_cnt, fp));
        }

        let mut wave_channels: Vec<(FieldName, Vec<f64>)> = Vec::with_capacity(wave.targets.len());
        for (channel_name, final_idx) in &wave.targets {
            let bits = &node_bits
                .get(*final_idx)
                .ok_or_else(|| {
                    LabError::Internal(format!(
                        "inline universe target node index {final_idx} out of bounds"
                    ))
                })?
                .0;
            let mut mat = vec![f64::NAN; total_cells];
            for ((dst, &b), &has_bar) in mat.iter_mut().zip(bits.iter()).zip(present.iter()) {
                if b != 0 {
                    *dst = 1.0;
                } else if has_bar {
                    *dst = 0.0;
                }
            }
            wave_channels.push((FieldName::new(channel_name), mat));
        }

        let slice_mut = Arc::get_mut(&mut shared).ok_or_else(|| {
            LabError::Internal("inline universe injection panel still borrowed".into())
        })?;
        let Some(ExprInput::Panel(panel_box)) = slice_mut.first_mut() else {
            return Err(LabError::Internal(
                "inline universe input carrier is not a Panel".into(),
            ));
        };
        panel_box
            .insert_derived_channels(wave_channels)
            .map_err(|error| {
                LabError::Internal(format!("inline universe channel insert failed: {error:?}"))
            })?;
    }

    Ok(shared)
}

/// Resolve a dynamic universe (flat or cascading `UniverseSpec` chain) and/or
/// explicit `mask` expression into `(lake_universe, ordered_mask_steps)`.
///
/// Each `(label, expr)` step is evaluated in root-to-child order with the
/// preceding step's `Participation` passed into `EvalEngine` so `cs_*` operators
/// inside a child `UniverseSpec` compute strictly over its `parent` cross-section
/// while `ts_*` operators still run on full continuous instrument history.
pub(crate) fn resolve_effective_universe_and_mask_chain<'a>(
    lab: &super::AlfarsLab,
    universe: Option<&'a str>,
    mask: Option<&'a str>,
) -> (Option<&'a str>, Vec<(String, String)>) {
    let mut lake_universe = universe;
    let mut steps: Vec<(String, String)> = Vec::new();
    let mut push_unique = |label: String, expr: String| {
        if steps.last().is_none_or(|(l, e)| l != &label || e != &expr) {
            steps.push((label, expr));
        }
    };
    if let Some(u) = universe
        && let Some(chain) = lab.field_universe_chain(u)
    {
        lake_universe = None;
        for def in chain {
            push_unique(def.name, def.expr);
        }
    }
    if let Some(m) = mask
        && !m.trim().is_empty()
    {
        let mt = m.trim();
        if let Some(chain) = lab.field_universe_chain(mt) {
            for def in chain {
                push_unique(def.name, def.expr);
            }
        } else {
            push_unique(mt.to_string(), mt.to_string());
        }
    }
    (lake_universe, steps)
}

/// Build a `Participation` from a flat `(n_dates * n_instr)` active byte mask in parallel.
fn participation_from_dense_mask(
    dates: &[alfars_core::time::TradingDate],
    instruments: &[alfars_core::ids::InstrumentId],
    active_bits: &[u8],
    label: &str,
    mask_expr: &str,
    prev: Option<&Participation>,
) -> Participation {
    use rayon::prelude::*;
    use sha2::{Digest, Sha256};

    let n_dates = dates.len();
    let n_instr = instruments.len();
    let members: Vec<BTreeSet<alfars_core::ids::InstrumentId>> =
        if n_dates >= 16 && n_dates * n_instr >= 50_000 {
            (0..n_dates)
                .into_par_iter()
                .map(|r| {
                    let row_bits = &active_bits[r * n_instr..(r + 1) * n_instr];
                    instruments
                        .iter()
                        .enumerate()
                        .filter_map(|(c, &inst)| (row_bits[c] != 0).then_some(inst))
                        .collect()
                })
                .collect()
        } else {
            (0..n_dates)
                .map(|r| {
                    let row_bits = &active_bits[r * n_instr..(r + 1) * n_instr];
                    instruments
                        .iter()
                        .enumerate()
                        .filter_map(|(c, &inst)| (row_bits[c] != 0).then_some(inst))
                        .collect()
                })
                .collect()
        };

    let mut hasher = Sha256::new();
    hasher.update(b"alfars.dynamic-mask.v2\0");
    hasher.update(label.as_bytes());
    hasher.update(b"\0");
    hasher.update(mask_expr.as_bytes());
    hasher.update(b"\0");
    if let Some(p) = prev {
        hasher.update(p.fingerprint.as_bytes());
        hasher.update(b"\0");
    }
    for r in 0..n_dates {
        let day_u32 = alfars_core::time::Date::try_from(dates[r])
            .map_or(u32::MAX, alfars_core::time::Date::days);
        hasher.update(day_u32.to_le_bytes());
        let row_bits = &active_bits[r * n_instr..(r + 1) * n_instr];
        for (c, &inst) in instruments.iter().enumerate() {
            if row_bits[c] != 0 {
                hasher.update(inst.as_u64().to_le_bytes());
            }
        }
    }
    let fingerprint: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Participation {
        members,
        min_count: prev.map_or(0, |p| p.min_count),
        fingerprint,
    }
}

/// Evaluate an ordered chain of dynamic PIT boolean/numeric mask expressions on
/// the full continuous `Panel`, passing each parent's `Participation` into the
/// next step so child `cs_*` operators compute strictly over active parent
/// members while `ts_*` keeps continuous history (AF-034).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_dynamic_participation_chain(
    shared: &Arc<[ExprInput]>,
    steps: &[(String, String, CheckedExpr)],
    market: &str,
    operators: &OperatorRegistry,
    engine: &EvalEngine,
    mut acc: Option<Participation>,
    calendar_days: Option<&Arc<[i32]>>,
) -> Result<Participation, LabError> {
    let mut prev_bits: Option<Vec<u8>> = None;

    for (label, mask_expr, mask_prog) in steps {
        let prepared = PreparedEvalRequest::new_shared(
            FactorId::unassigned(),
            mask_prog.clone(),
            Arc::clone(shared),
            market.to_string(),
            None,
            acc.clone(),
            operators,
        )
        .map_err(|error| LabError::Internal(format!("dynamic mask prepare failed: {error:?}")))?
        .with_calendar_days(calendar_days.cloned());
        let val = engine.evaluate_batch(&prepared).map_err(|error| {
            LabError::Internal(format!("dynamic mask evaluate failed: {error:?}"))
        })?;
        let core = val.panel();
        let dates = core.dates();
        let instruments = core.instruments();
        let n_dates = dates.len();
        let n_instr = instruments.len();
        let mask_vals = core
            .channel_values(0)
            .map_err(|error| LabError::Internal(format!("dynamic mask channel: {error:?}")))?;

        let mut active_bits = vec![0u8; n_dates * n_instr];
        if let Some(ref pb) = prev_bits {
            for idx in 0..(n_dates * n_instr) {
                let v = mask_vals[idx];
                if pb[idx] != 0 && v.is_finite() && v != 0.0 {
                    active_bits[idx] = 1;
                }
            }
        } else if let Some(ref prev_p) = acc {
            for (r, prev_row) in prev_p.members.iter().enumerate().take(n_dates) {
                let off = r * n_instr;
                for (c, inst) in instruments.iter().enumerate() {
                    let v = mask_vals[off + c];
                    if v.is_finite() && v != 0.0 && prev_row.contains(inst) {
                        active_bits[off + c] = 1;
                    }
                }
            }
        } else {
            for idx in 0..(n_dates * n_instr) {
                let v = mask_vals[idx];
                if v.is_finite() && v != 0.0 {
                    active_bits[idx] = 1;
                }
            }
        }

        acc = Some(participation_from_dense_mask(
            dates,
            instruments,
            &active_bits,
            label,
            mask_expr,
            acc.as_ref(),
        ));
        prev_bits = Some(active_bits);
    }
    acc.ok_or_else(|| LabError::Internal("empty dynamic participation chain".into()))
}

/// Evaluate one or more cascading `UniverseSpec`s (or mask expressions) in a
/// single shared Panel assembly pass, deduplicating shared parent steps in
/// topological order and avoiding `BTreeSet` construction for leaf universes.
pub fn eval_universe_masks_matrix(
    lab: &mut super::AlfarsLab,
    mask_or_names: &[String],
    max_task_allocation_bytes: u64,
    max_threads: Option<usize>,
) -> Result<RawFactorMatrixManyOutput, LabError> {
    if lab
        .data_env
        .as_ref()
        .is_none_or(|env| env.onboarding_inputs.is_some())
    {
        return Err(LabError::Internal(
            "universe evaluation requires a configured data environment".into(),
        ));
    }
    if mask_or_names.is_empty() {
        return Ok(RawFactorMatrixManyOutput {
            dates: Vec::new(),
            codes: Vec::new(),
            values: Vec::new(),
            failures: Vec::new(),
        });
    }

    let operators = OperatorRegistry::platform();
    // Deduplicated topological node list across all requested universe chains.
    // Each node is uniquely identified by `(parent_node_idx, label, expr)`.
    struct MaskNode {
        label: String,
        expr: String,
        checked: CheckedExpr,
        parent: Option<usize>,
        has_children: bool,
    }
    let mut nodes: Vec<MaskNode> = Vec::new();
    let mut node_index: std::collections::HashMap<(Option<usize>, String, String), usize> =
        std::collections::HashMap::new();
    let mut target_node_by_name: Vec<(String, usize)> = Vec::with_capacity(mask_or_names.len());
    let mut union_fields: Vec<alfars_data::FieldName> = Vec::new();
    let mut union_seen: BTreeSet<String> = BTreeSet::new();
    let mut lake_universe: Option<&str> = None;

    for req_name in mask_or_names {
        let (lu, step_specs) =
            resolve_effective_universe_and_mask_chain(lab, None, Some(req_name.as_str()));
        if step_specs.is_empty() {
            return Err(LabError::Universe {
                detail: format!("universe or mask {req_name:?} is empty"),
            });
        }
        if lake_universe.is_none() {
            lake_universe = lu;
        }
        let mut parent_idx: Option<usize> = None;
        for (label, expr_src) in step_specs {
            let key = (parent_idx, label.clone(), expr_src.clone());
            let cur_idx = if let Some(&existing) = node_index.get(&key) {
                existing
            } else {
                let parsed = parse_checked_program(&expr_src, &operators).map_err(|error| {
                    LabError::Universe {
                        detail: format!(
                            "universe mask expression {expr_src:?} parse failed: {error:?}"
                        ),
                    }
                })?;
                for f in parsed.referenced_fields() {
                    let fkey = union_field_name(f);
                    if union_seen.insert(fkey) {
                        union_fields.push(f.clone());
                    }
                }
                let idx = nodes.len();
                if let Some(p_idx) = parent_idx {
                    nodes[p_idx].has_children = true;
                }
                nodes.push(MaskNode {
                    label,
                    expr: expr_src,
                    checked: parsed,
                    parent: parent_idx,
                    has_children: false,
                });
                node_index.insert(key, idx);
                idx
            };
            parent_idx = Some(cur_idx);
        }
        target_node_by_name.push((req_name.clone(), parent_idx.expect("non-empty chain")));
    }

    union_fields.sort_by(|a, b| a.as_str().cmp(b.as_str()));
    let inline_plan = build_inline_universe_plan(lab, &union_fields, Frequency::D1, &operators)?;
    let physical_fields = if inline_plan.is_empty() {
        union_fields
    } else {
        inline_plan.physical_union_fields.clone()
    };
    let refs =
        lab.factor_run_data_refs_for_fields(&physical_fields, Frequency::D1, lake_universe)?;
    let research_ctx = lab
        .research_ctx()
        .ok_or_else(|| LabError::Internal("universe evaluation requires set_cutoff(...)".into()))?;
    let task_id = crate::TaskId::new("eval_universe_masks");
    let resolved = {
        let env_mut = lab.data_env.as_mut().ok_or_else(|| {
            LabError::Internal("universe evaluation requires a configured data environment".into())
        })?;
        scheduler::resolve_factor_panel_inputs_projected(
            env_mut,
            &refs,
            &physical_fields,
            Frequency::D1,
            &mut lab.audit,
            &task_id,
            research_ctx,
            Some(max_task_allocation_bytes),
            max_threads,
        )?
    };
    let assembly = {
        let env_mut = lab.data_env.as_mut().ok_or_else(|| {
            LabError::Internal("universe evaluation requires a configured data environment".into())
        })?;
        scheduler::assemble_factor_panel(
            env_mut,
            &refs,
            resolved,
            "CN",
            Frequency::D1,
            research_ctx,
            Some(max_task_allocation_bytes),
        )?
    };
    let scheduler::FactorPanelAssembly {
        panel,
        participation: base_participation,
        ..
    } = assembly;
    let dates = panel.dates().to_vec();
    let instruments = panel.instruments().to_vec();
    let codes = super::t2_weights::resolve_symbols(lab, &instruments)?;
    let n_dates = dates.len();
    let n_instr = instruments.len();
    let total_cells = n_dates * n_instr;

    let base_bits: Option<(Arc<Vec<u8>>, usize, String)> = base_participation.as_ref().map(|bp| {
        let mut bits = vec![0u8; total_cells];
        for (r, row_set) in bp.members.iter().enumerate().take(n_dates) {
            let off = r * n_instr;
            for (c, inst) in instruments.iter().enumerate() {
                if row_set.contains(inst) {
                    bits[off + c] = 1;
                }
            }
        }
        (Arc::new(bits), bp.min_count, bp.fingerprint.clone())
    });

    let calendar_days = lab.full_trading_calendar_days();
    let engine = EvalEngine::new(&operators);
    let shared = inject_inline_universe_channels(
        panel,
        &inline_plan,
        "CN",
        &operators,
        &engine,
        base_participation.as_ref(),
        calendar_days.as_ref(),
    )?;

    let mut node_bits: Vec<(Arc<Vec<u8>>, usize, String)> = Vec::with_capacity(nodes.len());

    for node in &nodes {
        let parent_dense: Option<(Arc<Vec<u8>>, usize, String)> = match node.parent {
            Some(p_idx) => Some(node_bits[p_idx].clone()),
            None => base_bits.clone(),
        };
        let prepared = PreparedEvalRequest::new_shared_with_dense_mask(
            FactorId::unassigned(),
            node.checked.clone(),
            Arc::clone(&shared),
            "CN".to_string(),
            None,
            parent_dense.clone(),
            &operators,
        )
        .map_err(|error| LabError::Internal(format!("dynamic mask prepare failed: {error:?}")))?
        .with_calendar_days(calendar_days.clone());
        let mask_vals = engine.evaluate_raw_matrix(&prepared).map_err(|error| {
            LabError::Internal(format!("dynamic mask evaluate failed: {error:?}"))
        })?;

        let mut cur_bits = vec![0u8; total_cells];
        if let Some((ref pb, _, _)) = parent_dense {
            for idx in 0..total_cells {
                let v = mask_vals[idx];
                if pb[idx] != 0 && v.is_finite() && v != 0.0 {
                    cur_bits[idx] = 1;
                }
            }
        } else {
            for idx in 0..total_cells {
                let v = mask_vals[idx];
                if v.is_finite() && v != 0.0 {
                    cur_bits[idx] = 1;
                }
            }
        }

        let min_cnt = parent_dense.as_ref().map_or(0, |(_, mc, _)| *mc);
        let fp = format!("dense:{}:{}", node.label, node.expr.len());
        let _ = node.has_children;
        node_bits.push((Arc::new(cur_bits), min_cnt, fp));
    }

    let mut values: Vec<(String, Vec<f64>)> = Vec::with_capacity(target_node_by_name.len());
    for (req_name, n_idx) in target_node_by_name {
        let bits = &node_bits[n_idx].0;
        let mut mat = vec![0.0_f64; total_cells];
        for (dst, &b) in mat.iter_mut().zip(bits.iter()) {
            if b != 0 {
                *dst = 1.0;
            }
        }
        values.push((req_name, mat));
    }

    Ok(RawFactorMatrixManyOutput {
        dates,
        codes,
        values,
        failures: Vec::new(),
    })
}

/// Evaluate a registered cascading `UniverseSpec` (or ad-hoc mask expression)
/// into a `(dates x instruments)` `1.0 / 0.0` matrix using parent-scoped Rust
/// `EvalEngine` participation.
pub fn eval_universe_mask_matrix(
    lab: &mut super::AlfarsLab,
    mask_or_name: &str,
    max_task_allocation_bytes: u64,
    max_threads: Option<usize>,
) -> Result<RawFactorMatrixOutput, LabError> {
    let mut batch = eval_universe_masks_matrix(
        lab,
        &[mask_or_name.to_string()],
        max_task_allocation_bytes,
        max_threads,
    )?;
    let (_, values) = batch
        .values
        .pop()
        .ok_or_else(|| LabError::Internal("eval_universe_mask_matrix empty result".into()))?;
    let instruments: Vec<alfars_core::ids::InstrumentId> = batch
        .codes
        .iter()
        .map(|c| alfars_data::storage::sources::stable_instrument_id(c))
        .collect();
    Ok(RawFactorMatrixOutput {
        dates: batch.dates,
        instruments,
        codes: batch.codes,
        values,
        expression: mask_or_name.to_string(),
        direction: "long".to_string(),
    })
}

/// Summary diagnostics returned by `lab.universe.stats(name)` (AF-034).
#[derive(Debug, Clone)]
pub struct UniverseStatsOutput {
    pub name: String,
    pub n_dates: usize,
    pub n_symbols: usize,
    pub min_members: usize,
    pub median_members: f64,
    pub mean_members: f64,
    pub max_members: usize,
    pub coverage_ratio: f64,
    pub zero_member_dates: usize,
    pub dates: Vec<String>,
    pub daily_counts: Vec<usize>,
}

/// Compute daily active member count summary for a registered `UniverseSpec` or mask.
pub fn compute_universe_stats(
    lab: &mut super::AlfarsLab,
    name: &str,
    window: Option<(alfars_core::time::Date, alfars_core::time::Date)>,
    max_task_allocation_bytes: u64,
    max_threads: Option<usize>,
) -> Result<UniverseStatsOutput, LabError> {
    let raw = eval_universe_mask_matrix(lab, name, max_task_allocation_bytes, max_threads)?;
    let n_symbols = raw.codes.len();
    let mut dates_out = Vec::new();
    let mut daily_counts = Vec::new();
    for (r, &td) in raw.dates.iter().enumerate() {
        if let Some((w_start, w_end)) = window
            && (td < alfars_core::time::TradingDate::from(w_start)
                || td > alfars_core::time::TradingDate::from(w_end))
        {
            continue;
        }
        let off = r * n_symbols;
        let cnt = (0..n_symbols)
            .filter(|&c| {
                let v = raw.values[off + c];
                v.is_finite() && v != 0.0
            })
            .count();
        let d = alfars_core::time::Date::try_from(td)
            .map_err(|e| LabError::Internal(format!("universe stats invalid date: {e}")))?;
        let naive = chrono::NaiveDate::try_from(d)
            .map_err(|e| LabError::Internal(format!("universe stats invalid civil date: {e}")))?;
        dates_out.push(naive.format("%Y-%m-%d").to_string());
        daily_counts.push(cnt);
    }
    let n_dates = daily_counts.len();
    let (min_members, median_members, mean_members, max_members, coverage_ratio, zero_member_dates) =
        if n_dates == 0 {
            (0, 0.0, 0.0, 0, 0.0, 0)
        } else {
            let mut sorted = daily_counts.clone();
            sorted.sort_unstable();
            let min_m = sorted[0];
            let max_m = sorted[n_dates - 1];
            let med_m = if n_dates % 2 == 1 {
                sorted[n_dates / 2] as f64
            } else {
                0.5 * (sorted[n_dates / 2 - 1] + sorted[n_dates / 2]) as f64
            };
            let total: usize = daily_counts.iter().sum();
            let mean_m = total as f64 / n_dates as f64;
            let cov = if n_symbols > 0 {
                mean_m / n_symbols as f64
            } else {
                0.0
            };
            let zeros = daily_counts.iter().filter(|&&c| c == 0).count();
            (min_m, med_m, mean_m, max_m, cov, zeros)
        };
    Ok(UniverseStatsOutput {
        name: name.to_string(),
        n_dates,
        n_symbols,
        min_members,
        median_members,
        mean_members,
        max_members,
        coverage_ratio,
        zero_member_dates,
        dates: dates_out,
        daily_counts,
    })
}

/// Evaluate one expression without applying `lag_factor_panel_once`, returning
/// raw `t`-aligned values for mathematical parity verification.
#[allow(clippy::too_many_arguments)]
pub fn eval_raw_factor_matrix(
    lab: &mut super::AlfarsLab,
    expression: &str,
    direction_str: &str,
    universe: Option<&str>,
    mask: Option<&str>,
    market: &str,
    max_task_allocation_bytes: u64,
    max_threads: Option<usize>,
) -> Result<RawFactorMatrixOutput, LabError> {
    if lab
        .data_env
        .as_ref()
        .is_none_or(|env| env.onboarding_inputs.is_some())
    {
        return Err(LabError::Internal(
            "factor evaluation requires a configured data environment — construct with \
             AlfarsLab.from_config(toml_path), AlfarsLab.from_parquet(path), or \
             AlfarsLab.from_dataframe(df) (AlfarsLab.from_env() has no bound data sources)"
                .into(),
        ));
    }
    if market != "CN" {
        return Err(LabError::Internal(
            "factor evaluation market must be exactly \"CN\"".into(),
        ));
    }
    let direction = match direction_str {
        "long" => FactorDirection::Long,
        "reverse" => FactorDirection::Reverse,
        other => {
            return Err(LabError::Internal(format!(
                "factor direction must be \"long\"|\"reverse\" (got {other:?})"
            )));
        }
    };
    let operators = OperatorRegistry::platform();
    let base_expr = parse_checked_program(expression, &operators)
        .map_err(|error| LabError::Internal(format!("expression parse failed: {error:?}")))?;
    let frequency = base_expr.root_frequency();
    if !matches!(frequency, Frequency::D1 | Frequency::Q1) {
        return Err(LabError::Internal(format!(
            "expression frequency {frequency:?} is not executable (accepts 1d and 1q)"
        )));
    }
    let checked = scheduler::factor_direction_expression(base_expr, direction, &operators)?;
    let mut referenced_fields = checked.referenced_fields().to_vec();
    if referenced_fields.is_empty() {
        return Err(LabError::Internal(
            "expression references no panel fields".into(),
        ));
    }
    let (effective_universe, mask_step_specs) =
        resolve_effective_universe_and_mask_chain(lab, universe, mask);
    let mut mask_steps: Vec<(String, String, CheckedExpr)> =
        Vec::with_capacity(mask_step_specs.len());
    for (label, mask_src) in mask_step_specs {
        let parsed = parse_checked_program(&mask_src, &operators).map_err(|error| {
            LabError::Internal(format!(
                "mask expression {mask_src:?} parse failed: {error:?}"
            ))
        })?;
        for f in parsed.referenced_fields() {
            if !referenced_fields.iter().any(|x| x.as_str() == f.as_str()) {
                referenced_fields.push(f.clone());
            }
        }
        mask_steps.push((label, mask_src, parsed));
    }
    let inline_plan = build_inline_universe_plan(lab, &referenced_fields, frequency, &operators)?;
    let physical_fields = if inline_plan.is_empty() {
        referenced_fields
    } else {
        inline_plan.physical_union_fields.clone()
    };
    let refs =
        lab.factor_run_data_refs_for_fields(&physical_fields, frequency, effective_universe)?;
    let research_ctx = lab.research_ctx().ok_or_else(|| {
        LabError::Internal(
            "factor evaluation requires a research cutoff (call lab.set_cutoff(...))".into(),
        )
    })?;
    let task_id = crate::TaskId::new("eval_raw");
    let resolved = {
        let env_mut = lab.data_env.as_mut().ok_or_else(|| {
            LabError::Internal("factor evaluation requires a configured data environment".into())
        })?;
        scheduler::resolve_factor_panel_inputs_projected(
            env_mut,
            &refs,
            &physical_fields,
            frequency,
            &mut lab.audit,
            &task_id,
            research_ctx,
            Some(max_task_allocation_bytes),
            max_threads,
        )?
    };
    let assembly = {
        let env_mut = lab.data_env.as_mut().ok_or_else(|| {
            LabError::Internal("factor evaluation requires a configured data environment".into())
        })?;
        scheduler::assemble_factor_panel(
            env_mut,
            &refs,
            resolved,
            market,
            frequency,
            research_ctx,
            Some(max_task_allocation_bytes),
        )?
    };
    let scheduler::FactorPanelAssembly {
        panel,
        mut participation,
        ..
    } = assembly;
    let calendar_days = lab.full_trading_calendar_days();
    let primary_present = compute_primary_row_presence(
        lab,
        &panel,
        frequency,
        market,
        research_ctx,
        Some(max_task_allocation_bytes),
    )?;
    let engine = EvalEngine::new(&operators);
    let shared = inject_inline_universe_channels(
        panel,
        &inline_plan,
        market,
        &operators,
        &engine,
        participation.as_ref(),
        calendar_days.as_ref(),
    )?;
    if !mask_steps.is_empty() {
        participation = Some(build_dynamic_participation_chain(
            &shared,
            &mask_steps,
            market,
            &operators,
            &engine,
            participation,
            calendar_days.as_ref(),
        )?);
    }
    let prepared = PreparedEvalRequest::new_shared(
        FactorId::unassigned(),
        checked,
        shared,
        market.to_string(),
        None,
        participation,
        &operators,
    )
    .map_err(|error| LabError::Internal(format!("eval_raw prepare failed: {error:?}")))?
    .with_calendar_days(calendar_days);
    let value = engine
        .evaluate_batch(&prepared)
        .map_err(|error| LabError::Internal(format!("eval_raw evaluate failed: {error:?}")))?;
    let core = value.panel();
    let dates = core.dates().to_vec();
    let instruments = core.instruments().to_vec();
    let mut values = core
        .channel_values(0)
        .map_err(|error| LabError::Internal(format!("eval_raw output channel: {error:?}")))?
        .to_vec();
    if let Some(ref present) = primary_present {
        for (v, &p) in values.iter_mut().zip(present.iter()) {
            if !p {
                *v = f64::NAN;
            }
        }
    }
    let codes = super::t2_weights::resolve_symbols(lab, &instruments)?;
    Ok(RawFactorMatrixOutput {
        dates,
        instruments,
        codes,
        values,
        expression: expression.to_string(),
        direction: direction_str.to_string(),
    })
}

/// Batch unlagged (`lag_sessions = 0`) evaluation output sharing a single
/// assembled `Panel` and parallel `ResearchPool` execution across all expressions.
pub struct RawFactorMatrixManyOutput {
    pub dates: Vec<alfars_core::time::TradingDate>,
    pub codes: Vec<String>,
    pub values: Vec<(String, Vec<f64>)>,
    pub failures: Vec<(String, String)>,
}

/// Evaluate many expressions in parallel over ONE shared assembled `Panel`,
/// returning unlagged (`lag_sessions = 0`) raw matrices without `.afac`/lag/record
/// overhead.
#[allow(clippy::too_many_arguments)]
pub fn eval_raw_factor_matrix_many(
    lab: &mut super::AlfarsLab,
    items: &[(String, String)],
    direction_str: &str,
    universe: Option<&str>,
    mask: Option<&str>,
    market: &str,
    max_task_allocation_bytes: u64,
    max_threads: Option<usize>,
) -> Result<RawFactorMatrixManyOutput, LabError> {
    if lab
        .data_env
        .as_ref()
        .is_none_or(|env| env.onboarding_inputs.is_some())
    {
        return Err(LabError::Internal(
            "factor evaluation requires a configured data environment — construct with \
             AlfarsLab.from_config(toml_path), AlfarsLab.from_parquet(path), or \
             AlfarsLab.from_dataframe(df) (AlfarsLab.from_env() has no bound data sources)"
                .into(),
        ));
    }
    if market != "CN" {
        return Err(LabError::Internal(
            "factor evaluation market must be exactly \"CN\"".into(),
        ));
    }
    let direction = match direction_str {
        "long" => FactorDirection::Long,
        "reverse" => FactorDirection::Reverse,
        other => {
            return Err(LabError::Internal(format!(
                "factor direction must be \"long\"|\"reverse\" (got {other:?})"
            )));
        }
    };
    let operators = OperatorRegistry::platform();
    let mut parsed_items: Vec<(String, CheckedExpr)> = Vec::with_capacity(items.len());
    let mut failures: Vec<(String, String)> = Vec::new();
    let mut union_seen: BTreeSet<String> = BTreeSet::new();
    let mut union_fields: Vec<FieldName> = Vec::new();
    for (key, expr) in items {
        let base_expr = match parse_checked_program(expr, &operators) {
            Ok(e) => e,
            Err(error) => {
                failures.push((key.clone(), format!("[parse] {error:?}")));
                continue;
            }
        };
        if base_expr.root_frequency() != Frequency::D1 {
            failures.push((
                key.clone(),
                format!(
                    "[validate] eval_many_raw expects 1d expressions, got {:?}",
                    base_expr.root_frequency()
                ),
            ));
            continue;
        }
        let checked = match scheduler::factor_direction_expression(base_expr, direction, &operators)
        {
            Ok(c) => c,
            Err(error) => {
                failures.push((key.clone(), format!("[validate] {error:?}")));
                continue;
            }
        };
        if checked.referenced_fields().is_empty() {
            failures.push((
                key.clone(),
                "[validate] expression references no panel fields".into(),
            ));
            continue;
        }
        for field in checked.referenced_fields() {
            let name = union_field_name(field);
            if union_seen.insert(name) {
                union_fields.push(field.clone());
            }
        }
        parsed_items.push((key.clone(), checked));
    }
    if parsed_items.is_empty() {
        return Ok(RawFactorMatrixManyOutput {
            dates: Vec::new(),
            codes: Vec::new(),
            values: Vec::new(),
            failures,
        });
    }
    let (effective_universe, mask_step_specs) =
        resolve_effective_universe_and_mask_chain(lab, universe, mask);
    let mut mask_steps: Vec<(String, String, CheckedExpr)> =
        Vec::with_capacity(mask_step_specs.len());
    for (label, mask_src) in mask_step_specs {
        let parsed = parse_checked_program(&mask_src, &operators).map_err(|error| {
            LabError::Internal(format!(
                "mask expression {mask_src:?} parse failed: {error:?}"
            ))
        })?;
        for field in parsed.referenced_fields() {
            let name = union_field_name(field);
            if union_seen.insert(name) {
                union_fields.push(field.clone());
            }
        }
        mask_steps.push((label, mask_src, parsed));
    }
    union_fields.sort_by(|left, right| left.as_str().cmp(right.as_str()));
    union_fields.dedup_by(|left, right| left.as_str() == right.as_str());

    let inline_plan = build_inline_universe_plan(lab, &union_fields, Frequency::D1, &operators)?;
    let physical_fields = if inline_plan.is_empty() {
        union_fields
    } else {
        inline_plan.physical_union_fields.clone()
    };

    let refs =
        lab.factor_run_data_refs_for_fields(&physical_fields, Frequency::D1, effective_universe)?;
    let research_ctx = lab.research_ctx().ok_or_else(|| {
        LabError::Internal(
            "factor evaluation requires a research cutoff (call lab.set_cutoff(...))".into(),
        )
    })?;
    let task_id = crate::TaskId::new("eval_many_raw");
    let resolved = {
        let env_mut = lab.data_env.as_mut().ok_or_else(|| {
            LabError::Internal("factor evaluation requires a configured data environment".into())
        })?;
        scheduler::resolve_factor_panel_inputs_projected(
            env_mut,
            &refs,
            &physical_fields,
            Frequency::D1,
            &mut lab.audit,
            &task_id,
            research_ctx,
            Some(max_task_allocation_bytes),
            max_threads,
        )?
    };
    let assembly = {
        let env_mut = lab.data_env.as_mut().ok_or_else(|| {
            LabError::Internal("factor evaluation requires a configured data environment".into())
        })?;
        scheduler::assemble_factor_panel(
            env_mut,
            &refs,
            resolved,
            market,
            Frequency::D1,
            research_ctx,
            Some(max_task_allocation_bytes),
        )?
    };
    let scheduler::FactorPanelAssembly {
        panel,
        mut participation,
        ..
    } = assembly;
    let dates = panel.dates().to_vec();
    let instruments = panel.instruments().to_vec();
    let codes = super::t2_weights::resolve_symbols(lab, &instruments)?;
    let calendar_days = lab.full_trading_calendar_days();
    let primary_present = compute_primary_row_presence(
        lab,
        &panel,
        Frequency::D1,
        market,
        research_ctx,
        Some(max_task_allocation_bytes),
    )?;
    let engine = EvalEngine::new(&operators);
    let shared = inject_inline_universe_channels(
        panel,
        &inline_plan,
        market,
        &operators,
        &engine,
        participation.as_ref(),
        calendar_days.as_ref(),
    )?;
    let Some(ExprInput::Panel(panel_ref)) = shared.first() else {
        return Err(LabError::Internal(
            "eval_many_raw input carrier is not a Panel".into(),
        ));
    };
    let panel_actual = panel_bytes(panel_ref)?;
    if !mask_steps.is_empty() {
        participation = Some(build_dynamic_participation_chain(
            &shared,
            &mask_steps,
            market,
            &operators,
            &engine,
            participation,
            calendar_days.as_ref(),
        )?);
    }

    let mut prepared_list: Vec<(String, PreparedEvalRequest, u64)> =
        Vec::with_capacity(parsed_items.len());
    let cells = (dates.len() as u64).saturating_mul(instruments.len() as u64);
    let out_bytes = cells.saturating_mul(8);
    for (key, checked) in parsed_items {
        let prepared = match PreparedEvalRequest::new_shared(
            FactorId::unassigned(),
            checked,
            Arc::clone(&shared),
            market.to_string(),
            None,
            participation.clone(),
            &operators,
        ) {
            Ok(p) => p.with_calendar_days(calendar_days.clone()),
            Err(error) => {
                failures.push((key, format!("[prepare] {error:?}")));
                continue;
            }
        };
        let scratch = engine.estimate_memory(&prepared).unwrap_or(0) as u64;
        prepared_list.push((key, prepared, scratch.saturating_add(out_bytes)));
    }
    let retained_now = lab
        .data_env
        .as_ref()
        .map_or(0, |e| e.pool.retained_data_bytes())
        .saturating_add(lab.retained_session_cache_bytes())
        .saturating_add(panel_actual)
        .saturating_add(64 * 1024 * 1024);
    let mut workers = Workers::resolve(max_threads, true)?.capped(prepared_list.len().max(1));
    let max_job = prepared_list.iter().map(|x| x.2).max().unwrap_or(0);
    while workers.count() > 1
        && retained_now
            .saturating_add(workers.overhead()?)
            .saturating_add(max_job)
            > max_task_allocation_bytes
    {
        workers = workers.capped(workers.count() - 1);
    }
    let pool = ResearchPool::new(workers, retained_now, max_task_allocation_bytes)?;
    let job_costs: Vec<Result<u64, LabError>> = prepared_list.iter().map(|x| Ok(x.2)).collect();
    let mut values: Vec<(String, Vec<f64>)> = Vec::with_capacity(prepared_list.len());
    pool.stream(
        &job_costs,
        |idx, _grant| {
            let res = engine.evaluate_raw_matrix(&prepared_list[idx].1);
            Ok(res)
        },
        |idx, res| {
            let key = prepared_list[idx].0.clone();
            match res {
                Ok(mut vec) => {
                    if let Some(ref present) = primary_present {
                        for (v, &p) in vec.iter_mut().zip(present.iter()) {
                            if !p {
                                *v = f64::NAN;
                            }
                        }
                    }
                    values.push((key, vec));
                }
                Err(error) => failures.push((key, format!("[evaluate] {error:?}"))),
            }
            Ok(())
        },
    )?;
    Ok(RawFactorMatrixManyOutput {
        dates,
        codes,
        values,
        failures,
    })
}

/// Partition candidates into compact field-subset chunks so each batch shares
/// one small union panel that fits comfortably inside `max_bytes` while
/// amortizing panel assembly and maximizing `ResearchPool` concurrency.
pub fn plan_field_chunks(
    candidates: &[FactorMatrixCandidate],
    max_union_fields: usize,
    max_chunk_candidates: usize,
) -> Vec<Vec<FactorMatrixCandidate>> {
    let operators = OperatorRegistry::platform();
    let max_fields = max_union_fields.max(1);
    let max_chunk = max_chunk_candidates.max(1);
    let mut tagged: Vec<(Vec<String>, usize, FactorMatrixCandidate)> =
        Vec::with_capacity(candidates.len());
    for (orig_idx, cand) in candidates.iter().enumerate() {
        let mut fields: Vec<String> = match parse_checked_program(&cand.expression, &operators) {
            Ok(expr) => expr
                .referenced_fields()
                .iter()
                .map(|f| f.as_str().to_string())
                .collect(),
            Err(_) => Vec::new(),
        };
        fields.sort();
        fields.dedup();
        tagged.push((fields, orig_idx, cand.clone()));
    }
    // Sort by (field_count, field_names, original_index) so identical and
    // subset field signatures pack together cleanly.
    tagged.sort_by(|a, b| {
        a.0.len()
            .cmp(&b.0.len())
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut chunks: Vec<Vec<FactorMatrixCandidate>> = Vec::new();
    let mut cur_chunk: Vec<FactorMatrixCandidate> = Vec::new();
    let mut cur_fields: BTreeSet<String> = BTreeSet::new();
    for (fields, _, cand) in tagged {
        if fields.is_empty() {
            // Invalid or constant expressions go into a small chunk or current chunk.
            if cur_chunk.len() >= max_chunk {
                chunks.push(std::mem::take(&mut cur_chunk));
                cur_fields.clear();
            }
            cur_chunk.push(cand);
            continue;
        }
        let mut merged = cur_fields.clone();
        for f in &fields {
            merged.insert(f.clone());
        }
        let fits_fields = cur_chunk.is_empty() || merged.len() <= max_fields;
        let fits_count = cur_chunk.len() < max_chunk;
        if fits_fields && fits_count {
            cur_fields = merged;
            cur_chunk.push(cand);
        } else {
            if !cur_chunk.is_empty() {
                chunks.push(std::mem::take(&mut cur_chunk));
                cur_fields.clear();
            }
            for f in fields {
                cur_fields.insert(f);
            }
            cur_chunk.push(cand);
        }
    }
    if !cur_chunk.is_empty() {
        chunks.push(cur_chunk);
    }
    chunks
}

fn matrix_value_fingerprint(
    record: &FactorValueRecord,
    refs: &scheduler::FactorDataRefs,
    candidate_fields: &[FieldName],
    expression_key: &str,
    direction: &str,
    market: &str,
) -> Result<String, LabError> {
    use sha2::{Digest, Sha256};

    let expression_fields: BTreeSet<String> =
        candidate_fields.iter().map(union_field_name).collect();
    let used_datasets: BTreeSet<&str> = refs
        .inputs
        .iter()
        .filter(|input| {
            input.pool.columns.iter().any(|column| {
                let (_, name) = alfars_expr::ast::split_field(column);
                expression_fields.contains(name)
            })
        })
        .map(|input| input.pool.dataset.as_str())
        .collect();
    let mut sources: Vec<_> = record
        .input_version()
        .inputs
        .iter()
        .filter(|input| used_datasets.contains(input.version.dataset.as_str()))
        .map(|input| input.version.clone())
        .collect();
    sources.sort_by(|left, right| {
        (left.dataset.as_str(), left.fingerprint.as_str())
            .cmp(&(right.dataset.as_str(), right.fingerprint.as_str()))
    });
    sources.dedup_by(|left, right| {
        left.dataset == right.dataset && left.fingerprint == right.fingerprint
    });
    let panel_digest = crate::records::fast_panel_wire_digest(record.panel());
    let identity = serde_json::json!({
        "schema": "factor-matrix-value.v2",
        "expression_key": expression_key,
        "direction": direction,
        "market": market,
        "frequency_code": record.frequency_code(),
        "lag_sessions": record.lag_sessions(),
        "mask_fingerprint": record.mask_fingerprint(),
        "calendar_content_fingerprint": record.input_version().calendar.content_fingerprint,
        "sources": sources,
        "published_panel_digest": panel_digest,
    });
    let bytes = serde_json::to_vec(&identity).map_err(|error| {
        LabError::Internal(format!(
            "factor matrix value identity encode failed: {error}"
        ))
    })?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

fn union_field_name_count(fields: &[FieldName]) -> usize {
    fields
        .iter()
        .map(union_field_name)
        .collect::<BTreeSet<_>>()
        .len()
}

fn panel_datasets(lab: &super::AlfarsLab, panel: &Panel) -> Result<Vec<String>, LabError> {
    let env = lab
        .data_env
        .as_ref()
        .ok_or_else(|| LabError::Internal("factor matrix data environment missing".into()))?;
    let mut datasets = BTreeSet::new();
    for input in panel.version().inputs() {
        let metadata = env
            .env
            .registry
            .panel_metadata(&input.version.dataset)
            .map_err(|error| {
                LabError::Internal(format!("factor matrix dataset metadata: {error:?}"))
            })?;
        datasets.insert(metadata.name.to_string());
    }
    Ok(datasets.into_iter().collect())
}

#[cfg(test)]
mod research_driver {
    //! C0 research driver: a JSON request (path in `FACTOR_MATRIX_REQUEST`)
    //! runs the matrix core and writes an atomic `factor-matrix-manifest.v1`
    //! plus per-expression `FMV1` binary matrices. It is compiled only in the
    //! lib-test harness and is not a Python/Rust public API.

    use std::collections::BTreeSet;
    use std::fs::{self, File};
    use std::io::{BufWriter, Write};
    use std::path::{Path, PathBuf};

    use sha2::{Digest, Sha256};

    use alfars_audit::{AuditEngine, SignerHandle};
    use alfars_contracts::market::missing::MissingReason;
    use alfars_core::ids::{DataVersion, DatasetHandle, SchemaVersion, StorageHandle};
    use alfars_core::time::{
        Clock, Date, DateRange, Frequency, SystemClock, Timestamp, TradingDate,
    };
    use alfars_data::{DataPool, catalog_frequency_label, from_config};
    use alfars_expr::OperatorRegistry;
    use alfars_expr::legacy::registry::GateEvidence;
    use alfars_persistence::PersistenceStore;

    use super::super::AlfarsLab;
    use super::super::error::LabError;
    use super::super::factor_research::FactorCandidateSpec;
    use super::super::records::FactorValueRecord;
    use super::super::scheduler;
    use super::{
        FactorMatrixCandidate, FactorMatrixFailure, FactorMatrixOutcome, FactorMatrixPanelMeta,
        FactorMatrixRequest, FactorMatrixResource, FactorMatrixTimings, FactorMatrixValue,
        FactorMatrixValueMeta, direction_of, run_factor_matrix,
    };

    const REQUEST_SCHEMA: &str = "factor-matrix-request.v1";
    const MANIFEST_SCHEMA: &str = "factor-matrix-manifest.v1";
    const VALUE_MAGIC: &[u8; 4] = b"FMV1";

    #[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct UniverseSpec {
        pub name: String,
        pub base: String,
        #[serde(default)]
        pub exclude: Vec<String>,
    }

    #[derive(Debug, Clone, serde::Deserialize)]
    #[serde(untagged)]
    enum CutoffSpec {
        Text(String),
        Micros(u64),
    }

    #[derive(Debug, Clone, serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct DriverRequest {
        schema_version: String,
        config: String,
        #[serde(default)]
        config_sha256: Option<String>,
        cutoff: CutoffSpec,
        data_range: [String; 2],
        market: String,
        frequency: String,
        universe: Option<UniverseSpec>,
        candidates: Vec<FactorMatrixCandidate>,
        max_task_allocation_bytes: u64,
        output_dir: String,
        #[serde(default)]
        output_dates: serde_json::Value,
        #[serde(default)]
        evidence: Option<GateEvidence>,
        /// Keys whose matrix values are compared against a per-expression
        /// FactorRun in the same process (pilot parity gate). Empty skips it.
        #[serde(default)]
        parity_keys: Vec<String>,
        #[serde(default)]
        request_id: String,
    }

    #[derive(Debug, Clone, serde::Serialize)]
    struct CandidateIdentity {
        key: String,
        expression: String,
        direction: String,
        class: Option<String>,
    }

    #[derive(Debug, Clone, serde::Serialize)]
    struct RequestIdentity {
        schema_version: String,
        config_sha256: String,
        code_git_hash: String,
        cutoff_micros: u64,
        data_range: [String; 2],
        market: String,
        frequency: String,
        universe: Option<UniverseSpec>,
        candidates: Vec<CandidateIdentity>,
        max_task_allocation_bytes: u64,
        output_dates: Vec<String>,
    }

    #[derive(Debug, Clone, serde::Serialize)]
    struct ManifestValue {
        #[serde(flatten)]
        meta: FactorMatrixValueMeta,
        /// Process-local reservation id, if the request carried evidence.
        /// This is provenance for the contract gate, not a matrix identity.
        #[serde(skip_serializing_if = "Option::is_none")]
        reserved_factor_id: Option<u64>,
        path: String,
        format: &'static str,
        dates_emitted: usize,
        full_dates: usize,
        full_instruments: usize,
    }

    #[derive(Debug, Clone, serde::Serialize)]
    struct Summary {
        expressions: usize,
        succeeded: usize,
        failed: usize,
        groups: usize,
    }

    #[derive(Debug, Clone, serde::Serialize)]
    struct ParityResult {
        key: String,
        expression: String,
        factor_id: u64,
        values_equal: bool,
        missing_equal: bool,
        dates_equal: bool,
        instruments_equal: bool,
        max_abs_diff: Option<f64>,
        finite_cells: usize,
        matrix_fingerprint: String,
        factor_run_fingerprint: String,
        factor_run_seconds: f64,
    }

    struct MatrixSnapshot {
        values: Vec<Option<f64>>,
        missing: Vec<Option<MissingReason>>,
        dates: Vec<TradingDate>,
        instruments: Vec<alfars_core::ids::InstrumentId>,
        matrix_fingerprint: String,
    }

    #[derive(Debug, Clone, serde::Serialize)]
    struct Manifest {
        schema_version: &'static str,
        request_id: String,
        request_fingerprint: String,
        code_git_hash: String,
        config_sha256: String,
        market: String,
        frequency: String,
        window: [String; 2],
        cutoff_micros: u64,
        data_range: [String; 2],
        universe: Option<UniverseSpec>,
        panel: FactorMatrixPanelMeta,
        values: Vec<ManifestValue>,
        failures: Vec<FactorMatrixFailure>,
        parity: Vec<ParityResult>,
        resource: FactorMatrixResource,
        timings: FactorMatrixTimings,
        summary: Summary,
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    fn parse_cutoff(spec: &CutoffSpec) -> Result<Timestamp, LabError> {
        match spec {
            CutoffSpec::Micros(micros) => Ok(Timestamp::from_micros(*micros)),
            CutoffSpec::Text(text) => {
                if let Ok(micros) = text.parse::<u64>() {
                    return Ok(Timestamp::from_micros(micros));
                }
                let parsed = chrono::DateTime::parse_from_rfc3339(text).map_err(|error| {
                    LabError::Internal(format!(
                        "factor matrix cutoff {text:?} is neither microseconds nor RFC3339: {error}"
                    ))
                })?;
                let micros = parsed.timestamp_micros();
                if micros < 0 {
                    return Err(LabError::Internal(
                        "factor matrix cutoff precedes the Unix epoch".into(),
                    ));
                }
                Ok(Timestamp::from_micros(micros as u64))
            }
        }
    }

    pub fn parse_frequency(label: &str) -> Result<Frequency, LabError> {
        match label {
            "1d" => Ok(Frequency::D1),
            "1q" => Ok(Frequency::Q1),
            other => Err(LabError::Internal(format!(
                "factor matrix frequency {other:?} is not executable (accepts \"1d\" and \"1q\")"
            ))),
        }
    }

    fn parse_date(text: &str) -> Result<Date, LabError> {
        let mut parts = text.split('-');
        let year = parts
            .next()
            .and_then(|value| value.parse::<i32>().ok())
            .ok_or_else(|| LabError::Internal(format!("factor matrix invalid date {text:?}")))?;
        let month = parts
            .next()
            .and_then(|value| value.parse::<u8>().ok())
            .ok_or_else(|| LabError::Internal(format!("factor matrix invalid date {text:?}")))?;
        let day = parts
            .next()
            .and_then(|value| value.parse::<u8>().ok())
            .ok_or_else(|| LabError::Internal(format!("factor matrix invalid date {text:?}")))?;
        if parts.next().is_some() {
            return Err(LabError::Internal(format!(
                "factor matrix invalid date {text:?}"
            )));
        }
        Date::from_civil(year, month, day)
            .ok_or_else(|| LabError::Internal(format!("factor matrix invalid date {text:?}")))
    }

    fn parse_output_dates(value: &serde_json::Value) -> Result<Vec<u32>, LabError> {
        match value {
            serde_json::Value::Null => Ok(Vec::new()),
            serde_json::Value::String(text) if text == "all" => Ok(Vec::new()),
            serde_json::Value::Array(items) => {
                let mut days = Vec::new();
                for item in items {
                    let text = item.as_str().ok_or_else(|| {
                        LabError::Internal(
                            "factor matrix output_dates entries must be YYYY-MM-DD strings".into(),
                        )
                    })?;
                    days.push(parse_date(text)?.days());
                }
                days.sort_unstable();
                days.dedup();
                Ok(days)
            }
            other => Err(LabError::Internal(format!(
                "factor matrix output_dates must be \"all\" or a date array, got {other}"
            ))),
        }
    }

    fn build_research_lab(config: &Path) -> Result<AlfarsLab, LabError> {
        let env = from_config(config).map_err(|error| {
            LabError::Internal(format!("factor matrix config startup failed: {error:?}"))
        })?;
        let clock: Box<dyn Clock> = Box::new(SystemClock::new());
        let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(0));
        let mut lab = AlfarsLab::new(
            clock,
            PersistenceStore::new(
                StorageHandle::new(0),
                format!("factor-matrix-{}", std::process::id()),
            ),
            audit,
        );
        let route_1d = env
            .routes
            .get("1d")
            .cloned()
            .unwrap_or_else(|| "none".to_string());
        let version = DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!("factor-matrix:{}:{}", env.scope, route_1d),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        lab.bind_data_pool(DataPool::new(version));
        lab.bind_profile(&env.scope, None);
        lab.bind_data_env(env);
        Ok(lab)
    }

    fn reserve_candidates(
        lab: &mut AlfarsLab,
        universe: &UniverseSpec,
        candidates: &[FactorMatrixCandidate],
        evidence: &GateEvidence,
    ) -> Result<std::collections::BTreeMap<String, u64>, LabError> {
        let mut reserved = std::collections::BTreeMap::new();
        for candidate in candidates {
            let direction = direction_of(candidate)?;
            let spec = FactorCandidateSpec {
                name: candidate.name.clone(),
                tags: candidate.aliases.clone(),
                expression: candidate.expression.clone(),
                evidence: evidence.clone(),
                market: "CN".to_string(),
                universe: universe.name.clone(),
                direction,
                supersedes: None,
                revision_reason: None,
            };
            let reservation = lab.reserve_factor_candidate(&spec)?;
            // The reservation is the contract/evidence validation step. The
            // matrix result is not a stable-release stamp (no warehouse id,
            // no stable owner binding), so the process-local reservation id
            // is reported in the manifest but never used as the evaluation
            // identity; `run_factor_run`'s stable-release scope revalidation
            // applies to its own stamped records, not to this research path.
            reserved.insert(candidate.key.clone(), reservation.local_factor_id.as_u64());
        }
        Ok(reserved)
    }

    fn missing_code(reason: Option<MissingReason>) -> u8 {
        match reason {
            None => 0,
            Some(MissingReason::Missing) => 1,
            Some(MissingReason::NotTradable) => 2,
            Some(MissingReason::Zero) => 3,
            Some(MissingReason::NotInUniverse) => 4,
        }
    }

    fn write_value_file(
        path: &Path,
        value: &FactorMatrixValue,
        selected_days: &[u32],
    ) -> std::io::Result<usize> {
        let record = &value.record;
        let panel = record.panel();
        let dates = record.dates();
        let instruments = record.instruments();
        let columns = instruments.len();
        let selected: Vec<usize> = dates
            .iter()
            .enumerate()
            .filter(|(_, date)| {
                selected_days.is_empty()
                    || alfars_core::time::Date::try_from(**date)
                        .is_ok_and(|d| selected_days.contains(&d.days()))
            })
            .map(|(index, _)| index)
            .collect();
        let mut writer = BufWriter::new(File::create(path)?);
        writer.write_all(VALUE_MAGIC)?;
        writer.write_all(&(dates.len() as u32).to_le_bytes())?;
        writer.write_all(&(instruments.len() as u32).to_le_bytes())?;
        writer.write_all(&(selected.len() as u32).to_le_bytes())?;
        for index in &selected {
            let day = alfars_core::time::Date::try_from(dates[*index])
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
            writer.write_all(&day.days().to_le_bytes())?;
        }
        for instrument in instruments {
            writer.write_all(&instrument.as_u64().to_le_bytes())?;
        }
        for index in &selected {
            let start = index * columns;
            for cell in start..start + columns {
                let value = panel.values[cell].unwrap_or(f64::NAN);
                writer.write_all(&value.to_le_bytes())?;
            }
        }
        for index in &selected {
            let start = index * columns;
            for missing in &panel.missing[start..start + columns] {
                writer.write_all(&[missing_code(missing.clone())])?;
            }
        }
        writer.flush()?;
        let bytes = fs::metadata(path)?.len() as usize;
        Ok(bytes)
    }

    fn safe_filename(index: usize, key: &str) -> String {
        let sanitized: String = key
            .chars()
            .map(|ch| {
                if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
                    ch
                } else {
                    '_'
                }
            })
            .collect();
        let sanitized = if sanitized.is_empty() {
            "expression".to_string()
        } else {
            sanitized
        };
        format!("{index:03}-{sanitized}.fmv")
    }

    fn write_manifest(path: &Path, manifest: &Manifest) -> Result<(), LabError> {
        let bytes = serde_json::to_vec_pretty(manifest).map_err(|error| {
            LabError::Internal(format!("factor matrix manifest encode failed: {error}"))
        })?;
        fs::write(path, bytes).map_err(|error| {
            LabError::Internal(format!(
                "factor matrix manifest write failed at {}: {error}",
                path.display()
            ))
        })
    }

    fn run_parity(
        lab: &mut AlfarsLab,
        candidates: &[FactorMatrixCandidate],
        parity_keys: &[String],
        reserved: &std::collections::BTreeMap<String, u64>,
        universe: Option<&UniverseSpec>,
        frequency: Frequency,
        market: &str,
        cap: u64,
        snapshots: &std::collections::BTreeMap<String, MatrixSnapshot>,
    ) -> Result<Vec<ParityResult>, LabError> {
        let mut results = Vec::new();
        for key in parity_keys {
            let candidate = candidates
                .iter()
                .find(|candidate| &candidate.key == key)
                .ok_or_else(|| {
                    LabError::Internal(format!(
                        "factor matrix parity key {key:?} is not in the request"
                    ))
                })?;
            let factor_id = *reserved.get(key).ok_or_else(|| {
                LabError::Internal(format!(
                    "factor matrix parity key {key:?} has no reservation (evidence required)"
                ))
            })?;
            let snapshot = snapshots.get(key).ok_or_else(|| {
                LabError::Internal(format!(
                    "factor matrix parity key {key:?} has no matrix value"
                ))
            })?;
            let expression = alfars_expr::parse_checked_program(
                &candidate.expression,
                &OperatorRegistry::platform(),
            )
            .map_err(|error| {
                LabError::Internal(format!(
                    "factor matrix parity expression parse failed: {error:?}"
                ))
            })?;
            let mut refs = lab.factor_run_data_refs_for_fields(
                expression.referenced_fields(),
                frequency,
                universe.map(|universe| universe.name.as_str()),
            )?;
            refs.direction = Some(candidate.direction.clone());
            refs.max_task_allocation_bytes = Some(cap);
            let inputs = [
                factor_id.to_string(),
                candidate.expression.clone(),
                market.to_string(),
                serde_json::to_string(&refs).map_err(|error| {
                    LabError::Internal(format!("factor matrix parity refs encode failed: {error}"))
                })?,
            ];
            let research_ctx = lab.research_ctx().ok_or_else(|| {
                LabError::Internal("factor matrix parity requires set_cutoff".into())
            })?;
            let task_id = scheduler::TaskId::new(format!("factor-matrix-parity-{}", candidate.key));
            let started = std::time::Instant::now();
            let artifact = scheduler::run_factor_run(
                &inputs,
                &lab.registry,
                lab.data_env.as_mut(),
                &mut lab.audit,
                &task_id,
                research_ctx,
            )?;
            let factor_run_seconds = started.elapsed().as_secs_f64();
            let json = artifact.strip_prefix("factorvalue:").ok_or_else(|| {
                LabError::Internal("factor matrix parity FactorRun artifact missing".into())
            })?;
            let registry = &lab
                .data_env
                .as_ref()
                .ok_or_else(|| LabError::Internal("factor matrix data environment missing".into()))?
                .env
                .registry;
            let record = FactorValueRecord::decode(json, Some(registry)).map_err(|error| {
                LabError::Internal(format!(
                    "factor matrix parity record decode failed: {error:?}"
                ))
            })?;
            let values_equal = record.values() == snapshot.values.as_slice();
            let missing_equal = record.panel().missing == snapshot.missing;
            let dates_equal = record.dates() == snapshot.dates.as_slice();
            let instruments_equal = record.instruments() == snapshot.instruments.as_slice();
            let max_abs_diff = record
                .values()
                .iter()
                .zip(&snapshot.values)
                .filter_map(|(left, right)| match (left, right) {
                    (Some(left), Some(right)) => Some((left - right).abs()),
                    _ => None,
                })
                .fold(None, |max: Option<f64>, diff| {
                    Some(max.map_or(diff, |current| current.max(diff)))
                });
            if !(values_equal && missing_equal && dates_equal && instruments_equal) {
                return Err(LabError::Internal(format!(
                    "factor matrix parity failed for {key:?}: values={values_equal} missing={missing_equal} dates={dates_equal} instruments={instruments_equal} max_abs_diff={max_abs_diff:?}"
                )));
            }
            results.push(ParityResult {
                key: candidate.key.clone(),
                expression: candidate.expression.clone(),
                factor_id,
                values_equal,
                missing_equal,
                dates_equal,
                instruments_equal,
                max_abs_diff,
                finite_cells: record
                    .values()
                    .iter()
                    .filter(|value| value.is_some())
                    .count(),
                matrix_fingerprint: snapshot.matrix_fingerprint.clone(),
                factor_run_fingerprint: record.deterministic_fingerprint().to_string(),
                factor_run_seconds,
            });
        }
        Ok(results)
    }

    fn run_driver(request: DriverRequest) -> Result<(), LabError> {
        if request.schema_version != REQUEST_SCHEMA {
            return Err(LabError::Internal(format!(
                "factor matrix request schema must be {REQUEST_SCHEMA:?}, got {:?}",
                request.schema_version
            )));
        }
        let config_path = PathBuf::from(&request.config);
        let config_bytes = fs::read(&config_path).map_err(|error| {
            LabError::Internal(format!(
                "factor matrix config {} read failed: {error}",
                config_path.display()
            ))
        })?;
        let config_sha256 = sha256_hex(&config_bytes);
        if let Some(expected) = &request.config_sha256
            && expected.to_ascii_lowercase() != config_sha256
        {
            return Err(LabError::Internal(format!(
                "factor matrix config_sha256 mismatch: request {expected}, file {config_sha256}"
            )));
        }
        let cutoff = parse_cutoff(&request.cutoff)?;
        let range_start = parse_date(&request.data_range[0])?;
        let range_end = parse_date(&request.data_range[1])?;
        let data_range = DateRange::new(range_start, range_end).ok_or_else(|| {
            LabError::Internal("factor matrix data_range start is after end".into())
        })?;
        let frequency = parse_frequency(&request.frequency)?;
        let selected_days = parse_output_dates(&request.output_dates)?;
        let mut universe = request.universe.clone();
        if let Some(universe) = &mut universe {
            universe.exclude.sort();
            universe.exclude.dedup();
        }
        let candidates = request.candidates.clone();
        let identity_candidates: Vec<CandidateIdentity> = candidates
            .iter()
            .map(|candidate| CandidateIdentity {
                key: candidate.key.clone(),
                expression: candidate.expression.clone(),
                direction: candidate.direction.clone(),
                class: candidate.class.clone(),
            })
            .collect();
        let identity = RequestIdentity {
            schema_version: REQUEST_SCHEMA.to_string(),
            config_sha256: config_sha256.clone(),
            code_git_hash: alfars_core::provenance::git_hash().to_string(),
            cutoff_micros: cutoff.micros(),
            data_range: request.data_range.clone(),
            market: request.market.clone(),
            frequency: request.frequency.clone(),
            universe: universe.clone(),
            candidates: identity_candidates,
            max_task_allocation_bytes: request.max_task_allocation_bytes,
            output_dates: if selected_days.is_empty() {
                vec!["all".to_string()]
            } else {
                selected_days
                    .iter()
                    .map(|days| {
                        chrono::NaiveDate::try_from(Date::from_days(*days)).map_or_else(
                            |_| format!("day({days})"),
                            |nd| nd.format("%Y-%m-%d").to_string(),
                        )
                    })
                    .collect()
            },
        };
        let identity_bytes = serde_json::to_vec(&identity).map_err(|error| {
            LabError::Internal(format!(
                "factor matrix request identity encode failed: {error}"
            ))
        })?;
        let request_fingerprint = sha256_hex(&identity_bytes);

        let output_dir = PathBuf::from(&request.output_dir);
        if output_dir.exists() {
            if !output_dir.is_dir() {
                return Err(LabError::Internal(format!(
                    "factor matrix output_dir {} is not a directory",
                    output_dir.display()
                )));
            }
            if output_dir
                .read_dir()
                .map_err(|error| {
                    LabError::Internal(format!(
                        "factor matrix output_dir {} read failed: {error}",
                        output_dir.display()
                    ))
                })?
                .next()
                .is_some()
            {
                return Err(LabError::Internal(format!(
                    "factor matrix output_dir {} must be empty or absent",
                    output_dir.display()
                )));
            }
            fs::remove_dir(&output_dir).map_err(|error| {
                LabError::Internal(format!(
                    "factor matrix empty output_dir {} removal failed: {error}",
                    output_dir.display()
                ))
            })?;
        }
        let tmp_dir = PathBuf::from(format!(
            "{}.tmp.{}",
            output_dir.display(),
            std::process::id()
        ));
        if tmp_dir.exists() {
            return Err(LabError::Internal(format!(
                "factor matrix temporary output {} already exists",
                tmp_dir.display()
            )));
        }
        fs::create_dir_all(tmp_dir.join("values")).map_err(|error| {
            LabError::Internal(format!(
                "factor matrix temporary output {} create failed: {error}",
                tmp_dir.display()
            ))
        })?;
        let result = (|| -> Result<(), LabError> {
            let mut lab = build_research_lab(&config_path)?;
            lab.set_cutoff(cutoff)?;
            lab.set_data_range(data_range)?;
            if let Some(universe) = &universe {
                lab.universe_define(
                    &universe.name,
                    &universe.base,
                    universe.exclude.clone(),
                    None,
                )?;
            }
            let reserved = if let Some(evidence) = &request.evidence {
                let universe = universe.as_ref().ok_or_else(|| {
                    LabError::Internal(
                        "factor matrix evidence/reservation requires an explicit universe".into(),
                    )
                })?;
                reserve_candidates(&mut lab, universe, &candidates, evidence)?
            } else {
                std::collections::BTreeMap::new()
            };
            let run_request = FactorMatrixRequest {
                universe: universe.as_ref().map(|universe| universe.name.as_str()),
                mask: None,
                frequency,
                market: &request.market,
                candidates: &candidates,
                max_task_allocation_bytes: request.max_task_allocation_bytes,
                max_threads: None,
                cache_dir: None,
                caller_retained_bytes: 0,
            };
            let mut paths = std::collections::BTreeMap::new();
            let mut snapshots = std::collections::BTreeMap::new();
            let parity_keys: std::collections::BTreeSet<String> =
                request.parity_keys.iter().cloned().collect();
            let mut write_seconds = 0.0;
            let mut outcome = run_factor_matrix(&mut lab, &run_request, &mut |value| {
                if parity_keys.contains(&value.meta.key) {
                    snapshots.insert(
                        value.meta.key.clone(),
                        MatrixSnapshot {
                            values: value.record.panel().values.clone(),
                            missing: value.record.panel().missing.clone(),
                            dates: value.record.dates().to_vec(),
                            instruments: value.record.instruments().to_vec(),
                            matrix_fingerprint: value.meta.matrix_value_fingerprint.clone(),
                        },
                    );
                }
                let index = paths.len();
                let filename = safe_filename(index, &value.meta.key);
                let write_started = std::time::Instant::now();
                write_value_file(
                    &tmp_dir.join("values").join(&filename),
                    &value,
                    &selected_days,
                )
                .map_err(|error| {
                    LabError::Internal(format!(
                        "factor matrix value write failed for {:?}: {error}",
                        value.meta.key
                    ))
                })?;
                write_seconds += write_started.elapsed().as_secs_f64();
                paths.insert(value.meta.key.clone(), format!("values/{filename}"));
                Ok(())
            })?;
            outcome.timings.write_seconds = write_seconds;
            let parity = run_parity(
                &mut lab,
                &candidates,
                &request.parity_keys,
                &reserved,
                universe.as_ref(),
                frequency,
                &request.market,
                request.max_task_allocation_bytes,
                &snapshots,
            )?;
            let values: Vec<ManifestValue> = outcome
                .values
                .iter()
                .map(|meta| {
                    let path = paths.get(&meta.key).cloned().ok_or_else(|| {
                        LabError::Internal(format!(
                            "factor matrix value path missing for {:?}",
                            meta.key
                        ))
                    })?;
                    let dates_emitted = if selected_days.is_empty() {
                        meta.dates
                    } else {
                        selected_days.len().min(meta.dates)
                    };
                    Ok(ManifestValue {
                        meta: meta.clone(),
                        reserved_factor_id: reserved.get(&meta.key).copied(),
                        path,
                        format: "FMV1-long-binary",
                        dates_emitted,
                        full_dates: meta.dates,
                        full_instruments: meta.instruments,
                    })
                })
                .collect::<Result<Vec<_>, LabError>>()?;
            let manifest = Manifest {
                schema_version: MANIFEST_SCHEMA,
                request_id: request.request_id.clone(),
                request_fingerprint,
                code_git_hash: alfars_core::provenance::git_hash().to_string(),
                config_sha256,
                market: request.market.clone(),
                frequency: catalog_frequency_label(frequency).to_string(),
                window: outcome.panel.window.clone(),
                cutoff_micros: cutoff.micros(),
                data_range: request.data_range.clone(),
                universe,
                panel: outcome.panel.clone(),
                values,
                failures: outcome.failures.clone(),
                parity,
                resource: outcome.resource.clone(),
                timings: outcome.timings.clone(),
                summary: Summary {
                    expressions: candidates.len(),
                    succeeded: outcome.values.len(),
                    failed: outcome.failures.len(),
                    groups: 1,
                },
            };
            write_manifest(&tmp_dir.join("manifest.json"), &manifest)?;
            Ok(())
        })();
        match result {
            Ok(()) => {
                fs::rename(&tmp_dir, &output_dir).map_err(|error| {
                    LabError::Internal(format!(
                        "factor matrix output rename {} -> {} failed: {error}",
                        tmp_dir.display(),
                        output_dir.display()
                    ))
                })?;
                Ok(())
            }
            Err(error) => {
                let _ = fs::remove_dir_all(&tmp_dir);
                Err(error)
            }
        }
    }

    pub fn driver_from_request_json(bytes: &[u8]) -> Result<(), LabError> {
        let request: DriverRequest = serde_json::from_slice(bytes).map_err(|error| {
            LabError::Internal(format!("factor matrix request JSON invalid: {error}"))
        })?;
        run_driver(request)
    }

    #[test]
    #[ignore = "research matrix job; run explicitly with FACTOR_MATRIX_REQUEST"]
    fn research_factor_matrix_sweep() {
        let bytes = match std::env::var_os("FACTOR_MATRIX_REQUEST") {
            Some(path) => fs::read(&path).unwrap_or_else(|error| {
                panic!(
                    "FACTOR_MATRIX_REQUEST {} read failed: {error}",
                    Path::new(&path).display()
                )
            }),
            None => std::env::var("FACTOR_MATRIX_REQUEST_JSON")
                .expect(
                    "set FACTOR_MATRIX_REQUEST to an absolute request JSON path or \
                     FACTOR_MATRIX_REQUEST_JSON to the request document",
                )
                .into_bytes(),
        };
        driver_from_request_json(&bytes).unwrap_or_else(|error| {
            panic!("factor matrix research driver failed: {error}");
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::AlfarsLab;
    use super::*;
    use alfars_audit::{AuditEngine, SignerHandle};
    use alfars_contracts::market::missing::MissingReason;
    use alfars_core::ids::{DataVersion, DatasetHandle, SchemaVersion, StorageHandle};
    use alfars_core::time::{Clock, DateRange, Frequency, SystemClock, Timestamp, TradingDate};
    use alfars_data::DataPool;
    use alfars_data::testkit::tushare_daily_two_symbols_three_days;
    use alfars_persistence::PersistenceStore;

    #[derive(Debug, Clone, PartialEq)]
    struct Snapshot {
        values: Vec<Option<f64>>,
        missing: Vec<Option<MissingReason>>,
        dates: Vec<TradingDate>,
        instruments: Vec<alfars_core::ids::InstrumentId>,
        factor_fingerprint: String,
        matrix_fingerprint: String,
        input_version_fingerprint: String,
        panel_fingerprint: String,
    }

    fn snapshot(value: &FactorMatrixValue) -> Snapshot {
        Snapshot {
            values: value.record.panel().values.clone(),
            missing: value.record.panel().missing.clone(),
            dates: value.record.dates().to_vec(),
            instruments: value.record.instruments().to_vec(),
            factor_fingerprint: value.meta.factor_value_fingerprint.clone(),
            matrix_fingerprint: value.meta.matrix_value_fingerprint.clone(),
            input_version_fingerprint: value.meta.input_version_fingerprint.clone(),
            panel_fingerprint: value.meta.panel_fingerprint.clone(),
        }
    }

    struct FixtureMeta {
        dataset: String,
        symbols: Vec<String>,
        window: DateRange,
    }

    fn fixture_lab(anchor: &str) -> (AlfarsLab, FixtureMeta) {
        let fixture = tushare_daily_two_symbols_three_days(anchor);
        let window = fixture.window;
        let meta = FixtureMeta {
            dataset: fixture.table.0.clone(),
            symbols: fixture.symbols.clone(),
            window,
        };
        let cutoff = Timestamp::from_micros((window.end().days() as u64 + 1) * 86_400_000_000);
        let clock: Box<dyn Clock> = Box::new(SystemClock::new());
        let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(7));
        let mut lab = AlfarsLab::new(
            clock,
            PersistenceStore::new(
                StorageHandle::new(7),
                format!("factor-matrix-test-{anchor}"),
            ),
            audit,
        );
        lab.set_cutoff(cutoff).expect("test cutoff");
        lab.set_data_range(window).expect("test data range");
        let mut env = fixture.env;
        let route_1d = fixture.table.0.clone();
        env.routes.insert("1d".to_string(), route_1d.clone());
        let version = DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!("factor-matrix-test:{}:{route_1d}", env.scope),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        lab.bind_data_pool(DataPool::new(version));
        lab.bind_profile(&env.scope, None);
        lab.bind_data_env(env);
        (lab, meta)
    }

    fn candidate(key: &str, expression: &str) -> FactorMatrixCandidate {
        FactorMatrixCandidate {
            key: key.to_string(),
            aliases: Vec::new(),
            name: key.to_string(),
            expression: expression.to_string(),
            direction: "long".to_string(),
            class: None,
            factor_id: None,
        }
    }

    fn run_collect(
        lab: &mut AlfarsLab,
        candidates: &[FactorMatrixCandidate],
        cap: u64,
    ) -> Result<(FactorMatrixOutcome, Vec<Snapshot>), LabError> {
        let request = FactorMatrixRequest {
            universe: None,
            mask: None,
            frequency: Frequency::D1,
            market: "CN",
            candidates,
            max_task_allocation_bytes: cap,
            max_threads: None,
            cache_dir: None,
            caller_retained_bytes: 0,
        };
        let mut captured = Vec::new();
        let outcome = run_factor_matrix(lab, &request, &mut |value| {
            captured.push(snapshot(&value));
            Ok(())
        })?;
        Ok((outcome, captured))
    }

    #[test]
    fn factor_matrix_batch_matches_single_expressions() {
        let (mut lab, _meta) = fixture_lab("factor_matrix_batch_matches_single_expressions");
        let expressions = [
            ("ts", "ts_mean(1d:close,2)"),
            ("cs", "cs_rank(1d:close)"),
            ("mix", "1d:close / 1d:open"),
        ];
        let batch: Vec<FactorMatrixCandidate> = expressions
            .iter()
            .map(|(key, expression)| candidate(key, expression))
            .collect();
        let (batch_outcome, batch_values) =
            run_collect(&mut lab, &batch, 8 * 1024 * 1024 * 1024).expect("batch matrix");
        assert_eq!(batch_outcome.values.len(), expressions.len());
        assert!(batch_outcome.failures.is_empty());
        for (index, (key, expression)) in expressions.iter().enumerate() {
            let single = [candidate(key, expression)];
            let (single_outcome, single_values) =
                run_collect(&mut lab, &single, 8 * 1024 * 1024 * 1024).expect("single matrix");
            assert_eq!(single_outcome.values.len(), 1);
            assert_eq!(batch_values[index].values, single_values[0].values);
            assert_eq!(batch_values[index].missing, single_values[0].missing);
            assert_eq!(batch_values[index].dates, single_values[0].dates);
            assert_eq!(
                batch_values[index].instruments,
                single_values[0].instruments
            );
            assert_eq!(
                batch_values[index].matrix_fingerprint,
                single_values[0].matrix_fingerprint
            );
            // The union panel fingerprint legitimately differs from a
            // single-expression panel (PanelVersion commits the field set).
            // The cohort-independent value identity above is what must match.
            assert_eq!(
                batch_values[index].panel_fingerprint,
                batch_outcome.panel.panel_fingerprint
            );
            assert_eq!(
                single_values[0].panel_fingerprint,
                single_outcome.panel.panel_fingerprint
            );
        }
    }

    #[test]
    fn factor_matrix_expression_error_isolation() {
        let (mut lab, _meta) = fixture_lab("factor_matrix_expression_error_isolation");
        let candidates = [
            candidate("ok", "1d:close / 1d:open"),
            candidate("broken", "1d:close +"),
            candidate("ok2", "ts_mean(1d:close,2)"),
        ];
        let (outcome, values) =
            run_collect(&mut lab, &candidates, 8 * 1024 * 1024 * 1024).expect("matrix");
        assert_eq!(outcome.values.len(), 2);
        assert_eq!(outcome.failures.len(), 1);
        assert_eq!(outcome.failures[0].key, "broken");
        assert_eq!(outcome.failures[0].stage, "validate");
        assert_eq!(values.len(), 2);
    }

    #[test]
    fn factor_matrix_ts_cs_share_one_panel() {
        let (mut lab, _meta) = fixture_lab("factor_matrix_ts_cs_share_one_panel");
        let candidates = [
            candidate("ts", "ts_mean(1d:close,2)"),
            candidate("cs", "cs_rank(1d:close)"),
        ];
        let (outcome, values) =
            run_collect(&mut lab, &candidates, 8 * 1024 * 1024 * 1024).expect("matrix");
        assert_eq!(outcome.values.len(), 2);
        assert!(outcome.failures.is_empty());
        assert_eq!(values[0].panel_fingerprint, values[1].panel_fingerprint);
        assert_eq!(
            values[0].input_version_fingerprint,
            values[1].input_version_fingerprint
        );
        assert_eq!(values[0].panel_fingerprint, outcome.panel.panel_fingerprint);
        assert_eq!(outcome.panel.field_union, vec!["close".to_string()]);
    }

    #[test]
    fn factor_matrix_cap_precedes_assembly() {
        let (mut lab, _meta) = fixture_lab("factor_matrix_cap_precedes_assembly");
        let candidates = [candidate("ts", "ts_mean(1d:close,2)")];
        let error = run_collect(&mut lab, &candidates, 1).expect_err("cap must reject");
        assert!(
            matches!(error, LabError::ResourceLimit { ref detail } if detail.contains("planned peak")),
            "unexpected cap error: {error:?}"
        );
    }

    fn register_factor(lab: &mut AlfarsLab, expression: &str) -> u64 {
        let evidence = serde_json::json!({
            "definition_doc": "factor matrix unit test",
            "inspection_report": "factor matrix unit test",
            "code_id": "factor_matrix",
            "dependency_data": [],
            "version": "v1",
            "author": "tester",
        })
        .to_string();
        let artifact = crate::scheduler::run_factor_register(
            &[
                expression.to_string(),
                evidence,
                "CN".to_string(),
                "[]".to_string(),
            ],
            &mut lab.registry,
            &mut lab.tags,
        )
        .expect("factor register");
        artifact
            .strip_prefix("factor:")
            .expect("factor artifact")
            .parse()
            .expect("factor id")
    }

    fn factor_run_record(
        lab: &mut AlfarsLab,
        meta: &FixtureMeta,
        factor_id: u64,
        expression: &str,
        columns: &[&str],
    ) -> crate::records::FactorValueRecord {
        let refs = crate::scheduler::FactorDataRefs {
            direction: Some("long".to_string()),
            universe: None,
            mask: None,
            selection: None,
            max_task_allocation_bytes: None,
            inputs: meta
                .symbols
                .iter()
                .map(|symbol| crate::scheduler::FactorPoolInput {
                    pool: crate::scheduler::PoolRef {
                        dataset: meta.dataset.clone(),
                        instrument: symbol.clone(),
                        window: (
                            chrono::NaiveDate::try_from(meta.window.start()).map_or_else(
                                |_| format!("day({})", meta.window.start().days()),
                                |nd| nd.format("%Y-%m-%d").to_string(),
                            ),
                            chrono::NaiveDate::try_from(meta.window.end()).map_or_else(
                                |_| format!("day({})", meta.window.end().days()),
                                |nd| nd.format("%Y-%m-%d").to_string(),
                            ),
                        ),
                        columns: columns.iter().map(|column| (*column).to_string()).collect(),
                    },
                })
                .collect(),
        };
        let inputs = [
            factor_id.to_string(),
            expression.to_string(),
            "CN".to_string(),
            serde_json::to_string(&refs).expect("refs json"),
        ];
        let research_ctx = lab.research_ctx().expect("research ctx");
        let task_id = crate::scheduler::TaskId::new("factor-matrix-parity");
        let artifact = crate::scheduler::run_factor_run(
            &inputs,
            &lab.registry,
            lab.data_env.as_mut(),
            &mut lab.audit,
            &task_id,
            research_ctx,
        )
        .expect("FactorRun");
        let json = artifact.strip_prefix("factorvalue:").expect("factorvalue");
        let registry = &lab.data_env.as_ref().expect("data env").env.registry;
        crate::records::FactorValueRecord::decode(json, Some(registry)).expect("decode")
    }

    #[test]
    fn factor_matrix_values_match_factor_run() {
        let (mut lab, meta) = fixture_lab("factor_matrix_values_match_factor_run");
        let expressions = [
            ("ts", "ts_mean(1d:close,2)", vec!["close"]),
            ("cs", "cs_rank(1d:close)", vec!["close"]),
            ("mix", "1d:close / 1d:open", vec!["close", "open"]),
        ];
        let mut candidates = Vec::new();
        let mut factor_ids = Vec::new();
        for (key, expression, _columns) in &expressions {
            let factor_id = register_factor(&mut lab, expression);
            factor_ids.push(factor_id);
            let mut candidate = candidate(key, expression);
            candidate.factor_id = Some(factor_id);
            candidates.push(candidate);
        }
        // The registered contract must match the expression: register check
        // already ran, and the matrix core re-checks it per candidate.
        let (batch_outcome, batch_values) =
            run_collect(&mut lab, &candidates, 8 * 1024 * 1024 * 1024).expect("matrix");
        assert!(batch_outcome.failures.is_empty());
        for (index, (_, expression, columns)) in expressions.iter().enumerate() {
            let record = factor_run_record(&mut lab, &meta, factor_ids[index], expression, columns);
            assert_eq!(batch_values[index].values, record.values());
            assert_eq!(batch_values[index].missing, record.panel().missing);
            assert_eq!(batch_values[index].dates, record.dates());
            assert_eq!(batch_values[index].instruments, record.instruments());
        }
    }

    #[test]
    fn factor_matrix_single_expression_record_matches_factor_run() {
        let (mut lab, meta) =
            fixture_lab("factor_matrix_single_expression_record_matches_factor_run");
        let expression = "ts_mean(1d:close,2)";
        let factor_id = register_factor(&mut lab, expression);
        let mut candidate = candidate("ts", expression);
        candidate.factor_id = Some(factor_id);
        let (outcome, values) =
            run_collect(&mut lab, &[candidate], 8 * 1024 * 1024 * 1024).expect("matrix");
        assert!(outcome.failures.is_empty());
        let record = factor_run_record(&mut lab, &meta, factor_id, expression, &["close"]);
        assert_eq!(values[0].values, record.values());
        assert_eq!(values[0].missing, record.panel().missing);
        assert_eq!(
            values[0].input_version_fingerprint,
            record.input_version().fingerprint
        );
        assert_eq!(
            values[0].factor_fingerprint,
            record.raw_factor_fingerprint()
        );
    }
    #[test]
    fn factor_matrix_execute_node_injection_matches_direct_factor_run() {
        use crate::scheduler::{ErrorClass, RetryPolicy, TaskGraph, TaskId, TaskKind, TaskSpec};
        use alfars_core::time::Duration;

        let (mut lab, meta) =
            fixture_lab("factor_matrix_execute_node_injection_matches_direct_factor_run");
        let expression = "ts_mean(1d:close,2)";
        let factor_id = register_factor(&mut lab, expression);
        let graph = TaskGraph {
            tasks: vec![TaskSpec {
                id: TaskId::new("matrix-injection-parity"),
                kind: TaskKind::FactorRun,
                inputs: vec![
                    factor_id.to_string(),
                    expression.to_string(),
                    "CN".to_string(),
                    serde_json::json!({"direction": "long"}).to_string(),
                ],
                outputs: vec!["factorvalue".to_string()],
                retry: RetryPolicy {
                    error_class: ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: Duration::from_micros(0),
                },
                depends_on: Vec::new(),
            }],
            edges: Vec::new(),
            version: "v1".to_string(),
            concurrency_rules: Vec::new(),
        };
        let graph_id = lab.submit(&graph).expect("submit FactorRun graph");
        let report = lab.rerun(&graph_id).expect("rerun FactorRun graph");
        assert_eq!(report.state, crate::scheduler::TaskState::Succeeded);
        let record = match lab.result(&graph_id).expect("FactorRun result") {
            super::super::Report::FactorRun(record) => record,
            other => panic!("unexpected report: {other:?}"),
        };
        let mut candidate = candidate("ts", expression);
        candidate.factor_id = Some(factor_id);
        let (outcome, values) =
            run_collect(&mut lab, &[candidate], 8 * 1024 * 1024 * 1024).expect("matrix");
        assert!(outcome.failures.is_empty());
        assert_eq!(values[0].values, record.values());
        assert_eq!(values[0].missing, record.panel().missing);
        assert_eq!(values[0].dates, record.dates());
        assert_eq!(values[0].instruments, record.instruments());
        assert_eq!(
            values[0].factor_fingerprint,
            record.raw_factor_fingerprint()
        );
        let _ = meta;
    }
}
