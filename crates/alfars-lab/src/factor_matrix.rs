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
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, Frequency, TradingDate};
use alfars_data::{FieldName, Panel, catalog_frequency_label};
use alfars_expr::eval::{
    EvalEngine, ExprInput, Participation, PreparedEvalRequest, scalar_cache_slots,
};
use alfars_expr::{CheckedExpr, FactorError, OperatorRegistry, parse_checked_program};
use alfars_strat::StratError;

use crate::dataspec::factor_record::{
    FactorDataRefs, FactorPanelAssembly, FactorPanelLineage, FactorValueRecord,
    assemble_factor_panel, factor_direction_expression, fast_panel_wire_digest,
    materialize_dataset_columns_on_demand, parse_date, research_panel_query,
    resolve_factor_panel_inputs_key,
};
use crate::error::LabError;
use crate::factor_cache;
use crate::parallel::{ResearchPool, Workers};
use crate::session::{AlfarsLab, resolve_symbols};

/// Fail-closed firewall: reject label-only forward-return primitives (`fwd_ret`,
/// `fwd_ret_c2c`) in causal factor/feature evaluation paths.
pub fn reject_label_only_ops(expr: &str) -> Result<(), LabError> {
    match alfars_expr::parser::reject_label_only_ops(expr) {
        Ok(()) => Ok(()),
        Err(FactorError::ContractViolation { detail }) => Err(LabError::Lookahead { detail }),
        Err(FactorError::ResourceLimit { detail }) => Err(LabError::ResourceLimit { detail }),
        Err(FactorError::Parse { source }) => Err(LabError::Strat(StratError::InvalidRequest {
            detail: source,
        })),
        Err(other) => Err(LabError::Strat(StratError::InvalidRequest {
            detail: format!("{other:?}"),
        })),
    }
}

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

fn window_of(refs: &FactorDataRefs) -> Result<(String, String), LabError> {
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
        unreachable!()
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
    lab: &mut AlfarsLab,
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

    let Some(env) = lab.data_env_mut() else {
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
        let mat_res = materialize_dataset_columns_on_demand(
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
                if let (Ok(calendar), Ok((as_of, ctx))) =
                    (env.env.bound_calendar(), research_panel_query(research_ctx))
                {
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

fn dataset_physical_field_names(lab: &AlfarsLab, frequency: Frequency) -> BTreeSet<String> {
    let Some(env) = lab.data_env() else {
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
    lab: &AlfarsLab,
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
    lab: &AlfarsLab,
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
    lab: &AlfarsLab,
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
    use crate::Sha256Hasher;
    use rayon::prelude::*;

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

    let mut hasher = Sha256Hasher::new();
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
    let fingerprint: String = hasher.finalize_hex();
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
    lab: &mut AlfarsLab,
    mask_or_names: &[String],
    max_task_allocation_bytes: u64,
    max_threads: Option<usize>,
) -> Result<RawFactorMatrixManyOutput, LabError> {
    if lab.data_env().is_none_or(|env| env.has_onboarding_inputs()) {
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
    let resolved = {
        let (env_mut, audit_mut) = lab
            .data_env_and_audit_mut("universe evaluation requires a configured data environment")?;
        resolve_factor_panel_inputs_key(
            env_mut,
            &refs,
            &physical_fields,
            Frequency::D1,
            audit_mut,
            "eval_universe_masks",
            research_ctx,
            Some(max_task_allocation_bytes),
            true,
            max_threads,
        )?
    };
    let assembly = {
        let env_mut = lab.data_env_mut().ok_or_else(|| {
            LabError::Internal("universe evaluation requires a configured data environment".into())
        })?;
        assemble_factor_panel(
            env_mut,
            &refs,
            resolved,
            "CN",
            Frequency::D1,
            research_ctx,
            Some(max_task_allocation_bytes),
        )?
    };
    let FactorPanelAssembly {
        panel,
        participation: base_participation,
        ..
    } = assembly;
    let dates = panel.dates().to_vec();
    let instruments = panel.instruments().to_vec();
    let codes = resolve_symbols(lab, &instruments)?;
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
    lab: &mut AlfarsLab,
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
    lab: &mut AlfarsLab,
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
    lab: &mut AlfarsLab,
    expression: &str,
    direction_str: &str,
    universe: Option<&str>,
    mask: Option<&str>,
    market: &str,
    max_task_allocation_bytes: u64,
    max_threads: Option<usize>,
) -> Result<RawFactorMatrixOutput, LabError> {
    if lab.data_env().is_none_or(|env| env.has_onboarding_inputs()) {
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
    let checked = factor_direction_expression(base_expr, direction, &operators)?;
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
    let resolved = {
        let (env_mut, audit_mut) =
            lab.data_env_and_audit_mut("factor evaluation requires a configured data environment")?;
        resolve_factor_panel_inputs_key(
            env_mut,
            &refs,
            &physical_fields,
            frequency,
            audit_mut,
            "eval_raw",
            research_ctx,
            Some(max_task_allocation_bytes),
            true,
            max_threads,
        )?
    };
    let assembly = {
        let env_mut = lab.data_env_mut().ok_or_else(|| {
            LabError::Internal("factor evaluation requires a configured data environment".into())
        })?;
        assemble_factor_panel(
            env_mut,
            &refs,
            resolved,
            market,
            frequency,
            research_ctx,
            Some(max_task_allocation_bytes),
        )?
    };
    let FactorPanelAssembly {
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
    let codes = resolve_symbols(lab, &instruments)?;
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
    lab: &mut AlfarsLab,
    items: &[(String, String)],
    direction_str: &str,
    universe: Option<&str>,
    mask: Option<&str>,
    market: &str,
    max_task_allocation_bytes: u64,
    max_threads: Option<usize>,
) -> Result<RawFactorMatrixManyOutput, LabError> {
    if lab.data_env().is_none_or(|env| env.has_onboarding_inputs()) {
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
        let checked = match factor_direction_expression(base_expr, direction, &operators) {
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
    let resolved = {
        let (env_mut, audit_mut) =
            lab.data_env_and_audit_mut("factor evaluation requires a configured data environment")?;
        resolve_factor_panel_inputs_key(
            env_mut,
            &refs,
            &physical_fields,
            Frequency::D1,
            audit_mut,
            "eval_many_raw",
            research_ctx,
            Some(max_task_allocation_bytes),
            true,
            max_threads,
        )?
    };
    let assembly = {
        let env_mut = lab.data_env_mut().ok_or_else(|| {
            LabError::Internal("factor evaluation requires a configured data environment".into())
        })?;
        assemble_factor_panel(
            env_mut,
            &refs,
            resolved,
            market,
            Frequency::D1,
            research_ctx,
            Some(max_task_allocation_bytes),
        )?
    };
    let FactorPanelAssembly {
        panel,
        mut participation,
        ..
    } = assembly;
    let dates = panel.dates().to_vec();
    let instruments = panel.instruments().to_vec();
    let codes = resolve_symbols(lab, &instruments)?;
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
        .data_env()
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
    refs: &FactorDataRefs,
    candidate_fields: &[FieldName],
    expression_key: &str,
    direction: &str,
    market: &str,
) -> Result<String, LabError> {
    use crate::Sha256Hasher;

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
    let panel_digest = fast_panel_wire_digest(record.panel());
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
    Ok(Sha256Hasher::digest_hex(&bytes))
}

fn union_field_name_count(fields: &[FieldName]) -> usize {
    fields
        .iter()
        .map(union_field_name)
        .collect::<BTreeSet<_>>()
        .len()
}

fn panel_datasets(lab: &AlfarsLab, panel: &Panel) -> Result<Vec<String>, LabError> {
    let env = lab
        .data_env()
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

/// Evaluate a field or Expr DSL expression strictly lagged by 1 session (`out[t] = raw[t - 1]`).
pub(crate) fn eval_lagged_expr_aligned(
    lab: &mut AlfarsLab,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    expr: &str,
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<Vec<f64>, LabError> {
    let trimmed = expr.trim();
    let raw = if let Some(chain) = lab.field_universe_chain(trimmed) {
        for def in &chain {
            reject_label_only_ops(&def.expr)?;
        }
        eval_universe_mask_matrix(lab, trimmed, max_bytes, max_threads)?
    } else {
        reject_label_only_ops(trimmed)?;
        eval_raw_factor_matrix(
            lab,
            trimmed,
            "long",
            None,
            None,
            "CN",
            max_bytes,
            max_threads,
        )?
    };
    let n_dates = dates.len();
    let n_assets = instruments.len();
    let raw_d: std::collections::HashMap<TradingDate, usize> = raw
        .dates
        .iter()
        .copied()
        .enumerate()
        .map(|(i, d)| (d, i))
        .collect();
    let raw_i: std::collections::HashMap<InstrumentId, usize> = raw
        .instruments
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let raw_cols = raw.instruments.len();
    let mut lagged = vec![f64::NAN; n_dates * n_assets];
    for t in 1..n_dates {
        let Some(&sr) = raw_d.get(&dates[t - 1]) else {
            continue;
        };
        for (a, id) in instruments.iter().enumerate() {
            if let Some(&sc) = raw_i.get(id) {
                lagged[t * n_assets + a] = raw.values[sr * raw_cols + sc];
            }
        }
    }
    Ok(lagged)
}

/// Query members of either a dynamic field-mask universe or a Tushare-lake
/// PIT universe at `day` (cutoff-enforced).
pub fn universe_members_dynamic(
    lab: &mut AlfarsLab,
    name: &str,
    day: Date,
) -> Result<Vec<String>, LabError> {
    lab.ensure_open()?;
    if lab.has_field_universe(name) {
        let ctx = lab.research_ctx().ok_or_else(|| LabError::Lookahead {
            detail: "set_cutoff required before universe membership queries".into(),
        })?;
        let td = TradingDate::from_days(day.0 as u64);
        if !ctx.cutoff().admits_research_date(td) {
            return Err(LabError::Lookahead {
                detail: format!(
                    "membership day {} is beyond the research cutoff (fail-closed, no clamp)",
                    day.0
                ),
            });
        }
        let max_bytes = lab.budget_max_bytes().unwrap_or(8_589_934_592);
        let max_threads = lab.budget_max_threads();
        let raw = eval_universe_mask_matrix(lab, name, max_bytes, max_threads)?;
        let Some(row_idx) = raw.dates.iter().position(|d| *d == TradingDate::from(day)) else {
            return Ok(Vec::new());
        };
        let n_codes = raw.codes.len();
        let row_off = row_idx * n_codes;
        let mut out = Vec::new();
        for (c, code) in raw.codes.iter().enumerate() {
            let v = raw.values[row_off + c];
            if v.is_finite() && v != 0.0 {
                out.push(code.clone());
            }
        }
        return Ok(out);
    }
    let hooks = lab.tushare_hooks().ok_or_else(|| LabError::Universe {
        detail: format!("universe {name:?} is not defined"),
    })?;
    let store = lab.checkpoint_store();
    let ctx = lab.research_ctx();
    hooks.universe_members(lab.data_env(), &store, ctx, name, day)
}
