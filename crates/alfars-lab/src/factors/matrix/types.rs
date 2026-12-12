//! Shared factor matrix DTOs, label-only operator firewall, budget sizing, and
//! deterministic fingerprinting helpers.

use std::collections::BTreeSet;
use std::path::Path;

use alfars_contracts::domain_ids::expr::{FactorDirection, FactorId};
use alfars_core::time::Frequency;
use alfars_data::{FieldName, Panel};
use alfars_expr::{CheckedExpr, FactorError};
use alfars_strat::StratError;

use crate::data::data_env::FactorDataRefs;
use crate::data::factor_record::FactorValueRecord;
use crate::data::panel_lineage::fast_panel_wire_digest;
use crate::error::LabError;
use crate::session::AlfarsLab;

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

pub(super) fn direction_label(direction: FactorDirection) -> &'static str {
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

pub(super) struct ValidCandidate {
    pub(super) candidate: FactorMatrixCandidate,
    pub(super) factor_id: FactorId,
    pub(super) checked: CheckedExpr,
    pub(super) direction: FactorDirection,
    pub(super) normalization: String,
    pub(super) expression_key: String,
    pub(super) referenced_fields: Vec<FieldName>,
    pub(super) raw_cache_key: Option<String>,
}

pub(super) fn direction_of(candidate: &FactorMatrixCandidate) -> Result<FactorDirection, LabError> {
    match candidate.direction.as_str() {
        "long" => Ok(FactorDirection::Long),
        "reverse" => Ok(FactorDirection::Reverse),
        other => Err(LabError::Internal(format!(
            "factor matrix direction must be \"long\"|\"reverse\" (got {other:?})"
        ))),
    }
}

pub(super) fn class_of(candidate: &FactorMatrixCandidate, checked: &CheckedExpr) -> String {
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

pub(super) fn checked_mul(left: u64, right: u64, what: &str) -> Result<u64, LabError> {
    left.checked_mul(right)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: format!("factor matrix {what} accounting overflow"),
        })
}

pub(super) fn checked_add(left: u64, right: u64, what: &str) -> Result<u64, LabError> {
    left.checked_add(right)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: format!("factor matrix {what} accounting overflow"),
        })
}

/// Conservative panel plan, mirroring the Q1 assembler's own cell accounting
/// (8-byte value + missing marker + layout slack = 32 B/cell) and adding one
/// spare plane for assembly scratch.
pub(super) fn planned_panel_bytes(
    dates: u64,
    instruments: u64,
    fields: u64,
) -> Result<u64, LabError> {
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

pub(super) fn panel_bytes(panel: &Panel) -> Result<u64, LabError> {
    planned_panel_bytes(
        panel.dates().len() as u64,
        panel.instruments().len() as u64,
        panel.version().fields().len() as u64,
    )
}

pub(super) fn union_field_name(field: &FieldName) -> String {
    let (_, name) = alfars_expr::ast::split_field(field.as_str());
    name.to_string()
}

pub(super) fn failure(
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

pub(super) fn window_of(refs: &FactorDataRefs) -> Result<(String, String), LabError> {
    let first = refs
        .inputs
        .first()
        .ok_or_else(|| LabError::Internal("factor matrix refs contain no inputs".into()))?;
    Ok(first.pool.window.clone())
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

/// Batch unlagged (`lag_sessions = 0`) evaluation output sharing a single
/// assembled `Panel` and parallel `ResearchPool` execution across all expressions.
pub struct RawFactorMatrixManyOutput {
    pub dates: Vec<alfars_core::time::TradingDate>,
    pub codes: Vec<String>,
    pub values: Vec<(String, Vec<f64>)>,
    pub failures: Vec<(String, String)>,
}

pub(super) fn matrix_value_fingerprint(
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

pub(super) fn union_field_name_count(fields: &[FieldName]) -> usize {
    fields
        .iter()
        .map(union_field_name)
        .collect::<BTreeSet<_>>()
        .len()
}

pub(super) fn panel_datasets(lab: &AlfarsLab, panel: &Panel) -> Result<Vec<String>, LabError> {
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
