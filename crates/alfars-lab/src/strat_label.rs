//! Declarative label Expr DSL compiler with AST-enforced automatic purge gap,
//! `prev_close` fallback, pool-aware projection version checks, and calendar
//! window snapping for walk-forward synthesis (AF-015 & AF-016).

use std::collections::{BTreeMap, BTreeSet};

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, Frequency, ResearchCtx, TradingDate};
use alfars_data::legacy::research::StablePanelVersion;
use alfars_data::{
    FieldName, Panel, PanelCore, PanelInput, PanelInputLineage, PanelPriceBasis, PanelSpec,
    PanelVersion, Pool, Usage,
};
use alfars_diag::{
    FactorLabelEvidence, LabelCaliber, LabelMissingReason, LabelPanel, build_factor_label_evidence,
};
use alfars_expr::eval::{EvalEngine, ExprInput, Participation, PreparedEvalRequest};
use alfars_expr::{OperatorRegistry, parse_checked_expression};
use alfars_strat::StratError;
use sha2::{Digest, Sha256};

use super::records::FactorValueRecord;
use super::scheduler::{LabDataEnv, assemble_factor_label_source, research_panel_query};
use super::{AlfarsLab, LabError};

fn invalid(detail: impl Into<String>) -> LabError {
    LabError::Strat(StratError::InvalidRequest {
        detail: detail.into(),
    })
}

/// Fail-closed firewall: reject label-only forward-return primitives (`fwd_ret`,
/// `fwd_ret_c2c`) in causal factor/feature evaluation paths.
pub fn reject_label_only_ops(expr: &str) -> Result<(), LabError> {
    if contains_call(expr, "fwd_ret") || contains_call(expr, "fwd_ret_c2c") {
        return Err(LabError::Lookahead {
            detail: "fwd_ret/fwd_ret_c2c is a label-only forward-return primitive and is forbidden in causal factor/feature expressions".into(),
        });
    }
    Ok(())
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_call(src: &str, name: &str) -> bool {
    let bytes = src.as_bytes();
    let needle = name.as_bytes();
    let n = needle.len();
    let mut i = 0;
    while i + n <= bytes.len() {
        if &bytes[i..i + n] == needle {
            let left_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            if left_ok {
                let mut j = i + n;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'(' {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FwdRetKind {
    /// `price[t + h] / price[t] - 1.0`, settles at `t + h` -> `required_purge >= h`.
    Forward,
    /// `price[t] / price[t - h] - 1.0`, settles at `t` -> `required_purge >= 0`.
    CloseToClose,
}

#[derive(Debug, Clone)]
pub struct FwdRetNode {
    pub placeholder: String,
    pub kind: FwdRetKind,
    pub inner_expr: String,
    pub horizon: usize,
}

impl FwdRetNode {
    pub fn settlement_offset(&self) -> usize {
        match self.kind {
            FwdRetKind::Forward => self.horizon,
            FwdRetKind::CloseToClose => 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompiledLabelExpr {
    pub original_expr: String,
    pub rewritten_expr: String,
    pub fwd_nodes: Vec<FwdRetNode>,
    pub required_purge_sessions: usize,
}

/// Split top-level comma-separated arguments inside balanced parentheses.
fn split_top_level_args(s: &str) -> Result<Vec<String>, LabError> {
    let mut args = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' | '[' => depth += 1,
            ')' | ']' => {
                depth -= 1;
                if depth < 0 {
                    return Err(invalid("unbalanced parentheses in label expression"));
                }
            }
            ',' if depth == 0 => {
                args.push(s[start..idx].trim().to_string());
                start = idx + 1;
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(invalid("unbalanced parentheses in label expression"));
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        args.push(tail.to_string());
    }
    Ok(args)
}

/// Parse a label Expr DSL string containing zero or more `fwd_ret(price, h)` /
/// `fwd_ret_c2c(price, h)` nodes, rewriting each to a synthetic placeholder
/// column while deriving `required_purge_sessions = max(settlement_offset)`.
pub fn parse_label_expr(label_expr: &str) -> Result<CompiledLabelExpr, LabError> {
    let trimmed = label_expr.trim();
    if trimmed.is_empty() {
        return Err(invalid("label expression must not be empty"));
    }
    let bytes = trimmed.as_bytes();
    let mut out = String::with_capacity(trimmed.len());
    let mut fwd_nodes = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        // Match identifier token
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && is_ident_char(bytes[i]) {
                i += 1;
            }
            let ident = &trimmed[start..i];
            let kind = match ident {
                "fwd_ret" => Some(FwdRetKind::Forward),
                "fwd_ret_c2c" => Some(FwdRetKind::CloseToClose),
                _ => None,
            };
            if let Some(kind) = kind {
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'(' {
                    // Find matching ')'
                    let arg_start = j + 1;
                    let mut depth = 1i32;
                    let mut k = arg_start;
                    while k < bytes.len() && depth > 0 {
                        match bytes[k] {
                            b'(' | b'[' => depth += 1,
                            b')' | b']' => depth -= 1,
                            _ => {}
                        }
                        if depth > 0 {
                            k += 1;
                        }
                    }
                    if depth != 0 {
                        return Err(invalid(format!(
                            "unclosed '{ident}(...)' in label expression"
                        )));
                    }
                    let inner = &trimmed[arg_start..k];
                    let parts = split_top_level_args(inner)?;
                    if parts.len() != 2 {
                        return Err(invalid(format!(
                            "{ident}(price, h) requires exactly 2 arguments (got {})",
                            parts.len()
                        )));
                    }
                    if contains_call(&parts[0], "fwd_ret")
                        || contains_call(&parts[0], "fwd_ret_c2c")
                    {
                        return Err(invalid("nested fwd_ret inside fwd_ret is not supported"));
                    }
                    let horizon = parts[1].parse::<usize>().map_err(|_| {
                        invalid(format!(
                            "{ident} horizon must be a positive integer (got {:?})",
                            parts[1]
                        ))
                    })?;
                    if horizon == 0 {
                        return Err(invalid(format!("{ident} horizon must be >= 1")));
                    }
                    let placeholder = format!("__alfars_fwd_ret_{}__", fwd_nodes.len());
                    fwd_nodes.push(FwdRetNode {
                        placeholder: placeholder.clone(),
                        kind,
                        inner_expr: parts[0].clone(),
                        horizon,
                    });
                    out.push_str(&placeholder);
                    i = k + 1;
                    continue;
                }
            }
            out.push_str(ident);
        } else {
            let Some(ch) = trimmed[i..].chars().next() else {
                break;
            };
            out.push(ch);
            i += ch.len_utf8();
        }
    }

    // Validate inner price expressions and rewritten outer expression using OperatorRegistry::platform()
    let registry = OperatorRegistry::platform();
    for node in &fwd_nodes {
        parse_checked_expression(&node.inner_expr, &registry).map_err(|e| {
            invalid(format!(
                "invalid price expression {:?} in fwd_ret: {e:?}",
                node.inner_expr
            ))
        })?;
    }
    parse_checked_expression(&out, &registry)
        .map_err(|e| invalid(format!("invalid label expression {:?}: {e:?}", label_expr)))?;

    let required_purge_sessions = fwd_nodes
        .iter()
        .map(FwdRetNode::settlement_offset)
        .max()
        .unwrap_or(0);

    Ok(CompiledLabelExpr {
        original_expr: trimmed.to_string(),
        rewritten_expr: out,
        fwd_nodes,
        required_purge_sessions,
    })
}

/// Pool-aware version compatibility check (fixes AF-015 Blocker 1).
///
/// Mirrors `strat_preview.rs`: accepts two versions of the same `(instrument,
/// dataset)` when they lie on a pure additive projected-column merge chain in
/// the active Pool, while still failing closed on genuine data mutations,
/// schema changes, or cutoff/calendar differences.
pub(crate) fn check_label_version_with_pool(
    label: &StablePanelVersion,
    feature: &StablePanelVersion,
    pool: Option<&Pool>,
) -> Result<(), LabError> {
    if label.calendar != feature.calendar || label.as_of_micros != feature.as_of_micros {
        return Err(invalid(
            "LightGBM label/feature Data calendar or as-of differs",
        ));
    }
    for label_input in &label.inputs {
        for feature_input in &feature.inputs {
            if label_input.instrument != feature_input.instrument
                || label_input.source.current.dataset_key
                    != feature_input.source.current.dataset_key
            {
                continue;
            }
            if label_input.source.current == feature_input.source.current
                && label_input.source.predecessors == feature_input.source.predecessors
            {
                continue;
            }
            if label_input.source.current.source_schema_major
                != feature_input.source.current.source_schema_major
                || label_input.source.current.source_schema_minor
                    != feature_input.source.current.source_schema_minor
            {
                return Err(invalid(
                    "LightGBM label/feature Data versions differ; recalculate factors",
                ));
            }
            let in_session_projection = pool.is_some_and(|p| {
                p.versions_compatible_under_projection(
                    &label_input.source.current.dataset_key,
                    &label_input.source.current.content_fingerprint,
                    &feature_input.source.current.content_fingerprint,
                )
            });
            if !in_session_projection {
                return Err(invalid(
                    "LightGBM label/feature Data versions differ; recalculate factors",
                ));
            }
        }
    }
    Ok(())
}

/// Resolve calendar `[start, end]` fit & inference windows cleanly onto the
/// sorted trading-date axis `dates` (fixes AF-015 Blocker 3).
///
/// Fails closed if either resolved window has 0 trading sessions, if
/// `fit_window` overlaps or follows `inference_window`, or if
/// `inference_window.end > cutoff_date`.
pub(crate) fn resolve_walkforward_windows(
    dates: &[TradingDate],
    fit_window: DateRange,
    inference_window: DateRange,
    cutoff_date: Option<Date>,
) -> Result<(usize, usize, usize, usize), LabError> {
    if dates.is_empty() {
        return Err(invalid("walk-forward dates axis is empty"));
    }
    if fit_window.end() >= inference_window.start() {
        return Err(invalid(
            "fit_window must strictly precede inference_window without overlap",
        ));
    }
    let fit_start_td = TradingDate::from(fit_window.start());
    let fit_end_td = TradingDate::from(fit_window.end());
    let inf_start_td = TradingDate::from(inference_window.start());
    let inf_end_td = TradingDate::from(inference_window.end());
    let fit_start = dates
        .iter()
        .position(|&d| d >= fit_start_td)
        .ok_or_else(|| invalid("fit_window contains no trading sessions"))?;
    let fit_end = dates
        .iter()
        .rposition(|&d| d <= fit_end_td)
        .ok_or_else(|| invalid("fit_window contains no trading sessions"))?;
    if fit_start > fit_end {
        return Err(invalid("fit_window contains no trading sessions"));
    }
    let inf_start = dates
        .iter()
        .position(|&d| d >= inf_start_td)
        .ok_or_else(|| invalid("inference_window contains no trading sessions"))?;
    let inf_end = dates
        .iter()
        .rposition(|&d| d <= inf_end_td)
        .ok_or_else(|| invalid("inference_window contains no trading sessions"))?;
    if inf_start > inf_end {
        return Err(invalid("inference_window contains no trading sessions"));
    }
    if let Some(cut) = cutoff_date
        && dates[inf_end] > TradingDate::from(cut)
    {
        return Err(LabError::Lookahead {
            detail: format!(
                "resolved inference_window end {:?} exceeds Lab research cutoff {:?}",
                dates[inf_end], cut
            ),
        });
    }
    if fit_end >= inf_start {
        return Err(invalid(
            "resolved fit_window trading dates overlap or follow inference_window",
        ));
    }
    Ok((fit_start, fit_end, inf_start, inf_end))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitMode {
    Expanding,
    Rolling,
}

impl FitMode {
    pub fn parse(name: &str) -> Result<Self, LabError> {
        match name {
            "expanding" => Ok(Self::Expanding),
            "rolling" => Ok(Self::Rolling),
            other => Err(invalid(format!(
                "unknown fit_mode {other:?}; expected 'expanding' or 'rolling'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Expanding => "expanding",
            Self::Rolling => "rolling",
        }
    }
}

/// Compute per-window `(train_start, train_end_incl, inf_start, inf_end_incl)`
/// enforcing `train_end_incl + effective_purge < inf_start`.
pub(crate) fn build_walkforward_schedule(
    fit_start: usize,
    inf_start: usize,
    inf_end: usize,
    cadence_days: usize,
    fit_mode: FitMode,
    rolling_window_days: Option<usize>,
    effective_purge: usize,
) -> Result<Vec<(usize, usize, usize, usize)>, LabError> {
    if cadence_days == 0 {
        return Err(invalid("cadence_days must be positive"));
    }
    if fit_mode == FitMode::Rolling {
        match rolling_window_days {
            Some(w) if w > 0 => {}
            _ => {
                return Err(invalid(
                    "rolling_window_days must be a positive integer when fit_mode='rolling'",
                ));
            }
        }
    }
    let mut schedule = Vec::new();
    let mut start = inf_start;
    while start <= inf_end {
        let end = start.saturating_add(cadence_days - 1).min(inf_end);
        let Some(train_end) = start.checked_sub(1 + effective_purge) else {
            return Err(invalid(format!(
                "effective purge_gap ({effective_purge}) leaves no training sessions before inference row {start}"
            )));
        };
        if train_end < fit_start {
            return Err(invalid(format!(
                "effective purge_gap ({effective_purge}) leaves no training sessions in fit_window (fit_start={fit_start}, train_end={train_end})"
            )));
        }
        let train_start = match fit_mode {
            FitMode::Expanding => fit_start,
            FitMode::Rolling => {
                let win = rolling_window_days.ok_or_else(|| {
                    invalid("rolling_window_days is required for FitMode::Rolling")
                })?;
                train_end
                    .saturating_add(1)
                    .saturating_sub(win)
                    .max(fit_start)
            }
        };
        schedule.push((train_start, train_end, start, end));
        start = start.saturating_add(cadence_days);
    }
    if schedule.is_empty() {
        return Err(invalid("walk-forward schedule has no inference windows"));
    }
    Ok(schedule)
}

/// Resolve the active `(train_start, train_end_incl)` row indices for single-step live
/// inference at `as_of_idx` (predicting `t_exec = as_of_idx + 1`), matching
/// [`build_walkforward_schedule`] exactly under `LiveRefitMode::AnchoredCadence` (`AF-094`).
///
/// Strictly enforces `train_end_incl <= as_of_idx - effective_purge` (zero lookahead).
#[allow(clippy::too_many_arguments)]
pub fn resolve_live_refit_train_window(
    dates: &[TradingDate],
    as_of_idx: usize,
    fit_window: Option<DateRange>,
    cadence_days: usize,
    fit_mode: FitMode,
    rolling_window_days: Option<usize>,
    effective_purge: usize,
    refit_mode: crate::live_predict::LiveRefitMode,
) -> Result<(usize, usize), LabError> {
    if dates.is_empty() || as_of_idx >= dates.len() {
        return Err(invalid("predict_live refit window: invalid as_of_idx"));
    }
    if cadence_days == 0 {
        return Err(invalid("cadence_days must be positive"));
    }
    if fit_mode == FitMode::Rolling {
        match rolling_window_days {
            Some(w) if w > 0 => {}
            _ => {
                return Err(invalid(
                    "rolling_window_days must be a positive integer when fit_mode='rolling'",
                ));
            }
        }
    }

    let t_exec = as_of_idx.saturating_add(1);
    let max_causal_train_end = t_exec.checked_sub(1 + effective_purge).ok_or_else(|| {
        invalid(format!(
            "effective purge_gap ({effective_purge}) leaves no training sessions before as_of row {as_of_idx}"
        ))
    })?;

    let (fit_start, fit_end_opt) = match fit_window {
        Some(fw) => {
            let fs = dates
                .iter()
                .position(|&d| d >= TradingDate::from(fw.start()))
                .ok_or_else(|| invalid("fit_window contains no trading sessions"))?;
            let fe = dates
                .iter()
                .rposition(|&d| d <= TradingDate::from(fw.end()))
                .ok_or_else(|| invalid("fit_window contains no trading sessions"))?;
            if fs > fe {
                return Err(invalid("fit_window contains no trading sessions"));
            }
            (fs, Some(fe))
        }
        None => (0usize, None),
    };

    let train_end = match (refit_mode, fit_end_opt) {
        (crate::live_predict::LiveRefitMode::LatestExpanding, _) | (_, None) => {
            max_causal_train_end
        }
        (crate::live_predict::LiveRefitMode::FixedFitWindow, Some(fit_end)) => {
            let anchor_inf_start = fit_end.saturating_add(1);
            let raw_end = anchor_inf_start
                .checked_sub(1 + effective_purge)
                .ok_or_else(|| {
                    invalid(format!(
                        "effective purge_gap ({effective_purge}) leaves no training sessions in fit_window"
                    ))
                })?;
            raw_end.min(max_causal_train_end)
        }
        (crate::live_predict::LiveRefitMode::AnchoredCadence, Some(fit_end)) => {
            let anchor_inf_start = fit_end.saturating_add(1);
            let active_inf_start = if t_exec >= anchor_inf_start {
                let k = (t_exec - anchor_inf_start) / cadence_days;
                anchor_inf_start.saturating_add(k.saturating_mul(cadence_days))
            } else {
                t_exec
            };
            let raw_end = active_inf_start
                .checked_sub(1 + effective_purge)
                .ok_or_else(|| {
                    invalid(format!(
                        "effective purge_gap ({effective_purge}) leaves no training sessions before active refit row {active_inf_start}"
                    ))
                })?;
            raw_end.min(max_causal_train_end)
        }
    };

    if train_end < fit_start {
        return Err(invalid(format!(
            "effective purge_gap ({effective_purge}) leaves no training sessions in fit_window (fit_start={fit_start}, train_end={train_end})"
        )));
    }

    let train_start = match fit_mode {
        FitMode::Expanding => fit_start,
        FitMode::Rolling => {
            let win = rolling_window_days
                .ok_or_else(|| invalid("rolling_window_days is required for FitMode::Rolling"))?;
            train_end
                .saturating_add(1)
                .saturating_sub(win)
                .max(fit_start)
        }
    };
    Ok((train_start, train_end))
}

/// Evaluate a dynamic PIT mask (field/Expr DSL string or lagged Factor) aligned
/// to `(dates, instruments)` with strict `t - 1` causality (`row t` = `mask[t-1]`).
pub fn resolve_strat_mask(
    lab: &mut AlfarsLab,
    reference: &FactorValueRecord,
    mask_expr: Option<&str>,
    mask_factor: Option<&FactorValueRecord>,
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<Option<Vec<bool>>, LabError> {
    if mask_expr.is_some() && mask_factor.is_some() {
        return Err(invalid(
            "pass at most one of mask expression or mask Factor",
        ));
    }
    if let Some(mf) = mask_factor {
        let plane =
            super::factor_postprocess::extract_factor_plane_for_target(reference, mf, "mask")?;
        return Ok(Some(
            plane
                .into_iter()
                .map(|v| v.is_finite() && v > 0.0)
                .collect(),
        ));
    }
    let Some(expr) = mask_expr else {
        return Ok(None);
    };
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Err(invalid("mask expression must not be empty"));
    }
    // Check registered dynamic/cascading universe first, else evaluate as causal Expr/field
    if let Some(chain) = lab.field_universe_chain(trimmed) {
        for def in &chain {
            reject_label_only_ops(&def.expr)?;
        }
        let lagged = super::factor_postprocess::eval_lagged_plane_for_factor(
            lab,
            reference,
            trimmed,
            max_bytes,
            max_threads,
        )?;
        return Ok(Some(
            lagged
                .into_iter()
                .map(|v| v.is_finite() && v != 0.0)
                .collect(),
        ));
    }
    reject_label_only_ops(trimmed)?;
    let lagged = super::factor_postprocess::eval_lagged_plane_for_factor(
        lab,
        reference,
        trimmed,
        max_bytes,
        max_threads,
    )?;
    Ok(Some(
        lagged
            .into_iter()
            .map(|v| v.is_finite() && v != 0.0)
            .collect(),
    ))
}

pub struct EvaluatedStratLabel {
    pub label_expr: String,
    pub required_purge_sessions: usize,
    pub effective_purge_sessions: usize,
    pub evidence: FactorLabelEvidence,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) fn build_label_free_evidence(
    first: &FactorValueRecord,
    purge_sessions: usize,
) -> EvaluatedStratLabel {
    let dates = first.dates().to_vec();
    let instruments = first.instruments().to_vec();
    let cells = dates.len().saturating_mul(instruments.len());
    let evidence = build_synthetic_evidence(
        dates,
        instruments,
        vec![None; cells],
        vec![Some(LabelMissingReason::OutsideParticipation); cells],
        first.stable_input_version().clone(),
        "none",
    );
    EvaluatedStratLabel {
        label_expr: "none".to_string(),
        required_purge_sessions: 0,
        effective_purge_sessions: purge_sessions,
        evidence,
    }
}

fn build_synthetic_evidence(
    dates: Vec<TradingDate>,
    instruments: Vec<InstrumentId>,
    values: Vec<Option<f64>>,
    missing: Vec<Option<LabelMissingReason>>,
    source_input_version: StablePanelVersion,
    label_tag: &str,
) -> FactorLabelEvidence {
    let payload_fp = sha256_hex(
        format!(
            "strat-label-v1:{label_tag}:{}:{}:{}",
            dates.len(),
            instruments.len(),
            source_input_version.fingerprint
        )
        .as_bytes(),
    );
    let panel = LabelPanel {
        schema_version: "factor-label-panel.v3".into(),
        dates,
        instruments,
        values,
        missing,
        payload_fingerprint: payload_fp.clone(),
    };
    FactorLabelEvidence {
        schema_version: "factor-label-evidence.v3".into(),
        caliber: LabelCaliber::SameDateCloseOverExRightPrevClose,
        panel,
        source_input_version,
        source_payload_fingerprint: payload_fp.clone(),
        deterministic_fingerprint: payload_fp,
    }
}

fn dataset_has_field(env: &LabDataEnv, market: &str, field_name: &str) -> bool {
    let Ok(binding) = env.env.market_input(market, Frequency::D1) else {
        return false;
    };
    let Ok(dataset) = env.env.registry.resolve(binding.dataset()) else {
        return false;
    };
    let Ok(meta) = env.env.registry.panel_metadata(&dataset) else {
        return false;
    };
    meta.contract
        .fields
        .iter()
        .any(|f| f.name.as_str() == field_name)
}

fn load_raw_fields_panel(
    env: &mut LabDataEnv,
    market: &str,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    field_names: &[String],
    budget: u64,
    research_ctx: ResearchCtx,
) -> Result<(Panel, StablePanelVersion), LabError> {
    let calendar = env.env.bound_calendar().map_err(|error| {
        LabError::Internal(format!("Strat label calendar unavailable: {error:?}"))
    })?;
    let first = dates
        .first()
        .ok_or_else(|| invalid("Strat label date axis is empty"))?;
    let last = dates
        .last()
        .ok_or_else(|| invalid("Strat label date axis is empty"))?;
    let (as_of, ctx) = research_panel_query(research_ctx)?;
    let window = DateRange::new(
        Date::from_days(first.days() as u32),
        Date::from_days(last.days() as u32),
    )
    .ok_or_else(|| invalid("Strat label window invalid"))?;
    let binding = env
        .env
        .market_input(market, Frequency::D1)
        .map_err(|error| LabError::Internal(format!("Strat label binding: {error:?}")))?;
    let dataset_name = binding.dataset().to_string();
    super::scheduler::materialize_dataset_columns_on_demand(
        env,
        &dataset_name,
        window,
        field_names,
        None,
        Some(budget),
        None,
    )?;
    let dataset = env
        .env
        .registry
        .resolve(&dataset_name)
        .map_err(|error| LabError::Internal(format!("Strat label dataset: {error:?}")))?;
    let fields: Vec<FieldName> = field_names.iter().map(|s| FieldName::new(s)).collect();
    let inputs = instruments
        .iter()
        .map(|instrument| PanelInput::new(dataset, *instrument, fields.clone()))
        .collect::<Vec<_>>();
    let spec = PanelSpec::try_new(
        &env.env.registry,
        &env.env.symbol_ids,
        market.into(),
        inputs,
        fields,
        window,
        as_of,
        Frequency::D1,
        None,
        Usage::Research,
        PanelPriceBasis::Raw,
    )
    .map_err(|error| LabError::Internal(format!("Strat label spec: {error:?}")))?;
    let panel = env
        .factor_panel(&ctx, &calendar, &spec, Some(budget))
        .map_err(|error| LabError::Internal(format!("Strat label panel: {error:?}")))?;
    if panel.instruments() != instruments || panel.dates() != dates {
        return Err(LabError::Internal(
            "Strat label panel axes do not match factor axes".into(),
        ));
    }
    let version = StablePanelVersion::from_runtime(
        panel.version(),
        panel.dates(),
        panel.instruments(),
        &env.env.registry,
        "1d",
        None,
        Some("strat-label-expr.v1".into()),
    )
    .map_err(|error| LabError::Internal(format!("Strat label version: {error:?}")))?;
    Ok((panel, version))
}

fn eval_single_expr_on_panel(
    expr_str: &str,
    panel: Panel,
    market: &str,
    participation: Option<Participation>,
    calendar_days: Option<std::sync::Arc<[i32]>>,
) -> Result<Vec<f64>, LabError> {
    let registry = OperatorRegistry::platform();
    let checked = parse_checked_expression(expr_str, &registry)
        .map_err(|e| invalid(format!("label expr parse failed for {expr_str:?}: {e:?}")))?;
    let request = PreparedEvalRequest::new(
        FactorId(0),
        checked,
        vec![ExprInput::panel(panel)],
        market.to_string(),
        None,
        participation,
        &registry,
    )
    .map_err(|e| invalid(format!("label expr request failed for {expr_str:?}: {e:?}")))?
    .with_calendar_days(calendar_days);
    let engine = EvalEngine::new(&registry);
    let fv = engine
        .evaluate_batch(&request)
        .map_err(|e| invalid(format!("label expr eval failed for {expr_str:?}: {e:?}")))?;
    Ok(fv.values().to_vec())
}

/// Evaluate the training label for walk-forward synthesis:
/// - When `label_expr` is `None`: uses `close / prev_close - 1` if `prev_close`
///   exists, else falls back cleanly to `pre_close` or `close / delay(close, 1) - 1`
///   (AF-015 Blocker 2).
/// - When `label_expr` is `Some(expr)`: compiles `fwd_ret(price, h)` nodes,
///   enforces AST-derived `required_purge_sessions` (failing closed if user
///   passes `purge_gap < required_purge_sessions`), strictly lags all
///   non-`fwd_ret` covariates by 1 session (`t - 1`), and evaluates cross-sectional
///   transforms strictly inside the active mask/universe (AF-016).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_strat_label(
    lab: &mut AlfarsLab,
    factors: &[&FactorValueRecord],
    label_expr: Option<&str>,
    mask_active: Option<&[bool]>,
    user_purge_gap: Option<usize>,
    data_budget: u64,
) -> Result<EvaluatedStratLabel, LabError> {
    let first = factors[0];
    let dates = first.dates().to_vec();
    let instruments = first.instruments().to_vec();
    let n_dates = dates.len();
    let n_assets = instruments.len();
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| invalid("Strat label shape overflow"))?;
    let market = first.market().to_string();
    let context = lab
        .research_ctx()
        .ok_or_else(|| invalid("research cutoff is required"))?;

    // Combined active mask: explicit mask AND not `NotInUniverse` in any input factor.
    let mut combined_active = vec![true; cells];
    for c in 0..cells {
        if let Some(m) = mask_active
            && !m[c]
        {
            combined_active[c] = false;
            continue;
        }
        if factors
            .iter()
            .any(|f| f.panel().missing[c] == Some(MissingReason::NotInUniverse))
        {
            combined_active[c] = false;
        }
    }

    let env = lab
        .data_env
        .as_mut()
        .ok_or_else(|| invalid("configured Data is required"))?;

    // -----------------------------------------------------------------------
    // Case 1: Legacy default label (`label_expr == None`) with prev_close fallback
    // -----------------------------------------------------------------------
    if label_expr.is_none() {
        let required_purge_sessions = 0usize;
        let effective_purge_sessions = user_purge_gap.unwrap_or(0);
        if dataset_has_field(env, &market, "prev_close") {
            let window = DateRange::new(
                Date::from_days(dates[0].days() as u32),
                Date::from_days(dates[n_dates - 1].days() as u32),
            )
            .ok_or_else(|| invalid("Strat label window invalid"))?;
            let dataset_name = env
                .env
                .market_input(&market, Frequency::D1)
                .map_err(|error| LabError::Internal(format!("Strat label binding: {error:?}")))?
                .dataset()
                .to_string();
            super::scheduler::materialize_dataset_columns_on_demand(
                env,
                &dataset_name,
                window,
                &["close".to_string(), "prev_close".to_string()],
                None,
                Some(data_budget),
                None,
            )?;
            let source = assemble_factor_label_source(env, first, data_budget, context)?;
            for factor in factors {
                check_label_version_with_pool(
                    &source.input_version,
                    factor.stable_input_version(),
                    Some(&env.pool),
                )?;
            }
            let mut evidence = build_factor_label_evidence(
                &source,
                LabelCaliber::SameDateCloseOverExRightPrevClose,
            )
            .map_err(|error| invalid(format!("LightGBM label evidence: {error:?}")))?;
            if mask_active.is_some() {
                for c in 0..cells {
                    if !combined_active[c] {
                        evidence.panel.values[c] = None;
                        evidence.panel.missing[c] = Some(LabelMissingReason::OutsideParticipation);
                    }
                }
            }
            return Ok(EvaluatedStratLabel {
                label_expr: "default:close/prev_close-1".into(),
                required_purge_sessions,
                effective_purge_sessions,
                evidence,
            });
        }

        // Fallback: pre_close if present, otherwise close / delay(close, 1) - 1
        let use_pre_close = dataset_has_field(env, &market, "pre_close");
        let req_fields = if use_pre_close {
            vec!["close".to_string(), "pre_close".to_string()]
        } else {
            vec!["close".to_string()]
        };
        let (panel, version) = load_raw_fields_panel(
            env,
            &market,
            &dates,
            &instruments,
            &req_fields,
            data_budget,
            context,
        )?;
        for factor in factors {
            check_label_version_with_pool(
                &version,
                factor.stable_input_version(),
                Some(&env.pool),
            )?;
        }
        let close_ch = panel
            .core()
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("close channel unavailable: {e:?}")))?;
        let pre_ch =
            if use_pre_close {
                Some(panel.core().channel_values(1).map_err(|e| {
                    LabError::Internal(format!("pre_close channel unavailable: {e:?}"))
                })?)
            } else {
                None
            };
        let mut values = Vec::with_capacity(cells);
        let mut missing = Vec::with_capacity(cells);
        for t in 0..n_dates {
            for a in 0..n_assets {
                let idx = t * n_assets + a;
                if !combined_active[idx] {
                    values.push(None);
                    missing.push(Some(LabelMissingReason::OutsideParticipation));
                    continue;
                }
                let c = close_ch[idx];
                let pc = if let Some(pch) = pre_ch {
                    pch[idx]
                } else if t > 0 {
                    close_ch[(t - 1) * n_assets + a]
                } else {
                    f64::NAN
                };
                if !c.is_finite() || c <= 0.0 {
                    values.push(None);
                    missing.push(Some(LabelMissingReason::CloseMissing));
                } else if !pc.is_finite() || pc <= 0.0 {
                    values.push(None);
                    missing.push(Some(LabelMissingReason::PrevCloseMissing));
                } else {
                    values.push(Some(c / pc - 1.0));
                    missing.push(None);
                }
            }
        }
        let tag = if use_pre_close {
            "default:close/pre_close-1"
        } else {
            "default:close/delay(close,1)-1"
        };
        let evidence = build_synthetic_evidence(dates, instruments, values, missing, version, tag);
        return Ok(EvaluatedStratLabel {
            label_expr: tag.into(),
            required_purge_sessions,
            effective_purge_sessions,
            evidence,
        });
    }

    // -----------------------------------------------------------------------
    // Case 2: Declarative label Expr DSL (`label_expr == Some(expr)`)
    // -----------------------------------------------------------------------
    let expr = label_expr.ok_or_else(|| invalid("label_expr is required"))?;
    let compiled = parse_label_expr(expr)?;
    let required_purge_sessions = compiled.required_purge_sessions;
    if let Some(p) = user_purge_gap
        && p < required_purge_sessions
    {
        return Err(LabError::Lookahead {
            detail: format!(
                "explicit purge_gap={p} is smaller than label AST required_purge_sessions={required_purge_sessions} for label {expr:?}"
            ),
        });
    }
    let effective_purge_sessions = user_purge_gap.unwrap_or(required_purge_sessions);

    let registry = OperatorRegistry::platform();
    let mut inner_fields = BTreeSet::<String>::new();
    for node in &compiled.fwd_nodes {
        let checked = parse_checked_expression(&node.inner_expr, &registry)
            .map_err(|e| invalid(format!("fwd_ret inner expr invalid: {e:?}")))?;
        for f in checked.referenced_fields() {
            let name = f.as_str().strip_prefix("1d:").unwrap_or(f.as_str());
            inner_fields.insert(name.to_string());
        }
    }
    let placeholder_set: BTreeSet<String> = compiled
        .fwd_nodes
        .iter()
        .map(|n| n.placeholder.clone())
        .collect();
    let outer_checked = parse_checked_expression(&compiled.rewritten_expr, &registry)
        .map_err(|e| invalid(format!("rewritten label expr invalid: {e:?}")))?;
    let mut covariate_fields = BTreeSet::<String>::new();
    for f in outer_checked.referenced_fields() {
        let name = f.as_str().strip_prefix("1d:").unwrap_or(f.as_str());
        if !placeholder_set.contains(name) {
            covariate_fields.insert(name.to_string());
        }
    }
    let all_physical_fields: Vec<String> = inner_fields.union(&covariate_fields).cloned().collect();
    if all_physical_fields.is_empty() {
        return Err(invalid(format!(
            "label expression {expr:?} references no dataset fields"
        )));
    }
    let (raw_panel, version) = load_raw_fields_panel(
        env,
        &market,
        &dates,
        &instruments,
        &all_physical_fields,
        data_budget,
        context,
    )?;
    for factor in factors {
        check_label_version_with_pool(&version, factor.stable_input_version(), Some(&env.pool))?;
    }

    // Build field-name -> channel index map on raw_panel
    let raw_field_idx: BTreeMap<String, usize> = all_physical_fields
        .iter()
        .enumerate()
        .map(|(i, f)| (f.clone(), i))
        .collect();

    let calendar_days = env
        .env
        .bound_calendar()
        .ok()
        .and_then(|c| crate::bound_calendar_epoch_days(&c));

    // Compute each `fwd_ret` placeholder plane from raw (unlagged) prices
    let mut synthetic_planes: Vec<(String, Vec<f64>)> = Vec::new();
    for node in &compiled.fwd_nodes {
        let price_plane = eval_single_expr_on_panel(
            &node.inner_expr,
            raw_panel.clone(),
            &market,
            None,
            calendar_days.clone(),
        )?;
        let h = node.horizon;
        let mut ret_plane = vec![f64::NAN; cells];
        match node.kind {
            FwdRetKind::Forward => {
                if n_dates > h {
                    for t in 0..(n_dates - h) {
                        for a in 0..n_assets {
                            let p0 = price_plane[t * n_assets + a];
                            let p1 = price_plane[(t + h) * n_assets + a];
                            if p0.is_finite() && p1.is_finite() && p0 > 0.0 && p1 > 0.0 {
                                ret_plane[t * n_assets + a] = p1 / p0 - 1.0;
                            }
                        }
                    }
                }
            }
            FwdRetKind::CloseToClose => {
                if n_dates > h {
                    for t in h..n_dates {
                        for a in 0..n_assets {
                            let p0 = price_plane[(t - h) * n_assets + a];
                            let p1 = price_plane[t * n_assets + a];
                            if p0.is_finite() && p1.is_finite() && p0 > 0.0 && p1 > 0.0 {
                                ret_plane[t * n_assets + a] = p1 / p0 - 1.0;
                            }
                        }
                    }
                }
            }
        }
        synthetic_planes.push((node.placeholder.clone(), ret_plane));
    }

    // Add strictly 1-session lagged (`t - 1`) planes for all non-fwd_ret covariates
    for cov in &covariate_fields {
        let ch = raw_field_idx[cov];
        let src = raw_panel
            .core()
            .channel_values(ch)
            .map_err(|e| LabError::Internal(format!("covariate channel {cov}: {e:?}")))?;
        let mut lagged = vec![f64::NAN; cells];
        for t in 1..n_dates {
            let src_off = (t - 1) * n_assets;
            let dst_off = t * n_assets;
            lagged[dst_off..dst_off + n_assets].copy_from_slice(&src[src_off..src_off + n_assets]);
        }
        synthetic_planes.push((cov.clone(), lagged));
    }

    // Pack combined synthetic Panel for evaluating `compiled.rewritten_expr`
    let n_ch = synthetic_planes.len();
    let mut flat_vals = Vec::with_capacity(n_ch * cells);
    let mut flat_miss = Vec::with_capacity(n_ch * cells);
    let mut field_order = Vec::with_capacity(n_ch);
    for (name, plane) in synthetic_planes {
        field_order.push(FieldName::new(&name));
        for v in plane {
            if v.is_finite() {
                flat_vals.push(v);
                flat_miss.push(None);
            } else {
                flat_vals.push(f64::NAN);
                flat_miss.push(Some(MissingReason::Missing));
            }
        }
    }
    let syn_core = PanelCore::try_new(
        n_ch,
        dates.clone(),
        instruments.clone(),
        flat_vals,
        flat_miss,
    )
    .map_err(|e| LabError::Internal(format!("synthetic label PanelCore failed: {e:?}")))?;

    let base_ver = raw_panel.version();
    let syn_inputs: Vec<PanelInputLineage> = base_ver
        .inputs()
        .iter()
        .map(|inp| {
            PanelInputLineage::new(inp.instrument(), field_order.clone(), inp.version().clone())
        })
        .collect();
    let syn_version = PanelVersion::try_new_for_axes(
        &env.env.registry,
        field_order,
        syn_inputs,
        base_ver.as_of(),
        base_ver.calendar().clone(),
        base_ver.universe().cloned(),
        base_ver.price_basis(),
        &dates,
        &instruments,
    )
    .map_err(|e| LabError::Internal(format!("synthetic label PanelVersion failed: {e:?}")))?;
    let syn_panel = Panel::try_new(syn_core, Vec::new(), syn_version)
        .map_err(|e| LabError::Internal(format!("synthetic label Panel failed: {e:?}")))?;

    // Build per-day ParticipationMask so cross-sectional label transforms
    // (`cs_rank_gauss`, `cs_winsorize_q`, `cs_neutralize`) evaluate strictly
    // inside active mask/universe cells.
    let has_any_excluded = combined_active.iter().any(|&a| !a);
    let participation = if has_any_excluded {
        let mut members = Vec::with_capacity(n_dates);
        for t in 0..n_dates {
            let mut set = BTreeSet::new();
            for (a, &inst) in instruments.iter().enumerate() {
                if combined_active[t * n_assets + a] {
                    set.insert(inst);
                }
            }
            members.push(set);
        }
        Some(Participation {
            members,
            min_count: 0,
            fingerprint: sha256_hex(b"strat-label-mask"),
        })
    } else {
        None
    };

    let evaluated = eval_single_expr_on_panel(
        &compiled.rewritten_expr,
        syn_panel,
        &market,
        participation,
        calendar_days,
    )?;

    let mut values = Vec::with_capacity(cells);
    let mut missing = Vec::with_capacity(cells);
    for c in 0..cells {
        if !combined_active[c] {
            values.push(None);
            missing.push(Some(LabelMissingReason::OutsideParticipation));
        } else {
            let v = evaluated[c];
            if v.is_finite() {
                values.push(Some(v));
                missing.push(None);
            } else {
                values.push(None);
                missing.push(Some(LabelMissingReason::CloseMissing));
            }
        }
    }

    let evidence = build_synthetic_evidence(
        dates,
        instruments,
        values,
        missing,
        version,
        &compiled.original_expr,
    );
    Ok(EvaluatedStratLabel {
        label_expr: compiled.original_expr,
        required_purge_sessions,
        effective_purge_sessions,
        evidence,
    })
}
