//! Unlagged raw factor evaluation, chunked field planning, lagged aligned
//! expression evaluation, and dynamic universe membership queries.

use std::collections::BTreeSet;
use std::sync::Arc;

use alfars_contracts::domain_ids::expr::{FactorDirection, FactorId};
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, Frequency, TradingDate};
use alfars_data::FieldName;
use alfars_expr::eval::{EvalEngine, ExprInput, PreparedEvalRequest};
use alfars_expr::{CheckedExpr, OperatorRegistry, parse_checked_program};

use super::types::{
    FactorMatrixCandidate, RawFactorMatrixManyOutput, RawFactorMatrixOutput, panel_bytes,
    reject_label_only_ops, union_field_name,
};
use super::universe::{
    build_dynamic_participation_chain, build_inline_universe_plan, compute_primary_row_presence,
    eval_universe_mask_matrix, inject_inline_universe_channels,
    resolve_effective_universe_and_mask_chain,
};
use crate::data::panel_assembly::{
    FactorPanelAssembly, assemble_factor_panel, factor_direction_expression,
    resolve_factor_panel_inputs_key,
};
use crate::error::LabError;
use crate::parallel::Workers;
use crate::session::{AlfarsLab, resolve_symbols};

/// Evaluate one expression without applying `lag_factor_panel_once`, returning
/// raw `t`-aligned values for mathematical parity verification.
#[allow(
    clippy::too_many_arguments,
    reason = "raw factor matrix evaluation binds lab session, expressions, universe/mask filters, and budget options"
)]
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
    if lab.data_env().is_none() {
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

/// Evaluate many expressions in parallel over ONE shared assembled `Panel`,
/// returning unlagged (`lag_sessions = 0`) raw matrices without `.afac`/lag/record
/// overhead.
#[allow(
    clippy::too_many_arguments,
    reason = "raw factor matrix evaluation binds lab session, expressions, universe/mask filters, and budget options"
)]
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
    if lab.data_env().is_none() {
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

    let mut keys: Vec<String> = Vec::with_capacity(parsed_items.len());
    let mut prepared_reqs: Vec<PreparedEvalRequest> = Vec::with_capacity(parsed_items.len());
    let mut max_job = 0_u64;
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
        max_job = max_job.max(scratch.saturating_add(out_bytes));
        keys.push(key);
        prepared_reqs.push(prepared);
    }
    let retained_now = lab
        .data_env()
        .map_or(0, |e| e.pool.retained_data_bytes())
        .saturating_add(lab.retained_session_cache_bytes())
        .saturating_add(panel_actual)
        .saturating_add(64 * 1024 * 1024);
    let resolved_workers = Workers::resolve(max_threads, true)?;
    let mut workers = if prepared_reqs.len() <= 1 {
        resolved_workers
    } else {
        resolved_workers.capped(prepared_reqs.len())
    };
    while workers.count() > 1
        && retained_now
            .saturating_add(workers.overhead()?)
            .saturating_add(max_job)
            > max_task_allocation_bytes
    {
        workers = workers.capped(workers.count() - 1);
    }
    let base = workers.admit(retained_now, max_task_allocation_bytes)?;
    if !prepared_reqs.is_empty() {
        let singleton = base
            .checked_add(max_job)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "parallel working allocation overflow".into(),
            })?;
        if singleton > max_task_allocation_bytes {
            return Err(LabError::ResourceLimit {
                detail: format!(
                    "parallel singleton requires {singleton} bytes; cap {max_task_allocation_bytes}"
                ),
            });
        }
        if max_job > 0 && prepared_reqs.len() > 1 {
            let budget_width =
                ((max_task_allocation_bytes.saturating_sub(base)) / max_job).max(1) as usize;
            workers = workers.capped(budget_width);
        }
    }
    let raw_results = engine.evaluate_raw_batch_cse(&prepared_reqs, Some(workers.count()));
    let mut values: Vec<(String, Vec<f64>)> = Vec::with_capacity(prepared_reqs.len());
    for (key, res) in keys.into_iter().zip(raw_results) {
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
    }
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
