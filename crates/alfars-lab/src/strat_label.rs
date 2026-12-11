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
use alfars_diag::legacy::factor_evidence::{
    FactorLabelEvidence, LabelCaliber, LabelMissingReason, LabelPanel, build_factor_label_evidence,
};
use alfars_expr::eval::{EvalEngine, ExprInput, Participation, PreparedEvalRequest};
use alfars_expr::parser::{CheckedLabelExpr, parse_checked_label_expression};
use alfars_expr::{CheckedExpr, FactorError, OperatorRegistry};
use alfars_strat::{FactorPanelView, StratError, compute_fwd_ret_plane};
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
///
/// Delegates to `alfars_expr::parser::reject_label_only_ops` so `#` comments and
/// quoted string literals never false-trigger.
pub fn reject_label_only_ops(expr: &str) -> Result<(), LabError> {
    match alfars_expr::parser::reject_label_only_ops(expr) {
        Ok(()) => Ok(()),
        Err(FactorError::ContractViolation { detail }) => Err(LabError::Lookahead { detail }),
        Err(FactorError::ResourceLimit { detail }) => Err(LabError::ResourceLimit { detail }),
        Err(FactorError::Parse { source }) => Err(invalid(source)),
        Err(other) => Err(invalid(format!("{other:?}"))),
    }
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

/// Zero-copy borrowed [`FactorPanelView`] projection for a slice of L3 [`FactorValueRecord`]s.
pub(crate) fn factor_panel_views<'a>(
    factors: &[&'a FactorValueRecord],
) -> Vec<FactorPanelView<'a>> {
    factors
        .iter()
        .map(|factor| {
            let panel = factor.panel();
            FactorPanelView {
                dates: &panel.dates,
                instruments: &panel.instruments,
                values: &panel.values,
                missing: &panel.missing,
            }
        })
        .collect()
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
    let fields: Vec<FieldName> = field_names.iter().map(FieldName::new).collect();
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

fn eval_checked_expr_on_panel(
    checked: CheckedExpr,
    label_tag: &str,
    panel: Panel,
    market: &str,
    participation: Option<Participation>,
    calendar_days: Option<std::sync::Arc<[i32]>>,
    registry: &OperatorRegistry,
) -> Result<Vec<f64>, LabError> {
    let request = PreparedEvalRequest::new(
        FactorId(0),
        checked,
        vec![ExprInput::panel(panel)],
        market.to_string(),
        None,
        participation,
        registry,
    )
    .map_err(|e| {
        invalid(format!(
            "label expr request failed for {label_tag:?}: {e:?}"
        ))
    })?
    .with_calendar_days(calendar_days);
    let engine = EvalEngine::new(registry);
    let fv = engine
        .evaluate_batch(&request)
        .map_err(|e| invalid(format!("label expr eval failed for {label_tag:?}: {e:?}")))?;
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
    let registry = OperatorRegistry::platform();
    let compiled: CheckedLabelExpr = parse_checked_label_expression(expr, &registry)
        .map_err(|e| invalid(format!("invalid label expression {expr:?}: {e:?}")))?;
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

    let mut inner_fields = BTreeSet::<String>::new();
    for node in &compiled.fwd_nodes {
        for f in node.inner.referenced_fields() {
            let name = f.as_str().strip_prefix("1d:").unwrap_or(f.as_str());
            inner_fields.insert(name.to_string());
        }
    }
    let placeholder_set: BTreeSet<String> = compiled
        .fwd_nodes
        .iter()
        .map(|n| n.placeholder.clone())
        .collect();
    let mut covariate_fields = BTreeSet::<String>::new();
    for f in compiled.rewritten.referenced_fields() {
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
        let price_plane = eval_checked_expr_on_panel(
            node.inner.clone(),
            &node.placeholder,
            raw_panel.clone(),
            &market,
            None,
            calendar_days.clone(),
            &registry,
        )?;
        let ret_plane = compute_fwd_ret_plane(node, &price_plane, n_dates, n_assets)
            .map_err(LabError::Strat)?;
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

    let evaluated = eval_checked_expr_on_panel(
        compiled.rewritten,
        &compiled.original_source,
        syn_panel,
        &market,
        participation,
        calendar_days,
        &registry,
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
        &compiled.original_source,
    );
    Ok(EvaluatedStratLabel {
        label_expr: compiled.original_source,
        required_purge_sessions,
        effective_purge_sessions,
        evidence,
    })
}
