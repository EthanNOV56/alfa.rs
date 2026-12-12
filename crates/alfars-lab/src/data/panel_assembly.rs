//! Core factor panel resolution, on-demand chunk materialization, and panel
//! assembly shared by `factors::matrix` and legacy task-graph execution.

use std::sync::Arc;

use alfars_audit::AuditEngine;
use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_core::ids::{DataVersion, DatasetHandle, InstrumentId};
use alfars_core::time::{Date, DateRange, Frequency, ResearchCtx, VisibilityCtx};
use alfars_data::{
    AdjustmentAnchor, ColumnSlice, DataError, FieldName, Panel, PanelInput, PanelPriceBasis,
    PanelSpec, Permission, PoolBase, PoolContract, SyncMode,
};
use alfars_expr::{CheckedExpr, OperatorRegistry};

use super::data_env::{
    FactorDataRefs, LabDataEnv, ON_DEMAND_SYNC_CHUNK_SESSIONS, PoolRef, audit_materialization_key,
    chunk_trading_days, materialize_dataset_columns_on_demand, parse_date, research_panel_query,
    sync_dataset,
};
use crate::error::LabError;

// ---------------------------------------------------------------------------
// Pure core panel resolution & assembly helpers (shared by factor_matrix &
// legacy task_graph::scheduler)
// ---------------------------------------------------------------------------

/// Checked direction wrapper shared by `factor_matrix` and `FactorRun`.
pub(crate) fn factor_direction_expression(
    base: CheckedExpr,
    direction: FactorDirection,
    operators: &OperatorRegistry,
) -> Result<CheckedExpr, LabError> {
    match direction {
        FactorDirection::Long => Ok(base),
        FactorDirection::Reverse => operators
            .check_expr(alfars_expr::ast::Expr::Unary {
                op: "neg".to_string(),
                expr: Arc::new(base.normalized().clone()),
            })
            .map_err(|e| LabError::Internal(format!("reverse expression check failed: {e:?}"))),
    }
}

/// Validated inputs of one shared factor panel group.
pub struct FactorPanelInputs {
    pub panel_inputs: Vec<PanelInput>,
    pub window: DateRange,
    pub has_derived_refs: bool,
    pub asof_fields: Vec<FieldName>,
    pub base_fields: Vec<FieldName>,
    pub expr_fields: Vec<FieldName>,
}

/// One assembled panel plus its aligned per-day participation mask.
pub struct FactorPanelAssembly {
    pub panel: Panel,
    pub participation: Option<alfars_expr::eval::Participation>,
    pub window: DateRange,
}

fn materialization_chunks_for_env(
    env: &LabDataEnv,
    window: DateRange,
    chunk_sessions: usize,
) -> Vec<DateRange> {
    if chunk_sessions == 0 {
        return vec![window];
    }
    let Ok(calendar) = env.env.bound_calendar() else {
        return vec![window];
    };
    let days: Vec<Date> = calendar
        .semantics()
        .trading_days_in(window)
        .iter()
        .copied()
        .filter_map(|day| Date::try_from(day).ok())
        .collect();
    chunk_trading_days(&days, chunk_sessions, window)
}

#[allow(
    clippy::too_many_arguments,
    reason = "on-demand chunked materialization carries audit, window, and budget bounds"
)]
pub(crate) fn materialize_on_demand_with_chunk_key(
    env: &mut LabDataEnv,
    handle: &DatasetHandle,
    window: DateRange,
    audit: &mut AuditEngine,
    audit_key: &str,
    cap: Option<u64>,
    chunk_sessions: usize,
) -> Result<(), LabError> {
    if env.env.registry.find(handle).is_some() {
        return materialize_physical_on_demand_key(
            env,
            handle,
            window,
            audit,
            audit_key,
            cap,
            chunk_sessions,
        );
    }
    let decl = env
        .env
        .registry
        .composite(handle)
        .ok_or_else(|| {
            LabError::Internal(format!(
                "on-demand materialization target {handle:?} is neither physical nor composite"
            ))
        })?
        .decl
        .clone();
    let mut members: Vec<DatasetHandle> = decl.fields.iter().map(|cf| cf.from).collect();
    members.sort_by_key(|h| h.0);
    members.dedup();
    for member in &members {
        if env.env.archive.try_current_version(member).is_none() {
            materialize_on_demand_with_chunk_key(
                env,
                member,
                window,
                audit,
                audit_key,
                cap,
                chunk_sessions,
            )?;
        }
    }
    let receipt = {
        let LabDataEnv { env, pool, .. } = env;
        env.feed
            .stitch_composite(pool, handle, Some(window))
            .map_err(|e| {
                LabError::Internal(format!(
                    "on-demand stitch failed for composite {handle:?}: {e:?}"
                ))
            })?
    };
    audit_materialization_key(audit, audit_key, &decl.name, window, &receipt.version)
}

#[allow(
    clippy::too_many_arguments,
    reason = "physical on-demand materialization carries audit, window, and budget bounds"
)]
fn materialize_physical_on_demand_key(
    env: &mut LabDataEnv,
    handle: &DatasetHandle,
    window: DateRange,
    audit: &mut AuditEngine,
    audit_key: &str,
    cap: Option<u64>,
    chunk_sessions: usize,
) -> Result<(), LabError> {
    let name = env.env.registry.descriptor(handle).name.clone();
    let started_unmaterialized = env.env.archive.try_current_version(handle).is_none();
    let chunks = materialization_chunks_for_env(env, window, chunk_sessions);
    let outcome = (|| -> Result<DataVersion, LabError> {
        let mut peak = 0_u64;
        let mut last_version: Option<DataVersion> = None;
        for chunk in &chunks {
            let before = env.pool.retained_data_bytes();
            let (_, receipt) = sync_dataset(env, &name, Some(*chunk), SyncMode::Incremental)?;
            let after = env.pool.retained_data_bytes();
            let growth = after.saturating_sub(before);
            let estimate = after.saturating_add(growth.saturating_mul(2));
            peak = peak.max(estimate);
            if let Some(cap) = cap
                && estimate > cap
            {
                return Err(LabError::ResourceLimit {
                    detail: format!(
                        "on-demand Data materialization for {name:?} needs at least {estimate} bytes (retained {after} + bounded {chunk_sessions}-session chunk transient); max_task_allocation_bytes is {cap}"
                    ),
                });
            }
            if !receipt.receipt.version.fingerprint.is_empty() {
                last_version = Some(receipt.receipt.version);
            }
        }
        let retained = env.pool.retained_data_bytes();
        let peak = peak.max(retained);
        env.data_materialization_peak_bytes =
            Some(env.data_materialization_peak_bytes.unwrap_or(0).max(peak));
        last_version
            .or_else(|| env.env.archive.try_current_version(handle))
            .ok_or_else(|| {
                LabError::Internal(format!(
                    "on-demand materialization for {name:?} published no version"
                ))
            })
    })();
    match outcome {
        Ok(version) => audit_materialization_key(audit, audit_key, &name, window, &version),
        Err(error) => {
            if started_unmaterialized && env.env.archive.try_current_version(handle).is_some() {
                env.pool.clear_rows(handle);
                let _ = env.env.archive.discard_dataset_versions(handle);
            }
            Err(error)
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "bounded PoolRef slice mirrors on-demand materialization bounds"
)]
fn pool_ref_slice_key(
    env: &mut LabDataEnv,
    pool_ref: &PoolRef,
    expr_fields: &[FieldName],
    audit: &mut AuditEngine,
    audit_key: &str,
    research_ctx: ResearchCtx,
    cap: Option<u64>,
    projected: bool,
    max_threads: Option<usize>,
) -> Result<ColumnSlice, LabError> {
    let start = parse_date(&pool_ref.window.0)?;
    let end = parse_date(&pool_ref.window.1)?;
    let window = DateRange::new(start, end)
        .ok_or_else(|| LabError::Internal("PoolRef window start > end".into()))?;
    let instrument = alfars_data::storage::sources::stable_instrument_id(&pool_ref.instrument);
    let handle = env.env.registry.resolve(&pool_ref.dataset).map_err(|e| {
        LabError::Internal(format!(
            "PoolRef dataset {:?} not registered: {e:?}",
            pool_ref.dataset
        ))
    })?;
    let physical = env.env.registry.find(&handle);
    for dep in expr_fields {
        let (_, name) = alfars_expr::ast::split_field(dep.as_str());
        if !pool_ref.columns.iter().any(|c| c == name) {
            return Err(LabError::Internal(format!(
                "PoolRef columns {:?} miss expression dependency {:?} (declared columns must cover the expression field dependencies)",
                pool_ref.dataset, name
            )));
        }
    }
    let columns: Vec<FieldName> = pool_ref
        .columns
        .iter()
        .map(|c| FieldName::new(c.clone()))
        .collect();
    let ctx = VisibilityCtx::Research(research_ctx);
    let retry_err = |e: DataError| {
        LabError::Internal(format!(
            "PoolRef slice failed for {:?} after on-demand materialization (retried once, no loop): {e:?}",
            pool_ref.dataset
        ))
    };
    if physical.is_some() {
        if projected {
            let proj_names: Vec<String> = expr_fields
                .iter()
                .map(|dep| alfars_expr::ast::split_field(dep.as_str()).1.to_string())
                .collect();
            materialize_dataset_columns_on_demand(
                env,
                &pool_ref.dataset,
                window,
                &proj_names,
                Some((audit, audit_key)),
                cap,
                max_threads,
            )?;
            return env
                .pool
                .slice(&ctx, &handle, instrument, window, &columns)
                .map_err(retry_err);
        }
        if env.env.archive.try_current_version(&handle).is_none() {
            materialize_on_demand_with_chunk_key(
                env,
                &handle,
                window,
                audit,
                audit_key,
                cap,
                ON_DEMAND_SYNC_CHUNK_SESSIONS,
            )?;
            return env
                .pool
                .slice(&ctx, &handle, instrument, window, &columns)
                .map_err(retry_err);
        }
    } else {
        match env.pool.slice(&ctx, &handle, instrument, window, &columns) {
            Ok(slice) => return Ok(slice),
            Err(DataError::Unmaterialized { .. } | DataError::StaleComposite { .. }) => {
                materialize_on_demand_with_chunk_key(
                    env,
                    &handle,
                    window,
                    audit,
                    audit_key,
                    cap,
                    ON_DEMAND_SYNC_CHUNK_SESSIONS,
                )?;
                return env
                    .pool
                    .slice(&ctx, &handle, instrument, window, &columns)
                    .map_err(retry_err);
            }
            Err(e) => {
                return Err(LabError::Internal(format!(
                    "PoolRef slice failed for {:?}: {e:?}",
                    pool_ref.dataset
                )));
            }
        }
    }
    env.pool
        .slice(&ctx, &handle, instrument, window, &columns)
        .map_err(|e| {
            LabError::Internal(format!(
                "PoolRef slice failed for {:?}: {e:?}",
                pool_ref.dataset
            ))
        })
}

#[allow(
    clippy::too_many_arguments,
    reason = "panel input resolution carries audit, frequency, cutoff, and budget parameters"
)]
pub(crate) fn resolve_factor_panel_inputs_key(
    env: &mut LabDataEnv,
    refs: &FactorDataRefs,
    referenced_fields: &[FieldName],
    frequency: Frequency,
    audit: &mut AuditEngine,
    audit_key: &str,
    research_ctx: ResearchCtx,
    allocation_cap: Option<u64>,
    projected: bool,
    max_threads: Option<usize>,
) -> Result<FactorPanelInputs, LabError> {
    let mut expr_fields: Vec<FieldName> = referenced_fields
        .iter()
        .filter_map(|field| {
            let (_, name) = alfars_expr::ast::split_field(field.as_str());
            (name != "symbol").then(|| FieldName::new(name))
        })
        .collect();
    if expr_fields.is_empty()
        && let Some(first_input) = refs.inputs.first()
    {
        for col in &first_input.pool.columns {
            expr_fields.push(FieldName::new(col));
        }
    }
    let asof_fields: Vec<FieldName> = expr_fields
        .iter()
        .filter(|field| field.as_str().ends_with("_asof"))
        .cloned()
        .collect();
    let base_fields: Vec<FieldName> = expr_fields
        .iter()
        .filter(|field| !field.as_str().ends_with("_asof"))
        .cloned()
        .collect();
    let base_has_adj_factor = frequency == Frequency::D1
        && refs.inputs.iter().any(|input| {
            env.env
                .registry
                .resolve(&input.pool.dataset)
                .ok()
                .filter(|handle| !env.env.registry.is_q1_asof(handle))
                .and_then(|handle| env.env.registry.panel_metadata(&handle).ok())
                .is_some_and(|meta| {
                    meta.contract
                        .fields
                        .iter()
                        .any(|field| field.name.as_str() == "adj_factor")
                })
        });
    let base_price_basis = if base_has_adj_factor {
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::Cumulative,
        }
    } else {
        PanelPriceBasis::Raw
    };
    let required_base_physical =
        alfars_data::required_physical_input_fields(&base_fields, base_price_basis);
    let mut has_derived_refs = false;
    let mut panel_inputs = Vec::new();
    let mut panel_window: Option<DateRange> = None;
    let mut probed_datasets: std::collections::HashSet<DatasetHandle> =
        std::collections::HashSet::new();
    for input in &refs.inputs {
        let pool_ref = &input.pool;
        let start = parse_date(&pool_ref.window.0)?;
        let end = parse_date(&pool_ref.window.1)?;
        let window = DateRange::new(start, end)
            .ok_or_else(|| LabError::Internal("FactorRun invalid PoolRef window".into()))?;
        if panel_window
            .replace(window)
            .is_some_and(|seen| seen != window)
        {
            return Err(LabError::Internal(
                "FactorRun PoolRef inputs must share one exact window".into(),
            ));
        }
        let dataset = env
            .env
            .registry
            .resolve(&pool_ref.dataset)
            .map_err(|error| {
                LabError::Internal(format!(
                    "FactorRun dataset {:?} not registered: {error:?}",
                    pool_ref.dataset
                ))
            })?;
        if frequency == Frequency::Q1 {
            let metadata = env.env.registry.panel_metadata(&dataset).map_err(|error| {
                LabError::Internal(format!(
                    "FactorRun dataset {:?} metadata: {error:?}",
                    pool_ref.dataset
                ))
            })?;
            if metadata.frequency != Frequency::Q1 {
                return Err(LabError::Internal(format!(
                    "FactorRun Q1 expression references non-Q1 dataset {:?} ({:?})",
                    pool_ref.dataset, metadata.frequency
                )));
            }
        }
        let derived_dataset = env.env.registry.is_q1_asof(&dataset);
        if derived_dataset {
            has_derived_refs = true;
        }
        if !derived_dataset
            && probed_datasets.insert(dataset)
            && !env.has_onboarding_inputs()
            && frequency != Frequency::Q1
        {
            let probe_fields: &[FieldName] = &required_base_physical;
            let _ = pool_ref_slice_key(
                env,
                pool_ref,
                probe_fields,
                audit,
                audit_key,
                research_ctx,
                allocation_cap,
                projected,
                max_threads,
            )?;
        }
        let symbol = pool_ref.instrument.clone();
        if refs.universe.is_none()
            && !env.universe_symbols.is_empty()
            && !env.universe_symbols.iter().any(|s| s == &symbol)
        {
            continue;
        }
        let instrument = alfars_data::storage::sources::stable_instrument_id(&symbol);
        let fields: Vec<FieldName> = pool_ref
            .columns
            .iter()
            .map(|field| {
                let (_, name) = alfars_expr::ast::split_field(field);
                FieldName::new(name)
            })
            .collect();
        let required_fields: &[FieldName] = if derived_dataset {
            &asof_fields
        } else {
            &required_base_physical
        };
        for required in required_fields {
            if !fields.iter().any(|field| field == required) {
                return Err(LabError::Internal(format!(
                    "FactorRun dataset {:?} does not cover expression field {:?}",
                    pool_ref.dataset,
                    required.as_str()
                )));
            }
        }
        panel_inputs.push(PanelInput::new(dataset, instrument, fields));
    }
    if asof_fields.is_empty() && has_derived_refs {
        return Err(LabError::Internal(
            "FactorRun q1_asof refs require at least one 1d:<field>_asof expression leaf".into(),
        ));
    }
    if !asof_fields.is_empty() && !has_derived_refs {
        return Err(LabError::Internal(
            "FactorRun expression uses 1d:<field>_asof leaves but no q1-as-of dataset ref was supplied"
                .into(),
        ));
    }
    let window = panel_window.ok_or_else(|| {
        LabError::Internal("FactorRun requires at least one PoolRef input".into())
    })?;
    if panel_inputs.is_empty() {
        return Err(LabError::Internal(
            "FactorRun universe intersection produced no panel inputs".into(),
        ));
    }
    Ok(FactorPanelInputs {
        panel_inputs,
        window,
        has_derived_refs,
        asof_fields,
        base_fields,
        expr_fields,
    })
}

/// Assemble one shared `Panel` and aligned per-day participation mask for a
/// resolved factor group.
pub fn assemble_factor_panel(
    env: &mut LabDataEnv,
    refs: &FactorDataRefs,
    resolved: FactorPanelInputs,
    market: &str,
    frequency: Frequency,
    research_ctx: ResearchCtx,
    panel_budget: Option<u64>,
) -> Result<FactorPanelAssembly, LabError> {
    let FactorPanelInputs {
        panel_inputs,
        window,
        has_derived_refs,
        asof_fields,
        base_fields,
        expr_fields,
    } = resolved;
    let calendar = env.env.bound_calendar().map_err(|error| {
        LabError::Internal(format!(
            "FactorRun requires the config-assembled BoundCalendar: {error:?}"
        ))
    })?;
    let universe = if let Some(mask) = &refs.mask {
        let members: Vec<InstrumentId> = mask
            .axis
            .iter()
            .map(|s| alfars_data::storage::sources::stable_instrument_id(s))
            .collect();
        Some(PoolContract {
            base: PoolBase::Explicit(members),
            include_delisted: false,
            permission_floor: Permission::Full,
            mask_fingerprint: Some(mask.fingerprint.clone()),
        })
    } else if refs.universe.is_some() {
        return Err(LabError::Internal(
            "FactorRun universe reference without a materialized mask — the injection is \
             incomplete (cr-066 fail-closed)"
                .into(),
        ));
    } else if env.universe_symbols.is_empty() {
        None
    } else {
        let mut members: Vec<InstrumentId> = env
            .env
            .symbol_ids
            .iter()
            .filter_map(|(id, symbol)| {
                env.universe_symbols
                    .iter()
                    .any(|candidate| candidate == symbol)
                    .then_some(InstrumentId::new(*id))
            })
            .collect();
        members.sort();
        members.dedup();
        Some(PoolContract {
            base: PoolBase::Explicit(members),
            include_delisted: false,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        })
    };
    let (as_of, ctx) = research_panel_query(research_ctx)?;
    let use_asof_panel = !asof_fields.is_empty() || has_derived_refs;
    let base_has_adj_factor = frequency == Frequency::D1
        && panel_inputs.iter().any(|input| {
            !env.env.registry.is_q1_asof(&input.dataset())
                && env
                    .env
                    .registry
                    .panel_metadata(&input.dataset())
                    .ok()
                    .is_some_and(|meta| {
                        meta.contract
                            .fields
                            .iter()
                            .any(|field| field.name.as_str() == "adj_factor")
                    })
        });
    let base_price_basis = if base_has_adj_factor {
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::Cumulative,
        }
    } else {
        PanelPriceBasis::Raw
    };
    let panel = if !use_asof_panel {
        let panel_spec = PanelSpec::try_new(
            &env.env.registry,
            &env.env.symbol_ids,
            market.to_string(),
            panel_inputs,
            expr_fields,
            window,
            as_of,
            frequency,
            universe,
            alfars_data::Usage::Research,
            base_price_basis,
        )
        .map_err(|error| LabError::Internal(format!("FactorRun panel spec invalid: {error:?}")))?;
        env.factor_panel(&ctx, &calendar, &panel_spec, panel_budget)
            .map_err(|error| {
                LabError::Internal(format!("FactorRun panel assembly failed: {error:?}"))
            })?
    } else {
        if env.has_onboarding_inputs() {
            return Err(LabError::Internal(
                "FactorRun with q1_asof leaves cannot consume daily onboarding inputs".into(),
            ));
        }
        let base_physical_fields =
            alfars_data::required_physical_input_fields(&base_fields, base_price_basis);
        let mut derived_inputs = Vec::new();
        let mut base_inputs = Vec::new();
        for input in panel_inputs {
            if env.env.registry.is_q1_asof(&input.dataset()) {
                derived_inputs.push(PanelInput::new(
                    input.dataset(),
                    input.instrument(),
                    asof_fields.clone(),
                ));
            } else {
                base_inputs.push(PanelInput::new(
                    input.dataset(),
                    input.instrument(),
                    base_physical_fields.clone(),
                ));
            }
        }
        if derived_inputs.is_empty() {
            return Err(LabError::Internal(
                "FactorRun expression uses 1d:<field>_asof leaves but no q1-as-of dataset input survives the universe filter"
                    .into(),
            ));
        }
        if base_inputs.is_empty() && !base_fields.is_empty() {
            return Err(LabError::Internal(
                "FactorRun expression mixes 1d:<field>_asof and physical D1 leaves but no physical D1 input survives the universe filter"
                    .into(),
            ));
        }
        if !base_inputs.is_empty() && base_fields.is_empty() {
            return Err(LabError::Internal(
                "FactorRun supplied a physical D1 dataset ref but the expression has no physical D1 leaf"
                    .into(),
            ));
        }
        let derived_spec = PanelSpec::try_new(
            &env.env.registry,
            &env.env.symbol_ids,
            market.to_string(),
            derived_inputs,
            asof_fields.clone(),
            window,
            as_of,
            Frequency::D1,
            universe.clone(),
            alfars_data::Usage::Research,
            PanelPriceBasis::Raw,
        )
        .map_err(|error| {
            LabError::Internal(format!("FactorRun q1_asof panel spec invalid: {error:?}"))
        })?;
        let derived_panel = env
            .factor_panel(&ctx, &calendar, &derived_spec, panel_budget)
            .map_err(|error| {
                LabError::Internal(format!(
                    "FactorRun q1_asof panel assembly failed: {error:?}"
                ))
            })?;
        if base_inputs.is_empty() {
            derived_panel
        } else {
            let base_spec = PanelSpec::try_new(
                &env.env.registry,
                &env.env.symbol_ids,
                market.to_string(),
                base_inputs,
                base_fields.clone(),
                window,
                as_of,
                Frequency::D1,
                universe,
                alfars_data::Usage::Research,
                base_price_basis,
            )
            .map_err(|error| {
                LabError::Internal(format!("FactorRun base D1 panel spec invalid: {error:?}"))
            })?;
            let base_panel = env
                .factor_panel(&ctx, &calendar, &base_spec, panel_budget)
                .map_err(|error| {
                    LabError::Internal(format!(
                        "FactorRun base D1 panel assembly failed: {error:?}"
                    ))
                })?;
            alfars_data::panel::align::quarterly::merge_q1_asof_d1_panel(
                &env.env.registry,
                base_panel,
                derived_panel,
            )
            .map_err(|error| {
                LabError::Internal(format!("FactorRun as-of panel merge failed: {error:?}"))
            })?
        }
    };
    let participation = match &refs.mask {
        _ if frequency == Frequency::Q1 => None,
        None => None,
        Some(mask) => {
            let mut by_day: std::collections::BTreeMap<
                Date,
                std::collections::BTreeSet<InstrumentId>,
            > = std::collections::BTreeMap::new();
            for (day, bits) in mask.days.iter().zip(mask.members.iter()) {
                let date = parse_date(day)?;
                let members: std::collections::BTreeSet<InstrumentId> = mask
                    .axis
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| bits.as_bytes().get(*i) == Some(&b'1'))
                    .map(|(_, s)| alfars_data::storage::sources::stable_instrument_id(s))
                    .collect();
                by_day.insert(date, members);
            }
            let members = panel
                .dates()
                .iter()
                .map(|&td| {
                    Date::try_from(td)
                        .ok()
                        .and_then(|d| by_day.get(&d).cloned())
                        .ok_or_else(|| {
                            LabError::Internal(
                                "participation mask day mismatch: panel date absent from the \
                                 mask axis (cr-066 calendar divergence)"
                                    .into(),
                            )
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Some(alfars_expr::eval::Participation {
                members,
                min_count: 0,
                fingerprint: mask.fingerprint.clone(),
            })
        }
    };
    Ok(FactorPanelAssembly {
        panel,
        participation,
        window,
    })
}
