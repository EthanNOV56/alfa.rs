//! CR-170: chronological orchestration of single-date position-only solves.
use super::*;
use alfars_core::ids::InstrumentId;
use alfars_data::legacy::research::{
    DailyStyleProjection, LegacyResearchEnvExt, ResearchBenchmarkDependencies,
    ShareExchangeSnapshot,
};
use alfars_risk::{
    DailyStyleReport, compact_ledoit_wolf_from_view, projected_daily_styles,
    projected_pure_style_portfolios,
};
use alfars_warehouse::legacy::execution_storage::{
    LegacyExecutionAllocationExt, LegacyExecutionStorageExt, WarehouseExecutionArtifactPlan,
};
use alfars_warehouse::{
    ArtifactWriteContext, FactorWarehouseStore, PreparedArtifact, WarehouseForeignId,
};
use sha2::{Digest, Sha256};
use std::sync::Arc;

const CHUNK: usize = 32;
const SCHEMA: &str = "controlled-opt-chunks-v1";
pub(in crate::strat_lgbm_research::execution) const EXECUTION_PRICE_SCHEMA: &str =
    "research-execution-prices.v1";
const EXECUTION_PRICE_KIND: &str = "controlled-opt-execution-prices";

pub(in crate::strat_lgbm_research::execution) fn execution_price_reference(
    prices: &alfars_data::legacy::research::factor_inputs::DataExecutionPrices,
    artifact_id: &str,
) -> serde_json::Value {
    serde_json::json!({"artifact_id":artifact_id,"schema":EXECUTION_PRICE_SCHEMA,
        "fingerprint":prices.fingerprint(),"parent_dates":prices.parent_version().dates.len(),
        "output_start":prices.output_start(),"output_dates":prices.dates().len(),
        "assets":prices.instruments().len()})
}

#[cfg(test)]
pub(in crate::strat_lgbm_research::execution) fn execution_capture_reference(
    prices: &alfars_data::legacy::research::factor_inputs::DataExecutionPrices,
    evidence_file: &str,
) -> serde_json::Value {
    let mut reference = execution_price_reference(prices, evidence_file);
    let object = reference
        .as_object_mut()
        .expect("execution reference object");
    let file = object.remove("artifact_id").expect("artifact reference");
    object.insert("evidence_file".into(), file);
    reference
}

// The session copies only its existing admitted axes/event state. Every market
// plane and the canonical source identity are borrowed from the same Data owner.
pub(in crate::strat_lgbm_research::execution) fn execution_session(
    prices: &alfars_data::legacy::research::factor_inputs::DataExecutionPrices,
    axis: &[u64],
    exchange: &ShareExchangeSnapshot,
    cost: alfars_executor::MatrixCostDecl,
    additional_bytes: usize,
) -> Result<ControlledMatrixSession, LabError> {
    if axis.len() != prices.instruments().len()
        || axis
            .iter()
            .zip(prices.instruments())
            .any(|(key, id)| *key != id.as_u64())
    {
        return Err(invalid("execution demand session asset axis differs"));
    }
    ControlledMatrixSession::with_share_exchange(
        axis,
        prices.dates(),
        prices.fingerprint(),
        prices.symbols(),
        exchange,
        cost,
        additional_bytes,
    )
    .map_err(|e| invalid(e.to_string()))
}

pub(in crate::strat_lgbm_research::execution) fn encode_execution_prices(
    prices: &alfars_data::legacy::research::factor_inputs::DataExecutionPrices,
    plan: &WarehouseExecutionArtifactPlan<'_>,
) -> Result<Vec<u8>, LabError> {
    // Persistence admits the complete physical profile before E exists. Data
    // checks its exact W plus its separate 65,536-byte encoder scratch first.
    let bytes = prices
        .encode_evidence(plan.encoder_grant())
        .map_err(|e| crate::scheduler::data_resource_error("execution evidence encoding", e))?;
    if add(bytes.capacity(), 65_536)? > plan.encoder_grant() {
        return Err(resource(
            "execution evidence capacity exceeds publication reservation",
        ));
    }
    Ok(bytes)
}

#[cfg(test)]
pub(in crate::strat_lgbm_research::execution) fn reopen_execution_prices(
    store: &FactorWarehouseStore,
    checkpoint: &alfars_warehouse::WarehouseCheckpoint,
    reference: &serde_json::Value,
    additional_bytes: usize,
) -> Result<alfars_data::legacy::research::factor_inputs::DataExecutionPrices, LabError> {
    use std::io::Read;
    let id = reference["artifact_id"]
        .as_str()
        .ok_or_else(|| invalid("execution evidence reference has no artifact id"))?;
    let manifest = checkpoint
        .artifacts
        .iter()
        .find(|value| value.id.as_str() == id)
        .ok_or_else(|| invalid("execution evidence absent from referencing checkpoint"))?;
    if manifest.artifact_kind != EXECUTION_PRICE_KIND
        || manifest.semantic_version != EXECUTION_PRICE_SCHEMA
        || reference["schema"].as_str() != Some(EXECUTION_PRICE_SCHEMA)
        || reference["fingerprint"].as_str() != Some(manifest.source_fingerprint.as_str())
        || manifest.total_uncompressed_bytes > store.config().max_artifact_bytes
    {
        return Err(invalid("execution evidence manifest/reference differs"));
    }
    let length = usize::try_from(manifest.total_uncompressed_bytes).map_err(resource)?;
    // E is caller-held and excluded from the reader's additional grant. The
    // admitted reader owns its metadata, same-handle preflight and serial page
    // phases; keep that entire grant unavailable until the reader is dropped.
    grant(
        additional_bytes,
        add(length, std::mem::size_of::<Vec<u8>>())?,
        "execution evidence bounded readback",
    )?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(resource)?;
    let remaining = grant(
        additional_bytes,
        add(bytes.capacity(), std::mem::size_of::<Vec<u8>>())?,
        "execution evidence read capacity",
    )?;
    bytes.resize(length, 0);
    {
        let mut reader = store
            .open_execution_checkpoint_artifact(checkpoint, &manifest.id, remaining)
            .map_err(AlfarsLab::research_persistence_error)?;
        grant(
            remaining,
            reader
                .retained_allocation_bytes()
                .map_err(AlfarsLab::research_persistence_error)?,
            "execution evidence reader owner",
        )?;
        reader
            .read_exact(&mut bytes)
            .map_err(|e| invalid(e.to_string()))?;
        let mut end = [0u8; 1];
        if reader.read(&mut end).map_err(|e| invalid(e.to_string()))? != 0 {
            return Err(invalid("execution evidence has trailing artifact bytes"));
        }
    }
    let prices =
        alfars_data::legacy::research::factor_inputs::DataExecutionPrices::reopen_evidence(
            &bytes, remaining,
        )
        .map_err(|e| crate::scheduler::data_resource_error("execution evidence reopen", e))?;
    // Compare borrowed fields; do not allocate a second reference Value or id.
    if reference.as_object().map(|value| value.len()) != Some(7)
        || reference["fingerprint"].as_str() != Some(prices.fingerprint())
        || reference["parent_dates"].as_u64()
            != Some(u64::try_from(prices.parent_version().dates.len()).map_err(resource)?)
        || reference["output_start"].as_u64()
            != Some(u64::try_from(prices.output_start()).map_err(resource)?)
        || reference["output_dates"].as_u64()
            != Some(u64::try_from(prices.dates().len()).map_err(resource)?)
        || reference["assets"].as_u64()
            != Some(u64::try_from(prices.instruments().len()).map_err(resource)?)
    {
        return Err(invalid("execution evidence reference geometry differs"));
    }
    drop(bytes);
    Ok(prices)
}

fn score_origin(research: &ResearchScoreView<'_>) -> serde_json::Value {
    let models: Vec<_> = research.model_windows.iter().map(|w| serde_json::json!({
        "training_start":w.training_start,"training_end":w.training_end,
        "inference_start":w.inference_start,"inference_end":w.inference_end,
        "training_samples":w.training_samples,"model_digest":format!("{:x}",Sha256::digest(w.model_text.as_bytes())),
    })).collect();
    let mut origin = serde_json::json!({"method":if research.benchmark_summary.is_some(){"factor_benchmark"}else{"lightgbm"},
        "factor_benchmark":research.benchmark_summary,"models":models,"parameters":research.parameters,
        "coverage":research.origin.coverage.content_fingerprint,"source":research.origin.coverage.source,
        "universe":research.origin.coverage.universe,
        "listing_source":research.origin.coverage.listing_source,"required_fields":research.origin.required_fields,
        "calculation_window":research.origin.calculation_window,"inference_window":research.origin.inference_window,
        "termination_policy":crate::research_termination::tag(research.origin.termination_notices.as_deref()),
        "fitted_summary":research.fitted.as_ref().map(|s|&s.scores.summary),
        "qualification":"native sealed score owner; fitted dates are retrospective in-sample; inference uses only earlier training observations"});
    if let Some(context) = &research.origin.coverage.security_code_history {
        origin["security_code_history"] = serde_json::json!(context);
    }
    origin
}

fn add(a: usize, b: usize) -> Result<usize, LabError> {
    a.checked_add(b)
        .ok_or_else(|| resource("Opt allocation overflow"))
}
fn mul(a: usize, b: usize) -> Result<usize, LabError> {
    a.checked_mul(b)
        .ok_or_else(|| resource("Opt allocation overflow"))
}
fn grant(cap: usize, used: usize, stage: &str) -> Result<usize, LabError> {
    cap.checked_sub(used)
        .ok_or_else(|| resource(format!("{stage} needs {used} bytes with limit {cap}")))
}

// The seven scalar/reference entries fit one installed std BTreeMap leaf
// (B=6, capacity=11). Its five fields are parent pointer, parent index, length,
// eleven String slots and eleven Value slots; charge every possible padding
// byte as well. This is a source-derived node layout bound, not a MiB reserve.
fn execution_reference_node_bytes() -> Result<usize, LabError> {
    use std::mem::{align_of, size_of};
    let alignment = align_of::<serde_json::Value>()
        .max(align_of::<String>())
        .max(align_of::<usize>());
    add(
        size_of::<serde_json::Value>(),
        add(
            add(size_of::<usize>(), 2 * size_of::<u16>())?,
            add(
                mul(
                    11,
                    add(size_of::<String>(), size_of::<serde_json::Value>())?,
                )?,
                mul(5, alignment - 1)?,
            )?,
        )?,
    )
}

fn execution_reference_bound(fingerprint: &str) -> Result<usize, LabError> {
    // Seven fixed key strings total 70 bytes; the canonical SHA256 artifact
    // id is 64 bytes. All other strings are borrowed inputs until conversion.
    add(
        execution_reference_node_bytes()?,
        add(
            70 + 64,
            add(EXECUTION_PRICE_SCHEMA.len(), fingerprint.len())?,
        )?,
    )
}

pub(in crate::strat_lgbm_research::execution) fn execution_reference_retained(
    value: &serde_json::Value,
) -> Result<usize, LabError> {
    let object = value
        .as_object()
        .ok_or_else(|| invalid("execution reference is not an object"))?;
    if object.len() != 7 {
        return Err(invalid("execution reference must have seven entries"));
    }
    object
        .iter()
        .try_fold(execution_reference_node_bytes()?, |bytes, (key, value)| {
            let bytes = add(bytes, key.capacity())?;
            match value {
                serde_json::Value::String(value) => add(bytes, value.capacity()),
                serde_json::Value::Number(_) => Ok(bytes),
                _ => Err(invalid("execution reference contains a nonscalar value")),
            }
        })
}

fn execution_publication_context(
    attempted_at: u64,
    additional_bytes: usize,
) -> Result<(ArtifactWriteContext, WarehouseForeignId, usize), LabError> {
    use std::fmt::Write;
    use std::mem::size_of;
    let code = alfars_core::provenance::git_hash();
    let prefix = "alfars.controlled-opt-attempt.v1:";
    let fixed = add(
        size_of::<ArtifactWriteContext>(),
        add(
            size_of::<WarehouseForeignId>(),
            add(
                size_of::<String>(),
                add(
                    size_of::<uuid::Uuid>(),
                    add(size_of::<Sha256>(), size_of::<[u8; 32]>())?,
                )?,
            )?,
        )?,
    )?;
    let requested = add(code.len(), add(prefix.len() + 36, 64)?)?;
    grant(
        additional_bytes,
        add(fixed, requested)?,
        "execution publication context",
    )?;
    let mut code_git_hash = String::new();
    code_git_hash
        .try_reserve_exact(code.len())
        .map_err(resource)?;
    grant(
        additional_bytes,
        add(
            fixed,
            add(code_git_hash.capacity(), add(prefix.len() + 36, 64)?)?,
        )?,
        "execution context capacity",
    )?;
    code_git_hash.push_str(code);
    let mut attempt = String::new();
    attempt
        .try_reserve_exact(prefix.len() + 36)
        .map_err(resource)?;
    grant(
        additional_bytes,
        add(
            fixed,
            add(code_git_hash.capacity(), add(attempt.capacity(), 64)?)?,
        )?,
        "execution attempt capacity",
    )?;
    write!(&mut attempt, "{prefix}{}", uuid::Uuid::new_v4()).map_err(resource)?;
    let mut digest = String::new();
    digest.try_reserve_exact(64).map_err(resource)?;
    grant(
        additional_bytes,
        add(
            fixed,
            add(
                code_git_hash.capacity(),
                add(attempt.capacity(), digest.capacity())?,
            )?,
        )?,
        "execution key capacity",
    )?;
    write!(&mut digest, "{:x}", Sha256::digest(attempt.as_bytes())).map_err(resource)?;
    drop(attempt);
    let retained = add(
        size_of::<ArtifactWriteContext>(),
        add(
            code_git_hash.capacity(),
            add(size_of::<WarehouseForeignId>(), digest.capacity())?,
        )?,
    )?;
    let key = WarehouseForeignId::parse(digest).map_err(|e| {
        AlfarsLab::research_persistence_error(alfars_warehouse::warehouse_id_error(e))
    })?;
    Ok((
        ArtifactWriteContext {
            attempted_at_micros: attempted_at,
            code_git_hash,
        },
        key,
        retained,
    ))
}

fn artifact_roster_retained(artifacts: &Vec<PreparedArtifact>) -> Result<usize, LabError> {
    // Inline artifacts already reside in the Vec backing, including unused
    // reserved slots. Count each artifact's owned heap graph in addition.
    let inline = std::mem::size_of::<PreparedArtifact>();
    artifacts.iter().try_fold(
        add(
            std::mem::size_of::<Vec<PreparedArtifact>>(),
            mul(artifacts.capacity(), inline)?,
        )?,
        |bytes, artifact| {
            add(
                bytes,
                grant(
                    artifact
                        .retained_allocation_bytes()
                        .map_err(AlfarsLab::research_persistence_error)?,
                    inline,
                    "prepared artifact inline",
                )?,
            )
        },
    )
}

fn checkpoint_retained(
    checkpoint: &Option<alfars_warehouse::WarehouseCheckpoint>,
) -> Result<usize, LabError> {
    use alfars_warehouse::WarehouseCheckpoint;
    checkpoint.as_ref().map_or(Ok(0), |value| {
        grant(
            value
                .retained_allocation_bytes()
                .map_err(AlfarsLab::research_persistence_error)?,
            std::mem::size_of::<WarehouseCheckpoint>(),
            "checkpoint inline owner",
        )
    })
}
fn ids_with_value(axis: &[InstrumentId], values: &[f64]) -> Vec<InstrumentId> {
    axis.iter()
        .zip(values)
        .filter_map(|(id, value)| (*value != 0.0).then_some(*id))
        .collect()
}
fn storage_rows(
    projection: &DailyStyleProjection,
    storage: &[InstrumentId],
) -> Result<Vec<usize>, LabError> {
    projection
        .observations()
        .panel()
        .instruments()
        .iter()
        .map(|id| {
            storage
                .binary_search(id)
                .map_err(|_| invalid("dated projection absent from reserved storage"))
        })
        .collect()
}

struct Morning {
    basis: String,
    benchmark: String,
    diagnostic: serde_json::Value,
    pure: [Option<f64>; 7],
}

#[allow(clippy::too_many_arguments)]
fn decision(
    projection: &DailyStyleProjection,
    research: &ResearchScoreView<'_>,
    score_row: usize,
    previous: &[f64],
    initial: bool,
    storage: &[InstrumentId],
    tradable: &[TradableState],
    explained_gaps: &[bool],
    previous_close: &[f64],
    close: &[f64],
    declaration: &DailyStyleDeclaration,
    cap: usize,
) -> Result<(Vec<f64>, Morning), LabError> {
    let map = storage_rows(projection, storage)?;
    let (values, missing) = research.score_row(score_row);
    let mut scores = Vec::with_capacity(projection.eligible_rows().len());
    let mut states = Vec::with_capacity(projection.eligible_rows().len());
    let mut restricted = Vec::new();
    if let Some(source) = research.origin.termination_notices.as_deref() {
        for (i, symbol) in projection.observations().symbols().iter().enumerate() {
            if source
                .blocks(symbol, projection.observations().at())
                .map_err(|e| invalid(e.to_string()))?
            {
                restricted.push(i);
            }
        }
    }
    let mut suspended = Vec::new();
    let mut unavailable_scores = Vec::new();
    for &i in projection.eligible_rows() {
        let key = projection.observations().panel().instruments()[i];
        let state = tradable[map[i]];
        states.push(state);
        if restricted.binary_search(&i).is_ok() {
            scores.push(None);
            continue;
        }
        if state == TradableState::Suspended {
            scores.push(None);
            suspended.push(key.as_u64());
            continue;
        }
        let column = research
            .signal
            .instruments
            .binary_search(&key)
            .map_err(|_| invalid(format!("eligible asset {key:?} absent from native scores")))?;
        if missing[column].is_some() || !values[column].is_finite() {
            if explained_gaps[map[i]] {
                scores.push(None);
                unavailable_scores
                    .push(serde_json::json!({"asset_key":key.as_u64(),"reason":missing[column]}));
                continue;
            }
            return Err(invalid(format!(
                "missing eligible score on {:?} for {}: {:?}",
                research.signal.rows[score_row],
                projection.observations().symbols()[i],
                missing[column]
            )));
        }
        scores.push(Some(values[column]));
    }
    let converted = tradable_qcut2weight(&scores, &states, 5, score_row)?
        .ok_or_else(|| invalid("position conversion requires all five nominal bins"))?;
    let mut positions = vec![0.0; map.len()];
    for (&i, value) in projection.eligible_rows().iter().zip(&converted) {
        positions[i] = *value;
    }
    let previous: Vec<_> = map.iter().map(|&i| previous[i]).collect();
    let styles = Arc::new(
        projected_daily_styles(projection, declaration, cap).map_err(|e| invalid(e.to_string()))?,
    );
    let basis = styles
        .normalization_basis_fingerprint()
        .map_err(|e| invalid(e.to_string()))?;
    let styles_grant = grant(cap, styles.estimated_allocation_bytes(), "Opt styles")?;
    let pure = projected_pure_style_portfolios(projection, Arc::clone(&styles), styles_grant)
        .map_err(|e| invalid(e.to_string()))?;
    let mut pnl = [Some(0.0); 7];
    let mut unavailable_returns = vec![Vec::new(); 7];
    for (j, key) in pure.styles().asset_keys().iter().enumerate() {
        let row = storage
            .binary_search(&InstrumentId::new(*key))
            .map_err(|_| invalid("pure axis absent from storage"))?;
        for k in 0..7 {
            let weight = pure.weights()[j * 7 + k];
            if weight == 0.0 {
                continue;
            }
            if !previous_close[row].is_finite()
                || previous_close[row] <= 0.0
                || !close[row].is_finite()
                || close[row] <= 0.0
            {
                pnl[k] = None;
                unavailable_returns[k].push(*key);
            } else if let Some(value) = &mut pnl[k] {
                *value += weight * (close[row] / previous_close[row] - 1.0);
            }
        }
    }
    let pure_diagnostic = serde_json::json!({"gross":pure.gross_weights(),"max_exposure_error":pure.max_exposure_error(),
        "fingerprint":pure.fingerprint(),"asset_keys":pure.styles().asset_keys(),"weights":pure.weights(),
        "daily_pnl":pnl,"unavailable_return_asset_keys":unavailable_returns});
    drop(pure);
    let covariance_keys = styles
        .covariance_rows(projection)
        .map_err(|e| invalid(e.to_string()))?
        .iter()
        .map(|&i| styles.asset_keys()[i])
        .collect::<Vec<_>>();
    let returns = projection
        .daily_returns_for_assets(&covariance_keys, 60, 60, styles_grant)
        .map_err(|e| invalid(e.to_string()))?;
    let covariance_grant = grant(
        styles_grant,
        returns
            .logical_owner_bytes()
            .map_err(|e| resource(e.to_string()))?,
        "Opt return owner",
    )?;
    let covariance = compact_ledoit_wolf_from_view(
        &LedoitWolfDeclaration {
            lookback_sessions: 60,
            minimum_observations: 60,
        },
        &returns,
        projection.observations().at(),
        covariance_grant,
    )
    .map_err(|e| invalid(e.to_string()))?;
    let solve_grant = grant(
        cap,
        alfars_core::codec::canonical_json::canonical_json_exact_len(&pure_diagnostic)
            .map_err(resource)?,
        "Opt retained pure diagnostics",
    )?;
    let control = controls();
    let input = alfars_book::ProjectedLongOnlyControlInput {
        termination_notices: research
            .origin
            .termination_notices
            .as_deref()
            .map(|source| {
                source as &dyn alfars_contracts::market::data_views::TerminationNoticeView
            }),
        projection,
        styles: &styles,
        covariance_source: &returns,
        covariance: &covariance,
        target_positions: &positions,
        previous_weights: (!initial).then_some(&previous),
        controls: &control,
        max_task_allocation_bytes: solve_grant,
    };
    let solved = alfars_book::solve_projected_long_only_controls(&input)
        .map_err(|e| invalid(format!("Opt {:?}: {e:?}", research.signal.rows[score_row])))?;
    #[cfg(test)]
    if initial {
        let method = research
            .benchmark_summary
            .and_then(|v| v["method"].as_str())
            .unwrap_or("lightgbm");
        super::super::controlled_full_period_tests::capture_first_solve(
            projection,
            research.origin.termination_notices.as_deref(),
            &input,
            &solved,
            &scores,
            method,
        );
    }
    let mut targets = vec![0.0; storage.len()];
    for (&i, weight) in map.iter().zip(&solved.weights) {
        targets[i] = *weight;
    }
    let benchmark = projection
        .benchmark_universe()
        .benchmark()
        .fingerprint()
        .to_owned();
    let mut diagnostic = serde_json::json!({"date":research.signal.rows[score_row].days(),
        "asset_keys":styles.asset_keys(),"storage_rows":map,"eligible_rows":projection.eligible_rows(),
        "suspended_strategy_asset_keys":suspended,
        "unavailable_strategy_scores":unavailable_scores,
        "held_rows":projection.held_rows(),"benchmark_weights":projection.benchmark_weights(),
        "industry_rows":projection.industry_rows(),"industries":projection.industries().industries(),
        "industry_revision":projection.industries().source_revision(),"age_eligible":projection.age_eligible(),
        "eligible_scores":scores,"target_positions":positions,"target_weights":solved.weights,
        "style_values":styles.values(),"style_missing_reasons":styles.missing_reasons(),
        "style_observation_counts":styles.observation_counts(),"suspension_derived_counts":styles.suspension_derived_counts(),
        "market_estimated_return_counts":styles.market_estimated_return_counts(),
        "liquidity_clipped":styles.liquidity_clipped(),
        "target_industry_active":solved.industry_active,"target_style_active":solved.style_active,
        "target_one_way_turnover":solved.one_way_turnover,"target_max_violation":solved.max_constraint_violation,
        "objective":solved.objective,"iterations":solved.iterations,"qp_allocation_bytes":solved.allocation_bytes,
        "numerical_zero_count":solved.numerical_zero_count,"numerical_zero_mass":solved.numerical_zero_mass,
        "pure":pure_diagnostic,"normalization_basis":basis,"normalization_asset_keys":styles.normalization_asset_keys(),
        "sources":{"projection":projection.fingerprint(),"styles":styles.fingerprint(),"benchmark":benchmark,
            "returns":returns.fingerprint(),"covariance":covariance.version()}});
    diagnostic["termination_restricted_asset_keys"] = serde_json::json!(
        restricted
            .iter()
            .map(|&i| styles.asset_keys()[i])
            .collect::<Vec<_>>()
    );
    diagnostic["termination_restricted_rows"] = serde_json::json!(restricted);
    diagnostic["termination_formation_target"] = serde_json::json!(0.0);
    Ok((
        targets,
        Morning {
            basis,
            benchmark,
            diagnostic,
            pure: pnl,
        },
    ))
}

fn realized(
    projection: &DailyStyleProjection,
    styles: &DailyStyleReport,
    storage: &[InstrumentId],
    values: &[f64],
    total: f64,
) -> Result<serde_json::Value, LabError> {
    let map = storage_rows(projection, storage)?;
    let weights: Vec<_> = map
        .iter()
        .map(|&i| if total == 0.0 { 0.0 } else { values[i] / total })
        .collect();
    let active: Vec<_> = weights
        .iter()
        .zip(projection.benchmark_weights())
        .map(|(w, b)| w - b)
        .collect();
    let mut industry = BTreeMap::<String, f64>::new();
    for (&row, group) in projection
        .industry_rows()
        .iter()
        .zip(projection.industries().industries())
    {
        *industry.entry(group.clone()).or_default() += active[row];
    }
    let mut unavailable = vec![Vec::new(); 7];
    let exposures: Vec<_> = (0..7)
        .map(|k| {
            let mut sum = 0.0;
            for (i, value) in active.iter().enumerate() {
                match styles.values()[i * 7 + k] {
                    Some(exposure) => sum += value * exposure,
                    None if *value != 0.0 => unavailable[k].push(styles.asset_keys()[i]),
                    None => {}
                }
            }
            unavailable[k].is_empty().then_some(sum)
        })
        .collect();
    Ok(
        serde_json::json!({"asset_keys":styles.asset_keys(),"storage_rows":map,"weights":weights,
        "economic_value":total,"industry_active":industry,"style_active":exposures,
        "style_unavailable_asset_keys":unavailable,"style_values":styles.values(),
        "liquidity_clipped":styles.liquidity_clipped(),
        "benchmark_weights":projection.benchmark_weights(),"industry_rows":projection.industry_rows(),
        "industries":projection.industries().industries(),"projection":projection.fingerprint(),"styles":styles.fingerprint()}),
    )
}

fn publish(
    store: &FactorWarehouseStore,
    key: &WarehouseForeignId,
    context: &ArtifactWriteContext,
    value: &serde_json::Value,
    cap: usize,
    kind: &'static str,
) -> Result<PreparedArtifact, LabError> {
    let size =
        alfars_core::codec::canonical_json::canonical_json_exact_len(value).map_err(resource)?;
    grant(cap, mul(size, 4)?, "Opt report encoding/publication")?;
    let bytes = alfars_core::codec::canonical_json::canonical_json_to_vec_bounded(value, cap)
        .map_err(resource)?;
    store
        .put_artifact(
            &crate::factor_warehouse::OwnerBytesEncoder {
                kind,
                semantic_version: SCHEMA,
                source_fingerprint: key.as_str(),
                bytes: &bytes,
            },
            context,
        )
        .map_err(AlfarsLab::research_persistence_error)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::strat_lgbm_research::execution) fn replay(
    env: &mut crate::scheduler::LabDataEnv,
    context: ResearchCtx,
    research: &ResearchScoreView<'_>,
    first: usize,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    columns: &[Option<usize>],
    prices: &alfars_data::legacy::research::factor_inputs::DataExecutionPrices,
    price_allocation: &ExecutionPriceAllocation,
    tradable: &[TradableState],
    execution_state_source: &str,
    explained_gaps: &[bool],
    exchange: &ShareExchangeSnapshot,
    benchmark: &alfars_data::legacy::research::ResearchIndexClose,
    dependencies: &ResearchBenchmarkDependencies,
    cost: &alfars_executor::MatrixCostDecl,
    selection: &serde_json::Value,
    cap: usize,
    retained: usize,
    store: &FactorWarehouseStore,
    attempted_at: u64,
) -> Result<StratResearchBacktest, LabError> {
    let n = dates.len();
    let m = instruments.len();
    let symbols = prices.symbols();
    let scales = prices.share_scales();
    let close_values = prices.close();
    let execution_values = prices.execution_price();
    if n < 3
        || dates != prices.dates()
        || instruments != prices.instruments()
        || columns.len() != m
        || tradable.len() != mul(n, m)?
        || scales.len() != mul(n, m)?
        || explained_gaps.len() != mul(n, m)?
        || close_values.len() != mul(n, m)?
        || execution_values.len() != mul(n, m)?
    {
        return Err(invalid("full-period Opt execution demand axes differ"));
    }
    let text = symbols.iter().try_fold(0usize, |a, s| add(a, s.len()))?;
    // The caller retains the single closed Data product. There is no second
    // suspension fetch, dense effective-price reserve or extracted scale plane.
    let chunk_reserve = add(mul(mul(CHUNK, m)?, 8192)?, mul(text, CHUNK * 8)?)?;
    let scalar_reserve = add(mul(n, 4096)?, mul(m, 2048)?)?;
    let publication_grant = grant(
        cap,
        add(retained, add(chunk_reserve, scalar_reserve)?)?,
        "Opt retained owners",
    )?;
    #[cfg(test)]
    let probe = super::super::controlled_full_period_tests::OPT_PROBE.get();
    #[cfg(test)]
    let chunk_decisions = if probe > 0 { 2 } else { CHUNK };
    #[cfg(not(test))]
    let chunk_decisions = CHUNK;
    // Reserve the exact finite roster before its first allocation. Artifacts
    // move into these slots; only their heap graphs are added later.
    let roster_count = add(1, (n - 1).div_ceil(chunk_decisions))?;
    let roster_request = add(
        std::mem::size_of::<Vec<PreparedArtifact>>(),
        mul(roster_count, std::mem::size_of::<PreparedArtifact>())?,
    )?;
    grant(
        publication_grant,
        roster_request,
        "Opt artifact roster request",
    )?;
    let mut artifacts = Vec::new();
    artifacts
        .try_reserve_exact(roster_count)
        .map_err(resource)?;
    let roster_inline = artifact_roster_retained(&artifacts)?;
    let remaining = grant(
        publication_grant,
        roster_inline,
        "Opt artifact roster capacity",
    )?;
    let (context_write, key, context_bytes) =
        execution_publication_context(attempted_at, remaining)?;
    let remaining = grant(remaining, context_bytes, "Opt publication context owner")?;
    let publication_lease = store
        .execution_checkpoint_lease(&key, remaining)
        .map_err(AlfarsLab::research_persistence_error)?;
    let lease_bytes = publication_lease
        .retained_allocation_bytes()
        .map_err(AlfarsLab::research_persistence_error)?;
    let remaining = grant(remaining, lease_bytes, "Opt run-wide checkpoint lease")?;
    let head_inline = std::mem::size_of::<Option<alfars_warehouse::WarehouseCheckpoint>>();
    let reference_request = execution_reference_bound(prices.fingerprint())?;
    let remaining = grant(
        remaining,
        add(head_inline, reference_request)?,
        "Opt checkpoint/reference owners",
    )?;
    // The plan's e terms cover E's backing; its inline Vec remains a separate
    // caller reservation. This header is released only after E's actual drop.
    let plan_grant = grant(
        remaining,
        std::mem::size_of::<Vec<u8>>(),
        "execution evidence Vec owner",
    )?;
    let plan = store
        .plan_execution_artifact(&context_write, prices.fingerprint(), plan_grant)
        .map_err(AlfarsLab::research_persistence_error)?;
    let encoded = encode_execution_prices(prices, &plan)?;
    let encoded_len = u64::try_from(encoded.len()).map_err(resource)?;
    if encoded_len > store.config().max_artifact_bytes {
        return Err(resource(format!(
            "execution evidence needs {encoded_len} artifact bytes; warehouse limit {}",
            store.config().max_artifact_bytes
        )));
    }
    let price_artifact = store
        .put_execution_artifact(
            plan,
            &crate::factor_warehouse::OwnerBytesEncoder {
                kind: EXECUTION_PRICE_KIND,
                semantic_version: EXECUTION_PRICE_SCHEMA,
                source_fingerprint: prices.fingerprint(),
                bytes: &encoded,
            },
            &encoded,
        )
        .map_err(AlfarsLab::research_persistence_error)?;
    let price_metadata_reserve = price_artifact
        .retained_allocation_bytes()
        .map_err(AlfarsLab::research_persistence_error)?;
    artifacts.push(price_artifact);
    let artifact_heap = grant(
        artifact_roster_retained(&artifacts)?,
        roster_inline,
        "Opt prepared artifact heap",
    )?;
    grant(
        plan_grant,
        add(encoded.capacity(), artifact_heap)?,
        "execution publication settlement",
    )?;
    let price_artifact = &artifacts[0];
    let execution_prices = execution_price_reference(prices, price_artifact.id().as_str());
    let reference_bytes = execution_reference_retained(&execution_prices)?;
    // Settle the reference before another allocation, preserving the genuine
    // allocator-overcapacity refusal rather than assuming requested capacity.
    let fixed_owners = add(
        context_bytes,
        add(
            lease_bytes,
            add(roster_inline, add(head_inline, reference_bytes)?)?,
        )?,
    )?;
    let operation_budget = grant(
        publication_grant,
        fixed_owners,
        "Opt publication retained owners",
    )?;
    grant(
        operation_budget,
        add(
            artifact_heap,
            add(encoded.capacity(), std::mem::size_of::<Vec<u8>>())?,
        )?,
        "Opt retained publication capacity",
    )?;
    #[cfg(test)]
    {
        let method = research
            .benchmark_summary
            .and_then(|v| v["method"].as_str())
            .unwrap_or("lightgbm");
        let capture_grant = grant(
            operation_budget,
            add(
                artifact_heap,
                add(encoded.capacity(), std::mem::size_of::<Vec<u8>>())?,
            )?,
            "execution byte capture",
        )?;
        if let Some(evidence_file) =
            super::super::controlled_full_period_tests::capture_execution_evidence(
                method,
                &encoded,
                capture_grant,
            )?
        {
            // This legacy consumer capture is an explicitly admitted dense JSON
            // copy. It is serial with warehouse publication and drops before history.
            let capture_reserve = add(mul(mul(n, m)?, 512)?, mul(n, 256)?)?;
            grant(
                operation_budget,
                add(
                    artifact_heap,
                    add(
                        add(encoded.capacity(), std::mem::size_of::<Vec<u8>>())?,
                        capture_reserve,
                    )?,
                )?,
                "Opt genuine market capture",
            )?;
            let axis: Vec<_> = instruments.iter().map(|id| id.as_u64()).collect();
            super::super::controlled_full_period_tests::capture_market(
                method,
                &serde_json::json!({"dates":dates.iter().map(|d|d.days()).collect::<Vec<_>>(),
                "assets":axis,"close":close_values,"execution":execution_values,"states":tradable,
                "native_scores":(first-1..first-1+n).flat_map(|row| {
                    let (values, missing)=research.score_row(row);
                    columns.iter().map(move |column| column.and_then(|i| missing[i].is_none().then_some(values[i])))
                }).collect::<Vec<_>>(),
                "cost":{"buy_fee":cost.buy_fee,"sell_fee":cost.sell_fee,"buy_slippage":cost.buy_slippage,"sell_slippage":cost.sell_slippage},
                "execution_prices":execution_capture_reference(prices, evidence_file),
                "qualification":"genuine consumer inputs; closed Data execution-demand evidence; no reconstructed full adjusted parent"}),
            );
        }
    }
    drop(encoded);
    let available = grant(
        operation_budget,
        artifact_heap,
        "Opt retained execution artifact",
    )?;
    let axis: Vec<_> = instruments.iter().map(|id| id.as_u64()).collect();
    let price_owner = prices.fingerprint();
    let suspension_source = prices.suspension_fingerprint();
    #[cfg(test)]
    let direct_session_bytes =
        super::super::controlled_full_period_tests::check_execution_demand_session(
            prices,
            price_allocation,
            &axis,
            exchange,
            *cost,
            available,
        );
    let mut session = execution_session(prices, &axis, exchange, *cost, available)?;
    #[cfg(test)]
    if let Some(bytes) = direct_session_bytes {
        assert_eq!(session.retained_allocation_bytes(), bytes);
    }
    let operation_budget = grant(
        operation_budget,
        session.retained_allocation_bytes(),
        "Opt session owner",
    )?;
    let visibility = VisibilityCtx::Research(context);
    let declaration = DailyStyleDeclaration {
        verified_suspensions: true,
        suspension_warmup_sessions: 252,
        estimate_ipo_momentum: true,
        clip_suspended_zero_liquidity: true,
        ..DailyStyleDeclaration::asia_barra7()
    };
    let score_origin = score_origin(research);
    let mut references = Vec::new();
    let mut head = None;
    let mut out = StratResearchBacktest {
        dates: dates.to_vec(),
        net_pnl: vec![0.0],
        gross_pnl: vec![0.0],
        commission: vec![0.0],
        slippage: vec![0.0],
        turnover: vec![0.0],
        nav: vec![1.0],
        gross_nav: vec![1.0],
        benchmark_nav: vec![1.0],
        excess: vec![0.0],
        summary: serde_json::Value::Null,
    };
    let mut opening = vec![0.0];
    let mut pure_daily = vec![[Some(0.0); 7]];
    let mut pure_cumulative = vec![[Some(0.0); 7]];
    let mut closing_value = 0.0;
    let mut start = 0;
    let split = dates.iter().position(|d| {
        *d == alfars_core::time::TradingDate::from(research.origin.inference_window.start())
    });
    let mut carry = serde_json::Value::Null;
    while start < n - 1 {
        let caller_artifacts = grant(
            artifact_roster_retained(&artifacts)?,
            roster_inline,
            "Opt retained artifact roster",
        )?;
        let available = grant(
            operation_budget,
            add(caller_artifacts, checkpoint_retained(&head)?)?,
            "Opt retained artifacts and checkpoint",
        )?;
        let end = (start + chunk_decisions + 1).min(n);
        let times: Vec<_> = dates[start + 1..end]
            .iter()
            .map(|d| Timestamp::from_micros(d.days() * 86_400_000_000 + 3_600_000_000))
            .collect();
        let history = env
            .env
            .daily_style_projection_history(
                &env.pool,
                &visibility,
                &research.origin.coverage.universe,
                &times,
                declaration
                    .history_sessions()
                    .map_err(|e| invalid(e.to_string()))?,
                instruments,
                available,
            )
            .map_err(|e| invalid(format!("Opt history {:?}: {e}", dates[start + 1])))?;
        // Bound the existing executor's session/clone, 72-byte cell plane,
        // and 256-byte event plane using its actual chunk, axis and catalog.
        // The retained session already includes source/symbol serialization.
        let executor_reserve = add(
            mul(session.retained_allocation_bytes(), 2)?,
            add(
                mul(mul(end - start, m)?, 384)?,
                add(
                    mul(m, 64)?,
                    add(
                        mul(end - start, add(8192, mul(exchange.terms().len(), 512)?)?)?,
                        65536,
                    )?,
                )?,
            )?,
        )?;
        let execution_cap = grant(available, history.retained_budget(), "Opt execution")?;
        let callback_cap = grant(
            execution_cap,
            executor_reserve,
            "Opt callback after execution reservation",
        )?;
        let event_input = ShareExchangeKernelInputs {
            dates: &dates[start..end],
            symbols,
            source: exchange,
            share_scales: &scales[start * m..end * m],
            allocation_budget_bytes: execution_cap as u64,
        };
        let mut staged = Vec::with_capacity(end - start - 1);
        let chunk_close = &close_values[start * m..end * m];
        #[cfg(test)]
        let corrupted_overlap = if probe == 2 && start > 0 {
            // Mislabel an actual adjacent source row as the overlap row. The
            // negative metadata probe never manufactures a market observation.
            let mut bad = chunk_close.to_vec();
            bad[..m].copy_from_slice(&chunk_close[m..2 * m]);
            Some(bad)
        } else {
            None
        };
        #[cfg(test)]
        let chunk_close = corrupted_overlap.as_deref().unwrap_or(chunk_close);
        let chunk = session
            .run_chunk(
                ControlledChunkInput {
                    dates: &dates[start..end],
                    asset_keys: &axis,
                    price_owner,
                    close: chunk_close,
                    execution_price: &execution_values[start * m..end * m],
                    tradable_state: &tradable[start * m..end * m],
                    share_exchange: Some(&event_input),
                },
                ControlledChunkBudget {
                    available_bytes: execution_cap,
                    callback_workspace_bytes: callback_cap,
                },
                &mut |t, previous, callback_grant| {
                    let mut work = || -> Result<Vec<f64>, LabError> {
                        let held = ids_with_value(instruments, previous);
                        let projection = history
                            .projection(t - start - 1, &held, callback_grant)
                            .map_err(|e| invalid(e.to_string()))?;
                        if dependencies.fingerprint_at(t - 1)
                            != Some(projection.benchmark_universe().benchmark().fingerprint())
                        {
                            return Err(invalid("Opt benchmark changed after dependency planning"));
                        }
                        let day_cap = grant(
                            callback_grant,
                            projection.estimated_allocation_bytes(),
                            "Opt projection",
                        )?;
                        let (targets, morning) = decision(
                            &projection,
                            research,
                            first - 1 + t,
                            previous,
                            t == 1,
                            instruments,
                            &tradable[t * m..(t + 1) * m],
                            &explained_gaps[t * m..(t + 1) * m],
                            &close_values[(t - 1) * m..t * m],
                            &close_values[t * m..(t + 1) * m],
                            &declaration,
                            day_cap,
                        )?;
                        staged.push(morning);
                        Ok(targets)
                    };
                    work().map_err(|e| {
                        alfars_executor::ExecError::Internal(format!("Opt decision {t}: {e:?}"))
                    })
                },
            )
            .map_err(|e| invalid(format!("controlled Opt chunk: {e:?}")))?;
        if chunk.first_original_row != start
            || session.last_completed_row() != Some(end - 1)
            || staged.len() != end - start - 1
        {
            return Err(invalid("Opt chunk chronology differs"));
        }
        let event = chunk
            .share_exchange
            .as_ref()
            .ok_or_else(|| invalid("Opt event trace missing"))?;
        let mut diagnostics = Vec::with_capacity(staged.len());
        for (offset, mut morning) in staged.into_iter().enumerate() {
            let local = offset + 1;
            let t = start + local;
            let quantities = &chunk.trace.positions[local * m..(local + 1) * m];
            let mut economic = vec![0.0; m];
            let mut locked = vec![0.0; m];
            for lock in event
                .released_locks
                .iter()
                .filter(|lock| lock.row == t && !lock.before_trading)
            {
                locked[lock.successor] += lock.adjusted_quantity;
                economic[lock.successor] += lock.carrying_value;
            }
            for i in 0..m {
                let free = quantities[i] - locked[i];
                if free != 0.0 {
                    let price = close_values[t * m + i];
                    if !price.is_finite() || price <= 0.0 {
                        return Err(invalid(format!(
                            "missing held closing price {:?}/{}",
                            dates[t], symbols[i]
                        )));
                    }
                    economic[i] += free * price;
                }
                economic[i] += event.pending_values[local * m + i];
            }
            let total: f64 = economic.iter().sum();
            let expected = closing_value + chunk.trace.buy_notional[local]
                - chunk.trace.sell_notional[local]
                + chunk.trace.gross_pnl[local];
            if !total.is_finite()
                || (total - expected).abs() > 1e-10 * (1.0 + total.abs().max(expected.abs()))
            {
                return Err(invalid(format!(
                    "Opt economic value conservation differs on {:?}",
                    dates[t]
                )));
            }
            closing_value = total;
            let held = ids_with_value(instruments, &economic);
            let projection = history
                .projection(offset, &held, callback_cap)
                .map_err(|e| invalid(e.to_string()))?;
            let styles = projected_daily_styles(
                &projection,
                &declaration,
                grant(
                    callback_cap,
                    projection.estimated_allocation_bytes(),
                    "closing Opt projection",
                )?,
            )
            .map_err(|e| invalid(e.to_string()))?;
            if styles
                .normalization_basis_fingerprint()
                .map_err(|e| invalid(e.to_string()))?
                != morning.basis
                || projection.benchmark_universe().benchmark().fingerprint() != morning.benchmark
            {
                return Err(invalid(
                    "closing projection changed the common normalization or benchmark",
                ));
            }
            morning.diagnostic["realized"] =
                realized(&projection, &styles, instruments, &economic, total)?;
            diagnostics.push(morning.diagnostic);
            out.net_pnl.push(chunk.output.pnl[local]);
            out.gross_pnl.push(chunk.trace.gross_pnl[local]);
            out.commission.push(
                chunk.trace.buy_notional[local] * cost.buy_fee
                    + chunk.trace.sell_notional[local] * cost.sell_fee,
            );
            out.slippage.push(
                chunk.trace.buy_notional[local] * cost.buy_slippage
                    + chunk.trace.sell_notional[local] * cost.sell_slippage,
            );
            out.turnover.push(chunk.output.turnover[local]);
            opening.push(chunk.trace.opening_value[local]);
            out.nav
                .push(out.nav[t - 1] * (1.0 + chunk.output.ret[local]));
            let gross = if opening[t] < alfars_executor::legacy::serial_matrix::DEFAULT_EPSILON {
                0.0
            } else {
                out.gross_pnl[t] / opening[t]
            };
            out.gross_nav.push(out.gross_nav[t - 1] * (1.0 + gross));
            out.benchmark_nav
                .push(benchmark.close[t] / benchmark.close[0]);
            out.excess.push(out.nav[t] - out.benchmark_nav[t]);
            pure_daily.push(morning.pure);
            pure_cumulative.push(std::array::from_fn(|k| {
                pure_cumulative[t - 1][k]
                    .zip(morning.pure[k])
                    .map(|(a, b)| a + b)
            }));
            if split == Some(t + 1) {
                carry = serde_json::json!({"date":dates[t].days(),"next_decision":dates[t+1].days(),
                    "chunk":references.len(),"chunk_row":local,"economic_value":total,
                    "positions":quantities.iter().enumerate().filter(|(_,q)| **q != 0.0).map(|(i,q)|serde_json::json!({"asset_key":axis[i],"symbol":symbols[i],"quantity":q})).collect::<Vec<_>>(),
                    "qualification":"actual closing carry in the same controlled session; report only"});
            }
        }
        drop(history);
        let locks: Vec<_> = event.released_locks.iter().map(|l|serde_json::json!({"event":l.event,"row":l.row,"successor":l.successor,
            "adjusted_quantity":l.adjusted_quantity,"share_scale":l.share_scale,"carrying_value":l.carrying_value,
            "mark_kind":l.mark_kind,"source_row":l.source_row,"before_trading":l.before_trading})).collect();
        let report = serde_json::json!({"schema":SCHEMA,"source":key.as_str(),"first_original_row":start,
            "dates":dates[start..end].iter().map(|d|d.days()).collect::<Vec<_>>(),"asset_keys":axis,"symbols":symbols,
            "includes_initial_anchor":chunk.includes_initial_anchor,"trace":chunk.trace,"diagnostics":diagnostics,
            "net_pnl":chunk.output.pnl,"returns":chunk.output.ret,"turnover":chunk.output.turnover,
            "share_exchange":{"source":event.source_fingerprint,"position_adjustment":event.position_adjustment,
                "pending_values":event.pending_values,"pending_marks":event.pending_marks,"resolutions":event.resolutions,"released_locks":locks},
            "price_owner":price_owner,"execution_prices":execution_prices,"suspension_source":suspension_source,"execution_state_source":execution_state_source,"declaration":declaration,
            "selection":selection,"score_origin":score_origin,"model_refits":research.refit_count});
        let report_cap = chunk_reserve;
        #[cfg(test)]
        let report_cap = if probe == 3 && start > 0 {
            1
        } else {
            report_cap
        };
        let artifact = publish(
            store,
            &key,
            &context_write,
            &report,
            report_cap,
            "controlled-opt-report",
        )?;
        references.push(serde_json::json!({"artifact_id":artifact.id().as_str(),"first_original_row":start,"last_original_row":end-1}));
        artifacts.push(artifact);
        if [
            &out.nav,
            &out.gross_nav,
            &out.benchmark_nav,
            &out.excess,
            &out.net_pnl,
            &out.gross_pnl,
            &out.commission,
            &out.slippage,
            &out.turnover,
            &opening,
        ]
        .iter()
        .any(|series| series.len() != end || series.iter().any(|v| !v.is_finite()))
            || pure_daily.len() != end
            || pure_cumulative.len() != end
            || pure_daily
                .iter()
                .chain(&pure_cumulative)
                .flatten()
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err(invalid(
                "incomplete or nonfinite controlled Opt scalar prefix",
            ));
        }
        let state = serde_json::json!({"schema":SCHEMA,"status":if end==n {"complete"}else{"running"},"completed_sessions":end-1,
            "requested_sessions":n-1,"execution_prices":execution_prices,"dates":dates[..end].iter().map(|d|d.days()).collect::<Vec<_>>(),"diagnostic_artifacts":references,"score_origin":score_origin,
            "net_pnl":out.net_pnl,"gross_pnl":out.gross_pnl,"commission":out.commission,"slippage":out.slippage,"turnover":out.turnover,
            "nav":out.nav,"gross_nav":out.gross_nav,"benchmark_nav":out.benchmark_nav,"excess":out.excess,"opening_value":opening,
            "pure_style_daily_pnl":pure_daily,"pure_style_cumulative_pnl":pure_cumulative,"carry_at_split":carry});
        let state_artifact = publish(
            store,
            &key,
            &context_write,
            &state,
            scalar_reserve,
            "controlled-opt-progress",
        )?;
        let expected_head = head
            .as_ref()
            .map(|value| value.deterministic_fingerprint.as_str());
        #[cfg(test)]
        let expected_head = if probe == 4 && start > 0 {
            None
        } else {
            expected_head
        };
        let caller_artifacts = grant(
            artifact_roster_retained(&artifacts)?,
            roster_inline,
            "Opt save artifact roster",
        )?;
        let state_bytes = state_artifact
            .retained_allocation_bytes()
            .map_err(AlfarsLab::research_persistence_error)?;
        let save_grant = grant(
            operation_budget,
            add(
                caller_artifacts,
                add(state_bytes, checkpoint_retained(&head)?)?,
            )?,
            "Opt save caller-held owners",
        )?;
        let committed = store
            .save_execution_checkpoint(&key, expected_head, &state_artifact, &artifacts, save_grant)
            .map_err(AlfarsLab::research_persistence_error)?;
        // Save may retain new collision targets in existing prepared bindings.
        // Settle those alongside the returned checkpoint before reuse/reopen.
        let settled_artifacts = grant(
            artifact_roster_retained(&artifacts)?,
            roster_inline,
            "Opt committed artifact roster",
        )?;
        let settled_state = state_artifact
            .retained_allocation_bytes()
            .map_err(AlfarsLab::research_persistence_error)?;
        let committed_bytes = committed
            .retained_allocation_bytes()
            .map_err(AlfarsLab::research_persistence_error)?;
        let committed_owners = add(
            settled_artifacts,
            add(
                settled_state,
                add(checkpoint_retained(&head)?, committed_bytes)?,
            )?,
        )?;
        grant(
            operation_budget,
            committed_owners,
            "Opt committed checkpoint owner",
        )?;
        #[cfg(test)]
        if start == 0 {
            super::super::controlled_full_period_tests::check_execution_demand_checkpoint(
                store,
                &committed,
                &execution_prices,
                prices,
                grant(
                    operation_budget,
                    committed_owners,
                    "Opt checkpoint probe owners",
                )?,
                research
                    .benchmark_summary
                    .and_then(|v| v["method"].as_str())
                    .unwrap_or("lightgbm"),
            );
        }
        // Replacement drops the old whole checkpoint here, after all save and
        // reopen work. The single run-wide lease remains alive through return.
        head = Some(committed);
        #[cfg(test)]
        if probe >= 2 && start == 0 {
            let directory =
                std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FULL_OPT_DIR").unwrap());
            serde_json::to_writer(std::fs::File::create(directory.join(format!("fault-{probe}-prefix.json"))).unwrap(),
                &serde_json::json!({"key":key.as_str(),"fingerprint":head.as_ref().map(|value| &value.deterministic_fingerprint),"completed_sessions":end-1})).unwrap();
        }
        eprintln!(
            "OPT_FULL_PERIOD_COMMITTED {}/{} checkpoint={}",
            end - 1,
            n - 1,
            key.as_str()
        );
        start = end - 1;
    }
    if out.nav.len() != n
        || out
            .nav
            .iter()
            .chain(&out.gross_nav)
            .chain(&out.excess)
            .any(|v| !v.is_finite())
    {
        return Err(invalid("incomplete or nonfinite controlled Opt result"));
    }
    let period = |kind: &str, start: usize, end: usize| {
        serde_json::json!({"kind":kind,"start":dates[start].days(),"end":dates[end-1].days(),
        "anchor":dates[start-1].days(),"observations":end-start,"return_convention":"compound controlled T2",
        "net_return":out.nav[end-1]/out.nav[start-1]-1.0,"gross_return":out.gross_nav[end-1]/out.gross_nav[start-1]-1.0,
        "benchmark_return":out.benchmark_nav[end-1]/out.benchmark_nav[start-1]-1.0,
        "cumulative_excess":out.nav[end-1]/out.nav[start-1]-out.benchmark_nav[end-1]/out.benchmark_nav[start-1],
        "commission":out.commission[start..end].iter().sum::<f64>(),"slippage":out.slippage[start..end].iter().sum::<f64>(),
        "mean_executed_turnover":out.turnover[start..end].iter().sum::<f64>()/(end-start) as f64})
    };
    let boundary = split.unwrap_or_else(|| {
        if dates[n - 1]
            < alfars_core::time::TradingDate::from(research.origin.inference_window.start())
        {
            n
        } else {
            1
        }
    });
    let mut periods = Vec::new();
    if boundary > 1 {
        periods.push(period("fitted_in_sample", 1, boundary));
    }
    if boundary < n {
        periods.push(period("walk_forward_out_of_sample", boundary.max(1), n));
    }
    let mut peak = 1.0_f64;
    let mut drawdown = 0.0_f64;
    for value in &out.nav {
        peak = peak.max(*value);
        drawdown = drawdown.min(value / peak - 1.0);
    }
    let control = controls();
    out.summary = serde_json::json!({"termination_policy":crate::research_termination::tag(research.origin.termination_notices.as_deref()),"report_schema":SCHEMA,"checkpoint":key.as_str(),"checkpoint_fingerprint":head.as_ref().map(|value| &value.deterministic_fingerprint),
        "diagnostic_artifacts":references,"scope":"retrospective long-only controlled T2 research; not a funded account",
        "selection":selection,"selection_origin":research.origin.selection.origin_name(),"selected_factors":research.origin.selection.count(),
        "booksize":1.0,"return_convention":"compound daily T2 returns; costs excluded from sizing capital","cost":cost,
        "position_conversion":"same-date five-quantile top +1 / bottom -1 equal sleeves; no additional lag",
        "evaluation_periods":periods,"carry_at_split":carry,"normalization_universe":"dated eligible E from the frozen source universe declaration",
        "industry_revision":"dated source revisions in committed chunks; full CSI300 industry benchmark",
        "style_declaration":declaration,"benchmark_convention":"full CSI300 close index; unchanged full benchmark exposures",
        "controls":{"max_position":control.max_position,"one_way_turnover_limit":control.one_way_turnover_limit,
            "industry_active_bound":control.industry_active_bound,"style_active_bound":control.style_active_bound,
            "risk_aversion":control.risk_aversion,"position_tracking_penalty":control.position_tracking_penalty,
            "turnover_penalty":control.turnover_penalty},
        "benchmark":benchmark,"strategy_total_return":out.nav[n-1]-1.0,"benchmark_total_return":out.benchmark_nav[n-1]-1.0,
        "cumulative_excess":out.excess[n-1],"max_drawdown":drawdown,"opening_value":opening,"asset_keys":axis,"symbols":symbols,
        "pure_style_daily_pnl":pure_daily,"pure_style_cumulative_pnl":pure_cumulative,
        "pure_style_names":["size","nonlinear_size","beta","momentum","residual_volatility","liquidity","book_to_price"],
        "pure_style_convention":"frictionless unit-exposure close-to-close additive PnL; unavailable propagates; not executable NAV",
        "model_refits":research.refit_count,"factor_benchmark":research.benchmark_summary,"score_origin":score_origin,
        "suspension_source":suspension_source,
        "execution_state_source":execution_state_source,"suspension_selection_benchmark":"open; no extra lag"});
    out.summary["execution_prices"] = serde_json::json!(execution_prices);
    out.summary["price_owner"] = serde_json::json!(price_owner);
    out.summary["execution_price_allocation"] = serde_json::json!(price_allocation);
    out.summary["execution_price_metadata_reserve"] = serde_json::json!(price_metadata_reserve);
    out.summary["execution_evidence_bytes"] = serde_json::json!(encoded_len);
    out.summary["warehouse_max_artifact_bytes"] =
        serde_json::json!(store.config().max_artifact_bytes);
    Ok(out)
}
