//! CR-176: memory-admitted legacy feature evaluation helpers over Stratum-0 `ResearchPool`.
use std::collections::BTreeMap;

use super::library::{calculate_library_feature_bound, resource};
use crate::error::LabError;
use crate::legacy::factor_warehouse::FactorCandidateSpec;
use crate::legacy::task_graph::records::{FactorValueRecord, stage_cache};
use crate::legacy::task_graph::scheduler;
use crate::parallel::ResearchPool;
use alfars_core::time::DateRange;
use alfars_data::legacy::research::factor_inputs::DailyFactorInputs;
use alfars_expr::legacy::factor_warehouse::FactorRelease;
use alfars_expr::legacy::registry::FactorReservation;
use alfars_expr::{OperatorRegistry, parse_checked_program};

pub(crate) struct FeatureJob<'a> {
    pub candidate: &'a FactorCandidateSpec,
    pub reservation: &'a FactorReservation,
    pub release: &'a FactorRelease,
}

fn feature_costs(
    jobs: &[FeatureJob<'_>],
    inputs: &DailyFactorInputs,
    operators: &OperatorRegistry,
    symbols: &BTreeMap<u64, String>,
    window: DateRange,
) -> Vec<Result<u64, LabError>> {
    jobs.iter()
        .map(|job| {
            let base = parse_checked_program(&job.candidate.expression, operators)
                .map_err(|e| resource(format!("checked feature: {e:?}")))?;
            let expression =
                scheduler::factor_direction_expression(base, job.candidate.direction, operators)?;
            let (_, cold) = super::library::partitioned_feature_allocation(
                job.candidate,
                &expression,
                operators,
                inputs.dates().len(),
                inputs.instruments().len(),
                0,
                u64::MAX,
                inputs.security_code_history(),
            )?;
            let cache = super::library::factor_cache_unit(job, inputs, symbols, window)?;
            let Some(path) = cache.as_ref().and_then(|unit| unit.completed()) else {
                return Ok(cold);
            };
            let (dates, instruments) = inputs
                .research_cache_axes(symbols, window)
                .map_err(|e| resource(format!("cache axes: {e}")))?;
            let cells = dates
                .len()
                .checked_mul(instruments.len())
                .ok_or_else(|| resource("cache axes overflow"))?;
            let restore = stage_cache::stage_cache_allocation(path, Some(cells))
                .map_err(|e| resource(format!("cache restore admission: {e}")))?;
            // A completed unit is decoded, never recomputed: read_stage_cache
            // restores it and check_payload fails closed when the payload or its
            // binding changed (strat_library_research.rs:303-327). The cold
            // evaluation bound therefore cannot be consumed by this job, and
            // reserving it collapses the pool width: measured 2 of 8 workers at
            // top-4000 geometry, ~9% of a 16-core host while ~2.5 GiB resident.
            Ok(restore)
        })
        .collect()
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy streamed feature evaluation threads pool, data env, cache, and budget bounds"
)]
pub(crate) fn feature_stream(
    pool: &ResearchPool,
    jobs: &[FeatureJob<'_>],
    env: &alfars_data::AssembledDataEnv,
    inputs: &DailyFactorInputs,
    operators: &OperatorRegistry,
    window: DateRange,
    retained: u64,
    consume: impl FnMut(usize, FactorValueRecord) -> Result<(), LabError>,
) -> Result<(), LabError> {
    let costs = feature_costs(jobs, inputs, operators, &env.symbol_ids, window);
    let registry = &env.registry;
    let symbols = &env.symbol_ids;
    let pool_overhead = pool.overhead();
    pool.stream(
        &costs,
        |i, cap| {
            let job = &jobs[i];
            calculate_library_feature_bound(
                job.candidate,
                job.reservation,
                job.release,
                registry,
                symbols,
                inputs,
                operators,
                window,
                retained + pool_overhead,
                cap,
            )
        },
        consume,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy batched feature evaluation threads pool, data env, cache, and budget bounds"
)]
pub(crate) fn feature_batch(
    pool: &ResearchPool,
    jobs: &[FeatureJob<'_>],
    first: usize,
    env: &alfars_data::AssembledDataEnv,
    inputs: &DailyFactorInputs,
    operators: &OperatorRegistry,
    window: DateRange,
    retained: u64,
) -> Result<Vec<Result<FactorValueRecord, LabError>>, LabError> {
    // Labels must be acquired by the mutable coordinator after the first
    // feature alone. No other result owner may be resident at that boundary.
    let count = if first == 0 { 1 } else { pool.workers() }.min(jobs.len() - first);
    let jobs = &jobs[first..first + count];
    let costs = feature_costs(jobs, inputs, operators, &env.symbol_ids, window)
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let width = pool.width(&costs)?;
    tracing::debug!(
        "FEATURE_BATCH first={} width={width} workers={}",
        first + 1,
        pool.workers()
    );
    let registry = &env.registry;
    let symbols = &env.symbol_ids;
    let pool_overhead = pool.overhead();
    pool.map(&costs, |i, cap| {
        let job = &jobs[i];
        calculate_library_feature_bound(
            job.candidate,
            job.reservation,
            job.release,
            registry,
            symbols,
            inputs,
            operators,
            window,
            retained + pool_overhead,
            cap,
        )
    })
}
