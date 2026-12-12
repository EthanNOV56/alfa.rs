//! CR-141: streamed, past-only combinations of an explicit genuine catalog roster.
use std::collections::BTreeMap;
use std::sync::Arc;

use super::super::research_termination_source;
use super::library::{BenchmarkAllocation, library_labels};
use super::parallel::{FeatureJob, feature_batch, feature_stream};
use super::{
    AlfarsLab, FittedScores, LabError, LibraryExecutionOrigin, ResearchSelection,
    StratFactorBenchmark, StratFactorBenchmarks, StratPreview, check_label_version_lineage,
    invalid, prepare_catalog_benchmark_roster, resource,
};
use crate::legacy::task_graph::lab_methods::{LegacyLabTaskGraphExt, LegacyTaskGraphState};
use crate::legacy::task_graph::records::{FactorValueRecord, StableCalendarLineage};
use crate::legacy::task_graph::scheduler;
use crate::parallel::{ResearchPool, Workers};
use alfars_contracts::alpha::signal::SignalValues;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::DateRange;
use alfars_data::legacy::research::LegacyResearchEnvExt;
use alfars_expr::OperatorRegistry;
use alfars_expr::kernels::cs::{CsStandardizeMode, standardize_row_in_place};

fn filled<T: Clone>(n: usize, value: T) -> Result<Vec<T>, LabError> {
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(resource)?;
    out.resize(n, value);
    Ok(out)
}

// Centered two-pass statistics retain the original finite mask. In particular,
// a constant cross-section never turns its unavailable observations into zero.
fn zscores(values: &[Option<f64>], output: &mut [f64]) -> Result<(), LabError> {
    let mut count = 0usize;
    for (value, slot) in values.iter().zip(output.iter_mut()) {
        if let Some(v) = value.filter(|v| v.is_finite()) {
            *slot = v;
            count += 1;
        } else {
            *slot = f64::NAN;
        }
    }
    if count < 2 {
        output.fill(f64::NAN);
        return Ok(());
    }
    standardize_row_in_place(
        output,
        CsStandardizeMode::ZScore {
            relative_floor: None,
            singleton_zero: false,
        },
        None,
    );
    for (value, &result) in values.iter().zip(output.iter()) {
        if value.is_some_and(|v| v.is_finite()) && !result.is_finite() {
            return Err(invalid("benchmark z-score moments exceed finite range"));
        }
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "legacy W2 benchmark research preserves exact roster, window, and cadence parameters"
)]
pub(in crate::legacy::strat_legacy) fn research_factor_benchmarks_impl(
    lab: &mut AlfarsLab,
    plan_id: &str,
    definition_ids: &[String],
    fit_window: DateRange,
    inference_window: DateRange,
    cadence_days: usize,
    max_task_allocation_bytes: usize,
) -> Result<StratFactorBenchmarks, LabError> {
    lab.research_factor_benchmarks_with_projection_inner(
        plan_id,
        definition_ids,
        fit_window,
        inference_window,
        cadence_days,
        max_task_allocation_bytes,
        super::ResearchProjection::Public,
    )
}

#[cfg(test)]
#[allow(
    clippy::too_many_arguments,
    reason = "legacy W2 benchmark projection helper preserves exact roster, window, and cadence parameters"
)]
pub(in crate::legacy::strat_legacy::lgbm_research) fn research_factor_benchmarks_with_projection(
    lab: &mut AlfarsLab,
    plan_id: &str,
    definition_ids: &[String],
    fit_window: DateRange,
    inference_window: DateRange,
    cadence_days: usize,
    max_task_allocation_bytes: usize,
    projection: super::ResearchProjection,
) -> Result<StratFactorBenchmarks, LabError> {
    lab.research_factor_benchmarks_with_projection_inner(
        plan_id,
        definition_ids,
        fit_window,
        inference_window,
        cadence_days,
        max_task_allocation_bytes,
        projection,
    )
}

trait LgbmBenchmarksInternalExt {
    #[allow(
        clippy::too_many_arguments,
        reason = "legacy W2 benchmark projection helper preserves exact roster, window, and cadence parameters"
    )]
    fn research_factor_benchmarks_with_projection_inner(
        &mut self,
        plan_id: &str,
        definition_ids: &[String],
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        max_task_allocation_bytes: usize,
        projection: super::ResearchProjection,
    ) -> Result<StratFactorBenchmarks, LabError>;
}

impl LgbmBenchmarksInternalExt for AlfarsLab {
    fn research_factor_benchmarks_with_projection_inner(
        &mut self,
        plan_id: &str,
        definition_ids: &[String],
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        max_task_allocation_bytes: usize,
        projection: super::ResearchProjection,
    ) -> Result<StratFactorBenchmarks, LabError> {
        let termination_notices = research_termination_source(self, max_task_allocation_bytes)?;
        let termination_bytes = termination_notices
            .as_ref()
            .map_or(0, |s| s.estimated_allocation_bytes());
        let max_task_allocation_bytes = max_task_allocation_bytes
            .checked_sub(termination_bytes)
            .ok_or_else(|| resource("termination source exceeds research grant"))?;
        let workers = Workers::from_env()?;
        if max_task_allocation_bytes < 64 * 1024 * 1024 {
            return Err(resource("benchmark Data coverage requires at least 64 MiB"));
        }
        if cadence_days == 0 {
            return Err(invalid("benchmark cadence must be positive"));
        }
        let selection = prepare_catalog_benchmark_roster(self, plan_id, definition_ids)?;
        let ResearchSelection::CatalogRoster(roster) = &selection else {
            return Err(invalid("benchmark requires its native catalog roster"));
        };
        let frozen = selection.inputs();
        if fit_window.end() < frozen.selection_window().end()
            || inference_window.start() <= frozen.selection_window().end()
        {
            return Err(invalid("benchmark roster window must end before inference"));
        }
        let features = selection.count();
        let calculation_window = DateRange::new(
            frozen
                .candidate(roster.selected_indices[0])
                .calculation_window
                .start(),
            inference_window.end(),
        )
        .ok_or_else(|| invalid("benchmark calculation window is empty"))?;
        let mut required = BTreeMap::from([
            ("close".to_owned(), "CNY".to_owned()),
            ("prev_close".to_owned(), "CNY".to_owned()),
        ]);
        let mut maximum_warmup = 0_u64;
        let mut declarations = Vec::with_capacity(features);
        for &index in &roster.selected_indices {
            let selected = frozen.candidate(index);
            let definition = self.factor_definition(selected.definition_id)?;
            maximum_warmup = maximum_warmup.max(definition.warmup.minimum_observations);
            for field in &definition.required_fields {
                let name = field
                    .name
                    .strip_prefix("1d:")
                    .ok_or_else(|| invalid("benchmark field is not daily"))?;
                if required
                    .insert(name.into(), field.unit.clone())
                    .is_some_and(|unit| unit != field.unit)
                {
                    return Err(invalid("benchmark field units disagree"));
                }
            }
            let candidate = frozen.specifications()[index].clone();
            let reservation = self.reserve_factor_candidate(&candidate)?;
            if &reservation.release_id != selected.release_id {
                return Err(invalid("benchmark frozen release changed"));
            }
            declarations.push((candidate, reservation));
        }
        let context = self
            .research_ctx()
            .ok_or_else(|| invalid("research cutoff is required"))?;
        let (as_of, visibility) = scheduler::research_panel_query(context)?;
        let (data_env, slots) = self.data_env_mut_and_legacy_slots();
        let env = data_env.ok_or_else(|| invalid("configured Data is required"))?;
        if env.has_onboarding_inputs() {
            return Err(invalid("another bounded preparation is active"));
        }
        eprintln!("Factor benchmarks: preparing genuine Data for {features} features");
        let coverage_retained = alfars_core::codec::canonical_json::canonical_json_exact_len(&(
            &selection.summary_json()?,
            frozen,
            &required,
        ))
        .map_err(resource)?
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(64 * 1024 * 1024))
        .ok_or_else(|| resource("benchmark coverage metadata overflow"))?;
        let coverage_grant = max_task_allocation_bytes
            .checked_sub(coverage_retained)
            .ok_or_else(|| resource("benchmark coverage metadata exceeds cap"))?;
        eprintln!(
            "BENCHMARK_BUDGET phase=score_coverage cap={max_task_allocation_bytes} retained={coverage_retained} grant={coverage_grant}"
        );
        let coverage = env
            .env
            .daily_factor_coverage_as_of(
                &frozen.coverage().universe,
                &required,
                calculation_window,
                coverage_grant as u64,
                as_of,
            )
            .map_err(|e| scheduler::data_resource_error("benchmark coverage", e))?;
        if coverage.listing_source != frozen.coverage().listing_source
            || coverage.security_code_history != frozen.coverage().security_code_history
        {
            return Err(invalid(
                "listing or code-history evidence differs from the selected research source",
            ));
        }
        for (key, version) in &coverage.observation_versions {
            if frozen
                .coverage()
                .observation_versions
                .get(key)
                .is_some_and(|prior| prior != version)
            {
                return Err(invalid(format!(
                    "benchmark historical source changed: {key}"
                )));
            }
        }
        let date_count = coverage.days.len();
        let assets = coverage.symbols.len();
        let cells = date_count
            .checked_mul(assets)
            .ok_or_else(|| resource("benchmark shape overflow"))?;
        let row_of = |day| {
            coverage
                .days
                .iter()
                .position(|entry| entry.date == day)
                .ok_or_else(|| invalid("benchmark endpoint is not an observed trading date"))
        };
        let fit_start = row_of(fit_window.start())?;
        let fit_end = row_of(fit_window.end())?;
        let inference_start = row_of(inference_window.start())?;
        let inference_end = row_of(inference_window.end())?;
        if fit_start > fit_end
            || fit_end + 1 != inference_start
            || inference_end + 1 != date_count
            || (fit_start as u64) < maximum_warmup
        {
            return Err(invalid("benchmark warm-up or adjacent windows are invalid"));
        }
        let starts = (inference_start..date_count)
            .step_by(cadence_days)
            .collect::<Vec<_>>();
        let windows_count = starts.len();
        let metadata = alfars_core::codec::canonical_json::canonical_json_exact_len(&(
            &selection.summary_json()?,
            frozen,
            &coverage,
            &required,
        ))
        .map_err(resource)?;
        let acquisition_retained = metadata
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_add(64 * 1024 * 1024))
            .ok_or_else(|| resource("benchmark acquisition metadata overflow"))?;
        let allocation = projection.pair(BenchmarkAllocation::new(
            &coverage,
            inference_start - fit_start,
            windows_count,
            features,
            acquisition_retained,
        )?);
        allocation.admit(max_task_allocation_bytes)?;
        workers.admit(allocation.labels as u64, max_task_allocation_bytes as u64)?;
        let estimate = allocation.preparation_retained;
        let data_budget = max_task_allocation_bytes
            .checked_sub(acquisition_retained)
            .filter(|remaining| *remaining >= 64 * 1024 * 1024)
            .ok_or_else(|| {
                resource(format!(
                    "benchmark acquisition metadata {acquisition_retained} exceeds cap"
                ))
            })?;
        eprintln!(
            "BENCHMARK_BUDGET phase=score_acquisition cap={max_task_allocation_bytes} retained={acquisition_retained} grant={data_budget}"
        );
        let feature_peak = super::library::preflight_library_features(
            declarations.iter().map(|(candidate, _)| candidate),
            &coverage,
            required.len(),
            estimate as u64,
            workers,
            max_task_allocation_bytes as u64,
        )?;
        let inputs = Arc::new(
            env.env
                .materialize_research_execution_inputs_with_histories(
                    &coverage,
                    &required,
                    calculation_window,
                    as_of,
                    &visibility,
                    data_budget as u64,
                    &std::collections::BTreeSet::new(),
                    &[frozen.coverage()],
                )
                .map_err(|e| scheduler::data_resource_error("benchmark Data", e))?,
        );
        if inputs.dates().len() != date_count || inputs.instruments().len() != assets {
            return Err(invalid("benchmark materialized axes differ from coverage"));
        }
        let verification_grant = (data_budget as u64)
            .checked_sub(inputs.retained_allocation_bytes)
            .ok_or_else(|| resource("benchmark Data exceeded its retained allowance"))?;
        eprintln!(
            "BENCHMARK_BUDGET phase=score_history cap={max_task_allocation_bytes} retained={acquisition_retained} inputs={} grant={verification_grant}",
            inputs.retained_allocation_bytes
        );
        inputs
            .verify_admitted_history(&env.env, frozen.coverage(), verification_grant)
            .map_err(|e| scheduler::data_resource_error("benchmark history", e))?;
        let retained_data_bytes =
            usize::try_from(inputs.retained_allocation_bytes).map_err(resource)?;
        let computation_peak = estimate
            .checked_add(retained_data_bytes)
            .ok_or_else(|| resource("benchmark computation peak overflow"))?;
        let remaining = max_task_allocation_bytes
            .checked_sub(computation_peak)
            .ok_or_else(|| resource("benchmark computation owners exceed cap"))?
            as u64;
        eprintln!(
            "BENCHMARK_BUDGET phase=score_compute cap={max_task_allocation_bytes} work={estimate} inputs={retained_data_bytes} grant={remaining}"
        );
        let dates = inputs.dates().to_vec();
        let instruments = inputs.instruments().to_vec();
        let mut equal_sum = filled(cells, 0.0)?;
        let mut equal_count = filled(cells, 0usize)?;
        let mut weighted_sum = filled(cells, 0.0)?;
        let mut weight_sum = filled(cells, 0.0)?;
        let mut hard = filled(cells, None)?;
        let mut zero = filled(cells, false)?;
        let mut means = filled(windows_count, filled(features, None)?)?;
        let mut ic_dates = filled(windows_count, filled(features, 0usize)?)?;
        let mut raw_weights = filled(windows_count, filled(features, 0.0)?)?;
        let mut factor_fingerprints = Vec::with_capacity(features);
        let mut input_version_fingerprints = Vec::with_capacity(features);
        let operators = OperatorRegistry::platform();
        let mut scores = filled(assets, f64::NAN)?;
        let pool = ResearchPool::new(
            workers,
            computation_peak as u64,
            max_task_allocation_bytes as u64,
        )?;
        let remaining = remaining
            .checked_sub(pool.overhead())
            .ok_or_else(|| resource("benchmark labels exceed cap"))?;
        let registry = slots.get::<LegacyTaskGraphState>().map(|s| &s.registry);
        let jobs = declarations
            .iter()
            .map(|(candidate, reservation)| {
                let release = registry
                    .and_then(|r| r.stable_input_for_local(&reservation.local_factor_id))
                    .ok_or_else(|| invalid("benchmark reservation lost stable binding"))?;
                Ok(FeatureJob {
                    candidate,
                    reservation,
                    release: &release.release,
                })
            })
            .collect::<Result<Vec<_>, LabError>>()?;
        let first = feature_batch(
            &pool,
            &jobs,
            0,
            &env.env,
            &inputs,
            &operators,
            calculation_window,
            estimate as u64,
        )?
        .pop()
        .ok_or_else(|| invalid("no feature for label acquisition"))??;
        if first.dates() != dates || first.instruments() != instruments {
            return Err(invalid("factor axes differ from prepared Data"));
        }
        let label = library_labels(env, &inputs, &first, calculation_window, remaining, context)?;
        let mut consume = |feature: usize, factor: FactorValueRecord| -> Result<(), LabError> {
            eprintln!("Factor benchmarks feature {}/{}", feature + 1, features);
            if factor.dates() != dates || factor.instruments() != instruments {
                return Err(invalid("benchmark factor axes differ from Data"));
            }

            let evidence = &label;
            check_label_version_lineage(
                &evidence.source_input_version,
                factor.stable_input_version(),
            )?;
            let (mut ic_sum, mut ic_count) = (0.0, 0usize);
            let mut block = 0usize;
            for t in fit_start..date_count {
                // Freeze from completed earlier sessions before inspecting the
                // current session's label. There is no pending forward label.
                if t >= inference_start && (t - inference_start) % cadence_days == 0 {
                    block = (t - inference_start) / cadence_days;
                    let mean = (ic_count > 0).then(|| ic_sum / ic_count as f64);
                    means[block][feature] = mean;
                    ic_dates[block][feature] = ic_count;
                    raw_weights[block][feature] = mean.unwrap_or(0.0_f64).max(0.0);
                }
                let range = t * assets..(t + 1) * assets;
                let values = &factor.values()[range.clone()];
                if t >= inference_start {
                    zscores(values, &mut scores)?;
                    let weight = raw_weights[block][feature];
                    for (i, score) in scores.iter().enumerate() {
                        let cell = t * assets + i;
                        match factor.panel().missing[cell] {
                            Some(MissingReason::NotTradable) => {
                                hard[cell] = Some(MissingReason::NotTradable)
                            }
                            Some(MissingReason::NotInUniverse)
                                if hard[cell] != Some(MissingReason::NotTradable) =>
                            {
                                hard[cell] = Some(MissingReason::NotInUniverse)
                            }
                            Some(MissingReason::Zero) => zero[cell] = true,
                            _ => {}
                        }
                        if score.is_finite() {
                            equal_sum[cell] += score;
                            equal_count[cell] += 1;
                            weighted_sum[cell] += weight * score;
                            weight_sum[cell] += weight;
                        }
                    }
                }
                if let Some(ic) =
                    alfars_diag::pearson_corr_opt(values, &evidence.panel.values[range])
                {
                    ic_sum += ic;
                    ic_count += 1;
                }
            }
            // The first weights are frozen from the complete initial fit.
            // Apply them only to a separately labelled fitted diagnostic.
            for t in fit_start..inference_start {
                let values = &factor.values()[t * assets..(t + 1) * assets];
                zscores(values, &mut scores)?;
                let weight = raw_weights[0][feature];
                for (i, score) in scores.iter().enumerate() {
                    let cell = t * assets + i;
                    match factor.panel().missing[cell] {
                        Some(MissingReason::NotTradable) => {
                            hard[cell] = Some(MissingReason::NotTradable)
                        }
                        Some(MissingReason::NotInUniverse)
                            if hard[cell] != Some(MissingReason::NotTradable) =>
                        {
                            hard[cell] = Some(MissingReason::NotInUniverse)
                        }
                        Some(MissingReason::Zero) => zero[cell] = true,
                        _ => {}
                    }
                    if score.is_finite() {
                        equal_sum[cell] += score;
                        equal_count[cell] += 1;
                        weighted_sum[cell] += weight * score;
                        weight_sum[cell] += weight;
                    }
                }
            }
            factor_fingerprints.push(factor.deterministic_fingerprint().to_owned());
            input_version_fingerprints.push(factor.stable_input_version().fingerprint.clone());
            Ok(())
        };
        consume(0, first)?;
        feature_stream(
            &pool,
            &jobs[1..],
            &env.env,
            &inputs,
            &operators,
            calculation_window,
            estimate as u64,
            |i, factor| consume(i + 1, factor),
        )?;
        let feature_allocation_peak = pool.peak_allocation() as usize;
        drop(pool);
        drop(inputs);
        let label = Arc::new(label);
        let mut equal_values = filled(cells, f64::NAN)?;
        let mut ic_values = filled(cells, f64::NAN)?;
        let mut equal_missing = filled(cells, Some(MissingReason::Missing))?;
        let mut ic_missing = filled(cells, Some(MissingReason::Missing))?;
        let mut equal_windows = Vec::with_capacity(windows_count);
        let mut ic_windows = Vec::with_capacity(windows_count);
        for (block, &start) in starts.iter().enumerate() {
            let end = start.saturating_add(cadence_days).min(date_count);
            let sum = raw_weights[block].iter().sum::<f64>();
            let fallback = sum <= 1e-12;
            let equal_weights = vec![1.0 / features as f64; features];
            let weights = if fallback {
                equal_weights.clone()
            } else {
                raw_weights[block].iter().map(|v| v / sum).collect()
            };
            let mut window = serde_json::json!({
                "training_start":dates[fit_start].days(), "training_end":dates[start-1].days(),
                "inference_start":dates[start].days(), "inference_end":dates[end-1].days(),
                "mean_ic":means[block], "ic_dates":ic_dates[block],
                "raw_weights":raw_weights[block], "weights":weights, "uniform_fallback":fallback,
            });
            ic_windows.push(window.clone());
            window["weights"] = serde_json::json!(equal_weights);
            window["uniform_fallback"] = serde_json::json!(false);
            equal_windows.push(window);
            for cell in start * assets..end * assets {
                let available = equal_count[cell] > 0;
                let reason = hard[cell].clone().or_else(|| {
                    (!available).then(|| {
                        if zero[cell] {
                            MissingReason::Zero
                        } else {
                            MissingReason::Missing
                        }
                    })
                });
                equal_missing[cell] = reason.clone();
                ic_missing[cell] = reason;
                if equal_missing[cell].is_none() {
                    equal_values[cell] = equal_sum[cell] / equal_count[cell] as f64;
                    if fallback {
                        ic_values[cell] = equal_values[cell];
                    } else if weight_sum[cell] > 0.0 {
                        ic_values[cell] = weighted_sum[cell] / weight_sum[cell];
                    } else {
                        ic_missing[cell] = Some(MissingReason::Missing);
                    }
                }
            }
        }
        let roster_summary = selection.summary_json()?;
        let mut fitted_equal = FittedScores::new(
            &dates[fit_start..inference_start],
            assets,
            "equal_zscore",
            "experimental_unadmitted_catalog_benchmark",
        )?;
        let mut fitted_ic = FittedScores::new(
            &dates[fit_start..inference_start],
            assets,
            "positive_pearson_ic",
            "experimental_unadmitted_catalog_benchmark",
        )?;
        let fallback = raw_weights[0].iter().sum::<f64>() <= 1e-12;
        for (local, cell) in (fit_start * assets..inference_start * assets).enumerate() {
            let reason = hard[cell].clone().or_else(|| {
                (equal_count[cell] == 0).then(|| {
                    if zero[cell] {
                        MissingReason::Zero
                    } else {
                        MissingReason::Missing
                    }
                })
            });
            fitted_equal.missing[local] = reason.clone();
            fitted_ic.missing[local] = reason;
            if fitted_equal.missing[local].is_none() {
                fitted_equal.values[local] = equal_sum[cell] / equal_count[cell] as f64;
                if fallback {
                    fitted_ic.values[local] = fitted_equal.values[local];
                } else if weight_sum[cell] > 0.0 {
                    fitted_ic.values[local] = weighted_sum[cell] / weight_sum[cell];
                } else {
                    fitted_ic.missing[local] = Some(MissingReason::Missing);
                }
            }
        }
        let origin = Arc::new(LibraryExecutionOrigin {
            termination_notices,
            selection,
            coverage,
            required_fields: required,
            calculation_window,
            inference_window,
        });
        let make = |method: &str,
                    values,
                    missing,
                    windows,
                    fitted|
         -> Result<Arc<StratFactorBenchmark>, LabError> {
            let summary = serde_json::json!({
                "method":method, "roster":roster_summary, "fit_window":fit_window,
                "inference_window":inference_window, "cadence_days":cadence_days,
                "windows":windows, "factor_fingerprints":factor_fingerprints,
                "input_version_fingerprints":input_version_fingerprints,
                "label_caliber":"same_date_close_over_ex_right_prev_close",
                "price_basis":"stock adjusted close/VWAP; CSI 300 price index",
                "qualification":"retrospective research under revised Alpha190 numerical policy following 2021 domain inspection; not an untouched holdout",
            });
            Ok(Arc::new(StratFactorBenchmark {
                fitted,
                baseline: StratPreview {
                    method: method.to_owned(),
                    factor_fingerprints: factor_fingerprints.clone(),
                    input_version_fingerprints: input_version_fingerprints.clone(),
                    signal: SignalValues::new(dates.clone(), instruments.clone(), values, missing)
                        .map_err(|e| LabError::Strat(e.into()))?,
                    lag_sessions: 1,
                    estimated_allocation_bytes: estimate + termination_bytes,
                    market: label.source_input_version.market.clone(),
                    as_of_micros: label.source_input_version.as_of_micros,
                    calendar: StableCalendarLineage {
                        source: label.source_input_version.calendar.source_name.clone(),
                        market: label.source_input_version.calendar.market.clone(),
                        kind: label.source_input_version.calendar.calendar_kind.clone(),
                        version: label.source_input_version.calendar.version_code.clone(),
                        published_at_micros: label
                            .source_input_version
                            .calendar
                            .published_at_micros,
                        rule_schema: label.source_input_version.calendar.rule_schema.clone(),
                        content_fingerprint: label
                            .source_input_version
                            .calendar
                            .content_fingerprint
                            .clone(),
                    },
                },
                label: Arc::clone(&label),
                summary,
                origin: Arc::clone(&origin),
                estimated_allocation_bytes: allocation
                    .peak()
                    .max(feature_peak as usize)
                    .max(feature_allocation_peak),
                retained_allocation_bytes: 0,
            }))
        };
        let mut equal_weight = make(
            "equal_zscore",
            equal_values,
            equal_missing,
            equal_windows,
            fitted_equal,
        )?;
        let mut ic_weighted = make(
            "positive_pearson_ic",
            ic_values,
            ic_missing,
            ic_windows,
            fitted_ic,
        )?;
        let retained = projection.pair_retained(&equal_weight, &ic_weighted)?;
        if retained > max_task_allocation_bytes {
            return Err(resource("benchmark returned pair exceeds cap"));
        }
        Arc::get_mut(&mut equal_weight)
            .ok_or_else(|| invalid("benchmark result escaped during construction"))?
            .retained_allocation_bytes = retained;
        Arc::get_mut(&mut ic_weighted)
            .ok_or_else(|| invalid("benchmark result escaped during construction"))?
            .retained_allocation_bytes = retained;
        eprintln!(
            "BENCHMARK_BUDGET phase=score_return cap={max_task_allocation_bytes} retained_pair={retained} computation_peak={computation_peak}"
        );
        Ok(StratFactorBenchmarks {
            equal_weight,
            ic_weighted,
        })
    }
}
