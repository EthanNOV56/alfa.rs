//! CR-134: one continuous, bounded research replay of native library scores.
use std::collections::{BTreeMap, BTreeSet};

mod allocation;
mod controlled_opt;
use allocation::{ReplayAllocation, add, mul, panel_bytes, sum};

use super::super::termination_tag;
use super::{
    AlfarsLab, FittedScores, LabError, LibraryExecutionOrigin, StratFactorBenchmark,
    StratLgbmResearch, StratResearchWindow, invalid, resource, validate_research_selection,
};
use crate::legacy::factor_warehouse::warehouse_state;
use crate::legacy::task_graph::lab_methods::LegacyLabTaskGraphExt;
use crate::legacy::task_graph::scheduler;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, TradingDate};
use alfars_data::legacy::research::{
    LegacyResearchEnvExt, MarketTradableState, ParticipationState, StablePanelVersion,
    StateBenchmark, VersionedPanelInput,
};
use alfars_data::{AdjustmentAnchor, FieldName, PanelPriceBasis};
use alfars_executor::legacy::serial_matrix::{
    FixedBooksizeAdditive, NoExecutionReason, ShareExchangeKernelInputs, WeightRowState,
    serial_matrix_signed_factor_share_exchange,
};
use alfars_executor::{FactorCostProfile, TradableState};

// Score availability consumes each score row's preceding state; replay consumes
// its own preceding row. Price normalization can require a much earlier prefix,
// but that prefix is not a market-state dependency.
fn opt_state_dependency_start(
    dates: &[TradingDate],
    score_first: usize,
    first: usize,
    end: usize,
) -> Result<usize, LabError> {
    let score_previous = score_first
        .checked_sub(1)
        .ok_or_else(|| invalid("Opt score history requires a preceding state row"))?;
    let replay_previous = first
        .checked_sub(1)
        .ok_or_else(|| invalid("Opt replay requires a preceding state row"))?;
    if end > dates.len() || score_first >= end || first >= end {
        return Err(invalid(
            "Opt state dependency indices exceed the real date axis",
        ));
    }
    let start = score_previous.min(replay_previous);
    if dates[start..end].windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(invalid(
            "Opt state dependency date axis is not strictly ordered",
        ));
    }
    Ok(start)
}

// Production and the direct native allocation witness share this owner transfer.
// The temporary factory reservation is a ceiling, not measured resident memory.
#[derive(Debug, serde::Serialize)]
struct ExecutionPriceAllocation {
    caller_before_factory: usize,
    input_bytes: usize,
    factory_grant: usize,
    product_bytes: usize,
    lease_bytes: usize,
    with_inputs_and_product: usize,
    with_lease_and_product: usize,
    after_lease_drop: usize,
}

fn prepare_execution_prices(
    inputs: alfars_data::legacy::research::factor_inputs::DailyFactorInputs,
    env: &alfars_data::AssembledDataEnv,
    window: DateRange,
    instruments: &[InstrumentId],
    budget: &mut ReplayAllocation,
) -> Result<
    (
        alfars_data::legacy::research::factor_inputs::DataExecutionPrices,
        ExecutionPriceAllocation,
    ),
    LabError,
> {
    let caller_before_factory = budget.held();
    let input_bytes = usize::try_from(inputs.retained_allocation_bytes).map_err(resource)?;
    let parent_window = inputs
        .research_available_close_seed_window(window, instruments)
        .map_err(|e| scheduler::data_resource_error("execution demand parent window", e))?;
    let parent_first = inputs
        .dates()
        .iter()
        .position(|day| *day == TradingDate::from(parent_window.start()))
        .ok_or_else(|| invalid("execution demand seeded parent start absent"))?;
    let parent_end = inputs
        .dates()
        .iter()
        .position(|day| *day == TradingDate::from(parent_window.end()))
        .and_then(|row| row.checked_add(1))
        .ok_or_else(|| invalid("execution demand seeded parent end absent"))?;
    let factory_grant = budget.grant("execution demand factory, inputs still retained");
    budget.retain(factory_grant)?;
    let prices = inputs
        .research_execution_prices(env, window, instruments, factory_grant)
        .map_err(|e| scheduler::data_resource_error("execution demand", e))?;
    let product_bytes = prices
        .retained_allocation_bytes()
        .map_err(|e| scheduler::data_resource_error("execution demand owner", e))?;
    budget.release(
        factory_grant
            .checked_sub(product_bytes)
            .ok_or_else(|| resource("execution demand owner exceeds reserved factory grant"))?,
    )?;
    let with_inputs_and_product = budget.held();
    if prices.parent_version().dates != inputs.dates()[parent_first..parent_end]
        || prices.instruments() != instruments
        || prices.parent_version().security_code_history.as_ref() != inputs.security_code_history()
    {
        return Err(invalid(
            "execution demand parent axes or source context changed",
        ));
    }
    let lease = inputs.into_read_lease();
    let lease_bytes = lease.retained_allocation_bytes().map_err(resource)?;
    budget.release(
        input_bytes
            .checked_sub(lease_bytes)
            .ok_or_else(|| resource("surviving source lease exceeds input reservation"))?,
    )?;
    let with_lease_and_product = budget.held();
    // The factory completed its source reread under this same acquisition lease.
    let integrity_scratch = 64 * 1024;
    budget.retain(integrity_scratch)?;
    prices
        .validate_integrity()
        .map_err(|e| scheduler::data_resource_error("execution demand closing integrity", e))?;
    budget.release(integrity_scratch)?;
    drop(lease);
    budget.release(lease_bytes)?;
    let allocation = ExecutionPriceAllocation {
        caller_before_factory,
        input_bytes,
        factory_grant,
        product_bytes,
        lease_bytes,
        with_inputs_and_product,
        with_lease_and_product,
        after_lease_drop: budget.held(),
    };
    eprintln!("EXECUTION_DEMAND_ALLOCATION {allocation:?}");
    Ok((prices, allocation))
}

#[derive(Debug)]
pub struct StratResearchBacktest {
    dates: Vec<TradingDate>,
    net_pnl: Vec<f64>,
    gross_pnl: Vec<f64>,
    commission: Vec<f64>,
    slippage: Vec<f64>,
    turnover: Vec<f64>,
    nav: Vec<f64>,
    gross_nav: Vec<f64>,
    benchmark_nav: Vec<f64>,
    excess: Vec<f64>,
    summary: serde_json::Value,
}

impl StratResearchBacktest {
    pub fn dates(&self) -> &[TradingDate] {
        &self.dates
    }
    pub fn net_pnl(&self) -> &[f64] {
        &self.net_pnl
    }
    pub fn gross_pnl(&self) -> &[f64] {
        &self.gross_pnl
    }
    pub fn commission(&self) -> &[f64] {
        &self.commission
    }
    pub fn slippage(&self) -> &[f64] {
        &self.slippage
    }
    pub fn turnover(&self) -> &[f64] {
        &self.turnover
    }
    pub fn nav(&self) -> &[f64] {
        &self.nav
    }
    pub fn gross_nav(&self) -> &[f64] {
        &self.gross_nav
    }
    pub fn benchmark_nav(&self) -> &[f64] {
        &self.benchmark_nav
    }
    pub fn excess(&self) -> &[f64] {
        &self.excess
    }
    pub fn summary(&self) -> &serde_json::Value {
        &self.summary
    }
}

fn filled<T: Clone>(n: usize, value: T) -> Result<Vec<T>, LabError> {
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(resource)?;
    out.resize(n, value);
    Ok(out)
}

/// Same-date Strat conversion. Scores have already consumed the sole upstream lag.
fn qcut2weight(
    values: &[Option<f64>],
    bins: usize,
    row: usize,
) -> Result<Option<Vec<f64>>, LabError> {
    let labels = alfars_expr::kernels::cs::cs_qcut(values, bins)
        .map_err(|e| scheduler::factor_resource_error("score qcut", e))?;
    if !(0..bins).all(|bin| labels.contains(&Some(bin as u64))) {
        return Ok(None);
    }
    let labels: Vec<_> = labels.into_iter().map(|v| v.map(|v| v as u32)).collect();
    let mut positions = filled(values.len(), 0.0)?;
    alfars_expr::legacy::qcut::signed_top_bottom_row(&labels, &mut positions, bins as u32 - 1, row)
        .map_err(|e| scheduler::factor_resource_error("score sleeves", e))?;
    Ok(Some(positions))
}

/// Selection at the existing execution benchmark; this does not shift scores.
fn tradable_qcut2weight(
    values: &[Option<f64>],
    states: &[TradableState],
    bins: usize,
    row: usize,
) -> Result<Option<Vec<f64>>, LabError> {
    if values.len() != states.len() {
        return Err(invalid("position conversion score/state axes differ"));
    }
    let selected: Vec<_> = values
        .iter()
        .zip(states)
        .map(|(value, state)| {
            if *state == TradableState::Suspended {
                None
            } else {
                *value
            }
        })
        .collect();
    qcut2weight(&selected, bins, row)
}

// Recompute causal missing-score chains from native history, not trading carry.
// The preceding state is evidence for a missing signal, never a second score lag.
#[allow(clippy::too_many_arguments)]
fn explained_score_gaps(
    research: &ResearchScoreView<'_>,
    membership: &[BTreeSet<InstrumentId>],
    instruments: &[InstrumentId],
    columns: &[Option<usize>],
    states: &[TradableState],
    state_first: usize,
    score_first: usize,
    first: usize,
    end: usize,
) -> Result<Vec<bool>, LabError> {
    use alfars_contracts::market::missing::MissingReason;
    let m = instruments.len();
    let mut allowed = filled((end - first + 1) * m, false)?;
    let mut chain = filled(m, false)?;
    for row in score_first..end {
        let (values, missing) = research.score_row(row);
        for (i, key) in instruments.iter().enumerate() {
            let Some(column) = columns[i] else { continue };
            if !membership[row].contains(key) {
                chain[i] = false;
                continue;
            }
            if missing[column].is_none() {
                if !values[column].is_finite() {
                    return Err(invalid("nonfinite native score has no missing reason"));
                }
                chain[i] = false;
                continue;
            }
            let previous = (row - 1 - state_first) * m + i;
            chain[i] |=
                !membership[row - 1].contains(key) || states[previous] == TradableState::Suspended;
            if row >= first {
                allowed[(row - first + 1) * m + i] = chain[i]
                    && matches!(
                        missing[column],
                        Some(
                            MissingReason::Missing
                                | MissingReason::NotInUniverse
                                | MissingReason::NotTradable
                        )
                    );
            }
        }
    }
    Ok(allowed)
}

#[cfg(test)]
fn score_positions(values: &[f64]) -> Result<Vec<f64>, LabError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(invalid(
            "position conversion requires finite eligible scores",
        ));
    }
    qcut2weight(&values.iter().copied().map(Some).collect::<Vec<_>>(), 5, 0)?
        .ok_or_else(|| invalid("position conversion requires all five nominal bins"))
}

// Only sealed native carriers can supply this borrowed replay input.
#[cfg_attr(test, derive(Clone))]
struct ResearchScoreView<'a> {
    origin: &'a LibraryExecutionOrigin,
    signal: &'a alfars_contracts::alpha::signal::SignalValues,
    values: &'a [f64],
    missing: &'a [Option<alfars_contracts::market::missing::MissingReason>],
    model_bytes: usize,
    fitted_bytes: usize,
    retained_score_bytes: usize,
    refit_count: usize,
    benchmark_summary: Option<&'a serde_json::Value>,
    model_windows: &'a [StratResearchWindow],
    parameters: Option<&'a serde_json::Value>,
    fitted: Option<FittedScoreSpan<'a>>,
    #[cfg(test)]
    second_refit_start: Option<u64>,
}

#[cfg_attr(test, derive(Clone))]
struct FittedScoreSpan<'a> {
    scores: &'a FittedScores,
    first: usize,
    end: usize,
}

impl<'a> FittedScoreSpan<'a> {
    fn new(
        scores: &'a FittedScores,
        signal: &alfars_contracts::alpha::signal::SignalValues,
        origin: &LibraryExecutionOrigin,
        training_start: u64,
        training_end: u64,
    ) -> Result<Self, LabError> {
        let first = scores
            .dates
            .first()
            .and_then(|date| signal.rows.binary_search(date).ok())
            .filter(|row| *row > 0)
            .ok_or_else(|| invalid("fitted replay lacks its actual preceding session"))?;
        let end = signal
            .rows
            .iter()
            .position(|date| *date == TradingDate::from(origin.inference_window.start()))
            .filter(|row| *row > first)
            .ok_or_else(|| invalid("fitted replay lacks its adjacent inference boundary"))?;
        let cells = (end - first)
            .checked_mul(signal.instruments.len())
            .ok_or_else(|| resource("fitted replay shape overflow"))?;
        if signal.rows[first].days() != training_start
            || signal.rows[end - 1].days() != training_end
            || scores.dates != signal.rows[first..end]
            || scores.values.len() != cells
            || scores.missing.len() != cells
            || scores
                .values
                .iter()
                .zip(&scores.missing)
                .any(|(value, reason)| reason.is_none() && !value.is_finite())
        {
            return Err(invalid(
                "fitted replay dates, values or reasons differ from parent",
            ));
        }
        Ok(Self { scores, first, end })
    }
}

impl ResearchScoreView<'_> {
    fn score_row(
        &self,
        row: usize,
    ) -> (
        &[f64],
        &[Option<alfars_contracts::market::missing::MissingReason>],
    ) {
        let assets = self.signal.instruments.len();
        if let Some(fitted) = &self.fitted
            && (fitted.first..fitted.end).contains(&row)
        {
            let start = (row - fitted.first) * assets;
            (
                &fitted.scores.values[start..start + assets],
                &fitted.scores.missing[start..start + assets],
            )
        } else {
            let start = row * assets;
            (
                &self.values[start..start + assets],
                &self.missing[start..start + assets],
            )
        }
    }
}

pub(in crate::legacy::strat_legacy) fn backtest_lgbm_research_impl(
    lab: &mut AlfarsLab,
    research: &StratLgbmResearch,
    max_task_allocation_bytes: usize,
) -> Result<StratResearchBacktest, LabError> {
    lab.backtest_lgbm_research_interval(research, max_task_allocation_bytes, true)
}

pub(in crate::legacy::strat_legacy) fn backtest_factor_benchmark_impl(
    lab: &mut AlfarsLab,
    benchmark: &StratFactorBenchmark,
    max_task_allocation_bytes: usize,
) -> Result<StratResearchBacktest, LabError> {
    lab.backtest_factor_benchmark_interval(benchmark, max_task_allocation_bytes, true)
}

pub(in crate::legacy::strat_legacy) fn backtest_lgbm_opt_impl(
    lab: &mut AlfarsLab,
    research: &StratLgbmResearch,
    window: DateRange,
    max_task_allocation_bytes: usize,
) -> Result<StratResearchBacktest, LabError> {
    lab.backtest_lgbm_opt_inner(research, window, max_task_allocation_bytes)
}

pub(in crate::legacy::strat_legacy) fn backtest_factor_opt_impl(
    lab: &mut AlfarsLab,
    benchmark: &StratFactorBenchmark,
    window: DateRange,
    max_task_allocation_bytes: usize,
) -> Result<StratResearchBacktest, LabError> {
    lab.backtest_factor_opt_inner(benchmark, window, max_task_allocation_bytes)
}

trait LgbmBacktestInternalExt {
    fn backtest_lgbm_research_interval(
        &mut self,
        research: &StratLgbmResearch,
        max_task_allocation_bytes: usize,
        include_fitted: bool,
    ) -> Result<StratResearchBacktest, LabError>;
    fn backtest_factor_benchmark_interval(
        &mut self,
        benchmark: &StratFactorBenchmark,
        max_task_allocation_bytes: usize,
        include_fitted: bool,
    ) -> Result<StratResearchBacktest, LabError>;
    fn backtest_lgbm_opt_inner(
        &mut self,
        research: &StratLgbmResearch,
        window: DateRange,
        max_task_allocation_bytes: usize,
    ) -> Result<StratResearchBacktest, LabError>;
    fn backtest_factor_opt_inner(
        &mut self,
        benchmark: &StratFactorBenchmark,
        window: DateRange,
        max_task_allocation_bytes: usize,
    ) -> Result<StratResearchBacktest, LabError>;
    fn backtest_research_scores(
        &mut self,
        research: ResearchScoreView<'_>,
        max_task_allocation_bytes: usize,
        controlled_opt: Option<DateRange>,
    ) -> Result<StratResearchBacktest, LabError>;
}

impl LgbmBacktestInternalExt for AlfarsLab {
    fn backtest_lgbm_research_interval(
        &mut self,
        research: &StratLgbmResearch,
        max_task_allocation_bytes: usize,
        include_fitted: bool,
    ) -> Result<StratResearchBacktest, LabError> {
        let origin = research
            .legacy_origin::<LibraryExecutionOrigin>()
            .ok_or_else(|| invalid("execution requires a genuine native library fit"))?;
        let model_bytes = research
            .windows()
            .iter()
            .try_fold(0usize, |bytes, window| {
                bytes
                    .checked_add(window.model_text.len())
                    .ok_or_else(|| resource("retained model allocation overflow"))
            })?;
        let initial = research
            .windows()
            .first()
            .ok_or_else(|| invalid("native fit lacks its initial training window"))?;
        self.backtest_research_scores(
            ResearchScoreView {
                origin,
                signal: &research.baseline().signal,
                values: research.values(),
                missing: research.missing(),
                model_bytes,
                fitted_bytes: research.fitted().retained_bytes()?,
                retained_score_bytes: 0,
                refit_count: research.windows().len(),
                benchmark_summary: None,
                model_windows: research.windows(),
                parameters: Some(research.parameters()),
                fitted: include_fitted
                    .then(|| {
                        FittedScoreSpan::new(
                            research.fitted(),
                            &research.baseline().signal,
                            origin,
                            initial.training_start,
                            initial.training_end,
                        )
                    })
                    .transpose()?,
                #[cfg(test)]
                second_refit_start: research
                    .windows()
                    .get(1)
                    .map(|window| window.inference_start),
            },
            max_task_allocation_bytes,
            None,
        )
    }

    fn backtest_factor_benchmark_interval(
        &mut self,
        benchmark: &StratFactorBenchmark,
        max_task_allocation_bytes: usize,
        include_fitted: bool,
    ) -> Result<StratResearchBacktest, LabError> {
        let windows = benchmark.summary["windows"]
            .as_array()
            .ok_or_else(|| invalid("native benchmark lacks its frozen refit windows"))?;
        let initial = windows
            .first()
            .ok_or_else(|| invalid("native benchmark lacks its initial window"))?;
        self.backtest_research_scores(
            ResearchScoreView {
                origin: &benchmark.origin,
                signal: &benchmark.baseline.signal,
                values: benchmark.values(),
                missing: benchmark.missing(),
                model_bytes: 0,
                fitted_bytes: 0, // Included in the retained benchmark pair below.
                retained_score_bytes: benchmark.retained_allocation_bytes,
                refit_count: windows.len(),
                benchmark_summary: Some(&benchmark.summary),
                model_windows: &[],
                parameters: None,
                fitted: include_fitted
                    .then(|| {
                        FittedScoreSpan::new(
                            &benchmark.fitted,
                            &benchmark.baseline.signal,
                            &benchmark.origin,
                            initial["training_start"]
                                .as_u64()
                                .ok_or_else(|| invalid("benchmark lacks training start"))?,
                            initial["training_end"]
                                .as_u64()
                                .ok_or_else(|| invalid("benchmark lacks training end"))?,
                        )
                    })
                    .transpose()?,
                #[cfg(test)]
                second_refit_start: windows
                    .get(1)
                    .and_then(|window| window["inference_start"].as_u64()),
            },
            max_task_allocation_bytes,
            None,
        )
    }

    fn backtest_lgbm_opt_inner(
        &mut self,
        research: &StratLgbmResearch,
        window: DateRange,
        max_task_allocation_bytes: usize,
    ) -> Result<StratResearchBacktest, LabError> {
        let origin = research
            .legacy_origin::<LibraryExecutionOrigin>()
            .ok_or_else(|| invalid("execution requires a genuine native library fit"))?;
        let model_bytes = research
            .windows()
            .iter()
            .try_fold(0usize, |bytes, window| {
                bytes
                    .checked_add(window.model_text.len())
                    .ok_or_else(|| resource("retained model allocation overflow"))
            })?;
        let initial = research
            .windows()
            .first()
            .ok_or_else(|| invalid("native fit lacks its initial training window"))?;
        self.backtest_research_scores(
            ResearchScoreView {
                origin,
                signal: &research.baseline().signal,
                values: research.values(),
                missing: research.missing(),
                model_bytes,
                fitted_bytes: research.fitted().retained_bytes()?,
                retained_score_bytes: 0,
                refit_count: research.windows().len(),
                benchmark_summary: None,
                model_windows: research.windows(),
                parameters: Some(research.parameters()),
                fitted: Some(FittedScoreSpan::new(
                    research.fitted(),
                    &research.baseline().signal,
                    origin,
                    initial.training_start,
                    initial.training_end,
                )?),
                #[cfg(test)]
                second_refit_start: research
                    .windows()
                    .get(1)
                    .map(|window| window.inference_start),
            },
            max_task_allocation_bytes,
            Some(window),
        )
    }

    fn backtest_factor_opt_inner(
        &mut self,
        benchmark: &StratFactorBenchmark,
        window: DateRange,
        max_task_allocation_bytes: usize,
    ) -> Result<StratResearchBacktest, LabError> {
        let windows = benchmark.summary["windows"]
            .as_array()
            .ok_or_else(|| invalid("native benchmark lacks its frozen refit windows"))?;
        let initial = windows
            .first()
            .ok_or_else(|| invalid("native benchmark lacks its initial window"))?;
        self.backtest_research_scores(
            ResearchScoreView {
                origin: &benchmark.origin,
                signal: &benchmark.baseline.signal,
                values: benchmark.values(),
                missing: benchmark.missing(),
                model_bytes: 0,
                fitted_bytes: 0, // Included in the retained benchmark pair below.
                retained_score_bytes: benchmark.retained_allocation_bytes,
                refit_count: windows.len(),
                benchmark_summary: Some(&benchmark.summary),
                model_windows: &[],
                parameters: None,
                fitted: Some(FittedScoreSpan::new(
                    &benchmark.fitted,
                    &benchmark.baseline.signal,
                    &benchmark.origin,
                    initial["training_start"]
                        .as_u64()
                        .ok_or_else(|| invalid("benchmark lacks training start"))?,
                    initial["training_end"]
                        .as_u64()
                        .ok_or_else(|| invalid("benchmark lacks training end"))?,
                )?),
                #[cfg(test)]
                second_refit_start: windows
                    .get(1)
                    .and_then(|window| window["inference_start"].as_u64()),
            },
            max_task_allocation_bytes,
            Some(window),
        )
    }

    fn backtest_research_scores(
        &mut self,
        research: ResearchScoreView<'_>,
        max_task_allocation_bytes: usize,
        opt_window: Option<DateRange>,
    ) -> Result<StratResearchBacktest, LabError> {
        let origin = research.origin;
        let selection = &origin.selection;
        validate_research_selection(self, selection)?;
        let frozen = selection.inputs();
        let summary_bytes = match selection {
            super::ResearchSelection::Admitted(value) => {
                alfars_core::codec::canonical_json::canonical_json_exact_len(&value.summary)
            }
            super::ResearchSelection::Catalog(value) => {
                alfars_core::codec::canonical_json::canonical_json_exact_len(&value.summary)
            }
            super::ResearchSelection::CatalogRoster(value) => {
                alfars_core::codec::canonical_json::canonical_json_exact_len(&value.summary)
            }
        }
        .map_err(resource)?;
        let (bins, booksize) = frozen.execution()?;
        if bins != 5 {
            return Err(invalid("bounded research execution requires five bins"));
        }
        let cost = FactorCostProfile::AlphaBaseline.resolve();
        let signal = research.signal;
        let inference_first = signal
            .rows
            .iter()
            .position(|day| *day == TradingDate::from(origin.inference_window.start()))
            .filter(|row| *row > 0)
            .ok_or_else(|| invalid("model lacks the prior execution session"))?;
        if signal.rows.last().copied() != Some(TradingDate::from(origin.inference_window.end())) {
            return Err(invalid("model inference end differs from its origin"));
        }
        let (first, end) = if let Some(window) = opt_window {
            let earliest = research
                .fitted
                .as_ref()
                .map_or(inference_first, |span| span.first);
            if TradingDate::from(window.start()) < signal.rows[earliest]
                || window.end() > origin.inference_window.end()
            {
                return Err(invalid(
                    "Opt window must lie inside the native fitted/inference interval",
                ));
            }
            let start = signal
                .rows
                .iter()
                .position(|d| *d == TradingDate::from(window.start()))
                .filter(|row| *row >= earliest)
                .ok_or_else(|| invalid("Opt start must be a native score session"))?;
            let end = signal
                .rows
                .iter()
                .position(|d| *d == TradingDate::from(window.end()))
                .map(|row| row + 1)
                .ok_or_else(|| invalid("Opt end must be an inference session"))?;
            if end - start < 2 {
                return Err(invalid("Opt requires at least two sessions"));
            }
            (start, end)
        } else {
            (
                research
                    .fitted
                    .as_ref()
                    .map_or(inference_first, |span| span.first),
                signal.rows.len(),
            )
        };
        let dates = &signal.rows[first - 1..end];
        let (Some(first_date), Some(last_date)) = (dates.first(), dates.last()) else {
            return Err(invalid("empty execution window"));
        };
        let first_civil =
            Date::try_from(*first_date).map_err(|_| invalid("invalid execution window start"))?;
        let last_civil =
            Date::try_from(*last_date).map_err(|_| invalid("invalid execution window end"))?;
        let window = DateRange::new(first_civil, last_civil)
            .ok_or_else(|| invalid("invalid execution window"))?;
        let metadata = alfars_core::codec::canonical_json::canonical_json_exact_len(&(
            frozen,
            &origin.coverage,
            &origin.required_fields,
        ))
        .map_err(resource)?
        .checked_add(
            summary_bytes
                .checked_mul(8)
                .ok_or_else(|| resource("replay summary overflow"))?,
        )
        .and_then(|bytes| {
            dates
                .len()
                .checked_mul(128)
                .and_then(|rows| bytes.checked_add(rows))
        })
        .ok_or_else(|| resource("replay metadata overflow"))?;
        let termination_bytes = origin
            .termination_notices
            .as_ref()
            .map_or(0, |s| s.estimated_allocation_bytes());
        let retained = signal
            .rows
            .len()
            .checked_mul(signal.instruments.len())
            .and_then(|cells| cells.checked_mul(112))
            .and_then(|bytes| bytes.checked_add(metadata))
            .and_then(|bytes| bytes.checked_add(termination_bytes))
            .and_then(|bytes| bytes.checked_add(research.model_bytes))
            .and_then(|bytes| bytes.checked_add(research.fitted_bytes))
            .and_then(|bytes| bytes.checked_add(64 * 1024 * 1024))
            .ok_or_else(|| resource("retained model allocation overflow"))?
            .max(research.retained_score_bytes);
        let grant = max_task_allocation_bytes
            .checked_sub(retained)
            .filter(|grant| *grant >= 128 * 1024 * 1024)
            .ok_or_else(|| resource("execution cap cannot retain the model and Data owners"))?;
        let selection_summary = selection.summary_json()?;
        let dates = dates.to_vec();
        eprintln!(
            "REPLAY_BUDGET phase=coverage cap={max_task_allocation_bytes} retained={retained} grant={grant}"
        );
        let context = self
            .research_ctx()
            .ok_or_else(|| invalid("research cutoff is required"))?;
        let opt_store = opt_window
            .map(|_| {
                warehouse_state(self)
                    .and_then(|s| s.factor_warehouse.clone())
                    .ok_or_else(|| {
                        invalid("Opt report publication requires a configured warehouse")
                    })
            })
            .transpose()?;
        let publication_time = self.clock_now().micros();
        let (as_of, visibility) = scheduler::research_panel_query(context)?;
        if let Some(source) = origin.termination_notices.as_deref() {
            source.validate().map_err(|e| invalid(e.to_string()))?;
            if source.run_cutoff() != as_of {
                return Err(invalid("termination source Data cutoff differs"));
            }
        }
        let catalog = frozen
            .data_dependencies()
            .get("share_exchange_catalog")
            .ok_or_else(|| invalid("frozen selection lacks its registered merger catalog"))?;
        let universe = &origin.coverage.universe;
        self.universe_define(
            &universe.name,
            &universe.base_alias,
            universe.excludes.clone(),
            None,
        )?;
        let env = self
            .data_env_mut()
            .ok_or_else(|| invalid("configured Data is required"))?;
        if env.has_onboarding_inputs() {
            return Err(invalid("another bounded preparation is active"));
        }
        let benchmark_dependencies = opt_window
            .map(|_| {
                env.env
                    .research_benchmark_dependencies(&visibility, &dates[1..], grant)
                    .map_err(|e| scheduler::data_resource_error("Opt benchmark dependencies", e))
            })
            .transpose()?;
        let dependency_bytes = benchmark_dependencies
            .as_ref()
            .map_or(0, |v| v.retained_allocation_bytes());
        let source_retained = add(dependency_bytes, 16 * 1024 * 1024)?;
        let coverage_grant = grant
            .checked_sub(source_retained)
            .ok_or_else(|| resource("execution source owners exceed cap"))?;
        let exchange = env
            .env
            .share_exchange_snapshot(
                catalog,
                &scheduler::research_share_exchange_query(context)?.1,
                16 * 1024 * 1024,
            )
            .map_err(|e| scheduler::data_resource_error("merger catalog", e))?;
        frozen.verify_exchange(&exchange)?;
        let mut required = origin.required_fields.clone();
        for (field, unit) in [
            ("open", "CNY"),
            ("close", "CNY"),
            ("vwap", "CNY"),
            ("adj_factor", "1"),
        ] {
            if let Some(old) = required.insert(field.into(), unit.into())
                && old != unit
            {
                return Err(invalid(format!("execution unit differs for {field}")));
            }
        }
        let (coverage, membership_lease) = env
            .env
            .daily_factor_coverage_with_lease(
                &origin.coverage.universe,
                &required,
                origin.calculation_window,
                coverage_grant as u64,
                as_of,
            )
            .map_err(|e| scheduler::data_resource_error("execution coverage", e))?;
        if coverage.listing_source != origin.coverage.listing_source
            || coverage.security_code_history != origin.coverage.security_code_history
        {
            return Err(invalid(
                "listing or code-history evidence differs from the score source",
            ));
        }
        let membership_grant = coverage_grant
            .checked_sub(mul(
                alfars_core::codec::canonical_json::canonical_json_exact_len(&(
                    &coverage, &required,
                ))
                .map_err(resource)?,
                2,
            )?)
            .ok_or_else(|| resource("execution coverage owners exceed cap"))?;
        let membership_start = Date::try_from(signal.rows[first])
            .map_err(|_| invalid("invalid replay membership start"))?;
        let membership_bytes =
            alfars_data::legacy::research::factor_inputs::research_membership_allocation(
                &coverage,
                DateRange::new(membership_start, window.end())
                    .ok_or_else(|| invalid("invalid replay membership interval"))?,
                membership_grant,
            )
            .map_err(|e| scheduler::data_resource_error("execution membership", e))?;
        let listing_grant = membership_grant - membership_bytes;
        let membership_lake = env
            .env
            .universe_lake_as_of(Some(as_of))
            .map_err(|e| scheduler::data_resource_error("execution universe", e))?;
        let membership_lake = if coverage.listing_source.is_some() {
            let lake = membership_lake
                .with_listing_cutoff_under_lease(as_of, listing_grant / 8, &membership_lease)
                .map_err(|e| invalid(e.to_string()))?;
            if lake.listing_source() != coverage.listing_source.as_ref() {
                return Err(invalid("execution listing evidence changed"));
            }
            lake
        } else {
            membership_lake
        };
        let participation_dates = signal.rows[first..end]
            .iter()
            .map(|d| Date::try_from(*d).map_err(|_| invalid("invalid execution membership date")))
            .collect::<Result<Vec<_>, _>>()?;
        let participation = membership_lake
            .participation(&universe.base, &universe.excludes, &participation_dates)
            .map_err(|e| invalid(format!("execution membership: {e}")))?;
        drop(membership_lake);
        drop(membership_lease);
        let mut dependency_symbols = participation
            .into_iter()
            .flat_map(|(_, members)| members)
            .collect::<BTreeSet<_>>();
        let mut successors = BTreeSet::new();
        if let Some(dependencies) = &benchmark_dependencies {
            if dependencies.security_code_history() != coverage.security_code_history.as_ref() {
                return Err(invalid(
                    "benchmark dependencies have a different code-history context",
                ));
            }
            dependency_symbols.extend(dependencies.symbols().iter().cloned());
            successors.extend(dependencies.symbols().iter().cloned());
        }
        loop {
            let before = dependency_symbols.len();
            for term in exchange.terms() {
                if term.recognition_date() >= window.start()
                    && term.recognition_date() <= window.end()
                    && dependency_symbols.contains(&term.predecessor)
                {
                    successors.insert(term.successor.clone());
                    dependency_symbols.insert(term.successor.clone());
                }
            }
            if before == dependency_symbols.len() {
                break;
            }
        }
        // Coverage's temporary readers have gone before dense inputs are built.
        // Charge its returned metadata and the exchange owner, then let Data
        // use the whole remaining acquisition grant, including its closing check.
        let preparation_retained = alfars_core::codec::canonical_json::canonical_json_exact_len(&(
            &coverage,
            &required,
            &dependency_symbols,
            &successors,
        ))
        .map_err(resource)?
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(16 * 1024 * 1024))
        .and_then(|bytes| {
            bytes.checked_add(
                benchmark_dependencies
                    .as_ref()
                    .map_or(0, |v| v.retained_allocation_bytes()),
            )
        })
        .ok_or_else(|| resource("execution preparation metadata overflow"))?;
        let preparation_grant = grant
            .checked_sub(preparation_retained)
            .ok_or_else(|| resource("execution preparation owners exceed cap"))?;
        eprintln!(
            "REPLAY_BUDGET phase=acquisition cap={max_task_allocation_bytes} retained={retained} metadata={preparation_retained} grant={preparation_grant}"
        );
        let inputs = env
            .env
            .materialize_research_execution_inputs_with_histories(
                &coverage,
                &required,
                origin.calculation_window,
                as_of,
                &visibility,
                preparation_grant as u64,
                &successors,
                &[&origin.coverage, frozen.coverage()],
            )
            .map_err(|e| scheduler::data_resource_error("execution materialization", e))?;
        let input_retained = usize::try_from(inputs.retained_allocation_bytes).map_err(resource)?;
        let history_grant = preparation_grant
            .checked_sub(input_retained)
            .ok_or_else(|| resource("execution Data owners exceed cap"))?;
        eprintln!(
            "REPLAY_BUDGET phase=history cap={max_task_allocation_bytes} retained={retained} metadata={preparation_retained} inputs={input_retained} grant={history_grant}"
        );
        inputs
            .verify_admitted_history(&env.env, &origin.coverage, history_grant as u64)
            .map_err(|e| scheduler::data_resource_error("model input revision", e))?;
        inputs
            .verify_admitted_history(&env.env, frozen.coverage(), history_grant as u64)
            .map_err(|e| scheduler::data_resource_error("admitted input revision", e))?;
        if inputs.dates() != signal.rows
            || signal
                .instruments
                .iter()
                .any(|id| inputs.instruments().binary_search(id).is_err())
        {
            return Err(invalid("rematerialized model axes differ"));
        }
        let mut ids = inputs.participation[first..end]
            .iter()
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>();
        let symbol_to_id = env
            .env
            .symbol_ids
            .iter()
            .map(|(id, name)| (name.as_str(), *id))
            .collect::<BTreeMap<_, _>>();
        if let Some(dependencies) = &benchmark_dependencies {
            for symbol in dependencies.symbols() {
                ids.insert(alfars_core::ids::InstrumentId::new(
                    *symbol_to_id.get(symbol.as_str()).ok_or_else(|| {
                        invalid(format!("unregistered benchmark dependency {symbol}"))
                    })?,
                ));
            }
        }
        loop {
            let count = ids.len();
            for term in exchange.terms() {
                if term.recognition_date() < window.start()
                    || term.recognition_date() > window.end()
                {
                    continue;
                }
                let predecessor = symbol_to_id
                    .get(term.predecessor.as_str())
                    .map(|id| alfars_core::ids::InstrumentId::new(*id));
                if predecessor.is_some_and(|id| ids.contains(&id)) {
                    let next = symbol_to_id.get(term.successor.as_str()).ok_or_else(|| {
                        invalid(format!("unavailable merger successor {}", term.successor))
                    })?;
                    ids.insert(alfars_core::ids::InstrumentId::new(*next));
                }
            }
            if ids.len() == count {
                break;
            }
        }
        let instruments = ids.into_iter().collect::<Vec<_>>();
        let columns = instruments
            .iter()
            .map(|id| signal.instruments.binary_search(id).ok())
            .collect::<Vec<_>>();
        for (i, id) in signal.instruments.iter().enumerate() {
            if instruments.binary_search(id).is_err()
                && (first..end).any(|row| research.score_row(row).1[i].is_none())
            {
                return Err(invalid("nonmember model column contains a prediction"));
            }
        }
        let n = dates.len();
        let assets = instruments.len();
        if let Some(store) = opt_store.as_ref() {
            // The closed carrier cannot omit these factor/output planes. Refuse
            // an impossible storage envelope before allocating the Data product.
            // Metadata, anchors and prefix witnesses only increase this bound.
            let minimum_wire = sum(&[
                27 + 8 + 19 * 8 + 32,
                // P >= R; the original seeded parent can be a proper suffix of
                // feature acquisition, so all input dates are not a lower bound.
                mul(mul(n, assets)?, 8)?,
                mul(assets, 40)?,
                mul(mul(n, assets)?, 61)?,
            ])?;
            if u64::try_from(minimum_wire).map_err(resource)? > store.config().max_artifact_bytes {
                return Err(resource(format!(
                    "execution evidence lower bound {minimum_wire} exceeds warehouse max_artifact_bytes {}; parent_dates_at_least={n} output_dates={n} assets={assets}",
                    store.config().max_artifact_bytes,
                )));
            }
        }
        let score_first = research
            .fitted
            .as_ref()
            .map_or(inference_first, |span| span.first);
        let price_window = if opt_window.is_some() {
            inputs
                .research_available_close_seed_window(window, &instruments)
                .map_err(|e| scheduler::data_resource_error("execution seed", e))?
        } else {
            window
        };
        let price_first = inputs
            .dates()
            .iter()
            .position(|d| *d == TradingDate::from(price_window.start()))
            .ok_or_else(|| invalid("execution price start missing"))?;
        let cells = n
            .checked_mul(assets)
            .ok_or_else(|| resource("execution shape overflow"))?;
        let state_first = if opt_window.is_some() {
            opt_state_dependency_start(&signal.rows, score_first, first, end)?
        } else {
            price_first
        };
        let state_start = Date::try_from(signal.rows[state_first])
            .map_err(|_| invalid("invalid score-state history start"))?;
        let state_window = DateRange::new(state_start, window.end())
            .ok_or_else(|| invalid("invalid score-state history window"))?;
        let state_cells = mul(end - state_first, assets)?;
        let participation_bytes = mul(state_cells, std::mem::size_of::<ParticipationState>())?;
        // These outputs coexist with Data preparation. Each helper and the
        // execution kernel admit their own temporary/output owners separately.
        let work = sum(&[
            mul(
                if opt_window.is_none() { cells } else { 0 },
                std::mem::size_of::<f64>(),
            )?,
            // Opt borrows the integrated Data scale plane; raw replay extracts it.
            mul(
                if opt_window.is_none() { cells } else { 0 },
                std::mem::size_of::<f64>(),
            )?,
            mul(state_cells, std::mem::size_of::<TradableState>())?,
            participation_bytes,
            if opt_window.is_some() {
                add(cells, assets)?
            } else {
                0
            },
            // Scalar curves, boundary holdings, formation scratch and public copies.
            mul(n, 4096)?,
            mul(assets, 2048)?,
            16 * 1024 * 1024,
        ])?;
        let mut budget = ReplayAllocation::new(
            max_task_allocation_bytes,
            sum(&[retained, preparation_retained, input_retained, work])?,
        )?;
        let mut weights = filled(if opt_window.is_none() { cells } else { 0 }, 0.0)?;
        let mut rows = filled(
            n,
            WeightRowState::NoExecution(NoExecutionReason::FormationWarmup),
        )?;
        rows[0] = WeightRowState::NoExecution(NoExecutionReason::UpstreamLag);
        let mut panel =
            |field: &str, basis, methodology: &str| -> Result<VersionedPanelInput, LabError> {
                let auxiliary_grant = budget.grant(methodology);
                // The returned native version and the stable replay version
                // coexist during conversion. Data charges the former; reserve
                // the latter before creating either output owner.
                let custody_conversion = if inputs.security_code_history().is_some() {
                    alfars_data::legacy::research::SNAPSHOT_OWNER_MAX_BYTES
                } else {
                    0
                };
                let data_grant = auxiliary_grant
                    .checked_sub(custody_conversion)
                    .ok_or_else(|| resource("replay panel custody conversion exceeds grant"))?;
                let value = if opt_window.is_some() {
                    inputs.research_window_panel(
                        &env.env,
                        &[FieldName::new(field)],
                        basis,
                        if field == "open" {
                            state_window
                        } else {
                            price_window
                        },
                        &instruments,
                        data_grant as u64,
                    )
                } else {
                    inputs.research_execution_panel(
                        &env.env,
                        &[FieldName::new(field)],
                        basis,
                        window,
                        &instruments,
                        data_grant as u64,
                    )
                }
                .map_err(|e| scheduler::data_resource_error("execution price", e))?;
                let version = StablePanelVersion::from_runtime(
                    value.version(),
                    value.dates(),
                    value.instruments(),
                    &env.env.registry,
                    "1d",
                    None,
                    Some(methodology.into()),
                )
                .map_err(|e| scheduler::data_resource_error("execution version", e))?;
                let output = VersionedPanelInput {
                    core: value.core,
                    version,
                };
                budget.retain(panel_bytes(&output)?)?;
                Ok(output)
            };
        let adjusted = PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::FirstValid,
        };
        let legacy_prices = if opt_window.is_none() {
            Some((
                panel("close", adjusted, "canonical-adjusted-close.v1")?,
                panel("vwap", adjusted, "canonical-daily-vwap.v1")?,
                panel("close", PanelPriceBasis::Raw, "raw-share-scale-close.v1")?,
                panel("vwap", PanelPriceBasis::Raw, "raw-share-scale-vwap.v1")?,
            ))
        } else {
            None
        };
        let raw_open = panel("open", PanelPriceBasis::Raw, "raw-state-open.v1")?;
        let membership = &inputs.participation;
        let participation = (state_first..end)
            .flat_map(|t| {
                instruments.iter().map(move |id| {
                    if membership[t].contains(id) {
                        ParticipationState::InUniverse
                    } else {
                        ParticipationState::OutsideParticipation
                    }
                })
            })
            .collect::<Vec<_>>();
        let benchmark = inputs
            .research_index_close(
                &env.env,
                &origin.coverage.source,
                &dates,
                budget.grant("benchmark") as u64,
            )
            .map_err(|e| scheduler::data_resource_error("CSI 300 benchmark", e))?;
        // Data admits the same native state and retained metadata allowances for
        // every caller. Pass the complete phase grant without charging twice.
        let state = env
            .env
            .daily_tradable_state_under_lease(
                &raw_open,
                &participation,
                StateBenchmark::Open,
                budget.grant("tradable_state") as u64,
                inputs.read_lease(),
            )
            .map_err(|e| scheduler::data_resource_error("execution tradability", e))?;
        if state.security_code_history.as_ref() != inputs.security_code_history() {
            return Err(invalid(
                "execution state code-history context differs from price inputs",
            ));
        }
        let mut tradable = Vec::new();
        tradable
            .try_reserve_exact(state.cells.len())
            .map_err(resource)?;
        for cell in &state.cells {
            tradable.push(match (cell.market, cell.participation) {
                (None, ParticipationState::OutsideParticipation) => {
                    TradableState::OutsideParticipation
                }
                (Some(MarketTradableState::Normal), _) => TradableState::Normal,
                (Some(MarketTradableState::Suspended), _) => TradableState::Suspended,
                (Some(MarketTradableState::LimitUp), _) => TradableState::LimitUp,
                (Some(MarketTradableState::LimitDown), _) => TradableState::LimitDown,
                (Some(MarketTradableState::Delisted), _) => TradableState::Delisted,
                _ => return Err(invalid("missing market state for actual member")),
            });
        }
        let explained_gaps = if opt_window.is_some() {
            explained_score_gaps(
                &research,
                membership,
                &instruments,
                &columns,
                &tradable,
                state_first,
                score_first,
                first,
                end,
            )?
        } else {
            Vec::new()
        };
        let execution_state_source = state.payload_fingerprint.clone();
        drop(state);
        let raw_open_bytes = panel_bytes(&raw_open)?;
        drop(raw_open);
        drop(participation);
        budget.release(add(raw_open_bytes, participation_bytes)?)?;
        if opt_window.is_some() {
            let (prices, price_allocation) =
                prepare_execution_prices(inputs, &env.env, window, &instruments, &mut budget)?;
            if prices.dates() != dates || prices.instruments() != instruments {
                return Err(invalid("execution demand output axes differ from replay"));
            }
            return controlled_opt::full_period::replay(
                env,
                context,
                &research,
                first,
                &dates,
                &instruments,
                &columns,
                &prices,
                &price_allocation,
                &tradable[(first - 1 - state_first) * assets..],
                &execution_state_source,
                &explained_gaps,
                &exchange,
                &benchmark,
                benchmark_dependencies.as_ref().expect("Opt dependencies"),
                &cost,
                &selection_summary,
                max_task_allocation_bytes,
                budget.held(),
                opt_store.as_ref().expect("Opt warehouse"),
                publication_time,
            );
        }
        let (close, execution, raw_close, raw_execution) =
            legacy_prices.expect("raw replay price panels");
        // Both history checks, all projections and membership-dependent checks
        // are complete. Scales must validate under this same acquisition lease.
        let read_lease = inputs.into_read_lease();
        budget.release(input_retained)?;
        let scales = env
            .env
            .daily_share_scale(
                &raw_close,
                &raw_execution,
                &close,
                &execution,
                budget.grant("share_scales"),
            )
            .map_err(|e| scheduler::data_resource_error("execution share scales", e))?;
        if scales.security_code_history() != coverage.security_code_history.as_ref() {
            return Err(invalid(
                "share-scale code-history context differs from replay coverage",
            ));
        }
        let mut scale_values = filled(cells, f64::NAN)?;
        for t in 0..n {
            for i in 0..assets {
                scale_values[t * assets + i] = scales
                    .scale(t + first - 1 - price_first, i)
                    .unwrap_or(f64::NAN);
            }
        }
        let symbols = scales.symbols().to_vec();
        let share_scale_source = scales.fingerprint().to_owned();
        let raw_price_bytes = add(panel_bytes(&raw_close)?, panel_bytes(&raw_execution)?)?;
        drop(scales);
        drop(raw_close);
        drop(raw_execution);
        drop(read_lease);
        budget.release(raw_price_bytes)?;
        let mut active = false;
        // Charge source-derived JSON cardinality, including spare Vec slots and
        // public/summary copies, before constructing the suspension diagnostic.
        let suspended_count = tradable
            .iter()
            .filter(|v| **v == TradableState::Suspended)
            .count();
        budget.retain(mul(
            suspended_count,
            4 * std::mem::size_of::<serde_json::Value>(),
        )?)?;
        let mut suspension_selection = Vec::new();
        let mut termination_selection = Vec::new();
        if let Some(source) = origin.termination_notices.as_deref() {
            budget.retain(mul(n, add(512, mul(source.notices().len(), 128)?)?)?)?;
        }
        for t in 1..n {
            let model_row = first - 1 + t;
            let (score_values, score_missing) = research.score_row(model_row);
            let mut values = columns
                .iter()
                .map(|i| {
                    let i = (*i)?;
                    score_missing[i]
                        .is_none()
                        .then_some(score_values[i])
                        .filter(|v| v.is_finite())
                })
                .collect::<Vec<_>>();
            if let Some(source) = origin.termination_notices.as_deref() {
                let at = crate::research_termination::decision_at(dates[t])?;
                let mut restricted = Vec::new();
                for (i, symbol) in symbols.iter().enumerate() {
                    if source
                        .blocks(symbol, at)
                        .map_err(|e| invalid(e.to_string()))?
                    {
                        values[i] = None;
                        restricted.push(instruments[i].as_u64());
                    }
                }
                if !restricted.is_empty() {
                    termination_selection.push(serde_json::json!({"date":dates[t].days(),
                        "restricted_asset_keys":restricted,"formation_target":0.0}));
                }
            }
            let states = &tradable[t * assets..(t + 1) * assets];
            let excluded: Vec<_> = states
                .iter()
                .enumerate()
                .filter_map(|(i, state)| {
                    (*state == TradableState::Suspended).then_some(instruments[i].as_u64())
                })
                .collect();
            if !excluded.is_empty() {
                suspension_selection.push(
                    serde_json::json!({"date":dates[t].days(),"excluded_asset_keys":excluded}),
                );
            }
            let Some(positions) = tradable_qcut2weight(&values, states, bins, t)? else {
                if active {
                    return Err(invalid(format!(
                        "score formation loses a bin on {:?}",
                        dates[t]
                    )));
                }
                continue;
            };
            active = true;
            rows[t] = WeightRowState::Active;
            weights[t * assets..(t + 1) * assets].copy_from_slice(&positions);
        }
        if !active {
            return Err(invalid("no complete score-formation row"));
        }
        let kernel_inputs = ShareExchangeKernelInputs {
            dates: &dates,
            symbols: &symbols,
            source: &exchange,
            share_scales: &scale_values,
            allocation_budget_bytes: budget.grant("raw_kernel") as u64,
        };
        budget.observe(
            alfars_executor::legacy::serial_matrix::share_exchange_allocation_required(
                &kernel_inputs,
                n,
                assets,
            )
            .map_err(resource)?,
        )?;
        let kernel = serial_matrix_signed_factor_share_exchange(
            &weights,
            &rows,
            close
                .core
                .channel_values(0)
                .map_err(|e| scheduler::data_resource_error("close values", e))?,
            execution
                .core
                .channel_values(0)
                .map_err(|e| scheduler::data_resource_error("VWAP values", e))?,
            &tradable,
            n,
            assets,
            &cost,
            FixedBooksizeAdditive { booksize },
            &kernel_inputs,
        )
        .map_err(|e| match e {
            alfars_executor::ExecError::ResourceLimit(detail) => resource(detail),
            other => invalid(format!("research T2: {other:?}")),
        })?;
        #[cfg(test)]
        tests::audit_real_backtest(
            &research,
            &columns,
            first,
            &weights,
            &rows,
            close.core.channel_values(0).unwrap(),
            execution.core.channel_values(0).unwrap(),
            &tradable,
            &kernel,
            &cost,
            booksize,
            &dates,
            &symbols,
            &scale_values,
            &exchange,
        );
        let split = inference_first - (first - 1);
        let periods = research_periods(
            &dates,
            &kernel,
            &benchmark.close,
            &symbols,
            booksize,
            split,
            first < inference_first,
        );
        let ordinary = kernel.ordinary;
        let nav = ordinary.normalized_wealth;
        let mut gross_nav = filled(n, 1.0)?;
        let mut cumulative_gross = 0.0;
        for (value, gross) in gross_nav.iter_mut().zip(&ordinary.gross_pnl) {
            cumulative_gross += gross / booksize;
            *value = 1.0 + cumulative_gross;
        }
        let benchmark_nav = benchmark
            .close
            .iter()
            .map(|price| price / benchmark.close[0])
            .collect::<Vec<_>>();
        let excess = nav
            .iter()
            .zip(&benchmark_nav)
            .map(|(strategy, index)| strategy - index)
            .collect::<Vec<_>>();
        let mut peak = 1.0_f64;
        let mut max_drawdown = 0.0_f64;
        for value in &nav {
            peak = peak.max(*value);
            max_drawdown = max_drawdown.min(value / peak - 1.0);
        }
        let mut summary = serde_json::json!({
            "termination_policy":termination_tag(origin.termination_notices.as_deref()),
            "termination_selection":termination_selection,
            "scope":"retrospective continuous T2 research; no borrow availability or financing model",
            "selection": selection_summary, "selection_origin": selection.origin_name(), "anchor": dates[0].days(),
            "inference_start": origin.inference_window.start().days(), "inference_end": origin.inference_window.end().days(),
            "selected_factors": selection.count(), "booksize":booksize,
            "gross_target_exposure":2.0, "net_target_exposure":0.0, "bins":bins, "cost":cost,
            "return_convention":"fixed-capital additive", "benchmark":benchmark,
            "strategy_total_return":nav[n-1]-1.0, "benchmark_total_return":benchmark_nav[n-1]-1.0,
            "cumulative_excess":excess[n-1], "max_drawdown":max_drawdown,
            "share_exchange_source":exchange.fingerprint(), "share_scale_source":share_scale_source,
            "execution_state":execution_state_source, "input_source":origin.coverage.content_fingerprint,
            "suspension_selection":suspension_selection,"suspension_selection_benchmark":"open; no extra lag",
            "model_refits":research.refit_count, "merger_resolutions":kernel.resolutions.len(),
            "estimated_allocation_bytes":max_task_allocation_bytes,
            "allocation_estimate_basis":"conservative admitted task ceiling; helper transient guards remain active",
            "retained_and_kernel_peak_bytes":budget.peak(),
            "evaluation_periods": periods.0, "carry_at_split": periods.1,
            "fitted_qualification": research.fitted.as_ref().map(|span| &span.scores.summary),
        });
        if let Some(benchmark) = research.benchmark_summary {
            summary["factor_benchmark"] = benchmark.clone();
            summary["model_refits"] = serde_json::json!(0);
            summary["weight_refits"] = serde_json::json!(research.refit_count);
        }
        Ok(StratResearchBacktest {
            dates,
            net_pnl: ordinary.net_pnl,
            gross_pnl: ordinary.gross_pnl,
            commission: ordinary.commission,
            slippage: ordinary.slippage,
            turnover: ordinary.executed_turnover,
            nav,
            gross_nav,
            benchmark_nav,
            excess,
            summary,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn research_periods(
    dates: &[TradingDate],
    kernel: &alfars_executor::legacy::serial_matrix::ShareExchangeKernelOutput,
    index_close: &[f64],
    symbols: &[String],
    booksize: f64,
    split: usize,
    include_fitted: bool,
) -> (serde_json::Value, serde_json::Value) {
    let ordinary = &kernel.ordinary;
    let period = |kind: &str, start: usize, end: usize| {
        let net: f64 = ordinary.net_pnl[start..end].iter().sum();
        let gross: f64 = ordinary.gross_pnl[start..end].iter().sum();
        let commission: f64 = ordinary.commission[start..end].iter().sum();
        let slippage: f64 = ordinary.slippage[start..end].iter().sum();
        let turnover: f64 = ordinary.executed_turnover[start..end].iter().sum();
        let benchmark_return = index_close[end - 1] / index_close[start - 1] - 1.0;
        serde_json::json!({
            "kind": kind, "start": dates[start].days(), "end": dates[end - 1].days(),
            "anchor": dates[start - 1].days(), "observations": end - start,
            "return_convention": "fixed-capital additive",
            "net_return": net / booksize, "gross_return": gross / booksize,
            "benchmark_return": benchmark_return,
            "cumulative_excess": net / booksize - benchmark_return,
            "commission": commission, "slippage": slippage,
            "mean_executed_turnover": turnover / (end - start) as f64,
        })
    };
    if !include_fitted {
        return (
            serde_json::json!([period("walk_forward_out_of_sample", 1, dates.len())]),
            serde_json::Value::Null,
        );
    }
    (
        serde_json::json!([
            period("fitted_in_sample", 1, split),
            period("walk_forward_out_of_sample", split, dates.len()),
        ]),
        research_carry(dates, kernel, symbols, split),
    )
}

fn research_carry(
    dates: &[TradingDate],
    kernel: &alfars_executor::legacy::serial_matrix::ShareExchangeKernelOutput,
    symbols: &[String],
    split: usize,
) -> serde_json::Value {
    let ordinary = &kernel.ordinary;
    let previous = split - 1;
    let positions = ordinary.ending_position
        [previous * symbols.len()..(previous + 1) * symbols.len()]
        .iter()
        .zip(symbols)
        .filter(|(quantity, _)| **quantity != 0.0)
        .map(|(quantity, symbol)| serde_json::json!({"symbol": symbol, "quantity": quantity}))
        .collect::<Vec<_>>();
    let claims = kernel
        .pending_marks
        .iter()
        .filter(|mark| mark.row == previous)
        .map(|mark| {
            let resolution = &kernel.resolutions[mark.event];
            serde_json::json!({
                "event_id": resolution.terms.event_id, "revision": resolution.terms.revision,
                "source": kernel.source_fingerprint, "successor": resolution.terms.successor,
                "raw_quantity": mark.raw_quantity, "value": mark.value,
                "mark_kind": mark.kind, "mark_date": dates[mark.source_row].days(),
            })
        })
        .collect::<Vec<_>>();
    serde_json::json!({
            "date": dates[previous].days(), "next_decision": dates[split].days(),
            "position_units": "backward-adjusted research shares",
            "positions": positions, "pending_claims": claims,
            "qualification": "Actual continuous T2 closing carry; inspection only, not an execution-state importer",
    })
}

#[cfg(test)]
mod tests {
    use super::super::super::LegacyLabStratExt;
    use super::*;
    use crate::legacy::factor_warehouse::LegacyLabWarehouseExt;
    use crate::legacy::task_graph::{LegacyLabDataExt, LegacyLabTaskGraphExt};
    use alfars_executor::MatrixCostDecl;
    use alfars_executor::legacy::serial_matrix::ShareExchangeKernelOutput;

    #[allow(clippy::too_many_arguments)]
    pub(super) fn audit_real_backtest(
        research: &ResearchScoreView<'_>,
        columns: &[Option<usize>],
        first: usize,
        weights: &[f64],
        rows: &[WeightRowState],
        close: &[f64],
        vwap: &[f64],
        states: &[TradableState],
        output: &ShareExchangeKernelOutput,
        cost: &MatrixCostDecl,
        book: f64,
        dates: &[TradingDate],
        symbols: &[String],
        scales: &[f64],
        exchange: &alfars_data::legacy::research::ShareExchangeSnapshot,
    ) {
        assert_eq!(output.source_fingerprint, exchange.fingerprint());
        let assets = columns.len();
        let base = &output.ordinary;
        let near = |left: f64, right: f64| {
            assert!((left - right).abs() / book <= 1e-12, "{left} != {right}")
        };
        let mut marks = vec![None; assets];
        let mut previous_value = 0.0;
        let mut cumulative = 0.0;
        let mut tied_rows = 0;
        for t in 0..rows.len() {
            if rows[t] == WeightRowState::Active {
                let model_row = first - 1 + t;
                let (score_values, score_missing) = research.score_row(model_row);
                let observed = columns
                    .iter()
                    .enumerate()
                    .filter_map(|(i, col)| {
                        let k = (*col)?;
                        let restricted = research
                            .origin
                            .termination_notices
                            .as_deref()
                            .is_some_and(|source| {
                                source
                                    .blocks(
                                        &symbols[i],
                                        crate::research_termination::decision_at(dates[t]).unwrap(),
                                    )
                                    .unwrap()
                            });
                        (!restricted
                            && states[t * assets + i] != TradableState::Suspended
                            && score_missing[k].is_none()
                            && score_values[k].is_finite())
                        .then_some((i, score_values[k]))
                    })
                    .collect::<Vec<_>>();
                // Independent average ranks from order counts, using the exact
                // genuine same-session score row (there is no second lag).
                let labels = observed
                    .iter()
                    .map(|(i, value)| {
                        let less = observed.iter().filter(|(_, v)| v < value).count();
                        let equal = observed.iter().filter(|(_, v)| v == value).count();
                        let rank = less as f64 + (equal as f64 + 1.0) / 2.0;
                        (
                            *i,
                            ((rank - 1.0) * 5.0 / observed.len() as f64).floor() as usize,
                            equal,
                        )
                    })
                    .collect::<Vec<_>>();
                tied_rows += usize::from(labels.iter().any(|(_, _, equal)| *equal > 1));
                let top = labels.iter().filter(|(_, bin, _)| *bin == 4).count();
                let bottom = labels.iter().filter(|(_, bin, _)| *bin == 0).count();
                for i in 0..assets {
                    let expected = match labels.iter().find(|(col, _, _)| *col == i) {
                        Some((_, 4, _)) => 1.0 / top as f64,
                        Some((_, 0, _)) => -1.0 / bottom as f64,
                        _ => 0.0,
                    };
                    assert!((weights[t * assets + i] - expected).abs() <= 1e-12);
                }
            }
            let (mut fees, mut slip, mut traded, mut turnover, mut value) =
                (0.0, 0.0, 0.0, 0.0, 0.0);
            for (i, mark) in marks.iter_mut().enumerate() {
                let k = t * assets + i;
                if matches!(
                    states[k],
                    TradableState::Normal | TradableState::LimitUp | TradableState::LimitDown
                ) {
                    *mark = Some(close[k]);
                }
                let delta = base.executed_delta[k];
                if delta != 0.0 {
                    let amount = delta * vwap[k];
                    traded += amount;
                    turnover += amount.abs() / book;
                    fees += amount.abs()
                        * if delta > 0.0 {
                            cost.buy_fee
                        } else {
                            cost.sell_fee
                        };
                    slip += amount.abs()
                        * if delta > 0.0 {
                            cost.buy_slippage
                        } else {
                            cost.sell_slippage
                        };
                }
                let prior = if t == 0 {
                    0.0
                } else {
                    base.ending_position[k - assets]
                };
                near(
                    base.ending_position[k],
                    prior + delta + output.position_adjustment[k],
                );
                if base.ending_position[k] != 0.0 {
                    value += base.ending_position[k] * mark.unwrap();
                }
            }
            for claim in output.pending_marks.iter().filter(|claim| claim.row == t) {
                let resolution = &output.resolutions[claim.event];
                let expected = match claim.kind {
                    alfars_executor::legacy::serial_matrix::ShareExchangeMarkKind::PredecessorCarryingValue => {
                        resolution.predecessor_quantity
                            * close[claim.source_row * assets + resolution.predecessor]
                    }
                    alfars_executor::legacy::serial_matrix::ShareExchangeMarkKind::SuccessorClose => {
                        resolution.raw_entitlement
                            * close[claim.source_row * assets + resolution.successor]
                            / scales[claim.source_row * assets + resolution.successor]
                    }
                };
                near(claim.value, expected);
                value += expected;
            }
            near(base.gross_pnl[t], value - previous_value - traded);
            near(base.commission[t], fees);
            near(base.slippage[t], slip);
            near(
                base.net_pnl[t],
                value - previous_value - traded - fees - slip,
            );
            assert!((base.executed_turnover[t] - turnover).abs() <= 1e-12);
            cumulative += base.net_pnl[t] / book;
            assert!((base.normalized_wealth[t] - (1.0 + cumulative)).abs() <= 1e-12);
            previous_value = value;
        }
        let rights_date = alfars_core::time::Date::from_civil(2025, 3, 4).unwrap();
        if let Some(rights) = dates
            .iter()
            .position(|day| *day == TradingDate::from(rights_date))
        {
            let old = symbols.iter().position(|s| s == "600837.SH").unwrap();
            let new = symbols.iter().position(|s| s == "601211.SH").unwrap();
            let term = exchange
                .terms()
                .iter()
                .find(|t| t.event_id == "haitong-2025" && t.revision == 0)
                .unwrap();
            assert_eq!(term.rights_from, Some(rights_date));
            assert_eq!((term.ratio_mantissa, term.ratio_scale), (62, 2));
            assert_eq!(states[rights * assets + old], TradableState::Delisted);
            for t in rights..dates.len() {
                assert_eq!(base.target_exposure[t * assets + old], 0.0);
                assert_eq!(base.executed_delta[t * assets + old], 0.0);
                assert_eq!(base.ending_position[t * assets + old], 0.0);
            }
            let actual = output
                .resolutions
                .iter()
                .find(|r| r.terms.event_id == "haitong-2025");
            let prior = base.ending_position[(rights - 1) * assets + old];
            if let Some(resolution) = actual {
                assert_eq!(resolution.conversion_row, rights);
                assert_eq!((resolution.predecessor, resolution.successor), (old, new));
                assert_eq!(resolution.predecessor_quantity, prior);
                let mark = (0..rights)
                    .rev()
                    .find(|t| {
                        matches!(
                            states[t * assets + old],
                            TradableState::Normal
                                | TradableState::LimitUp
                                | TradableState::LimitDown
                        )
                    })
                    .unwrap();
                assert_eq!(resolution.predecessor_scale, scales[mark * assets + old]);
                let entitlement = prior * scales[mark * assets + old] * 0.62;
                near(resolution.raw_entitlement, entitlement);
                near(output.position_adjustment[rights * assets + old], -prior);
                let release = resolution
                    .release_row
                    .expect("genuine March interval releases shares");
                let available = alfars_core::time::Date::from_civil(2025, 3, 17).unwrap();
                assert_eq!(
                    resolution.release_terms.as_ref().unwrap().available_from,
                    Some(available)
                );
                assert!(dates[release] >= TradingDate::from(available));
                near(
                    resolution.successor_quantity.unwrap(),
                    entitlement / scales[release * assets + new],
                );
                near(
                    output.position_adjustment[release * assets + new],
                    entitlement / scales[release * assets + new],
                );
            } else {
                assert_eq!(
                    prior, 0.0,
                    "zero-position boundary must not hide a conversion"
                );
            }
            println!(
                "REAL_T2_HAITONG source={} predecessor={} successor={} prior_position={} conversion={}",
                exchange.fingerprint(),
                symbols[old],
                symbols[new],
                prior,
                actual.is_some()
            );
        } else {
            assert!(output.resolutions.is_empty());
        }
        let refit = research
            .second_refit_start
            .expect("real test must cross a refit");
        let full = research
            .signal
            .rows
            .iter()
            .position(|d| d.days() == refit)
            .unwrap();
        let row = full - (first - 1);
        assert!(
            base.ending_position[(row - 1) * assets..row * assets]
                .iter()
                .any(|v| *v != 0.0)
        );
        println!(
            "REAL_T2 days={} instruments={} refit_row={} tied_rows={}",
            rows.len(),
            assets,
            row,
            tied_rows
        );
    }

    #[test]
    #[ignore = "requires completed genuine pre-2020 cohort via ALFARS_TEST_LGBM_COMPLETE_CONFIG and PLAN"]
    fn strat_lgbm_t2_real() {
        real_t2_journey(false);
    }

    #[test]
    #[ignore = "requires completed genuine pre-2020 cohort via ALFARS_TEST_LGBM_COMPLETE_CONFIG and PLAN"]
    fn strat_lgbm_t2_merger_real() {
        real_t2_journey(true);
    }

    fn real_t2_journey(merger: bool) {
        let (mut lab, plan) = real_lab(
            "ALFARS_TEST_LGBM_COMPLETE_CONFIG",
            "ALFARS_TEST_LGBM_COMPLETE_PLAN",
        );
        let selection = lab
            .select_lgbm_factors(&plan.plan_id, 2, 0.70, 16 * 1024 * 1024 * 1024)
            .unwrap();
        check_real_t2(
            &mut lab,
            &super::super::ResearchSelection::Admitted(Box::new(selection)),
            merger,
        );
    }

    #[test]
    #[ignore = "requires genuine planned catalog via ALFARS_TEST_LGBM_CATALOG_CONFIG and PLAN"]
    fn strat_catalog_t2_real() {
        let (mut lab, plan) = real_lab(
            "ALFARS_TEST_LGBM_CATALOG_CONFIG",
            "ALFARS_TEST_LGBM_CATALOG_PLAN",
        );
        let selection = lab
            .select_lgbm_catalog(&plan.plan_id, 0.70, 8 * 1024 * 1024 * 1024)
            .unwrap();
        assert_eq!(selection.summary().pool.len(), plan.definition_ids.len());
        let origin = super::super::ResearchSelection::Catalog(Box::new(selection));
        check_real_t2(&mut lab, &origin, false);
        check_real_t2(&mut lab, &origin, true);
    }

    #[test]
    #[ignore = "requires genuine six-factor catalog via ALFARS_TEST_FACTOR_BENCHMARK_CONFIG, PLAN and SELECTION"]
    fn strat_factor_benchmarks_real() {
        use alfars_core::time::Date;
        let (mut lab, plan) = real_lab(
            "ALFARS_TEST_FACTOR_BENCHMARK_CONFIG",
            "ALFARS_TEST_FACTOR_BENCHMARK_PLAN",
        );
        let selection: serde_json::Value = serde_json::from_slice(
            &std::fs::read(std::env::var_os("ALFARS_TEST_FACTOR_BENCHMARK_SELECTION").unwrap())
                .unwrap(),
        )
        .unwrap();
        assert_eq!(selection["plan_id"], plan.plan_id);
        assert_eq!(selection["library_version"], plan.library_version);
        let ids = selection["selected"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["definition_id"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        assert_eq!(ids.len(), 6);
        let fit = DateRange::new(
            Date::from_civil(2019, 10, 8).unwrap(),
            Date::from_civil(2019, 12, 31).unwrap(),
        )
        .unwrap();
        let inference = DateRange::new(
            Date::from_civil(2020, 1, 2).unwrap(),
            Date::from_civil(2020, 1, 17).unwrap(),
        )
        .unwrap();
        let cap = 4 * 1024 * 1024 * 1024;
        let pair = lab
            .research_factor_benchmarks(&plan.plan_id, &ids, fit, inference, 6, cap)
            .unwrap();
        assert_eq!(
            pair.equal_weight().baseline().signal.rows,
            pair.ic_weighted().baseline().signal.rows
        );
        assert_eq!(
            pair.equal_weight().baseline().signal.instruments,
            pair.ic_weighted().baseline().signal.instruments
        );
        assert_eq!(pair.equal_weight().label(), pair.ic_weighted().label());
        for score in [pair.equal_weight(), pair.ic_weighted()] {
            let signal = &score.baseline().signal;
            let labels = &score.label().panel;
            assert_eq!(labels.dates, signal.rows);
            assert_eq!(labels.instruments, signal.instruments);
            assert_eq!(labels.values.len(), signal.values.len());
            assert_eq!(labels.missing.len(), signal.missing.len());
            assert!(
                labels
                    .values
                    .iter()
                    .flatten()
                    .any(|value| value.is_finite())
            );
            assert!(
                score
                    .values()
                    .iter()
                    .zip(score.missing())
                    .all(|(value, missing)| value.is_finite() == missing.is_none())
            );
            assert_eq!(score.summary()["windows"].as_array().unwrap().len(), 2);
            let observed_ids = score.summary()["roster"]["selected"]
                .as_array()
                .unwrap()
                .iter()
                .map(|entry| entry["definition_id"].as_str().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(
                observed_ids,
                ids.iter().map(String::as_str).collect::<Vec<_>>()
            );
            // The replay invokes the shared genuine trade/position arithmetic audit.
            let result = lab
                .backtest_factor_benchmark_interval(score, cap, false)
                .unwrap();
            assert_eq!(result.dates.len(), 13);
            assert_eq!(result.dates[0], TradingDate::from(fit.end()));
            assert_eq!(
                *result.dates.last().unwrap(),
                TradingDate::from(inference.end())
            );
            assert_eq!(result.nav[0], 1.0);
            assert_eq!(result.gross_nav[0], 1.0);
            assert_eq!(result.benchmark_nav[0], 1.0);
            let book = result.summary["booksize"].as_f64().unwrap();
            let (mut gross, mut costs) = (0.0, 0.0);
            for t in 0..result.dates.len() {
                gross += result.gross_pnl[t] / book;
                costs += (result.commission[t] + result.slippage[t]) / book;
                assert_eq!(result.gross_nav[t], 1.0 + gross);
                assert!((result.gross_nav[t] - result.nav[t] - costs).abs() <= 1e-12);
            }
            println!(
                "REAL_FACTOR_BENCHMARK method={} dates={} features={} gross_nav_verified=true",
                score.summary()["method"],
                result.dates.len(),
                ids.len()
            );
        }
    }

    #[test]
    #[ignore = "requires retained genuine eight-tree scores via ALFARS_TEST_LGBM_TIED_SCORES"]
    fn strat_catalog_tied_scores_real() {
        let witness: serde_json::Value = serde_json::from_slice(
            &std::fs::read(std::env::var_os("ALFARS_TEST_LGBM_TIED_SCORES").unwrap()).unwrap(),
        )
        .unwrap();
        let plan: serde_json::Value = serde_json::from_slice(
            &std::fs::read(std::env::var_os("ALFARS_TEST_LGBM_CATALOG_PLAN").unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(witness["plan_id"], plan["plan_id"]);
        assert_eq!(witness["library_version"], plan["library_version"]);
        assert_eq!(witness["cadence_days"], 6);
        assert_eq!(witness["n_estimators"], 8);
        let days = witness["daily"].as_array().unwrap();
        assert_eq!(days.len(), 38);
        assert_eq!(days[0]["date"], "2025-02-05");
        assert_eq!(days[37]["date"], "2025-03-28");
        for day in days {
            // Expand the actually observed score groups, not invented scores.
            // Omitted nonmember cells have None labels and do not change ranks.
            let mut scores = Vec::new();
            for group in day["score_groups"].as_array().unwrap() {
                let score = group["value"].as_f64().unwrap();
                let count = group["count"].as_u64().unwrap() as usize;
                assert!(score.is_finite() && count > 0);
                scores.extend(std::iter::repeat_n(Some(score), count));
            }
            assert_eq!(
                scores.len(),
                day["finite_nonmissing"].as_u64().unwrap() as usize
            );
            let labels = alfars_expr::kernels::cs::cs_qcut(&scores, 5).unwrap();
            let mut occupied = [0_usize; 5];
            for label in labels {
                occupied[label.unwrap() as usize] += 1;
            }
            let scipy = day["bin_occupancy"]
                .as_array()
                .unwrap()
                .iter()
                .map(|count| count.as_u64().unwrap() as usize)
                .collect::<Vec<_>>();
            assert_eq!(occupied.as_slice(), scipy);
            assert!(occupied.contains(&0));
        }
        println!("REAL_CATALOG_TIED_SCORES dates=38 complete_dates=0 native_bins_equal_scipy=true");
    }

    fn real_lab(
        config_env: &str,
        plan_env: &str,
    ) -> (AlfarsLab, crate::legacy::factor_warehouse::OnboardingPlan) {
        use alfars_audit::{AuditEngine, SignerHandle};
        use alfars_core::ids::StorageHandle;
        use alfars_core::time::{SystemClock, Timestamp};
        use alfars_persistence::PersistenceStore;
        let config = std::path::PathBuf::from(std::env::var_os(config_env).unwrap());
        let plan: crate::legacy::factor_warehouse::OnboardingPlan =
            serde_json::from_slice(&std::fs::read(std::env::var_os(plan_env).unwrap()).unwrap())
                .unwrap();
        let clock = Box::new(SystemClock::new());
        let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(0));
        let mut lab = AlfarsLab::new(
            clock,
            PersistenceStore::new(StorageHandle(0), "real-lgbm-t2".into()),
            audit,
        );
        let env = alfars_data::from_config(&config).unwrap();
        lab.bind_profile(&env.scope, None);
        lab.bind_data_env(env);
        let (warehouse, profile) =
            crate::legacy::factor_warehouse::load_factor_warehouse_config(&config)
                .unwrap()
                .unwrap();
        lab.bind_factor_warehouse(warehouse, profile).unwrap();
        let cutoff = chrono::NaiveDate::from_ymd_opt(2026, 9, 27)
            .unwrap()
            .and_hms_opt(0, 0, 0)
            .unwrap()
            .and_utc()
            .timestamp_micros();
        lab.set_cutoff(Timestamp::from_micros(cutoff.try_into().unwrap()))
            .unwrap();
        (lab, plan)
    }

    fn check_real_t2(
        lab: &mut AlfarsLab,
        selection: &super::super::ResearchSelection,
        merger: bool,
    ) {
        use alfars_core::time::Date;
        let cap = 16 * 1024 * 1024 * 1024;
        assert!(
            selection.count() >= 2,
            "real selection has fewer than two decorrelated features"
        );
        let window = |a: (i32, u8, u8), b: (i32, u8, u8)| {
            DateRange::new(
                Date::from_civil(a.0, a.1, a.2).unwrap(),
                Date::from_civil(b.0, b.1, b.2).unwrap(),
            )
            .unwrap()
        };
        let fit = if merger {
            window((2024, 10, 8), (2025, 1, 27))
        } else {
            window((2019, 10, 8), (2019, 12, 31))
        };
        let inference = if merger {
            window((2025, 2, 5), (2025, 3, 28))
        } else {
            window((2020, 1, 2), (2020, 1, 17))
        };
        // Preserve the admitted regressions and the short 2020 catalog oracle.
        // The 2025 catalog anchor uses the declared full-strategy preset;
        // its genuine eight-tree ties are a separate rejection anchor.
        let (cadence, trees) =
            if merger && matches!(selection, super::super::ResearchSelection::Catalog(_)) {
                (25, 64)
            } else {
                (6, 8)
            };
        let model = match selection {
            super::super::ResearchSelection::Admitted(value) => {
                lab.research_lgbm_library(value, fit, inference, cadence, trees, cap)
            }
            super::super::ResearchSelection::Catalog(value) => {
                lab.research_lgbm_catalog(value, fit, inference, cadence, trees, cap)
            }
            super::super::ResearchSelection::CatalogRoster(_) => {
                panic!("benchmark rosters use the sealed benchmark producer")
            }
        }
        .unwrap();
        let result = lab.backtest_lgbm_research(&model, cap).unwrap();
        if merger {
            for day in [4, 17] {
                let expected = Date::from_civil(2025, 3, day).unwrap();
                assert!(
                    result
                        .dates
                        .iter()
                        .any(|date| *date == TradingDate::from(expected))
                );
            }
        }
        assert_eq!(result.nav[0], 1.0);
        assert_eq!(result.benchmark_nav[0], 1.0);
        assert_eq!(result.excess[0], 0.0);
    }
}
