use std::collections::HashMap;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDateTime, PyModule, PyTuple};

use alfars_core::time::{DateRange, Duration, Timestamp};
use alfars_lab::{RetryPolicy, TaskId, TaskKind, TaskSpec};

use super::factor::PyBacktestReport;
use super::tasks::PyTaskSpec;

use super::conversions::*;

#[pyclass(name = "Book", from_py_object)]
#[derive(Clone)]
pub struct PyBook {
    pub(super) inner: PyBookInner,
}

#[derive(Clone)]
pub(super) enum PyBookInner {
    Legacy(alfars_lab::records::BookRecord),
    Neutral {
        book: alfars_book::Book,
        opt_run_id: alfars_contracts::domain_ids::opt::OptRunId,
    },
}

#[pymethods]
impl PyBook {
    #[getter]
    fn fingerprint(&self) -> String {
        match &self.inner {
            PyBookInner::Legacy(value) => value.fingerprint.clone(),
            PyBookInner::Neutral { book, .. } => book.fingerprint().to_string(),
        }
    }
    #[getter]
    fn weights_artifact(&self) -> String {
        match &self.inner {
            PyBookInner::Legacy(value) => value.weights_artifact.clone(),
            PyBookInner::Neutral { book, .. } => book.weights_artifact().to_string(),
        }
    }
    #[getter]
    fn assets(&self) -> Vec<u64> {
        match &self.inner {
            PyBookInner::Legacy(value) => value.assets.clone(),
            PyBookInner::Neutral { book, .. } => book
                .assets()
                .iter()
                .copied()
                .map(alfars_core::ids::InstrumentId::as_u64)
                .collect(),
        }
    }
    #[getter]
    fn opt_run_id(&self) -> PyResult<String> {
        match &self.inner {
            PyBookInner::Neutral { opt_run_id, .. } => Ok(opt_run_id.as_str().to_string()),
            PyBookInner::Legacy(_) => Err(PyValueError::new_err(
                "legacy/hand-constructed Book has no committed OptRun owner",
            )),
        }
    }
    fn __repr__(&self) -> String {
        let fp = self.fingerprint();
        let short_fp = &fp[..fp.len().min(12)];
        let wa = self.weights_artifact();
        let short_wa = &wa[..wa.len().min(12)];
        let n_assets = match &self.inner {
            PyBookInner::Legacy(value) => value.assets.len(),
            PyBookInner::Neutral { book, .. } => book.assets().len(),
        };
        format!(
            "Book(n_assets={n_assets}, fingerprint='{short_fp}', weights_artifact='{short_wa}')"
        )
    }
}

#[pyclass(name = "PortfolioSleeve", from_py_object)]
#[derive(Clone)]
pub struct PyPortfolioSleeve {
    pub(super) inner: alfars_portfolio::legacy::t4::PortfolioSleeveInput,
}

#[pymethods]
impl PyPortfolioSleeve {
    #[new]
    fn new(name: String, books: Vec<PyBook>) -> PyResult<Self> {
        let mut ordered_opt_runs = Vec::with_capacity(books.len());
        for book in books {
            match book.inner {
                PyBookInner::Neutral { opt_run_id, .. } => ordered_opt_runs.push(opt_run_id),
                PyBookInner::Legacy(_) => {
                    return Err(PyValueError::new_err(
                        "PortfolioSleeve accepts only owner-backed OptRun.book values",
                    ));
                }
            }
        }
        Ok(Self {
            inner: alfars_portfolio::legacy::t4::PortfolioSleeveInput::new(name, ordered_opt_runs)
                .map_err(portfolio_err)?,
        })
    }
}

#[pyclass(name = "PortfolioReconstructionSegment", from_py_object)]
#[derive(Clone)]
pub struct PyPortfolioReconstructionSegment {
    pub(super) inner: alfars_portfolio::legacy::t4::PortfolioReconstructionSegmentDecl,
}

#[pymethods]
impl PyPortfolioReconstructionSegment {
    #[new]
    fn new(window: &Bound<'_, PyTuple>, mode: String) -> PyResult<Self> {
        if window.len() != 2 {
            return Err(PyValueError::new_err(
                "window must contain exactly two endpoints",
            ));
        }
        let window = DateRange::new(
            date_from_py(&window.get_item(0)?)?,
            date_from_py(&window.get_item(1)?)?,
        )
        .ok_or_else(|| PyValueError::new_err("window start must not exceed end"))?;
        let reconstruction = match mode.as_str() {
            "depth_snapshot_10" => {
                alfars_portfolio::legacy::t4::PortfolioBookReconstructionDecl::DepthSnapshot10
            }
            "incremental_l2" => {
                alfars_portfolio::legacy::t4::PortfolioBookReconstructionDecl::IncrementalL2
            }
            _ => {
                return Err(PyValueError::new_err(
                    "mode must be 'depth_snapshot_10' or 'incremental_l2'",
                ));
            }
        };
        Ok(Self {
            inner: alfars_portfolio::legacy::t4::PortfolioReconstructionSegmentDecl::new(
                window,
                reconstruction,
            )
            .map_err(portfolio_err)?,
        })
    }
}

#[pyclass(name = "PortfolioMatchingConfig", from_py_object)]
#[derive(Clone)]
pub struct PyPortfolioMatchingConfig {
    pub(super) inner: alfars_executor::MatchingDecl,
}

#[pymethods]
impl PyPortfolioMatchingConfig {
    #[new]
    #[pyo3(signature = (*, participation_ratio, deadline_policy, auction_phases, continuous_sessions))]
    fn new(
        participation_ratio: f64,
        deadline_policy: String,
        auction_phases: Vec<String>,
        continuous_sessions: Vec<(u32, u32)>,
    ) -> PyResult<Self> {
        if !participation_ratio.is_finite()
            || !(0.0 < participation_ratio && participation_ratio <= 1.0)
        {
            return Err(PyValueError::new_err(
                "participation_ratio must be finite and in (0, 1]",
            ));
        }
        let deadline_policy = match deadline_policy.as_str() {
            "carry" => alfars_executor::DeadlinePolicy::Carry,
            "cancel" => alfars_executor::DeadlinePolicy::Cancel,
            "expire" => alfars_executor::DeadlinePolicy::Expire,
            _ => {
                return Err(PyValueError::new_err(
                    "deadline_policy must be 'carry', 'cancel', or 'expire'",
                ));
            }
        };

        let mut phases = Vec::with_capacity(auction_phases.len());
        let mut saw_open = false;
        let mut saw_close = false;
        for phase in auction_phases {
            match phase.as_str() {
                "open" if !saw_open => {
                    saw_open = true;
                    phases.push(alfars_executor::AuctionPhase::OpenAuction);
                }
                "close" if !saw_close => {
                    saw_close = true;
                    phases.push(alfars_executor::AuctionPhase::CloseAuction);
                }
                "open" | "close" => {
                    return Err(PyValueError::new_err(
                        "auction_phases must not contain duplicates",
                    ));
                }
                _ => {
                    return Err(PyValueError::new_err(
                        "auction_phases accepts only 'open' and 'close'",
                    ));
                }
            }
        }
        let auction_inclusion = if phases.is_empty() {
            alfars_executor::AuctionDecl::Exclude
        } else {
            alfars_executor::AuctionDecl::Include { phases }
        };

        if continuous_sessions.is_empty() {
            return Err(PyValueError::new_err(
                "continuous_sessions must be non-empty",
            ));
        }
        let mut continuous = Vec::with_capacity(continuous_sessions.len());
        for (index, (start, end)) in continuous_sessions.into_iter().enumerate() {
            if start > alfars_executor::matching::LocalTimeOfDay::MAX_MS_OF_DAY
                || end > alfars_executor::matching::LocalTimeOfDay::MAX_MS_OF_DAY
                || start >= end
            {
                return Err(PyValueError::new_err(format!(
                    "continuous_sessions[{index}] must be an increasing local-ms interval"
                )));
            }
            if continuous.last().is_some_and(
                |(_, previous_end): &(
                    alfars_executor::matching::LocalTimeOfDay,
                    alfars_executor::matching::LocalTimeOfDay,
                )| previous_end.0 >= start,
            ) {
                return Err(PyValueError::new_err(
                    "continuous_sessions must be sorted and disjoint",
                ));
            }
            continuous.push((
                alfars_executor::matching::LocalTimeOfDay(start),
                alfars_executor::matching::LocalTimeOfDay(end),
            ));
        }

        Ok(Self {
            inner: alfars_executor::MatchingDecl {
                mode: alfars_executor::MatchMode::TickLob,
                participation: alfars_executor::ParticipationDecl::Clamp {
                    max_ratio: participation_ratio,
                },
                limit_move: alfars_executor::LimitMoveDecl::Enabled,
                auction_inclusion,
                reopening_assumption: alfars_executor::ReopeningDecl::ContinuousFromFirstTrade,
                zero_share_policy: alfars_executor::ZeroSharePolicy::RoundToBoardLot,
                trigger_semantics: alfars_executor::TriggerSemanticsDecl {
                    trigger_separate_from_fill: true,
                },
                deadline_policy,
                queueing: alfars_executor::QueueingDecl::Fifo,
                cross_book: alfars_executor::CrossBookDecl::SelfCrossGuard,
                bar_path: alfars_executor::BarPathDecl::BarClose,
                block_basket: alfars_executor::BlockBasketDecl::Exclude,
                sessions: alfars_executor::matching::SessionDecl {
                    market: "CN".to_string(),
                    continuous,
                },
            },
        })
    }
}

pub(super) fn portfolio_execution_model(
    execution_benchmark: &str,
    sizing_policy: &str,
    benchmark_window: Option<(u32, u32)>,
) -> PyResult<alfars_executor::OrderExecutionModel> {
    let window = |name: &str| -> PyResult<(
        alfars_executor::LocalTimeOfDay,
        alfars_executor::LocalTimeOfDay,
    )> {
        let (start, end) = benchmark_window.ok_or_else(|| {
            PyValueError::new_err(format!("benchmark_window is required for {name}"))
        })?;
        if start > alfars_executor::matching::LocalTimeOfDay::MAX_MS_OF_DAY
            || end > alfars_executor::matching::LocalTimeOfDay::MAX_MS_OF_DAY
            || start >= end
        {
            return Err(PyValueError::new_err(
                "benchmark_window must be an increasing local-ms interval",
            ));
        }
        const MILLIS_PER_DAY: f64 = 86_400_000.0;
        Ok((
            alfars_executor::LocalTimeOfDay(f64::from(start) / MILLIS_PER_DAY),
            alfars_executor::LocalTimeOfDay(f64::from(end) / MILLIS_PER_DAY),
        ))
    };
    let benchmark = match execution_benchmark {
        "canonical_daily_vwap" => {
            if benchmark_window.is_some() {
                return Err(PyValueError::new_err(
                    "benchmark_window must be None for canonical_daily_vwap",
                ));
            }
            alfars_executor::ExecutionBenchmark::CanonicalDailyVwap
        }
        "open" => {
            if benchmark_window.is_some() {
                return Err(PyValueError::new_err(
                    "benchmark_window must be None for open",
                ));
            }
            alfars_executor::ExecutionBenchmark::Open
        }
        "close" => {
            if benchmark_window.is_some() {
                return Err(PyValueError::new_err(
                    "benchmark_window must be None for close",
                ));
            }
            alfars_executor::ExecutionBenchmark::Close
        }
        "vwap" => {
            let (start, end) = window("vwap")?;
            alfars_executor::ExecutionBenchmark::Vwap { start, end }
        }
        "twap" => {
            let (start, end) = window("twap")?;
            alfars_executor::ExecutionBenchmark::Twap { start, end }
        }
        _ => {
            return Err(PyValueError::new_err(
                "execution_benchmark must be 'canonical_daily_vwap', 'open', 'close', 'vwap', or 'twap'",
            ));
        }
    };
    let sizing = match sizing_policy {
        "fixed_at_decision" => alfars_executor::SizingPolicy::FixedAtDecision,
        "continuous_sizing" => alfars_executor::SizingPolicy::ContinuousSizing,
        _ => {
            return Err(PyValueError::new_err(
                "sizing_policy must be 'fixed_at_decision' or 'continuous_sizing'",
            ));
        }
    };
    let model = alfars_executor::OrderExecutionModel { benchmark, sizing };
    model
        .validate()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(model)
}

#[pyclass(name = "PortfolioConfig", from_py_object)]
#[derive(Clone)]
pub struct PyPortfolioConfig {
    pub(super) inner: alfars_portfolio::legacy::t4::PortfolioRunRequest,
}

#[pymethods]
impl PyPortfolioConfig {
    #[new]
    #[pyo3(signature = (sleeves, *, allocation, window, research_cutoff, market_dataset, tick_dataset, rule_catalog, reconstruction_segments, matching, execution_benchmark, sizing_policy, sizing_source, benchmark_window, initial_cash, commission_rate, minimum_commission, fixed_fee_per_order, sell_stamp_rate, max_sleeves, max_input_books, max_rebalance_dates, max_assets, max_target_cells, max_reconstruction_segments, max_market_events, max_event_chunks, max_events_per_chunk, max_book_levels, max_reconciliation_snapshots, max_mark_sessions, max_mark_cells, max_release_schedule_cells, max_orders, max_fills, max_dependency_edges, max_artifact_bytes, max_task_allocation_bytes))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        sleeves: Vec<PyPortfolioSleeve>,
        allocation: &Bound<'_, PyAny>,
        window: &Bound<'_, PyTuple>,
        research_cutoff: &Bound<'_, PyAny>,
        market_dataset: String,
        tick_dataset: String,
        rule_catalog: String,
        reconstruction_segments: Vec<PyPortfolioReconstructionSegment>,
        matching: PyPortfolioMatchingConfig,
        execution_benchmark: String,
        sizing_policy: String,
        sizing_source: String,
        benchmark_window: Option<(u32, u32)>,
        initial_cash: f64,
        commission_rate: f64,
        minimum_commission: f64,
        fixed_fee_per_order: f64,
        sell_stamp_rate: f64,
        max_sleeves: usize,
        max_input_books: usize,
        max_rebalance_dates: usize,
        max_assets: usize,
        max_target_cells: usize,
        max_reconstruction_segments: usize,
        max_market_events: usize,
        max_event_chunks: usize,
        max_events_per_chunk: usize,
        max_book_levels: usize,
        max_reconciliation_snapshots: usize,
        max_mark_sessions: usize,
        max_mark_cells: usize,
        max_release_schedule_cells: usize,
        max_orders: usize,
        max_fills: usize,
        max_dependency_edges: usize,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> PyResult<Self> {
        if window.len() != 2 {
            return Err(PyValueError::new_err(
                "window must contain exactly two endpoints",
            ));
        }
        let window = DateRange::new(
            date_from_py(&window.get_item(0)?)?,
            date_from_py(&window.get_item(1)?)?,
        )
        .ok_or_else(|| PyValueError::new_err("window start must not exceed end"))?;
        let research_cutoff =
            if research_cutoff.extract::<u64>().is_ok() || research_cutoff.hasattr("timestamp")? {
                ts_from_py(research_cutoff)?
            } else {
                let date = date_from_py(research_cutoff)?;
                let micros = u64::from(date.days())
                    .checked_add(1)
                    .and_then(|days| days.checked_mul(86_400_000_000))
                    .and_then(|next| next.checked_sub(1))
                    .ok_or_else(|| PyValueError::new_err("research_cutoff date overflows"))?;
                Timestamp::from_micros(micros)
            };
        let allocation = match allocation.extract::<String>() {
            Ok(value) if value == "equal" => {
                alfars_portfolio::legacy::t4::PortfolioAllocationDecl::Equal
            }
            Ok(_) => {
                return Err(PyValueError::new_err(
                    "allocation string must be exactly 'equal'",
                ));
            }
            Err(_) => alfars_portfolio::legacy::t4::PortfolioAllocationDecl::Fixed {
                weights: allocation.extract::<Vec<f64>>().map_err(|_| {
                    PyTypeError::new_err("allocation must be 'equal' or a sequence of floats")
                })?,
            },
        };
        let data = alfars_portfolio::legacy::t4::PortfolioMarketDataDecl::new(
            market_dataset,
            tick_dataset,
            rule_catalog,
            reconstruction_segments
                .into_iter()
                .map(|segment| segment.inner)
                .collect(),
        )
        .map_err(portfolio_err)?;
        let sizing_source = match sizing_source.as_str() {
            "previous_session_close_v1" => {
                alfars_portfolio::legacy::t4::PortfolioSizingSourceDecl::PreviousSessionCloseV1
            }
            "historical_replay_benchmark_v1" => {
                alfars_portfolio::legacy::t4::PortfolioSizingSourceDecl::HistoricalReplayBenchmarkV1
            }
            _ => {
                return Err(PyValueError::new_err(
                    "sizing_source must be 'previous_session_close_v1' or 'historical_replay_benchmark_v1'",
                ));
            }
        };
        let execution_model =
            portfolio_execution_model(&execution_benchmark, &sizing_policy, benchmark_window)?;
        let cost = alfars_portfolio::legacy::t4::PortfolioCostDecl::new(
            commission_rate,
            minimum_commission,
            fixed_fee_per_order,
            sell_stamp_rate,
        )
        .map_err(portfolio_err)?;
        let execution = alfars_portfolio::legacy::t4::PortfolioT4Decl::historical_cn_v1(
            matching.inner,
            execution_model,
            sizing_source,
            alfars_portfolio::legacy::t4::PortfolioMarkPolicy::LastTradeOrObservedAuctionThenPreviousCloseV1,
            cost,
            initial_cash,
        )
        .map_err(portfolio_err)?;
        let inner = alfars_portfolio::legacy::t4::PortfolioRunRequest::new(
            sleeves.into_iter().map(|sleeve| sleeve.inner).collect(),
            allocation,
            window,
            research_cutoff,
            data,
            execution,
            alfars_portfolio::legacy::t4::PortfolioRunLimits {
                max_sleeves,
                max_input_books,
                max_rebalance_dates,
                max_assets,
                max_target_cells,
                max_reconstruction_segments,
                max_market_events,
                max_event_chunks,
                max_events_per_chunk,
                max_book_levels,
                max_reconciliation_snapshots,
                max_mark_sessions,
                max_mark_cells,
                max_release_schedule_cells,
                max_orders,
                max_fills,
                max_dependency_edges,
                max_artifact_bytes,
                max_task_allocation_bytes,
            },
        )
        .map_err(portfolio_err)?;
        Ok(Self { inner })
    }

    fn to_spec(&self) -> PyResult<PyTaskSpec> {
        let request_fingerprint = self
            .inner
            .deterministic_fingerprint()
            .map_err(portfolio_err)?;
        let input = alfars_lab::encode_portfolio_request_envelope(&self.inner).map_err(lab_err)?;
        Ok(PyTaskSpec {
            inner: TaskSpec {
                id: TaskId::new(format!("portfolio-{request_fingerprint}")),
                kind: TaskKind::PortfolioRun,
                inputs: vec![input],
                outputs: vec![format!("portfolio-result:{request_fingerprint}")],
                retry: RetryPolicy {
                    error_class: alfars_lab::ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: Duration::from_micros(0),
                },
                depends_on: vec![],
            },
        })
    }
}

pub(super) fn portfolio_side_name(side: alfars_portfolio::OrderSide) -> &'static str {
    match side {
        alfars_portfolio::OrderSide::Buy => "buy",
        alfars_portfolio::OrderSide::Sell => "sell",
    }
}

pub(super) fn portfolio_disposition_name(
    disposition: &alfars_portfolio::legacy::t4::PortfolioOrderDisposition,
) -> &'static str {
    match disposition {
        alfars_portfolio::legacy::t4::PortfolioOrderDisposition::Pending => "pending",
        alfars_portfolio::legacy::t4::PortfolioOrderDisposition::Filled => "filled",
        alfars_portfolio::legacy::t4::PortfolioOrderDisposition::PartiallyFilled { .. } => {
            "partially_filled"
        }
        alfars_portfolio::legacy::t4::PortfolioOrderDisposition::Canceled { .. } => "canceled",
        alfars_portfolio::legacy::t4::PortfolioOrderDisposition::Expired => "expired",
        alfars_portfolio::legacy::t4::PortfolioOrderDisposition::Replaced { .. } => "replaced",
        alfars_portfolio::legacy::t4::PortfolioOrderDisposition::Rejected { .. } => "rejected",
    }
}

#[pyclass(name = "PortfolioOrder", from_py_object)]
#[derive(Clone)]
pub struct PyPortfolioOrder {
    pub(super) inner: alfars_portfolio::legacy::t4::PortfolioOrderRecord,
    pub(super) filled_quantity: u64,
}

#[pymethods]
impl PyPortfolioOrder {
    #[getter]
    fn id(&self) -> String {
        self.inner.order_id().as_str().to_string()
    }

    #[getter]
    fn target_id(&self) -> String {
        self.inner.target_id().as_str().to_string()
    }

    #[getter]
    fn date_binding_fingerprint(&self) -> String {
        self.inner.date_binding_fingerprint().to_string()
    }

    #[getter]
    fn parent_ordinal(&self) -> u32 {
        self.inner.parent_ordinal()
    }

    #[getter]
    fn child_ordinal(&self) -> u32 {
        self.inner.child_ordinal()
    }

    #[getter]
    fn instrument(&self) -> u64 {
        self.inner.instrument().as_u64()
    }

    #[getter]
    fn side(&self) -> &'static str {
        portfolio_side_name(self.inner.side())
    }

    #[getter]
    fn disposition(&self) -> &'static str {
        portfolio_disposition_name(self.inner.disposition())
    }

    #[getter]
    fn requested_quantity(&self) -> u64 {
        self.inner.requested_quantity()
    }

    #[getter]
    fn released_quantity(&self) -> u64 {
        self.inner.released_quantity()
    }

    #[getter]
    fn filled_quantity(&self) -> u64 {
        self.filled_quantity
    }

    #[getter]
    fn terminal_residual(&self) -> PyResult<u64> {
        self.inner
            .terminal_residual(self.filled_quantity)
            .map_err(portfolio_err)
    }

    #[getter]
    fn submitted_at<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDateTime>> {
        timestamp_to_py(py, self.inner.submitted_at())
    }

    #[getter]
    fn deadline_at<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDateTime>> {
        timestamp_to_py(py, self.inner.deadline_at())
    }

    #[getter]
    fn deterministic_fingerprint(&self) -> String {
        self.inner.deterministic_fingerprint().to_string()
    }
}

#[pyclass(name = "PortfolioFill", from_py_object)]
#[derive(Clone)]
pub struct PyPortfolioFill {
    pub(super) inner: alfars_portfolio::legacy::t4::PortfolioFillRecord,
}

#[pymethods]
impl PyPortfolioFill {
    #[getter]
    fn id(&self) -> String {
        self.inner.fill_id().as_str().to_string()
    }

    #[getter]
    fn order_id(&self) -> String {
        self.inner.order_id().as_str().to_string()
    }

    #[getter]
    fn event_fingerprint(&self) -> String {
        self.inner.event_fingerprint().to_string()
    }

    #[getter]
    fn instrument(&self) -> u64 {
        self.inner.instrument().as_u64()
    }

    #[getter]
    fn side(&self) -> &'static str {
        portfolio_side_name(self.inner.side())
    }

    #[getter]
    fn quantity(&self) -> u64 {
        self.inner.quantity()
    }

    #[getter]
    fn price_ticks(&self) -> i64 {
        self.inner.price_ticks()
    }

    #[getter]
    fn fee_cny(&self) -> f64 {
        self.inner.fee_cny()
    }

    #[getter]
    fn at<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDateTime>> {
        timestamp_to_py(py, self.inner.at())
    }

    #[getter]
    fn deterministic_fingerprint(&self) -> String {
        self.inner.deterministic_fingerprint().to_string()
    }
}

#[pyclass(name = "PortfolioDailySnapshot", from_py_object)]
#[derive(Clone)]
pub struct PyPortfolioDailySnapshot {
    pub(super) inner: alfars_portfolio::legacy::t4::PortfolioDailySnapshot,
}

#[pymethods]
impl PyPortfolioDailySnapshot {
    #[getter]
    fn date<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDateTime>> {
        trading_date_time_to_py(py, self.inner.date())
    }

    #[getter]
    fn cash_cny(&self) -> f64 {
        self.inner.cash_cny()
    }

    #[getter]
    fn nav_cny(&self) -> f64 {
        self.inner.nav_cny()
    }

    #[getter]
    fn positions(&self) -> Vec<(u64, u64)> {
        self.inner
            .positions()
            .iter()
            .map(|(instrument, quantity)| (instrument.as_u64(), *quantity))
            .collect()
    }

    #[getter]
    fn available_positions(&self) -> Vec<(u64, u64)> {
        self.inner
            .available_positions()
            .iter()
            .map(|(instrument, quantity)| (instrument.as_u64(), *quantity))
            .collect()
    }

    #[getter]
    fn pending_order_ids(&self) -> Vec<String> {
        self.inner
            .pending_order_ids()
            .iter()
            .map(|order_id| order_id.as_str().to_string())
            .collect()
    }

    #[getter]
    fn deterministic_fingerprint(&self) -> String {
        self.inner.deterministic_fingerprint().to_string()
    }
}

#[pyclass(name = "Portfolio", from_py_object)]
#[derive(Clone)]
pub struct PyPortfolio {
    pub(super) inner: alfars_portfolio::legacy::t4::PortfolioRunRecord,
}

#[pymethods]
impl PyPortfolio {
    #[getter]
    fn id(&self) -> String {
        self.inner.id().as_str().to_string()
    }

    #[getter]
    fn target_id(&self) -> String {
        self.inner.target_id().as_str().to_string()
    }

    #[getter]
    fn execution_id(&self) -> String {
        self.inner.execution_id().as_str().to_string()
    }

    #[getter]
    fn dates<'py>(&self, py: Python<'py>) -> PyResult<Vec<Py<PyDateTime>>> {
        self.inner
            .dates()
            .map(|dates| {
                dates
                    .iter()
                    .map(|timestamp| Ok(timestamp_to_py(py, *timestamp)?.unbind()))
                    .collect()
            })
            .ok_or_else(|| PyRuntimeError::new_err("Portfolio result is not hydrated"))
            .and_then(|dates| dates)
    }

    #[getter]
    fn assets(&self) -> PyResult<Vec<u64>> {
        self.inner
            .assets()
            .map(|assets| {
                assets
                    .iter()
                    .copied()
                    .map(alfars_core::ids::InstrumentId::as_u64)
                    .collect()
            })
            .ok_or_else(|| PyRuntimeError::new_err("Portfolio result is not hydrated"))
    }

    #[getter]
    fn target_weights(&self) -> PyResult<Vec<f64>> {
        self.inner
            .target_weights()
            .map(<[f64]>::to_vec)
            .ok_or_else(|| PyRuntimeError::new_err("Portfolio result is not hydrated"))
    }

    #[getter]
    fn orders(&self) -> PyResult<Vec<PyPortfolioOrder>> {
        let fills = self
            .inner
            .fills()
            .ok_or_else(|| PyRuntimeError::new_err("Portfolio result is not hydrated"))?;
        let mut filled_by_order: HashMap<&str, u64> = HashMap::new();
        for fill in fills {
            let quantity = filled_by_order.entry(fill.order_id().as_str()).or_default();
            *quantity = quantity
                .checked_add(fill.quantity())
                .ok_or_else(|| PyRuntimeError::new_err("Portfolio fill quantity overflow"))?;
        }
        self.inner
            .orders()
            .ok_or_else(|| PyRuntimeError::new_err("Portfolio result is not hydrated"))
            .map(|orders| {
                orders
                    .iter()
                    .cloned()
                    .map(|inner| {
                        let filled_quantity = filled_by_order
                            .get(inner.order_id().as_str())
                            .copied()
                            .unwrap_or(0);
                        PyPortfolioOrder {
                            inner,
                            filled_quantity,
                        }
                    })
                    .collect()
            })
    }

    #[getter]
    fn fills(&self) -> PyResult<Vec<PyPortfolioFill>> {
        self.inner
            .fills()
            .map(|fills| {
                fills
                    .iter()
                    .cloned()
                    .map(|inner| PyPortfolioFill { inner })
                    .collect()
            })
            .ok_or_else(|| PyRuntimeError::new_err("Portfolio result is not hydrated"))
    }

    #[getter]
    fn daily(&self) -> PyResult<Vec<PyPortfolioDailySnapshot>> {
        self.inner
            .daily()
            .map(|daily| {
                daily
                    .iter()
                    .cloned()
                    .map(|inner| PyPortfolioDailySnapshot { inner })
                    .collect()
            })
            .ok_or_else(|| PyRuntimeError::new_err("Portfolio result is not hydrated"))
    }

    #[getter]
    fn nav(&self) -> PyResult<Vec<f64>> {
        self.inner
            .daily()
            .map(|daily| daily.iter().map(|snapshot| snapshot.nav_cny()).collect())
            .ok_or_else(|| PyRuntimeError::new_err("Portfolio result is not hydrated"))
    }

    #[getter]
    fn report(&self) -> PyResult<PyBacktestReport> {
        self.inner
            .report()
            .cloned()
            .map(|inner| PyBacktestReport { inner })
            .ok_or_else(|| PyRuntimeError::new_err("Portfolio result is not hydrated"))
    }

    #[getter]
    fn resource_plan(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let encoded = serde_json::to_string(self.inner.resource_plan()).map_err(|error| {
            PyRuntimeError::new_err(format!("Portfolio resource projection failed: {error}"))
        })?;
        Ok(PyModule::import(py, "json")?
            .call_method1("loads", (encoded,))?
            .unbind())
    }
}
