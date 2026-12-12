use std::collections::HashMap;

use numpy::IntoPyArray;
use numpy::ndarray::Array2;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyDateTime, PyDict, PyInt, PyList, PyModule, PyString, PyTuple,
};

use alfars_core::ids::InstrumentId;
use alfars_core::time::{DateRange, Duration, Timestamp};
use alfars_lab::legacy::task_graph::{
    BookRecord, ErrorClass, RetryPolicy, TaskId, TaskKind, TaskSpec, scheduler,
};

use super::factor::PyBacktestReport;
use super::opt::parse_market_tz;
use super::tasks::PyTaskSpec;

use super::conversions::*;

/// Constructed single-book target weight artifact produced by optimization or legacy book runs.
#[pyclass(name = "Book", from_py_object)]
#[derive(Clone)]
pub struct PyBook {
    pub(super) inner: PyBookInner,
}

#[derive(Clone)]
pub(super) enum PyBookInner {
    Legacy(BookRecord),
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

/// Owner-backed multi-book sleeve binding for T4 portfolio runs.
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

    fn __repr__(&self) -> String {
        format!(
            "PortfolioSleeve(name={:?}, n_books={})",
            self.inner.name(),
            self.inner.ordered_opt_runs().len()
        )
    }
}

/// Date-window order-book reconstruction mode segment for T4 tick replay.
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

    fn __repr__(&self) -> String {
        let win = self.inner.window();
        let mode = match self.inner.reconstruction() {
            alfars_portfolio::legacy::t4::PortfolioBookReconstructionDecl::DepthSnapshot10 => {
                "depth_snapshot_10"
            }
            alfars_portfolio::legacy::t4::PortfolioBookReconstructionDecl::IncrementalL2 => {
                "incremental_l2"
            }
        };
        format!(
            "PortfolioReconstructionSegment(window=('{}', '{}'), mode='{mode}')",
            fmt_date(win.start()),
            fmt_date(win.end())
        )
    }
}

/// Tick-LOB matching, participation, auction, and continuous-session configuration for T4 runs.
#[pyclass(name = "PortfolioMatchingConfig", from_py_object)]
#[derive(Clone)]
pub struct PyPortfolioMatchingConfig {
    pub(super) inner: alfars_executor::legacy::matching::MatchingDecl,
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
            "carry" => alfars_executor::legacy::matching::DeadlinePolicy::Carry,
            "cancel" => alfars_executor::legacy::matching::DeadlinePolicy::Cancel,
            "expire" => alfars_executor::legacy::matching::DeadlinePolicy::Expire,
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
                    phases.push(alfars_executor::legacy::matching::AuctionPhase::OpenAuction);
                }
                "close" if !saw_close => {
                    saw_close = true;
                    phases.push(alfars_executor::legacy::matching::AuctionPhase::CloseAuction);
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
            alfars_executor::legacy::matching::AuctionDecl::Exclude
        } else {
            alfars_executor::legacy::matching::AuctionDecl::Include { phases }
        };

        if continuous_sessions.is_empty() {
            return Err(PyValueError::new_err(
                "continuous_sessions must be non-empty",
            ));
        }
        let mut continuous = Vec::with_capacity(continuous_sessions.len());
        for (index, (start, end)) in continuous_sessions.into_iter().enumerate() {
            if start > alfars_executor::legacy::matching::LocalTimeOfDay::MAX_MS_OF_DAY
                || end > alfars_executor::legacy::matching::LocalTimeOfDay::MAX_MS_OF_DAY
                || start >= end
            {
                return Err(PyValueError::new_err(format!(
                    "continuous_sessions[{index}] must be an increasing local-ms interval"
                )));
            }
            if continuous.last().is_some_and(
                |(_, previous_end): &(
                    alfars_executor::legacy::matching::LocalTimeOfDay,
                    alfars_executor::legacy::matching::LocalTimeOfDay,
                )| previous_end.0 >= start,
            ) {
                return Err(PyValueError::new_err(
                    "continuous_sessions must be sorted and disjoint",
                ));
            }
            continuous.push((
                alfars_executor::legacy::matching::LocalTimeOfDay(start),
                alfars_executor::legacy::matching::LocalTimeOfDay(end),
            ));
        }

        Ok(Self {
            inner: alfars_executor::legacy::matching::MatchingDecl {
                mode: alfars_executor::legacy::matching::MatchMode::TickLob,
                participation: alfars_executor::legacy::matching::ParticipationDecl::Clamp {
                    max_ratio: participation_ratio,
                },
                limit_move: alfars_executor::legacy::matching::LimitMoveDecl::Enabled,
                auction_inclusion,
                reopening_assumption:
                    alfars_executor::legacy::matching::ReopeningDecl::ContinuousFromFirstTrade,
                zero_share_policy:
                    alfars_executor::legacy::matching::ZeroSharePolicy::RoundToBoardLot,
                trigger_semantics: alfars_executor::legacy::matching::TriggerSemanticsDecl {
                    trigger_separate_from_fill: true,
                },
                deadline_policy,
                queueing: alfars_executor::legacy::matching::QueueingDecl::Fifo,
                cross_book: alfars_executor::legacy::matching::CrossBookDecl::SelfCrossGuard,
                bar_path: alfars_executor::legacy::matching::BarPathDecl::BarClose,
                block_basket: alfars_executor::legacy::matching::BlockBasketDecl::Exclude,
                sessions: alfars_executor::legacy::matching::SessionDecl {
                    market: "CN".to_string(),
                    continuous,
                },
            },
        })
    }

    fn __repr__(&self) -> String {
        let ratio = match self.inner.participation {
            alfars_executor::legacy::matching::ParticipationDecl::Clamp { max_ratio } => max_ratio,
            alfars_executor::legacy::matching::ParticipationDecl::Unlimited => f64::INFINITY,
        };
        let deadline = match self.inner.deadline_policy {
            alfars_executor::legacy::matching::DeadlinePolicy::Carry => "carry",
            alfars_executor::legacy::matching::DeadlinePolicy::Cancel => "cancel",
            alfars_executor::legacy::matching::DeadlinePolicy::Expire => "expire",
            alfars_executor::legacy::matching::DeadlinePolicy::Downgrade => "downgrade",
        };
        format!(
            "PortfolioMatchingConfig(participation_ratio={ratio}, deadline_policy='{deadline}', n_sessions={})",
            self.inner.sessions.continuous.len()
        )
    }
}

pub(super) fn portfolio_execution_model(
    execution_benchmark: &str,
    sizing_policy: &str,
    benchmark_window: Option<(u32, u32)>,
) -> PyResult<alfars_executor::legacy::serial_matrix::OrderExecutionModel> {
    let window = |name: &str| -> PyResult<(
        alfars_executor::legacy::serial_matrix::LocalTimeOfDay,
        alfars_executor::legacy::serial_matrix::LocalTimeOfDay,
    )> {
        let (start, end) = benchmark_window.ok_or_else(|| {
            PyValueError::new_err(format!("benchmark_window is required for {name}"))
        })?;
        if start > alfars_executor::legacy::matching::LocalTimeOfDay::MAX_MS_OF_DAY
            || end > alfars_executor::legacy::matching::LocalTimeOfDay::MAX_MS_OF_DAY
            || start >= end
        {
            return Err(PyValueError::new_err(
                "benchmark_window must be an increasing local-ms interval",
            ));
        }
        const MILLIS_PER_DAY: f64 = 86_400_000.0;
        Ok((
            alfars_executor::legacy::serial_matrix::LocalTimeOfDay(
                f64::from(start) / MILLIS_PER_DAY,
            ),
            alfars_executor::legacy::serial_matrix::LocalTimeOfDay(f64::from(end) / MILLIS_PER_DAY),
        ))
    };
    let benchmark = match execution_benchmark {
        "canonical_daily_vwap" => {
            if benchmark_window.is_some() {
                return Err(PyValueError::new_err(
                    "benchmark_window must be None for canonical_daily_vwap",
                ));
            }
            alfars_executor::legacy::serial_matrix::ExecutionBenchmark::CanonicalDailyVwap
        }
        "open" => {
            if benchmark_window.is_some() {
                return Err(PyValueError::new_err(
                    "benchmark_window must be None for open",
                ));
            }
            alfars_executor::legacy::serial_matrix::ExecutionBenchmark::Open
        }
        "close" => {
            if benchmark_window.is_some() {
                return Err(PyValueError::new_err(
                    "benchmark_window must be None for close",
                ));
            }
            alfars_executor::legacy::serial_matrix::ExecutionBenchmark::Close
        }
        "vwap" => {
            let (start, end) = window("vwap")?;
            alfars_executor::legacy::serial_matrix::ExecutionBenchmark::Vwap { start, end }
        }
        "twap" => {
            let (start, end) = window("twap")?;
            alfars_executor::legacy::serial_matrix::ExecutionBenchmark::Twap { start, end }
        }
        _ => {
            return Err(PyValueError::new_err(
                "execution_benchmark must be 'canonical_daily_vwap', 'open', 'close', 'vwap', or 'twap'",
            ));
        }
    };
    let sizing = match sizing_policy {
        "fixed_at_decision" => {
            alfars_executor::legacy::serial_matrix::SizingPolicy::FixedAtDecision
        }
        "continuous_sizing" => {
            alfars_executor::legacy::serial_matrix::SizingPolicy::ContinuousSizing
        }
        _ => {
            return Err(PyValueError::new_err(
                "sizing_policy must be 'fixed_at_decision' or 'continuous_sizing'",
            ));
        }
    };
    let model = alfars_executor::legacy::serial_matrix::OrderExecutionModel { benchmark, sizing };
    model
        .validate()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(model)
}

/// Owner-backed multi-sleeve T4 portfolio execution request configuration.
#[pyclass(name = "PortfolioConfig", from_py_object)]
#[derive(Clone)]
pub struct PyPortfolioConfig {
    pub(super) inner: alfars_portfolio::legacy::t4::PortfolioRunRequest,
}

#[pymethods]
impl PyPortfolioConfig {
    #[new]
    #[pyo3(signature = (sleeves, *, allocation, window, research_cutoff, market_dataset, tick_dataset, rule_catalog, reconstruction_segments, matching, execution_benchmark, sizing_policy, sizing_source, benchmark_window, initial_cash, commission_rate, minimum_commission, fixed_fee_per_order, sell_stamp_rate, max_sleeves, max_input_books, max_rebalance_dates, max_assets, max_target_cells, max_reconstruction_segments, max_market_events, max_event_chunks, max_events_per_chunk, max_book_levels, max_reconciliation_snapshots, max_mark_sessions, max_mark_cells, max_release_schedule_cells, max_orders, max_fills, max_dependency_edges, max_artifact_bytes, max_task_allocation_bytes))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors the full T4 PortfolioRunRequest keyword surface"
    )]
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
        if research_cutoff.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(
                "bool is not a valid date or timestamp",
            ));
        }
        let research_cutoff = if research_cutoff.hasattr("timestamp")? {
            ts_from_py(research_cutoff)?
        } else if research_cutoff.is_instance_of::<PyInt>() {
            let val: u64 = research_cutoff.extract().map_err(|_| {
                PyValueError::new_err("research_cutoff integer must be non-negative")
            })?;
            if (10_000_000..=99_999_999).contains(&val) {
                let date = date_from_py(research_cutoff)?;
                let micros = u64::from(date.days())
                    .checked_add(1)
                    .and_then(|days| days.checked_mul(86_400_000_000))
                    .and_then(|next| next.checked_sub(1))
                    .ok_or_else(|| PyValueError::new_err("research_cutoff date overflows"))?;
                Timestamp::from_micros(micros)
            } else {
                Timestamp::from_micros(val)
            }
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
        let input = scheduler::encode_portfolio_request_envelope(&self.inner).map_err(lab_err)?;
        Ok(PyTaskSpec {
            inner: TaskSpec {
                id: TaskId::new(format!("portfolio-{request_fingerprint}")),
                kind: TaskKind::PortfolioRun,
                inputs: vec![input],
                outputs: vec![format!("portfolio-result:{request_fingerprint}")],
                retry: RetryPolicy {
                    error_class: ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: Duration::from_micros(0),
                },
                depends_on: vec![],
            },
        })
    }

    fn __repr__(&self) -> String {
        let win = self.inner.window();
        format!(
            "PortfolioConfig(n_sleeves={}, window=('{}', '{}'), initial_cash={})",
            self.inner.sleeves().len(),
            fmt_date(win.start()),
            fmt_date(win.end()),
            self.inner.execution().initial_cash()
        )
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

/// Immutable child/parent order audit record emitted by a T4 portfolio run.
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

    fn __repr__(&self) -> String {
        let id = self.inner.order_id().as_str();
        let short_id = &id[..id.len().min(12)];
        format!(
            "PortfolioOrder(id='{short_id}', instrument={}, side='{}', qty={}, filled={}, disposition='{}')",
            self.inner.instrument().as_u64(),
            portfolio_side_name(self.inner.side()),
            self.inner.requested_quantity(),
            self.filled_quantity,
            portfolio_disposition_name(self.inner.disposition())
        )
    }
}

/// Immutable fill audit record emitted by a T4 portfolio run.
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

    fn __repr__(&self) -> String {
        let id = self.inner.fill_id().as_str();
        let short_id = &id[..id.len().min(12)];
        let order_id = self.inner.order_id().as_str();
        let short_oid = &order_id[..order_id.len().min(12)];
        format!(
            "PortfolioFill(id='{short_id}', order_id='{short_oid}', instrument={}, side='{}', qty={}, price_ticks={})",
            self.inner.instrument().as_u64(),
            portfolio_side_name(self.inner.side()),
            self.inner.quantity(),
            self.inner.price_ticks()
        )
    }
}

/// Immutable end-of-day account and position snapshot emitted by a T4 portfolio run.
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

    fn __repr__(&self) -> String {
        format!(
            "PortfolioDailySnapshot(date='{}', cash_cny={}, nav_cny={}, n_positions={})",
            fmt_trading_day(&self.inner.date()),
            self.inner.cash_cny(),
            self.inner.nav_cny(),
            self.inner.positions().len()
        )
    }
}

/// Immutable completed T4 portfolio execution result with orders, fills, and daily snapshots.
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

    fn __repr__(&self) -> String {
        let id = self.inner.id().as_str();
        let short_id = &id[..id.len().min(12)];
        let tid = self.inner.target_id().as_str();
        let short_tid = &tid[..tid.len().min(12)];
        let eid = self.inner.execution_id().as_str();
        let short_eid = &eid[..eid.len().min(12)];
        format!("Portfolio(id='{short_id}', target_id='{short_tid}', execution_id='{short_eid}')")
    }
}

struct OwnedBookSlice {
    rebalance_at: Timestamp,
    instruments: Vec<InstrumentId>,
    weights: Vec<f64>,
}

/// Blend multiple chronological long-only sleeve books onto their sorted union instrument axis.
///
/// Each sleeve is a chronological sequence of `(rebalance_at, instruments, weights)` tuples.
/// Step-hold carry-forward cursors select each sleeve's latest book at or before each emitted
/// timestamp (strictly causal, zero look-ahead), optionally filtered by civil-date `window`
/// evaluated in `market_tz` (`"UTC"`, `"Asia/Shanghai"`, or fixed offset `"±HH:MM"`).
#[pyfunction]
#[pyo3(signature = (
    sleeves,
    *,
    allocation = None,
    market_tz = "UTC",
    window = None,
    max_rebalance_dates = None,
    max_assets = None,
    max_target_cells = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Top-level stateless PyO3 entry point mirrors SleeveBlendConfig parameters"
)]
pub fn blend_sleeves<'py>(
    py: Python<'py>,
    sleeves: &Bound<'py, PyAny>,
    allocation: Option<&Bound<'py, PyAny>>,
    market_tz: &str,
    window: Option<&Bound<'py, PyAny>>,
    max_rebalance_dates: Option<usize>,
    max_assets: Option<usize>,
    max_target_cells: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    if sleeves.is_instance_of::<PyString>() || sleeves.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "sleeves must be a sequence of chronological sleeve book sequences",
        ));
    }
    let parsed_tz = parse_market_tz(market_tz)?;
    let parsed_alloc = match allocation {
        None => alfars_portfolio::SleeveAllocation::Equal,
        Some(obj) if obj.is_none() => alfars_portfolio::SleeveAllocation::Equal,
        Some(obj) => {
            if let Ok(name) = obj.extract::<String>() {
                if name == "equal" {
                    alfars_portfolio::SleeveAllocation::Equal
                } else {
                    return Err(PyValueError::new_err(format!(
                        "allocation string must be 'equal', got {name:?}"
                    )));
                }
            } else {
                let weights = extract_1d_f64(obj, "allocation").map_err(|_| {
                    PyTypeError::new_err("allocation must be 'equal' or a 1D sequence of floats")
                })?;
                alfars_portfolio::SleeveAllocation::Fixed(weights)
            }
        }
    };
    let parsed_window = match window {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
                return Err(PyTypeError::new_err(
                    "window must be a 2-tuple of (start, end) dates",
                ));
            }
            let items: Vec<Bound<'_, PyAny>> = obj.try_iter()?.collect::<PyResult<Vec<_>>>()?;
            let [start_obj, end_obj] = items.as_slice() else {
                return Err(PyValueError::new_err(
                    "window must contain exactly two endpoints",
                ));
            };
            let range = DateRange::new(date_from_py(start_obj)?, date_from_py(end_obj)?)
                .ok_or_else(|| PyValueError::new_err("window start must not exceed end"))?;
            Some(range)
        }
    };

    let mut owned_sleeves: Vec<Vec<OwnedBookSlice>> = Vec::new();
    for (s_idx, sleeve_item) in sleeves.try_iter()?.enumerate() {
        let sleeve_obj = sleeve_item?;
        if sleeve_obj.is_instance_of::<PyString>() || sleeve_obj.is_instance_of::<PyBytes>() {
            return Err(PyTypeError::new_err(format!(
                "sleeves[{s_idx}] must be a sequence of (rebalance_at, instruments, weights) tuples"
            )));
        }
        let mut owned_books = Vec::new();
        for (b_idx, book_item) in sleeve_obj.try_iter()?.enumerate() {
            let book_obj = book_item?;
            if book_obj.is_instance_of::<PyString>() || book_obj.is_instance_of::<PyBytes>() {
                return Err(PyTypeError::new_err(format!(
                    "sleeves[{s_idx}][{b_idx}] must be a 3-tuple (rebalance_at, instruments, weights)"
                )));
            }
            let fields: Vec<Bound<'_, PyAny>> =
                book_obj.try_iter()?.collect::<PyResult<Vec<_>>>()?;
            let [at_obj, inst_obj, weight_obj] = fields.as_slice() else {
                return Err(PyValueError::new_err(format!(
                    "sleeves[{s_idx}][{b_idx}] must be a 3-tuple (rebalance_at, instruments, weights)"
                )));
            };
            let rebalance_at = ts_from_py(at_obj)?;
            let raw_ids =
                extract_1d_u64(inst_obj, &format!("sleeves[{s_idx}][{b_idx}].instruments"))?;
            let instruments = raw_ids.into_iter().map(InstrumentId::new).collect();
            let weights =
                extract_1d_f64(weight_obj, &format!("sleeves[{s_idx}][{b_idx}].weights"))?;
            owned_books.push(OwnedBookSlice {
                rebalance_at,
                instruments,
                weights,
            });
        }
        owned_sleeves.push(owned_books);
    }

    let borrowed_books: Vec<Vec<alfars_portfolio::SleeveBookSlice<'_>>> = owned_sleeves
        .iter()
        .map(|books| {
            books
                .iter()
                .map(|b| alfars_portfolio::SleeveBookSlice {
                    rebalance_at: b.rebalance_at,
                    instruments: &b.instruments,
                    weights: &b.weights,
                })
                .collect()
        })
        .collect();
    let sleeve_slices: Vec<&[alfars_portfolio::SleeveBookSlice<'_>]> =
        borrowed_books.iter().map(Vec::as_slice).collect();

    let cfg = alfars_portfolio::SleeveBlendConfig {
        allocation: parsed_alloc,
        market_tz: parsed_tz,
        window: parsed_window,
        max_rebalance_dates,
        max_assets,
        max_target_cells,
    };
    let blended =
        alfars_portfolio::blend_sleeves(&sleeve_slices, &cfg).map_err(core_portfolio_err)?;

    let n_dates = blended.dates.len();
    let n_inst = blended.instruments.len();
    let n_sleeves = blended.allocation_weights.len();

    let py_dates = PyList::empty(py);
    for ts in &blended.dates {
        py_dates.append(timestamp_to_py(py, *ts)?)?;
    }
    let inst_u64: Vec<u64> = blended
        .instruments
        .iter()
        .copied()
        .map(InstrumentId::as_u64)
        .collect();
    let weights_arr = Array2::from_shape_vec((n_dates, n_inst), blended.weights)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);
    let active_i64: Vec<i64> = blended
        .active_book_indices
        .into_iter()
        .map(|idx| {
            i64::try_from(idx).map_err(|_| PyRuntimeError::new_err("active book index exceeds i64"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let active_arr = Array2::from_shape_vec((n_dates, n_sleeves), active_i64)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);

    let out = PyDict::new(py);
    out.set_item("dates", py_dates)?;
    out.set_item("instruments", inst_u64.into_pyarray(py))?;
    out.set_item("weights", weights_arr)?;
    out.set_item(
        "allocation_weights",
        blended.allocation_weights.into_pyarray(py),
    )?;
    out.set_item("active_book_indices", active_arr)?;
    Ok(out)
}

/// Plan a stateless dense portfolio rebalance (`mark_to_market` -> `apply_weight_deadzone` ->
/// `plan_order_intent`, ordered sells-first then buys by ascending `asset_index`).
///
/// Accepts Python sequences or 1D NumPy arrays and returns a dict with keys:
/// `nav`, `holdings_value`, `cash_ratio`, `active_holdings`, `position_values`,
/// `drifted_weights`, `target_values`, `any_trade`, `suppressed_count`, `full_exit_count`,
/// and `intents`.
#[pyfunction]
#[pyo3(signature = (
    cash,
    current_shares,
    target_weights,
    valuation_prices,
    *,
    exec_prices = None,
    fallback_prices = None,
    contract_multipliers = None,
    min_trade_delta = 0.0,
    lot_size = None,
    lot_rounding = "floor",
    max_position_values = None,
    min_trade_notional = 0.0,
    allow_short = false,
    allow_odd_lot_full_exit = true,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Top-level stateless PyO3 entry point mirrors PortfolioRebalanceConfig and dense market inputs"
)]
pub fn plan_portfolio_rebalance<'py>(
    py: Python<'py>,
    cash: f64,
    current_shares: &Bound<'py, PyAny>,
    target_weights: &Bound<'py, PyAny>,
    valuation_prices: &Bound<'py, PyAny>,
    exec_prices: Option<&Bound<'py, PyAny>>,
    fallback_prices: Option<&Bound<'py, PyAny>>,
    contract_multipliers: Option<&Bound<'py, PyAny>>,
    min_trade_delta: f64,
    lot_size: Option<f64>,
    lot_rounding: &str,
    max_position_values: Option<&Bound<'py, PyAny>>,
    min_trade_notional: f64,
    allow_short: bool,
    allow_odd_lot_full_exit: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let policy = match lot_rounding {
        "floor" => alfars_portfolio::LotRoundingPolicy::Floor,
        "nearest" => alfars_portfolio::LotRoundingPolicy::Nearest,
        "greedy_topup" => alfars_portfolio::LotRoundingPolicy::GreedyTopup,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown lot_rounding {other:?} (expected 'floor', 'nearest', or 'greedy_topup')"
            )));
        }
    };
    let shares_v = extract_1d_f64(current_shares, "current_shares")?;
    let weights_v = extract_1d_f64(target_weights, "target_weights")?;
    let val_px_v = extract_1d_f64(valuation_prices, "valuation_prices")?;
    let exec_px_v = match exec_prices {
        Some(obj) if !obj.is_none() => Some(extract_1d_f64(obj, "exec_prices")?),
        _ => None,
    };
    let fb_px_v = match fallback_prices {
        Some(obj) if !obj.is_none() => Some(extract_1d_f64(obj, "fallback_prices")?),
        _ => None,
    };
    let mults_v = match contract_multipliers {
        Some(obj) if !obj.is_none() => Some(extract_1d_f64(obj, "contract_multipliers")?),
        _ => None,
    };
    let caps_v = match max_position_values {
        Some(obj) if !obj.is_none() => Some(extract_1d_f64(obj, "max_position_values")?),
        _ => None,
    };

    let cfg = alfars_portfolio::PortfolioRebalanceConfig {
        min_trade_delta,
        lot_size,
        lot_rounding: policy,
        min_trade_notional,
        allow_short,
        allow_odd_lot_full_exit,
    };
    let res: alfars_portfolio::PortfolioRebalanceOutput =
        alfars_portfolio::plan_portfolio_rebalance(
            cash,
            &shares_v,
            &weights_v,
            &val_px_v,
            exec_px_v.as_deref(),
            fb_px_v.as_deref(),
            mults_v.as_deref(),
            caps_v.as_deref(),
            None,
            None,
            &cfg,
        )
        .map_err(core_portfolio_err)?;

    let py_intents = PyList::empty(py);
    for intent in &res.intents {
        let row = PyDict::new(py);
        row.set_item("asset_index", intent.asset_index)?;
        row.set_item("side", portfolio_side_name(intent.side))?;
        row.set_item("quantity", intent.quantity)?;
        row.set_item("effective_target_value", intent.effective_target_value)?;
        row.set_item("current_value", intent.current_value)?;
        row.set_item("is_full_close", intent.is_full_close)?;
        py_intents.append(row)?;
    }

    let out = PyDict::new(py);
    out.set_item("nav", res.valuation.nav)?;
    out.set_item("holdings_value", res.valuation.holdings_value)?;
    out.set_item("cash_ratio", res.valuation.cash_ratio)?;
    out.set_item("active_holdings", res.valuation.active_holdings)?;
    out.set_item("position_values", res.position_values.into_pyarray(py))?;
    out.set_item("drifted_weights", res.drifted_weights.into_pyarray(py))?;
    out.set_item("target_values", res.target_values.into_pyarray(py))?;
    out.set_item("any_trade", res.deadzone.any_trade)?;
    out.set_item("suppressed_count", res.deadzone.suppressed_count)?;
    out.set_item("full_exit_count", res.deadzone.full_exit_count)?;
    out.set_item("intents", py_intents)?;
    Ok(out)
}
