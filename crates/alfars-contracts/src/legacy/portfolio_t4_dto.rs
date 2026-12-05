//! Portfolio errors and durable multi-Book Portfolio -> T4 DTO declarations.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PortfolioError {
    ConservationViolated {
        detail: String,
    },
    AlignmentInvalid {
        book: String,
        reason: String,
    },
    MergeConflict {
        instrument: alfars_core::ids::InstrumentId,
    },
    PriceUnavailable {
        reason: String,
    },
    SemanticsUndefined {
        instrument: alfars_core::ids::InstrumentId,
    },
    BudgetMismatch {
        detail: String,
    },
    Internal {
        reason: String,
    },
    InvalidRequest {
        detail: String,
    },
    UnsupportedCapability {
        detail: String,
    },
    SourceMismatch {
        detail: String,
    },
    OwnerConflict {
        detail: String,
    },
    ResourceLimit {
        detail: String,
    },
    UnsupportedFormat {
        found: String,
    },
    MissingOwner {
        id: String,
    },
}

impl fmt::Display for PortfolioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for PortfolioError {}

// Durable multi-Book Portfolio → T4 declarations and identities (B22 / CR-090).

use crate::domain_ids::opt::OptRunId;
use crate::legacy::exec_decls::{
    AuctionDecl, AuctionPhase, BarPathDecl, BlockBasketDecl, CrossBookDecl, DeadlinePolicy,
    ExecutionBenchmark, LimitMoveDecl, MatchMode, MatchingDecl, OrderExecutionModel,
    ParticipationDecl, QueueingDecl, ReopeningDecl, SizingPolicy, ZeroSharePolicy,
};
use alfars_core::ids::InstrumentId;
use alfars_core::time::{DateRange, Timestamp};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

macro_rules! portfolio_id {
    ($name:ident) => {
        #[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            pub fn as_str(&self) -> &str {
                &self.0
            }

            pub fn from_digest(value: String) -> Self {
                debug_assert!(value.len() == 64);
                Self(value)
            }
        }
    };
}

portfolio_id!(PortfolioPreparationId);
portfolio_id!(PortfolioTargetId);
portfolio_id!(PortfolioMarketChunkId);
portfolio_id!(PortfolioMarketReplayId);
portfolio_id!(PortfolioPriceSnapshotId);
portfolio_id!(PortfolioRuleSnapshotId);
portfolio_id!(PortfolioExecutionId);
portfolio_id!(PortfolioRunId);
portfolio_id!(PortfolioOrderId);
portfolio_id!(PortfolioFillId);

fn invalid(detail: impl Into<String>) -> PortfolioError {
    PortfolioError::InvalidRequest {
        detail: detail.into(),
    }
}

fn fingerprint<T: Serialize>(domain: &[u8], value: &T) -> Result<String, PortfolioError> {
    let payload = alfars_core::codec::wire::canonical_wire(value).map_err(|error| {
        PortfolioError::Internal {
            reason: format!("portfolio canonical encoding failed: {error:?}"),
        }
    })?;
    let mut hash = Sha256::new();
    hash.update(domain);
    hash.update((payload.len() as u64).to_be_bytes());
    hash.update(payload);
    Ok(format!("{:x}", hash.finalize()))
}

fn fixed_order_sum(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |sum, value| sum + value)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum PortfolioAllocationDecl {
    Equal,
    Fixed { weights: Vec<f64> },
}

impl PortfolioAllocationDecl {
    #[must_use]
    pub fn weights(&self) -> Option<&[f64]> {
        match self {
            Self::Equal => None,
            Self::Fixed { weights } => Some(weights),
        }
    }

    pub fn resolved(&self, sleeves: usize) -> Result<Vec<f64>, PortfolioError> {
        if sleeves == 0 {
            return Err(invalid("portfolio allocation requires at least one sleeve"));
        }
        let weights = match self {
            Self::Equal => {
                let common = 1.0 / sleeves as f64;
                let mut values = Vec::new();
                values
                    .try_reserve_exact(sleeves)
                    .map_err(|_| PortfolioError::ResourceLimit {
                        detail: "unable to reserve sleeve allocation".into(),
                    })?;
                values.resize(sleeves.saturating_sub(1), common);
                values.push(1.0 - fixed_order_sum(&values));
                values
            }
            Self::Fixed { weights } => {
                if weights.len() != sleeves {
                    return Err(invalid(format!(
                        "fixed allocation has {} weights for {sleeves} sleeves",
                        weights.len()
                    )));
                }
                if weights
                    .iter()
                    .any(|weight| !weight.is_finite() || *weight <= 0.0)
                {
                    return Err(invalid(
                        "fixed allocation weights must be finite and strictly positive",
                    ));
                }
                weights.clone()
            }
        };
        if (fixed_order_sum(&weights) - 1.0).abs() > 1e-12 {
            return Err(invalid(
                "portfolio allocation fixed-order sum must be within 1e-12 of one",
            ));
        }
        Ok(weights)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioSleeveInput {
    name: String,
    ordered_opt_runs: Vec<OptRunId>,
}

impl PortfolioSleeveInput {
    pub fn new(name: String, ordered_opt_runs: Vec<OptRunId>) -> Result<Self, PortfolioError> {
        let valid_name = (1..=64).contains(&name.len())
            && name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte));
        if !valid_name {
            return Err(invalid(
                "sleeve name must be 1..=64 ASCII bytes from [A-Za-z0-9._-]",
            ));
        }
        if ordered_opt_runs.is_empty() {
            return Err(invalid("each sleeve must contain at least one OptRun id"));
        }
        let mut unique = HashSet::new();
        if ordered_opt_runs
            .iter()
            .any(|run_id| !unique.insert(run_id.as_str()))
        {
            return Err(invalid("an OptRun id may occur only once within a sleeve"));
        }
        Ok(Self {
            name,
            ordered_opt_runs,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn ordered_opt_runs(&self) -> &[OptRunId] {
        &self.ordered_opt_runs
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortfolioBookReconstructionDecl {
    DepthSnapshot10,
    IncrementalL2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortfolioBookAction {
    Clear,
    Add,
    Update,
    Delete,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioReconstructionSegmentDecl {
    window: DateRange,
    reconstruction: PortfolioBookReconstructionDecl,
}

impl PortfolioReconstructionSegmentDecl {
    pub fn new(
        window: DateRange,
        reconstruction: PortfolioBookReconstructionDecl,
    ) -> Result<Self, PortfolioError> {
        if window.start() > window.end() {
            return Err(invalid("reconstruction segment window is empty"));
        }
        Ok(Self {
            window,
            reconstruction,
        })
    }

    #[must_use]
    pub const fn window(&self) -> DateRange {
        self.window
    }

    #[must_use]
    pub const fn reconstruction(&self) -> PortfolioBookReconstructionDecl {
        self.reconstruction
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioMarketDataDecl {
    market_dataset: String,
    tick_dataset: String,
    rule_catalog: String,
    reconstruction_segments: Vec<PortfolioReconstructionSegmentDecl>,
}

impl PortfolioMarketDataDecl {
    pub fn new(
        market_dataset: String,
        tick_dataset: String,
        rule_catalog: String,
        reconstruction_segments: Vec<PortfolioReconstructionSegmentDecl>,
    ) -> Result<Self, PortfolioError> {
        for (label, value) in [
            ("market_dataset", &market_dataset),
            ("tick_dataset", &tick_dataset),
            ("rule_catalog", &rule_catalog),
        ] {
            if value.is_empty() || value.len() > 4096 || value.contains('\0') {
                return Err(invalid(format!(
                    "{label} must be a nonempty NUL-free registered name of at most 4096 bytes"
                )));
            }
        }
        if reconstruction_segments.is_empty() {
            return Err(invalid("at least one reconstruction segment is required"));
        }
        for pair in reconstruction_segments.windows(2) {
            if pair[0].window.end() >= pair[1].window.start() {
                return Err(invalid(
                    "reconstruction segments must be sorted and disjoint",
                ));
            }
        }
        Ok(Self {
            market_dataset,
            tick_dataset,
            rule_catalog,
            reconstruction_segments,
        })
    }

    #[must_use]
    pub fn market_dataset(&self) -> &str {
        &self.market_dataset
    }

    #[must_use]
    pub fn tick_dataset(&self) -> &str {
        &self.tick_dataset
    }

    #[must_use]
    pub fn rule_catalog(&self) -> &str {
        &self.rule_catalog
    }

    #[must_use]
    pub fn reconstruction_segments(&self) -> &[PortfolioReconstructionSegmentDecl] {
        &self.reconstruction_segments
    }

    fn validate_covers(&self, request_window: DateRange) -> Result<(), PortfolioError> {
        let first = self
            .reconstruction_segments
            .first()
            .ok_or_else(|| invalid("reconstruction segments must be non-empty"))?;
        let last = self
            .reconstruction_segments
            .last()
            .ok_or_else(|| invalid("reconstruction segments must be non-empty"))?;
        if first.window.start() != request_window.start()
            || last.window.end() != request_window.end()
        {
            return Err(invalid(
                "reconstruction segments must cover the request window exactly",
            ));
        }
        for pair in self.reconstruction_segments.windows(2) {
            if pair[0].window.end().add_days(1) != Some(pair[1].window.start()) {
                return Err(invalid(
                    "reconstruction segments must have no uncovered trading-day boundary",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortfolioSizingSourceDecl {
    PreviousSessionCloseV1,
    HistoricalReplayBenchmarkV1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortfolioMarkPolicy {
    LastTradeOrObservedAuctionThenPreviousCloseV1,
}

/// T4's explicit cash-charge declaration. The four terms retain the mature
/// B21 account-cost meanings; bar-impact is intentionally absent because T4
/// obtains execution prices from the reconstructed LOB/auction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioCostDecl {
    commission_rate: f64,
    minimum_commission: f64,
    fixed_fee_per_order: f64,
    sell_stamp_rate: f64,
}

impl PortfolioCostDecl {
    pub fn new(
        commission_rate: f64,
        minimum_commission: f64,
        fixed_fee_per_order: f64,
        sell_stamp_rate: f64,
    ) -> Result<Self, PortfolioError> {
        let values = [
            commission_rate,
            minimum_commission,
            fixed_fee_per_order,
            sell_stamp_rate,
        ];
        if values
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(invalid(
                "Portfolio cost terms must be finite and nonnegative",
            ));
        }
        Ok(Self {
            commission_rate,
            minimum_commission,
            fixed_fee_per_order,
            sell_stamp_rate,
        })
    }

    #[must_use]
    pub const fn commission_rate(&self) -> f64 {
        self.commission_rate
    }
    #[must_use]
    pub const fn minimum_commission(&self) -> f64 {
        self.minimum_commission
    }
    #[must_use]
    pub const fn fixed_fee_per_order(&self) -> f64 {
        self.fixed_fee_per_order
    }
    #[must_use]
    pub const fn sell_stamp_rate(&self) -> f64 {
        self.sell_stamp_rate
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioT4Decl {
    matching: MatchingDecl,
    order_execution_model: OrderExecutionModel,
    sizing_source: PortfolioSizingSourceDecl,
    mark_policy: PortfolioMarkPolicy,
    cost: PortfolioCostDecl,
    initial_cash: f64,
}

impl PortfolioT4Decl {
    pub fn historical_cn_v1(
        matching: MatchingDecl,
        order_execution_model: OrderExecutionModel,
        sizing_source: PortfolioSizingSourceDecl,
        mark_policy: PortfolioMarkPolicy,
        cost: PortfolioCostDecl,
        initial_cash: f64,
    ) -> Result<Self, PortfolioError> {
        if !initial_cash.is_finite() || initial_cash <= 0.0 {
            return Err(invalid("initial_cash must be finite and strictly positive"));
        }
        validate_matching(&matching)?;
        order_execution_model
            .validate()
            .map_err(|error| invalid(error.to_string()))?;
        let required_auction = match order_execution_model.benchmark {
            ExecutionBenchmark::Open => Some(AuctionPhase::OpenAuction),
            ExecutionBenchmark::Close => Some(AuctionPhase::CloseAuction),
            _ => None,
        };
        if let Some(required) = required_auction {
            let included = matches!(
                &matching.auction_inclusion,
                AuctionDecl::Include { phases } if phases.contains(&required)
            );
            if !included {
                return Err(invalid(
                    "Open/Close T4 execution requires its observed auction phase",
                ));
            }
        }
        let valid_sizing = matches!(
            (
                order_execution_model.sizing,
                order_execution_model.benchmark,
                sizing_source,
            ),
            (
                SizingPolicy::FixedAtDecision,
                _,
                PortfolioSizingSourceDecl::PreviousSessionCloseV1,
            ) | (
                SizingPolicy::ContinuousSizing,
                ExecutionBenchmark::CanonicalDailyVwap
                    | ExecutionBenchmark::Vwap { .. }
                    | ExecutionBenchmark::Twap { .. },
                PortfolioSizingSourceDecl::HistoricalReplayBenchmarkV1,
            )
        );
        if !valid_sizing {
            return Err(invalid(
                "order execution model and sizing source are not a supported T4 pair",
            ));
        }
        Ok(Self {
            matching,
            order_execution_model,
            sizing_source,
            mark_policy,
            cost,
            initial_cash,
        })
    }

    #[must_use]
    pub const fn matching(&self) -> &MatchingDecl {
        &self.matching
    }

    #[must_use]
    pub const fn order_execution_model(&self) -> OrderExecutionModel {
        self.order_execution_model
    }

    #[must_use]
    pub const fn sizing_source(&self) -> PortfolioSizingSourceDecl {
        self.sizing_source
    }

    #[must_use]
    pub const fn mark_policy(&self) -> PortfolioMarkPolicy {
        self.mark_policy
    }

    #[must_use]
    pub const fn cost(&self) -> PortfolioCostDecl {
        self.cost
    }

    #[must_use]
    pub const fn initial_cash(&self) -> f64 {
        self.initial_cash
    }
}

fn validate_matching(matching: &MatchingDecl) -> Result<(), PortfolioError> {
    if matching.mode != MatchMode::TickLob
        || matching.sessions.market != "CN"
        || matching.limit_move != LimitMoveDecl::Enabled
        || matching.zero_share_policy != ZeroSharePolicy::RoundToBoardLot
        || matching.queueing != QueueingDecl::Fifo
        || matching.cross_book != CrossBookDecl::SelfCrossGuard
        || matching.reopening_assumption != ReopeningDecl::ContinuousFromFirstTrade
        || matching.bar_path != BarPathDecl::BarClose
        || matching.block_basket != BlockBasketDecl::Exclude
    {
        return Err(invalid(
            "matching declaration is not the closed CN T4 profile",
        ));
    }
    let ParticipationDecl::Clamp { max_ratio } = matching.participation else {
        return Err(invalid("T4 participation must use Clamp"));
    };
    if !max_ratio.is_finite() || !(0.0 < max_ratio && max_ratio <= 1.0) {
        return Err(invalid("T4 participation ratio must be finite in (0, 1]"));
    }
    if matching.deadline_policy == DeadlinePolicy::Downgrade {
        return Err(invalid(
            "T4 deadline policy cannot downgrade to bar execution",
        ));
    }
    if matching.sessions.continuous.is_empty()
        || matching
            .sessions
            .continuous
            .iter()
            .any(|(start, end)| start >= end)
        || matching
            .sessions
            .continuous
            .windows(2)
            .any(|pair| pair[0].1 >= pair[1].0)
    {
        return Err(invalid(
            "continuous sessions must be nonempty, sorted, and disjoint",
        ));
    }
    match &matching.auction_inclusion {
        AuctionDecl::Exclude => {}
        AuctionDecl::Include { phases } => {
            if phases.is_empty()
                || phases.iter().any(|phase| {
                    !matches!(
                        phase,
                        AuctionPhase::OpenAuction | AuctionPhase::CloseAuction
                    )
                })
            {
                return Err(invalid(
                    "T4 auction inclusion supports only open and close auctions",
                ));
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioRunRequest {
    sleeves: Vec<PortfolioSleeveInput>,
    allocation: PortfolioAllocationDecl,
    window: DateRange,
    research_cutoff: Timestamp,
    data: PortfolioMarketDataDecl,
    execution: PortfolioT4Decl,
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
}

/// Resource caps enforced on a [`PortfolioRunRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortfolioRunLimits {
    pub max_sleeves: usize,
    pub max_input_books: usize,
    pub max_rebalance_dates: usize,
    pub max_assets: usize,
    pub max_target_cells: usize,
    pub max_reconstruction_segments: usize,
    pub max_market_events: usize,
    pub max_event_chunks: usize,
    pub max_events_per_chunk: usize,
    pub max_book_levels: usize,
    pub max_reconciliation_snapshots: usize,
    pub max_mark_sessions: usize,
    pub max_mark_cells: usize,
    pub max_release_schedule_cells: usize,
    pub max_orders: usize,
    pub max_fills: usize,
    pub max_dependency_edges: usize,
    pub max_artifact_bytes: usize,
    pub max_task_allocation_bytes: usize,
}

impl PortfolioRunRequest {
    pub fn new(
        sleeves: Vec<PortfolioSleeveInput>,
        allocation: PortfolioAllocationDecl,
        window: DateRange,
        research_cutoff: Timestamp,
        data: PortfolioMarketDataDecl,
        execution: PortfolioT4Decl,
        limits: PortfolioRunLimits,
    ) -> Result<Self, PortfolioError> {
        let maxima = [
            limits.max_sleeves,
            limits.max_input_books,
            limits.max_rebalance_dates,
            limits.max_assets,
            limits.max_target_cells,
            limits.max_reconstruction_segments,
            limits.max_market_events,
            limits.max_event_chunks,
            limits.max_events_per_chunk,
            limits.max_book_levels,
            limits.max_reconciliation_snapshots,
            limits.max_mark_sessions,
            limits.max_mark_cells,
            limits.max_release_schedule_cells,
            limits.max_orders,
            limits.max_fills,
            limits.max_dependency_edges,
            limits.max_artifact_bytes,
            limits.max_task_allocation_bytes,
        ];
        if maxima.contains(&0) {
            return Err(invalid("all Portfolio request caps must be positive"));
        }
        if sleeves.is_empty() || sleeves.len() > limits.max_sleeves {
            return Err(invalid("sleeve count exceeds the declared cap"));
        }
        let book_count = sleeves.iter().try_fold(0usize, |sum, sleeve| {
            sum.checked_add(sleeve.ordered_opt_runs.len())
                .ok_or_else(|| invalid("input Book count overflows usize"))
        })?;
        if book_count == 0 || book_count > limits.max_input_books {
            return Err(invalid("input Book count exceeds the declared cap"));
        }
        let mut all_runs = HashSet::new();
        if sleeves
            .iter()
            .flat_map(|sleeve| &sleeve.ordered_opt_runs)
            .any(|id| !all_runs.insert(id.as_str()))
        {
            return Err(invalid("an OptRun id may occur only once in a request"));
        }
        let window_end_micros = u64::from(window.end().days())
            .checked_add(1)
            .and_then(|days| days.checked_mul(86_400_000_000))
            .and_then(|next_day| next_day.checked_sub(1))
            .ok_or_else(|| invalid("Portfolio request window end overflows Timestamp"))?;
        if research_cutoff.micros() < window_end_micros {
            return Err(invalid("research cutoff precedes the request window end"));
        }
        if data.reconstruction_segments.len() > limits.max_reconstruction_segments {
            return Err(invalid(
                "reconstruction segment count exceeds the declared cap",
            ));
        }
        data.validate_covers(window)?;
        allocation.resolved(sleeves.len())?;
        let request = Self {
            sleeves,
            allocation,
            window,
            research_cutoff,
            data,
            execution,
            max_sleeves: limits.max_sleeves,
            max_input_books: limits.max_input_books,
            max_rebalance_dates: limits.max_rebalance_dates,
            max_assets: limits.max_assets,
            max_target_cells: limits.max_target_cells,
            max_reconstruction_segments: limits.max_reconstruction_segments,
            max_market_events: limits.max_market_events,
            max_event_chunks: limits.max_event_chunks,
            max_events_per_chunk: limits.max_events_per_chunk,
            max_book_levels: limits.max_book_levels,
            max_reconciliation_snapshots: limits.max_reconciliation_snapshots,
            max_mark_sessions: limits.max_mark_sessions,
            max_mark_cells: limits.max_mark_cells,
            max_release_schedule_cells: limits.max_release_schedule_cells,
            max_orders: limits.max_orders,
            max_fills: limits.max_fills,
            max_dependency_edges: limits.max_dependency_edges,
            max_artifact_bytes: limits.max_artifact_bytes,
            max_task_allocation_bytes: limits.max_task_allocation_bytes,
        };
        request.checked_static_products()?;
        Ok(request)
    }

    pub fn validate(&self) -> Result<(), PortfolioError> {
        Self::new(
            self.sleeves.clone(),
            self.allocation.clone(),
            self.window,
            self.research_cutoff,
            self.data.clone(),
            self.execution.clone(),
            PortfolioRunLimits {
                max_sleeves: self.max_sleeves,
                max_input_books: self.max_input_books,
                max_rebalance_dates: self.max_rebalance_dates,
                max_assets: self.max_assets,
                max_target_cells: self.max_target_cells,
                max_reconstruction_segments: self.max_reconstruction_segments,
                max_market_events: self.max_market_events,
                max_event_chunks: self.max_event_chunks,
                max_events_per_chunk: self.max_events_per_chunk,
                max_book_levels: self.max_book_levels,
                max_reconciliation_snapshots: self.max_reconciliation_snapshots,
                max_mark_sessions: self.max_mark_sessions,
                max_mark_cells: self.max_mark_cells,
                max_release_schedule_cells: self.max_release_schedule_cells,
                max_orders: self.max_orders,
                max_fills: self.max_fills,
                max_dependency_edges: self.max_dependency_edges,
                max_artifact_bytes: self.max_artifact_bytes,
                max_task_allocation_bytes: self.max_task_allocation_bytes,
            },
        )?;
        Ok(())
    }

    fn checked_static_products(&self) -> Result<(), PortfolioError> {
        for (label, left, right, cap) in [
            (
                "target",
                self.max_rebalance_dates,
                self.max_assets,
                self.max_target_cells,
            ),
            (
                "mark",
                self.max_mark_sessions,
                self.max_assets,
                self.max_mark_cells,
            ),
            (
                "release schedule",
                self.max_orders,
                self.max_rebalance_dates,
                self.max_release_schedule_cells,
            ),
        ] {
            let product = left
                .checked_mul(right)
                .ok_or_else(|| invalid(format!("{label} cell arithmetic overflows usize")))?;
            if product > cap {
                return Err(invalid(format!(
                    "{label} cell cap is internally inconsistent"
                )));
            }
        }
        self.max_event_chunks
            .checked_mul(self.max_events_per_chunk)
            .filter(|value| *value >= self.max_market_events)
            .ok_or_else(|| invalid("event chunk caps cannot contain max_market_events"))?;
        Ok(())
    }

    pub fn deterministic_fingerprint(&self) -> Result<String, PortfolioError> {
        fingerprint(b"alfars.portfolio.request\0", self)
    }

    #[must_use]
    pub fn sleeves(&self) -> &[PortfolioSleeveInput] {
        &self.sleeves
    }
    #[must_use]
    pub const fn allocation(&self) -> &PortfolioAllocationDecl {
        &self.allocation
    }
    #[must_use]
    pub const fn window(&self) -> DateRange {
        self.window
    }
    #[must_use]
    pub const fn research_cutoff(&self) -> Timestamp {
        self.research_cutoff
    }
    #[must_use]
    pub const fn data(&self) -> &PortfolioMarketDataDecl {
        &self.data
    }
    #[must_use]
    pub const fn execution(&self) -> &PortfolioT4Decl {
        &self.execution
    }
    #[must_use]
    pub const fn max_sleeves(&self) -> usize {
        self.max_sleeves
    }
    #[must_use]
    pub const fn max_input_books(&self) -> usize {
        self.max_input_books
    }
    #[must_use]
    pub const fn max_rebalance_dates(&self) -> usize {
        self.max_rebalance_dates
    }
    #[must_use]
    pub const fn max_assets(&self) -> usize {
        self.max_assets
    }
    #[must_use]
    pub const fn max_target_cells(&self) -> usize {
        self.max_target_cells
    }
    #[must_use]
    pub const fn max_reconstruction_segments(&self) -> usize {
        self.max_reconstruction_segments
    }
    #[must_use]
    pub const fn max_market_events(&self) -> usize {
        self.max_market_events
    }
    #[must_use]
    pub const fn max_event_chunks(&self) -> usize {
        self.max_event_chunks
    }
    #[must_use]
    pub const fn max_events_per_chunk(&self) -> usize {
        self.max_events_per_chunk
    }
    #[must_use]
    pub const fn max_book_levels(&self) -> usize {
        self.max_book_levels
    }
    #[must_use]
    pub const fn max_reconciliation_snapshots(&self) -> usize {
        self.max_reconciliation_snapshots
    }
    #[must_use]
    pub const fn max_mark_sessions(&self) -> usize {
        self.max_mark_sessions
    }
    #[must_use]
    pub const fn max_mark_cells(&self) -> usize {
        self.max_mark_cells
    }
    #[must_use]
    pub const fn max_release_schedule_cells(&self) -> usize {
        self.max_release_schedule_cells
    }
    #[must_use]
    pub const fn max_orders(&self) -> usize {
        self.max_orders
    }
    #[must_use]
    pub const fn max_fills(&self) -> usize {
        self.max_fills
    }
    #[must_use]
    pub const fn max_dependency_edges(&self) -> usize {
        self.max_dependency_edges
    }
    #[must_use]
    pub const fn max_artifact_bytes(&self) -> usize {
        self.max_artifact_bytes
    }
    #[must_use]
    pub const fn max_task_allocation_bytes(&self) -> usize {
        self.max_task_allocation_bytes
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioBookBinding {
    sleeve_ordinal: u32,
    sleeve_name: String,
    sleeve_book_ordinal: u32,
    opt_run_id: OptRunId,
    rebalance_at: Timestamp,
    book_id: String,
    weight_artifact_id: String,
    strat_run_id: String,
    opt_source_commitment: String,
    research_cutoff_micros: u64,
    research_scope_id: String,
    market: String,
    calendar_fingerprint: String,
    return_dataset_name: String,
    source_name: String,
    source_configuration_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortfolioBookBindingInit {
    pub sleeve_ordinal: u32,
    pub sleeve_name: String,
    pub sleeve_book_ordinal: u32,
    pub opt_run_id: OptRunId,
    pub rebalance_at: Timestamp,
    pub book_id: String,
    pub weight_artifact_id: String,
    pub strat_run_id: String,
    pub opt_source_commitment: String,
    pub research_cutoff_micros: u64,
    pub research_scope_id: String,
    pub market: String,
    pub calendar_fingerprint: String,
    pub return_dataset_name: String,
    pub source_name: String,
    pub source_configuration_fingerprint: String,
}

#[derive(Debug)]
pub struct PortfolioCommittedBookSource<'a> {
    pub opt_run_id: &'a OptRunId,
    pub rebalance_at: Timestamp,
    pub book_id: &'a str,
    pub weight_artifact_id: &'a str,
    pub strat_run_id: &'a str,
    pub opt_source_commitment: &'a str,
    pub research_cutoff_micros: u64,
    pub research_scope_id: &'a str,
    pub market: &'a str,
    pub calendar_fingerprint: &'a str,
    pub return_dataset_name: &'a str,
    pub source_name: &'a str,
    pub source_configuration_fingerprint: &'a str,
}

impl PortfolioBookBinding {
    #[must_use]
    pub fn from_committed(init: PortfolioBookBindingInit) -> Self {
        Self {
            sleeve_ordinal: init.sleeve_ordinal,
            sleeve_name: init.sleeve_name,
            sleeve_book_ordinal: init.sleeve_book_ordinal,
            opt_run_id: init.opt_run_id,
            rebalance_at: init.rebalance_at,
            book_id: init.book_id,
            weight_artifact_id: init.weight_artifact_id,
            strat_run_id: init.strat_run_id,
            opt_source_commitment: init.opt_source_commitment,
            research_cutoff_micros: init.research_cutoff_micros,
            research_scope_id: init.research_scope_id,
            market: init.market,
            calendar_fingerprint: init.calendar_fingerprint,
            return_dataset_name: init.return_dataset_name,
            source_name: init.source_name,
            source_configuration_fingerprint: init.source_configuration_fingerprint,
        }
    }

    pub fn deterministic_fingerprint(&self) -> Result<String, PortfolioError> {
        fingerprint(b"alfars.portfolio.book-binding\0", self)
    }

    #[must_use]
    pub const fn sleeve_ordinal(&self) -> u32 {
        self.sleeve_ordinal
    }

    #[must_use]
    pub fn sleeve_name(&self) -> &str {
        &self.sleeve_name
    }

    #[must_use]
    pub const fn sleeve_book_ordinal(&self) -> u32 {
        self.sleeve_book_ordinal
    }

    #[must_use]
    pub const fn opt_run_id(&self) -> &OptRunId {
        &self.opt_run_id
    }

    #[must_use]
    pub const fn rebalance_at(&self) -> Timestamp {
        self.rebalance_at
    }

    #[must_use]
    pub fn strat_run_id(&self) -> &str {
        &self.strat_run_id
    }

    #[must_use]
    pub const fn research_cutoff_micros(&self) -> u64 {
        self.research_cutoff_micros
    }

    #[must_use]
    pub fn research_scope_id(&self) -> &str {
        &self.research_scope_id
    }

    #[must_use]
    pub fn market(&self) -> &str {
        &self.market
    }

    #[must_use]
    pub fn calendar_fingerprint(&self) -> &str {
        &self.calendar_fingerprint
    }

    #[must_use]
    pub fn return_dataset_name(&self) -> &str {
        &self.return_dataset_name
    }

    #[must_use]
    pub fn source_name(&self) -> &str {
        &self.source_name
    }

    #[must_use]
    pub fn source_configuration_fingerprint(&self) -> &str {
        &self.source_configuration_fingerprint
    }

    #[must_use]
    pub fn matches_committed_source(&self, source: &PortfolioCommittedBookSource<'_>) -> bool {
        &self.opt_run_id == source.opt_run_id
            && self.rebalance_at == source.rebalance_at
            && self.book_id == source.book_id
            && self.weight_artifact_id == source.weight_artifact_id
            && self.strat_run_id == source.strat_run_id
            && self.opt_source_commitment == source.opt_source_commitment
            && self.research_cutoff_micros == source.research_cutoff_micros
            && self.research_scope_id == source.research_scope_id
            && self.market == source.market
            && self.calendar_fingerprint == source.calendar_fingerprint
            && self.return_dataset_name == source.return_dataset_name
            && self.source_name == source.source_name
            && self.source_configuration_fingerprint == source.source_configuration_fingerprint
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioDateBinding {
    at: Timestamp,
    active_opt_runs: Vec<OptRunId>,
}

impl PortfolioDateBinding {
    #[must_use]
    pub const fn new(at: Timestamp, active_opt_runs: Vec<OptRunId>) -> Self {
        Self {
            at,
            active_opt_runs,
        }
    }

    #[must_use]
    pub const fn at(&self) -> Timestamp {
        self.at
    }

    #[must_use]
    pub fn active_opt_runs(&self) -> &[OptRunId] {
        &self.active_opt_runs
    }

    pub fn deterministic_fingerprint(&self) -> Result<String, PortfolioError> {
        fingerprint(b"alfars.portfolio.date-binding\0", self)
    }
}

#[derive(Debug, Clone)]
pub struct PortfolioTargetInputs {
    pub request_fingerprint: String,
    pub allocation_weights: Vec<f64>,
    pub input_bindings: Vec<PortfolioBookBinding>,
    pub date_bindings: Vec<PortfolioDateBinding>,
    pub dates: Vec<Timestamp>,
    pub instruments: Vec<InstrumentId>,
    pub weights: Vec<f64>,
    pub producer_code_hash: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioTargetSnapshot {
    id: PortfolioTargetId,
    request_fingerprint: String,
    allocation_weights: Vec<f64>,
    input_bindings: Vec<PortfolioBookBinding>,
    date_bindings: Vec<PortfolioDateBinding>,
    dates: Vec<Timestamp>,
    instruments: Vec<InstrumentId>,
    weights: Vec<f64>,
    producer_code_hash: String,
    deterministic_fingerprint: String,
}

impl PortfolioTargetSnapshot {
    pub fn new(inputs: PortfolioTargetInputs) -> Result<Self, PortfolioError> {
        let deterministic_fingerprint = fingerprint(
            b"alfars.portfolio.target\0",
            &UnsignedPortfolioTarget {
                request_fingerprint: &inputs.request_fingerprint,
                allocation_weights: &inputs.allocation_weights,
                input_bindings: &inputs.input_bindings,
                date_bindings: &inputs.date_bindings,
                dates: &inputs.dates,
                instruments: &inputs.instruments,
                weights: &inputs.weights,
                producer_code_hash: &inputs.producer_code_hash,
            },
        )?;
        let id = PortfolioTargetId::from_digest(deterministic_fingerprint.clone());
        let snapshot = Self {
            id,
            request_fingerprint: inputs.request_fingerprint,
            allocation_weights: inputs.allocation_weights,
            input_bindings: inputs.input_bindings,
            date_bindings: inputs.date_bindings,
            dates: inputs.dates,
            instruments: inputs.instruments,
            weights: inputs.weights,
            producer_code_hash: inputs.producer_code_hash,
            deterministic_fingerprint,
        };
        snapshot.validate_owner()?;
        Ok(snapshot)
    }

    #[must_use]
    pub const fn id(&self) -> &PortfolioTargetId {
        &self.id
    }
    #[must_use]
    pub fn request_fingerprint(&self) -> &str {
        &self.request_fingerprint
    }
    #[must_use]
    pub fn allocation_weights(&self) -> &[f64] {
        &self.allocation_weights
    }
    #[must_use]
    pub fn dates(&self) -> &[Timestamp] {
        &self.dates
    }
    #[must_use]
    pub fn instruments(&self) -> &[InstrumentId] {
        &self.instruments
    }
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
    #[must_use]
    pub fn active_opt_runs(&self, date_ordinal: usize) -> Option<&[OptRunId]> {
        self.date_bindings
            .get(date_ordinal)
            .map(|binding| binding.active_opt_runs.as_slice())
    }

    pub fn date_binding_fingerprint(&self, date_ordinal: usize) -> Result<String, PortfolioError> {
        self.date_bindings
            .get(date_ordinal)
            .ok_or_else(|| PortfolioError::OwnerConflict {
                detail: "Portfolio target date binding ordinal is absent".into(),
            })?
            .deterministic_fingerprint()
    }
    #[must_use]
    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    #[must_use]
    pub const fn input_binding_count(&self) -> usize {
        self.input_bindings.len()
    }

    #[must_use]
    pub fn input_bindings(&self) -> &[PortfolioBookBinding] {
        &self.input_bindings
    }

    pub fn input_binding_fingerprints(&self) -> Result<Vec<String>, PortfolioError> {
        let mut fingerprints = Vec::new();
        fingerprints
            .try_reserve_exact(self.input_bindings.len())
            .map_err(|_| PortfolioError::ResourceLimit {
                detail: "unable to reserve Portfolio input-binding fingerprints".into(),
            })?;
        for binding in &self.input_bindings {
            fingerprints.push(binding.deterministic_fingerprint()?);
        }
        Ok(fingerprints)
    }

    pub fn calendar_fingerprint(&self) -> Result<&str, PortfolioError> {
        let first = self
            .input_bindings
            .first()
            .ok_or_else(|| PortfolioError::OwnerConflict {
                detail: "Portfolio target has no committed Book binding".into(),
            })?;
        if self
            .input_bindings
            .iter()
            .any(|binding| binding.calendar_fingerprint != first.calendar_fingerprint)
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio target Book bindings disagree on calendar identity".into(),
            });
        }
        Ok(&first.calendar_fingerprint)
    }

    pub fn validate_daily_market_authority(
        &self,
        research_cutoff_micros: u64,
        market: &str,
        calendar_fingerprint: &str,
        return_dataset_name: &str,
        source_name: &str,
        source_configuration_fingerprint: &str,
    ) -> Result<(), PortfolioError> {
        if self.input_bindings.iter().any(|binding| {
            binding.research_cutoff_micros != research_cutoff_micros
                || binding.market != market
                || binding.calendar_fingerprint != calendar_fingerprint
                || binding.return_dataset_name != return_dataset_name
                || binding.source_name != source_name
                || binding.source_configuration_fingerprint != source_configuration_fingerprint
        }) {
            return Err(PortfolioError::SourceMismatch {
                detail: "Portfolio daily market authority differs from a committed Book binding"
                    .into(),
            });
        }
        Ok(())
    }

    pub fn validate_owner(&self) -> Result<(), PortfolioError> {
        if self.request_fingerprint.len() != 64
            || self.producer_code_hash.len() != 64
            || self.allocation_weights.is_empty()
            || self
                .allocation_weights
                .iter()
                .any(|weight| !weight.is_finite() || *weight <= 0.0)
            || (fixed_order_sum(&self.allocation_weights) - 1.0).abs() > 1e-12
            || self.input_bindings.is_empty()
            || self.date_bindings.len() != self.dates.len()
            || self.dates.is_empty()
            || !self.dates.windows(2).all(|pair| pair[0] < pair[1])
            || self.instruments.is_empty()
            || !self.instruments.windows(2).all(|pair| pair[0] < pair[1])
            || self.weights.len()
                != self
                    .dates
                    .len()
                    .checked_mul(self.instruments.len())
                    .ok_or_else(|| PortfolioError::ResourceLimit {
                        detail: "Portfolio target cell count overflow".into(),
                    })?
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio target owner shape is invalid".into(),
            });
        }
        for binding in &self.input_bindings {
            binding.deterministic_fingerprint()?;
        }
        for (at, binding) in self.dates.iter().zip(&self.date_bindings) {
            if binding.at != *at || binding.active_opt_runs.len() != self.allocation_weights.len() {
                return Err(PortfolioError::OwnerConflict {
                    detail: "Portfolio target date binding differs from its schedule".into(),
                });
            }
            binding.deterministic_fingerprint()?;
        }
        for row in self.weights.chunks_exact(self.instruments.len()) {
            if row
                .iter()
                .any(|weight| !weight.is_finite() || *weight < 0.0)
                || (fixed_order_sum(row) - 1.0).abs() > 1e-12
            {
                return Err(PortfolioError::OwnerConflict {
                    detail: "Portfolio target row is not finite long-only and fully invested"
                        .into(),
                });
            }
        }
        let fingerprint = fingerprint(
            b"alfars.portfolio.target\0",
            &UnsignedPortfolioTarget {
                request_fingerprint: &self.request_fingerprint,
                allocation_weights: &self.allocation_weights,
                input_bindings: &self.input_bindings,
                date_bindings: &self.date_bindings,
                dates: &self.dates,
                instruments: &self.instruments,
                weights: &self.weights,
                producer_code_hash: &self.producer_code_hash,
            },
        )?;
        if self.id.as_str() != fingerprint || self.deterministic_fingerprint != fingerprint {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio target identity differs from its payload".into(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct ResolvedPortfolioBook {
    pub binding: PortfolioBookBinding,
    pub instruments: Vec<InstrumentId>,
    pub weights: Vec<f64>,
}

impl ResolvedPortfolioBook {
    #[must_use]
    pub const fn new(
        binding: PortfolioBookBinding,
        instruments: Vec<InstrumentId>,
        weights: Vec<f64>,
    ) -> Self {
        Self {
            binding,
            instruments,
            weights,
        }
    }
}

#[derive(Serialize)]
struct UnsignedPortfolioTarget<'a> {
    request_fingerprint: &'a str,
    allocation_weights: &'a [f64],
    input_bindings: &'a [PortfolioBookBinding],
    date_bindings: &'a [PortfolioDateBinding],
    dates: &'a [Timestamp],
    instruments: &'a [InstrumentId],
    weights: &'a [f64],
    producer_code_hash: &'a str,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legacy::exec_decls::{
        MatchingLocalTimeOfDay as LocalTimeOfDay, SessionDecl, TriggerSemanticsDecl,
    };
    use alfars_core::time::Date;

    fn hash(byte: u8) -> String {
        format!("{byte:02x}").repeat(32)
    }

    fn at(date: Date) -> Timestamp {
        Timestamp::from_micros(date.days() as u64 * 86_400_000_000 + 34_200_000_000)
    }

    fn matching() -> MatchingDecl {
        MatchingDecl {
            mode: MatchMode::TickLob,
            participation: ParticipationDecl::Clamp { max_ratio: 0.1 },
            limit_move: LimitMoveDecl::Enabled,
            auction_inclusion: AuctionDecl::Exclude,
            reopening_assumption: ReopeningDecl::ContinuousFromFirstTrade,
            zero_share_policy: ZeroSharePolicy::RoundToBoardLot,
            trigger_semantics: TriggerSemanticsDecl {
                trigger_separate_from_fill: true,
            },
            deadline_policy: DeadlinePolicy::Carry,
            queueing: QueueingDecl::Fifo,
            cross_book: CrossBookDecl::SelfCrossGuard,
            bar_path: BarPathDecl::BarClose,
            block_basket: BlockBasketDecl::Exclude,
            sessions: SessionDecl {
                market: "CN".into(),
                continuous: vec![
                    (
                        LocalTimeOfDay::from_hms(9, 30, 0),
                        LocalTimeOfDay::from_hms(11, 30, 0),
                    ),
                    (
                        LocalTimeOfDay::from_hms(13, 0, 0),
                        LocalTimeOfDay::from_hms(15, 0, 0),
                    ),
                ],
            },
        }
    }

    fn request(
        sleeves: Vec<PortfolioSleeveInput>,
        allocation: PortfolioAllocationDecl,
        start: Date,
        end: Date,
    ) -> PortfolioRunRequest {
        PortfolioRunRequest::new(
            sleeves,
            allocation,
            DateRange::new(start, end).unwrap(),
            Timestamp::from_micros((end.days() as u64 + 1) * 86_400_000_000 - 1),
            PortfolioMarketDataDecl::new(
                "cn-daily".into(),
                "cn-tick".into(),
                "cn-rules".into(),
                vec![
                    PortfolioReconstructionSegmentDecl::new(
                        DateRange::new(start, end).unwrap(),
                        PortfolioBookReconstructionDecl::DepthSnapshot10,
                    )
                    .unwrap(),
                ],
            )
            .unwrap(),
            PortfolioT4Decl::historical_cn_v1(
                matching(),
                OrderExecutionModel {
                    benchmark: ExecutionBenchmark::CanonicalDailyVwap,
                    sizing: SizingPolicy::FixedAtDecision,
                },
                PortfolioSizingSourceDecl::PreviousSessionCloseV1,
                PortfolioMarkPolicy::LastTradeOrObservedAuctionThenPreviousCloseV1,
                PortfolioCostDecl::new(0.0003, 5.0, 0.0, 0.0005).unwrap(),
                1_000_000.0,
            )
            .unwrap(),
            PortfolioRunLimits {
                max_sleeves: 4,
                max_input_books: 16,
                max_rebalance_dates: 16,
                max_assets: 16,
                max_target_cells: 256,
                max_reconstruction_segments: 4,
                max_market_events: 10_000,
                max_event_chunks: 100,
                max_events_per_chunk: 100,
                max_book_levels: 100,
                max_reconciliation_snapshots: 100,
                max_mark_sessions: 16,
                max_mark_cells: 256,
                max_release_schedule_cells: 160_000,
                max_orders: 10_000,
                max_fills: 10_000,
                max_dependency_edges: 1_000,
                max_artifact_bytes: 1_000_000,
                max_task_allocation_bytes: 16_000_000,
            },
        )
        .unwrap()
    }

    fn binding(
        sleeve: u32,
        name: &str,
        book: u32,
        run: &OptRunId,
        rebalance_at: Timestamp,
        research_cutoff: Timestamp,
    ) -> PortfolioBookBinding {
        PortfolioBookBinding {
            sleeve_ordinal: sleeve,
            sleeve_name: name.into(),
            sleeve_book_ordinal: book,
            opt_run_id: run.clone(),
            rebalance_at,
            book_id: hash(20 + sleeve as u8),
            weight_artifact_id: hash(30 + book as u8),
            strat_run_id: hash(40 + sleeve as u8),
            opt_source_commitment: hash(50 + book as u8),
            research_cutoff_micros: research_cutoff.micros(),
            research_scope_id: hash(60),
            market: "CN".into(),
            calendar_fingerprint: hash(61),
            return_dataset_name: "cn-daily".into(),
            source_name: "tushare".into(),
            source_configuration_fingerprint: hash(62),
        }
    }

    #[test]
    fn portfolio_t4_allocation_equal_fixed_owner_exact() {
        let equal = PortfolioAllocationDecl::Equal.resolved(3).unwrap();
        assert_eq!(equal.len(), 3);
        assert!((fixed_order_sum(&equal) - 1.0).abs() <= 1e-12);
        assert_eq!(equal[2], 1.0 - fixed_order_sum(&equal[..2]));

        let original = vec![0.2, 0.3, 0.5];
        let fixed = PortfolioAllocationDecl::Fixed {
            weights: original.clone(),
        }
        .resolved(3)
        .unwrap();
        assert_eq!(fixed, original);
        assert!(
            PortfolioAllocationDecl::Fixed {
                weights: vec![0.2, 0.3, 0.49],
            }
            .resolved(3)
            .is_err()
        );
    }

    #[test]
    fn portfolio_t4_request_cutoff_final_instant_exact() {
        let date = Date::from_civil(2025, 1, 2).unwrap();
        let run = OptRunId::parse(&hash(1)).unwrap();
        let mut request = request(
            vec![PortfolioSleeveInput::new("alpha".into(), vec![run]).unwrap()],
            PortfolioAllocationDecl::Equal,
            date,
            date,
        );
        let final_instant = Timestamp::from_civil_utc(2025, 1, 2, 23, 59, 59, 999_999).unwrap();
        let immediately_before =
            Timestamp::from_civil_utc(2025, 1, 2, 23, 59, 59, 999_998).unwrap();
        let midnight = Timestamp::from_civil_utc(2025, 1, 2, 0, 0, 0, 0).unwrap();

        request.research_cutoff = final_instant;
        request.validate().unwrap();

        request.research_cutoff = immediately_before;
        assert_eq!(
            request.validate(),
            Err(PortfolioError::InvalidRequest {
                detail: "research cutoff precedes the request window end".into(),
            })
        );

        request.research_cutoff = midnight;
        assert_eq!(
            request.validate(),
            Err(PortfolioError::InvalidRequest {
                detail: "research cutoff precedes the request window end".into(),
            })
        );
    }

    #[test]
    fn portfolio_t4_target_snapshot_owner_validation_and_tamper_rejection() {
        let d1 = Date::from_civil(2025, 1, 2).unwrap();
        let a1 = OptRunId::parse(&hash(1)).unwrap();
        let req = request(
            vec![PortfolioSleeveInput::new("alpha".into(), vec![a1.clone()]).unwrap()],
            PortfolioAllocationDecl::Equal,
            d1,
            d1,
        );
        let cutoff = req.research_cutoff();
        let snapshot = PortfolioTargetSnapshot::new(PortfolioTargetInputs {
            request_fingerprint: req.deterministic_fingerprint().unwrap(),
            allocation_weights: vec![1.0],
            input_bindings: vec![binding(0, "alpha", 0, &a1, at(d1), cutoff)],
            date_bindings: vec![PortfolioDateBinding::new(at(d1), vec![a1.clone()])],
            dates: vec![at(d1)],
            instruments: vec![InstrumentId::new(1), InstrumentId::new(2)],
            weights: vec![0.6, 0.4],
            producer_code_hash: hash(99),
        })
        .unwrap();
        snapshot.validate_owner().unwrap();
        assert_eq!(snapshot.id().as_str(), snapshot.deterministic_fingerprint());
        assert_eq!(snapshot.active_opt_runs(0).unwrap(), &[a1]);

        let mut tampered = snapshot.clone();
        tampered.weights[0] = 0.59;
        assert!(tampered.validate_owner().is_err());
    }
}
