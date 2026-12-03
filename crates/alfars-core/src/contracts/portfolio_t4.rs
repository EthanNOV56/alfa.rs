//! Portfolio errors, Side, and durable multi-Book Portfolio -> T4 declarations.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Side {
    Buy,
    Sell,
}

impl From<Side> for crate::contracts::exec::OrderSide {
    fn from(value: Side) -> Self {
        match value {
            Side::Buy => Self::Buy,
            Side::Sell => Self::Sell,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum PortfolioError {
    ConservationViolated {
        detail: String,
    },
    AlignmentInvalid {
        book: String,
        reason: String,
    },
    MergeConflict {
        instrument: crate::ids::InstrumentId,
    },
    PriceUnavailable {
        reason: String,
    },
    SemanticsUndefined {
        instrument: crate::ids::InstrumentId,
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

use crate::contracts::exec_decls::{
    AuctionDecl, AuctionPhase, BarPathDecl, BlockBasketDecl, CrossBookDecl, DeadlinePolicy,
    ExecutionBenchmark, LimitMoveDecl, MatchMode, MatchingDecl, OrderExecutionModel,
    ParticipationDecl, QueueingDecl, ReopeningDecl, SizingPolicy, ZeroSharePolicy,
};
use crate::contracts::opt_ids::OptRunId;
use crate::ids::InstrumentId;
use crate::temporal::{Date, DateRange, Timestamp};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashSet};

macro_rules! portfolio_id {
    ($name:ident) => {
        #[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(#[serde(deserialize_with = "crate::resource::deserialize_string")] String);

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
    let payload = crate::owner_wire::canonical_owner_wire(value).map_err(|error| {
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

pub fn project_long_only_weights(original: &[f64]) -> Result<Vec<f64>, PortfolioError> {
    const TOLERANCE: f64 = 1e-12;
    let mut effective = Vec::new();
    effective
        .try_reserve_exact(original.len())
        .map_err(|_| PortfolioError::ResourceLimit {
            detail: "effective long-only weight allocation failed".into(),
        })?;
    let mut projected_negative_mass = 0.0_f64;
    for &weight in original {
        if !weight.is_finite() || weight < -TOLERANCE {
            return Err(invalid(format!(
                "long-only weight lies outside the fixed numerical-zero bridge: weight={weight:.17e}"
            )));
        }
        if weight <= 0.0 {
            if weight < 0.0 {
                projected_negative_mass += -weight;
                if !projected_negative_mass.is_finite() || projected_negative_mass > TOLERANCE {
                    return Err(invalid(format!(
                        "aggregate projected negative mass exceeds the fixed numerical-zero bridge: mass={projected_negative_mass:.17e}"
                    )));
                }
            }
            effective.push(0.0);
        } else {
            effective.push(weight);
        }
    }
    let effective_sum = fixed_order_sum(&effective);
    if !effective_sum.is_finite() || (effective_sum - 1.0).abs() > TOLERANCE {
        return Err(invalid(format!(
            "effective long-only weights are not fully invested: sum={effective_sum:.17e}"
        )));
    }
    Ok(effective)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum PortfolioAllocationDecl {
    Equal,
    Fixed {
        #[serde(deserialize_with = "crate::resource::deserialize_vec")]
        weights: Vec<f64>,
    },
}

impl PortfolioAllocationDecl {
    pub fn weights(&self) -> Option<&[f64]> {
        match self {
            Self::Equal => None,
            Self::Fixed { weights } => Some(weights),
        }
    }

    fn resolved(&self, sleeves: usize) -> Result<Vec<f64>, PortfolioError> {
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
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    name: String,
    #[serde(deserialize_with = "crate::resource::deserialize_vec")]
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

    pub fn name(&self) -> &str {
        &self.name
    }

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
        if window.start > window.end {
            return Err(invalid("reconstruction segment window is empty"));
        }
        Ok(Self {
            window,
            reconstruction,
        })
    }

    pub fn window(&self) -> DateRange {
        self.window
    }

    pub fn reconstruction(&self) -> PortfolioBookReconstructionDecl {
        self.reconstruction
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioMarketDataDecl {
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    market_dataset: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    tick_dataset: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    rule_catalog: String,
    #[serde(deserialize_with = "crate::resource::deserialize_vec")]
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
            if pair[0].window.end >= pair[1].window.start {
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

    pub fn market_dataset(&self) -> &str {
        &self.market_dataset
    }

    pub fn tick_dataset(&self) -> &str {
        &self.tick_dataset
    }

    pub fn rule_catalog(&self) -> &str {
        &self.rule_catalog
    }

    pub fn reconstruction_segments(&self) -> &[PortfolioReconstructionSegmentDecl] {
        &self.reconstruction_segments
    }

    fn validate_covers(&self, request_window: DateRange) -> Result<(), PortfolioError> {
        let first = self
            .reconstruction_segments
            .first()
            .expect("validated nonempty");
        let last = self
            .reconstruction_segments
            .last()
            .expect("validated nonempty");
        if first.window.start != request_window.start || last.window.end != request_window.end {
            return Err(invalid(
                "reconstruction segments must cover the request window exactly",
            ));
        }
        for pair in self.reconstruction_segments.windows(2) {
            if pair[0].window.end.add_days(1) != Some(pair[1].window.start) {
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

    pub fn commission_rate(&self) -> f64 {
        self.commission_rate
    }
    pub fn minimum_commission(&self) -> f64 {
        self.minimum_commission
    }
    pub fn fixed_fee_per_order(&self) -> f64 {
        self.fixed_fee_per_order
    }
    pub fn sell_stamp_rate(&self) -> f64 {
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

    pub fn matching(&self) -> &MatchingDecl {
        &self.matching
    }

    pub fn order_execution_model(&self) -> OrderExecutionModel {
        self.order_execution_model
    }

    pub fn sizing_source(&self) -> PortfolioSizingSourceDecl {
        self.sizing_source
    }

    pub fn mark_policy(&self) -> PortfolioMarkPolicy {
        self.mark_policy
    }

    pub fn cost(&self) -> PortfolioCostDecl {
        self.cost
    }

    pub fn initial_cash(&self) -> f64 {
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
    #[serde(deserialize_with = "crate::resource::deserialize_vec")]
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

impl PortfolioRunRequest {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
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
    ) -> Result<Self, PortfolioError> {
        let maxima = [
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
        ];
        if maxima.contains(&0) {
            return Err(invalid("all Portfolio request caps must be positive"));
        }
        if sleeves.is_empty() || sleeves.len() > max_sleeves {
            return Err(invalid("sleeve count exceeds the declared cap"));
        }
        let book_count = sleeves.iter().try_fold(0usize, |sum, sleeve| {
            sum.checked_add(sleeve.ordered_opt_runs.len())
                .ok_or_else(|| invalid("input Book count overflows usize"))
        })?;
        if book_count == 0 || book_count > max_input_books {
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
        let window_end_micros = u64::from(window.end.days())
            .checked_add(1)
            .and_then(|days| days.checked_mul(86_400_000_000))
            .and_then(|next_day| next_day.checked_sub(1))
            .ok_or_else(|| invalid("Portfolio request window end overflows Timestamp"))?;
        if research_cutoff.micros() < window_end_micros {
            return Err(invalid("research cutoff precedes the request window end"));
        }
        if data.reconstruction_segments.len() > max_reconstruction_segments {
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
            self.max_sleeves,
            self.max_input_books,
            self.max_rebalance_dates,
            self.max_assets,
            self.max_target_cells,
            self.max_reconstruction_segments,
            self.max_market_events,
            self.max_event_chunks,
            self.max_events_per_chunk,
            self.max_book_levels,
            self.max_reconciliation_snapshots,
            self.max_mark_sessions,
            self.max_mark_cells,
            self.max_release_schedule_cells,
            self.max_orders,
            self.max_fills,
            self.max_dependency_edges,
            self.max_artifact_bytes,
            self.max_task_allocation_bytes,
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

    pub fn sleeves(&self) -> &[PortfolioSleeveInput] {
        &self.sleeves
    }
    pub fn allocation(&self) -> &PortfolioAllocationDecl {
        &self.allocation
    }
    pub fn window(&self) -> DateRange {
        self.window
    }
    pub fn research_cutoff(&self) -> Timestamp {
        self.research_cutoff
    }
    pub fn data(&self) -> &PortfolioMarketDataDecl {
        &self.data
    }
    pub fn execution(&self) -> &PortfolioT4Decl {
        &self.execution
    }
    pub fn max_sleeves(&self) -> usize {
        self.max_sleeves
    }
    pub fn max_input_books(&self) -> usize {
        self.max_input_books
    }
    pub fn max_rebalance_dates(&self) -> usize {
        self.max_rebalance_dates
    }
    pub fn max_assets(&self) -> usize {
        self.max_assets
    }
    pub fn max_target_cells(&self) -> usize {
        self.max_target_cells
    }
    pub fn max_reconstruction_segments(&self) -> usize {
        self.max_reconstruction_segments
    }
    pub fn max_market_events(&self) -> usize {
        self.max_market_events
    }
    pub fn max_event_chunks(&self) -> usize {
        self.max_event_chunks
    }
    pub fn max_events_per_chunk(&self) -> usize {
        self.max_events_per_chunk
    }
    pub fn max_book_levels(&self) -> usize {
        self.max_book_levels
    }
    pub fn max_reconciliation_snapshots(&self) -> usize {
        self.max_reconciliation_snapshots
    }
    pub fn max_mark_sessions(&self) -> usize {
        self.max_mark_sessions
    }
    pub fn max_mark_cells(&self) -> usize {
        self.max_mark_cells
    }
    pub fn max_release_schedule_cells(&self) -> usize {
        self.max_release_schedule_cells
    }
    pub fn max_orders(&self) -> usize {
        self.max_orders
    }
    pub fn max_fills(&self) -> usize {
        self.max_fills
    }
    pub fn max_dependency_edges(&self) -> usize {
        self.max_dependency_edges
    }
    pub fn max_artifact_bytes(&self) -> usize {
        self.max_artifact_bytes
    }
    pub fn max_task_allocation_bytes(&self) -> usize {
        self.max_task_allocation_bytes
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioBookBinding {
    sleeve_ordinal: u32,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    sleeve_name: String,
    sleeve_book_ordinal: u32,
    opt_run_id: OptRunId,
    rebalance_at: Timestamp,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    book_id: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    weight_artifact_id: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    strat_run_id: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    opt_source_commitment: String,
    research_cutoff_micros: u64,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    research_scope_id: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    market: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    calendar_fingerprint: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    return_dataset_name: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    source_name: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    source_configuration_fingerprint: String,
}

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
    #[allow(clippy::too_many_arguments)]
    pub fn from_committed(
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
    ) -> Self {
        Self {
            sleeve_ordinal,
            sleeve_name,
            sleeve_book_ordinal,
            opt_run_id,
            rebalance_at,
            book_id,
            weight_artifact_id,
            strat_run_id,
            opt_source_commitment,
            research_cutoff_micros,
            research_scope_id,
            market,
            calendar_fingerprint,
            return_dataset_name,
            source_name,
            source_configuration_fingerprint,
        }
    }

    fn deterministic_fingerprint(&self) -> Result<String, PortfolioError> {
        fingerprint(b"alfars.portfolio.book-binding\0", self)
    }

    pub fn opt_run_id(&self) -> &OptRunId {
        &self.opt_run_id
    }

    pub fn strat_run_id(&self) -> &str {
        &self.strat_run_id
    }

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
    #[serde(deserialize_with = "crate::resource::deserialize_vec")]
    active_opt_runs: Vec<OptRunId>,
}

impl PortfolioDateBinding {
    pub fn deterministic_fingerprint(&self) -> Result<String, PortfolioError> {
        fingerprint(b"alfars.portfolio.date-binding\0", self)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioTargetSnapshot {
    id: PortfolioTargetId,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    request_fingerprint: String,
    #[serde(deserialize_with = "crate::resource::deserialize_vec")]
    allocation_weights: Vec<f64>,
    #[serde(deserialize_with = "crate::resource::deserialize_vec")]
    input_bindings: Vec<PortfolioBookBinding>,
    #[serde(deserialize_with = "crate::resource::deserialize_vec")]
    date_bindings: Vec<PortfolioDateBinding>,
    #[serde(deserialize_with = "crate::resource::deserialize_vec")]
    dates: Vec<Timestamp>,
    #[serde(deserialize_with = "crate::resource::deserialize_vec")]
    instruments: Vec<InstrumentId>,
    #[serde(deserialize_with = "crate::resource::deserialize_vec")]
    weights: Vec<f64>,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    producer_code_hash: String,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    deterministic_fingerprint: String,
}

impl PortfolioTargetSnapshot {
    pub fn id(&self) -> &PortfolioTargetId {
        &self.id
    }
    pub fn request_fingerprint(&self) -> &str {
        &self.request_fingerprint
    }
    pub fn allocation_weights(&self) -> &[f64] {
        &self.allocation_weights
    }
    pub fn dates(&self) -> &[Timestamp] {
        &self.dates
    }
    pub fn instruments(&self) -> &[InstrumentId] {
        &self.instruments
    }
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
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
    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    pub fn input_binding_count(&self) -> usize {
        self.input_bindings.len()
    }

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

    #[allow(clippy::too_many_arguments)]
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
    pub fn new(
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

fn portfolio_producer_code_hash() -> String {
    let mut hash = Sha256::new();
    hash.update(b"alfars.portfolio.producer\0");
    hash.update(env!("CARGO_PKG_VERSION").as_bytes());
    hash.update(crate::build_info::git_hash().as_bytes());
    format!("{:x}", hash.finalize())
}

pub fn build_portfolio_target(
    request: &PortfolioRunRequest,
    sleeve_books: &[Vec<ResolvedPortfolioBook>],
) -> Result<PortfolioTargetSnapshot, PortfolioError> {
    if sleeve_books.len() != request.sleeves.len() {
        return Err(PortfolioError::SourceMismatch {
            detail: "resolved sleeve count differs from the immutable request".into(),
        });
    }
    let allocation_weights = request.allocation.resolved(request.sleeves.len())?;
    let mut input_bindings = Vec::new();
    input_bindings
        .try_reserve_exact(
            sleeve_books
                .iter()
                .try_fold(0usize, |sum, books| sum.checked_add(books.len()))
                .ok_or_else(|| invalid("resolved input binding count overflows usize"))?,
        )
        .map_err(|_| PortfolioError::ResourceLimit {
            detail: "unable to reserve Portfolio input bindings".into(),
        })?;
    let mut output_dates = BTreeSet::new();
    let mut union_instruments = BTreeSet::new();
    let mut common_first = None;
    let mut common_source: Option<(u64, String, String, String, String, String, String)> = None;

    for (sleeve_ordinal, (declared, books)) in request.sleeves.iter().zip(sleeve_books).enumerate()
    {
        if books.len() != declared.ordered_opt_runs.len() || books.is_empty() {
            return Err(PortfolioError::SourceMismatch {
                detail: format!("resolved Book roster differs for sleeve {}", declared.name),
            });
        }
        if !books
            .windows(2)
            .all(|pair| pair[0].binding.rebalance_at < pair[1].binding.rebalance_at)
        {
            return Err(PortfolioError::SourceMismatch {
                detail: format!(
                    "rebalance instants are not strictly increasing for sleeve {}",
                    declared.name
                ),
            });
        }
        let first = books[0].binding.rebalance_at;
        if common_first
            .replace(first)
            .is_some_and(|expected| expected != first)
        {
            return Err(PortfolioError::SourceMismatch {
                detail: "all sleeves must have the same first rebalance instant".into(),
            });
        }
        for (book_ordinal, (expected_id, book)) in
            declared.ordered_opt_runs.iter().zip(books).enumerate()
        {
            if &book.binding.opt_run_id != expected_id
                || book.binding.sleeve_ordinal != sleeve_ordinal as u32
                || book.binding.sleeve_book_ordinal != book_ordinal as u32
                || book.binding.sleeve_name != declared.name
            {
                return Err(PortfolioError::SourceMismatch {
                    detail: "resolved Book binding does not match request order".into(),
                });
            }
            book.binding.deterministic_fingerprint()?;
            let source_identity = (
                book.binding.research_cutoff_micros,
                book.binding.research_scope_id.clone(),
                book.binding.market.clone(),
                book.binding.calendar_fingerprint.clone(),
                book.binding.return_dataset_name.clone(),
                book.binding.source_name.clone(),
                book.binding.source_configuration_fingerprint.clone(),
            );
            if source_identity.0 != request.research_cutoff.micros()
                || source_identity.2 != "CN"
                || source_identity.4 != request.data.market_dataset
            {
                return Err(PortfolioError::SourceMismatch {
                    detail: "committed Book cutoff/market/daily dataset differs from the Portfolio request".into(),
                });
            }
            if let Some(expected) = &common_source {
                if expected != &source_identity {
                    return Err(PortfolioError::SourceMismatch {
                        detail: "committed Books do not share one cutoff/scope/market/calendar/daily-source identity".into(),
                    });
                }
            } else {
                common_source = Some(source_identity);
            }
            if book.instruments.len() != book.weights.len()
                || book.instruments.is_empty()
                || !book.instruments.windows(2).all(|pair| pair[0] < pair[1])
            {
                return Err(PortfolioError::SourceMismatch {
                    detail: "resolved Book axis is empty, unsorted, duplicated, or misaligned"
                        .into(),
                });
            }
            let effective = project_long_only_weights(&book.weights)?;
            if effective != book.weights {
                return Err(PortfolioError::SourceMismatch {
                    detail: "resolved Book weights were not projected through the shared numerical bridge".into(),
                });
            }
            let date = Date::from_timestamp(&book.binding.rebalance_at);
            if date >= request.window.start && date <= request.window.end {
                output_dates.insert(book.binding.rebalance_at);
            }
            union_instruments.extend(book.instruments.iter().copied());
            input_bindings.push(book.binding.clone());
        }
    }

    let dates = output_dates.into_iter().collect::<Vec<_>>();
    let instruments = union_instruments.into_iter().collect::<Vec<_>>();
    if dates.is_empty() || dates.len() > request.max_rebalance_dates {
        return Err(invalid(
            "Portfolio target date count is empty or exceeds its cap",
        ));
    }
    if instruments.is_empty() || instruments.len() > request.max_assets {
        return Err(invalid("Portfolio target axis is empty or exceeds its cap"));
    }
    let cell_count = dates
        .len()
        .checked_mul(instruments.len())
        .filter(|cells| *cells <= request.max_target_cells)
        .ok_or_else(|| invalid("Portfolio target cell count exceeds its cap"))?;
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(cell_count)
        .map_err(|_| PortfolioError::ResourceLimit {
            detail: "unable to reserve Portfolio target cells".into(),
        })?;
    weights.resize(cell_count, 0.0);
    let mut date_bindings = Vec::new();
    date_bindings
        .try_reserve_exact(dates.len())
        .map_err(|_| PortfolioError::ResourceLimit {
            detail: "unable to reserve Portfolio date bindings".into(),
        })?;
    let mut cursors = vec![0usize; sleeve_books.len()];
    for (date_ordinal, at) in dates.iter().copied().enumerate() {
        let mut active_opt_runs = Vec::new();
        active_opt_runs
            .try_reserve_exact(sleeve_books.len())
            .map_err(|_| PortfolioError::ResourceLimit {
                detail: "unable to reserve active OptRun roster".into(),
            })?;
        let row =
            &mut weights[date_ordinal * instruments.len()..(date_ordinal + 1) * instruments.len()];
        for (sleeve_ordinal, books) in sleeve_books.iter().enumerate() {
            while cursors[sleeve_ordinal] + 1 < books.len()
                && books[cursors[sleeve_ordinal] + 1].binding.rebalance_at <= at
            {
                cursors[sleeve_ordinal] += 1;
            }
            let active = &books[cursors[sleeve_ordinal]];
            if active.binding.rebalance_at > at {
                return Err(PortfolioError::SourceMismatch {
                    detail: "a target date has no active Book in every sleeve".into(),
                });
            }
            active_opt_runs.push(active.binding.opt_run_id.clone());
            for (&instrument, &source_weight) in active.instruments.iter().zip(&active.weights) {
                let target_index = instruments
                    .binary_search(&instrument)
                    .expect("union axis contains every source instrument");
                row[target_index] += allocation_weights[sleeve_ordinal] * source_weight;
            }
        }
        if row
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
            || (fixed_order_sum(row) - 1.0).abs() > 1e-12
        {
            return Err(invalid(
                "constructed Portfolio target row is not long-only and fully invested",
            ));
        }
        let binding = PortfolioDateBinding {
            at,
            active_opt_runs,
        };
        binding.deterministic_fingerprint()?;
        date_bindings.push(binding);
    }

    let request_fingerprint = request.deterministic_fingerprint()?;
    let producer_code_hash = portfolio_producer_code_hash();
    let unsigned = UnsignedPortfolioTarget {
        request_fingerprint: &request_fingerprint,
        allocation_weights: &allocation_weights,
        input_bindings: &input_bindings,
        date_bindings: &date_bindings,
        dates: &dates,
        instruments: &instruments,
        weights: &weights,
        producer_code_hash: &producer_code_hash,
    };
    let deterministic_fingerprint = fingerprint(b"alfars.portfolio.target\0", &unsigned)?;
    let id = PortfolioTargetId::from_digest(deterministic_fingerprint.clone());
    Ok(PortfolioTargetSnapshot {
        id,
        request_fingerprint,
        allocation_weights,
        input_bindings,
        date_bindings,
        dates,
        instruments,
        weights,
        producer_code_hash,
        deterministic_fingerprint,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::exec_decls::{
        MatchingLocalTimeOfDay as LocalTimeOfDay, SessionDecl, TriggerSemanticsDecl,
    };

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
            4,
            16,
            16,
            16,
            256,
            4,
            10_000,
            100,
            100,
            100,
            100,
            16,
            256,
            160_000,
            10_000,
            10_000,
            1_000,
            1_000_000,
            16_000_000,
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
    fn portfolio_t4_target_equal_fixed_owner_exact() {
        let d1 = Date::from_civil(2025, 1, 2).unwrap();
        let d2 = Date::from_civil(2025, 1, 3).unwrap();
        let d3 = Date::from_civil(2025, 1, 6).unwrap();
        let a1 = OptRunId::parse(&hash(1)).unwrap();
        let a2 = OptRunId::parse(&hash(2)).unwrap();
        let b1 = OptRunId::parse(&hash(3)).unwrap();
        let b2 = OptRunId::parse(&hash(4)).unwrap();
        let declared = vec![
            PortfolioSleeveInput::new("alpha".into(), vec![a1.clone(), a2.clone()]).unwrap(),
            PortfolioSleeveInput::new("beta".into(), vec![b1.clone(), b2.clone()]).unwrap(),
        ];
        let fixed_request = request(
            declared,
            PortfolioAllocationDecl::Fixed {
                weights: vec![0.25, 0.75],
            },
            d1,
            d3,
        );
        let cutoff = fixed_request.research_cutoff();
        let books = vec![
            vec![
                ResolvedPortfolioBook {
                    binding: binding(0, "alpha", 0, &a1, at(d1), cutoff),
                    instruments: vec![InstrumentId::new(1), InstrumentId::new(2)],
                    weights: vec![0.6, 0.4],
                },
                ResolvedPortfolioBook {
                    binding: binding(0, "alpha", 1, &a2, at(d2), cutoff),
                    instruments: vec![InstrumentId::new(1), InstrumentId::new(2)],
                    weights: vec![0.2, 0.8],
                },
            ],
            vec![
                ResolvedPortfolioBook {
                    binding: binding(1, "beta", 0, &b1, at(d1), cutoff),
                    instruments: vec![InstrumentId::new(2), InstrumentId::new(3)],
                    weights: vec![0.5, 0.5],
                },
                ResolvedPortfolioBook {
                    binding: binding(1, "beta", 1, &b2, at(d3), cutoff),
                    instruments: vec![InstrumentId::new(1), InstrumentId::new(3)],
                    weights: vec![0.5, 0.5],
                },
            ],
        ];
        let target = build_portfolio_target(&fixed_request, &books).unwrap();
        target.validate_owner().unwrap();
        assert_eq!(target.dates(), &[at(d1), at(d2), at(d3)]);
        assert_eq!(
            target.instruments(),
            &[
                InstrumentId::new(1),
                InstrumentId::new(2),
                InstrumentId::new(3)
            ]
        );
        assert_eq!(
            target.weights(),
            &[0.15, 0.475, 0.375, 0.05, 0.575, 0.375, 0.425, 0.2, 0.375]
        );
        assert_eq!(
            target.active_opt_runs(1).unwrap(),
            &[a2.clone(), b1.clone()]
        );
        assert_eq!(
            target.active_opt_runs(2).unwrap(),
            &[a2.clone(), b2.clone()]
        );
        assert_eq!(target.id().as_str(), target.deterministic_fingerprint());

        let equal_request = request(
            vec![
                PortfolioSleeveInput::new("alpha".into(), vec![a1.clone(), a2.clone()]).unwrap(),
                PortfolioSleeveInput::new("beta".into(), vec![b1.clone(), b2.clone()]).unwrap(),
            ],
            PortfolioAllocationDecl::Equal,
            d1,
            d3,
        );
        let equal_target = build_portfolio_target(&equal_request, &books).unwrap();
        assert_eq!(&equal_target.weights()[..3], &[0.3, 0.45, 0.25]);

        let one_sleeve_request = request(
            vec![PortfolioSleeveInput::new("alpha".into(), vec![a1, a2]).unwrap()],
            PortfolioAllocationDecl::Equal,
            d1,
            d3,
        );
        let one_sleeve_target =
            build_portfolio_target(&one_sleeve_request, &[books[0].clone()]).unwrap();
        assert_eq!(one_sleeve_target.input_binding_count(), 2);
        assert_eq!(&one_sleeve_target.weights()[..2], &[0.6, 0.4]);

        let mut tampered = target.clone();
        tampered.weights[0] = 0.14;
        assert!(tampered.validate_owner().is_err());
    }
}
