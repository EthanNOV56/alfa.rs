//! Integer market-by-price reconstruction shared by snapshot and incremental T4 replay.

pub mod rules;
pub use rules::{PortfolioExecutionRule, PortfolioRuleSnapshot};

use super::matching::{
    AuctionPhase, DeadlinePolicy, LocalTimeOfDay as SessionTimeOfDay, ParticipationDecl,
};
use super::serial_matrix::{ExecutionBenchmark, SizingPolicy};
use crate::OrderSide;
use alfars_core::time::{Timestamp, TradingDate};
use alfars_portfolio::legacy::t4::{
    PortfolioBookAction, PortfolioBookReconstructionDecl, PortfolioCancelReason, PortfolioCostDecl,
    PortfolioDailySnapshot, PortfolioExecutionRecord, PortfolioFillId, PortfolioFillRecord,
    PortfolioLotRecord, PortfolioOrderDisposition, PortfolioOrderId, PortfolioOrderRecord,
    PortfolioPreparationRecord, PortfolioRejectReason, PortfolioRunRequest,
    PortfolioTargetPositionRecord, PortfolioTargetSnapshot, T4PortfolioError as PortfolioError,
};
use alfars_portfolio::{
    IntegerParentIntent, IntegerTargetPlan, PortfolioError as CorePortfolioError,
    floor_integer_lots, plan_integer_parent_intents, strict_marked_nav,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use alfars_core::ids::InstrumentId;
use alfars_data::StatusKind;
use alfars_data::legacy::execution::PortfolioMarketBoundaryCell;
use alfars_data::legacy::execution::lob_replay::{
    CapturedPortfolioMarketReplay, PortfolioMarketChunkRef, PortfolioMarketEvent,
    PortfolioMarketEventChunk, PortfolioMarketEventPayload,
};
use alfars_data::legacy::execution::portfolio_pricing::PortfolioPriceSnapshot;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PortfolioReplayBoundary {
    None,
    DepthSnapshot {
        instrument: InstrumentId,
    },
    IncrementalGroup {
        instrument: InstrumentId,
    },
    Trade {
        instrument: InstrumentId,
    },
    Auction {
        instrument: InstrumentId,
        phase: AuctionPhase,
        price_ticks: i64,
        matched_quantity: u64,
    },
    Status,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PortfolioLevelDelta {
    action: PortfolioBookAction,
    side: OrderSide,
    price_ticks: i64,
    quantity: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PortfolioBookLevel {
    side: OrderSide,
    price_ticks: i64,
    quantity: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PortfolioLevelBook {
    levels: Vec<PortfolioBookLevel>,
    max_levels: usize,
    previous_close_ticks: Option<i64>,
}

#[derive(Debug, Clone, Copy)]
struct PortfolioFeeAccumulator {
    cumulative_notional_cny: f64,
    charged_cny: f64,
}

impl Default for PortfolioFeeAccumulator {
    fn default() -> Self {
        Self {
            cumulative_notional_cny: 0.0,
            charged_cny: 0.0,
        }
    }
}

impl PortfolioFeeAccumulator {
    fn charge_fill(
        &mut self,
        declaration: PortfolioCostDecl,
        side: OrderSide,
        notional_cny: f64,
    ) -> Result<f64, PortfolioError> {
        if !notional_cny.is_finite() || notional_cny <= 0.0 {
            return Err(invalid(
                "Portfolio fill notional must be finite and positive",
            ));
        }
        self.cumulative_notional_cny += notional_cny;
        if !self.cumulative_notional_cny.is_finite() {
            return Err(invalid("Portfolio cumulative fill notional overflow"));
        }
        let commission = (declaration.commission_rate() * self.cumulative_notional_cny)
            .max(declaration.minimum_commission());
        let stamp = if side == OrderSide::Sell {
            declaration.sell_stamp_rate() * self.cumulative_notional_cny
        } else {
            0.0
        };
        let due = declaration.fixed_fee_per_order() + commission + stamp;
        if !due.is_finite() || due < self.charged_cny {
            return Err(invalid("Portfolio cumulative fee schedule is not monotone"));
        }
        let delta = due - self.charged_cny;
        self.charged_cny = due;
        Ok(delta)
    }
}

#[derive(Debug)]
struct PendingDeltaGroup {
    instrument: InstrumentId,
    event_group: u64,
    deltas: Vec<PortfolioLevelDelta>,
}

#[derive(Debug)]
struct PortfolioReplayEngine {
    books: HashMap<InstrumentId, PortfolioLevelBook>,
    pending: Option<PendingDeltaGroup>,
    max_book_levels: usize,
}

impl PortfolioReplayEngine {
    fn new(max_book_levels: usize) -> Result<Self, PortfolioError> {
        if max_book_levels == 0 {
            return Err(resource("Portfolio book-level cap must be positive"));
        }
        max_pending_deltas(max_book_levels)?;
        Ok(Self {
            books: HashMap::new(),
            pending: None,
            max_book_levels,
        })
    }

    fn apply_event(
        &mut self,
        event: &PortfolioMarketEvent,
    ) -> Result<PortfolioReplayBoundary, PortfolioError> {
        match &event.payload {
            PortfolioMarketEventPayload::DepthSnapshot(depth) => {
                if self.pending.is_some() {
                    return Err(invalid("DepthSnapshot interrupts an incremental L2 group"));
                }
                if let Some(book) = self.books.get_mut(&depth.instrument) {
                    book.replace_depth10(&depth.bids, &depth.asks, depth.previous_close_ticks)?;
                } else {
                    let mut book = PortfolioLevelBook::new(self.max_book_levels)?;
                    book.replace_depth10(&depth.bids, &depth.asks, depth.previous_close_ticks)?;
                    self.books.try_reserve(1).map_err(|_| {
                        resource("unable to reserve Portfolio replay instrument book")
                    })?;
                    self.books.insert(depth.instrument, book);
                }
                Ok(PortfolioReplayBoundary::DepthSnapshot {
                    instrument: depth.instrument,
                })
            }
            PortfolioMarketEventPayload::BookDelta {
                instrument,
                action,
                side,
                price_ticks,
                quantity,
                event_group,
                last_in_group,
                ..
            } => {
                let group = match self.pending.as_mut() {
                    Some(group) => group,
                    None => {
                        let pending_cap = max_pending_deltas(self.max_book_levels)?;
                        let mut deltas = Vec::new();
                        deltas.try_reserve_exact(pending_cap).map_err(|_| {
                            resource("unable to reserve bounded incremental L2 group")
                        })?;
                        self.pending.insert(PendingDeltaGroup {
                            instrument: *instrument,
                            event_group: *event_group,
                            deltas,
                        })
                    }
                };
                if group.instrument != *instrument || group.event_group != *event_group {
                    return Err(invalid("incremental L2 groups overlap or are interleaved"));
                }
                if group.deltas.len() >= max_pending_deltas(self.max_book_levels)? {
                    return Err(resource("incremental L2 group exceeds its checked cap"));
                }
                group.deltas.push(PortfolioLevelDelta {
                    action: *action,
                    side: *side,
                    price_ticks: *price_ticks,
                    quantity: *quantity,
                });
                if *last_in_group {
                    let complete = self
                        .pending
                        .take()
                        .ok_or_else(|| invalid("missing pending incremental L2 group"))?;
                    if let Some(book) = self.books.get_mut(&complete.instrument) {
                        book.apply_incremental_group(&complete.deltas)?;
                    } else {
                        let mut book = PortfolioLevelBook::new(self.max_book_levels)?;
                        book.apply_incremental_group(&complete.deltas)?;
                        self.books.try_reserve(1).map_err(|_| {
                            resource("unable to reserve Portfolio replay instrument book")
                        })?;
                        self.books.insert(complete.instrument, book);
                    }
                    Ok(PortfolioReplayBoundary::IncrementalGroup {
                        instrument: complete.instrument,
                    })
                } else {
                    Ok(PortfolioReplayBoundary::None)
                }
            }
            PortfolioMarketEventPayload::Trade(trade) => {
                if self.pending.is_some() {
                    return Err(invalid("Trade interrupts an incremental L2 group"));
                }
                if !self.books.contains_key(&trade.instrument) {
                    return Err(PortfolioError::UnsupportedCapability {
                        detail: "trade precedes the first admitted book anchor".into(),
                    });
                }
                PortfolioLevelBook::observe_trade(trade.price_ticks, trade.quantity)?;
                Ok(PortfolioReplayBoundary::Trade {
                    instrument: trade.instrument,
                })
            }
            PortfolioMarketEventPayload::Status(_) => {
                if self.pending.is_some() {
                    return Err(invalid("Status interrupts an incremental L2 group"));
                }
                Ok(PortfolioReplayBoundary::Status)
            }
            PortfolioMarketEventPayload::ObservedAuction {
                instrument,
                phase,
                price_ticks,
                matched_quantity,
                ..
            } => {
                if self.pending.is_some() {
                    return Err(invalid(
                        "ObservedAuction interrupts an incremental L2 group",
                    ));
                }
                if *price_ticks <= 0 || *matched_quantity == 0 {
                    return Err(invalid("observed auction boundary is nonpositive"));
                }
                Ok(PortfolioReplayBoundary::Auction {
                    instrument: *instrument,
                    phase: *phase,
                    price_ticks: *price_ticks,
                    matched_quantity: *matched_quantity,
                })
            }
        }
    }

    #[cfg(test)]
    fn apply_chunk(&mut self, chunk: &PortfolioMarketEventChunk) -> Result<(), PortfolioError> {
        chunk.validate_owner_bounded(usize::MAX, usize::MAX)?;
        for event in chunk.events() {
            self.apply_event(event)?;
        }
        if self.pending.is_some() {
            return Err(PortfolioError::UnsupportedCapability {
                detail: "market chunk ends inside an incremental L2 group".into(),
            });
        }
        Ok(())
    }

    fn book(&self, instrument: InstrumentId) -> Option<&PortfolioLevelBook> {
        self.books.get(&instrument)
    }

    #[cfg(test)]
    fn book_mut(&mut self, instrument: InstrumentId) -> Option<&mut PortfolioLevelBook> {
        self.books.get_mut(&instrument)
    }
}

#[cfg(test)]
pub(crate) type TopTenLevels = (Vec<(i64, u64)>, Vec<(i64, u64)>);

impl PortfolioLevelBook {
    pub(crate) fn new(max_levels: usize) -> Result<Self, PortfolioError> {
        if max_levels == 0 {
            return Err(resource("Portfolio book-level cap must be positive"));
        }
        Ok(Self {
            levels: reserved_level_vec(max_levels)?,
            max_levels,
            previous_close_ticks: None,
        })
    }

    pub(crate) fn participation_view(&self, ratio: f64) -> Result<Self, PortfolioError> {
        if !ratio.is_finite() || !(0.0 < ratio && ratio <= 1.0) {
            return Err(invalid(
                "Portfolio participation ratio must be finite in (0, 1]",
            ));
        }
        let mut view = Self::new(self.max_levels)?;
        for level in &self.levels {
            let allowed = (level.quantity as f64 * ratio).floor() as u64;
            if allowed > 0 {
                view.levels.push(PortfolioBookLevel {
                    side: level.side,
                    price_ticks: level.price_ticks,
                    quantity: allowed,
                });
            }
        }
        view.previous_close_ticks = self.previous_close_ticks;
        Ok(view)
    }

    pub(crate) fn replace_depth10(
        &mut self,
        bids: &[(i64, u64)],
        asks: &[(i64, u64)],
        previous_close_ticks: i64,
    ) -> Result<(), PortfolioError> {
        validate_depth10(bids, asks, previous_close_ticks)?;
        let level_count = bids
            .len()
            .checked_add(asks.len())
            .ok_or_else(|| resource("Portfolio snapshot level count overflow"))?;
        if level_count > self.max_levels {
            return Err(resource("Portfolio snapshot exceeds its book-level cap"));
        }
        let mut next = reserved_level_vec(self.max_levels)?;
        next.extend(
            bids.iter()
                .map(|&(price_ticks, quantity)| PortfolioBookLevel {
                    side: OrderSide::Buy,
                    price_ticks,
                    quantity,
                }),
        );
        next.extend(
            asks.iter()
                .map(|&(price_ticks, quantity)| PortfolioBookLevel {
                    side: OrderSide::Sell,
                    price_ticks,
                    quantity,
                }),
        );
        self.levels = next;
        self.previous_close_ticks = Some(previous_close_ticks);
        Ok(())
    }

    fn apply_incremental_group(
        &mut self,
        deltas: &[PortfolioLevelDelta],
    ) -> Result<(), PortfolioError> {
        if deltas.is_empty() {
            return Err(invalid("incremental L2 group is empty"));
        }
        if deltas.len() > max_pending_deltas(self.max_levels)? {
            return Err(resource("incremental L2 group exceeds its checked cap"));
        }
        if deltas
            .iter()
            .skip(1)
            .any(|delta| delta.action == PortfolioBookAction::Clear)
        {
            return Err(invalid("Clear may occur only at the start of an L2 group"));
        }
        let mut next = reserved_level_vec(self.max_levels)?;
        next.extend_from_slice(&self.levels);
        for (ordinal, delta) in deltas.iter().enumerate() {
            if delta.action == PortfolioBookAction::Clear {
                if ordinal != 0 || delta.price_ticks != 0 || delta.quantity != 0 {
                    return Err(invalid("Clear must be the zero-valued first L2 delta"));
                }
                next.clear();
                continue;
            }
            if delta.price_ticks <= 0 {
                return Err(invalid("L2 delta price_ticks must be positive"));
            }
            apply_sorted_level(
                &mut next,
                self.max_levels,
                delta.side,
                delta.price_ticks,
                delta.action,
                delta.quantity,
            )?;
        }
        validate_uncrossed_levels(&next)?;
        self.levels = next;
        Ok(())
    }

    pub(crate) fn observe_trade(price_ticks: i64, quantity: u64) -> Result<(), PortfolioError> {
        if price_ticks <= 0 || quantity == 0 {
            return Err(invalid(
                "trade event requires positive integer price and quantity",
            ));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn top_ten(&self) -> Result<TopTenLevels, PortfolioError> {
        let bid_count = self
            .levels
            .iter()
            .filter(|level| level.side == OrderSide::Buy)
            .count()
            .min(10);
        let ask_count = self
            .levels
            .iter()
            .filter(|level| level.side == OrderSide::Sell)
            .count()
            .min(10);
        let mut bids = Vec::new();
        bids.try_reserve_exact(bid_count)
            .map_err(|_| resource("unable to reserve Portfolio bid projection"))?;
        let mut asks = Vec::new();
        asks.try_reserve_exact(ask_count)
            .map_err(|_| resource("unable to reserve Portfolio ask projection"))?;
        for level in &self.levels {
            let destination = if level.side == OrderSide::Buy {
                &mut bids
            } else {
                &mut asks
            };
            if destination.len() < 10 {
                destination.push((level.price_ticks, level.quantity));
            }
        }
        Ok((bids, asks))
    }

    #[cfg(test)]
    pub(crate) fn reconcile_depth10(
        &self,
        bids: &[(i64, u64)],
        asks: &[(i64, u64)],
        previous_close_ticks: i64,
    ) -> Result<(), PortfolioError> {
        validate_depth10(bids, asks, previous_close_ticks)?;
        let actual = self.top_ten()?;
        if actual.0 != bids
            || actual.1 != asks
            || self.previous_close_ticks != Some(previous_close_ticks)
        {
            return Err(PortfolioError::SourceMismatch {
                detail: "incremental book does not reconcile to the independent Depth10 boundary"
                    .into(),
            });
        }
        Ok(())
    }

    pub(crate) fn take_marketable(
        &mut self,
        side: OrderSide,
        quantity: u64,
        limit_ticks: Option<i64>,
    ) -> Result<Vec<(i64, u64)>, PortfolioError> {
        if quantity == 0 {
            return Ok(Vec::new());
        }
        if limit_ticks.is_some_and(|limit| limit <= 0) {
            return Err(invalid("marketable limit price must be positive"));
        }
        let mut remaining = quantity;
        let mut fills = Vec::new();
        fills
            .try_reserve_exact(self.levels.len())
            .map_err(|_| resource("unable to reserve Portfolio marketable level fills"))?;
        let displayed_side = match side {
            OrderSide::Buy => OrderSide::Sell,
            OrderSide::Sell => OrderSide::Buy,
        };
        while remaining > 0 {
            let Some(index) = self
                .levels
                .iter()
                .position(|level| level.side == displayed_side)
            else {
                break;
            };
            let level = self.levels[index];
            let outside_limit = match side {
                OrderSide::Buy => limit_ticks.is_some_and(|limit| level.price_ticks > limit),
                OrderSide::Sell => limit_ticks.is_some_and(|limit| level.price_ticks < limit),
            };
            if outside_limit {
                break;
            }
            let take = remaining.min(level.quantity);
            remaining -= take;
            fills.push((level.price_ticks, take));
            if take == level.quantity {
                self.levels.remove(index);
            } else {
                self.levels[index].quantity -= take;
            }
        }
        Ok(fills)
    }
}

fn max_pending_deltas(max_levels: usize) -> Result<usize, PortfolioError> {
    max_levels
        .checked_add(1)
        .ok_or_else(|| resource("Portfolio incremental-group cap overflow"))
}

fn reserved_level_vec(max_levels: usize) -> Result<Vec<PortfolioBookLevel>, PortfolioError> {
    let mut levels = Vec::new();
    levels
        .try_reserve_exact(max_levels)
        .map_err(|_| resource("unable to reserve bounded Portfolio book levels"))?;
    Ok(levels)
}

fn compare_level_key(level: &PortfolioBookLevel, side: OrderSide, price_ticks: i64) -> Ordering {
    match (level.side, side) {
        (OrderSide::Buy, OrderSide::Sell) => Ordering::Less,
        (OrderSide::Sell, OrderSide::Buy) => Ordering::Greater,
        (OrderSide::Buy, OrderSide::Buy) => price_ticks.cmp(&level.price_ticks),
        (OrderSide::Sell, OrderSide::Sell) => level.price_ticks.cmp(&price_ticks),
    }
}

fn apply_sorted_level(
    levels: &mut Vec<PortfolioBookLevel>,
    max_levels: usize,
    side: OrderSide,
    price_ticks: i64,
    action: PortfolioBookAction,
    quantity: u64,
) -> Result<(), PortfolioError> {
    let located = levels.binary_search_by(|level| compare_level_key(level, side, price_ticks));
    match (action, located) {
        (PortfolioBookAction::Add, Err(index)) if quantity > 0 => {
            if levels.len() >= max_levels {
                return Err(resource("Portfolio incremental book exceeds its level cap"));
            }
            levels.insert(
                index,
                PortfolioBookLevel {
                    side,
                    price_ticks,
                    quantity,
                },
            );
        }
        (PortfolioBookAction::Update, Ok(index)) if quantity > 0 => {
            levels[index].quantity = quantity;
        }
        (PortfolioBookAction::Delete, Ok(index)) if quantity == 0 => {
            levels.remove(index);
        }
        (PortfolioBookAction::Add, _) => {
            return Err(invalid("L2 Add targets an existing level or zero quantity"));
        }
        (PortfolioBookAction::Update, _) => {
            return Err(invalid(
                "L2 Update targets an absent level or zero quantity",
            ));
        }
        (PortfolioBookAction::Delete, _) => {
            return Err(invalid(
                "L2 Delete targets an absent level or nonzero quantity",
            ));
        }
        (PortfolioBookAction::Clear, _) => {
            return Err(invalid("L2 Clear must be handled before level access"));
        }
    }
    Ok(())
}

fn validate_uncrossed_levels(levels: &[PortfolioBookLevel]) -> Result<(), PortfolioError> {
    if levels
        .iter()
        .any(|level| level.price_ticks <= 0 || level.quantity == 0)
        || !levels.windows(2).all(|pair| {
            compare_level_key(&pair[0], pair[1].side, pair[1].price_ticks) == Ordering::Less
        })
    {
        return Err(invalid(
            "L2 levels must be positive, unique, and price ordered",
        ));
    }
    let best_bid = levels
        .iter()
        .find(|level| level.side == OrderSide::Buy)
        .map(|level| level.price_ticks);
    let best_ask = levels
        .iter()
        .find(|level| level.side == OrderSide::Sell)
        .map(|level| level.price_ticks);
    if let (Some(best_bid), Some(best_ask)) = (best_bid, best_ask)
        && best_bid >= best_ask
    {
        return Err(invalid("L2 book is crossed or locked"));
    }
    Ok(())
}

#[derive(Debug)]
struct T4ParentPlan {
    parent_ordinal: u32,
    next_child_ordinal: u32,
    target_date: TradingDate,
    date_binding_fingerprint: String,
    instrument: InstrumentId,
    side: OrderSide,
    total_quantity: u64,
    scheduled_quantity: u64,
    minimum_quantity: u64,
    quantity_increment: u64,
    maximum_marketable_quantity: u64,
    maximum_auction_quantity: u64,
    odd_lot_full_exit: bool,
}

#[derive(Debug)]
struct T4LiveOrder {
    order_id: PortfolioOrderId,
    parent_ordinal: u32,
    child_ordinal: u32,
    date_binding_fingerprint: String,
    instrument: InstrumentId,
    side: OrderSide,
    requested_quantity: u64,
    released_quantity: u64,
    filled_quantity: u64,
    submitted_at: Timestamp,
    deadline_at: Timestamp,
    fee: PortfolioFeeAccumulator,
    terminal: Option<PortfolioOrderDisposition>,
}

#[derive(Debug)]
struct T4LiveLot {
    instrument: InstrumentId,
    acquired_on: TradingDate,
    available_on: TradingDate,
    quantity: u64,
    source_fill_id: PortfolioFillId,
}

#[derive(Debug)]
struct T4Account {
    cash_cny: f64,
    lots: Vec<T4LiveLot>,
}

impl T4LiveOrder {
    #[allow(
        clippy::too_many_arguments,
        reason = "quarantined T4 fee accumulator takes full explicit fee-rule parameters"
    )]
    fn new(
        request: &PortfolioRunRequest,
        preparation: &PortfolioPreparationRecord,
        target: &PortfolioTargetSnapshot,
        parent_ordinal: u32,
        child_ordinal: u32,
        date_binding_fingerprint: String,
        instrument: InstrumentId,
        side: OrderSide,
        requested_quantity: u64,
        submitted_at: Timestamp,
        deadline_at: Timestamp,
        terminal: Option<PortfolioOrderDisposition>,
    ) -> Result<Self, PortfolioError> {
        let released_quantity = if terminal.is_some() {
            0
        } else {
            requested_quantity
        };
        let provisional = PortfolioOrderRecord::new(
            preparation.id(),
            request.execution().order_execution_model(),
            target.id().clone(),
            date_binding_fingerprint.clone(),
            parent_ordinal,
            child_ordinal,
            instrument,
            side,
            requested_quantity,
            released_quantity,
            submitted_at,
            deadline_at,
            terminal
                .clone()
                .unwrap_or(PortfolioOrderDisposition::Pending),
        )?;
        Ok(Self {
            order_id: provisional.order_id().clone(),
            parent_ordinal,
            child_ordinal,
            date_binding_fingerprint,
            instrument,
            side,
            requested_quantity,
            released_quantity,
            filled_quantity: 0,
            submitted_at,
            deadline_at,
            fee: PortfolioFeeAccumulator::default(),
            terminal,
        })
    }

    fn remaining(&self) -> Result<u64, PortfolioError> {
        self.requested_quantity
            .checked_sub(self.filled_quantity)
            .ok_or_else(|| resource("Portfolio order fill quantity overflow"))
    }

    fn final_disposition(&self) -> Result<PortfolioOrderDisposition, PortfolioError> {
        if let Some(disposition) = &self.terminal {
            return Ok(disposition.clone());
        }
        let remaining = self.remaining()?;
        Ok(if remaining == 0 {
            PortfolioOrderDisposition::Filled
        } else if self.filled_quantity == 0 {
            PortfolioOrderDisposition::Pending
        } else {
            PortfolioOrderDisposition::PartiallyFilled { remaining }
        })
    }

    fn into_record(
        self,
        request: &PortfolioRunRequest,
        preparation: &PortfolioPreparationRecord,
        target: &PortfolioTargetSnapshot,
    ) -> Result<PortfolioOrderRecord, PortfolioError> {
        let disposition = self.final_disposition()?;
        PortfolioOrderRecord::new(
            preparation.id(),
            request.execution().order_execution_model(),
            target.id().clone(),
            self.date_binding_fingerprint,
            self.parent_ordinal,
            self.child_ordinal,
            self.instrument,
            self.side,
            self.requested_quantity,
            self.released_quantity,
            self.submitted_at,
            self.deadline_at,
            disposition,
        )
    }
}

struct PortfolioReplayCursor<'a, L> {
    request: &'a PortfolioRunRequest,
    captured: &'a CapturedPortfolioMarketReplay,
    load_chunk: &'a mut L,
    chunk_ordinal: usize,
    event_ordinal: usize,
    chunk: Option<PortfolioMarketEventChunk>,
    event_count: usize,
    previous: Option<(Timestamp, u64)>,
}

impl<'a, L> PortfolioReplayCursor<'a, L>
where
    L: FnMut(&PortfolioMarketChunkRef) -> Result<PortfolioMarketEventChunk, PortfolioError>,
{
    fn new(
        request: &'a PortfolioRunRequest,
        captured: &'a CapturedPortfolioMarketReplay,
        load_chunk: &'a mut L,
    ) -> Self {
        Self {
            request,
            captured,
            load_chunk,
            chunk_ordinal: 0,
            event_ordinal: 0,
            chunk: None,
            event_count: 0,
            previous: None,
        }
    }

    fn peek(&mut self) -> Result<Option<&PortfolioMarketEvent>, PortfolioError> {
        loop {
            if self
                .chunk
                .as_ref()
                .is_some_and(|chunk| self.event_ordinal < chunk.events().len())
            {
                return Ok(self
                    .chunk
                    .as_ref()
                    .and_then(|chunk| chunk.events().get(self.event_ordinal)));
            }
            self.chunk = None;
            self.event_ordinal = 0;
            let Some(expected) = self.captured.snapshot.chunks().get(self.chunk_ordinal) else {
                return Ok(None);
            };
            let chunk = (self.load_chunk)(expected)?;
            chunk.validate_owner_bounded(
                self.request.max_artifact_bytes(),
                self.request.max_task_allocation_bytes(),
            )?;
            if chunk.as_ref() != *expected {
                return Err(PortfolioError::SourceMismatch {
                    detail: "loaded Portfolio market chunk differs from its manifest commitment"
                        .into(),
                });
            }
            self.chunk = Some(chunk);
            self.chunk_ordinal = self
                .chunk_ordinal
                .checked_add(1)
                .ok_or_else(|| resource("Portfolio replay chunk cursor overflow"))?;
        }
    }

    fn advance(&mut self) -> Result<(), PortfolioError> {
        let event = self
            .chunk
            .as_ref()
            .and_then(|chunk| chunk.events().get(self.event_ordinal))
            .ok_or_else(|| PortfolioError::Internal {
                reason: "Portfolio replay cursor advanced without a current event".into(),
            })?;
        let key = (event.at, event.source_ordinal);
        if self.previous.is_some_and(|prior| prior >= key) {
            return Err(PortfolioError::SourceMismatch {
                detail: "loaded Portfolio market chunks are not globally event-ordered".into(),
            });
        }
        self.event_count = self
            .event_count
            .checked_add(1)
            .ok_or_else(|| resource("Portfolio replay event count overflow"))?;
        if self.event_count > self.request.max_market_events() {
            return Err(resource(
                "Portfolio replay event count exceeds its request cap",
            ));
        }
        self.previous = Some(key);
        self.event_ordinal = self
            .event_ordinal
            .checked_add(1)
            .ok_or_else(|| resource("Portfolio replay intra-chunk cursor overflow"))?;
        Ok(())
    }

    fn validate_finished(&self) -> Result<(), PortfolioError> {
        if self.event_count != self.captured.snapshot.event_count()
            || self.chunk_ordinal != self.captured.snapshot.chunks().len()
        {
            return Err(PortfolioError::SourceMismatch {
                detail: "loaded Portfolio event count differs from its manifest".into(),
            });
        }
        Ok(())
    }
}

fn for_each_replay_event<L, V>(
    request: &PortfolioRunRequest,
    captured: &CapturedPortfolioMarketReplay,
    load_chunk: &mut L,
    visit: &mut V,
) -> Result<(), PortfolioError>
where
    L: FnMut(&PortfolioMarketChunkRef) -> Result<PortfolioMarketEventChunk, PortfolioError>,
    V: FnMut(&PortfolioMarketEvent) -> Result<(), PortfolioError>,
{
    let mut cursor = PortfolioReplayCursor::new(request, captured, load_chunk);
    while let Some(event) = cursor.peek()? {
        visit(event)?;
        cursor.advance()?;
    }
    cursor.validate_finished()
}

/// Executes one bounded Portfolio T4 replay against immutable captured owners.
///
/// Market events are always reconstructed before commands released at the same
/// timestamp. Previously-live children receive FIFO access to that boundary;
/// newly released children may consume only the displayed residual.
pub fn execute_portfolio_t4<L>(
    request: &PortfolioRunRequest,
    preparation: &PortfolioPreparationRecord,
    target: &PortfolioTargetSnapshot,
    captured: &CapturedPortfolioMarketReplay,
    price: &PortfolioPriceSnapshot,
    rules: &PortfolioRuleSnapshot,
    mut load_chunk: L,
) -> Result<PortfolioExecutionRecord, PortfolioError>
where
    L: FnMut(&PortfolioMarketChunkRef) -> Result<PortfolioMarketEventChunk, PortfolioError>,
{
    validate_t4_inputs(request, preparation, target, captured, price, rules)?;
    let request_fingerprint = request.deterministic_fingerprint()?;
    let price_scale = captured.snapshot.price_scale();
    let matching = request.execution().matching();
    let ParticipationDecl::Clamp { max_ratio } = matching.participation else {
        return Err(invalid("Portfolio T4 requires bounded participation"));
    };

    let mut total_vwap_quantity = BTreeMap::<(TradingDate, InstrumentId), u128>::new();
    let mut last_event_by_date = BTreeMap::<TradingDate, Timestamp>::new();
    let mut terminal_event_at = None;
    for_each_replay_event(request, captured, &mut load_chunk, &mut |event| {
        let date = event_date(event);
        if price.mark_sessions().binary_search(&date).is_err() {
            return Err(PortfolioError::SourceMismatch {
                detail: "Portfolio replay event date has no immutable mark session".into(),
            });
        }
        last_event_by_date.insert(date, event.at);
        if let Some((instrument, event_quantity)) = benchmark_volume_observation(
            request.execution().order_execution_model().benchmark,
            event,
        )? {
            let quantity = total_vwap_quantity.entry((date, instrument)).or_default();
            *quantity = quantity
                .checked_add(u128::from(event_quantity))
                .ok_or_else(|| resource("Portfolio benchmark volume overflow"))?;
        }
        terminal_event_at = Some(event.at);
        Ok(())
    })?;
    let terminal_event_at =
        terminal_event_at.ok_or_else(|| invalid("Portfolio replay is empty"))?;

    let mut engine = PortfolioReplayEngine::new(request.max_book_levels())?;
    let mut displayed = HashMap::<InstrumentId, PortfolioLevelBook>::new();
    displayed
        .try_reserve(target.instruments().len())
        .map_err(|_| resource("unable to reserve Portfolio displayed-book roster"))?;
    let mut observed_vwap_quantity = BTreeMap::<(TradingDate, InstrumentId), u128>::new();
    let mut tradable = BTreeMap::<InstrumentId, bool>::new();
    let mut plans = Vec::<T4ParentPlan>::new();
    let mut target_positions = Vec::<PortfolioTargetPositionRecord>::new();
    target_positions
        .try_reserve_exact(target.weights().len())
        .map_err(|_| resource("unable to reserve Portfolio target-position projection"))?;
    let mut orders = Vec::<T4LiveOrder>::new();
    let mut active_orders = Vec::<usize>::new();
    let mut fills = Vec::<PortfolioFillRecord>::new();
    let mut account = T4Account {
        cash_cny: request.execution().initial_cash(),
        lots: Vec::new(),
    };
    let mut daily = Vec::<PortfolioDailySnapshot>::new();
    let mut report_weights = Vec::<Vec<f64>>::new();
    let mut target_cursor = 0usize;
    let mut current_target = None::<usize>;
    let mut event_cursor = 0usize;
    let mut replay_cursor = PortfolioReplayCursor::new(request, captured, &mut load_chunk);

    for (session_ordinal, date) in price.mark_sessions().iter().copied().enumerate() {
        let mut global_tradable = true;
        if engine.pending.is_some() {
            return Err(PortfolioError::SourceMismatch {
                detail: "Portfolio replay session starts inside an incremental group".into(),
            });
        }
        enforce_session_market_boundaries(
            date,
            session_ordinal,
            target,
            price,
            &account,
            &orders,
            &active_orders,
        )?;
        engine.books.clear();
        displayed.clear();
        tradable.clear();
        let next_available_date = price
            .mark_sessions()
            .get(session_ordinal + 1)
            .copied()
            .unwrap_or(TradingDate::from_days(
                date.days()
                    .checked_add(1)
                    .ok_or_else(|| resource("Portfolio lot availability date overflow"))?,
            ));
        let first_event = event_cursor;
        while let Some(event) = replay_cursor.peek()? {
            let event_session = event_date(event);
            if event_session < date {
                return Err(PortfolioError::SourceMismatch {
                    detail: "Portfolio replay event ordering precedes the mark-session cursor"
                        .into(),
                });
            }
            if event_session > date {
                break;
            }

            let reconstruction = captured.snapshot.reconstruction_at(date)?;
            let boundary = engine.apply_event(event)?;
            if reconstruction == PortfolioBookReconstructionDecl::DepthSnapshot10
                && matches!(boundary, PortfolioReplayBoundary::IncrementalGroup { .. })
            {
                return Err(PortfolioError::SourceMismatch {
                    detail: "incremental event group appears in a snapshot reconstruction segment"
                        .into(),
                });
            }
            update_status(event, &mut global_tradable, &mut tradable);
            if let Some((instrument, event_quantity)) = benchmark_volume_observation(
                request.execution().order_execution_model().benchmark,
                event,
            )? {
                let quantity = observed_vwap_quantity
                    .entry((date, instrument))
                    .or_default();
                *quantity = quantity
                    .checked_add(u128::from(event_quantity))
                    .ok_or_else(|| resource("Portfolio observed benchmark volume overflow"))?;
            }

            let boundary_instrument = match boundary {
                PortfolioReplayBoundary::DepthSnapshot { instrument }
                | PortfolioReplayBoundary::IncrementalGroup { instrument }
                | PortfolioReplayBoundary::Trade { instrument } => Some(instrument),
                PortfolioReplayBoundary::Auction { instrument, .. } => Some(instrument),
                PortfolioReplayBoundary::None | PortfolioReplayBoundary::Status => None,
            };
            if matches!(
                boundary,
                PortfolioReplayBoundary::DepthSnapshot { .. }
                    | PortfolioReplayBoundary::IncrementalGroup { .. }
            ) && let Some(instrument) = boundary_instrument
            {
                let view = engine
                    .book(instrument)
                    .ok_or_else(|| PortfolioError::SourceMismatch {
                        detail: "Portfolio reconstruction boundary has no level book".into(),
                    })?
                    .participation_view(max_ratio)?;
                if !displayed.contains_key(&instrument) {
                    displayed.try_reserve(1).map_err(|_| {
                        resource("unable to reserve Portfolio displayed instrument book")
                    })?;
                }
                displayed.insert(instrument, view);
            }

            let is_continuous = is_continuous_event(request, event.at);
            let mut auction_allowed = match boundary {
                PortfolioReplayBoundary::Auction {
                    instrument,
                    matched_quantity,
                    ..
                } => Some(observed_auction_allowance(
                    matched_quantity,
                    max_ratio,
                    u64::from(rules.rule_at(date, instrument)?.order_quantity_increment()),
                )?),
                _ => None,
            };
            let continuous_book_boundary = is_continuous_book_boundary(boundary, reconstruction);
            if let Some(instrument) = boundary_instrument
                && global_tradable
                && tradable.get(&instrument).copied().unwrap_or(true)
            {
                match boundary {
                    PortfolioReplayBoundary::DepthSnapshot { .. }
                    | PortfolioReplayBoundary::IncrementalGroup { .. }
                    | PortfolioReplayBoundary::Trade { .. }
                        if is_continuous
                            && continuous_book_boundary
                            && continuous_benchmark(
                                request.execution().order_execution_model().benchmark,
                            ) =>
                    {
                        if let Some(book) = displayed.get_mut(&instrument) {
                            match_book_orders(
                                instrument,
                                book,
                                event,
                                date,
                                next_available_date,
                                request,
                                price_scale,
                                &mut orders,
                                &mut active_orders,
                                &mut fills,
                                &mut account,
                            )?;
                        }
                    }
                    PortfolioReplayBoundary::Auction {
                        phase, price_ticks, ..
                    } if auction_boundary_accepts(
                        request.execution().order_execution_model().benchmark,
                        phase,
                    ) =>
                    {
                        let allowance = auction_allowed
                            .as_mut()
                            .ok_or_else(|| invalid("auction boundary missing allowance"))?;
                        match_auction_orders(
                            instrument,
                            price_ticks,
                            allowance,
                            event,
                            date,
                            next_available_date,
                            request,
                            price_scale,
                            &mut orders,
                            &mut active_orders,
                            &mut fills,
                            &mut account,
                        )?;
                    }
                    _ => {}
                }
            }

            while target_cursor < target.dates().len() && target.dates()[target_cursor] <= event.at
            {
                cancel_for_superseding_target(&mut orders, &mut active_orders)?;
                plans.clear();
                activate_target(
                    target_cursor,
                    request,
                    target,
                    price,
                    rules,
                    price_scale,
                    &account,
                    &mut plans,
                    &mut target_positions,
                )?;
                current_target = Some(target_cursor);
                target_cursor += 1;
            }

            if let Some(instrument) = boundary_instrument {
                let release_ratio = benchmark_release_ratio(
                    request.execution().order_execution_model().benchmark,
                    event,
                    date,
                    instrument,
                    &observed_vwap_quantity,
                    &total_vwap_quantity,
                    &matching.sessions.continuous,
                )?;
                if release_ratio.is_positive() {
                    let auction = matches!(boundary, PortfolioReplayBoundary::Auction { .. });
                    let deadline_at = child_deadline(
                        matching.deadline_policy,
                        date,
                        event.at,
                        terminal_event_at,
                        &last_event_by_date,
                    )?;
                    release_scheduled_children(
                        instrument,
                        release_ratio,
                        auction,
                        event.at,
                        deadline_at,
                        request,
                        preparation,
                        target,
                        &mut plans,
                        &mut orders,
                        &mut active_orders,
                    )?;
                }

                if global_tradable
                    && tradable.get(&instrument).copied().unwrap_or(true)
                    && is_continuous
                    && continuous_book_boundary
                    && continuous_benchmark(request.execution().order_execution_model().benchmark)
                {
                    if let Some(book) = displayed.get_mut(&instrument) {
                        match_book_orders(
                            instrument,
                            book,
                            event,
                            date,
                            next_available_date,
                            request,
                            price_scale,
                            &mut orders,
                            &mut active_orders,
                            &mut fills,
                            &mut account,
                        )?;
                    }
                } else if let PortfolioReplayBoundary::Auction {
                    phase, price_ticks, ..
                } = boundary
                    && global_tradable
                    && tradable.get(&instrument).copied().unwrap_or(true)
                    && auction_boundary_accepts(
                        request.execution().order_execution_model().benchmark,
                        phase,
                    )
                {
                    let allowance = auction_allowed
                        .as_mut()
                        .ok_or_else(|| invalid("auction boundary missing allowance"))?;
                    match_auction_orders(
                        instrument,
                        price_ticks,
                        allowance,
                        event,
                        date,
                        next_available_date,
                        request,
                        price_scale,
                        &mut orders,
                        &mut active_orders,
                        &mut fills,
                        &mut account,
                    )?;
                }
            }
            event_cursor += 1;
            replay_cursor.advance()?;
        }
        if engine.pending.is_some() {
            return Err(PortfolioError::SourceMismatch {
                detail: "Portfolio replay session ends inside an incremental group".into(),
            });
        }

        if let Some(last_at) = last_event_by_date.get(&date).copied() {
            release_session_residuals(
                date,
                last_at,
                child_deadline(
                    matching.deadline_policy,
                    date,
                    last_at,
                    terminal_event_at,
                    &last_event_by_date,
                )?,
                request,
                preparation,
                target,
                &mut plans,
                &mut orders,
                &mut active_orders,
            )?;
            finish_session_orders(
                matching.deadline_policy,
                last_at,
                &mut orders,
                &mut active_orders,
            )?;
        } else if first_event != event_cursor {
            return Err(PortfolioError::Internal {
                reason: "Portfolio event cursor advanced without a session event".into(),
            });
        }

        let positions = aggregate_positions(&account.lots)?;
        let available_positions = aggregate_available_positions(&account.lots, date)?;
        let nav_cny = marked_nav(
            account.cash_cny,
            &positions,
            price,
            session_ordinal,
            price_scale,
        )?;
        let mut pending_order_ids = Vec::new();
        pending_order_ids
            .try_reserve_exact(active_orders.len())
            .map_err(|_| resource("unable to reserve Portfolio pending-order identifiers"))?;
        pending_order_ids.extend(
            active_orders
                .iter()
                .map(|index| orders[*index].order_id.clone()),
        );
        pending_order_ids.sort_by(|left, right| left.as_str().cmp(right.as_str()));
        pending_order_ids.dedup_by(|left, right| left.as_str() == right.as_str());
        daily.push(PortfolioDailySnapshot::new(
            date,
            account.cash_cny,
            nav_cny,
            positions,
            available_positions,
            pending_order_ids,
        )?);
        report_weights.push(
            current_target
                .map(|ordinal| target_weight_row(target, ordinal))
                .transpose()?
                .unwrap_or_else(|| vec![0.0; target.instruments().len()]),
        );
    }
    if replay_cursor.peek()?.is_some() {
        return Err(PortfolioError::SourceMismatch {
            detail: "Portfolio replay contains events outside its mark-session owner".into(),
        });
    }
    replay_cursor.validate_finished()?;
    if event_cursor != captured.snapshot.event_count() {
        return Err(PortfolioError::SourceMismatch {
            detail: "Portfolio execution event count differs from its manifest".into(),
        });
    }

    for index in active_orders.drain(..) {
        let order = orders
            .get_mut(index)
            .ok_or_else(|| resource("Portfolio active order index overflow"))?;
        if order.remaining()? == 0 {
            continue;
        }
        order.terminal = match matching.deadline_policy {
            DeadlinePolicy::Carry => None,
            DeadlinePolicy::Cancel => Some(PortfolioOrderDisposition::Canceled {
                reason: PortfolioCancelReason::SessionEnd,
            }),
            DeadlinePolicy::Expire => Some(PortfolioOrderDisposition::Expired),
            DeadlinePolicy::Downgrade => {
                return Err(invalid("Portfolio T4 cannot downgrade residual orders"));
            }
        };
    }

    if target_positions.len() != target.weights().len() {
        return Err(PortfolioError::SourceMismatch {
            detail: "Portfolio replay did not activate every immutable target row".into(),
        });
    }
    if orders.len() > request.max_orders()
        || fills.len() > request.max_fills()
        || orders.len() > preparation.resource_plan().orders()
        || fills.len() > preparation.resource_plan().fills()
    {
        return Err(resource(
            "Portfolio execution exceeded its checked order/fill caps",
        ));
    }
    let mut order_records = orders
        .into_iter()
        .map(|order| order.into_record(request, preparation, target))
        .collect::<Result<Vec<_>, _>>()?;
    order_records.sort_by(|left, right| left.order_id().as_str().cmp(right.order_id().as_str()));
    fills.sort_by(|left, right| left.fill_id().as_str().cmp(right.fill_id().as_str()));
    let terminal_lots = account
        .lots
        .into_iter()
        .filter(|lot| lot.quantity > 0)
        .map(|lot| {
            PortfolioLotRecord::new(
                lot.instrument,
                lot.acquired_on,
                lot.available_on,
                lot.quantity,
                lot.source_fill_id,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let last_daily = daily
        .last()
        .ok_or_else(|| invalid("Portfolio execution has no mark sessions"))?;
    let terminal_cash_cny = last_daily.cash_cny();
    let terminal_nav_cny = last_daily.nav_cny();
    let nav_len = daily
        .len()
        .checked_add(1)
        .ok_or_else(|| resource("Portfolio NAV length overflow"))?;
    let mut nav = Vec::new();
    nav.try_reserve_exact(nav_len)
        .map_err(|_| resource("unable to reserve Portfolio NAV series"))?;
    nav.push(request.execution().initial_cash());
    nav.extend(daily.iter().map(PortfolioDailySnapshot::nav_cny));
    let returns = nav
        .windows(2)
        .map(|pair| pair[1] / pair[0] - 1.0)
        .collect::<Vec<_>>();
    let report = super::research::compute_report(
        &nav,
        &returns,
        &report_weights,
        252.0,
        false,
        price.mark_sessions(),
    );
    let record = PortfolioExecutionRecord::new(
        preparation.id().clone(),
        target.id().clone(),
        captured.snapshot.id().clone(),
        price.id().clone(),
        rules.id().clone(),
        target_positions,
        order_records,
        fills,
        terminal_lots,
        daily,
        terminal_cash_cny,
        terminal_nav_cny,
        report,
    )?;
    let encoded = alfars_core::codec::wire::canonical_wire(&record).map_err(|error| {
        PortfolioError::Internal {
            reason: format!("Portfolio execution canonical encoding failed: {error:?}"),
        }
    })?;
    if encoded.len() > request.max_artifact_bytes() {
        return Err(resource(
            "Portfolio execution record exceeds its artifact cap",
        ));
    }
    if request_fingerprint != preparation.request_fingerprint() {
        return Err(PortfolioError::OwnerConflict {
            detail: "Portfolio request changed during execution".into(),
        });
    }
    Ok(record)
}

#[allow(
    clippy::too_many_arguments,
    reason = "quarantined T4 session boundary validator checks replay, pricing, rules, and budget snapshots together"
)]
fn enforce_session_market_boundaries(
    date: TradingDate,
    session_ordinal: usize,
    target: &PortfolioTargetSnapshot,
    price: &PortfolioPriceSnapshot,
    account: &T4Account,
    orders: &[T4LiveOrder],
    active_orders: &[usize],
) -> Result<(), PortfolioError> {
    for (instrument_ordinal, instrument) in target.instruments().iter().copied().enumerate() {
        let boundary = price.market_boundary_at(session_ordinal, instrument_ordinal)?;
        if !boundary.has_unknown_lineage()
            && !boundary.has_corporate_action_lineage_change()
            && !boundary.is_terminal()
        {
            continue;
        }
        let held = account
            .lots
            .iter()
            .any(|lot| lot.instrument == instrument && lot.quantity > 0);
        let pending = active_orders.iter().try_fold(false, |found, index| {
            let order = orders
                .get(*index)
                .ok_or_else(|| resource("Portfolio active order index overflow"))?;
            Ok::<bool, PortfolioError>(
                found || (order.instrument == instrument && order.remaining()? > 0),
            )
        })?;
        let targeted = target
            .dates()
            .iter()
            .enumerate()
            .any(|(target_ordinal, at)| {
                if at.trading_date_in(alfars_core::time::MarketTz::Utc).ok() != Some(date) {
                    return false;
                }
                let index = target_ordinal
                    .checked_mul(target.instruments().len())
                    .and_then(|base| base.checked_add(instrument_ordinal));
                index
                    .and_then(|index| target.weights().get(index))
                    .is_some_and(|weight| *weight > 0.0)
            });
        validate_market_boundary_effect(instrument, boundary, held, pending, targeted)?;
    }
    Ok(())
}

fn validate_market_boundary_effect(
    instrument: InstrumentId,
    boundary: PortfolioMarketBoundaryCell,
    held: bool,
    pending: bool,
    targeted: bool,
) -> Result<(), PortfolioError> {
    if (held || pending || targeted)
        && (boundary.has_unknown_lineage()
            || boundary.has_corporate_action_lineage_change()
            || boundary.is_terminal())
    {
        return Err(PortfolioError::SemanticsUndefined { instrument });
    }
    Ok(())
}

fn validate_t4_inputs(
    request: &PortfolioRunRequest,
    preparation: &PortfolioPreparationRecord,
    target: &PortfolioTargetSnapshot,
    captured: &CapturedPortfolioMarketReplay,
    price: &PortfolioPriceSnapshot,
    rules: &PortfolioRuleSnapshot,
) -> Result<(), PortfolioError> {
    request.validate()?;
    preparation.validate_owner()?;
    target.validate_owner()?;
    captured.snapshot.validate_owner_bounded(
        request.max_artifact_bytes(),
        request.max_task_allocation_bytes(),
    )?;
    price.validate_owner_bounded(
        request.max_artifact_bytes(),
        request.max_task_allocation_bytes(),
    )?;
    price.validate_daily_market_authority(request, target)?;
    rules.validate_owner_bounded(
        request.max_artifact_bytes(),
        request.max_task_allocation_bytes(),
    )?;
    let fingerprint = request.deterministic_fingerprint()?;
    let joined = preparation.request_fingerprint() == fingerprint
        && target.request_fingerprint() == fingerprint
        && captured.snapshot.request_fingerprint() == fingerprint
        && price.request_fingerprint() == fingerprint
        && rules.request_fingerprint() == fingerprint
        && preparation.target_id() == target.id()
        && preparation.target_fingerprint() == target.deterministic_fingerprint()
        && preparation.market_replay_id() == captured.snapshot.id()
        && preparation.market_replay_fingerprint() == captured.snapshot.deterministic_fingerprint()
        && preparation.price_snapshot_id() == price.id()
        && preparation.price_snapshot_fingerprint() == price.deterministic_fingerprint()
        && preparation.rule_snapshot_id() == rules.id()
        && preparation.rule_snapshot_fingerprint() == rules.deterministic_fingerprint()
        && price.target_id() == target.id()
        && price.market_replay_id() == captured.snapshot.id()
        && price.target_dates() == target.dates()
        && price.instruments() == target.instruments()
        && price.mark_sessions() == captured.mark_sessions;
    if !joined {
        return Err(PortfolioError::SourceMismatch {
            detail: "Portfolio execution owners do not exact-join the preparation".into(),
        });
    }
    let target_cells = target
        .dates()
        .len()
        .checked_mul(target.instruments().len())
        .ok_or_else(|| resource("Portfolio target cell count overflow"))?;
    let mark_cells = price
        .mark_sessions()
        .len()
        .checked_mul(target.instruments().len())
        .ok_or_else(|| resource("Portfolio mark cell count overflow"))?;
    if target.dates().len() > request.max_rebalance_dates()
        || target.instruments().len() > request.max_assets()
        || target_cells > request.max_target_cells()
        || price.mark_sessions().len() > request.max_mark_sessions()
        || mark_cells > request.max_mark_cells()
        || captured.snapshot.chunks().len() > request.max_event_chunks()
        || captured.snapshot.reconstruction_segment_count() > request.max_reconstruction_segments()
        || captured.snapshot.reconciliation_snapshot_count()
            > request.max_reconciliation_snapshots()
        || preparation.resource_plan().target_cells() != target_cells
        || preparation.resource_plan().market_events() != captured.snapshot.event_count()
        || preparation.resource_plan().event_chunks() != captured.snapshot.chunks().len()
        || preparation.resource_plan().mark_sessions() != price.mark_sessions().len()
        || preparation.resource_plan().mark_price_cells() != mark_cells
    {
        return Err(resource(
            "Portfolio execution inputs exceed or differ from their checked resource plan",
        ));
    }
    Ok(())
}

fn event_date(event: &PortfolioMarketEvent) -> TradingDate {
    event
        .at
        .trading_date_in(alfars_core::time::MarketTz::Utc)
        .unwrap_or_else(|_| TradingDate::from_days(event.at.micros() / 86_400_000_000))
}

fn local_millis_of_day(at: Timestamp) -> u32 {
    const MICROS_PER_DAY: u64 = 86_400_000_000;
    const CN_OFFSET_MICROS: u64 = 8 * 3_600_000_000;
    let local_micros = (at.micros() % MICROS_PER_DAY + CN_OFFSET_MICROS) % MICROS_PER_DAY;
    u32::try_from(local_micros / 1_000).unwrap_or(86_399_999)
}

fn continuous_benchmark(benchmark: ExecutionBenchmark) -> bool {
    matches!(
        benchmark,
        ExecutionBenchmark::CanonicalDailyVwap
            | ExecutionBenchmark::Vwap { .. }
            | ExecutionBenchmark::Twap { .. }
    )
}

fn is_continuous_book_boundary(
    boundary: PortfolioReplayBoundary,
    reconstruction: PortfolioBookReconstructionDecl,
) -> bool {
    matches!(
        boundary,
        PortfolioReplayBoundary::DepthSnapshot { .. }
            | PortfolioReplayBoundary::IncrementalGroup { .. }
    ) || (reconstruction == PortfolioBookReconstructionDecl::IncrementalL2
        && matches!(boundary, PortfolioReplayBoundary::Trade { .. }))
}

fn benchmark_volume_observation(
    benchmark: ExecutionBenchmark,
    event: &PortfolioMarketEvent,
) -> Result<Option<(InstrumentId, u64)>, PortfolioError> {
    let admitted = match benchmark {
        ExecutionBenchmark::CanonicalDailyVwap => true,
        ExecutionBenchmark::Vwap { start, end } => {
            let (start_ms, end_ms) = exact_benchmark_window_millis(start.0, end.0)?;
            let at_ms = local_millis_of_day(event.at);
            start_ms <= at_ms && at_ms <= end_ms
        }
        ExecutionBenchmark::Open | ExecutionBenchmark::Close | ExecutionBenchmark::Twap { .. } => {
            false
        }
    };
    if !admitted {
        return Ok(None);
    }
    Ok(match &event.payload {
        PortfolioMarketEventPayload::Trade(trade) => Some((trade.instrument, trade.quantity)),
        PortfolioMarketEventPayload::ObservedAuction {
            instrument,
            matched_quantity,
            ..
        } => Some((*instrument, *matched_quantity)),
        _ => None,
    })
}

fn exact_benchmark_window_millis(
    start_fraction: f64,
    end_fraction: f64,
) -> Result<(u32, u32), PortfolioError> {
    const MILLIS_PER_DAY: f64 = 86_400_000.0;
    fn endpoint(value: f64) -> Result<u32, PortfolioError> {
        const MILLIS_PER_DAY: f64 = 86_400_000.0;
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(invalid(
                "Portfolio benchmark endpoint must be a finite day fraction in [0, 1]",
            ));
        }
        let millis = value * MILLIS_PER_DAY;
        if millis.fract() != 0.0 {
            return Err(PortfolioError::UnsupportedCapability {
                detail: "Portfolio benchmark endpoints require exact millisecond representation"
                    .into(),
            });
        }
        let millis = millis as u64;
        u32::try_from(millis)
            .map_err(|_| resource("Portfolio benchmark endpoint milliseconds exceed u32"))
    }
    let start = endpoint(start_fraction)?;
    let end = endpoint(end_fraction)?;
    if start >= end || f64::from(end) > MILLIS_PER_DAY {
        return Err(invalid(
            "Portfolio benchmark window must be a strictly increasing day interval",
        ));
    }
    Ok((start, end))
}

fn auction_boundary_accepts(benchmark: ExecutionBenchmark, phase: AuctionPhase) -> bool {
    match benchmark {
        ExecutionBenchmark::Open => phase == AuctionPhase::OpenAuction,
        ExecutionBenchmark::Close => phase == AuctionPhase::CloseAuction,
        ExecutionBenchmark::CanonicalDailyVwap
        | ExecutionBenchmark::Vwap { .. }
        | ExecutionBenchmark::Twap { .. } => true,
    }
}

fn observed_auction_allowance(
    matched_quantity: u64,
    max_ratio: f64,
    quantity_increment: u64,
) -> Result<u64, PortfolioError> {
    if matched_quantity == 0
        || !max_ratio.is_finite()
        || !(0.0 < max_ratio && max_ratio <= 1.0)
        || quantity_increment == 0
    {
        return Err(invalid(
            "observed-auction allowance requires positive source quantity, participation, and rule increment",
        ));
    }
    let raw = (matched_quantity as f64 * max_ratio).floor() as u64;
    floor_integer_lots(raw, quantity_increment).map_err(|_| {
        invalid(
            "observed-auction allowance requires positive source quantity, participation, and rule increment",
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BenchmarkReleaseRatio {
    numerator: u128,
    denominator: u128,
}

impl BenchmarkReleaseRatio {
    const ZERO: Self = Self {
        numerator: 0,
        denominator: 1,
    };

    fn bounded(numerator: u128, denominator: u128) -> Result<Self, PortfolioError> {
        if denominator == 0 {
            return Ok(Self::ZERO);
        }
        if numerator > denominator {
            return Err(PortfolioError::SourceMismatch {
                detail: "Portfolio cumulative benchmark measure exceeds its sealed total".into(),
            });
        }
        if numerator == 0 {
            return Ok(Self::ZERO);
        }
        let divisor = greatest_common_divisor(numerator, denominator);
        Ok(Self {
            numerator: numerator / divisor,
            denominator: denominator / divisor,
        })
    }

    fn is_positive(self) -> bool {
        self.numerator != 0
    }

    fn is_complete(self) -> bool {
        self.numerator == self.denominator
    }
}

fn greatest_common_divisor(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left
}

fn benchmark_release_ratio(
    benchmark: ExecutionBenchmark,
    event: &PortfolioMarketEvent,
    date: TradingDate,
    instrument: InstrumentId,
    observed: &BTreeMap<(TradingDate, InstrumentId), u128>,
    totals: &BTreeMap<(TradingDate, InstrumentId), u128>,
    continuous_sessions: &[(SessionTimeOfDay, SessionTimeOfDay)],
) -> Result<BenchmarkReleaseRatio, PortfolioError> {
    match benchmark {
        ExecutionBenchmark::CanonicalDailyVwap | ExecutionBenchmark::Vwap { .. } => {
            let numerator = observed.get(&(date, instrument)).copied().unwrap_or(0);
            let denominator = totals.get(&(date, instrument)).copied().unwrap_or(0);
            BenchmarkReleaseRatio::bounded(numerator, denominator)
        }
        ExecutionBenchmark::Twap { start, end } => {
            twap_open_session_ratio(event.at, start.0, end.0, continuous_sessions)
        }
        ExecutionBenchmark::Open => Ok(
            if matches!(
                event.payload,
                PortfolioMarketEventPayload::ObservedAuction {
                    phase: AuctionPhase::OpenAuction,
                    ..
                }
            ) {
                BenchmarkReleaseRatio::bounded(1, 1)?
            } else {
                BenchmarkReleaseRatio::ZERO
            },
        ),
        ExecutionBenchmark::Close => Ok(
            if matches!(
                event.payload,
                PortfolioMarketEventPayload::ObservedAuction {
                    phase: AuctionPhase::CloseAuction,
                    ..
                }
            ) {
                BenchmarkReleaseRatio::bounded(1, 1)?
            } else {
                BenchmarkReleaseRatio::ZERO
            },
        ),
    }
}

fn twap_open_session_ratio(
    at: Timestamp,
    start_fraction: f64,
    end_fraction: f64,
    continuous_sessions: &[(SessionTimeOfDay, SessionTimeOfDay)],
) -> Result<BenchmarkReleaseRatio, PortfolioError> {
    let (start, end) = exact_benchmark_window_millis(start_fraction, end_fraction)?;
    let now = local_millis_of_day(at);
    let mut total = 0u128;
    let mut elapsed = 0u128;
    for (session_start, session_end) in continuous_sessions {
        let admitted_start = start.max(session_start.0);
        let admitted_end = end.min(session_end.0);
        if admitted_start >= admitted_end {
            continue;
        }
        let duration = u128::from(admitted_end - admitted_start);
        total = total
            .checked_add(duration)
            .ok_or_else(|| resource("Portfolio TWAP session duration overflow"))?;
        let session_elapsed = now.min(admitted_end).max(admitted_start) - admitted_start;
        elapsed = elapsed
            .checked_add(u128::from(session_elapsed))
            .ok_or_else(|| resource("Portfolio TWAP elapsed duration overflow"))?;
    }
    BenchmarkReleaseRatio::bounded(elapsed, total)
}

fn is_continuous_event(request: &PortfolioRunRequest, at: Timestamp) -> bool {
    let local = local_millis_of_day(at);
    request
        .execution()
        .matching()
        .sessions
        .continuous
        .iter()
        .any(|(start, end)| start.0 <= local && local <= end.0)
}

fn update_status(
    event: &PortfolioMarketEvent,
    global_tradable: &mut bool,
    tradable: &mut BTreeMap<InstrumentId, bool>,
) {
    let PortfolioMarketEventPayload::Status(status) = &event.payload else {
        return;
    };
    let value = match status.kind {
        StatusKind::Normal | StatusKind::BoardOpened => Some(true),
        StatusKind::Suspended
        | StatusKind::LimitLocked { .. }
        | StatusKind::Delisting
        | StatusKind::ResumeAuction => Some(false),
        StatusKind::QuotaUpdate { .. }
        | StatusKind::LimitOrderBook { .. }
        | StatusKind::LimitExpansion { .. } => None,
    };
    if let Some(value) = value {
        if let Some(instrument) = status.instrument {
            tradable.insert(instrument, value);
        } else {
            *global_tradable = value;
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "quarantined T4 target activation mutates plans and target_positions from validated inputs"
)]
fn activate_target(
    target_ordinal: usize,
    request: &PortfolioRunRequest,
    target: &PortfolioTargetSnapshot,
    price: &PortfolioPriceSnapshot,
    rules: &PortfolioRuleSnapshot,
    price_scale: i64,
    account: &T4Account,
    plans: &mut Vec<T4ParentPlan>,
    target_positions: &mut Vec<PortfolioTargetPositionRecord>,
) -> Result<(), PortfolioError> {
    let at = *target
        .dates()
        .get(target_ordinal)
        .ok_or_else(|| PortfolioError::OwnerConflict {
            detail: "Portfolio target ordinal is absent".into(),
        })?;
    let date = at
        .trading_date_in(alfars_core::time::MarketTz::Utc)
        .map_err(|e| PortfolioError::OwnerConflict {
            detail: format!("Portfolio target timestamp out of range: {e}"),
        })?;
    let current_positions = aggregate_positions(&account.lots)?;
    let mut held_qtys_f64 = Vec::with_capacity(current_positions.len());
    let mut held_unit_prices = Vec::with_capacity(current_positions.len());
    for (instrument, quantity) in &current_positions {
        let instrument_ordinal = target
            .instruments()
            .binary_search(instrument)
            .map_err(|_| PortfolioError::SourceMismatch {
                detail: "Portfolio position is absent from the target instrument axis".into(),
            })?;
        let ticks = price.sizing_price_at(target_ordinal, instrument_ordinal)?;
        held_qtys_f64.push(*quantity as f64);
        held_unit_prices.push(ticks as f64 / price_scale as f64);
    }
    let nav =
        strict_marked_nav(account.cash_cny, &held_qtys_f64, &held_unit_prices).map_err(|err| {
            match err {
                CorePortfolioError::PriceUnavailable { reason } => {
                    PortfolioError::PriceUnavailable { reason }
                }
                _ => PortfolioError::OwnerConflict {
                    detail: "Portfolio target-time NAV is invalid".into(),
                },
            }
        })?;
    let date_binding_fingerprint = target.date_binding_fingerprint(target_ordinal)?;
    let row = target_weight_row(target, target_ordinal)?;
    match request.execution().order_execution_model().sizing {
        SizingPolicy::FixedAtDecision | SizingPolicy::ContinuousSizing => {}
    }
    let n_instruments = target.instruments().len();
    let mut sizing_ticks_vec = Vec::with_capacity(n_instruments);
    let mut unit_prices = Vec::with_capacity(n_instruments);
    let mut held_quantities = Vec::with_capacity(n_instruments);
    let mut quantity_increments = Vec::with_capacity(n_instruments);
    let mut minimum_quantities = Vec::with_capacity(n_instruments);
    let mut maximum_marketable_quantities = Vec::with_capacity(n_instruments);
    let mut maximum_auction_quantities = Vec::with_capacity(n_instruments);
    let mut odd_lot_flags = Vec::with_capacity(n_instruments);

    for (instrument_ordinal, instrument) in target.instruments().iter().copied().enumerate() {
        let rule = rules.rule_at(date, instrument)?;
        let increment = u64::from(rule.order_quantity_increment());
        if increment == 0 {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio execution rule has a zero quantity increment".into(),
            });
        }
        let sizing_ticks = price.sizing_price_at(target_ordinal, instrument_ordinal)?;
        let held = current_positions
            .binary_search_by_key(&instrument, |(held, _)| *held)
            .ok()
            .map(|index| current_positions[index].1)
            .unwrap_or(0);
        sizing_ticks_vec.push(sizing_ticks);
        unit_prices.push(sizing_ticks as f64 / price_scale as f64);
        held_quantities.push(held);
        quantity_increments.push(increment);
        minimum_quantities.push(u64::from(rule.minimum_order_quantity()));
        maximum_marketable_quantities.push(u64::from(rule.maximum_marketable_order_quantity()));
        maximum_auction_quantities.push(u64::from(rule.maximum_auction_order_quantity()));
        odd_lot_flags.push(rule.odd_lot_sell_only_full_exit());
    }

    let target_plan: IntegerTargetPlan = plan_integer_parent_intents(
        nav,
        target.instruments(),
        &row,
        &held_quantities,
        &unit_prices,
        &quantity_increments,
        &odd_lot_flags,
    )
    .map_err(|err| match err {
        CorePortfolioError::ResourceLimit { .. } => {
            resource("Portfolio target-share sizing overflow")
        }
        CorePortfolioError::PriceUnavailable { reason } => {
            PortfolioError::PriceUnavailable { reason }
        }
        CorePortfolioError::InvalidInput { detail } => PortfolioError::OwnerConflict { detail },
        other => PortfolioError::from(other),
    })?;

    for ((&instrument, &desired), &sizing_ticks) in target
        .instruments()
        .iter()
        .zip(&target_plan.desired_quantities)
        .zip(&sizing_ticks_vec)
    {
        target_positions.push(PortfolioTargetPositionRecord::new(
            target.id().clone(),
            at,
            date_binding_fingerprint.clone(),
            instrument,
            desired,
            sizing_ticks,
            price_scale,
        )?);
        if target_positions.len() > request.max_target_cells() {
            return Err(resource(
                "Portfolio target-position projection exceeds its cap",
            ));
        }
    }

    let prior_plans = plans.len();
    for intent in target_plan.intents {
        let intent: IntegerParentIntent = intent;
        let idx = intent.instrument_ordinal;
        let parent = target_ordinal
            .checked_mul(n_instruments)
            .and_then(|base| base.checked_add(idx))
            .ok_or_else(|| resource("Portfolio parent-order ordinal overflow"))?;
        let parent_ordinal = u32::try_from(parent)
            .map_err(|_| resource("Portfolio parent-order ordinal exceeds u32"))?;
        plans.push(T4ParentPlan {
            parent_ordinal,
            next_child_ordinal: 0,
            target_date: date,
            date_binding_fingerprint: date_binding_fingerprint.clone(),
            instrument: intent.instrument,
            side: intent.side,
            total_quantity: intent.quantity,
            scheduled_quantity: 0,
            minimum_quantity: minimum_quantities[idx],
            quantity_increment: quantity_increments[idx],
            maximum_marketable_quantity: maximum_marketable_quantities[idx],
            maximum_auction_quantity: maximum_auction_quantities[idx],
            odd_lot_full_exit: intent.odd_lot_full_exit,
        });
        if plans.len() > request.max_release_schedule_cells() || plans.len() > request.max_orders()
        {
            return Err(resource(
                "Portfolio parent release schedule exceeds its cap",
            ));
        }
    }
    if prior_plans > 0 {
        plans.sort_by_key(|plan| (plan.side == OrderSide::Buy, plan.instrument));
    }
    Ok(())
}

fn target_weight_row(
    target: &PortfolioTargetSnapshot,
    target_ordinal: usize,
) -> Result<Vec<f64>, PortfolioError> {
    let start = target_ordinal
        .checked_mul(target.instruments().len())
        .ok_or_else(|| resource("Portfolio target weight index overflow"))?;
    let end = start
        .checked_add(target.instruments().len())
        .ok_or_else(|| resource("Portfolio target weight row overflow"))?;
    target
        .weights()
        .get(start..end)
        .map(<[f64]>::to_vec)
        .ok_or_else(|| PortfolioError::OwnerConflict {
            detail: "Portfolio target weight row is absent".into(),
        })
}

fn cancel_for_superseding_target(
    orders: &mut [T4LiveOrder],
    active_orders: &mut Vec<usize>,
) -> Result<(), PortfolioError> {
    for index in active_orders.drain(..) {
        let order = orders
            .get_mut(index)
            .ok_or_else(|| resource("Portfolio active order index overflow"))?;
        if order.remaining()? > 0 {
            order.terminal = Some(PortfolioOrderDisposition::Canceled {
                reason: PortfolioCancelReason::SupersededByTarget,
            });
        }
    }
    Ok(())
}

fn child_deadline(
    policy: DeadlinePolicy,
    date: TradingDate,
    submitted_at: Timestamp,
    terminal_event_at: Timestamp,
    last_event_by_date: &BTreeMap<TradingDate, Timestamp>,
) -> Result<Timestamp, PortfolioError> {
    let deadline = match policy {
        DeadlinePolicy::Carry => terminal_event_at,
        DeadlinePolicy::Cancel | DeadlinePolicy::Expire => last_event_by_date
            .get(&date)
            .copied()
            .unwrap_or(submitted_at),
        DeadlinePolicy::Downgrade => {
            return Err(invalid("Portfolio T4 cannot downgrade residual orders"));
        }
    };
    Ok(deadline.max(submitted_at))
}

#[allow(
    clippy::too_many_arguments,
    reason = "quarantined T4 scheduled child release threads order/plan rosters and session context"
)]
fn release_scheduled_children(
    instrument: InstrumentId,
    ratio: BenchmarkReleaseRatio,
    auction: bool,
    submitted_at: Timestamp,
    deadline_at: Timestamp,
    request: &PortfolioRunRequest,
    preparation: &PortfolioPreparationRecord,
    target: &PortfolioTargetSnapshot,
    plans: &mut [T4ParentPlan],
    orders: &mut Vec<T4LiveOrder>,
    active_orders: &mut Vec<usize>,
) -> Result<(), PortfolioError> {
    for plan in plans
        .iter_mut()
        .filter(|plan| plan.instrument == instrument)
    {
        if plan.odd_lot_full_exit && !ratio.is_complete() {
            continue;
        }
        let desired = cumulative_scheduled_quantity(plan, ratio)?;
        let quantity = desired
            .checked_sub(plan.scheduled_quantity)
            .ok_or_else(|| resource("Portfolio release schedule regressed"))?;
        if quantity == 0 {
            continue;
        }
        plan.scheduled_quantity = desired;
        create_child_orders(
            plan,
            quantity,
            auction,
            submitted_at,
            deadline_at,
            request,
            preparation,
            target,
            orders,
            active_orders,
        )?;
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "quarantined T4 residual release threads order/plan rosters and session context"
)]
fn release_session_residuals(
    date: TradingDate,
    submitted_at: Timestamp,
    deadline_at: Timestamp,
    request: &PortfolioRunRequest,
    preparation: &PortfolioPreparationRecord,
    target: &PortfolioTargetSnapshot,
    plans: &mut [T4ParentPlan],
    orders: &mut Vec<T4LiveOrder>,
    active_orders: &mut Vec<usize>,
) -> Result<(), PortfolioError> {
    let auction = matches!(
        request.execution().order_execution_model().benchmark,
        ExecutionBenchmark::Open | ExecutionBenchmark::Close
    );
    for plan in plans.iter_mut().filter(|plan| plan.target_date == date) {
        let remaining = plan
            .total_quantity
            .checked_sub(plan.scheduled_quantity)
            .ok_or_else(|| resource("Portfolio release residual underflow"))?;
        if remaining == 0 {
            continue;
        }
        plan.scheduled_quantity = plan.total_quantity;
        create_child_orders(
            plan,
            remaining,
            auction,
            submitted_at,
            deadline_at,
            request,
            preparation,
            target,
            orders,
            active_orders,
        )?;
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "quarantined T4 child-order builder receives validated lot/session/plan parameters"
)]
fn create_child_orders(
    plan: &mut T4ParentPlan,
    quantity: u64,
    auction: bool,
    submitted_at: Timestamp,
    deadline_at: Timestamp,
    request: &PortfolioRunRequest,
    preparation: &PortfolioPreparationRecord,
    target: &PortfolioTargetSnapshot,
    orders: &mut Vec<T4LiveOrder>,
    active_orders: &mut Vec<usize>,
) -> Result<(), PortfolioError> {
    let maximum = if auction {
        plan.maximum_auction_quantity
    } else {
        plan.maximum_marketable_quantity
    };
    let mut remaining = quantity;
    while remaining > 0 {
        if orders.len() >= request.max_orders()
            || orders.len() >= preparation.resource_plan().orders()
        {
            return Err(resource("Portfolio child-order count exceeds its cap"));
        }
        let (child, rejection) = next_child_quantity(plan, remaining, maximum);
        if child == 0 {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio execution rule cannot form a positive child order".into(),
            });
        }
        let child_ordinal = plan.next_child_ordinal;
        plan.next_child_ordinal = plan
            .next_child_ordinal
            .checked_add(1)
            .ok_or_else(|| resource("Portfolio child-order ordinal overflow"))?;
        let terminal = rejection.map(|reason| PortfolioOrderDisposition::Rejected { reason });
        let order = T4LiveOrder::new(
            request,
            preparation,
            target,
            plan.parent_ordinal,
            child_ordinal,
            plan.date_binding_fingerprint.clone(),
            plan.instrument,
            plan.side,
            child,
            submitted_at,
            deadline_at,
            terminal.clone(),
        )?;
        let index = orders.len();
        orders.push(order);
        if terminal.is_none() {
            active_orders.push(index);
        }
        remaining = remaining
            .checked_sub(child)
            .ok_or_else(|| resource("Portfolio child split underflow"))?;
        if rejection.is_some() {
            break;
        }
    }
    Ok(())
}

fn cumulative_scheduled_quantity(
    plan: &T4ParentPlan,
    ratio: BenchmarkReleaseRatio,
) -> Result<u64, PortfolioError> {
    if ratio.denominator == 0 || ratio.numerator > ratio.denominator {
        return Err(resource("Portfolio release ratio is invalid"));
    }
    let raw = u128::from(plan.total_quantity)
        .checked_mul(ratio.numerator)
        .ok_or_else(|| resource("Portfolio cumulative release numerator overflow"))?
        / ratio.denominator;
    let raw =
        u64::try_from(raw).map_err(|_| resource("Portfolio cumulative release exceeds u64"))?;
    let desired = if ratio.is_complete() || plan.odd_lot_full_exit {
        raw
    } else {
        floor_integer_lots(raw, plan.quantity_increment).map_err(|err| {
            PortfolioError::OwnerConflict {
                detail: err.to_string(),
            }
        })?
    };
    Ok(desired.min(plan.total_quantity))
}

fn next_child_quantity(
    plan: &T4ParentPlan,
    remaining: u64,
    maximum: u64,
) -> (u64, Option<PortfolioRejectReason>) {
    let maximum_aligned = floor_integer_lots(maximum, plan.quantity_increment).unwrap_or(0);
    let odd_full_exit = plan.odd_lot_full_exit && remaining <= maximum;
    let standard_child = remaining.min(maximum_aligned);
    if maximum_aligned == 0 {
        (
            remaining,
            Some(PortfolioRejectReason::InvalidOrderIncrement),
        )
    } else if standard_child < plan.minimum_quantity && !odd_full_exit {
        (remaining, Some(PortfolioRejectReason::BelowMinimumOrder))
    } else if !standard_child.is_multiple_of(plan.quantity_increment) && !odd_full_exit {
        (
            remaining,
            Some(PortfolioRejectReason::InvalidOrderIncrement),
        )
    } else if odd_full_exit {
        (remaining.min(maximum), None)
    } else {
        (standard_child, None)
    }
}

fn finish_session_orders(
    policy: DeadlinePolicy,
    last_at: Timestamp,
    orders: &mut [T4LiveOrder],
    active_orders: &mut Vec<usize>,
) -> Result<(), PortfolioError> {
    if policy == DeadlinePolicy::Carry {
        return Ok(());
    }
    let mut next = Vec::new();
    next.try_reserve_exact(active_orders.len())
        .map_err(|_| resource("unable to reserve Portfolio live-order roster"))?;
    for index in active_orders.drain(..) {
        let order = orders
            .get_mut(index)
            .ok_or_else(|| resource("Portfolio active order index overflow"))?;
        if order.deadline_at <= last_at && order.remaining()? > 0 {
            order.terminal = Some(match policy {
                DeadlinePolicy::Cancel => PortfolioOrderDisposition::Canceled {
                    reason: PortfolioCancelReason::Deadline,
                },
                DeadlinePolicy::Expire => PortfolioOrderDisposition::Expired,
                DeadlinePolicy::Carry | DeadlinePolicy::Downgrade => {
                    return Err(invalid(
                        "unsupported deadline policy in session termination",
                    ));
                }
            });
        } else if order.remaining()? > 0 {
            next.push(index);
        }
    }
    *active_orders = next;
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "quarantined T4 continuous book matcher mutates live order/fill/account state"
)]
fn match_book_orders(
    instrument: InstrumentId,
    book: &mut PortfolioLevelBook,
    event: &PortfolioMarketEvent,
    date: TradingDate,
    next_available_date: TradingDate,
    request: &PortfolioRunRequest,
    price_scale: i64,
    orders: &mut [T4LiveOrder],
    active_orders: &mut Vec<usize>,
    fills: &mut Vec<PortfolioFillRecord>,
    account: &mut T4Account,
) -> Result<(), PortfolioError> {
    for &index in active_orders.iter() {
        if orders[index].instrument != instrument || orders[index].terminal.is_some() {
            continue;
        }
        let remaining = orders[index].remaining()?;
        let side = orders[index].side;
        let mut candidates = book.take_marketable(side, remaining, None)?;
        let mut stopped = false;
        for (level, (ticks, candidate)) in candidates.iter_mut().enumerate() {
            if stopped {
                restore_depth(book, side, *ticks, *candidate)?;
                continue;
            }
            let executable = constrained_quantity(
                &orders[index],
                *candidate,
                *ticks,
                date,
                price_scale,
                account,
                request.execution().cost(),
            )?;
            if executable < *candidate {
                restore_depth(book, side, *ticks, *candidate - executable)?;
                stopped = true;
            }
            if executable == 0 {
                if orders[index].filled_quantity == 0 {
                    orders[index].terminal = Some(PortfolioOrderDisposition::Rejected {
                        reason: if side == OrderSide::Buy {
                            PortfolioRejectReason::InsufficientCash
                        } else {
                            PortfolioRejectReason::InsufficientAvailablePosition
                        },
                    });
                }
                continue;
            }
            record_fill(
                index,
                u32::try_from(level)
                    .map_err(|_| resource("Portfolio fill level ordinal exceeds u32"))?,
                executable,
                *ticks,
                event,
                date,
                next_available_date,
                request,
                price_scale,
                orders,
                fills,
                account,
            )?;
        }
    }
    retain_live_orders(orders, active_orders)
}

#[allow(
    clippy::too_many_arguments,
    reason = "quarantined T4 auction matcher mutates live order/fill/account state"
)]
fn match_auction_orders(
    instrument: InstrumentId,
    price_ticks: i64,
    allowed: &mut u64,
    event: &PortfolioMarketEvent,
    date: TradingDate,
    next_available_date: TradingDate,
    request: &PortfolioRunRequest,
    price_scale: i64,
    orders: &mut [T4LiveOrder],
    active_orders: &mut Vec<usize>,
    fills: &mut Vec<PortfolioFillRecord>,
    account: &mut T4Account,
) -> Result<(), PortfolioError> {
    for &index in active_orders.iter() {
        if *allowed == 0 {
            break;
        }
        if orders[index].instrument != instrument || orders[index].terminal.is_some() {
            continue;
        }
        let candidate = orders[index].remaining()?.min(*allowed);
        let executable = constrained_quantity(
            &orders[index],
            candidate,
            price_ticks,
            date,
            price_scale,
            account,
            request.execution().cost(),
        )?;
        if executable == 0 {
            if orders[index].filled_quantity == 0 {
                orders[index].terminal = Some(PortfolioOrderDisposition::Rejected {
                    reason: if orders[index].side == OrderSide::Buy {
                        PortfolioRejectReason::InsufficientCash
                    } else {
                        PortfolioRejectReason::InsufficientAvailablePosition
                    },
                });
            }
            continue;
        }
        record_fill(
            index,
            0,
            executable,
            price_ticks,
            event,
            date,
            next_available_date,
            request,
            price_scale,
            orders,
            fills,
            account,
        )?;
        *allowed -= executable;
    }
    retain_live_orders(orders, active_orders)
}

fn constrained_quantity(
    order: &T4LiveOrder,
    candidate: u64,
    price_ticks: i64,
    date: TradingDate,
    price_scale: i64,
    account: &T4Account,
    cost: PortfolioCostDecl,
) -> Result<u64, PortfolioError> {
    let position_cap = if order.side == OrderSide::Sell {
        available_quantity(&account.lots, order.instrument, date)?.min(candidate)
    } else {
        candidate
    };
    if position_cap == 0 {
        return Ok(0);
    }
    let affordable = |quantity: u64| -> Result<bool, PortfolioError> {
        if quantity == 0 {
            return Ok(true);
        }
        let notional = quantity as f64 * price_ticks as f64 / price_scale as f64;
        let mut fee = order.fee;
        let charge = fee.charge_fill(cost, order.side, notional)?;
        let next_cash = if order.side == OrderSide::Buy {
            account.cash_cny - notional - charge
        } else {
            account.cash_cny + notional - charge
        };
        Ok(next_cash.is_finite() && next_cash >= -1e-12)
    };
    if affordable(position_cap)? {
        return Ok(position_cap);
    }
    let mut low = 0u64;
    let mut high = position_cap;
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        if affordable(mid)? {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    Ok(low)
}

#[allow(
    clippy::too_many_arguments,
    reason = "quarantined T4 fill recorder appends fill evidence and updates cash/lot ledger"
)]
fn record_fill(
    order_index: usize,
    level_ordinal: u32,
    quantity: u64,
    price_ticks: i64,
    event: &PortfolioMarketEvent,
    date: TradingDate,
    next_available_date: TradingDate,
    request: &PortfolioRunRequest,
    price_scale: i64,
    orders: &mut [T4LiveOrder],
    fills: &mut Vec<PortfolioFillRecord>,
    account: &mut T4Account,
) -> Result<(), PortfolioError> {
    if fills.len() >= request.max_fills() {
        return Err(resource("Portfolio fill count exceeds its cap"));
    }
    let order = orders
        .get_mut(order_index)
        .ok_or_else(|| resource("Portfolio fill order index overflow"))?;
    let notional = quantity as f64 * price_ticks as f64 / price_scale as f64;
    let fee = order
        .fee
        .charge_fill(request.execution().cost(), order.side, notional)?;
    let next_cash = if order.side == OrderSide::Buy {
        account.cash_cny - notional - fee
    } else {
        account.cash_cny + notional - fee
    };
    if !next_cash.is_finite() || next_cash < -1e-12 {
        return Err(PortfolioError::OwnerConflict {
            detail: "Portfolio fill would make cash negative".into(),
        });
    }
    if order.side == OrderSide::Sell {
        consume_available_lots(&mut account.lots, order.instrument, date, quantity)?;
    }
    account.cash_cny = if next_cash < 0.0 { 0.0 } else { next_cash };
    let fill_ordinal =
        u32::try_from(fills.len()).map_err(|_| resource("Portfolio fill ordinal exceeds u32"))?;
    let fill = PortfolioFillRecord::new(
        order.order_id.clone(),
        event.deterministic_fingerprint(
            request.max_artifact_bytes(),
            request.max_task_allocation_bytes(),
        )?,
        level_ordinal,
        fill_ordinal,
        order.instrument,
        order.side,
        quantity,
        price_ticks,
        fee,
        event.at,
    )?;
    order.filled_quantity = order
        .filled_quantity
        .checked_add(quantity)
        .ok_or_else(|| resource("Portfolio filled quantity overflow"))?;
    if order.side == OrderSide::Buy {
        account.lots.push(T4LiveLot {
            instrument: order.instrument,
            acquired_on: date,
            available_on: next_available_date,
            quantity,
            source_fill_id: fill.fill_id().clone(),
        });
    }
    fills.push(fill);
    Ok(())
}

fn restore_depth(
    book: &mut PortfolioLevelBook,
    side: OrderSide,
    price_ticks: i64,
    quantity: u64,
) -> Result<(), PortfolioError> {
    if quantity == 0 {
        return Ok(());
    }
    let displayed_side = if side == OrderSide::Buy {
        OrderSide::Sell
    } else {
        OrderSide::Buy
    };
    match book
        .levels
        .binary_search_by(|level| compare_level_key(level, displayed_side, price_ticks))
    {
        Ok(index) => {
            book.levels[index].quantity = book.levels[index]
                .quantity
                .checked_add(quantity)
                .ok_or_else(|| resource("Portfolio displayed-depth restoration overflow"))?;
        }
        Err(index) => {
            if book.levels.len() >= book.max_levels {
                return Err(resource(
                    "Portfolio displayed-depth restoration exceeds its level cap",
                ));
            }
            book.levels.insert(
                index,
                PortfolioBookLevel {
                    side: displayed_side,
                    price_ticks,
                    quantity,
                },
            );
        }
    }
    Ok(())
}

fn retain_live_orders(
    orders: &[T4LiveOrder],
    active_orders: &mut Vec<usize>,
) -> Result<(), PortfolioError> {
    let mut next = Vec::new();
    next.try_reserve_exact(active_orders.len())
        .map_err(|_| resource("unable to reserve Portfolio live-order roster"))?;
    for index in active_orders.drain(..) {
        let order = orders
            .get(index)
            .ok_or_else(|| resource("Portfolio active order index overflow"))?;
        if order.terminal.is_none() && order.remaining()? > 0 {
            next.push(index);
        }
    }
    *active_orders = next;
    Ok(())
}

fn available_quantity(
    lots: &[T4LiveLot],
    instrument: InstrumentId,
    date: TradingDate,
) -> Result<u64, PortfolioError> {
    lots.iter()
        .filter(|lot| lot.instrument == instrument && lot.available_on <= date && lot.quantity > 0)
        .try_fold(0u64, |sum, lot| {
            sum.checked_add(lot.quantity)
                .ok_or_else(|| resource("Portfolio available position overflow"))
        })
}

fn consume_available_lots(
    lots: &mut [T4LiveLot],
    instrument: InstrumentId,
    date: TradingDate,
    quantity: u64,
) -> Result<(), PortfolioError> {
    let mut remaining = quantity;
    for lot in lots
        .iter_mut()
        .filter(|lot| lot.instrument == instrument && lot.available_on <= date && lot.quantity > 0)
    {
        let take = remaining.min(lot.quantity);
        lot.quantity -= take;
        remaining -= take;
        if remaining == 0 {
            return Ok(());
        }
    }
    Err(PortfolioError::OwnerConflict {
        detail: "Portfolio sell fill exceeds T+1-available lots".into(),
    })
}

fn aggregate_positions(lots: &[T4LiveLot]) -> Result<Vec<(InstrumentId, u64)>, PortfolioError> {
    let mut positions = BTreeMap::<InstrumentId, u64>::new();
    for lot in lots.iter().filter(|lot| lot.quantity > 0) {
        let quantity = positions.entry(lot.instrument).or_default();
        *quantity = quantity
            .checked_add(lot.quantity)
            .ok_or_else(|| resource("Portfolio terminal position overflow"))?;
    }
    Ok(positions.into_iter().collect())
}

fn aggregate_available_positions(
    lots: &[T4LiveLot],
    date: TradingDate,
) -> Result<Vec<(InstrumentId, u64)>, PortfolioError> {
    let mut positions = BTreeMap::<InstrumentId, u64>::new();
    for lot in lots
        .iter()
        .filter(|lot| lot.quantity > 0 && lot.available_on <= date)
    {
        let quantity = positions.entry(lot.instrument).or_default();
        *quantity = quantity
            .checked_add(lot.quantity)
            .ok_or_else(|| resource("Portfolio available position overflow"))?;
    }
    Ok(positions.into_iter().collect())
}

fn marked_nav(
    cash_cny: f64,
    positions: &[(InstrumentId, u64)],
    price: &PortfolioPriceSnapshot,
    session_ordinal: usize,
    price_scale: i64,
) -> Result<f64, PortfolioError> {
    let mut quantities = Vec::with_capacity(positions.len());
    let mut unit_prices = Vec::with_capacity(positions.len());
    for (instrument, quantity) in positions {
        let instrument_ordinal = price.instruments().binary_search(instrument).map_err(|_| {
            PortfolioError::SourceMismatch {
                detail: "Portfolio position is absent from the mark-price axis".into(),
            }
        })?;
        let mark = price
            .closing_mark_at(session_ordinal, instrument_ordinal)?
            .ok_or_else(|| PortfolioError::PriceUnavailable {
                reason: "Portfolio held position has no closing mark".into(),
            })?;
        quantities.push(*quantity as f64);
        unit_prices.push(mark as f64 / price_scale as f64);
    }
    strict_marked_nav(cash_cny, &quantities, &unit_prices).map_err(|err| match err {
        CorePortfolioError::PriceUnavailable { reason } => {
            PortfolioError::PriceUnavailable { reason }
        }
        _ => PortfolioError::OwnerConflict {
            detail: "Portfolio daily marked NAV is invalid".into(),
        },
    })
}

fn resource(detail: impl Into<String>) -> PortfolioError {
    PortfolioError::ResourceLimit {
        detail: detail.into(),
    }
}

fn validate_depth10(
    bids: &[(i64, u64)],
    asks: &[(i64, u64)],
    previous_close_ticks: i64,
) -> Result<(), PortfolioError> {
    if bids.is_empty() || asks.is_empty() || bids.len() > 10 || asks.len() > 10 {
        return Err(invalid("Depth10 requires one to ten levels on each side"));
    }
    if previous_close_ticks <= 0
        || bids
            .iter()
            .chain(asks)
            .any(|(price, quantity)| *price <= 0 || *quantity == 0)
        || !bids.windows(2).all(|pair| pair[0].0 > pair[1].0)
        || !asks.windows(2).all(|pair| pair[0].0 < pair[1].0)
        || bids[0].0 >= asks[0].0
    {
        return Err(invalid(
            "Depth10 levels must be positive, unique, ordered, and uncrossed",
        ));
    }
    Ok(())
}

fn invalid(detail: impl Into<String>) -> PortfolioError {
    PortfolioError::InvalidRequest {
        detail: detail.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legacy::account_matrix::{
        AccountBacktestRecord, AccountBacktestRequest, AccountBarBenchmark, AccountCostDecl,
        AccountDataAuthorityDecl, AccountExecutionDecl, AccountImpactDecl, AccountMatrixBook,
        plan_account_matrix, run_account_matrix,
    };
    use crate::legacy::matching::{
        AuctionDecl, BarPathDecl, BlockBasketDecl, CrossBookDecl, LimitMoveDecl, MatchMode,
        MatchingDecl, QueueingDecl, ReopeningDecl, SessionDecl, TriggerSemanticsDecl,
        ZeroSharePolicy,
    };
    use crate::legacy::serial_matrix::{LocalTimeOfDay as BenchmarkTimeOfDay, OrderExecutionModel};
    use alfars_contracts::domain_ids::opt::OptRunId;
    use alfars_core::codec::canonical_json::Sha256Sink;
    use alfars_core::ids::{DataVersion, DatasetHandle, Sha256Hex};
    use alfars_core::time::{Date, DateRange, Timestamp};
    use alfars_data::legacy::execution::lob_replay::{
        PortfolioDepth10, PortfolioIncrementalOrderingKind, PortfolioMarketEvent,
        PortfolioMarketEventChunk, PortfolioMarketEventPayload, PortfolioMarketReplaySnapshot,
        PortfolioResolvedReconstructionSegment, PortfolioTradeEvent,
    };
    use alfars_data::legacy::execution::{SaleProceedsBuyingPower, SecurityResaleAvailability};
    use alfars_portfolio::legacy::t4::{
        PortfolioAllocationDecl, PortfolioBookBinding, PortfolioBookBindingInit,
        PortfolioBookReconstructionDecl, PortfolioMarkPolicy, PortfolioMarketDataDecl,
        PortfolioReconstructionSegmentDecl, PortfolioRunLimits, PortfolioSizingSourceDecl,
        PortfolioSleeveInput, PortfolioT4Decl, ResolvedPortfolioBook, build_portfolio_target,
    };
    use std::io::Write;

    fn execution_anchor_hash(seed: u8) -> String {
        format!("{seed:02x}").repeat(32)
    }

    fn execution_anchor_date() -> Date {
        Date::from_civil(2025, 1, 2).unwrap()
    }

    fn execution_anchor_trading_date() -> TradingDate {
        TradingDate::from_days(execution_anchor_date().days() as u64)
    }

    fn execution_anchor_at(hour: u32, minute: u32, second: u32) -> Timestamp {
        assert!(hour >= 8);
        Timestamp::from_civil_utc(
            2025,
            1,
            2,
            u8::try_from(hour - 8).expect("anchor UTC hour fits u8"),
            u8::try_from(minute).expect("anchor minute fits u8"),
            u8::try_from(second).expect("anchor second fits u8"),
            0,
        )
        .unwrap()
    }

    fn execution_anchor_matching(max_ratio: f64) -> MatchingDecl {
        MatchingDecl {
            mode: MatchMode::TickLob,
            participation: ParticipationDecl::Clamp { max_ratio },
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
                        SessionTimeOfDay::from_hms(9, 30, 0),
                        SessionTimeOfDay::from_hms(11, 30, 0),
                    ),
                    (
                        SessionTimeOfDay::from_hms(13, 0, 0),
                        SessionTimeOfDay::from_hms(15, 0, 0),
                    ),
                ],
            },
        }
    }

    fn execution_anchor_request(
        benchmark: ExecutionBenchmark,
        cost: PortfolioCostDecl,
        initial_cash: f64,
        max_ratio: f64,
    ) -> PortfolioRunRequest {
        execution_anchor_request_with_sizing(
            benchmark,
            SizingPolicy::FixedAtDecision,
            PortfolioSizingSourceDecl::PreviousSessionCloseV1,
            cost,
            initial_cash,
            max_ratio,
        )
    }

    fn execution_anchor_request_with_sizing(
        benchmark: ExecutionBenchmark,
        sizing: SizingPolicy,
        sizing_source: PortfolioSizingSourceDecl,
        cost: PortfolioCostDecl,
        initial_cash: f64,
        max_ratio: f64,
    ) -> PortfolioRunRequest {
        let date = execution_anchor_date();
        let window = DateRange::new(date, date).unwrap();
        let data = PortfolioMarketDataDecl::new(
            "cn-daily".into(),
            "cn-tick".into(),
            "cn-rules".into(),
            vec![
                PortfolioReconstructionSegmentDecl::new(
                    window,
                    PortfolioBookReconstructionDecl::DepthSnapshot10,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let execution = PortfolioT4Decl::historical_cn_v1(
            execution_anchor_matching(max_ratio),
            OrderExecutionModel { benchmark, sizing },
            sizing_source,
            PortfolioMarkPolicy::LastTradeOrObservedAuctionThenPreviousCloseV1,
            cost,
            initial_cash,
        )
        .unwrap();
        PortfolioRunRequest::new(
            vec![
                PortfolioSleeveInput::new(
                    "execution-anchor".into(),
                    vec![OptRunId::parse(&execution_anchor_hash(1)).unwrap()],
                )
                .unwrap(),
            ],
            PortfolioAllocationDecl::Equal,
            window,
            Timestamp::from_civil_utc(2025, 1, 3, 0, 0, 0, 0).unwrap(),
            data,
            execution,
            PortfolioRunLimits {
                max_sleeves: 1,
                max_input_books: 1,
                max_rebalance_dates: 1,
                max_assets: 4,
                max_target_cells: 16,
                max_reconstruction_segments: 1,
                max_market_events: 100,
                max_event_chunks: 10,
                max_events_per_chunk: 10,
                max_book_levels: 20,
                max_reconciliation_snapshots: 4,
                max_mark_sessions: 4,
                max_mark_cells: 16,
                max_release_schedule_cells: 64,
                max_orders: 64,
                max_fills: 64,
                max_dependency_edges: 64,
                max_artifact_bytes: 1_000_000,
                max_task_allocation_bytes: 16_000_000,
            },
        )
        .unwrap()
    }

    fn execution_anchor_live_order(
        seed: u8,
        instrument: InstrumentId,
        side: OrderSide,
        quantity: u64,
        submitted_at: Timestamp,
    ) -> T4LiveOrder {
        T4LiveOrder {
            order_id: PortfolioOrderId::from_digest(execution_anchor_hash(seed)),
            parent_ordinal: u32::from(seed),
            child_ordinal: 0,
            date_binding_fingerprint: execution_anchor_hash(seed.wrapping_add(1)),
            instrument,
            side,
            requested_quantity: quantity,
            released_quantity: quantity,
            filled_quantity: 0,
            submitted_at,
            deadline_at: execution_anchor_at(15, 0, 0),
            fee: PortfolioFeeAccumulator::default(),
            terminal: None,
        }
    }

    fn execution_anchor_depth_event(
        at: Timestamp,
        source_ordinal: u64,
        instrument: InstrumentId,
        displayed_quantity: u64,
    ) -> PortfolioMarketEvent {
        PortfolioMarketEvent {
            at,
            source_ordinal,
            payload: PortfolioMarketEventPayload::DepthSnapshot(PortfolioDepth10 {
                instrument,
                bids: vec![(9_900, displayed_quantity)],
                asks: vec![(10_000, displayed_quantity)],
                previous_close_ticks: 9_800,
            }),
        }
    }

    fn observed_open_request(day: Date) -> PortfolioRunRequest {
        let matching = MatchingDecl {
            mode: MatchMode::TickLob,
            participation: ParticipationDecl::Clamp { max_ratio: 0.1 },
            limit_move: LimitMoveDecl::Enabled,
            auction_inclusion: AuctionDecl::Include {
                phases: vec![AuctionPhase::OpenAuction],
            },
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
                        SessionTimeOfDay::from_hms(9, 30, 0),
                        SessionTimeOfDay::from_hms(11, 30, 0),
                    ),
                    (
                        SessionTimeOfDay::from_hms(13, 0, 0),
                        SessionTimeOfDay::from_hms(15, 0, 0),
                    ),
                ],
            },
        };
        let window = DateRange::new(day, day).unwrap();
        PortfolioRunRequest::new(
            vec![
                PortfolioSleeveInput::new(
                    "real-open".into(),
                    vec![OptRunId::parse(&"11".repeat(32)).unwrap()],
                )
                .unwrap(),
            ],
            PortfolioAllocationDecl::Equal,
            window,
            Timestamp::from_micros((day.days() as u64 + 1) * 86_400_000_000 - 1),
            PortfolioMarketDataDecl::new(
                "cn-daily".into(),
                "cn-tick".into(),
                "cn-rules".into(),
                vec![
                    PortfolioReconstructionSegmentDecl::new(
                        window,
                        PortfolioBookReconstructionDecl::DepthSnapshot10,
                    )
                    .unwrap(),
                ],
            )
            .unwrap(),
            PortfolioT4Decl::historical_cn_v1(
                matching,
                OrderExecutionModel {
                    benchmark: ExecutionBenchmark::Open,
                    sizing: SizingPolicy::FixedAtDecision,
                },
                PortfolioSizingSourceDecl::PreviousSessionCloseV1,
                PortfolioMarkPolicy::LastTradeOrObservedAuctionThenPreviousCloseV1,
                PortfolioCostDecl::new(0.0003, 5.0, 0.0, 0.001).unwrap(),
                10_000_000.0,
            )
            .unwrap(),
            PortfolioRunLimits {
                max_sleeves: 1,
                max_input_books: 1,
                max_rebalance_dates: 1,
                max_assets: 1,
                max_target_cells: 1,
                max_reconstruction_segments: 1,
                max_market_events: 10_000,
                max_event_chunks: 100,
                max_events_per_chunk: 100,
                max_book_levels: 20,
                max_reconciliation_snapshots: 1,
                max_mark_sessions: 1,
                max_mark_cells: 1,
                max_release_schedule_cells: 10,
                max_orders: 10,
                max_fills: 10,
                max_dependency_edges: 16,
                max_artifact_bytes: 1_000_000,
                max_task_allocation_bytes: 8_000_000,
            },
        )
        .unwrap()
    }

    #[test]
    fn portfolio_t4_synthetic_open_auction_snapshot_exact() {
        let date = Date::from_civil(2025, 12, 31).unwrap();
        let trading_date = TradingDate::from_days(date.days() as u64);
        let instrument = InstrumentId::new(1);
        let event = PortfolioMarketEvent {
            at: Timestamp::from_civil_utc(2025, 12, 31, 1, 25, 0, 0).unwrap(),
            source_ordinal: 1,
            payload: PortfolioMarketEventPayload::ObservedAuction {
                instrument,
                phase: AuctionPhase::OpenAuction,
                price_ticks: 114_800,
                matched_quantity: 399_100,
                amount_cny_bits: 4_581_668.0_f64.to_bits(),
            },
        };
        assert_eq!(
            event.at,
            Timestamp::from_civil_utc(2025, 12, 31, 1, 25, 0, 0).unwrap()
        );
        assert!(matches!(
            event.payload,
            PortfolioMarketEventPayload::ObservedAuction {
                instrument: observed_instrument,
                phase: AuctionPhase::OpenAuction,
                price_ticks: 114_800,
                matched_quantity: 399_100,
                amount_cny_bits,
            } if observed_instrument == instrument
                && amount_cny_bits == 4_581_668.0_f64.to_bits()
        ));

        let mut engine = PortfolioReplayEngine::new(20).unwrap();
        assert_eq!(
            engine.apply_event(&event).unwrap(),
            PortfolioReplayBoundary::Auction {
                instrument,
                phase: AuctionPhase::OpenAuction,
                price_ticks: 114_800,
                matched_quantity: 399_100,
            }
        );

        let request = observed_open_request(date);
        let mut allowed = observed_auction_allowance(399_100, 0.1, 100).unwrap();
        assert_eq!(allowed, 39_900, "the real allowance is board-rounded");
        let mut orders = vec![
            T4LiveOrder {
                order_id: PortfolioOrderId::from_digest("22".repeat(32)),
                parent_ordinal: 0,
                child_ordinal: 0,
                date_binding_fingerprint: "33".repeat(32),
                instrument,
                side: OrderSide::Buy,
                requested_quantity: 20_000,
                released_quantity: 20_000,
                filled_quantity: 0,
                submitted_at: event.at,
                deadline_at: event.at,
                fee: PortfolioFeeAccumulator::default(),
                terminal: None,
            },
            T4LiveOrder {
                order_id: PortfolioOrderId::from_digest("23".repeat(32)),
                parent_ordinal: 1,
                child_ordinal: 1,
                date_binding_fingerprint: "34".repeat(32),
                instrument,
                side: OrderSide::Buy,
                requested_quantity: 30_000,
                released_quantity: 30_000,
                filled_quantity: 0,
                submitted_at: event.at,
                deadline_at: event.at,
                fee: PortfolioFeeAccumulator::default(),
                terminal: None,
            },
        ];
        let mut active_orders = vec![0, 1];
        let mut fills = Vec::new();
        let mut account = T4Account {
            cash_cny: request.execution().initial_cash(),
            lots: Vec::new(),
        };
        match_auction_orders(
            instrument,
            114_800,
            &mut allowed,
            &event,
            trading_date,
            TradingDate::from_days(trading_date.days() + 1),
            &request,
            10_000,
            &mut orders,
            &mut active_orders,
            &mut fills,
            &mut account,
        )
        .unwrap();
        assert_eq!(allowed, 0);
        assert_eq!(fills.len(), 2);
        assert_eq!(fills[0].price_ticks(), 114_800);
        assert_eq!(fills[0].quantity(), 20_000);
        assert_eq!(fills[1].quantity(), 19_900);
        assert_eq!(fills[0].at(), event.at);
        assert_eq!(fills[1].at(), event.at);

        let zero_price_event = PortfolioMarketEvent {
            at: event.at,
            source_ordinal: 2,
            payload: PortfolioMarketEventPayload::ObservedAuction {
                instrument,
                phase: AuctionPhase::OpenAuction,
                price_ticks: 0,
                matched_quantity: 100,
                amount_cny_bits: 0.0_f64.to_bits(),
            },
        };
        assert!(engine.apply_event(&zero_price_event).is_err());

        let zero_qty_event = PortfolioMarketEvent {
            at: event.at,
            source_ordinal: 3,
            payload: PortfolioMarketEventPayload::ObservedAuction {
                instrument,
                phase: AuctionPhase::OpenAuction,
                price_ticks: 114_800,
                matched_quantity: 0,
                amount_cny_bits: 0.0_f64.to_bits(),
            },
        };
        assert!(engine.apply_event(&zero_qty_event).is_err());
    }

    #[test]
    fn portfolio_t4_snapshot_reconstruction_trade_no_mutation_exact() {
        let mut book = PortfolioLevelBook::new(20).unwrap();
        book.replace_depth10(
            &[(10_000, 500), (9_900, 400)],
            &[(10_100, 300), (10_200, 600)],
            10_000,
        )
        .unwrap();
        let anchored = book.clone();
        PortfolioLevelBook::observe_trade(10_100, 200).unwrap();
        assert_eq!(
            book, anchored,
            "snapshot mode never infers a level mutation from trades"
        );

        book.replace_depth10(&[(10_050, 700)], &[(10_150, 800)], 10_000)
            .unwrap();
        assert_eq!(
            book.top_ten().unwrap(),
            (vec![(10_050, 700)], vec![(10_150, 800)])
        );
        assert!(
            book.replace_depth10(&[(10_200, 1)], &[(10_100, 1)], 10_000)
                .is_err()
        );
    }

    #[test]
    fn portfolio_t4_snapshot_fill_cash_fee_and_t1_lot_exact() {
        let instrument = InstrumentId::new(11);
        let acquired_on = TradingDate::from_days(20_000);
        let available_on = TradingDate::from_days(20_001);
        let mut book = PortfolioLevelBook::new(20).unwrap();
        book.replace_depth10(&[(9_900, 500)], &[(10_000, 100)], 9_800)
            .unwrap();
        let displayed = book.take_marketable(OrderSide::Buy, 100, None).unwrap();
        assert_eq!(displayed, vec![(10_000, 100)]);

        let cost = PortfolioCostDecl::new(0.0003, 5.0, 0.0, 0.001).unwrap();
        let notional = 100.0;
        let fee = PortfolioFeeAccumulator::default()
            .charge_fill(cost, OrderSide::Buy, notional)
            .unwrap();
        assert_eq!(fee, 5.0);
        let cash = 1_000.0 - notional - fee;
        assert_eq!(cash, 895.0);

        let mut lots = vec![T4LiveLot {
            instrument,
            acquired_on,
            available_on,
            quantity: 100,
            source_fill_id: PortfolioFillId::from_digest("1".repeat(64)),
        }];
        assert_eq!(aggregate_positions(&lots).unwrap(), vec![(instrument, 100)]);
        assert!(
            aggregate_available_positions(&lots, acquired_on)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            aggregate_available_positions(&lots, available_on).unwrap(),
            vec![(instrument, 100)]
        );
        assert!(consume_available_lots(&mut lots, instrument, acquired_on, 100).is_err());
        consume_available_lots(&mut lots, instrument, available_on, 100).unwrap();
        assert!(aggregate_positions(&lots).unwrap().is_empty());
    }

    #[test]
    fn portfolio_t4_incremental_atomic_group_reconcile_exact() {
        let mut book = PortfolioLevelBook::new(20).unwrap();
        book.apply_incremental_group(&[
            PortfolioLevelDelta {
                action: PortfolioBookAction::Clear,
                side: OrderSide::Buy,
                price_ticks: 0,
                quantity: 0,
            },
            PortfolioLevelDelta {
                action: PortfolioBookAction::Add,
                side: OrderSide::Buy,
                price_ticks: 10_000,
                quantity: 500,
            },
            PortfolioLevelDelta {
                action: PortfolioBookAction::Add,
                side: OrderSide::Sell,
                price_ticks: 10_100,
                quantity: 300,
            },
        ])
        .unwrap();
        book.previous_close_ticks = Some(9_900);
        book.apply_incremental_group(&[
            PortfolioLevelDelta {
                action: PortfolioBookAction::Update,
                side: OrderSide::Buy,
                price_ticks: 10_000,
                quantity: 650,
            },
            PortfolioLevelDelta {
                action: PortfolioBookAction::Add,
                side: OrderSide::Sell,
                price_ticks: 10_200,
                quantity: 200,
            },
        ])
        .unwrap();
        book.reconcile_depth10(&[(10_000, 650)], &[(10_100, 300), (10_200, 200)], 9_900)
            .unwrap();

        let before_invalid = book.clone();
        assert!(
            book.apply_incremental_group(&[PortfolioLevelDelta {
                action: PortfolioBookAction::Delete,
                side: OrderSide::Sell,
                price_ticks: 10_300,
                quantity: 0,
            }])
            .is_err()
        );
        assert_eq!(book, before_invalid, "invalid group is atomic");

        let fills = book.take_marketable(OrderSide::Buy, 400, None).unwrap();
        assert_eq!(fills, vec![(10_100, 300), (10_200, 100)]);
        assert_eq!(book.top_ten().unwrap().1, vec![(10_200, 100)]);
    }

    #[test]
    fn portfolio_t4_level_cap_minus_one_exact_max_and_rollback() {
        let mut book = PortfolioLevelBook::new(4).unwrap();
        book.apply_incremental_group(&[
            PortfolioLevelDelta {
                action: PortfolioBookAction::Clear,
                side: OrderSide::Buy,
                price_ticks: 0,
                quantity: 0,
            },
            PortfolioLevelDelta {
                action: PortfolioBookAction::Add,
                side: OrderSide::Buy,
                price_ticks: 10_000,
                quantity: 500,
            },
            PortfolioLevelDelta {
                action: PortfolioBookAction::Add,
                side: OrderSide::Buy,
                price_ticks: 9_900,
                quantity: 400,
            },
            PortfolioLevelDelta {
                action: PortfolioBookAction::Add,
                side: OrderSide::Sell,
                price_ticks: 10_100,
                quantity: 300,
            },
        ])
        .unwrap();
        assert_eq!(book.levels.len(), 3, "cap-minus-one is admitted");

        book.apply_incremental_group(&[PortfolioLevelDelta {
            action: PortfolioBookAction::Add,
            side: OrderSide::Sell,
            price_ticks: 10_200,
            quantity: 200,
        }])
        .unwrap();
        assert_eq!(book.levels.len(), 4, "the exact cap is admitted");

        let at_cap = book.clone();
        let error = book
            .apply_incremental_group(&[PortfolioLevelDelta {
                action: PortfolioBookAction::Add,
                side: OrderSide::Buy,
                price_ticks: 9_800,
                quantity: 100,
            }])
            .unwrap_err();
        assert!(matches!(error, PortfolioError::ResourceLimit { .. }));
        assert_eq!(book, at_cap, "a cap breach rolls back the whole group");
    }

    #[test]
    fn portfolio_t4_pending_group_cap_is_checked_and_atomic() {
        let instrument = InstrumentId::new(19);
        let event = |source_ordinal, action, side, price_ticks, quantity| -> PortfolioMarketEvent {
            PortfolioMarketEvent {
                at: Timestamp::from_micros(1),
                source_ordinal,
                payload: PortfolioMarketEventPayload::BookDelta {
                    instrument,
                    action,
                    side,
                    price_ticks,
                    quantity,
                    channel: 1,
                    sequence: source_ordinal,
                    event_group: 7,
                    last_in_group: false,
                },
            }
        };
        let mut engine = PortfolioReplayEngine::new(2).unwrap();
        engine
            .apply_event(&event(1, PortfolioBookAction::Clear, OrderSide::Buy, 0, 0))
            .unwrap();
        engine
            .apply_event(&event(
                2,
                PortfolioBookAction::Add,
                OrderSide::Buy,
                10_000,
                100,
            ))
            .unwrap();
        engine
            .apply_event(&event(
                3,
                PortfolioBookAction::Add,
                OrderSide::Sell,
                10_100,
                100,
            ))
            .unwrap();
        let pending = engine.pending.as_ref().unwrap();
        assert_eq!(pending.deltas.len(), 3);
        assert!(pending.deltas.capacity() >= 3);

        let error = engine
            .apply_event(&event(
                4,
                PortfolioBookAction::Add,
                OrderSide::Sell,
                10_200,
                100,
            ))
            .unwrap_err();
        assert!(matches!(error, PortfolioError::ResourceLimit { .. }));
        assert_eq!(engine.pending.as_ref().unwrap().deltas.len(), 3);
        assert!(
            engine.book(instrument).is_none(),
            "no partial group is applied"
        );
    }

    #[test]
    fn portfolio_t4_chunk_stream_snapshot_incremental_exact() {
        let instrument = InstrumentId::new(7);
        let snapshot = PortfolioMarketEventChunk::new(
            0,
            vec![PortfolioMarketEvent {
                at: Timestamp::from_micros(1),
                source_ordinal: 1,
                payload: PortfolioMarketEventPayload::DepthSnapshot(PortfolioDepth10 {
                    instrument,
                    bids: vec![(10_000, 100)],
                    asks: vec![(10_100, 200)],
                    previous_close_ticks: 9_900,
                }),
            }],
            10,
            1_000_000,
            1_000_000,
        )
        .unwrap();
        let incremental = PortfolioMarketEventChunk::new(
            1,
            vec![
                PortfolioMarketEvent {
                    at: Timestamp::from_micros(2),
                    source_ordinal: 2,
                    payload: PortfolioMarketEventPayload::BookDelta {
                        instrument,
                        action: PortfolioBookAction::Update,
                        side: OrderSide::Buy,
                        price_ticks: 10_000,
                        quantity: 150,
                        channel: 1,
                        sequence: 2,
                        event_group: 1,
                        last_in_group: false,
                    },
                },
                PortfolioMarketEvent {
                    at: Timestamp::from_micros(2),
                    source_ordinal: 3,
                    payload: PortfolioMarketEventPayload::BookDelta {
                        instrument,
                        action: PortfolioBookAction::Add,
                        side: OrderSide::Sell,
                        price_ticks: 10_200,
                        quantity: 300,
                        channel: 1,
                        sequence: 3,
                        event_group: 1,
                        last_in_group: true,
                    },
                },
            ],
            10,
            1_000_000,
            1_000_000,
        )
        .unwrap();
        let mut engine = PortfolioReplayEngine::new(20).unwrap();
        engine.apply_chunk(&snapshot).unwrap();
        engine.apply_chunk(&incremental).unwrap();
        assert_eq!(
            engine.book(instrument).unwrap().top_ten().unwrap(),
            (vec![(10_000, 150)], vec![(10_100, 200), (10_200, 300)])
        );
        assert_eq!(
            engine
                .book_mut(instrument)
                .unwrap()
                .take_marketable(OrderSide::Buy, 250, None)
                .unwrap(),
            vec![(10_100, 200), (10_200, 50)]
        );
    }

    #[test]
    fn portfolio_t4_nautilus_event_order_and_fill_id_exact() {
        let instrument = InstrumentId::new(31);
        let at = execution_anchor_at(10, 0, 0);
        let event = execution_anchor_depth_event(at, 7, instrument, 100);
        let date = execution_anchor_trading_date();
        let next_date = TradingDate::from_days(date.days() + 1);
        let request = execution_anchor_request(
            ExecutionBenchmark::CanonicalDailyVwap,
            PortfolioCostDecl::new(0.0, 0.0, 0.0, 0.0).unwrap(),
            1_000.0,
            1.0,
        );

        let mut engine = PortfolioReplayEngine::new(20).unwrap();
        assert_eq!(
            engine.apply_event(&event).unwrap(),
            PortfolioReplayBoundary::DepthSnapshot { instrument }
        );
        let immutable_source = engine.book(instrument).unwrap().top_ten().unwrap();
        let mut displayed = engine
            .book(instrument)
            .unwrap()
            .participation_view(1.0)
            .unwrap();
        let mut orders = vec![execution_anchor_live_order(
            40,
            instrument,
            OrderSide::Buy,
            70,
            execution_anchor_at(9, 59, 59),
        )];
        let mut active = vec![0];
        let mut fills = Vec::new();
        let mut account = T4Account {
            cash_cny: 1_000.0,
            lots: Vec::new(),
        };

        // Phase one: the market event updates the book, then reaches the order
        // which was already live before this timestamp.
        match_book_orders(
            instrument,
            &mut displayed,
            &event,
            date,
            next_date,
            &request,
            10_000,
            &mut orders,
            &mut active,
            &mut fills,
            &mut account,
        )
        .unwrap();
        assert_eq!(fills.len(), 1);
        assert_eq!(fills[0].quantity(), 70);

        // Phase two: a command released at the same timestamp sees only the
        // execution-local residual. Reversing the phases would reverse 70/30.
        orders.push(execution_anchor_live_order(
            41,
            instrument,
            OrderSide::Buy,
            70,
            at,
        ));
        active.push(1);
        match_book_orders(
            instrument,
            &mut displayed,
            &event,
            date,
            next_date,
            &request,
            10_000,
            &mut orders,
            &mut active,
            &mut fills,
            &mut account,
        )
        .unwrap();
        assert_eq!(fills.len(), 2);
        assert_eq!(fills[1].quantity(), 30);
        assert_eq!(
            engine.book(instrument).unwrap().top_ten().unwrap(),
            immutable_source
        );

        let event_fingerprint = event
            .deterministic_fingerprint(
                request.max_artifact_bytes(),
                request.max_task_allocation_bytes(),
            )
            .unwrap();
        let expected_first = PortfolioFillRecord::new(
            orders[0].order_id.clone(),
            event_fingerprint.clone(),
            0,
            0,
            instrument,
            OrderSide::Buy,
            70,
            10_000,
            0.0,
            at,
        )
        .unwrap();
        let expected_second = PortfolioFillRecord::new(
            orders[1].order_id.clone(),
            event_fingerprint.clone(),
            0,
            1,
            instrument,
            OrderSide::Buy,
            30,
            10_000,
            0.0,
            at,
        )
        .unwrap();
        assert_eq!(fills[0].fill_id(), expected_first.fill_id());
        assert_eq!(fills[1].fill_id(), expected_second.fill_id());
        assert_ne!(fills[0].fill_id(), fills[1].fill_id());
        assert_eq!(
            expected_first.fill_id(),
            PortfolioFillRecord::new(
                orders[0].order_id.clone(),
                event_fingerprint,
                0,
                0,
                instrument,
                OrderSide::Buy,
                70,
                10_000,
                0.0,
                at,
            )
            .unwrap()
            .fill_id(),
            "identical immutable submission/event/level/fill coordinates reseal exactly",
        );
    }

    #[test]
    fn portfolio_t4_hft_replay_liquidity_assumption_exact() {
        let mut source = PortfolioLevelBook::new(20).unwrap();
        source
            .replace_depth10(&[(9_900, 500)], &[(10_000, 500)], 9_800)
            .unwrap();
        let source_owner = source.clone();
        let mut local = source.participation_view(0.2).unwrap();
        assert_eq!(
            local.take_marketable(OrderSide::Buy, 80, None).unwrap(),
            vec![(10_000, 80)]
        );
        assert_eq!(
            local.take_marketable(OrderSide::Buy, 80, None).unwrap(),
            vec![(10_000, 20)],
            "simulated children share one capped execution-local allowance",
        );
        assert!(
            local
                .take_marketable(OrderSide::Buy, 1, None)
                .unwrap()
                .is_empty()
        );
        assert_eq!(source, source_owner, "historical source depth is immutable");
        assert_eq!(
            source
                .participation_view(0.2)
                .unwrap()
                .take_marketable(OrderSide::Buy, 101, None)
                .unwrap(),
            vec![(10_000, 100)],
            "a new replay derives its allowance from the immutable source",
        );

        let model = OrderExecutionModel {
            benchmark: ExecutionBenchmark::CanonicalDailyVwap,
            sizing: SizingPolicy::FixedAtDecision,
        };
        let cost = PortfolioCostDecl::new(0.0, 0.0, 0.0, 0.0).unwrap();
        let mut passive_queue = execution_anchor_matching(0.2);
        passive_queue.queueing = QueueingDecl::ProRata;
        assert!(
            PortfolioT4Decl::historical_cn_v1(
                passive_queue,
                model,
                PortfolioSizingSourceDecl::PreviousSessionCloseV1,
                PortfolioMarkPolicy::LastTradeOrObservedAuctionThenPreviousCloseV1,
                cost,
                1_000.0,
            )
            .is_err(),
            "T4 cannot claim an external passive queue model",
        );
        let mut live_full_order_flow = execution_anchor_matching(0.2);
        live_full_order_flow.mode = MatchMode::Live;
        assert!(
            PortfolioT4Decl::historical_cn_v1(
                live_full_order_flow,
                model,
                PortfolioSizingSourceDecl::PreviousSessionCloseV1,
                PortfolioMarkPolicy::LastTradeOrObservedAuctionThenPreviousCloseV1,
                cost,
                1_000.0,
            )
            .is_err(),
            "historical T4 cannot be relabeled as complete live order flow",
        );
    }

    #[test]
    fn portfolio_t4_vwap_twap_release_schedule_exact() {
        let instrument = InstrumentId::new(32);
        let date = execution_anchor_trading_date();
        let sessions = execution_anchor_matching(1.0).sessions.continuous;
        let start = BenchmarkTimeOfDay(9.5 / 24.0);
        let end = BenchmarkTimeOfDay(15.0 / 24.0);
        let vwap = ExecutionBenchmark::Vwap { start, end };
        let twap = ExecutionBenchmark::Twap { start, end };
        let trade = |at: Timestamp, ordinal: u64, quantity: u64| PortfolioMarketEvent {
            at,
            source_ordinal: ordinal,
            payload: PortfolioMarketEventPayload::Trade(PortfolioTradeEvent {
                instrument,
                price_ticks: 10_000,
                quantity,
                direction: alfars_data::DirectionCaliber(0),
            }),
        };
        let trades = [
            trade(execution_anchor_at(10, 0, 0), 1, 1),
            trade(execution_anchor_at(11, 0, 0), 2, 3),
            trade(execution_anchor_at(14, 0, 0), 3, 6),
        ];
        let mut totals = BTreeMap::new();
        totals.insert((date, instrument), 10);
        let mut observed = BTreeMap::new();
        let mut vwap_ratios = Vec::new();
        for event in &trades {
            let PortfolioMarketEventPayload::Trade(tick) = &event.payload else {
                unreachable!()
            };
            *observed.entry((date, instrument)).or_insert(0) += u128::from(tick.quantity);
            vwap_ratios.push(
                benchmark_release_ratio(
                    vwap, event, date, instrument, &observed, &totals, &sessions,
                )
                .unwrap(),
            );
        }
        assert_eq!(
            vwap_ratios,
            [
                BenchmarkReleaseRatio::bounded(1, 10).unwrap(),
                BenchmarkReleaseRatio::bounded(4, 10).unwrap(),
                BenchmarkReleaseRatio::bounded(10, 10).unwrap(),
            ]
        );
        assert_eq!(
            benchmark_release_ratio(
                ExecutionBenchmark::CanonicalDailyVwap,
                &trades[1],
                date,
                instrument,
                &BTreeMap::from([((date, instrument), 4)]),
                &totals,
                &sessions,
            )
            .unwrap(),
            BenchmarkReleaseRatio::bounded(4, 10).unwrap(),
        );
        assert_eq!(
            benchmark_release_ratio(
                vwap,
                &trades[0],
                date,
                instrument,
                &BTreeMap::new(),
                &BTreeMap::new(),
                &sessions,
            )
            .unwrap(),
            BenchmarkReleaseRatio::ZERO,
            "zero-volume schedules release no child before terminal residual handling",
        );

        let auction = PortfolioMarketEvent {
            at: execution_anchor_at(9, 30, 0),
            source_ordinal: 0,
            payload: PortfolioMarketEventPayload::ObservedAuction {
                instrument,
                phase: AuctionPhase::OpenAuction,
                price_ticks: 9_900,
                matched_quantity: 700,
                amount_cny_bits: 693.0_f64.to_bits(),
            },
        };
        assert_eq!(
            benchmark_volume_observation(ExecutionBenchmark::CanonicalDailyVwap, &auction).unwrap(),
            Some((instrument, 700)),
            "canonical daily VWAP includes admitted real auction constituents",
        );
        assert_eq!(
            benchmark_volume_observation(
                ExecutionBenchmark::Vwap {
                    start: BenchmarkTimeOfDay(10.0 / 24.0),
                    end,
                },
                &auction,
            )
            .unwrap(),
            None,
            "caller-window VWAP excludes real observations before its endpoint",
        );
        let trade_boundary = PortfolioReplayBoundary::Trade { instrument };
        assert!(
            !is_continuous_book_boundary(
                trade_boundary,
                PortfolioBookReconstructionDecl::DepthSnapshot10,
            ),
            "snapshot trades advance the schedule but cannot rematch stale displayed depth",
        );
        assert!(
            is_continuous_book_boundary(
                trade_boundary,
                PortfolioBookReconstructionDecl::IncrementalL2,
            ),
            "incremental reconstruction retains its declared trade-triggered matching boundary",
        );
        assert!(auction_boundary_accepts(
            ExecutionBenchmark::CanonicalDailyVwap,
            AuctionPhase::CloseAuction,
        ));
        assert!(auction_boundary_accepts(
            ExecutionBenchmark::Twap { start, end },
            AuctionPhase::OpenAuction,
        ));
        assert!(!auction_boundary_accepts(
            ExecutionBenchmark::Open,
            AuctionPhase::CloseAuction,
        ));

        let plan = T4ParentPlan {
            parent_ordinal: 0,
            next_child_ordinal: 0,
            target_date: date,
            date_binding_fingerprint: execution_anchor_hash(50),
            instrument,
            side: OrderSide::Buy,
            total_quantity: 1_000,
            scheduled_quantity: 0,
            minimum_quantity: 100,
            quantity_increment: 100,
            maximum_marketable_quantity: 1_000,
            maximum_auction_quantity: 1_000,
            odd_lot_full_exit: false,
        };
        let cumulative = vwap_ratios
            .iter()
            .map(|ratio| cumulative_scheduled_quantity(&plan, *ratio).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(cumulative, vec![100, 400, 1_000]);
        assert_eq!(
            [
                cumulative[0],
                cumulative[1] - cumulative[0],
                cumulative[2] - cumulative[1]
            ],
            [100, 300, 600],
        );
        assert_eq!(
            cumulative_scheduled_quantity(&plan, BenchmarkReleaseRatio::bounded(1, 1).unwrap(),)
                .unwrap()
                - cumulative[1],
            600,
            "the final release is the exact parent residual",
        );

        let precision_plan = T4ParentPlan {
            total_quantity: 9_007_199_254_740_993,
            quantity_increment: 1,
            ..plan
        };
        assert_eq!(
            cumulative_scheduled_quantity(
                &precision_plan,
                BenchmarkReleaseRatio::bounded(1, 3).unwrap(),
            )
            .unwrap(),
            3_002_399_751_580_331,
            "release arithmetic remains exact beyond f64 integer precision",
        );

        let twap_at = |hour, minute| {
            let event = trade(execution_anchor_at(hour, minute, 0), 10, 1);
            benchmark_release_ratio(
                twap,
                &event,
                date,
                instrument,
                &BTreeMap::new(),
                &BTreeMap::new(),
                &sessions,
            )
            .unwrap()
        };
        assert_eq!(
            twap_at(11, 30),
            BenchmarkReleaseRatio::bounded(7_200_000, 14_400_000).unwrap()
        );
        assert_eq!(
            twap_at(12, 15),
            BenchmarkReleaseRatio::bounded(7_200_000, 14_400_000).unwrap(),
            "the lunch break accrues no TWAP time",
        );
        assert_eq!(
            twap_at(13, 0),
            BenchmarkReleaseRatio::bounded(7_200_000, 14_400_000).unwrap()
        );
        assert_eq!(
            twap_at(14, 0),
            BenchmarkReleaseRatio::bounded(10_800_000, 14_400_000).unwrap()
        );
        assert_eq!(
            twap_at(15, 0),
            BenchmarkReleaseRatio::bounded(1, 1).unwrap()
        );
    }

    #[test]
    fn portfolio_t4_fill_only_account_t1_cost_exact() {
        let (_, official_rules) = crate::legacy::account_matrix::synthetic_account_test_owners(3);
        let official = official_rules.rule_at(0, 0).unwrap();
        assert_eq!(
            official.security_resale_availability,
            SecurityResaleAvailability::NextTradingSession,
        );
        assert_eq!(
            official.sale_proceeds_buying_power,
            SaleProceedsBuyingPower::SameSession,
        );
        assert_eq!(official.minimum_order_quantity, 100);
        assert_eq!(official.order_quantity_increment, 100);
        assert!(official.source_url.starts_with("https://"));
        assert_eq!(official.source_sha256.len(), 64);

        let instrument = official_rules.instruments[0];
        let day_one = official_rules.dates[0];
        let day_two = official_rules.dates[1];
        let day_three = official_rules.dates[2];
        let at = |date: TradingDate, minute: u64| {
            Timestamp::from_micros(
                date.days() * 86_400_000_000 + 2 * 3_600_000_000 + minute * 60_000_000,
            )
        };
        let depth = |date, minute, ordinal, bid, ask, quantity| PortfolioMarketEvent {
            at: at(date, minute),
            source_ordinal: ordinal,
            payload: PortfolioMarketEventPayload::DepthSnapshot(PortfolioDepth10 {
                instrument,
                bids: vec![(bid, quantity)],
                asks: vec![(ask, quantity)],
                previous_close_ticks: 9_800,
            }),
        };
        let cost = PortfolioCostDecl::new(0.01, 5.0, 2.0, 0.001).unwrap();
        let request =
            execution_anchor_request(ExecutionBenchmark::CanonicalDailyVwap, cost, 610.0, 1.0);
        let mut account = T4Account {
            cash_cny: 610.0,
            lots: Vec::new(),
        };
        let mut orders = vec![execution_anchor_live_order(
            60,
            instrument,
            OrderSide::Buy,
            600,
            at(day_one, 0),
        )];
        orders[0].deadline_at = at(day_three, 0);
        let mut active = vec![0];
        let mut fills = Vec::new();

        for (minute, ordinal, quantity) in [(0, 1, 100), (1, 2, 500)] {
            let event = depth(day_one, minute, ordinal, 9_900, 10_000, quantity);
            let mut book = PortfolioLevelBook::new(20).unwrap();
            book.replace_depth10(&[(9_900, quantity)], &[(10_000, quantity)], 9_800)
                .unwrap();
            match_book_orders(
                instrument,
                &mut book,
                &event,
                day_one,
                day_two,
                &request,
                10_000,
                &mut orders,
                &mut active,
                &mut fills,
                &mut account,
            )
            .unwrap();
        }
        assert_eq!(fills.len(), 2);
        assert!((fills[0].fee_cny() - 7.0).abs() < 1e-12);
        assert!((fills[1].fee_cny() - 1.0).abs() < 1e-12);
        assert!((account.cash_cny - 2.0).abs() < 1e-12);
        assert_eq!(
            aggregate_positions(&account.lots).unwrap(),
            vec![(instrument, 600)]
        );
        assert!(
            aggregate_available_positions(&account.lots, day_one)
                .unwrap()
                .is_empty()
        );

        orders.push(execution_anchor_live_order(
            61,
            instrument,
            OrderSide::Sell,
            600,
            at(day_one, 2),
        ));
        orders[1].deadline_at = at(day_three, 0);
        active.push(1);
        let blocked_event = depth(day_one, 2, 3, 10_000, 10_100, 600);
        let mut blocked_book = PortfolioLevelBook::new(20).unwrap();
        blocked_book
            .replace_depth10(&[(10_000, 600)], &[(10_100, 600)], 9_800)
            .unwrap();
        match_book_orders(
            instrument,
            &mut blocked_book,
            &blocked_event,
            day_one,
            day_two,
            &request,
            10_000,
            &mut orders,
            &mut active,
            &mut fills,
            &mut account,
        )
        .unwrap();
        assert_eq!(fills.len(), 2, "a T+0 sale cannot create a fill");
        assert_eq!(orders[1].fee.charged_cny, 0.0, "zero fill means zero fee");
        assert!((account.cash_cny - 2.0).abs() < 1e-12);
        assert_eq!(blocked_book.top_ten().unwrap().0, vec![(10_000, 600)]);

        orders.push(execution_anchor_live_order(
            62,
            instrument,
            OrderSide::Sell,
            600,
            at(day_two, 0),
        ));
        orders[2].deadline_at = at(day_three, 0);
        active.push(2);
        let sell_event = depth(day_two, 0, 4, 11_000, 11_100, 600);
        let mut sell_book = PortfolioLevelBook::new(20).unwrap();
        sell_book
            .replace_depth10(&[(11_000, 600)], &[(11_100, 600)], 10_000)
            .unwrap();
        match_book_orders(
            instrument,
            &mut sell_book,
            &sell_event,
            day_two,
            day_three,
            &request,
            10_000,
            &mut orders,
            &mut active,
            &mut fills,
            &mut account,
        )
        .unwrap();
        assert_eq!(fills.len(), 3);
        assert!((fills[2].fee_cny() - 9.26).abs() < 1e-10);
        assert!((account.cash_cny - 652.74).abs() < 1e-10);
        assert!(aggregate_positions(&account.lots).unwrap().is_empty());

        // Same-session sale proceeds are immediately buying power. The 2 CNY
        // pre-sale balance could not have paid this 608 CNY fill and charge.
        orders.push(execution_anchor_live_order(
            63,
            instrument,
            OrderSide::Buy,
            600,
            at(day_two, 1),
        ));
        orders[3].deadline_at = at(day_three, 0);
        active.push(3);
        let rebuy_event = depth(day_two, 1, 5, 9_900, 10_000, 600);
        let mut rebuy_book = PortfolioLevelBook::new(20).unwrap();
        rebuy_book
            .replace_depth10(&[(9_900, 600)], &[(10_000, 600)], 9_800)
            .unwrap();
        match_book_orders(
            instrument,
            &mut rebuy_book,
            &rebuy_event,
            day_two,
            day_three,
            &request,
            10_000,
            &mut orders,
            &mut active,
            &mut fills,
            &mut account,
        )
        .unwrap();
        assert_eq!(fills.len(), 4);
        assert!((fills[3].fee_cny() - 8.0).abs() < 1e-12);
        assert!((account.cash_cny - 44.74).abs() < 1e-10);
        assert!(
            aggregate_available_positions(&account.lots, day_two)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            aggregate_available_positions(&account.lots, day_three).unwrap(),
            vec![(instrument, 600)],
        );

        let split_plan = T4ParentPlan {
            parent_ordinal: 0,
            next_child_ordinal: 0,
            target_date: day_one,
            date_binding_fingerprint: execution_anchor_hash(70),
            instrument,
            side: OrderSide::Buy,
            total_quantity: 2_500,
            scheduled_quantity: 0,
            minimum_quantity: u64::from(official.minimum_order_quantity),
            quantity_increment: u64::from(official.order_quantity_increment),
            maximum_marketable_quantity: 1_000,
            maximum_auction_quantity: 1_000,
            odd_lot_full_exit: false,
        };
        let mut remaining = split_plan.total_quantity;
        let mut children = Vec::new();
        while remaining > 0 {
            let (child, rejection) = next_child_quantity(&split_plan, remaining, 1_000);
            assert_eq!(rejection, None);
            children.push(child);
            remaining -= child;
        }
        assert_eq!(children, vec![1_000, 1_000, 500]);
        assert_eq!(
            next_child_quantity(&split_plan, 50, 1_000),
            (50, Some(PortfolioRejectReason::BelowMinimumOrder)),
        );
        let odd_exit = T4ParentPlan {
            odd_lot_full_exit: true,
            side: OrderSide::Sell,
            ..split_plan
        };
        assert_eq!(next_child_quantity(&odd_exit, 50, 1_000), (50, None));
    }

    #[test]
    fn portfolio_t4_t3_high_liquidity_small_order_decomposition() {
        const PRICE_SCALE: i64 = 10_000;
        const INITIAL_CASH: f64 = 2_000.0;
        const COMMISSION_RATE: f64 = 0.01;
        const FIXED_FEE: f64 = 1.0;
        const SOURCE_SHA256: &str =
            "dc890773571c48e040a6bce5f4e13eb734729dd6d366e83e3fb652179b676e6a";
        // Hermetic offline synthetic 1-day × 1-asset B21 + T4 decomposition fixture:
        // previous_close = 11.45 CNY (sizing), B21 VWAP = 11.50 CNY, T4 observed open auction = 11.48 CNY
        // so both price_residual and per-order cost_residual are nonzero and sum exactly to cash drift.
        let (mut base_market, mut base_rules) =
            crate::legacy::account_matrix::synthetic_account_test_owners(0);
        let trading_date = base_market.dates[0];
        let day = Date::try_from(trading_date).unwrap();
        let window = DateRange::new(day, day).unwrap();
        let cutoff = Timestamp::from_micros(base_market.research_cutoff_micros);
        let instrument = base_market.instruments[0];

        base_market.dates.truncate(1);
        base_market.instruments.truncate(1);
        base_market.panel_versions[0].dates.truncate(1);
        base_market.panel_versions[0].instruments.truncate(1);
        base_market.panel_versions[0].inputs.truncate(1);
        base_market.predecessor_close = vec![Some(11.45)];
        base_market.predecessor_adjustment_factor = vec![Some(1.0)];
        base_market.previous_close = vec![Some(11.45)];
        base_market.close = vec![Some(11.52)];
        base_market.vwap = vec![Some(11.50)];
        base_market.raw_volume_shares = vec![Some(10_000_000.0)];
        base_market.raw_amount_cny = vec![Some(11.50 * 10_000_000.0)];
        base_market.adjustment_factor = vec![Some(1.0)];
        base_market.tradable_state = vec![crate::TradableState::Normal];
        base_market.state_fingerprint = base_market.computed_state_fingerprint().unwrap();
        base_market.deterministic_fingerprint.clear();
        base_market.deterministic_fingerprint = base_market.computed_fingerprint().unwrap();
        base_market.validate_owner().unwrap();
        let market = base_market;

        base_rules.dates.truncate(1);
        base_rules.instruments.truncate(1);
        base_rules.cell_rule_indices = vec![0];
        base_rules.deterministic_fingerprint.clear();
        base_rules.deterministic_fingerprint = base_rules.computed_fingerprint().unwrap();
        base_rules.validate_owner().unwrap();
        let rules = base_rules;
        assert_eq!(market.dates, vec![trading_date]);
        assert_eq!(market.instruments, vec![instrument]);

        let opt_run_id = OptRunId::parse(&execution_anchor_hash(80)).unwrap();
        let b21_request = AccountBacktestRequest {
            ordered_opt_runs: vec![opt_run_id.clone()],
            window,
            research_cutoff: cutoff,
            data: AccountDataAuthorityDecl {
                market_dataset: "stock_1d".into(),
                rule_catalog: "cn_cash_equity_v1".into(),
            },
            initial_cash: INITIAL_CASH,
            execution: AccountExecutionDecl {
                benchmark: AccountBarBenchmark::CanonicalDailyVwap,
                cost: AccountCostDecl {
                    commission_rate: COMMISSION_RATE,
                    minimum_commission: 0.0,
                    fixed_fee_per_execution_event: FIXED_FEE,
                    sell_stamp_rate: 0.001,
                    impact: AccountImpactDecl::FlatBps { adverse_bps: 0.0 },
                },
                minimum_rebalance_notional: 0.0,
                maximum_participation: 1.0,
            },
            max_dates: 1,
            max_assets: 1,
            max_cells: 1,
            max_fills: 1,
            max_artifact_bytes: 16 * 1024 * 1024,
            max_task_allocation_bytes: 64 * 1024 * 1024,
        };
        let b21_book = AccountMatrixBook {
            opt_run_id: opt_run_id.clone(),
            book_fingerprint: execution_anchor_hash(81),
            weight_artifact_id: execution_anchor_hash(82),
            research_scope_id: execution_anchor_hash(83),
            calendar_fingerprint: market.calendar_fingerprint.clone(),
            return_dataset_name: market.market_dataset.clone(),
            research_cutoff_micros: market.research_cutoff_micros,
            source_name: market.source_name.clone(),
            source_configuration_fingerprint: market.source_configuration_fingerprint.clone(),
            opt_replay_phase_bytes: 4_096,
            date: trading_date,
            instruments: vec![instrument],
            weights: vec![1.0],
        };
        let b21_plan = plan_account_matrix(
            &b21_request,
            &market,
            &rules,
            std::slice::from_ref(&b21_book),
        )
        .unwrap();
        let b21 = run_account_matrix(
            &b21_request,
            &market,
            &rules,
            std::slice::from_ref(&b21_book),
            b21_plan,
        )
        .unwrap();
        b21.validate_owner().unwrap();
        assert_eq!(AccountBacktestRecord::codec(), "alfars-account-backtest-v1");
        assert_eq!(b21.fills().len(), 1);
        assert_eq!(b21.daily().len(), 1);
        assert!(b21.residuals().is_empty());

        // This projection excludes only B21's Git-derived producer identity;
        // it pins the immutable input identities and every financial byte.
        let b21_financial_bytes = serde_json::to_vec(&(
            AccountBacktestRecord::codec(),
            b21.request_fingerprint(),
            b21.market_fingerprint(),
            b21.rule_fingerprint(),
            b21.fills(),
            b21.daily(),
            b21.residuals(),
            b21.report(),
        ))
        .unwrap();
        struct TestDigestTag;
        let mut sink = Sha256Sink::new();
        sink.write_all(&b21_financial_bytes).unwrap();
        let b21_financial_sha256 =
            Sha256Hex::<TestDigestTag>::from_bytes(sink.finish().1).into_inner();
        assert_eq!(b21_financial_sha256.len(), 64);

        let event = PortfolioMarketEvent {
            at: Timestamp::from_micros(trading_date.days() * 86_400_000_000 + 5_100_000_000),
            source_ordinal: 1,
            payload: PortfolioMarketEventPayload::ObservedAuction {
                instrument,
                phase: AuctionPhase::OpenAuction,
                price_ticks: 114_800,
                matched_quantity: 399_100,
                amount_cny_bits: 4_581_668.0_f64.to_bits(),
            },
        };
        let (auction_price_ticks, matched_quantity) = match event.payload {
            PortfolioMarketEventPayload::ObservedAuction {
                instrument: observed_instrument,
                phase: AuctionPhase::OpenAuction,
                price_ticks,
                matched_quantity,
                ..
            } if observed_instrument == instrument => (price_ticks, matched_quantity),
            other => panic!("synthetic slice returned a non-opening-auction event: {other:?}"),
        };
        assert_eq!((auction_price_ticks, matched_quantity), (114_800, 399_100));

        let matching = MatchingDecl {
            mode: MatchMode::TickLob,
            participation: ParticipationDecl::Clamp { max_ratio: 1.0 },
            limit_move: LimitMoveDecl::Enabled,
            auction_inclusion: AuctionDecl::Include {
                phases: vec![AuctionPhase::OpenAuction],
            },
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
                        SessionTimeOfDay::from_hms(9, 30, 0),
                        SessionTimeOfDay::from_hms(11, 30, 0),
                    ),
                    (
                        SessionTimeOfDay::from_hms(13, 0, 0),
                        SessionTimeOfDay::from_hms(15, 0, 0),
                    ),
                ],
            },
        };
        let reconstruction = PortfolioReconstructionSegmentDecl::new(
            window,
            PortfolioBookReconstructionDecl::DepthSnapshot10,
        )
        .unwrap();
        let t4_request = PortfolioRunRequest::new(
            vec![PortfolioSleeveInput::new("b21-seam".into(), vec![opt_run_id.clone()]).unwrap()],
            PortfolioAllocationDecl::Equal,
            window,
            cutoff,
            PortfolioMarketDataDecl::new(
                market.market_dataset.clone(),
                "cn-tick".into(),
                "cn_cash_equity_v1".into(),
                vec![reconstruction],
            )
            .unwrap(),
            PortfolioT4Decl::historical_cn_v1(
                matching,
                OrderExecutionModel {
                    benchmark: ExecutionBenchmark::Open,
                    sizing: SizingPolicy::FixedAtDecision,
                },
                PortfolioSizingSourceDecl::PreviousSessionCloseV1,
                PortfolioMarkPolicy::LastTradeOrObservedAuctionThenPreviousCloseV1,
                PortfolioCostDecl::new(COMMISSION_RATE, 0.0, FIXED_FEE, 0.001).unwrap(),
                INITIAL_CASH,
            )
            .unwrap(),
            PortfolioRunLimits {
                max_sleeves: 1,
                max_input_books: 1,
                max_rebalance_dates: 1,
                max_assets: 1,
                max_target_cells: 1,
                max_reconstruction_segments: 1,
                max_market_events: 1,
                max_event_chunks: 1,
                max_events_per_chunk: 1,
                max_book_levels: 20,
                max_reconciliation_snapshots: 1,
                max_mark_sessions: 1,
                max_mark_cells: 1,
                max_release_schedule_cells: 1,
                max_orders: 1,
                max_fills: 1,
                max_dependency_edges: 16,
                max_artifact_bytes: 16 * 1024 * 1024,
                max_task_allocation_bytes: 64 * 1024 * 1024,
            },
        )
        .unwrap();
        let t4_binding = PortfolioBookBinding::from_committed(PortfolioBookBindingInit {
            sleeve_ordinal: 0,
            sleeve_name: "b21-seam".into(),
            sleeve_book_ordinal: 0,
            opt_run_id,
            rebalance_at: event.at,
            book_id: b21_book.book_fingerprint.clone(),
            weight_artifact_id: b21_book.weight_artifact_id.clone(),
            strat_run_id: execution_anchor_hash(84),
            opt_source_commitment: execution_anchor_hash(85),
            research_cutoff_micros: market.research_cutoff_micros,
            research_scope_id: b21_book.research_scope_id.clone(),
            market: "CN".into(),
            calendar_fingerprint: market.calendar_fingerprint.clone(),
            return_dataset_name: market.market_dataset.clone(),
            source_name: market.source_name.clone(),
            source_configuration_fingerprint: market.source_configuration_fingerprint.clone(),
        });
        let target = build_portfolio_target(
            &t4_request,
            &[vec![ResolvedPortfolioBook::new(
                t4_binding,
                vec![instrument],
                vec![1.0],
            )]],
        )
        .unwrap();
        let request_fingerprint = t4_request.deterministic_fingerprint().unwrap();
        let chunk = PortfolioMarketEventChunk::new(
            0,
            vec![event.clone()],
            t4_request.max_events_per_chunk(),
            t4_request.max_artifact_bytes(),
            t4_request.max_task_allocation_bytes(),
        )
        .unwrap();
        let resolved_segment = PortfolioResolvedReconstructionSegment::new(
            &t4_request.data().reconstruction_segments()[0],
            "registered-real-cn-tick".into(),
            "SZSE".into(),
            "CN-cash-equity".into(),
            trading_date,
            Some(trading_date),
            PortfolioIncrementalOrderingKind::SnapshotAtomic,
            SOURCE_SHA256.into(),
            None,
        )
        .unwrap();
        let source_products = vec![(
            "20251231/000001.SZ/snapshots.parquet".into(),
            SOURCE_SHA256.into(),
        )];
        let replay = PortfolioMarketReplaySnapshot::from_chunk_refs(
            request_fingerprint.clone(),
            "registered-real-cn-tick".into(),
            "cn-tick".into(),
            SOURCE_SHA256.into(),
            source_products.clone(),
            DataVersion::new(DatasetHandle::new(1), SOURCE_SHA256, cutoff),
            market.calendar_fingerprint.clone(),
            cutoff.micros(),
            window,
            vec![instrument],
            vec![resolved_segment],
            PRICE_SCALE,
            1,
            vec![chunk.as_ref()],
            t4_request.max_artifact_bytes(),
            t4_request.max_task_allocation_bytes(),
        )
        .unwrap();
        let previous_close = market.previous_close[0].unwrap();
        let sizing_price_ticks = (previous_close * PRICE_SCALE as f64).round() as i64;
        assert!(
            (sizing_price_ticks as f64 / PRICE_SCALE as f64 - previous_close).abs() < 1e-12,
            "the shared real sizing price must be exactly representable at T4's declared scale",
        );
        let event_fingerprint = event
            .deterministic_fingerprint(
                t4_request.max_artifact_bytes(),
                t4_request.max_task_allocation_bytes(),
            )
            .unwrap();
        let price = PortfolioPriceSnapshot::new(
            request_fingerprint.clone(),
            &target,
            &replay,
            vec![trading_date],
            PortfolioSizingSourceDecl::PreviousSessionCloseV1,
            vec![Some(sizing_price_ticks)],
            vec![Some(sizing_price_ticks)],
            vec![Some(market.fingerprint().to_string())],
            vec![Some(auction_price_ticks)],
            vec![Some(event_fingerprint)],
            PortfolioMarkPolicy::LastTradeOrObservedAuctionThenPreviousCloseV1,
            source_products,
            market.source_name.clone(),
            market.market_dataset.clone(),
            market.source_configuration_fingerprint.clone(),
            market.source_product_fingerprints.clone(),
            market.calendar_fingerprint.clone(),
            market.research_cutoff_micros,
            market.portfolio_market_boundary_cells().unwrap(),
            t4_request.max_artifact_bytes(),
            t4_request.max_task_allocation_bytes(),
        )
        .unwrap();
        let maxima = vec![(1_000_000, 1_000_000); rules.rules.len()];
        let t4_rules = PortfolioRuleSnapshot::from_account_bounded(
            request_fingerprint,
            &rules,
            &maxima,
            t4_request.max_artifact_bytes(),
            t4_request.max_task_allocation_bytes(),
        )
        .unwrap();
        let mut plans = Vec::new();
        let mut target_positions = Vec::new();
        let mut t4_account = T4Account {
            cash_cny: INITIAL_CASH,
            lots: Vec::new(),
        };
        activate_target(
            0,
            &t4_request,
            &target,
            &price,
            &t4_rules,
            PRICE_SCALE,
            &t4_account,
            &mut plans,
            &mut target_positions,
        )
        .unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(target_positions.len(), 1);
        let b21_fill = &b21.fills()[0];
        assert_eq!(b21_fill.requested_quantity, b21_fill.filled_quantity);
        assert_eq!(
            target_positions[0].plan_quantity(),
            b21_fill.requested_quantity
        );
        assert_eq!(plans[0].total_quantity as f64, b21_fill.requested_quantity);
        let (child_quantity, rejection) = next_child_quantity(
            &plans[0],
            plans[0].total_quantity,
            plans[0].maximum_auction_quantity,
        );
        assert_eq!(rejection, None);
        assert_eq!(child_quantity as f64, b21_fill.requested_quantity);

        let mut allowance =
            observed_auction_allowance(matched_quantity, 1.0, plans[0].quantity_increment).unwrap();
        assert!(
            allowance >= child_quantity.saturating_mul(1_000),
            "the content-pinned real auction is decisively high-liquidity for the small order",
        );
        let original_allowance = allowance;
        let mut orders = vec![T4LiveOrder {
            order_id: PortfolioOrderId::from_digest(execution_anchor_hash(86)),
            parent_ordinal: plans[0].parent_ordinal,
            child_ordinal: 0,
            date_binding_fingerprint: plans[0].date_binding_fingerprint.clone(),
            instrument,
            side: OrderSide::Buy,
            requested_quantity: child_quantity,
            released_quantity: child_quantity,
            filled_quantity: 0,
            submitted_at: event.at,
            deadline_at: event.at,
            fee: PortfolioFeeAccumulator::default(),
            terminal: None,
        }];
        let mut active_orders = vec![0];
        let mut t4_fills = Vec::new();
        match_auction_orders(
            instrument,
            auction_price_ticks,
            &mut allowance,
            &event,
            trading_date,
            TradingDate::from_days(trading_date.days() + 1),
            &t4_request,
            PRICE_SCALE,
            &mut orders,
            &mut active_orders,
            &mut t4_fills,
            &mut t4_account,
        )
        .unwrap();
        assert_eq!(t4_fills.len(), 1);
        assert_eq!(t4_fills[0].quantity(), child_quantity);
        assert_eq!(allowance, original_allowance - child_quantity);
        assert!(active_orders.is_empty(), "the small T4 order fills in full");

        let quantity = child_quantity as f64;
        let t4_fill_price = auction_price_ticks as f64 / PRICE_SCALE as f64;
        let t3_cash_cost = b21_fill.commission + b21_fill.stamp_tax + b21_fill.fixed_fee;
        assert_eq!(b21_fill.impact_cost, 0.0);
        let price_residual = (t4_fill_price - b21_fill.fill_price) * quantity;
        let cost_residual = t4_fills[0].fee_cny() - t3_cash_cost;
        let observed_cash_residual = b21.daily()[0].cash - t4_account.cash_cny;
        assert!(
            (observed_cash_residual - (price_residual + cost_residual)).abs() < 1e-10,
            "T4-T3 cash drift must decompose fully into observed price and per-order cost",
        );
        assert!(price_residual.abs() > 1e-12);
        assert!(cost_residual.abs() > 1e-12);
        assert_eq!(orders[0].filled_quantity, child_quantity);
        assert_eq!(orders[0].remaining().unwrap(), 0);
    }
}
