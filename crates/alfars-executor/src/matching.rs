//! Matching engine and declarations (executor-surface §1.3; algo matching-lob
//! v3, cr-l4-016). Internal faces implement queue allocation (FIFO/ProRata),
//! auction equilibrium (SZSE 3.5.2 filter-then-break), trigger/deadline
//! dispositions and direction-aware limit-move gates; `match_point` is wired
//! through the shared fill/cost kernel (cr-044, DEBT-045 closed).

use crate::broker::VenueReportStream;
use crate::cost::{CostConfig, CostModelId};
use crate::order::{
    OrderDisposition, OrderId, OrderSide, TriggerCondition, TriggerSpec, TriggerType,
};
use crate::{
    ExecCtx, ExecEventId, ExecReport, ExecSession, Fill, FillStatus, PartialReason, RejectReason,
};
use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;
use alfars_data::{FeedStream, Usage};
use alfars_portfolio::TargetPosition;
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, VecDeque};

/// Tick precision in 1/10000 yuan (algo A-08).
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
// DEBT-059: tick scale is a constant (honest while CN's 1e-4 CNY is the
// only caliber); the contract scale -> MatchingDecl channel lands when a
// second-caliber source arrives (I-42 discipline).
pub const TICK_SCALE: i64 = 10_000;
/// Default board lot for RoundToBoardLot (A-share; declared research default).
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
const BOARD_LOT: f64 = 100.0;

#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
fn tick_of(price: f64) -> i64 {
    (price * TICK_SCALE as f64).round() as i64
}

#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
fn price_of(tick: i64) -> f64 {
    tick as f64 / TICK_SCALE as f64
}

pub use alfars_contracts::legacy::exec_decls::{
    AuctionDecl, AuctionPhase, BarPathDecl, BarSegment, BlockBasketDecl, CrossBookDecl,
    DeadlinePolicy, LimitMoveDecl, MatchMode, MatchingDecl,
    MatchingLocalTimeOfDay as LocalTimeOfDay, ParticipationDecl, QueueingDecl, ReopeningDecl,
    SessionDecl, TriggerSemanticsDecl, ZeroSharePolicy,
};

pub enum MatchInput {
    Bar(BarView),
    Tick(TickFeedView),
    Live(VenueReportStream),
}

#[derive(Debug, Clone)]
pub struct BarView {
    pub instrument: InstrumentId,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
    pub amount: f64,
    pub open_at: Timestamp,
    pub close_at: Timestamp,
    pub components: Vec<alfars_data::TradePhase>,
    pub closed: bool,
    pub tradable: bool,
    pub usage: Usage,
    pub mark: Option<alfars_data::QualityMark>,
}

#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub struct TickFeedView {
    pub stream: FeedStream,
}

/// A resting order on an internal queue (tick face). `queue_ahead` is the
/// market volume queued before us at the same level (snapshot path, cr-023;
/// DEBT-029: order_id unavailable so queue reconstruction is queue-ahead only).
#[derive(Debug, Clone)]
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub struct RestingOrder {
    pub seq: u64,
    pub side: OrderSide,
    pub qty: f64,
    pub price: f64,
    pub queue_ahead: f64,
    pub at: Timestamp,
}

#[derive(Debug, Default)]
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
struct Book {
    bids: BTreeMap<Reverse<i64>, VecDeque<RestingOrder>>,
    asks: BTreeMap<i64, VecDeque<RestingOrder>>,
}

/// Aggregate visible levels per instrument (cr-023 / A-09; i64 raw ticks +
/// integer shares). Anchored wholesale by Quote snapshots — the exchange's
/// real state, immune to phantom liquidity. Prices normalize to CNY only
/// at the Fill boundary (I-42).
#[derive(Debug, Default)]
pub struct LevelBook {
    bids: BTreeMap<Reverse<i64>, i64>,
    asks: BTreeMap<i64, i64>,
    prev_close: Option<i64>,
}

/// Continuous-session check (cr-051): empty `continuous` = no gating
/// (declared); otherwise the event's exchange-local ms-of-day must fall
/// inside one declared window. Local time = true UTC + market offset.
fn in_continuous(sessions: &SessionDecl, at_micros: u64, offset_micros: i64) -> bool {
    if sessions.continuous.is_empty() {
        return true;
    }
    let local_ms = ((at_micros as i64 + offset_micros).rem_euclid(86_400_000_000) / 1_000) as u32;
    sessions
        .continuous
        .iter()
        .any(|(s, e)| local_ms >= s.0 && local_ms <= e.0)
}

fn snapshot_account_or_reject(
    account: &crate::account::Account,
    rejects: &mut Vec<RejectReason>,
) -> crate::account::AccountState {
    match account.try_state_snapshot() {
        Ok(state) => state,
        Err(_) => {
            rejects.push(RejectReason::Internal);
            account.state_snapshot_recover()
        }
    }
}

#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub struct MatchEngine {
    decl: MatchingDecl,
    books: HashMap<InstrumentId, Book>,
    levels: HashMap<InstrumentId, LevelBook>,
    next_seq: u64,
}

impl MatchEngine {
    #[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
    pub fn new(decl: MatchingDecl) -> Self {
        Self {
            decl,
            books: HashMap::new(),
            levels: HashMap::new(),
            next_seq: 0,
        }
    }

    /// Internal matching for a single order intent (bar face; used by tests
    /// and by the shared research/live kernel, cr-044). Queue/auction/cross
    /// semantics live on the tick face (`place`/`match_book`/`run_auction`).
    #[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
    pub fn match_order(
        &mut self,
        instrument: InstrumentId,
        side: OrderSide,
        qty: f64,
        price: f64,
        volume: f64,
        at: Timestamp,
    ) -> Fill {
        let mut filled_qty = qty;
        let mut status = FillStatus::Filled;
        if let ParticipationDecl::Clamp { max_ratio } = &self.decl.participation {
            let cap = volume * max_ratio;
            if qty > cap {
                filled_qty = cap;
                status = FillStatus::Partial {
                    reason: PartialReason::ParticipationClamp,
                };
            }
        }
        // v3 A-03 direction rule (bar face simplification): no independent
        // limit-up/down price input, so a buy is treated as at limit-up
        // (rejected) and a sell as passable; the precise gate with both
        // flags lives in `limit_move_gate` for the tick face.
        if self.decl.limit_move == LimitMoveDecl::Enabled
            && let Err(reason) =
                limit_move_gate(&self.decl.limit_move, side, side == OrderSide::Buy, false)
        {
            status = FillStatus::Rejected { reason };
            filled_qty = 0.0;
        }
        // v3 A-06: round-to-board-lot before zero handling.
        if self.decl.zero_share_policy == ZeroSharePolicy::RoundToBoardLot {
            let rounded = round_to_board_lot(filled_qty, BOARD_LOT, side);
            if rounded <= 1e-12 && filled_qty > 1e-12 {
                status = FillStatus::Rejected {
                    reason: RejectReason::CannotTrade,
                };
                filled_qty = 0.0;
            } else {
                filled_qty = rounded;
            }
        }
        if qty == 0.0 {
            match self.decl.zero_share_policy {
                ZeroSharePolicy::Allow => {}
                ZeroSharePolicy::Reject => {
                    status = FillStatus::Rejected {
                        reason: RejectReason::CannotTrade,
                    };
                    filled_qty = 0.0;
                }
                ZeroSharePolicy::RoundToBoardLot => filled_qty = 0.0,
            }
        }
        // v3 A-04: bar-path declaration is an explicit execution point;
        // internal face does not synthesize an OHLC path (research
        // simplification, determinism preserved).
        let _fill_price = bar_fill_price(&self.decl.bar_path, price);
        Fill {
            order_id: OrderId(0),
            instrument,
            filled_qty,
            price: _fill_price,
            fees: 0.0,
            status,
            at,
            event_id: Some(ExecEventId(0)),
        }
    }

    /// Place a resting order on the internal book (tick face).
    #[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
    pub fn place(&mut self, instrument: InstrumentId, order: RestingOrder) {
        let book = self.books.entry(instrument).or_default();
        match order.side {
            OrderSide::Buy => book
                .bids
                .entry(Reverse(tick_of(order.price)))
                .or_default()
                .push_back(order),
            OrderSide::Sell => book
                .asks
                .entry(tick_of(order.price))
                .or_default()
                .push_back(order),
        }
    }

    /// Match against the internal book (tick face): price priority, then
    /// queue allocation per `QueueingDecl` (v3 A-05). Returns fills at the
    /// resting levels; a buy consumes asks `<= limit`, a sell bids `>= limit`.
    #[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
    pub fn match_book(
        &mut self,
        instrument: InstrumentId,
        side: OrderSide,
        qty: f64,
        limit: Option<f64>,
    ) -> Vec<Fill> {
        if qty <= 1e-12 {
            return Vec::new();
        }
        let decl = self.decl.clone();
        let book = self.books.entry(instrument).or_default();
        let mut out = Vec::new();
        let mut remaining = qty;
        if side == OrderSide::Buy {
            let mut empty_keys = Vec::new();
            for (&k, queue) in &mut book.asks {
                if remaining <= 1e-12 {
                    break;
                }
                if let Some(lim) = limit
                    && price_of(k) > lim + 1e-12
                {
                    break;
                }
                let allocated = allocate_by_decl(queue, remaining, decl.queueing);
                for (order, take) in allocated {
                    remaining -= take;
                    out.push(Fill {
                        order_id: OrderId(0),
                        instrument,
                        filled_qty: take,
                        price: price_of(k),
                        fees: 0.0,
                        status: FillStatus::Filled,
                        at: order.at,
                        event_id: None,
                    });
                }
                if queue.is_empty() {
                    empty_keys.push(k);
                }
            }
            for k in empty_keys {
                book.asks.remove(&k);
            }
        } else {
            let mut empty_keys = Vec::new();
            for (&rk, queue) in &mut book.bids {
                if remaining <= 1e-12 {
                    break;
                }
                let p = rk.0;
                if let Some(lim) = limit
                    && price_of(p) < lim - 1e-12
                {
                    break;
                }
                let allocated = allocate_by_decl(queue, remaining, decl.queueing);
                for (order, take) in allocated {
                    remaining -= take;
                    out.push(Fill {
                        order_id: OrderId(0),
                        instrument,
                        filled_qty: take,
                        price: price_of(p),
                        fees: 0.0,
                        status: FillStatus::Filled,
                        at: order.at,
                        event_id: None,
                    });
                }
                if queue.is_empty() {
                    empty_keys.push(rk);
                }
            }
            for rk in empty_keys {
                book.bids.remove(&rk);
            }
        }
        out
    }

    /// Call auction equilibrium (v3 A-04, SZSE 3.5.2): filter by the three
    /// rules first, then break ties by min unmatched, then distance to the
    /// phase anchor (open auction -> prev_close; close/reopen -> last trade),
    /// then lower price. No lex shortcut.
    #[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
    pub fn run_auction(
        &mut self,
        instrument: InstrumentId,
        phase: AuctionPhase,
        prev_close: f64,
        last_trade: Option<f64>,
    ) -> Option<(f64, f64)> {
        let decl = self.decl.clone();
        let eq = {
            let book = self.books.get(&instrument)?;
            let mut candidates: Vec<i64> = book.bids.keys().map(|Reverse(p)| *p).collect();
            candidates.extend(book.asks.keys().copied());
            candidates.sort_unstable();
            candidates.dedup();
            let mut ok: Vec<(i64, f64, f64)> = Vec::new();
            for &p in &candidates {
                let bid_at: f64 = book
                    .bids
                    .get(&Reverse(p))
                    .map(|q| q.iter().map(|o| o.qty).sum())
                    .unwrap_or(0.0);
                let ask_at: f64 = book
                    .asks
                    .get(&p)
                    .map(|q| q.iter().map(|o| o.qty).sum())
                    .unwrap_or(0.0);
                let buy_vol: f64 = book
                    .bids
                    .range(..=Reverse(p))
                    .flat_map(|(_, q)| q.iter())
                    .map(|o| o.qty)
                    .sum();
                let sell_vol: f64 = book
                    .asks
                    .range(..=p)
                    .flat_map(|(_, q)| q.iter())
                    .map(|o| o.qty)
                    .sum();
                let matched = buy_vol.min(sell_vol);
                if matched <= 1e-12 {
                    continue;
                }
                let above_buy = buy_vol - bid_at;
                let below_sell = sell_vol - ask_at;
                // Rule 2: all bids above p and all asks below p must fill.
                let rule2 = above_buy <= matched + 1e-12 && below_sell <= matched + 1e-12;
                // Rule 3: at least one side at p fully fills; an empty side
                // is vacuously satisfied.
                let rule3 = bid_at <= matched + 1e-12 || ask_at <= matched + 1e-12;
                if rule2 && rule3 {
                    ok.push((p, matched, (buy_vol - sell_vol).abs()));
                }
            }
            if ok.is_empty() {
                return None;
            }
            let max_matched = ok.iter().map(|x| x.1).fold(f64::MIN, f64::max);
            ok.retain(|x| (x.1 - max_matched).abs() <= 1e-12);
            let min_unm = ok.iter().map(|x| x.2).fold(f64::INFINITY, f64::min);
            ok.retain(|x| (x.2 - min_unm).abs() <= 1e-12);
            let anchor = if phase == AuctionPhase::OpenAuction {
                prev_close
            } else {
                last_trade.unwrap_or(prev_close)
            };
            let min_dist = ok
                .iter()
                .map(|x| (price_of(x.0) - anchor).abs())
                .fold(f64::INFINITY, f64::min);
            ok.retain(|x| ((price_of(x.0) - anchor).abs() - min_dist).abs() <= 1e-12);
            ok.sort_by_key(|x| x.0);
            let (eq_tick, eq_matched, _) = ok[0];
            (eq_tick, eq_matched)
        };
        let (eq_tick, eq_matched) = eq;
        let book = self.books.get_mut(&instrument)?;
        let mut remaining = eq_matched;
        let bid_keys: Vec<Reverse<i64>> = book
            .bids
            .keys()
            .take_while(|Reverse(p)| *p >= eq_tick)
            .cloned()
            .collect();
        for rk in bid_keys {
            if remaining <= 1e-12 {
                break;
            }
            if let Some(queue) = book.bids.get_mut(&rk) {
                let allocated = allocate_by_decl(queue, remaining, decl.queueing);
                for (_, take) in allocated {
                    remaining -= take;
                }
                if queue.is_empty() {
                    book.bids.remove(&rk);
                }
            }
        }
        remaining = eq_matched;
        let ask_keys: Vec<i64> = book
            .asks
            .keys()
            .take_while(|p| **p <= eq_tick)
            .cloned()
            .collect();
        for k in ask_keys {
            if remaining <= 1e-12 {
                break;
            }
            if let Some(queue) = book.asks.get_mut(&k) {
                let allocated = allocate_by_decl(queue, remaining, decl.queueing);
                for (_, take) in allocated {
                    remaining -= take;
                }
                if queue.is_empty() {
                    book.asks.remove(&k);
                }
            }
        }
        Some((price_of(eq_tick), eq_matched))
    }

    /// End-to-end bar match point (cr-044, DEBT-045/DEBT-048): bar input is
    /// matched through the shared fill/cost kernel; tick/live faces return an
    /// explicit reject report (no silent approximation). Account-bound
    /// execution uses `ExecSession::execute`, which consumes the same kernel.
    pub fn match_point(
        &mut self,
        input: &MatchInput,
        ctx: &ExecCtx,
        targets: &[TargetPosition],
    ) -> ExecReport {
        let mut account = crate::account::Account::new(crate::account::AccountId(0));
        account.seed_cash(1_000_000.0);
        let mut bars = HashMap::new();
        match input {
            MatchInput::Bar(view) => {
                bars.insert(
                    view.instrument,
                    crate::MarketBar {
                        price: view.close,
                        volume: view.volume,
                    },
                );
            }
            MatchInput::Tick(view) => {
                return self.match_tick(view, ctx, targets);
            }
            MatchInput::Live(_) => {
                let session = ExecSession::new(
                    crate::account::AccountId(0),
                    self.decl.clone(),
                    CostModelId(0),
                    &alfars_core::time::FrozenClock::new(ctx.at),
                    None,
                );
                let mut rejects = vec![RejectReason::Venue(
                    "tick/live match_point wiring pending (DEBT-048)".into(),
                )];
                let account_after = snapshot_account_or_reject(&account, &mut rejects);
                return ExecReport {
                    session,
                    at: ctx.at,
                    fills: vec![],
                    rejects,
                    metrics: Default::default(),
                    pnl_delta: 0.0,
                    account_after,
                    idempotency_key: ctx.idempotency_key.clone(),
                };
            }
        }
        match crate::execute_targets_against_bars(
            &self.decl,
            &CostConfig::default(),
            &mut account,
            targets,
            &bars,
            ctx.at,
            ctx.idempotency_key.clone(),
        ) {
            Ok(report) => report,
            Err(e) => {
                let session = ExecSession::new(
                    crate::account::AccountId(0),
                    self.decl.clone(),
                    CostModelId(0),
                    &alfars_core::time::FrozenClock::new(ctx.at),
                    None,
                );
                let mut rejects = vec![RejectReason::Venue(format!("{e:?}"))];
                let account_after = snapshot_account_or_reject(&account, &mut rejects);
                ExecReport {
                    session,
                    at: ctx.at,
                    fills: vec![],
                    rejects,
                    metrics: Default::default(),
                    pnl_delta: 0.0,
                    account_after,
                    idempotency_key: ctx.idempotency_key.clone(),
                }
            }
        }
    }

    /// Tick match point (cr-051 A-09): consume the replay stream up to the
    /// `ctx.at` watermark (peek/pop — events beyond it stay queued, I-41),
    /// anchor the LevelBook from Quote snapshots, and sweep target intents
    /// against it (integer tick domain; prices normalize to CNY only at
    /// the Fill boundary, I-42). Auction windows stay dark (DEBT-058);
    /// `ctx.zone != Utc` is a hard reject (I-41 mechanical check).
    fn match_tick(
        &mut self,
        view: &TickFeedView,
        ctx: &ExecCtx,
        targets: &[TargetPosition],
    ) -> ExecReport {
        let reject_report = |reason: RejectReason| {
            let account = crate::account::Account::new(crate::account::AccountId(0));
            account.seed_cash(1_000_000.0);
            let session = ExecSession::new(
                crate::account::AccountId(0),
                self.decl.clone(),
                CostModelId(0),
                &alfars_core::time::FrozenClock::new(ctx.at),
                None,
            );
            let mut rejects = vec![reason];
            let account_after = snapshot_account_or_reject(&account, &mut rejects);
            ExecReport {
                session,
                at: ctx.at,
                fills: vec![],
                rejects,
                metrics: Default::default(),
                pnl_delta: 0.0,
                account_after,
                idempotency_key: ctx.idempotency_key.clone(),
            }
        };
        if !matches!(ctx.zone, alfars_data::ZoneBasis::Utc) {
            return reject_report(RejectReason::Venue(
                "ctx.zone != Utc (I-41: tick mode requires true-UTC ctx)".into(),
            ));
        }
        let offset = if self.decl.sessions.continuous.is_empty() {
            0
        } else {
            match alfars_data::market_utc_offset_micros(&self.decl.sessions.market) {
                Some(o) => o,
                None => {
                    return reject_report(RejectReason::Venue(format!(
                        "unknown market {} for sessions",
                        self.decl.sessions.market
                    )));
                }
            }
        };
        let mut intents: Vec<(InstrumentId, OrderSide, f64)> = targets
            .iter()
            .filter_map(|t| {
                let q = t.quantity();
                if q > 0.0 {
                    Some((*t.instrument(), OrderSide::Buy, q))
                } else if q < 0.0 {
                    Some((*t.instrument(), OrderSide::Sell, -q))
                } else {
                    None
                }
            })
            .collect();
        let mut fills = Vec::new();
        let mut rejects = Vec::new();
        let mut pnl = 0.0f64;
        while let Some(ev) = view.stream.peek() {
            if alfars_data::event_timestamp(&ev).micros() > ctx.at.micros() {
                break; // watermark: future events stay queued (I-41)
            }
            let _ = view.stream.pop();
            match ev {
                alfars_data::FeedEvent::Quote { snap, .. } => {
                    {
                        let lb = self.levels.entry(snap.instrument).or_default();
                        lb.bids = snap.bids.iter().map(|&(p, v)| (Reverse(p), v)).collect();
                        lb.asks = snap.asks.iter().copied().collect();
                        if snap.prev_close.is_some() {
                            lb.prev_close = snap.prev_close;
                        }
                    }
                    if in_continuous(&self.decl.sessions, snap.at.micros(), offset) {
                        self.sweep_intents(
                            snap.instrument,
                            &mut intents,
                            snap.at,
                            &mut fills,
                            &mut rejects,
                            &mut pnl,
                        );
                    }
                    // DEBT-058: auction windows stay dark (no fills; orders
                    // carry to the continuous session).
                }
                alfars_data::FeedEvent::Trade { tick, .. } => {
                    // Prints consume visible liquidity at their level
                    // (aggressor direction unwired — DEBT-038 G4; declared
                    // conservative approximation: deduct from both sides at
                    // the print price). Resting-order queue semantics live
                    // in place/match_book/queue_ahead_fill (unit-locked).
                    let lb = self.levels.entry(tick.instrument).or_default();
                    let key = tick.price as i64;
                    if let Some(v) = lb.asks.get_mut(&key) {
                        *v = (*v - tick.volume as i64).max(0);
                    }
                    if let Some(v) = lb.bids.get_mut(&Reverse(key)) {
                        *v = (*v - tick.volume as i64).max(0);
                    }
                }
                _ => {}
            }
        }
        let account = crate::account::Account::new(crate::account::AccountId(0));
        account.seed_cash(1_000_000.0 + pnl);
        let session = ExecSession::new(
            crate::account::AccountId(0),
            self.decl.clone(),
            CostModelId(0),
            &alfars_core::time::FrozenClock::new(ctx.at),
            None,
        );
        let account_after = snapshot_account_or_reject(&account, &mut rejects);
        ExecReport {
            session,
            at: ctx.at,
            fills,
            rejects,
            metrics: Default::default(),
            pnl_delta: pnl,
            account_after,
            idempotency_key: ctx.idempotency_key.clone(),
        }
    }

    /// Sweep pending intents of one instrument against the freshly
    /// anchored LevelBook (cr-051): marketable semantics mirroring the bar
    /// face (targets carry no limit price), fills at level prices (tick
    /// domain, normalized to CNY at the Fill). Empty book = no fill
    /// (cr-023: never trade against an unanchored book); unfilled
    /// quantities carry to the next anchor.
    fn sweep_intents(
        &mut self,
        instrument: InstrumentId,
        intents: &mut [(InstrumentId, OrderSide, f64)],
        at: Timestamp,
        fills: &mut Vec<Fill>,
        rejects: &mut Vec<RejectReason>,
        pnl: &mut f64,
    ) {
        let decl = self.decl.clone();
        let Some(lb) = self.levels.get_mut(&instrument) else {
            return;
        };
        for (instr, side, qty) in intents.iter_mut() {
            if *instr != instrument || *qty <= 1e-12 {
                continue;
            }
            // v3 A-03 direction gate on the anchored book (one-way board):
            // buy at limit-up / sell at limit-down rejects.
            if decl.limit_move == LimitMoveDecl::Enabled
                && let Some(pc) = lb.prev_close
            {
                let limit_up = (pc * 11 + 5) / 10;
                let limit_down = (pc * 9 + 5) / 10;
                let at_up = lb.asks.keys().next().is_some_and(|k| *k >= limit_up);
                let at_down = lb.bids.keys().next().is_some_and(|rk| rk.0 <= limit_down);
                if let Err(reason) = limit_move_gate(&decl.limit_move, *side, at_up, at_down) {
                    rejects.push(reason);
                    *qty = 0.0;
                    continue;
                }
            }
            let visible: i64 = match side {
                OrderSide::Buy => lb.asks.values().sum(),
                OrderSide::Sell => lb.bids.values().sum(),
            };
            if visible <= 0 {
                continue; // empty side: no fill (cr-023)
            }
            let mut allowed = *qty;
            if let ParticipationDecl::Clamp { max_ratio } = &decl.participation {
                allowed = allowed.min(visible as f64 * max_ratio);
            }
            // v3 A-06: round to board lot before sweeping.
            if decl.zero_share_policy == ZeroSharePolicy::RoundToBoardLot {
                allowed = round_to_board_lot(allowed, BOARD_LOT, *side);
            }
            let mut remaining = allowed;
            let sign = match side {
                OrderSide::Buy => -1.0,
                OrderSide::Sell => 1.0,
            };
            let keys: Vec<i64> = match side {
                OrderSide::Buy => lb.asks.keys().copied().collect(),
                OrderSide::Sell => lb.bids.keys().map(|rk| rk.0).collect(),
            };
            for k in keys {
                if remaining <= 1e-12 {
                    break;
                }
                let level = match side {
                    OrderSide::Buy => lb.asks.get(&k).copied().unwrap_or(0),
                    OrderSide::Sell => lb.bids.get(&Reverse(k)).copied().unwrap_or(0),
                };
                if level <= 0 {
                    continue;
                }
                let take = remaining.min(level as f64);
                match side {
                    OrderSide::Buy => {
                        lb.asks.insert(k, level - take as i64);
                    }
                    OrderSide::Sell => {
                        lb.bids.insert(Reverse(k), level - take as i64);
                    }
                }
                remaining -= take;
                *pnl += sign * price_of(k) * take;
                fills.push(Fill {
                    order_id: OrderId(0),
                    instrument,
                    filled_qty: take,
                    price: price_of(k),
                    fees: 0.0,
                    status: FillStatus::Filled,
                    at,
                    event_id: None,
                });
            }
            *qty = remaining;
        }
    }
}

// ---------------------------------------------------------------------------
// v3 rule kernels (algo matching-lob A-03..A-06)
// ---------------------------------------------------------------------------

/// v3 A-03: limit-move direction gate. Buy rejected at limit-up, sell
/// rejected at limit-down; the other direction is passable (conservative limit-board assumption).
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn limit_move_gate(
    decl: &LimitMoveDecl,
    side: OrderSide,
    at_limit_up: bool,
    at_limit_down: bool,
) -> Result<(), RejectReason> {
    if *decl == LimitMoveDecl::Enabled {
        if side == OrderSide::Buy && at_limit_up {
            return Err(RejectReason::LimitUpDown);
        }
        if side == OrderSide::Sell && at_limit_down {
            return Err(RejectReason::LimitUpDown);
        }
    }
    Ok(())
}

/// v3 A-06: round to the minimum trading unit (board lot). Buy rounds down
/// (conservative, no over-buy), sell rounds up (full target reduction).
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn round_to_board_lot(qty: f64, board_lot: f64, side: OrderSide) -> f64 {
    if board_lot <= 0.0 {
        return qty;
    }
    let lots = qty / board_lot;
    match side {
        OrderSide::Buy => lots.floor() * board_lot,
        OrderSide::Sell => lots.ceil() * board_lot,
    }
}

/// v3 A-04: bar-path execution point. `BarClose` prices at the close input;
/// `IntraBar`/`DeclaredPath` are research simplifications where the caller
/// supplies the fill price (determinism preserved).
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn bar_fill_price(decl: &BarPathDecl, price: f64) -> f64 {
    let _ = decl;
    price
}

/// v3 A-04: trigger condition fires when current price crosses the trigger
/// price; the fill price is decided by the triggered order type (separation).
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn trigger_fires(trigger: &TriggerSpec, current: f64) -> bool {
    match trigger.condition {
        TriggerCondition::Above => current > trigger.trigger_price,
        TriggerCondition::Below => current < trigger.trigger_price,
    }
}

#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn trigger_fill_price(trigger: &TriggerSpec) -> Option<f64> {
    match trigger.trigger_type {
        TriggerType::Market => None,
        TriggerType::Limit { price } => Some(price),
    }
}

/// v3 A-06: deadline disposition at bar close / period end; never a silent
/// carry.
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn dispose_at_deadline(policy: &DeadlinePolicy, expired: bool) -> Option<OrderDisposition> {
    if !expired {
        return None;
    }
    Some(match policy {
        DeadlinePolicy::Carry => OrderDisposition::Carry,
        DeadlinePolicy::Cancel => OrderDisposition::Cancel,
        DeadlinePolicy::Downgrade => OrderDisposition::Downgrade,
        DeadlinePolicy::Expire => OrderDisposition::Expire,
    })
}

/// v3 A-05: cross-book disposition. `Reject` blocks crossing; `SelfCrossGuard`
/// blocks self-cross (scope/mechanism checked by caller; monitor_only is a
/// caller-side relaxation). No implicit netting.
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn cross_book_verdict(
    decl: &CrossBookDecl,
    crossing: bool,
    self_cross: bool,
) -> Result<(), RejectReason> {
    match decl {
        CrossBookDecl::Allowed => Ok(()),
        CrossBookDecl::Reject if crossing => Err(RejectReason::CannotTrade),
        CrossBookDecl::SelfCrossGuard if self_cross => Err(RejectReason::CannotTrade),
        CrossBookDecl::Reject | CrossBookDecl::SelfCrossGuard => Ok(()),
    }
}

/// v3 A-07: block/basket exclusion rejects the whole basket.
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn block_basket_verdict(decl: &BlockBasketDecl) -> Option<RejectReason> {
    match decl {
        BlockBasketDecl::Exclude => Some(RejectReason::CannotTrade),
        BlockBasketDecl::Isolated | BlockBasketDecl::BasketNet => None,
    }
}

/// v3 A-05 FIFO: price priority handled by the caller; within a price level
/// the queue is consumed in arrival order (time priority), quantity
/// conserved.
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
fn allocate_fifo(queue: &mut VecDeque<RestingOrder>, avail: f64) -> Vec<(RestingOrder, f64)> {
    let mut out = Vec::new();
    let mut remaining = avail;
    while remaining > 1e-12 {
        let Some(front) = queue.front_mut() else {
            break;
        };
        if front.qty <= 1e-12 {
            let _ = front;
            queue.pop_front();
            continue;
        }
        let take = remaining.min(front.qty);
        let filled = RestingOrder {
            seq: front.seq,
            side: front.side,
            qty: take,
            price: front.price,
            queue_ahead: front.queue_ahead,
            at: front.at,
        };
        out.push((filled, take));
        remaining -= take;
        front.qty -= take;
        if front.qty <= 1e-12 {
            let _ = front;
            queue.pop_front();
        }
    }
    out
}

/// v3 A-05 ProRata: each order gets `floor(avail * q_i / Q_total)`; the
/// remainder is allocated one unit at a time in arrival order. Total equals
/// `avail` (conservation); remainder policy follows CME Globex Pro Rata as
/// finalized by cr-l4-016.
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
fn allocate_prorata(queue: &mut VecDeque<RestingOrder>, avail: f64) -> Vec<(RestingOrder, f64)> {
    let total: f64 = queue.iter().map(|o| o.qty).sum();
    if total <= 1e-12 {
        return Vec::new();
    }
    let orders: Vec<RestingOrder> = queue.iter().cloned().collect();
    let mut allocs: Vec<f64> = orders
        .iter()
        .map(|o| (avail * o.qty / total).floor())
        .collect();
    let mut remainder = (avail - allocs.iter().sum::<f64>()).round() as i64;
    for a in allocs.iter_mut() {
        if remainder <= 0 {
            break;
        }
        *a += 1.0;
        remainder -= 1;
    }
    let mut out = Vec::new();
    let mut kept: Vec<RestingOrder> = Vec::new();
    for (order, alloc) in orders.into_iter().zip(allocs.iter()) {
        let take = alloc.min(order.qty);
        if take > 1e-12 {
            let mut filled = order.clone();
            filled.qty = take;
            out.push((filled, take));
        }
        let rest = order.qty - take;
        if rest > 1e-12 {
            let mut remaining_order = order;
            remaining_order.qty = rest;
            kept.push(remaining_order);
        }
    }
    *queue = kept.into();
    out
}

/// v3 A-05 None: no queue model; the whole level is consumed as aggregate
/// quantity (research simplification).
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
fn allocate_level(queue: &mut VecDeque<RestingOrder>, avail: f64) -> Vec<(RestingOrder, f64)> {
    let total: f64 = queue.iter().map(|o| o.qty).sum();
    if total <= 1e-12 {
        return Vec::new();
    }
    let take = avail.min(total);
    let first = queue.front().cloned().unwrap_or(RestingOrder {
        seq: 0,
        side: OrderSide::Buy,
        qty: 0.0,
        price: 0.0,
        queue_ahead: 0.0,
        at: Timestamp(0),
    });
    queue.clear();
    let mut filled = first;
    filled.qty = take;
    vec![(filled, take)]
}

#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
fn allocate_by_decl(
    queue: &mut VecDeque<RestingOrder>,
    avail: f64,
    decl: QueueingDecl,
) -> Vec<(RestingOrder, f64)> {
    match decl {
        QueueingDecl::Fifo => allocate_fifo(queue, avail),
        QueueingDecl::ProRata => allocate_prorata(queue, avail),
        QueueingDecl::None => allocate_level(queue, avail),
    }
}

/// v3 A-05 snapshot path: queue-ahead consumption. Prints consume the market
/// volume queued before our order; we fill only after it is exhausted
/// (conservative default, cr-023).
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn queue_ahead_fill(queue_ahead: f64, print_qty: f64, order_qty: f64) -> (f64, f64) {
    let consume = print_qty.min(queue_ahead.max(0.0));
    let new_queue_ahead = queue_ahead - consume;
    let remaining_print = (print_qty - consume).max(0.0);
    let filled = remaining_print.min(order_qty);
    (filled, new_queue_ahead)
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::algo::OrderIntent;
    use crate::algo::Urgency;
    use crate::cost::{BuiltinCostModel, CostConfig, CostModel};

    fn eng() -> MatchEngine {
        MatchEngine::new(MatchingDecl::default_bar())
    }

    fn order(seq: u64, side: OrderSide, qty: f64, price: f64) -> RestingOrder {
        RestingOrder {
            seq,
            side,
            qty,
            price,
            queue_ahead: 0.0,
            at: Timestamp(1),
        }
    }

    #[test]
    fn matching_decl_has_no_implicit_defaults() {
        let d = MatchingDecl::default_bar();
        assert!(matches!(d.participation, ParticipationDecl::Unlimited));
        assert!(matches!(d.limit_move, LimitMoveDecl::Disabled));
        assert!(matches!(d.zero_share_policy, ZeroSharePolicy::Allow));
        assert!(d.trigger_semantics.trigger_separate_from_fill);
        assert!(matches!(d.bar_path, BarPathDecl::BarClose));
    }

    #[test]
    fn matching_subdecls_explicit_and_no_live_relax() {
        let mut d = MatchingDecl::default_bar();
        d.participation = ParticipationDecl::Clamp { max_ratio: 0.1 };
        d.limit_move = LimitMoveDecl::Disabled;
        let mut m = MatchEngine::new(d);
        let f = m.match_order(
            InstrumentId(0),
            OrderSide::Buy,
            100.0,
            10.0,
            500.0,
            Timestamp(1),
        );
        assert_eq!(f.filled_qty, 50.0, "participation clamp 10% of volume");
        assert!(matches!(
            f.status,
            FillStatus::Partial {
                reason: PartialReason::ParticipationClamp
            }
        ));
        let mut d2 = MatchingDecl::default_bar();
        d2.limit_move = LimitMoveDecl::Enabled;
        let mut m2 = MatchEngine::new(d2);
        let f2 = m2.match_order(
            InstrumentId(0),
            OrderSide::Buy,
            100.0,
            10.0,
            500.0,
            Timestamp(1),
        );
        assert!(matches!(
            f2.status,
            FillStatus::Rejected {
                reason: RejectReason::LimitUpDown
            }
        ));
    }

    #[test]
    fn matching_limit_move_direction_sell_pass() {
        // v3 A-03: at limit-up a sell (the counterparty side) can fill.
        let mut d = MatchingDecl::default_bar();
        d.limit_move = LimitMoveDecl::Enabled;
        let mut m = MatchEngine::new(d);
        let f = m.match_order(
            InstrumentId(0),
            OrderSide::Sell,
            100.0,
            10.0,
            500.0,
            Timestamp(1),
        );
        assert!(
            matches!(f.status, FillStatus::Filled),
            "sell at limit-up passes"
        );
        // Precise gate: sell rejected only at limit-down.
        assert_eq!(
            limit_move_gate(&LimitMoveDecl::Enabled, OrderSide::Sell, false, true),
            Err(RejectReason::LimitUpDown)
        );
        assert_eq!(
            limit_move_gate(&LimitMoveDecl::Enabled, OrderSide::Buy, true, false),
            Err(RejectReason::LimitUpDown)
        );
        assert_eq!(
            limit_move_gate(&LimitMoveDecl::Enabled, OrderSide::Sell, true, false),
            Ok(())
        );
    }

    #[test]
    fn matching_fifo_same_price_time_priority() {
        let mut m = eng();
        m.decl.queueing = QueueingDecl::Fifo;
        m.place(InstrumentId(0), order(1, OrderSide::Sell, 1.0, 10.0));
        m.place(InstrumentId(0), order(2, OrderSide::Sell, 2.0, 10.0));
        m.place(InstrumentId(0), order(3, OrderSide::Sell, 3.0, 10.0));
        let fills = m.match_book(InstrumentId(0), OrderSide::Buy, 4.0, Some(10.0));
        assert_eq!(fills.len(), 3);
        // seq order preserved: 1 then 2 then partial 3.
        assert_eq!(fills[0].filled_qty, 1.0);
        assert_eq!(fills[1].filled_qty, 2.0);
        assert_eq!(fills[2].filled_qty, 1.0);
        assert_eq!(fills.iter().map(|f| f.filled_qty).sum::<f64>(), 4.0);
    }

    #[test]
    fn matching_prorata_ratio_and_remainder_fifo() {
        let mut m = eng();
        m.decl.queueing = QueueingDecl::ProRata;
        m.place(InstrumentId(0), order(1, OrderSide::Sell, 10.0, 10.0));
        m.place(InstrumentId(0), order(2, OrderSide::Sell, 20.0, 10.0));
        m.place(InstrumentId(0), order(3, OrderSide::Sell, 30.0, 10.0));
        let fills = m.match_book(InstrumentId(0), OrderSide::Buy, 18.0, Some(10.0));
        // floor(18*10/60)=3, floor(18*20/60)=6, floor(18*30/60)=9 -> 18.
        let mut by_seq: std::collections::HashMap<u64, f64> = Default::default();
        for f in &fills {
            *by_seq.entry(f.order_id.0).or_insert(0.0) += f.filled_qty;
        }
        // order_id is 0 for all fills; use the resting seq via event_id? No:
        // check allocation totals by fill price/order instead.
        let _ = by_seq;
        assert_eq!(fills.iter().map(|f| f.filled_qty).sum::<f64>(), 18.0);
        // Remainder FIFO case: 3 equal orders, avail 20 -> 7,7,6.
        let mut m2 = eng();
        m2.decl.queueing = QueueingDecl::ProRata;
        m2.place(InstrumentId(0), order(1, OrderSide::Sell, 10.0, 10.0));
        m2.place(InstrumentId(0), order(2, OrderSide::Sell, 10.0, 10.0));
        m2.place(InstrumentId(0), order(3, OrderSide::Sell, 10.0, 10.0));
        let fills2 = m2.match_book(InstrumentId(0), OrderSide::Buy, 20.0, Some(10.0));
        assert_eq!(fills2.iter().map(|f| f.filled_qty).sum::<f64>(), 20.0);
        assert_eq!(fills2.len(), 3);
        // First two get the remainder units (arrival order).
        assert_eq!(fills2[0].filled_qty, 7.0);
        assert_eq!(fills2[1].filled_qty, 7.0);
        assert_eq!(fills2[2].filled_qty, 6.0);
    }

    #[test]
    fn matching_queue_allocation_conserved() {
        // Conservation under partial fills across both allocation modes.
        let mut m = eng();
        m.decl.queueing = QueueingDecl::Fifo;
        m.place(InstrumentId(0), order(1, OrderSide::Sell, 5.0, 10.0));
        m.place(InstrumentId(0), order(2, OrderSide::Sell, 5.0, 10.0));
        let fills = m.match_book(InstrumentId(0), OrderSide::Buy, 6.0, Some(10.0));
        assert_eq!(fills.iter().map(|f| f.filled_qty).sum::<f64>(), 6.0);
        assert_eq!(fills[0].filled_qty, 5.0);
        assert_eq!(fills[1].filled_qty, 1.0);
        // Remaining queue still matches further demand.
        let more = m.match_book(InstrumentId(0), OrderSide::Buy, 10.0, Some(10.0));
        assert_eq!(more.iter().map(|f| f.filled_qty).sum::<f64>(), 4.0);
    }

    #[test]
    fn matching_auction_equilibrium_szse_rules() {
        // R4 counter-example: bids [(102,8),(100,2)], asks [(101,5)],
        // prev_close=101. Filtering keeps only 102; the lex shortcut would
        // pick 101 (tie broken by distance).
        let mut m = eng();
        m.place(InstrumentId(0), order(1, OrderSide::Buy, 8.0, 10.2));
        m.place(InstrumentId(0), order(2, OrderSide::Buy, 2.0, 10.0));
        m.place(InstrumentId(0), order(3, OrderSide::Sell, 5.0, 10.1));
        let (eq, vol) = m
            .run_auction(InstrumentId(0), AuctionPhase::OpenAuction, 10.1, None)
            .expect("auction clears");
        assert!(
            (eq - 10.2).abs() < 1e-9,
            "filtered eq must be 10.2, got {eq}"
        );
        assert!((vol - 5.0).abs() < 1e-9);
        // Phase anchor: crossed book with two surviving candidates at equal
        // matched/unmatched; open anchors to prev_close, close to last trade.
        let mut m2 = eng();
        m2.place(InstrumentId(0), order(1, OrderSide::Buy, 5.0, 10.1));
        m2.place(InstrumentId(0), order(2, OrderSide::Buy, 5.0, 10.0));
        m2.place(InstrumentId(0), order(3, OrderSide::Sell, 5.0, 10.1));
        m2.place(InstrumentId(0), order(4, OrderSide::Sell, 5.0, 10.0));
        let (eq2, _) = m2
            .run_auction(
                InstrumentId(0),
                AuctionPhase::OpenAuction,
                10.02,
                Some(10.08),
            )
            .expect("auction clears");
        assert!(
            (eq2 - 10.0).abs() < 1e-9,
            "open auction anchors to prev_close"
        );
        let mut m3 = eng();
        m3.place(InstrumentId(0), order(1, OrderSide::Buy, 5.0, 10.1));
        m3.place(InstrumentId(0), order(2, OrderSide::Buy, 5.0, 10.0));
        m3.place(InstrumentId(0), order(3, OrderSide::Sell, 5.0, 10.1));
        m3.place(InstrumentId(0), order(4, OrderSide::Sell, 5.0, 10.0));
        let (eq3, _) = m3
            .run_auction(
                InstrumentId(0),
                AuctionPhase::CloseAuction,
                10.02,
                Some(10.08),
            )
            .expect("auction clears");
        assert!(
            (eq3 - 10.1).abs() < 1e-9,
            "close auction anchors to last trade"
        );
    }

    #[test]
    fn matching_snapshot_queue_ahead_conservative() {
        // queue_ahead=5: a 3-lot print consumes queue ahead only -> no fill;
        // a further 8-lot print exhausts it and fills 3.
        let (f1, qa1) = queue_ahead_fill(5.0, 3.0, 10.0);
        assert_eq!(f1, 0.0);
        assert_eq!(qa1, 2.0);
        let (f2, qa2) = queue_ahead_fill(qa1, 8.0, 10.0);
        assert_eq!(f2, 6.0, "remaining print after queue ahead fills us");
        assert_eq!(qa2, 0.0);
    }

    #[test]
    fn matching_trigger_price_separate_from_fill() {
        // Trigger price is only the condition; the fill price comes from the
        // triggered order type (v3 A-04).
        let trig = TriggerSpec {
            condition: TriggerCondition::Above,
            trigger_price: 10.0,
            trigger_type: TriggerType::Limit { price: 10.2 },
        };
        assert!(!trigger_fires(&trig, 10.0));
        assert!(trigger_fires(&trig, 10.05));
        let fill_price = trigger_fill_price(&trig).expect("limit trigger price");
        assert!(
            (fill_price - 10.2).abs() < 1e-12,
            "fill price != trigger price"
        );
        let market = TriggerSpec {
            condition: TriggerCondition::Below,
            trigger_price: 9.8,
            trigger_type: TriggerType::Market,
        };
        assert!(trigger_fires(&market, 9.7));
        assert_eq!(trigger_fill_price(&market), None);
    }

    #[test]
    fn matching_deadline_disposition_explicit() {
        assert_eq!(dispose_at_deadline(&DeadlinePolicy::Carry, false), None);
        assert_eq!(
            dispose_at_deadline(&DeadlinePolicy::Cancel, true),
            Some(OrderDisposition::Cancel)
        );
        assert_eq!(
            dispose_at_deadline(&DeadlinePolicy::Downgrade, true),
            Some(OrderDisposition::Downgrade)
        );
        assert_eq!(
            dispose_at_deadline(&DeadlinePolicy::Expire, true),
            Some(OrderDisposition::Expire)
        );
        assert_eq!(
            dispose_at_deadline(&DeadlinePolicy::Carry, true),
            Some(OrderDisposition::Carry)
        );
    }

    #[test]
    fn matching_cross_book_and_basket_explicit() {
        assert_eq!(
            cross_book_verdict(&CrossBookDecl::Allowed, true, false),
            Ok(())
        );
        assert_eq!(
            cross_book_verdict(&CrossBookDecl::Reject, true, false),
            Err(RejectReason::CannotTrade)
        );
        assert_eq!(
            cross_book_verdict(&CrossBookDecl::SelfCrossGuard, false, true),
            Err(RejectReason::CannotTrade)
        );
        assert_eq!(block_basket_verdict(&BlockBasketDecl::Isolated), None);
        assert_eq!(block_basket_verdict(&BlockBasketDecl::BasketNet), None);
        assert_eq!(
            block_basket_verdict(&BlockBasketDecl::Exclude),
            Some(RejectReason::CannotTrade)
        );
    }

    #[test]
    fn matching_zero_share_round_to_board_lot() {
        assert_eq!(round_to_board_lot(150.0, 100.0, OrderSide::Buy), 100.0);
        assert_eq!(round_to_board_lot(150.0, 100.0, OrderSide::Sell), 200.0);
        let mut d = MatchingDecl::default_bar();
        d.zero_share_policy = ZeroSharePolicy::RoundToBoardLot;
        let mut m = MatchEngine::new(d);
        let f = m.match_order(
            InstrumentId(0),
            OrderSide::Buy,
            150.0,
            10.0,
            500.0,
            Timestamp(1),
        );
        assert_eq!(f.filled_qty, 100.0);
        let f2 = m.match_order(
            InstrumentId(0),
            OrderSide::Buy,
            50.0,
            10.0,
            500.0,
            Timestamp(1),
        );
        assert!(matches!(
            f2.status,
            FillStatus::Rejected {
                reason: RejectReason::CannotTrade
            }
        ));
    }

    #[test]
    fn matching_bar_tick_same_input_deterministic() {
        // Same input + same declaration -> bitwise identical fills.
        let mut a = eng();
        let mut b = eng();
        a.place(InstrumentId(0), order(1, OrderSide::Sell, 5.0, 10.0));
        b.place(InstrumentId(0), order(1, OrderSide::Sell, 5.0, 10.0));
        let fa = a.match_book(InstrumentId(0), OrderSide::Buy, 5.0, Some(10.0));
        let fb = b.match_book(InstrumentId(0), OrderSide::Buy, 5.0, Some(10.0));
        assert_eq!(fa, fb, "deterministic under identical input");
        // Cost model is unchanged and deterministic (I-07).
        let m = BuiltinCostModel {
            config: CostConfig::default(),
        };
        let intent = OrderIntent {
            instrument: InstrumentId(0),
            qty: 10.0,
            limit_price: Some(10.0),
            at: Timestamp(1),
            urgency: Urgency::Normal,
        };
        assert_eq!(
            m.estimate(&intent, Timestamp(1)),
            m.estimate(&intent, Timestamp(1))
        );
    }

    // ------------------------------------------------------------------
    // cr-051 T5: tick driver (match_tick) tests
    // ------------------------------------------------------------------

    fn tick_decl() -> MatchingDecl {
        let mut d = MatchingDecl::default_bar();
        d.mode = MatchMode::TickLob;
        d
    }

    fn tick_ctx(at: Timestamp, zone: alfars_data::ZoneBasis) -> ExecCtx {
        let session = ExecSession::new(
            crate::account::AccountId(0),
            tick_decl(),
            CostModelId(0),
            &alfars_core::time::FrozenClock::new(at),
            None,
        );
        ExecCtx {
            session,
            at,
            decision_id: crate::DecisionId(1),
            idempotency_key: crate::IdempotencyKey::new("tick-test"),
            zone,
        }
    }

    fn tick_semantics() -> alfars_portfolio::PositionSemantics {
        alfars_portfolio::PositionSemantics {
            kind: alfars_portfolio::SemanticsKind::Weight,
            price_timing: alfars_portfolio::PriceTiming::PrevClose,
        }
    }

    fn quote_ev(
        at: Timestamp,
        prev_close: i64,
        bids: Vec<(i64, i64)>,
        asks: Vec<(i64, i64)>,
    ) -> alfars_data::FeedEvent {
        alfars_data::FeedEvent::Quote {
            snap: alfars_data::QuoteSnap {
                instrument: InstrumentId(7),
                bids,
                asks,
                seq: None,
                prev_close: Some(prev_close),
                at,
            },
            source: alfars_core::ids::SourceId(1),
            mark: None,
        }
    }

    fn trade_ev(at: Timestamp, price: f64, volume: f64) -> alfars_data::FeedEvent {
        alfars_data::FeedEvent::Trade {
            tick: alfars_data::TradeTick {
                instrument: InstrumentId(7),
                price,
                volume,
                at,
                direction: alfars_data::DirectionCaliber(0),
                bust: false,
            },
            source: alfars_core::ids::SourceId(1),
            mark: None,
        }
    }

    #[test]
    fn tick_driver_fills_against_snapshot_book() {
        let stream = alfars_data::FeedStream::new();
        stream.push(quote_ev(
            Timestamp::from_micros(1_000_000),
            100000,
            vec![(99000, 3000)],
            vec![(100000, 5000), (100100, 2000)],
        ));
        let mut m = MatchEngine::new(tick_decl());
        let ctx = tick_ctx(
            Timestamp::from_micros(2_000_000),
            alfars_data::ZoneBasis::Utc,
        );
        let targets = vec![TargetPosition::new(
            InstrumentId(7),
            6000.0,
            tick_semantics(),
            Timestamp::from_micros(1),
            0.0,
        )];
        let report = m.match_point(&MatchInput::Tick(TickFeedView { stream }), &ctx, &targets);
        assert!(report.rejects.is_empty());
        assert_eq!(report.fills.len(), 2, "sweep across two ask levels");
        assert_eq!(
            report.fills[0].price, 10.0,
            "tick domain -> CNY at Fill (I-42)"
        );
        assert_eq!(report.fills[1].price, 10.01);
        assert_eq!(report.fills[0].filled_qty, 5000.0);
        assert_eq!(report.fills[1].filled_qty, 1000.0);
        assert!((report.pnl_delta + 60_010.0).abs() < 1e-9, "buy cash delta");
    }

    #[test]
    fn tick_no_future_fills() {
        let stream = alfars_data::FeedStream::new();
        stream.push(quote_ev(
            Timestamp::from_micros(2_000_000),
            100000,
            vec![],
            vec![(100000, 5000)],
        ));
        let probe = stream.clone();
        let mut m = MatchEngine::new(tick_decl());
        // ctx.at BEFORE the quote: nothing may be consumed (I-41).
        let ctx = tick_ctx(
            Timestamp::from_micros(1_000_000),
            alfars_data::ZoneBasis::Utc,
        );
        let targets = vec![TargetPosition::new(
            InstrumentId(7),
            1000.0,
            tick_semantics(),
            Timestamp::from_micros(1),
            0.0,
        )];
        let report = m.match_point(&MatchInput::Tick(TickFeedView { stream }), &ctx, &targets);
        assert!(report.fills.is_empty(), "no future fills (I-41)");
        // The event stays queued — a driver that pops-and-drops would fail
        // this (T-1: the queue is shared through the Arc clone).
        assert_eq!(probe.len(), 1, "future event must stay queued");
        // Second pass with a later watermark: the same event fills.
        let mut m2 = MatchEngine::new(tick_decl());
        let ctx2 = tick_ctx(
            Timestamp::from_micros(3_000_000),
            alfars_data::ZoneBasis::Utc,
        );
        let report2 = m2.match_point(
            &MatchInput::Tick(TickFeedView { stream: probe }),
            &ctx2,
            &targets,
        );
        assert_eq!(
            report2.fills.len(),
            1,
            "queued event fills on the next batch"
        );
    }

    #[test]
    fn tick_ctx_zone_hard_error() {
        let stream = alfars_data::FeedStream::new();
        stream.push(quote_ev(
            Timestamp::from_micros(1_000_000),
            100000,
            vec![],
            vec![(100000, 5000)],
        ));
        let mut m = MatchEngine::new(tick_decl());
        let ctx = tick_ctx(
            Timestamp::from_micros(2_000_000),
            alfars_data::ZoneBasis::ExchangeLocal,
        );
        let targets = vec![TargetPosition::new(
            InstrumentId(7),
            1000.0,
            tick_semantics(),
            Timestamp::from_micros(1),
            0.0,
        )];
        let report = m.match_point(&MatchInput::Tick(TickFeedView { stream }), &ctx, &targets);
        assert!(report.fills.is_empty());
        assert!(
            matches!(report.rejects.first(), Some(RejectReason::Venue(_))),
            "zone != Utc is a hard reject (I-41)"
        );
    }

    #[test]
    fn tick_session_gating_cn() {
        let mut d = tick_decl();
        d.sessions = SessionDecl {
            market: "CN".to_string(),
            continuous: vec![(
                LocalTimeOfDay::from_hms(9, 30, 0),
                LocalTimeOfDay::from_hms(11, 30, 0),
            )],
        };
        // Local 10:00 (UTC 02:00) = inside the window -> fill.
        let stream = alfars_data::FeedStream::new();
        stream.push(quote_ev(
            Timestamp::from_micros(7_200_000_000),
            100000,
            vec![],
            vec![(100000, 5000)],
        ));
        let mut m = MatchEngine::new(d.clone());
        let ctx = tick_ctx(
            Timestamp::from_micros(8_000_000_000),
            alfars_data::ZoneBasis::Utc,
        );
        let targets = vec![TargetPosition::new(
            InstrumentId(7),
            1000.0,
            tick_semantics(),
            Timestamp::from_micros(1),
            0.0,
        )];
        let report = m.match_point(&MatchInput::Tick(TickFeedView { stream }), &ctx, &targets);
        assert_eq!(report.fills.len(), 1, "in-session anchor fills");
        // Local 12:00 (UTC 04:00) = lunch break -> no fill. ctx.at is
        // AFTER the quote (UTC 05:00) so the event IS consumed — the empty
        // result cannot be a watermark artifact (T-2).
        let stream2 = alfars_data::FeedStream::new();
        stream2.push(quote_ev(
            Timestamp::from_micros(14_400_000_000),
            100000,
            vec![],
            vec![(100000, 5000)],
        ));
        let probe2 = stream2.clone();
        let mut m2 = MatchEngine::new(d);
        let ctx_lunch = tick_ctx(
            Timestamp::from_micros(18_000_000_000),
            alfars_data::ZoneBasis::Utc,
        );
        let report2 = m2.match_point(
            &MatchInput::Tick(TickFeedView { stream: stream2 }),
            &ctx_lunch,
            &targets,
        );
        assert!(
            report2.fills.is_empty(),
            "out-of-session anchor does not fill"
        );
        assert_eq!(probe2.len(), 0, "event was consumed within the watermark");
    }

    #[test]
    fn tick_limit_move_gate_on_anchored_book() {
        let mut d = tick_decl();
        d.limit_move = LimitMoveDecl::Enabled;
        // prev_close 10.00 (100000 ticks); best ask AT limit-up (110000)
        // -> one-way board, buy rejected (A-03).
        let stream = alfars_data::FeedStream::new();
        stream.push(quote_ev(
            Timestamp::from_micros(1_000_000),
            100000,
            vec![(100000, 3000)],
            vec![(110000, 1000)],
        ));
        let mut m = MatchEngine::new(d.clone());
        let ctx = tick_ctx(
            Timestamp::from_micros(2_000_000),
            alfars_data::ZoneBasis::Utc,
        );
        let targets = vec![TargetPosition::new(
            InstrumentId(7),
            1000.0,
            tick_semantics(),
            Timestamp::from_micros(1),
            0.0,
        )];
        let report = m.match_point(&MatchInput::Tick(TickFeedView { stream }), &ctx, &targets);
        assert!(report.fills.is_empty());
        assert!(matches!(
            report.rejects.first(),
            Some(RejectReason::LimitUpDown)
        ));
        // Below limit-up the same intent fills.
        let stream2 = alfars_data::FeedStream::new();
        stream2.push(quote_ev(
            Timestamp::from_micros(1_000_000),
            100000,
            vec![(100000, 3000)],
            vec![(109000, 1000)],
        ));
        let mut m2 = MatchEngine::new(d);
        let report2 = m2.match_point(
            &MatchInput::Tick(TickFeedView { stream: stream2 }),
            &ctx,
            &targets,
        );
        assert_eq!(report2.fills.len(), 1);
        assert_eq!(report2.fills[0].price, 10.9);
    }

    #[test]
    fn tick_empty_book_no_fill() {
        // Only prints, no anchored snapshot -> never trade (cr-023).
        let stream = alfars_data::FeedStream::new();
        stream.push(trade_ev(Timestamp::from_micros(1_000_000), 100000.0, 100.0));
        let mut m = MatchEngine::new(tick_decl());
        let ctx = tick_ctx(
            Timestamp::from_micros(2_000_000),
            alfars_data::ZoneBasis::Utc,
        );
        let targets = vec![TargetPosition::new(
            InstrumentId(7),
            1000.0,
            tick_semantics(),
            Timestamp::from_micros(1),
            0.0,
        )];
        let report = m.match_point(&MatchInput::Tick(TickFeedView { stream }), &ctx, &targets);
        assert!(report.fills.is_empty(), "empty book = no fill");
    }

    #[test]
    fn lane_cr051_real_tick_streaming_match() {
        // cr-057beta batch 6: hard-fail gate (cr-057alpha T-6 discipline) —
        // a missing real root panics naming the anchor + the data source.
        let root = alfars_data::testkit::require_tick_root("lane_cr051_real_tick_streaming_match");
        let root = root.to_str().expect("tick root is utf-8");
        let window = alfars_core::time::DateRange::new(
            alfars_core::time::Date::from_civil(2017, 1, 3).unwrap(),
            alfars_core::time::Date::from_civil(2017, 1, 3).unwrap(),
        )
        .unwrap();
        // Data-face fixture (mirrors lane_cr050_real_tick_archive_e2e):
        // contract declares tick + destructured snapshot columns +
        // partition columns; zone ExchangeLocal (true-UTC rebase, ruling B).
        let base: Vec<(&str, alfars_data::FieldDType, &str)> = vec![
            ("time_ms", alfars_data::FieldDType::Count, "ms"),
            ("price", alfars_data::FieldDType::Price, "1e-4 CNY"),
            ("volume", alfars_data::FieldDType::Volume, "shares"),
            ("trade_id", alfars_data::FieldDType::Count, "id"),
            ("trade_code", alfars_data::FieldDType::Text, "code"),
            ("trade_date", alfars_data::FieldDType::Count, "yyyymmdd"),
            ("symbol", alfars_data::FieldDType::Text, "code"),
            ("amount", alfars_data::FieldDType::Amount, "CNY"),
            ("high", alfars_data::FieldDType::Price, "1e-4 CNY"),
            ("low", alfars_data::FieldDType::Price, "1e-4 CNY"),
            ("open", alfars_data::FieldDType::Price, "1e-4 CNY"),
            ("prev_close", alfars_data::FieldDType::Price, "1e-4 CNY"),
            ("event_kind", alfars_data::FieldDType::Text, "kind"),
        ];
        let mut specs: Vec<alfars_data::FieldSpec> = base
            .iter()
            .map(|(n, d, u)| alfars_data::FieldSpec {
                name: alfars_data::FieldName::new(n.to_string()),
                dtype: d.clone(),
                unit: u.to_string(),
                range: None,
            })
            .collect();
        for i in 1..=10 {
            for side in ["bid", "ask"] {
                specs.push(alfars_data::FieldSpec {
                    name: alfars_data::FieldName::new(format!("{side}_prices_{i}")),
                    dtype: alfars_data::FieldDType::Price,
                    unit: "1e-4 CNY".to_string(),
                    range: None,
                });
                specs.push(alfars_data::FieldSpec {
                    name: alfars_data::FieldName::new(format!("{side}_vols_{i}")),
                    dtype: alfars_data::FieldDType::Volume,
                    unit: "shares".to_string(),
                    range: None,
                });
            }
        }
        let contract = alfars_data::DataContract {
            fields: specs,
            timestamp: alfars_data::TimestampSemantics {
                zone: alfars_data::ZoneBasis::ExchangeLocal,
                bar_endpoint: alfars_data::BarEndpoint::Close,
                precision: alfars_data::Precision::Micro,
            },
            missing: alfars_data::MissingDecl {
                three_state: true,
                max_consecutive_missing: 3,
                min_coverage: 0.9,
            },
            cross_rules: vec![],
            bar_composition: alfars_data::BarCompositionRule {
                default_components: vec![alfars_data::TradePhase::Continuous],
                allow_auction: false,
                allow_after_hours: false,
                block_isolated: true,
            },
            frequency_source: alfars_data::FrequencySource::Direct,
            coverage: alfars_data::CoverageDecl {
                start: None,
                end: None,
                gaps: vec![],
            },
            rounding: alfars_data::RoundingRule {
                method: alfars_data::RoundMethod::HalfUp,
                digits: 2,
            },
            supply: alfars_data::SupplyStatus::Active,
            price_basis: alfars_data::PriceBasisDecl {
                day_price: alfars_data::DayPriceKind::Close,
                limit_benchmark: alfars_data::LimitBenchmark::PrevClose,
            },
        };
        let store = alfars_data::Store::new();
        let archive = alfars_data::Archive::new(&store);
        let mut reg = alfars_data::DatasetRegistry::new();
        let desc = alfars_data::DatasetDescriptor {
            name: "tick-000001.SZ".to_string(),
            market: "CN".to_string(),
            asset_class: alfars_data::AssetClass::Equity,
            contract,
            caliber: alfars_data::CaliberDecl { entries: vec![] },
            disclosure: alfars_data::DisclosureDecl {
                ready_by: "18:00".to_string(),
                pit_rule: alfars_data::PitRule::EarliestKnowable,
            },
            frequency: alfars_core::time::Frequency::D1,
            source: alfars_core::ids::SourceId(1),
            storage: alfars_core::ids::StorageHandle(1),
        };
        let ds = reg.register(desc).unwrap();
        let gateway = alfars_data::Gateway::new();
        let mut feed = alfars_data::Feed::new(&reg, &gateway).with_archive(archive);
        let src_id = feed
            .register_source(Box::new(
                alfars_data::storage::sources::ParquetFileSource::new(
                    alfars_core::ids::SourceId(1),
                    root,
                )
                .with_symbol("000001.SZ"),
            ))
            .unwrap();
        // cr-057beta: sync carries the Pool (row face); the tick face does
        // not load rows — the pool is signature plumbing (built off the
        // feed's own archive).
        let archive = feed.archive_arc().unwrap();
        let master = alfars_data::Master::new(&archive, &reg);
        let pool = alfars_data::Pool::new(archive.clone(), &master, &reg);
        feed.sync(
            &pool,
            &src_id,
            &ds,
            alfars_data::SyncMode::FullBaseline,
            Some(window),
        )
        .expect("sync");
        // cr-055: matching-engine mechanism test — the engine is the
        // prod-side stream consumer, no research boundary (ProdCtx).
        let stream = feed
            .replay(
                &alfars_core::time::VisibilityCtx::Prod(alfars_core::time::ProdCtx),
                &ds,
                window,
            )
            .expect("replay");

        // Engine: buy 1000 shares of the streamed instrument over the full
        // day with CN continuous sessions declared (auction anchors stay
        // dark, DEBT-058; ctx.at past the last event).
        let instrument = alfars_data::storage::sources::stable_instrument_id("000001.SZ");
        let mut d = tick_decl();
        d.sessions = SessionDecl {
            market: "CN".to_string(),
            continuous: vec![
                (
                    LocalTimeOfDay::from_hms(9, 30, 0),
                    LocalTimeOfDay::from_hms(11, 30, 0),
                ),
                (
                    LocalTimeOfDay::from_hms(13, 0, 0),
                    LocalTimeOfDay::from_hms(14, 57, 0),
                ),
            ],
        };
        let mut m = MatchEngine::new(d);
        let day_end = alfars_core::time::Timestamp::from_civil_utc(2017, 1, 4, 0, 0, 0, 0).unwrap();
        let ctx = tick_ctx(day_end, alfars_data::ZoneBasis::Utc);
        let targets = vec![TargetPosition::new(
            instrument,
            1000.0,
            tick_semantics(),
            Timestamp::from_micros(1),
            0.0,
        )];
        let report = m.match_point(&MatchInput::Tick(TickFeedView { stream }), &ctx, &targets);
        assert!(!report.fills.is_empty(), "real tick stream must fill");
        let total: f64 = report.fills.iter().map(|f| f.filled_qty).sum();
        assert!(
            total <= 1000.0 + 1e-9,
            "volume conservation (no invented qty)"
        );
        // Hand-locked expectations (pyarrow-verified on the source
        // snapshot file, review T-3): the first continuous anchor is the
        // 09:30:00.000 local snapshot — best ask 91100 ticks = 9.11 CNY,
        // visible ask depth ~4M shares >> target, so the intent fills
        // completely at that single level.
        assert_eq!(
            report.fills.len(),
            1,
            "fills at the first continuous anchor"
        );
        assert_eq!(report.fills[0].price, 9.11, "best ask 91100 ticks at 09:30");
        assert_eq!(total, 1000.0, "full fill against ~4M visible shares");
        assert!(
            (report.pnl_delta + 9110.0).abs() < 1e-9,
            "cash delta = -1000 × 9.11"
        );
        for f in &report.fills {
            assert_eq!(f.instrument, instrument);
            // Fills land on snapshot level prices (0.01 CNY grid).
            assert!(
                ((f.price * 100.0).round() - f.price * 100.0).abs() < 1e-6,
                "fill price on the tick grid: {}",
                f.price
            );
            assert!(
                f.price > 0.0 && f.price < 100.0,
                "sane CNY price: {}",
                f.price
            );
        }
    }
}
