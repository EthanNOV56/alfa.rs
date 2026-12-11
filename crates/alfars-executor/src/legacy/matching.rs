//! Quarantined bar/tick matching engine and `ExecSession` harness (ADR-015 Stage 1a).

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};

use alfars_core::ids::InstrumentId;
use alfars_core::time::{Clock, FrozenClock, Timestamp};
use alfars_data::FeedStream;
use alfars_portfolio::{TargetPosition, round_to_board_lot};

use crate::account::{Account, AccountId, AccountState};
use crate::cost::{CostConfig, CostModelId};
use crate::error::ExecError;
use crate::{
    DecisionId, ExecEventId, Fill, FillStatus, OrderId, OrderSide, PartialReason, RejectReason,
};

/// Tick precision in 1/10000 yuan (algo A-08).
pub const TICK_SCALE: i64 = 10_000;
/// Default board lot for RoundToBoardLot (A-share; declared research default).
const BOARD_LOT: f64 = 100.0;

fn price_of(tick: i64) -> f64 {
    tick as f64 / TICK_SCALE as f64
}

pub use alfars_contracts::legacy::exec_decls::{
    AuctionDecl, AuctionPhase, BarPathDecl, BarSegment, BlockBasketDecl, CrossBookDecl,
    DeadlinePolicy, LimitMoveDecl, MatchMode, MatchingDecl,
    MatchingLocalTimeOfDay as LocalTimeOfDay, ParticipationDecl, QueueingDecl, ReopeningDecl,
    SessionDecl, TriggerSemanticsDecl, ZeroSharePolicy,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ExecSessionId(pub u64);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct IdempotencyKey(pub String);

impl IdempotencyKey {
    pub fn new(key: impl Into<String>) -> Self {
        Self(key.into())
    }
}

/// Bar market input for one period (cr-044): close price + volume are the
/// explicit research/live bar assumptions; no synthetic bar is synthesized.
#[derive(Debug, Clone, Copy)]
pub struct MarketBar {
    pub price: f64,
    pub volume: f64,
}

#[derive(Debug, Clone)]
pub struct ExecSession {
    pub account: Account,
    pub matching: MatchingDecl,
    pub cost: CostModelId,
    pub cost_config: CostConfig,
    pub bars: HashMap<InstrumentId, MarketBar>,
    pub clock_seed: u64,
    pub idempotent: HashMap<IdempotencyKey, ExecReport>,
}

impl ExecSession {
    pub fn new(
        account: AccountId,
        matching: MatchingDecl,
        cost: CostModelId,
        clock: &dyn Clock,
    ) -> Self {
        let seed = clock.now().0;
        Self {
            account: Account::new(account),
            matching,
            cost,
            cost_config: CostConfig::default(),
            bars: HashMap::new(),
            clock_seed: seed,
            idempotent: HashMap::new(),
        }
    }

    /// Inject the bar market input for this session (cr-044, DEBT-048).
    pub fn inject_bars(&mut self, bars: HashMap<InstrumentId, MarketBar>) {
        self.bars = bars;
    }

    pub fn execute(
        &mut self,
        targets: &[TargetPosition],
        ctx: &ExecCtx,
    ) -> Result<ExecReport, ExecError> {
        if let Some(report) = self.idempotent.get(&ctx.idempotency_key) {
            return Ok(report.clone());
        }
        if ctx.at.0 < self.clock_seed {
            return Err(ExecError::CutoffViolation);
        }
        if self.bars.is_empty() {
            return Err(ExecError::Internal(
                "no market bars injected (inject_bars before execute; DEBT-048)".into(),
            ));
        }
        let report = execute_targets_against_bars(
            &self.matching,
            &self.cost_config,
            &mut self.account,
            targets,
            &self.bars,
            ctx.at,
            ctx.idempotency_key.clone(),
        )?;
        self.idempotent
            .insert(ctx.idempotency_key.clone(), report.clone());
        Ok(report)
    }
}

/// Shared fill/cost kernel (cr-044 core-four): the research replay and the
/// paper execution path both consume this kernel.
pub fn execute_targets_against_bars(
    matching: &MatchingDecl,
    cost_config: &CostConfig,
    account: &mut Account,
    targets: &[TargetPosition],
    bars: &HashMap<InstrumentId, MarketBar>,
    at: Timestamp,
    idempotency_key: IdempotencyKey,
) -> Result<ExecReport, ExecError> {
    let before = account.try_state_snapshot()?;
    let mut fills = Vec::new();
    let mut engine = MatchEngine::new(matching.clone());
    for t in targets {
        let current = before
            .positions
            .net_positions
            .iter()
            .find(|(i, _)| i == t.instrument())
            .map(|(_, q)| *q)
            .unwrap_or(0.0);
        let delta = t.quantity() - current;
        if delta.abs() <= 1e-12 {
            continue;
        }
        let bar = bars.get(t.instrument()).ok_or_else(|| {
            ExecError::Internal(format!(
                "no market bar for instrument {}",
                t.instrument().as_u64()
            ))
        })?;
        let side = if delta > 0.0 {
            OrderSide::Buy
        } else {
            OrderSide::Sell
        };
        let mut fill = engine.match_order(
            *t.instrument(),
            side,
            delta.abs(),
            bar.price,
            bar.volume,
            at,
        );
        if side == OrderSide::Sell {
            fill.filled_qty = -fill.filled_qty;
        }
        fill.fees = cost_config.estimate_total_cost(fill.filled_qty, bar.price);
        fills.push(fill);
    }
    let before_nav = before.nav;
    let account_after = account.apply(&fills, at)?;
    let pnl_delta = account_after.nav - before_nav;
    let total_cost: f64 = fills.iter().map(|f| f.fees).sum();
    Ok(ExecReport {
        session: ExecSession::new(
            AccountId(0),
            matching.clone(),
            CostModelId(0),
            &FrozenClock::new(at),
        ),
        at,
        fills,
        rejects: vec![],
        total_cost,
        pnl_delta,
        account_after,
        idempotency_key,
    })
}

#[derive(Debug, Clone)]
pub struct ExecCtx {
    pub session: ExecSession,
    pub at: Timestamp,
    pub decision_id: DecisionId,
    pub idempotency_key: IdempotencyKey,
    /// Declared timebase of `at` (cr-051 I-41): tick mode hard-rejects
    /// anything but `ZoneBasis::Utc`.
    pub zone: alfars_data::ZoneBasis,
}

#[derive(Debug, Clone)]
pub struct ExecReport {
    pub session: ExecSession,
    pub at: Timestamp,
    pub fills: Vec<Fill>,
    pub rejects: Vec<RejectReason>,
    pub total_cost: f64,
    pub pnl_delta: f64,
    pub account_after: AccountState,
    pub idempotency_key: IdempotencyKey,
}

pub enum MatchInput {
    Tick(TickFeedView),
}

pub struct TickFeedView {
    pub stream: FeedStream,
}

#[derive(Debug, Default)]
struct LevelBook {
    bids: BTreeMap<Reverse<i64>, i64>,
    asks: BTreeMap<i64, i64>,
    prev_close: Option<i64>,
}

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

fn snapshot_account_or_reject(account: &Account, rejects: &mut Vec<RejectReason>) -> AccountState {
    match account.try_state_snapshot() {
        Ok(state) => state,
        Err(_) => {
            rejects.push(RejectReason::Internal);
            account.state_snapshot_recover()
        }
    }
}

fn limit_move_gate(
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

pub struct MatchEngine {
    decl: MatchingDecl,
    levels: HashMap<InstrumentId, LevelBook>,
}

impl MatchEngine {
    pub fn new(decl: MatchingDecl) -> Self {
        Self {
            decl,
            levels: HashMap::new(),
        }
    }

    fn match_order(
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
        if self.decl.limit_move == LimitMoveDecl::Enabled
            && let Err(reason) =
                limit_move_gate(&self.decl.limit_move, side, side == OrderSide::Buy, false)
        {
            status = FillStatus::Rejected { reason };
            filled_qty = 0.0;
        }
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
        Fill {
            order_id: OrderId(0),
            instrument,
            filled_qty,
            price,
            fees: 0.0,
            status,
            at,
            event_id: Some(ExecEventId(0)),
        }
    }

    pub fn match_point(
        &mut self,
        input: &MatchInput,
        ctx: &ExecCtx,
        targets: &[TargetPosition],
    ) -> ExecReport {
        match input {
            MatchInput::Tick(view) => self.match_tick(view, ctx, targets),
        }
    }

    fn match_tick(
        &mut self,
        view: &TickFeedView,
        ctx: &ExecCtx,
        targets: &[TargetPosition],
    ) -> ExecReport {
        let reject_report = |reason: RejectReason| {
            let account = Account::new(AccountId(0));
            account.seed_cash(1_000_000.0);
            let session = ExecSession::new(
                AccountId(0),
                self.decl.clone(),
                CostModelId(0),
                &FrozenClock::new(ctx.at),
            );
            let mut rejects = vec![reason];
            let account_after = snapshot_account_or_reject(&account, &mut rejects);
            ExecReport {
                session,
                at: ctx.at,
                fills: vec![],
                rejects,
                total_cost: 0.0,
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
                break;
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
                }
                alfars_data::FeedEvent::Trade { tick, .. } => {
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
        let account = Account::new(AccountId(0));
        account.seed_cash(1_000_000.0 + pnl);
        let session = ExecSession::new(
            AccountId(0),
            self.decl.clone(),
            CostModelId(0),
            &FrozenClock::new(ctx.at),
        );
        let account_after = snapshot_account_or_reject(&account, &mut rejects);
        ExecReport {
            session,
            at: ctx.at,
            fills,
            rejects,
            total_cost: 0.0,
            pnl_delta: pnl,
            account_after,
            idempotency_key: ctx.idempotency_key.clone(),
        }
    }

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
                continue;
            }
            let mut allowed = *qty;
            if let ParticipationDecl::Clamp { max_ratio } = &decl.participation {
                allowed = allowed.min(visible as f64 * max_ratio);
            }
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

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::legacy::research::{BarComputeForm, MarketInput, ResearchConfig, ResearchMode};
    use alfars_core::ids::{DataVersion, DatasetHandle, SchemaVersion};
    use alfars_core::time::{Date, DateRange, TradingDate};
    use alfars_data::{ColumnSlice, FieldName};
    use alfars_portfolio::RebalancePlan;

    fn session() -> ExecSession {
        let s = ExecSession::new(
            AccountId(1),
            MatchingDecl::default_bar(),
            CostModelId(0),
            &FrozenClock::new(Timestamp(1)),
        );
        s.account.seed_cash(1_000_000.0);
        s
    }

    fn target(instrument: u64, qty: f64) -> TargetPosition {
        TargetPosition::new(
            InstrumentId::new(instrument),
            qty,
            alfars_portfolio::PositionSemantics {
                kind: alfars_portfolio::SemanticsKind::Weight,
                price_timing: alfars_portfolio::PriceTiming::PrevClose,
            },
            Timestamp::from_micros(1),
            qty,
        )
    }

    #[test]
    fn executor_report_is_sole_source_of_truth() {
        let mut s = session();
        s.inject_bars(HashMap::from([
            (
                InstrumentId::new(1),
                MarketBar {
                    price: 10.0,
                    volume: 1e9,
                },
            ),
            (
                InstrumentId::new(2),
                MarketBar {
                    price: 20.0,
                    volume: 1e9,
                },
            ),
        ]));
        s.cost_config = CostConfig::default();
        let targets = vec![target(1, 100.0), target(2, 50.0)];
        let ctx = ExecCtx {
            session: s.clone(),
            at: Timestamp(1),
            decision_id: DecisionId(1),
            idempotency_key: IdempotencyKey::new("i37"),
            zone: alfars_data::ZoneBasis::Utc,
        };
        let report = s.execute(&targets, &ctx).unwrap();
        assert_eq!(report.fills.len(), 2);
        let f1 = &report.fills[0];
        assert_eq!(f1.price, 10.0);
        assert_eq!(f1.filled_qty, 100.0);
        assert!((f1.fees - 5.05).abs() < 1e-12);
        let f2 = &report.fills[1];
        assert_eq!(f2.price, 20.0);
        assert_eq!(f2.filled_qty, 50.0);
        assert!((f2.fees - 5.05).abs() < 1e-12);
        let after = report.account_after.clone();
        assert_eq!(after.positions.net_positions.len(), 2);
        let manual_cash = 1_000_000.0 - (100.0 * 10.0 + 5.05) - (50.0 * 20.0 + 5.05);
        assert!((after.cash.cash - manual_cash).abs() < 1e-6);
        assert!((after.nav - manual_cash).abs() < 1e-6);
        assert!((report.total_cost - 10.10).abs() < 1e-12);
    }

    #[test]
    fn executor_idempotent_replay_no_double_fill() {
        let mut s = session();
        s.inject_bars(HashMap::from([(
            InstrumentId::new(1),
            MarketBar {
                price: 10.0,
                volume: 1e9,
            },
        )]));
        let targets = vec![target(1, 100.0)];
        let ctx = ExecCtx {
            session: s.clone(),
            at: Timestamp(1),
            decision_id: DecisionId(2),
            idempotency_key: IdempotencyKey::new("i38"),
            zone: alfars_data::ZoneBasis::Utc,
        };
        let r1 = s.execute(&targets, &ctx).unwrap();
        let r2 = s.execute(&targets, &ctx).unwrap();
        assert_eq!(r1.fills, r2.fills);
        assert_eq!(r1.account_after, r2.account_after);
        assert_eq!(r1.total_cost, r2.total_cost);
        assert_eq!(r1.idempotency_key, r2.idempotency_key);
        assert_eq!(r2.fills.len(), 1);
    }

    #[test]
    fn executor_never_executes_before_cutoff() {
        let mut s = session();
        let ctx = ExecCtx {
            session: s.clone(),
            at: Timestamp(0),
            decision_id: DecisionId(4),
            idempotency_key: IdempotencyKey::new("i39"),
            zone: alfars_data::ZoneBasis::Utc,
        };
        assert!(matches!(
            s.execute(&[target(1, 1.0)], &ctx),
            Err(ExecError::CutoffViolation)
        ));
    }

    #[test]
    fn research_never_more_optimistic_than_live() {
        // Synthetic in-memory fixture (offline parity test; replaces legacy local parquet reader).
        let closes = vec![9.16, 9.18, 9.21, 9.19];
        let n = closes.len();
        let rows: Vec<TradingDate> = (1..=n as u64).map(TradingDate::from_days).collect();
        let version = DataVersion {
            dataset: DatasetHandle::new(0),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "i40-synthetic".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        let slice = ColumnSlice {
            dataset: DatasetHandle::new(0),
            window: DateRange::new(Date::from_days(1), Date::from_days(n as u32)).unwrap(),
            rows,
            columns: vec![
                (FieldName::new("close"), closes.clone()),
                (FieldName::new("return"), vec![0.0; n]),
                (FieldName::new("volume"), vec![1e9; n]),
            ],
            missing: vec![
                (FieldName::new("close"), vec![None; n]),
                (FieldName::new("return"), vec![None; n]),
                (FieldName::new("volume"), vec![None; n]),
            ],
            marks: vec![],
            version,
        };
        let mut config = ResearchConfig::raw();
        config.bar_form = BarComputeForm::Faithful;
        config.capital = 1_000_000.0;
        config.range = DateRange::new(Date::from_days(1), Date::from_days(n as u32)).unwrap();
        let day1 = Timestamp::from_micros(86_400_000_000);
        let plan_target = TargetPosition::new(
            InstrumentId::new(1),
            1000.0,
            alfars_portfolio::PositionSemantics {
                kind: alfars_portfolio::SemanticsKind::Weight,
                price_timing: alfars_portfolio::PriceTiming::PrevClose,
            },
            day1,
            1000.0,
        );
        let plans = vec![RebalancePlan::new(vec![plan_target.clone()]).unwrap()];
        let research = ResearchMode::new()
            .run(&config, &MarketInput::Slice(slice), &plans)
            .unwrap();
        assert_eq!(research.fills.len(), 1);
        let rf = &research.fills[0];
        assert_eq!(rf.filled_qty, 1000.0);
        assert_eq!(rf.price, closes[0]);

        let mut live = session();
        live.cost_config = config.cost.clone();
        live.inject_bars(HashMap::from([(
            InstrumentId::new(1),
            MarketBar {
                price: closes[0],
                volume: 1e9,
            },
        )]));
        let live_ctx = ExecCtx {
            session: live.clone(),
            at: day1,
            decision_id: DecisionId(5),
            idempotency_key: IdempotencyKey::new("i40"),
            zone: alfars_data::ZoneBasis::Utc,
        };
        let lr = live.execute(&[plan_target], &live_ctx).unwrap();
        assert_eq!(lr.fills.len(), 1);
        let lf = &lr.fills[0];
        assert!((lf.price - rf.price).abs() < 1e-9);
        assert!((lf.filled_qty - rf.filled_qty).abs() < 1e-9);
        assert!((lf.fees - rf.fees).abs() < 1e-9);
        let live_nav = lr.account_after.cash.cash + 1000.0 * closes[0];
        let research_nav = research.nav[0].1;
        assert!((live_nav - research_nav).abs() < 1e-9);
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
        assert_eq!(f.filled_qty, 50.0);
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
        assert!(matches!(f.status, FillStatus::Filled));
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
        );
        ExecCtx {
            session,
            at,
            decision_id: crate::DecisionId(1),
            idempotency_key: IdempotencyKey::new("tick-test"),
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
