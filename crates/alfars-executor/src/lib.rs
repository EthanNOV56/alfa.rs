//! Execution simulator: target positions -> orders -> matching -> T+1 account
//! settlement, date-serial matrix screening, and intraday snapshot/LOB replay.

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod account;
pub mod account_matrix;
pub mod algo;
pub mod broker;
pub mod cost;
pub mod error;
pub mod facts;
#[cfg(feature = "gpu")]
pub mod gpu_t1;
pub mod lob;
/// Finite-source order-book replay and snapshot matching with explicit data quality.
pub mod lob_engine;
/// Explicit order-book hypotheses and diagnostic matching harness.
pub mod lob_experiment;
pub mod matching;
pub mod nav_account;
pub mod order;
pub mod portfolio_t4;
pub mod reconcile;
pub mod research;
pub mod serial_matrix;

pub use account::{
    Account, AccountId, AccountSnapshot, AccountSnapshotError, AccountState, AvailableView,
    CashBook, PositionBook, PositionLot, PositionTier, SubscriptionEligibility,
    TieredAccountSnapshot,
};
pub use account_matrix::{
    AccountBacktestDependencyEdge, AccountBacktestDependencyKind, AccountBacktestId,
    AccountBacktestRecord, AccountBacktestRequest, AccountBacktestResourcePlan,
    AccountBarBenchmark, AccountCostDecl, AccountDailySnapshot, AccountDataAuthorityDecl,
    AccountExecutionDecl, AccountFillRecord, AccountImpactDecl, AccountPreparationId,
    AccountResidualDisposition, AccountResidualEvent, AccountResidualReason, AccountValuationMark,
    AccountValuationMarkKind,
};
pub use algo::{
    AlgoKind, AlgoRuntime, AlgoSpec, DeviationPolicy, OrderFlowPlan, OrderIntent, ScheduleDecl,
    ScheduleToken, Urgency,
};
pub use broker::{
    VenueAdapter, VenueCapability, VenueContract, VenueOrderId, VenueOrderUpdate,
    VenuePreflightProbe, VenueSession,
};
pub use cost::{CostConfig, CostEstimate, CostKind, CostLineItem, CostModel, CostModelId};
pub use error::ExecError;
pub use facts::{ExecDeviationView, ExecFact, ExecFactKind, ExecFactPayload, PositionReceipt};
pub use lob::OrderBookView;
pub use matching::{
    AuctionDecl, AuctionPhase, BarPathDecl, BarSegment, BarView, BlockBasketDecl, CrossBookDecl,
    DeadlinePolicy, LimitMoveDecl, MatchEngine, MatchInput, MatchMode, MatchingDecl,
    ParticipationDecl, QueueingDecl, ReopeningDecl, TickFeedView, TriggerSemanticsDecl,
    ZeroSharePolicy,
};
pub use nav_account::{
    ContinuousSettlement, LotRoundingPolicy, LotSettlement, NavAccountConfig, NavAccountOutput,
    NavSlippageModel, compute_fill_cost, run_nav_account_closed_loop, run_nav_account_weights,
    settle_continuous_rebalance, settle_lot_rebalance_step,
};
pub use order::{
    CancelReplaceRequest, DeliveryMonthRule, ExpiryRule, InFlightView, LegGroup, Order,
    OrderDisposition, OrderId, OrderManager, OrderSide, OrderStatus, OrderType, OrderVersion,
    OvernightDisposition, PositionBasis, PositionEffect, TimeInForce, TriggerCondition,
    TriggerSpec, TriggerType,
};
pub use reconcile::{
    ExternalOperation, FailPolicy, ReconcileDiff, ReconcilePolicy, ReconcileResult, Severity,
    SyncToActualPolicy, SyncToBookPolicy,
};
pub use research::{
    BacktestReport, BarComputeForm, CapitalShortfallPolicy, CvScheme, DeterminismDecl, FoldResult,
    FoldSpec, ForwardFillPolicy, FutureFunctionDecl, MarketInput, MarketPairingDecl, RegimeSegment,
    ResearchConfig, ResearchMode, ResearchResult, UncertaintyDecl, run_cv,
};
pub use serial_matrix::{
    AdditiveBacktestReport, AdditiveMetric, AdditiveNotApplicableReason, BlockingPolicy,
    DelistingPolicy, DelistingResolution, DelistingResolutionKind, DenominatorFlag, ExecutedDelta,
    ExecutionBenchmark, ExposureFrame, ExposureValuationEvidence, FactorCostProfile, FactorLag,
    FactorWeightExecution, FixedBooksizeAdditive, LocalTimeOfDay, MatrixCostDecl, MeasurementMask,
    NoExecutionReason, OrderExecutionModel, ParticipationCaliber, ParticipationFrame,
    ParticipationUnavailableCell, ParticipationUnavailableReason, PendingShareExchangeMark,
    PositionAdjustment, PositionTrace, RebalanceSchedule, SerialBlockEvent, SerialBlockReason,
    SerialExposureDecl, SerialFactorResult, SerialInputVersions, SerialMarketInputs,
    SerialMatrixOutput, ShareExchangeEvidence, ShareExchangeKernelInputs,
    ShareExchangeKernelOutput, ShareExchangeMarkKind, ShareExchangePriceObservation,
    ShareExchangeResolution, SignedFactorWeightProvenance, SizingPolicy, TradableState,
    TradingConstraints, ValuationMarkKind, ValuationMarks, WeightRowState,
    factor_execution_declaration_fingerprint, run_serial_matrix, run_serial_matrix_share_exchange,
    serial_matrix_signed_factor, serial_matrix_signed_factor_share_exchange,
    serial_matrix_signed_factor_writeoff, serial_matrix_signed_factor_writeoff_with_cost_schedule,
    serial_matrix_signed_factor_writeoff_with_schedule,
    serial_matrix_signed_factor_writeoff_with_schedule_and_skip,
    serial_matrix_signed_general_writeoff, serial_matrix_t2, serial_matrix_t2_with_cost_schedule,
    serial_matrix_t2_with_cost_schedule_and_skip,
    serial_matrix_t2_with_cost_schedule_gross_and_skip, summarize_additive_range,
    validate_corporate_action_visibility,
};

use crate::cost::BuiltinCostModel;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Clock, FrozenClock, Timestamp};
use alfars_portfolio::TargetPosition;
use std::collections::HashMap;

pub use alfars_contracts::trading::exec::{
    ExecEventId, Fill, FillStatus, PartialReason, RejectReason,
};

pub use alfars_contracts::governance::risk_exec_facts::DecisionId;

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
#[allow(dead_code)] // DEBT-040: cost registry id reserved; consumed by cost-registry wiring (B5)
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
        _venue: Option<Box<dyn VenueAdapter>>,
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

    /// Inject the bar market input for this session (cr-044, DEBT-048):
    /// execution consumes only injected real data, never synthetic bars.
    /// Consumed by the core-four tests and the lab/e2e wiring.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn inject_bars(&mut self, bars: HashMap<InstrumentId, MarketBar>) {
        self.bars = bars;
    }

    /// Inject the cost configuration used by the shared fill/cost kernel.
    /// Consumed by the core-four tests and the lab/e2e wiring.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn set_cost_config(&mut self, config: CostConfig) {
        self.cost_config = config;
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
        // DEBT-048: market input must be injected; no synthetic bar is
        // synthesized on the production path (cr-044 core-four).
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

    pub fn receipt(&self) -> PositionReceipt {
        self.account.receipt()
    }
}

/// Shared fill/cost kernel (cr-044 core-four): the research replay and the
/// live execution path both consume this kernel, so identical inputs +
/// identical assumptions produce bitwise-identical fills/costs/NAV (I-40).
/// Fills are the sole source of truth: `account.apply(report)` derives every
/// position/cash mutation from the report fills (I-37).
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
    let cost = BuiltinCostModel {
        config: cost_config.clone(),
    };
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
        // Account settlement uses signed fills (buy positive, sell negative).
        if side == OrderSide::Sell {
            fill.filled_qty = -fill.filled_qty;
        }
        let intent = OrderIntent {
            instrument: *t.instrument(),
            qty: fill.filled_qty.abs(),
            limit_price: Some(bar.price),
            at,
            urgency: Urgency::Normal,
        };
        let est = cost.estimate(&intent, at);
        fill.fees = est.total;
        fills.push(fill);
    }
    let mut report = ExecReport {
        session: ExecSession::new(
            AccountId(0),
            matching.clone(),
            CostModelId(0),
            &FrozenClock::new(at),
            None,
        ),
        at,
        fills,
        rejects: vec![],
        metrics: ExecMetrics::default(),
        pnl_delta: 0.0,
        account_after: account.try_state_snapshot()?,
        idempotency_key,
    };
    let before_nav = before.nav;
    report.account_after = account.apply(&report)?;
    report.pnl_delta = report.account_after.nav - before_nav;
    let target_qty: f64 = report.fills.iter().map(|f| f.filled_qty.abs()).sum();
    let filled_qty: f64 = report.fills.iter().map(|f| f.filled_qty.abs()).sum();
    let total_cost: f64 = report.fills.iter().map(|f| f.fees).sum();
    report.metrics = ExecMetrics {
        target_qty,
        filled_qty,
        fill_rate: if target_qty > 0.0 {
            filled_qty / target_qty
        } else {
            0.0
        },
        total_cost,
        avg_slippage: 0.0,
        avg_latency: 0.0,
    };
    Ok(report)
}

#[derive(Debug, Clone)]
pub struct ExecCtx {
    pub session: ExecSession,
    pub at: Timestamp,
    pub decision_id: DecisionId,
    pub idempotency_key: IdempotencyKey,
    /// Declared timebase of `at` (cr-051 I-41): tick mode hard-rejects
    /// anything but `ZoneBasis::Utc` (cr-050 events are true UTC).
    pub zone: alfars_data::ZoneBasis,
}

#[derive(Debug, Clone)]
pub struct ExecReport {
    pub session: ExecSession,
    pub at: Timestamp,
    pub fills: Vec<Fill>,
    pub rejects: Vec<RejectReason>,
    pub metrics: ExecMetrics,
    pub pnl_delta: f64,
    pub account_after: AccountState,
    pub idempotency_key: IdempotencyKey,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExecMetrics {
    pub target_qty: f64,
    pub filled_qty: f64,
    pub fill_rate: f64,
    pub total_cost: f64,
    pub avg_slippage: f64,
    pub avg_latency: f64,
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::account::AccountId;
    use crate::cost::{CostConfig, CostModelId};
    use crate::matching::MatchingDecl;
    use crate::research::{BarComputeForm, MarketInput, ResearchConfig, ResearchMode};
    use alfars_core::ids::{DataVersion, DatasetHandle, SchemaVersion};
    use alfars_core::time::{Date, DateRange, FrozenClock, Timestamp, TradingDate};
    use alfars_data::{ColumnSlice, FieldName};
    use alfars_portfolio::RebalancePlan;
    use alfars_portfolio::TargetPosition;
    use parquet::file::reader::FileReader;
    use std::collections::HashMap;

    fn session() -> ExecSession {
        let s = ExecSession::new(
            AccountId(1),
            MatchingDecl::default_bar(),
            CostModelId(0),
            &FrozenClock::new(Timestamp(1)),
            None,
        );
        s.account.seed_cash(1_000_000.0);
        s
    }

    fn target(instrument: u64, qty: f64) -> TargetPosition {
        TargetPosition::new(
            alfars_core::ids::InstrumentId::new(instrument),
            qty,
            alfars_portfolio::PositionSemantics {
                kind: alfars_portfolio::SemanticsKind::Weight,
                price_timing: alfars_portfolio::PriceTiming::PrevClose,
            },
            Timestamp::from_micros(1),
            qty,
        )
    }

    fn as_f64(v: &parquet::record::Field) -> Option<f64> {
        match v {
            parquet::record::Field::Double(d) => Some(*d),
            parquet::record::Field::Float(f) => Some(*f as f64),
            parquet::record::Field::Int(i) => Some(*i as f64),
            parquet::record::Field::Long(i) => Some(*i as f64),
            _ => None,
        }
    }

    #[test]
    fn executor_report_is_sole_source_of_truth() {
        // I-37 (human-written golden, 1e-12): 2-instrument single order at bar
        // close; every position/cash mutation derives from report fills.
        let mut s = session();
        s.inject_bars(HashMap::from([
            (
                alfars_core::ids::InstrumentId::new(1),
                MarketBar {
                    price: 10.0,
                    volume: 1e9,
                },
            ),
            (
                alfars_core::ids::InstrumentId::new(2),
                MarketBar {
                    price: 20.0,
                    volume: 1e9,
                },
            ),
        ]));
        s.set_cost_config(CostConfig::default());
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
        // fee = max(1000*0.0003, 5) + 1000*0.5/10000 = 5.05
        assert!((f1.fees - 5.05).abs() < 1e-12);
        let f2 = &report.fills[1];
        assert_eq!(f2.price, 20.0);
        assert_eq!(f2.filled_qty, 50.0);
        assert!((f2.fees - 5.05).abs() < 1e-12);
        let after = report.account_after.clone();
        assert_eq!(after.positions.net_positions.len(), 2);
        let q1 = after
            .positions
            .net_positions
            .iter()
            .find(|(i, _)| *i == alfars_core::ids::InstrumentId::new(1))
            .unwrap()
            .1;
        let q2 = after
            .positions
            .net_positions
            .iter()
            .find(|(i, _)| *i == alfars_core::ids::InstrumentId::new(2))
            .unwrap()
            .1;
        assert_eq!(q1, 100.0);
        assert_eq!(q2, 50.0);
        let manual_cash = 1_000_000.0 - (100.0 * 10.0 + 5.05) - (50.0 * 20.0 + 5.05);
        assert!(
            (after.cash.cash - manual_cash).abs() < 1e-6,
            "cash {} != {}",
            after.cash.cash,
            manual_cash
        );
        assert!((after.nav - manual_cash).abs() < 1e-6);
        assert!((report.metrics.total_cost - 10.10).abs() < 1e-12);
    }

    #[test]
    fn executor_idempotent_replay_no_double_fill() {
        // I-38 (human-written): same IdempotencyKey -> identical report, no
        // new fills; replaying onto a fresh account reproduces the same state.
        let mut s = session();
        s.inject_bars(HashMap::from([(
            alfars_core::ids::InstrumentId::new(1),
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
        assert_eq!(r1.fills, r2.fills, "replay fills must be identical");
        assert_eq!(r1.account_after, r2.account_after);
        assert_eq!(r1.metrics, r2.metrics);
        assert_eq!(r1.idempotency_key, r2.idempotency_key);
        assert_eq!(r2.fills.len(), 1);
        let mut s2 = session();
        s2.inject_bars(HashMap::from([(
            alfars_core::ids::InstrumentId::new(1),
            MarketBar {
                price: 10.0,
                volume: 1e9,
            },
        )]));
        let ctx2 = ExecCtx {
            session: s2.clone(),
            at: Timestamp(1),
            decision_id: DecisionId(3),
            idempotency_key: IdempotencyKey::new("i38"),
            zone: alfars_data::ZoneBasis::Utc,
        };
        let r3 = s2.execute(&targets, &ctx2).unwrap();
        assert_eq!(r1.fills, r3.fills);
        assert_eq!(r1.account_after, r3.account_after);
        assert_eq!(r3.account_after.positions.net_positions[0].1, 100.0);
    }

    #[test]
    fn executor_never_executes_before_cutoff() {
        // I-39 (human-written): clock_seed = 1, request at 0 -> CutoffViolation
        // before any matching happens.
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
        // I-40 (real-data golden, 1e-9): identical inputs + identical
        // assumptions -> research (Faithful) and live (ExecSession) produce
        // bitwise-identical fills/cost/NAV from the shared kernel.
        let path = alfars_data::testkit::tick_root().join("20170103/000001.SZ/trades.parquet");
        // cr-057beta batch 6: hard-fail gate (cr-057alpha T-6 discipline) —
        // a missing real slice panics naming the anchor + the data source.
        let file = std::fs::File::open(&path).unwrap_or_else(|e| {
            panic!(
                "research_never_more_optimistic_than_live: real tick slice missing at {path:?}: {e} (data source: .data/tick real tick parquet tree)"
            )
        });
        let reader = parquet::file::reader::SerializedFileReader::new(file).expect("parquet open");
        let mut prices = Vec::new();
        for row in reader.get_row_iter(None).expect("row iter") {
            let row = row.expect("row");
            let cols: Vec<f64> = row
                .get_column_iter()
                .filter_map(|(_, v)| as_f64(v))
                .collect();
            if let Some(p) = cols.get(1).copied() {
                prices.push(p);
            }
        }
        assert!(
            prices.len() >= 2,
            "research_never_more_optimistic_than_live: insufficient real prices in {path:?} (data source: .data/tick real tick parquet tree)"
        );
        let n = prices.len().min(4);
        let closes: Vec<f64> = prices[..n].to_vec();
        let rows: Vec<TradingDate> = (1..=n as u64).map(TradingDate::from_days).collect();
        let version = DataVersion {
            dataset: DatasetHandle::new(0),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "i40".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        let slice = ColumnSlice {
            dataset: DatasetHandle::new(0),
            window: DateRange::new(Date::from_days(1), Date::from_days(n as u32)).unwrap(),
            rows: rows.clone(),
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
            alfars_core::ids::InstrumentId::new(1),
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
        live.set_cost_config(config.cost.clone());
        live.inject_bars(HashMap::from([(
            alfars_core::ids::InstrumentId::new(1),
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
        assert!(
            (live_nav - research_nav).abs() < 1e-9,
            "live nav {live_nav} vs research nav {research_nav}"
        );
    }
}
