//! Shared execution declaration DTOs (matching & serial-matrix models).

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum ExecError {
    InvalidTarget,
    UnknownOrder,
    UnknownAccount,
    CutoffViolation,
    IdempotencyConflict,
    Venue,
    InsufficientFunds,
    InsufficientPosition,
    ResourceLimit(String),
    UnsupportedFormat(String),
    OwnerMismatch(String),
    InvalidCost(String),
    Internal(String),
}

impl fmt::Display for ExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExecError::InvalidTarget => write!(f, "invalid target"),
            ExecError::UnknownOrder => write!(f, "unknown order"),
            ExecError::UnknownAccount => write!(f, "unknown account"),
            ExecError::CutoffViolation => write!(f, "cutoff violation"),
            ExecError::IdempotencyConflict => write!(f, "idempotency conflict"),
            ExecError::Venue => write!(f, "venue error"),
            ExecError::InsufficientFunds => write!(f, "insufficient funds"),
            ExecError::InsufficientPosition => write!(f, "insufficient position"),
            ExecError::ResourceLimit(msg) => write!(f, "executor resource limit: {msg}"),
            ExecError::UnsupportedFormat(msg) => write!(f, "unsupported executor format: {msg}"),
            ExecError::OwnerMismatch(msg) => write!(f, "executor owner mismatch: {msg}"),
            ExecError::InvalidCost(msg) => write!(f, "invalid execution cost: {msg}"),
            ExecError::Internal(msg) => write!(f, "internal executor error: {msg}"),
        }
    }
}

impl std::error::Error for ExecError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MatchMode {
    Bar,
    TickLob,
    Live,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ParticipationDecl {
    Unlimited,
    Clamp { max_ratio: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum LimitMoveDecl {
    Enabled,
    Disabled,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum AuctionDecl {
    Exclude,
    Include { phases: Vec<AuctionPhase> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AuctionPhase {
    OpenAuction,
    CloseAuction,
    ReopenAuction,
    AfterHours,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ReopeningDecl {
    ContinuousFromFirstTrade,
    ReopenAuction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ZeroSharePolicy {
    Allow,
    Reject,
    RoundToBoardLot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TriggerSemanticsDecl {
    pub trigger_separate_from_fill: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DeadlinePolicy {
    Carry,
    Cancel,
    Downgrade,
    Expire,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum QueueingDecl {
    ProRata,
    Fifo,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CrossBookDecl {
    Allowed,
    Reject,
    SelfCrossGuard,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum BarPathDecl {
    IntraBar,
    BarClose,
    DeclaredPath { segments: Vec<BarSegment> },
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BarSegment {
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BlockBasketDecl {
    Isolated,
    BasketNet,
    Exclude,
}

/// Exchange-local wall-clock time-of-day in milliseconds (`executor::matching::LocalTimeOfDay`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct MatchingLocalTimeOfDay(pub u32);

impl MatchingLocalTimeOfDay {
    pub const MAX_MS_OF_DAY: u32 = 86_399_999;

    pub fn from_hms(h: u32, m: u32, s: u32) -> Self {
        let ms = (h * 3600 + m * 60 + s) * 1000;
        assert!(ms <= Self::MAX_MS_OF_DAY, "LocalTimeOfDay out of range");
        Self(ms)
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SessionDecl {
    pub market: String,
    pub continuous: Vec<(MatchingLocalTimeOfDay, MatchingLocalTimeOfDay)>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MatchingDecl {
    pub mode: MatchMode,
    pub participation: ParticipationDecl,
    pub limit_move: LimitMoveDecl,
    pub auction_inclusion: AuctionDecl,
    pub reopening_assumption: ReopeningDecl,
    pub zero_share_policy: ZeroSharePolicy,
    pub trigger_semantics: TriggerSemanticsDecl,
    pub deadline_policy: DeadlinePolicy,
    pub queueing: QueueingDecl,
    pub cross_book: CrossBookDecl,
    pub bar_path: BarPathDecl,
    pub block_basket: BlockBasketDecl,
    pub sessions: SessionDecl,
}

impl MatchingDecl {
    pub fn default_bar() -> Self {
        Self {
            mode: MatchMode::Bar,
            participation: ParticipationDecl::Unlimited,
            limit_move: LimitMoveDecl::Disabled,
            auction_inclusion: AuctionDecl::Exclude,
            reopening_assumption: ReopeningDecl::ContinuousFromFirstTrade,
            zero_share_policy: ZeroSharePolicy::Allow,
            trigger_semantics: TriggerSemanticsDecl {
                trigger_separate_from_fill: true,
            },
            deadline_policy: DeadlinePolicy::Carry,
            queueing: QueueingDecl::None,
            cross_book: CrossBookDecl::Reject,
            bar_path: BarPathDecl::BarClose,
            block_basket: BlockBasketDecl::Exclude,
            sessions: SessionDecl {
                market: "CN".to_string(),
                continuous: vec![],
            },
        }
    }
}

/// Local time of day as a day fraction in [0, 1] (`executor::serial_matrix::LocalTimeOfDay`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SerialLocalTimeOfDay(pub f64);

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ExecutionBenchmark {
    CanonicalDailyVwap,
    Open,
    Close,
    Vwap {
        start: SerialLocalTimeOfDay,
        end: SerialLocalTimeOfDay,
    },
    Twap {
        start: SerialLocalTimeOfDay,
        end: SerialLocalTimeOfDay,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SizingPolicy {
    FixedAtDecision,
    ContinuousSizing,
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OrderExecutionModel {
    pub benchmark: ExecutionBenchmark,
    pub sizing: SizingPolicy,
}

impl OrderExecutionModel {
    pub fn validate(&self) -> Result<(), ExecError> {
        if let ExecutionBenchmark::Vwap { start, end } | ExecutionBenchmark::Twap { start, end } =
            self.benchmark
        {
            for (name, v) in [("start", start.0), ("end", end.0)] {
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix: Vwap/Twap window {name} must be a finite day fraction in [0, 1] (got {v})"
                    )));
                }
            }
            if start.0 >= end.0 {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: Vwap/Twap window requires start < end (got {} >= {})",
                    start.0, end.0
                )));
            }
        }
        if matches!(self.sizing, SizingPolicy::ContinuousSizing)
            && matches!(
                self.benchmark,
                ExecutionBenchmark::Open | ExecutionBenchmark::Close
            )
        {
            return Err(ExecError::Internal(
                "serial_matrix: ContinuousSizing combines only with Vwap/Twap; Open/Close are point-in-time auction events and their realized price is forbidden as sizing price (E-2/E-12)".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BacktestReport {
    #[serde(deserialize_with = "crate::resource::deserialize_vec")]
    pub dates: Vec<crate::temporal::TradingDate>,
    pub annualized_return: f64,
    pub sharpe_ratio: f64,
    pub max_drawdown: f64,
    pub turnover: f64,
    pub weight_turnover: f64,
    pub win_rate: f64,
    pub calmar_ratio: f64,
    pub periods_per_year: f64,
}
