//! Core execution fill/order value types shared across `persistence`, `data`,
//! `portfolio`, `executor`, `risk`, and `audit`.

use alfars_core::ids::InstrumentId;
use alfars_core::time::{Timestamp, TradingDate};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum TradableState {
    Normal = 0,
    Suspended = 1,
    LimitUp = 2,
    LimitDown = 3,
    OutsideParticipation = 4,
    Delisted = 5,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BacktestReport {
    pub dates: Vec<TradingDate>,
    pub annualized_return: f64,
    pub sharpe_ratio: f64,
    pub max_drawdown: f64,
    pub turnover: f64,
    pub weight_turnover: f64,
    pub win_rate: f64,
    pub calmar_ratio: f64,
    pub periods_per_year: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct OrderId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ExecEventId(pub u64);

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum OrderSide {
    Buy,
    Sell,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Fill {
    pub order_id: OrderId,
    pub instrument: InstrumentId,
    pub filled_qty: f64,
    pub price: f64,
    pub fees: f64,
    pub status: FillStatus,
    pub at: Timestamp,
    pub event_id: Option<ExecEventId>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FillStatus {
    Filled,
    Partial { reason: PartialReason },
    Rejected { reason: RejectReason },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PartialReason {
    ParticipationClamp,
    Liquidity,
    Deadline,
    PriceLimit,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RejectReason {
    CannotTrade,
    Suspended,
    LimitUpDown,
    InsufficientFunds,
    InsufficientPosition,
    Venue(String),
    Internal,
}
