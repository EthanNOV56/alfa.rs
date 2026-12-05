//! Core execution fill/order value types shared across `persistence`, `data`,
//! `portfolio`, `executor`, `risk`, and `audit`.

use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;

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
