//! Canonical execution value types and tiered real-account snapshot contracts.

pub mod account_snapshot;
pub mod exec;

pub use account_snapshot::{AccountSnapshotError, PositionTier, TieredAccountSnapshot};
pub use exec::{
    BacktestReport, ExecEventId, Fill, FillStatus, OrderId, OrderSide, PartialReason, RejectReason,
    TradableState,
};
