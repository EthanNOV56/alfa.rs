//! Pure zero-I/O intraday L1/L2 depth-snapshot and L2/L3 Market-By-Order (MBO)
//! deterministic price-time FIFO `LimitOrderBook` matching engine (ADR-015).
//!
//! Strictly zero Arrow, zero Parquet, zero `alfars-data`, zero `std::fs`, zero `unsafe`,
//! and zero production panics/unwraps.

mod index;
mod lob;
mod replay;
mod types;

pub use index::{
    BookSide, IntradayMatchIndex, IntradayMatchMode, MboEvent, MboEventType, PriceLevel,
    SnapshotBookEvent,
};
pub use replay::{
    execute_intraday_rebalance_step, execute_intraday_rebalance_step_with_options,
    run_intraday_replay,
};
pub use types::{
    IntradayDayExecutionRequest, IntradayDayExecutionResult, IntradayExecutionAttribution,
    IntradayReplayConfig, IntradayReplayResult, IntradayStepOptions, merge_attribution,
};
