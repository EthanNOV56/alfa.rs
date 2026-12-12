//! L3 Arrow/Parquet loader and `LabError` boundary adapter for intraday L1/L2
//! snapshot and L2/L3 MBO (LOB) matching (`AF-108`, ADR-015 Stage 2).
//!
//! Pure matching DTOs, `IntradayMatchIndex`, snapshot sweep matching, FIFO MBO
//! `LimitOrderBook`, fill trimming, two-leg futures roll, and multi-day replay
//! live authoritatively in L2 `alfars-executor::intraday`.

mod parse;
mod replay;

pub use alfars_executor::{
    BookSide, IntradayDayExecutionRequest, IntradayDayExecutionResult,
    IntradayExecutionAttribution, IntradayMatchIndex, IntradayMatchMode, IntradayReplayConfig,
    IntradayReplayResult, IntradayStepOptions, MboEvent, MboEventType, PriceLevel,
    SnapshotBookEvent, merge_attribution,
};
pub use replay::{
    execute_intraday_rebalance_step, execute_intraday_rebalance_step_with_options,
    load_intraday_match_index,
};
