//! Physical daily-bar source over the durable Tushare lake (L1).
//!
//! Thin facade over [`catalog`] and [`reader`].

mod catalog;
mod reader;

pub use catalog::{
    TushareBoundedRead, TushareHiveSource, TushareProduct, derive_call_last_trading_date,
    required_date_text,
};
#[cfg(test)]
pub use catalog::{code_history_audit_number, code_history_audit_partition_date};
#[cfg(any(test, feature = "test-support"))]
pub use reader::real_calendar_snapshot;
#[cfg(test)]
pub use reader::real_oracle_observation_times;
