//! Fetch runners: direct-to-hive date/full/index/sellside, checkpoint shard +
//! compact stock/index_weight, taxonomy-owned classify, bootstrap migrate,
//! incremental lookback window, and raw-only/sample diagnostics (ADR-022 Stage 2).

mod compact;
mod dispatch;
mod index_weight;
mod pit;
mod report_rc;
mod runners;
mod state;

pub use dispatch::{resolve_names, run_target};
pub use index_weight::{refresh_backup_listing_date, refresh_index_weight_code};
pub use state::RunOptions;

pub(crate) use pit::trade_dates_static;
pub(crate) use state::window_start_str;
