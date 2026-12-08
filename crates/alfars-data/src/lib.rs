#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::panic))]

// Point-in-Time data layer: declarative DataSpec, native Arrow/Parquet IO,
// backward AsOf/fundamental joins, and canonical PanelCore.

mod archive;
mod canonical;
mod code_change_catalog;
pub use code_change_catalog::CodeChangeCatalog;
mod config;
pub mod dataspec;
pub mod dense_panel;
mod feed;
mod gateway;
pub mod legacy;
mod master;
mod panel;
pub use panel::{
    is_cumulative_adjusted_field, raw_escape_hatch_physical_field, required_physical_input_fields,
};
pub mod parquet_filter;
pub mod pit_joins;
mod pool;
pub mod prices;
pub mod quarterly;
mod registry;
pub mod sources;
mod store;
#[cfg(any(test, feature = "test-support"))]
pub mod testkit;
#[cfg(test)]
mod tests;
/// Read-side Tushare Hive/PIT source adapter.
/// Write-side fetchers, rate-limiters, and lake migrators live in L4 `alfars-cli`.
/// The `FetchLock`/`FetchState` coordination seam lives in `legacy::research::lake_lock`.
pub mod tushare;
mod types;

// Crate-internal aliases for L0 primitives (ADR-008: zero redundant public L0 re-exports).
pub(crate) use alfars_contracts::market::missing::MissingReason;
#[allow(unused_imports)]
pub(crate) use alfars_contracts::market::prices::PriceView;
#[allow(unused_imports)]
pub(crate) use alfars_core::ids::{
    DataVersion, DatasetHandle, InstrumentId, SchemaVersion, SourceId, StorageHandle,
};
#[allow(unused_imports)]
pub(crate) use alfars_core::time::{
    CalendarChange, CalendarDay, CalendarFacts, CalendarKind, CalendarVersion, DayTag, FieldArrival,
};

pub use archive::*;
pub use canonical::*;
pub use config::*;
pub use feed::*;
pub use gateway::*;
pub use master::*;
pub use pool::*;
pub use prices::DataPool;
pub use registry::*;
pub use store::*;
pub use tushare::{
    FUND_NAV_T1_REQUIRED_COLS, OPT_CONTRACT_ADJ_OPTIONAL_COLS, OPT_CONTRACT_ADJ_REQUIRED_COLS,
    derive_call_last_trading_date, fund_nav_t1_asof_join, opt_contract_adj_asof_join,
    validate_fund_nav_t1_columns, validate_opt_contract_adj_columns,
};
pub use types::*;
