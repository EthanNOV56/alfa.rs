//! Multi-table and cross-frequency Point-in-Time alignment onto a primary
//! `(symbol, date)` axis.
//!
//! Single-panel completed-period calendar resampling (`1D -> 1W/1M/1Q`) belongs
//! exclusively to L2 `alfars-expr::calendar_resample` (ADR-008).

pub(crate) mod common;
pub mod joins;
mod joins_dense;
mod joins_event;
mod joins_ext;
mod joins_futures;
mod joins_intraday;
mod joins_options;
pub(crate) mod pit_kernels;
pub mod quarterly;

pub use joins::execute_joins;
pub use joins_futures::parse_contract_expiry_date;
