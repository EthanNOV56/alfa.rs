//! Tushare Pro write-side acquisition, archival, Hive migration, health check,
//! and CLI logging (L4 `alfars-cli`).
//!
//! Coordinates with clean L1 `alfars_data::storage::sources::tushare` read-side
//! Hive/PIT helpers and read-only `FetchState` schemas.

pub mod client;
pub mod config;
pub mod fetch;
pub mod health;
pub(crate) mod hive_migrate;
pub(crate) mod hive_write;
pub mod logging;
pub mod state;
pub(crate) mod table;

pub use client::{TushareClient, TushareError};
pub use config::TushareConfig;
pub use fetch::{RunOptions, resolve_names, run_target};
pub use health::run_health;
