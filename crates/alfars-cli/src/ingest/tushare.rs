//! Tushare Pro write-side acquisition, archival, Hive migration, health check,
//! and CLI logging (L4 `alfars-cli`).
//!
//! Coordinates with L1 `alfars_data::storage::sources::tushare` read-side Hive/PIT helpers and
//! `FetchLock`/`FetchState` seams.

pub mod client;
pub mod config;
pub mod fetch;
pub mod health;
pub mod hive_write;
pub mod logging;
pub mod table;

pub use client::{TushareClient, TushareError};
pub use config::TushareConfig;
pub use fetch::{RunOptions, resolve_names, run_target};
pub use health::run_health;
