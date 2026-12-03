//! Tushare fetch capability — tool surface (not part of the data contract
//! surface; mirrors `src/data/migrate`'s tool-surface role).
//!
//! Covers universe/market/fina/events/tradability/margin/index/macro groups with
//! immutable raw responses, PIT-first source columns, anti-survivorship loops, checkpoint-resume,
//! rate-limit ~460 calls/min, retry with backoff, failures logged and
//! re-attempted. Products live under the configured save dir:
//! `raw/<table>/observed_date=<date>/*.json.lz4` (source response),
//! `hive/<table>/<key>=<value>/<value>.parquet` (latest derived view) and immutable
//! `pit/<table>/.../observed_at=<timestamp>/data.parquet` observations, plus
//! `_fetch_state.json` / `_failures.log` / `_fetch.lock`.

pub mod client;
pub mod config;
pub mod fetch;
pub mod health;
pub mod hive;
pub mod logging;
pub mod pit_contracts;
pub mod source;
pub mod state;
pub mod table;

pub use client::{TushareClient, TushareError};
pub use config::TushareConfig;
pub use fetch::{RunOptions, resolve_names, run_target};
pub use health::run_health;
pub use hive::PitSnapshot;
pub use pit_contracts::{
    FUND_NAV_T1_REQUIRED_COLS, OPT_CONTRACT_ADJ_OPTIONAL_COLS, OPT_CONTRACT_ADJ_REQUIRED_COLS,
    fund_nav_t1_asof_join, opt_contract_adj_asof_join, validate_fund_nav_t1_columns,
    validate_opt_contract_adj_columns,
};
pub use source::{TushareHiveSource, TushareProduct, derive_call_last_trading_date};
pub use state::{FetchLock, FetchState};

use anyhow::Result;
use std::path::PathBuf;

/// Unified point-in-time query for a full product or one Hive partition.
#[derive(Debug, Clone)]
pub struct PitQuery {
    table: String,
    logical: PathBuf,
    cutoff: String,
}

impl PitQuery {
    /// Query a whole-table product as observed at a compact UTC cutoff
    /// (`YYYYMMDDTHHMMSSfffffffffZ`).
    pub fn full(table: &str, cutoff: &str) -> Result<PitQuery> {
        Ok(PitQuery {
            table: table.to_string(),
            logical: hive::full_logical_path(table)?,
            cutoff: cutoff.to_string(),
        })
    }

    /// Query one partition as observed at a compact UTC cutoff
    /// (`YYYYMMDDTHHMMSSfffffffffZ`).
    pub fn partition(table: &str, key: &str, value: &str, cutoff: &str) -> Result<PitQuery> {
        hive::validate_path_component("PIT table", table)?;
        Ok(PitQuery {
            table: table.to_string(),
            logical: hive::partition_logical_path(key, value)?,
            cutoff: cutoff.to_string(),
        })
    }

    /// Query one checkpoint-backed unit, currently used by classification
    /// tables that do not yet expose a regular Hive partition key.
    pub fn checkpoint(table: &str, unit: &str, cutoff: &str) -> Result<PitQuery> {
        hive::validate_path_component("PIT table", table)?;
        Ok(PitQuery {
            table: table.to_string(),
            logical: hive::checkpoint_logical_path(unit)?,
            cutoff: cutoff.to_string(),
        })
    }

    /// Execute the as-of query through the configured Tushare data store.
    pub fn run(&self, cfg: &TushareConfig) -> Result<Option<PitSnapshot>> {
        hive::read_pit_as_of(&cfg.pit_dir(), &self.table, &self.logical, &self.cutoff)
    }
}
