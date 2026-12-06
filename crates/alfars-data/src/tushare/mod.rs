//! Read-side Tushare Hive/PIT source adapter and lock/state coordination seam.
//!
//! Per ADR-008, write-side acquisition (`fetch`, `client`, `config`, `health`,
//! `logging`, `table`) and lake layout migration (`migrate`) live in L4
//! `alfars-cli` (`alfars_cli::ingest`). L1 `alfars-data::tushare` retains only:
//! - Read-side `source`, `hive`, and `pit_contracts`;
//! - The `state` (`FetchLock`/`FetchLocks`/`FetchState`) coordination seam
//!   shared between `alfars-cli` writers and L1/L3 readers.

pub mod hive;
pub mod pit_contracts;
pub mod source;
pub mod state;

pub use hive::PitSnapshot;
pub use pit_contracts::{
    FUND_NAV_T1_REQUIRED_COLS, OPT_CONTRACT_ADJ_OPTIONAL_COLS, OPT_CONTRACT_ADJ_REQUIRED_COLS,
    fund_nav_t1_asof_join, opt_contract_adj_asof_join, validate_fund_nav_t1_columns,
    validate_opt_contract_adj_columns,
};
pub use source::{TushareHiveSource, TushareProduct, derive_call_last_trading_date};
pub use state::{FetchLock, FetchState};

/// External anchor (`https://tushare.pro/document/2?doc_id=214`): earliest
/// registered historical date supported by `suspend_d`.
pub const SUSPEND_D_SUPPORT_START: i64 = 20000103;

/// Minimal write-coordination seam for L4 `alfars-cli::ingest::tushare::fetch`.
#[doc(hidden)]
pub use crate::backup_listings::publish as publish_backup_listing;
/// Minimal retired-taxonomy seam shared with L4 `alfars-cli::ingest::tushare::fetch`.
#[doc(hidden)]
pub use crate::legacy_industry::{
    RETIRED_L2_CODES as LEGACY_RETIRED_L2_CODES, extend_codes as extend_legacy_industry_codes,
};

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
struct MinimalRootConfig {
    version: u32,
    #[serde(default)]
    paths: Option<MinimalPaths>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct MinimalPaths {
    save_dir: Option<String>,
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Read-only default Tushare lake root resolution:
/// `~/.alfars/config.toml` `[paths].save_dir` > `<cwd>/.data/tushare`.
///
/// Does not load credentials, API endpoints, or `.env` secrets.
pub fn default_save_dir() -> Result<PathBuf> {
    let cand = home_dir().join(".alfars/config.toml");
    let save_dir = match std::fs::read_to_string(&cand) {
        Ok(text) => {
            let raw: MinimalRootConfig = toml::from_str(&text)
                .with_context(|| format!("config TOML parse failed for {}", cand.display()))?;
            if raw.version != 1 {
                bail!(
                    "config version {} unsupported (only version = 1)",
                    raw.version
                );
            }
            raw.paths
                .and_then(|p| p.save_dir)
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
        }
        Err(_) => None,
    };
    match save_dir {
        Some(dir) => Ok(dir),
        None => Ok(std::env::current_dir()
            .context("cannot resolve current dir for default save_dir")?
            .join(".data/tushare")),
    }
}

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

    /// Relative logical path within the table's PIT directory.
    pub fn logical_path(&self) -> &Path {
        &self.logical
    }

    /// Execute the as-of query against a Tushare lake root (`<root>/pit`).
    pub fn run(&self, root: &Path) -> Result<Option<PitSnapshot>> {
        hive::read_pit_as_of(&root.join("pit"), &self.table, &self.logical, &self.cutoff)
    }
}
