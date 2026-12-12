//! Read-side Tushare Hive/PIT source adapter.
//!
//! Per ADR-008 and ADR-022, write-side acquisition (`fetch`, `client`, `config`,
//! `health`, `logging`, `table`, write-side `state`) and lake layout migration
//! (`migrate`) live in L4 `alfars-cli` (`alfars_cli::ingest`). L1
//! `alfars_data::storage::sources::tushare` retains strictly read-side `source`,
//! `hive`, `pit_contracts`, `code_change`, and read-only `state`.

pub mod backup_listings;
pub mod code_change;
pub mod daily_style_history;
pub mod daily_styles;
mod env_ext;
pub mod factor_state;
pub mod hive;
pub mod legacy_industry;
pub mod mining_snapshot;
pub(crate) mod official_industry;
pub mod pit_contracts;
pub(crate) mod pit_helpers;
pub mod pit_neutral_snapshots;
pub mod research_index;
pub mod security_code_history;
pub mod source;
pub mod state;
pub(crate) mod style_inputs;
pub mod universe;
pub mod universe_listing;

pub use code_change::CodeChangeCatalog;
pub use daily_style_history::DailyStyleHistory;
pub use daily_styles::{
    DailyStyleInput, DailyStyleObservations, DailyStyleSuspensions, EffectiveChannel,
    effective_channel,
};
pub use factor_state::{
    DailyTradableState, MarketTradableState, ParticipationState, StablePanelVersion,
    StateBenchmark, VersionedPanelInput, daily_listing_dates,
};
pub use hive::PitSnapshot;
pub use mining_snapshot::{
    MiningDataMemberReader, MiningDataSnapshotId, MiningDataSnapshotManifest,
    MiningDataSnapshotMember, MiningDataSnapshotRequest, MiningDateImage, MiningDateImageRole,
    MiningPortableDatasetDecl, MiningPortableDatasetDecoder, MiningPortablePhase,
    MiningSnapshotMemberSource, MiningTaskDataView, TUSHARE_HIVE_DAILY_DATASET_SHA256,
    TUSHARE_HIVE_DAILY_MAPPING_SHA256, TUSHARE_HIVE_DAILY_SCHEMA_SHA256,
};
pub use pit_contracts::{
    FUND_NAV_T1_REQUIRED_COLS, OPT_CONTRACT_ADJ_OPTIONAL_COLS, OPT_CONTRACT_ADJ_REQUIRED_COLS,
    fund_nav_t1_asof_join, opt_contract_adj_asof_join, validate_fund_nav_t1_columns,
    validate_opt_contract_adj_columns,
};
pub use pit_neutral_snapshots::{
    BenchmarkUniverseSnapshot, BenchmarkWeightSnapshot, DailyReturnSnapshot,
    IndustryMembershipSnapshot, PitSourceIdentity,
};
pub use research_index::ResearchIndexClose;
pub use security_code_history::{
    SNAPSHOT_DECODE_BYTES, SNAPSHOT_OWNER_MAX_BYTES, SecurityCodeHistory,
    SecurityCodeHistoryIssuerSnapshot, SecurityCodeHistoryPairSnapshot,
    SecurityCodeHistorySnapshot,
};
pub use source::{TushareHiveSource, TushareProduct, derive_call_last_trading_date};
pub use state::{FetchState, RETIRED_SW2014_L2_CODES};

/// External anchor (`https://tushare.pro/document/2?doc_id=214`): earliest
/// registered historical date supported by `suspend_d`.
pub const SUSPEND_D_SUPPORT_START: i64 = 20000103;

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

const MAX_ROOT_CONFIG_BYTES: usize = 1024 * 1024;

/// Read-only default Tushare lake root resolution:
/// `~/.alfars/config.toml` `[paths].save_dir` > `<cwd>/.data/tushare`.
///
/// Does not load credentials, API endpoints, or `.env` secrets.
pub fn default_save_dir() -> Result<PathBuf> {
    let cand = home_dir().join(".alfars/config.toml");
    let save_dir = match crate::storage::fs_read::read_regular_nofollow_string_opt(
        &cand,
        MAX_ROOT_CONFIG_BYTES,
    ) {
        Ok(Some(text)) => {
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
        Ok(None) => None,
        Err(err) => {
            bail!("config file {} unreadable: {err}", cand.display());
        }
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
