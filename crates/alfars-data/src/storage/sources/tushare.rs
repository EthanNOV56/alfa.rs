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

pub use pit_helpers::{FetchLock, PitQuery, SUSPEND_D_SUPPORT_START, default_save_dir};
