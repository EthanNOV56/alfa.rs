#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::panic))]

pub mod label_evidence;
pub use label_evidence::{FactorLabelEvidence, LabelCaliber, LabelMissingReason, LabelPanel};
// Point-in-Time data layer: declarative DataSpec, Arrow/Parquet/DataFusion IO,
// backward AsOf/fundamental joins, universe masks, and canonical PanelCore.

mod account_market;
#[cfg(any(test, feature = "test-support"))]
pub use account_market::real_account_test_owners;
mod archive;
mod backup_listings;
mod canonical;
mod code_change_catalog;
pub use code_change_catalog::CodeChangeCatalog;
mod config;
pub mod daily_styles;
pub use daily_styles::DailyStyleProjection;
pub use daily_styles::ResearchBenchmarkDependencies;
pub use daily_styles::{DailyStyleInput, DailyStyleObservations};
pub mod dataspec;
pub mod dense_panel;
pub mod execution_rules;
mod expr_corpus;
#[cfg(test)]
mod expr_corpus_export_tests {
    #[test]
    fn gateway_marks_compose_to_one_full_batch_receipt() {
        super::expr_corpus::governed_gateway_mark_composition_anchor();
    }

    #[test]
    fn overlap_plan_covers_one_day_seventeen_days_and_year_boundary() {
        super::expr_corpus::governed_overlap_window_anchor();
    }

    #[test]
    fn run_root_publication_is_atomic_and_live_set_is_checked() {
        super::expr_corpus::governed_atomic_run_root_anchor();
    }
}
pub mod factor_coverage;
pub mod factor_inputs;
mod factor_state;
mod feed;
mod gateway;
#[cfg(test)]
mod golden;
mod legacy_industry;
/// CR-187: bounded real-corpus reader for the opt-in LOB assumption experiment.
pub mod lob_experiment;
pub mod lob_replay;
mod local_mine_inputs;
mod master;
/// cr-057alpha §D batch 4: parquet lake hive-layout migration tool
/// (library home of the `migrate_lake` binary; tool surface, not part of
/// the data contract surface).
pub mod migrate;
mod mining_snapshot;
#[cfg(test)]
mod named_mine_geometry;
mod official_industry;
pub mod oracle_export;
mod panel;
mod pit_neutral_snapshots;
pub use panel::{
    is_cumulative_adjusted_field, raw_escape_hatch_physical_field, required_physical_input_fields,
};
pub mod parquet_filter;
pub mod pit_joins;
mod pool;
pub mod portfolio_pricing;
pub mod prices;
pub mod quarterly;
mod registry;
// CR-179 evidence owner; configuration opt-in remains unavailable until every
// bounded research consumer carries and validates the same context.
mod security_code_history;
pub use security_code_history::SNAPSHOT_DECODE_BYTES;
pub use security_code_history::SNAPSHOT_OWNER_MAX_BYTES;
pub use security_code_history::{
    SecurityCodeHistoryIssuerSnapshot, SecurityCodeHistoryPairSnapshot, SecurityCodeHistorySnapshot,
};
mod share_exchange;
mod share_scale;
mod termination_notice;
#[cfg(any(test, feature = "test-support"))]
pub use share_scale::tests as share_scale_testkit;
pub mod sources;
mod store;
#[cfg(any(test, feature = "test-support"))]
pub mod testkit;
#[cfg(test)]
mod tests;
/// Tushare fetch capability (tool surface; not part of the data contract
/// surface). Rust home of the reviewed Python prototype behavior
/// (69951d9:scripts/tushare_fetch.py, retired): rate-limited Pro API
/// client, direct-to-hive fetch, bootstrap migration, incremental refresh
/// and health check.
pub mod tushare;
mod types;
/// cr-061: PIT universe organ — closed-vocabulary membership over the
/// Tushare lake (README §1 · E0 A3). Selectively re-exported (no glob: the
/// organ's helpers stay internal).
pub mod universe;

pub use account_market::*;
pub use alfars_core::temporal::FieldArrival;
pub use archive::*;
pub use canonical::*;
pub use config::*;
#[doc(hidden)]
pub use expr_corpus::run_expr_corpus_export_cli;
pub use expr_corpus::{
    ExprCorpusCarrier, rebind_expr_corpus_carrier, rebind_expr_corpus_carrier_for_diagnostics,
};
pub use factor_state::*;
pub use feed::*;
pub use gateway::*;
pub use master::*;
pub use mining_snapshot::*;
pub use pit_neutral_snapshots::*;
pub use pool::*;
pub use prices::{DataPool, PriceView};
pub use registry::*;
pub use share_exchange::{
    CorporateActionError, CorporateActionEvent, CorporateActionKind, ShareExchangeSnapshot,
    ShareExchangeTerms,
};
pub use share_scale::DailyShareScale;
pub use store::*;
pub use termination_notice::{TerminationNotice, TerminationNoticeSnapshot};
pub use tushare::{
    FUND_NAV_T1_REQUIRED_COLS, OPT_CONTRACT_ADJ_OPTIONAL_COLS, OPT_CONTRACT_ADJ_REQUIRED_COLS,
    derive_call_last_trading_date, fund_nav_t1_asof_join, opt_contract_adj_asof_join,
    validate_fund_nav_t1_columns, validate_opt_contract_adj_columns,
};
pub use types::*;

mod research_index;
pub use research_index::ResearchIndexClose;
