//! Policy-quarantined L2/L3 research, mining, A-share screening/announcement,
//! and Tushare lock-coordination modules (ADR-008 Stage 1c).
//!
//! Allowed external consumers are strictly bounded in `tools/policy.toml`
//! under `[architecture.legacy_quarantine]."alfars_data::legacy::research"`.

pub mod backup_listings;
pub mod daily_styles;
pub mod expr_corpus;
pub mod factor_coverage;
pub mod factor_inputs;
pub mod factor_state;
pub mod label_evidence;
pub mod lake_lock;
pub mod legacy_industry;
pub mod local_mine_inputs;
pub mod mining_snapshot;
pub mod official_industry;
pub mod oracle_export;
pub mod pit_neutral_snapshots;
pub mod research_index;
pub mod security_code_history;
pub mod share_exchange;
pub mod share_scale;
pub mod termination_notice;
/// cr-061: PIT universe organ — closed-vocabulary membership over the
/// Tushare lake (README §1 · E0 A3).
pub mod universe;

pub use backup_listings::publish as publish_backup_listing;
pub use daily_styles::{
    DailyStyleInput, DailyStyleObservations, DailyStyleProjection, ResearchBenchmarkDependencies,
};
pub use expr_corpus::{
    ExprCorpusCarrier, rebind_expr_corpus_carrier, rebind_expr_corpus_carrier_for_diagnostics,
};
pub use factor_state::*;
pub use label_evidence::{FactorLabelEvidence, LabelCaliber, LabelMissingReason, LabelPanel};
pub use lake_lock::{FetchLock, FetchLocks, FetchState};
pub use legacy_industry::{
    RETIRED_L2_CODES as LEGACY_RETIRED_L2_CODES, extend_codes as extend_legacy_industry_codes,
};
pub use mining_snapshot::*;
pub use pit_neutral_snapshots::*;
pub use research_index::ResearchIndexClose;
pub use security_code_history::{
    SNAPSHOT_DECODE_BYTES, SNAPSHOT_OWNER_MAX_BYTES, SecurityCodeHistoryIssuerSnapshot,
    SecurityCodeHistoryPairSnapshot, SecurityCodeHistorySnapshot,
};
pub use share_exchange::{
    CorporateActionError, CorporateActionEvent, CorporateActionKind, ShareExchangeSnapshot,
    ShareExchangeTerms,
};
pub use share_scale::DailyShareScale;
#[cfg(any(test, feature = "test-support"))]
pub use share_scale::tests as share_scale_testkit;
pub use termination_notice::{TerminationNotice, TerminationNoticeSnapshot};
