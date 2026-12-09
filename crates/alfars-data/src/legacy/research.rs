//! Policy-quarantined L2/L3 research, mining, A-share screening/announcement,
//! and Tushare lock-coordination modules (ADR-008 Stage 1c / Stage 3).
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

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use alfars_core::time::{DateRange, Timestamp, TradingDate, VisibilityCtx};

use crate::{AssembledDataEnv, DataError, InstrumentId, Panel, Pool};

pub use backup_listings::publish as publish_backup_listing;
pub use daily_styles::{
    DailyStyleHistory, DailyStyleInput, DailyStyleObservations, DailyStyleProjection,
    DailyStyleSuspensions, ResearchBenchmarkDependencies,
};
pub use expr_corpus::{
    ExprCorpusCarrier, rebind_expr_corpus_carrier, rebind_expr_corpus_carrier_for_diagnostics,
};
pub use factor_state::{
    AdjustmentFactor, BackwardAdjustmentScale, CalendarAnnualization, CnListedSecurityScope,
    CurrencyCode, DailyCutoff, DailyTradableCell, DailyTradableState, DecimalPrice,
    DelistingEvidence, DelistingEvidenceKind, HistoricalListingDate, HistoricalListingSnapshot,
    LegacyResearchBoundCalendarExt, ListingSnapshot, MarketTradableState, ParticipationState,
    PublishedLimitCell, PublishedLimitObservation, PublishedLimitSide, PublishedLimitSnapshot,
    PublishedLimitSourceCaliber, SourceRevision, SourceVersion, StableCalendarVersion,
    StablePanelInputVersion, StablePanelVersion, StablePriceBasis, StableUniverseVersion,
    StateBenchmark, TerminalEvidenceSource, TerminalEvidenceUnavailableReason, VersionedPanelInput,
    daily_listing_dates, daily_tradable_state_native_bound, inspect_daily_execution_coverage,
    is_delisted_on,
};
pub use label_evidence::{FactorLabelEvidence, LabelCaliber, LabelMissingReason, LabelPanel};
pub use lake_lock::{FetchLock, FetchLocks, FetchState, LegacyResearchTushareSourceExt};
pub use legacy_industry::{
    RETIRED_L2_CODES as LEGACY_RETIRED_L2_CODES, extend_codes as extend_legacy_industry_codes,
};
pub use mining_snapshot::{
    MiningDataMemberReader, MiningDataSnapshotId, MiningDataSnapshotManifest,
    MiningDataSnapshotMember, MiningDataSnapshotRequest, MiningDateImage, MiningDateImageRole,
    MiningPortableDatasetDecl, MiningPortableDatasetDecoder, MiningPortablePhase,
    MiningSnapshotMemberSource, MiningTaskDataView, TUSHARE_HIVE_DAILY_DATASET_SHA256,
    TUSHARE_HIVE_DAILY_MAPPING_SHA256, TUSHARE_HIVE_DAILY_SCHEMA_SHA256,
};
pub use pit_neutral_snapshots::{
    BenchmarkUniverseSnapshot, BenchmarkWeightSnapshot, DailyReturnSnapshot,
    IndustryMembershipSnapshot, LegacyResearchPoolExt, PitSourceIdentity,
};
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

/// Quarantined research extension trait on [`AssembledDataEnv`] (ADR-008 Stage 3).
///
/// Decouples vertical research, factor-coverage, mining-snapshot, universe, and
/// A-share announcement methods from the core `AssembledDataEnv` definition so
/// every legacy research call site is explicit and mechanically auditable.
pub trait LegacyResearchEnvExt {
    fn research_benchmark_dependencies(
        &self,
        visibility: &VisibilityCtx,
        dates: &[TradingDate],
        max_task_allocation_bytes: usize,
    ) -> Result<ResearchBenchmarkDependencies, DataError>;

    #[allow(clippy::too_many_arguments)]
    fn daily_style_history<'a>(
        &'a mut self,
        pool: &'a Pool,
        visibility: &VisibilityCtx,
        universe: &universe::UniverseDefinition,
        times: &[Timestamp],
        history_sessions: usize,
        verified_suspensions: bool,
        cap: usize,
    ) -> Result<DailyStyleHistory<'a>, DataError>;

    #[allow(clippy::too_many_arguments)]
    fn daily_style_projection_history<'a>(
        &'a mut self,
        pool: &'a Pool,
        visibility: &VisibilityCtx,
        universe: &universe::UniverseDefinition,
        times: &[Timestamp],
        history_sessions: usize,
        dependencies: &[InstrumentId],
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleHistory<'a>, DataError>;

    fn daily_style_suspensions(
        &self,
        source: &str,
        dates: &[TradingDate],
        symbols: &[String],
        as_of: Timestamp,
        cap: usize,
    ) -> Result<DailyStyleSuspensions, DataError>;

    #[allow(clippy::too_many_arguments)]
    fn daily_style_input(
        &mut self,
        pool: &Pool,
        visibility: &VisibilityCtx,
        universe: &universe::UniverseDefinition,
        at: Timestamp,
        history_sessions: usize,
        verified_suspensions: bool,
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleInput, DataError>;

    fn bind_expr_corpus_symbol_authority(
        &mut self,
        authority: &[(String, u64)],
    ) -> Result<(), DataError>;

    fn daily_factor_coverage(
        &self,
        universe: &universe::UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        max_allocation_bytes: u64,
    ) -> Result<factor_coverage::DailyFactorCoverage, DataError>;

    fn daily_factor_coverage_as_of(
        &self,
        universe: &universe::UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        cap: u64,
        as_of: Timestamp,
    ) -> Result<factor_coverage::DailyFactorCoverage, DataError>;

    fn daily_factor_coverage_with_lease(
        &self,
        universe: &universe::UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        cap: u64,
        as_of: Timestamp,
    ) -> Result<(factor_coverage::DailyFactorCoverage, FetchLock), DataError>;

    fn verify_daily_factor_coverage(
        &self,
        expected: &factor_coverage::DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        max_allocation_bytes: u64,
    ) -> Result<(), DataError>;

    fn materialize_daily_factor_inputs(
        &mut self,
        coverage: &factor_coverage::DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        as_of: Timestamp,
        visibility: &VisibilityCtx,
        max_allocation_bytes: u64,
    ) -> Result<factor_inputs::DailyFactorInputs, DataError>;

    #[allow(clippy::too_many_arguments)]
    fn materialize_research_execution_inputs(
        &mut self,
        coverage: &factor_coverage::DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        as_of: Timestamp,
        visibility: &VisibilityCtx,
        max_allocation_bytes: u64,
        successors: &BTreeSet<String>,
    ) -> Result<factor_inputs::DailyFactorInputs, DataError>;

    #[allow(clippy::too_many_arguments)]
    fn materialize_research_execution_inputs_with_histories(
        &mut self,
        coverage: &factor_coverage::DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        as_of: Timestamp,
        visibility: &VisibilityCtx,
        max_allocation_bytes: u64,
        successors: &BTreeSet<String>,
        histories: &[&factor_coverage::DailyFactorCoverage],
    ) -> Result<factor_inputs::DailyFactorInputs, DataError>;

    fn strict_tushare_root(&self, source_name: &str) -> Result<PathBuf, DataError>;

    fn daily_state_listing_allocation(
        &self,
        version: &StablePanelVersion,
    ) -> Result<u64, DataError>;

    fn daily_tradable_state(
        &self,
        raw_benchmark: &VersionedPanelInput,
        participation: &[ParticipationState],
        state_benchmark: StateBenchmark,
        allocation_budget_bytes: u64,
    ) -> Result<DailyTradableState, DataError>;

    fn daily_tradable_state_under_lease(
        &self,
        raw_benchmark: &VersionedPanelInput,
        participation: &[ParticipationState],
        state_benchmark: StateBenchmark,
        allocation_budget_bytes: u64,
        lease: &FetchLock,
    ) -> Result<DailyTradableState, DataError>;

    fn local_mine_symbols(
        &self,
        instruments: &[InstrumentId],
        coverage: Option<&factor_coverage::DailyFactorCoverage>,
    ) -> Result<Vec<String>, DataError>;

    fn local_mine_raw_panels(
        &self,
        fields: &[String],
        universe: (
            &[InstrumentId],
            Option<&factor_coverage::DailyFactorCoverage>,
        ),
        window: DateRange,
        as_of: Timestamp,
        visibility: &VisibilityCtx,
        cap: u64,
    ) -> Result<(Panel, Panel), DataError>;

    fn mining_data_snapshot(
        &self,
        visibility: &VisibilityCtx,
        request: &MiningDataSnapshotRequest,
    ) -> Result<MiningDataSnapshotManifest, DataError>;

    fn open_mining_data_member(
        &self,
        visibility: &VisibilityCtx,
        manifest: &MiningDataSnapshotManifest,
        relative_name: &str,
        max_task_allocation_bytes: usize,
    ) -> Result<MiningDataMemberReader, DataError>;

    fn mining_task_data_view(
        &self,
        visibility: &VisibilityCtx,
        manifest: &MiningDataSnapshotManifest,
        permitted_date_images: &[MiningDateImage],
        max_task_allocation_bytes: usize,
    ) -> Result<MiningTaskDataView, DataError>;

    fn share_exchange_snapshot(
        &self,
        catalog: &str,
        visibility: &VisibilityCtx,
        allocation_budget_bytes: usize,
    ) -> Result<ShareExchangeSnapshot, DataError>;

    fn daily_share_scale(
        &self,
        raw_close: &VersionedPanelInput,
        raw_execution: &VersionedPanelInput,
        close: &VersionedPanelInput,
        execution: &VersionedPanelInput,
        allocation_budget_bytes: usize,
    ) -> Result<DailyShareScale, DataError>;

    fn termination_notice_snapshot(
        &self,
        catalog: &str,
        visibility: &VisibilityCtx,
        budget: usize,
    ) -> Result<TerminationNoticeSnapshot, DataError>;

    fn universe_lake(&self) -> Result<universe::UniverseLake, DataError>;

    fn universe_lake_as_of(
        &self,
        inclusive_as_of: Option<Timestamp>,
    ) -> Result<universe::UniverseLake, DataError>;
}

impl LegacyResearchEnvExt for AssembledDataEnv {
    fn research_benchmark_dependencies(
        &self,
        visibility: &VisibilityCtx,
        dates: &[TradingDate],
        max_task_allocation_bytes: usize,
    ) -> Result<ResearchBenchmarkDependencies, DataError> {
        <Self as daily_styles::history::DailyStyleHistoryEnvImpl>::research_benchmark_dependencies_impl(
            self,
            visibility,
            dates,
            max_task_allocation_bytes,
        )
    }

    fn daily_style_history<'a>(
        &'a mut self,
        pool: &'a Pool,
        visibility: &VisibilityCtx,
        universe: &universe::UniverseDefinition,
        times: &[Timestamp],
        history_sessions: usize,
        verified_suspensions: bool,
        cap: usize,
    ) -> Result<DailyStyleHistory<'a>, DataError> {
        <Self as daily_styles::history::DailyStyleHistoryEnvImpl>::daily_style_history_impl(
            self,
            pool,
            visibility,
            universe,
            times,
            history_sessions,
            verified_suspensions,
            cap,
        )
    }

    fn daily_style_projection_history<'a>(
        &'a mut self,
        pool: &'a Pool,
        visibility: &VisibilityCtx,
        universe: &universe::UniverseDefinition,
        times: &[Timestamp],
        history_sessions: usize,
        dependencies: &[InstrumentId],
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleHistory<'a>, DataError> {
        <Self as daily_styles::history::DailyStyleHistoryEnvImpl>::daily_style_projection_history_impl(
            self,
            pool,
            visibility,
            universe,
            times,
            history_sessions,
            dependencies,
            max_task_allocation_bytes,
        )
    }

    fn daily_style_suspensions(
        &self,
        source: &str,
        dates: &[TradingDate],
        symbols: &[String],
        as_of: Timestamp,
        cap: usize,
    ) -> Result<DailyStyleSuspensions, DataError> {
        <Self as daily_styles::DailyStylesSuspensionEnvImpl>::daily_style_suspensions_impl(
            self, source, dates, symbols, as_of, cap,
        )
    }

    fn daily_style_input(
        &mut self,
        pool: &Pool,
        visibility: &VisibilityCtx,
        universe: &universe::UniverseDefinition,
        at: Timestamp,
        history_sessions: usize,
        verified_suspensions: bool,
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleInput, DataError> {
        <Self as daily_styles::DailyStylesInputEnvImpl>::daily_style_input_impl(
            self,
            pool,
            visibility,
            universe,
            at,
            history_sessions,
            verified_suspensions,
            max_task_allocation_bytes,
        )
    }

    fn bind_expr_corpus_symbol_authority(
        &mut self,
        authority: &[(String, u64)],
    ) -> Result<(), DataError> {
        <Self as expr_corpus::ExprCorpusEnvImpl>::bind_expr_corpus_symbol_authority_impl(
            self, authority,
        )
    }

    fn daily_factor_coverage(
        &self,
        universe: &universe::UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        max_allocation_bytes: u64,
    ) -> Result<factor_coverage::DailyFactorCoverage, DataError> {
        <Self as factor_coverage::FactorCoverageEnvImpl>::daily_factor_coverage_impl(
            self,
            universe,
            required,
            window,
            max_allocation_bytes,
        )
    }

    fn daily_factor_coverage_as_of(
        &self,
        universe: &universe::UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        cap: u64,
        as_of: Timestamp,
    ) -> Result<factor_coverage::DailyFactorCoverage, DataError> {
        <Self as factor_coverage::FactorCoverageEnvImpl>::daily_factor_coverage_as_of_impl(
            self, universe, required, window, cap, as_of,
        )
    }

    fn daily_factor_coverage_with_lease(
        &self,
        universe: &universe::UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        cap: u64,
        as_of: Timestamp,
    ) -> Result<(factor_coverage::DailyFactorCoverage, FetchLock), DataError> {
        <Self as factor_coverage::FactorCoverageEnvImpl>::daily_factor_coverage_with_lease_impl(
            self, universe, required, window, cap, as_of,
        )
    }

    fn verify_daily_factor_coverage(
        &self,
        expected: &factor_coverage::DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        max_allocation_bytes: u64,
    ) -> Result<(), DataError> {
        <Self as factor_coverage::FactorCoverageEnvImpl>::verify_daily_factor_coverage_impl(
            self,
            expected,
            required,
            window,
            max_allocation_bytes,
        )
    }

    fn materialize_daily_factor_inputs(
        &mut self,
        coverage: &factor_coverage::DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        as_of: Timestamp,
        visibility: &VisibilityCtx,
        max_allocation_bytes: u64,
    ) -> Result<factor_inputs::DailyFactorInputs, DataError> {
        <Self as factor_inputs::FactorInputsEnvImpl>::materialize_daily_factor_inputs_impl(
            self,
            coverage,
            required,
            window,
            as_of,
            visibility,
            max_allocation_bytes,
        )
    }

    fn materialize_research_execution_inputs(
        &mut self,
        coverage: &factor_coverage::DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        as_of: Timestamp,
        visibility: &VisibilityCtx,
        max_allocation_bytes: u64,
        successors: &BTreeSet<String>,
    ) -> Result<factor_inputs::DailyFactorInputs, DataError> {
        <Self as factor_inputs::FactorInputsEnvImpl>::materialize_research_execution_inputs_impl(
            self,
            coverage,
            required,
            window,
            as_of,
            visibility,
            max_allocation_bytes,
            successors,
        )
    }

    fn materialize_research_execution_inputs_with_histories(
        &mut self,
        coverage: &factor_coverage::DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        as_of: Timestamp,
        visibility: &VisibilityCtx,
        max_allocation_bytes: u64,
        successors: &BTreeSet<String>,
        histories: &[&factor_coverage::DailyFactorCoverage],
    ) -> Result<factor_inputs::DailyFactorInputs, DataError> {
        <Self as factor_inputs::FactorInputsEnvImpl>::materialize_research_execution_inputs_with_histories_impl(
            self,
            coverage,
            required,
            window,
            as_of,
            visibility,
            max_allocation_bytes,
            successors,
            histories,
        )
    }

    fn strict_tushare_root(&self, source_name: &str) -> Result<PathBuf, DataError> {
        <Self as factor_state::FactorStateEnvImpl>::strict_tushare_root_impl(self, source_name)
    }

    fn daily_state_listing_allocation(
        &self,
        version: &StablePanelVersion,
    ) -> Result<u64, DataError> {
        <Self as factor_state::FactorStateEnvImpl>::daily_state_listing_allocation_impl(
            self, version,
        )
    }

    fn daily_tradable_state(
        &self,
        raw_benchmark: &VersionedPanelInput,
        participation: &[ParticipationState],
        state_benchmark: StateBenchmark,
        allocation_budget_bytes: u64,
    ) -> Result<DailyTradableState, DataError> {
        <Self as factor_state::FactorStateEnvImpl>::daily_tradable_state_impl(
            self,
            raw_benchmark,
            participation,
            state_benchmark,
            allocation_budget_bytes,
        )
    }

    fn daily_tradable_state_under_lease(
        &self,
        raw_benchmark: &VersionedPanelInput,
        participation: &[ParticipationState],
        state_benchmark: StateBenchmark,
        allocation_budget_bytes: u64,
        lease: &FetchLock,
    ) -> Result<DailyTradableState, DataError> {
        <Self as factor_state::FactorStateEnvImpl>::daily_tradable_state_under_lease_impl(
            self,
            raw_benchmark,
            participation,
            state_benchmark,
            allocation_budget_bytes,
            lease,
        )
    }

    fn local_mine_symbols(
        &self,
        instruments: &[InstrumentId],
        coverage: Option<&factor_coverage::DailyFactorCoverage>,
    ) -> Result<Vec<String>, DataError> {
        <Self as local_mine_inputs::LocalMineInputsEnvImpl>::local_mine_symbols_impl(
            self,
            instruments,
            coverage,
        )
    }

    fn local_mine_raw_panels(
        &self,
        fields: &[String],
        universe: (
            &[InstrumentId],
            Option<&factor_coverage::DailyFactorCoverage>,
        ),
        window: DateRange,
        as_of: Timestamp,
        visibility: &VisibilityCtx,
        cap: u64,
    ) -> Result<(Panel, Panel), DataError> {
        <Self as local_mine_inputs::LocalMineInputsEnvImpl>::local_mine_raw_panels_impl(
            self, fields, universe, window, as_of, visibility, cap,
        )
    }

    fn mining_data_snapshot(
        &self,
        visibility: &VisibilityCtx,
        request: &MiningDataSnapshotRequest,
    ) -> Result<MiningDataSnapshotManifest, DataError> {
        <Self as mining_snapshot::MiningSnapshotEnvImpl>::mining_data_snapshot_impl(
            self, visibility, request,
        )
    }

    fn open_mining_data_member(
        &self,
        visibility: &VisibilityCtx,
        manifest: &MiningDataSnapshotManifest,
        relative_name: &str,
        max_task_allocation_bytes: usize,
    ) -> Result<MiningDataMemberReader, DataError> {
        <Self as mining_snapshot::MiningSnapshotEnvImpl>::open_mining_data_member_impl(
            self,
            visibility,
            manifest,
            relative_name,
            max_task_allocation_bytes,
        )
    }

    fn mining_task_data_view(
        &self,
        visibility: &VisibilityCtx,
        manifest: &MiningDataSnapshotManifest,
        permitted_date_images: &[MiningDateImage],
        max_task_allocation_bytes: usize,
    ) -> Result<MiningTaskDataView, DataError> {
        <Self as mining_snapshot::MiningSnapshotEnvImpl>::mining_task_data_view_impl(
            self,
            visibility,
            manifest,
            permitted_date_images,
            max_task_allocation_bytes,
        )
    }

    fn share_exchange_snapshot(
        &self,
        catalog: &str,
        visibility: &VisibilityCtx,
        allocation_budget_bytes: usize,
    ) -> Result<ShareExchangeSnapshot, DataError> {
        <Self as share_exchange::ShareExchangeEnvImpl>::share_exchange_snapshot_impl(
            self,
            catalog,
            visibility,
            allocation_budget_bytes,
        )
    }

    fn daily_share_scale(
        &self,
        raw_close: &VersionedPanelInput,
        raw_execution: &VersionedPanelInput,
        close: &VersionedPanelInput,
        execution: &VersionedPanelInput,
        allocation_budget_bytes: usize,
    ) -> Result<DailyShareScale, DataError> {
        <Self as share_scale::ShareScaleEnvImpl>::daily_share_scale_impl(
            self,
            raw_close,
            raw_execution,
            close,
            execution,
            allocation_budget_bytes,
        )
    }

    fn termination_notice_snapshot(
        &self,
        catalog: &str,
        visibility: &VisibilityCtx,
        budget: usize,
    ) -> Result<TerminationNoticeSnapshot, DataError> {
        <Self as termination_notice::TerminationNoticeEnvImpl>::termination_notice_snapshot_impl(
            self, catalog, visibility, budget,
        )
    }

    fn universe_lake(&self) -> Result<universe::UniverseLake, DataError> {
        <Self as universe::UniverseEnvImpl>::universe_lake_impl(self)
    }

    fn universe_lake_as_of(
        &self,
        inclusive_as_of: Option<Timestamp>,
    ) -> Result<universe::UniverseLake, DataError> {
        <Self as universe::UniverseEnvImpl>::universe_lake_as_of_impl(self, inclusive_as_of)
    }
}
