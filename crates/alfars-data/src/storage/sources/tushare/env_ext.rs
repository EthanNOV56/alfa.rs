//! Clean core inherent Tushare-lake and portable mining methods on
//! [`AssembledDataEnv`] (promoted from legacy `LegacyResearchEnvExt` in ADR-024 Stage 1).

use std::path::PathBuf;

use alfars_core::time::{Timestamp, VisibilityCtx};

use super::daily_style_history::{DailyStyleHistory, daily_style_history_impl};
use super::daily_styles::{DailyStyleInput, daily_style_input_impl};
use super::factor_state::{
    DailyTradableState, FactorStateEnvImpl, ParticipationState, StateBenchmark, VersionedPanelInput,
};
use super::mining_snapshot::{
    MiningDataMemberReader, MiningDataSnapshotManifest, MiningDataSnapshotRequest, MiningDateImage,
    MiningSnapshotEnvImpl, MiningTaskDataView,
};
use super::universe::{UniverseDefinition, UniverseEnvImpl, UniverseLake};
use crate::{AssembledDataEnv, DataError, Pool};

impl AssembledDataEnv {
    /// Resolve the configured Tushare lake root for `source_name`, failing closed if absent.
    pub fn strict_tushare_root(&self, source_name: &str) -> Result<PathBuf, DataError> {
        <Self as FactorStateEnvImpl>::strict_tushare_root_impl(self, source_name)
    }

    /// Open a configured [`UniverseLake`] bound to this environment's calendar source and
    /// optional inclusive `as_of` security-code-history cutoff.
    pub fn universe_lake_as_of(
        &self,
        inclusive_as_of: Option<Timestamp>,
    ) -> Result<UniverseLake, DataError> {
        <Self as UniverseEnvImpl>::universe_lake_as_of_impl(self, inclusive_as_of)
    }

    /// Materialize the CN daily tradability state from the configured Tushare lake.
    pub fn daily_tradable_state(
        &self,
        raw_benchmark: &VersionedPanelInput,
        participation: &[ParticipationState],
        state_benchmark: StateBenchmark,
        allocation_budget_bytes: u64,
    ) -> Result<DailyTradableState, DataError> {
        <Self as FactorStateEnvImpl>::daily_tradable_state_impl(
            self,
            raw_benchmark,
            participation,
            state_benchmark,
            allocation_budget_bytes,
        )
    }

    /// Acquire bounded single-date daily style inputs for Barra/CN risk descriptor computation.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the explicit pool, visibility, universe, rebalance time, history window, suspension policy, and memory budget contract"
    )]
    pub fn daily_style_input(
        &mut self,
        pool: &Pool,
        visibility: &VisibilityCtx,
        universe: &UniverseDefinition,
        at: Timestamp,
        history_sessions: usize,
        verified_suspensions: bool,
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleInput, DataError> {
        daily_style_input_impl(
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

    /// Acquire a leased multi-date daily style history handle for sequential date projections.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the explicit pool, visibility, universe, rebalance times, history window, suspension policy, and memory budget contract"
    )]
    pub fn daily_style_history<'a>(
        &'a mut self,
        pool: &'a Pool,
        visibility: &VisibilityCtx,
        universe: &UniverseDefinition,
        times: &[Timestamp],
        history_sessions: usize,
        verified_suspensions: bool,
        cap: usize,
    ) -> Result<DailyStyleHistory<'a>, DataError> {
        daily_style_history_impl(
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

    /// Build a content-addressed portable mining snapshot manifest over the Tushare lake.
    pub fn mining_data_snapshot(
        &self,
        visibility: &VisibilityCtx,
        request: &MiningDataSnapshotRequest,
    ) -> Result<MiningDataSnapshotManifest, DataError> {
        <Self as MiningSnapshotEnvImpl>::mining_data_snapshot_impl(self, visibility, request)
    }

    /// Open a verified, size- and hash-checked reader for a single snapshot member file.
    pub fn open_mining_data_member(
        &self,
        visibility: &VisibilityCtx,
        manifest: &MiningDataSnapshotManifest,
        relative_name: &str,
        max_task_allocation_bytes: usize,
    ) -> Result<MiningDataMemberReader, DataError> {
        <Self as MiningSnapshotEnvImpl>::open_mining_data_member_impl(
            self,
            visibility,
            manifest,
            relative_name,
            max_task_allocation_bytes,
        )
    }

    /// Construct a verified portable task data view restricted strictly to `permitted_date_images`.
    pub fn mining_task_data_view(
        &self,
        visibility: &VisibilityCtx,
        manifest: &MiningDataSnapshotManifest,
        permitted_date_images: &[MiningDateImage],
        max_task_allocation_bytes: usize,
    ) -> Result<MiningTaskDataView, DataError> {
        <Self as MiningSnapshotEnvImpl>::mining_task_data_view_impl(
            self,
            visibility,
            manifest,
            permitted_date_images,
            max_task_allocation_bytes,
        )
    }
}
