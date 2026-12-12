//! Stage-1 compatibility shim delegating to promoted core
//! `crate::storage::sources::tushare::pit_neutral_snapshots` (deleted in ADR-024 Stage 2).
pub use crate::storage::sources::tushare::pit_neutral_snapshots::*;

use alfars_core::time::{Timestamp, VisibilityCtx};

use crate::{DataError, DatasetHandle, Pool};

pub(super) fn style_projection_returns(
    input: &super::DailyStyleProjection,
    assets: &[u64],
    lookback: usize,
    minimum: usize,
    cap: usize,
) -> Result<DailyReturnSnapshot, DataError> {
    crate::storage::sources::tushare::pit_neutral_snapshots::style_returns_for_assets(
        input.observations(),
        input.fingerprint(),
        input.fingerprint(),
        input.estimated_allocation_bytes(),
        assets,
        lookback,
        minimum,
        cap,
    )
}

/// Quarantined research extension trait on [`Pool`] (Stage-1 shim; deleted in Stage 2).
pub trait LegacyResearchPoolExt {
    fn daily_simple_returns(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        universe: &BenchmarkUniverseSnapshot,
        rebalance_at: Timestamp,
        lookback_sessions: usize,
        minimum_observations: usize,
    ) -> Result<DailyReturnSnapshot, DataError>;

    #[allow(
        clippy::too_many_arguments,
        reason = "Stage-1 legacy shim mirrors core Pool::daily_simple_returns_for_axis"
    )]
    fn daily_simple_returns_for_axis(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        axis: &[u64],
        universe_fingerprint: &str,
        rebalance_at: Timestamp,
        lookback_sessions: usize,
        minimum_observations: usize,
    ) -> Result<DailyReturnSnapshot, DataError>;
}

impl LegacyResearchPoolExt for Pool {
    fn daily_simple_returns(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        universe: &BenchmarkUniverseSnapshot,
        rebalance_at: Timestamp,
        lookback_sessions: usize,
        minimum_observations: usize,
    ) -> Result<DailyReturnSnapshot, DataError> {
        Pool::daily_simple_returns(
            self,
            ctx,
            dataset,
            universe,
            rebalance_at,
            lookback_sessions,
            minimum_observations,
        )
    }

    fn daily_simple_returns_for_axis(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        axis: &[u64],
        universe_fingerprint: &str,
        rebalance_at: Timestamp,
        lookback_sessions: usize,
        minimum_observations: usize,
    ) -> Result<DailyReturnSnapshot, DataError> {
        Pool::daily_simple_returns_for_axis(
            self,
            ctx,
            dataset,
            axis,
            universe_fingerprint,
            rebalance_at,
            lookback_sessions,
            minimum_observations,
        )
    }
}
