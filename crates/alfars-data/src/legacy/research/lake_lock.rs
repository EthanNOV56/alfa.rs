//! Stage-1 compatibility shim delegating `FetchLock` to promoted core
//! `crate::storage::sources::tushare::pit_helpers::FetchLock` (deleted in ADR-024 Stage 2).

pub use crate::storage::sources::tushare::pit_helpers::FetchLock;
pub use crate::storage::sources::tushare::state::{FetchState, get_str};

/// Quarantined research extension trait on [`TushareHiveSource`] (ADR-008 Stage 3).
pub trait LegacyResearchTushareSourceExt {
    fn bounded_observation_snapshot(
        &self,
        budget: usize,
    ) -> std::result::Result<Vec<(String, String)>, crate::DataError>;
}

impl LegacyResearchTushareSourceExt
    for crate::storage::sources::tushare::source::TushareHiveSource
{
    fn bounded_observation_snapshot(
        &self,
        budget: usize,
    ) -> std::result::Result<Vec<(String, String)>, crate::DataError> {
        let bytes = crate::storage::fs_read::read_relative_regular_nofollow(
            self.root_path(),
            "_fetch_state.json",
            budget / 16,
        )?;
        let state = FetchState::from_bytes(&bytes)
            .map_err(|error| self.source_error_msg(format!("fetch state: {error}")))?;
        self.observation_snapshot(&state).map(|rows| {
            rows.into_iter()
                .map(|(table, observed)| (table.to_string(), observed))
                .collect()
        })
    }
}
