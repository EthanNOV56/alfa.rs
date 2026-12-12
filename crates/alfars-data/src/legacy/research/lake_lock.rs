//! Quarantined legacy research run-lock lease (`_fetch.lock`) and bounded
//! observation snapshot bridge.
//!
//! Read-only [`FetchState`] and typed JSON accessors live in clean L1
//! `crate::storage::sources::tushare::state` (ADR-022 Stage 2); write-side
//! per-table locking, atomic state saving, and failure logging live in L4
//! `alfars-cli`.

use anyhow::{Context, Result};
use std::path::Path;

pub use crate::storage::sources::tushare::state::{FetchState, get_str};

/// Non-blocking exclusive run lock (`_fetch.lock`) used by legacy research
/// lease callers inside `alfars-data`.
pub struct FetchLock {
    file: std::fs::File,
    root: std::path::PathBuf,
}

impl FetchLock {
    pub fn retained_allocation_bytes(&self) -> Result<usize> {
        std::mem::size_of::<Self>()
            .checked_add(self.root.capacity())
            .ok_or_else(|| anyhow::anyhow!("source lease retained allocation overflow"))
    }

    pub fn acquire(save_dir: &Path) -> Result<FetchLock> {
        Self::acquire_file(save_dir, "_fetch.lock")
    }

    fn acquire_file(save_dir: &Path, name: &str) -> Result<FetchLock> {
        std::fs::create_dir_all(save_dir)
            .with_context(|| format!("cannot create save dir {}", save_dir.display()))?;
        let path = save_dir.join(name);
        let file = std::fs::File::create(&path)
            .with_context(|| format!("cannot open lock file {}", path.display()))?;
        file.try_lock().map_err(|_| {
            anyhow::anyhow!(
                "another fetch/migrate process holds {}; exiting",
                path.display()
            )
        })?;
        let root = match std::fs::canonicalize(save_dir) {
            Ok(root) => root,
            Err(err) => {
                let _ = file.unlock();
                return Err(err.into());
            }
        };
        Ok(FetchLock { file, root })
    }

    pub fn ensure_root(&self, root: &Path) -> Result<()> {
        anyhow::ensure!(
            std::fs::canonicalize(root)? == self.root,
            "source lease belongs to another root"
        );
        Ok(())
    }
}

impl Drop for FetchLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Quarantined research extension trait on [`TushareHiveSource`] (ADR-008 Stage 3).
pub trait LegacyResearchTushareSourceExt {
    /// The same pending-run/observation guard as bounded bar reads, without
    /// materializing stock_basic or the calendar for an auxiliary factor scan.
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
        let bytes = crate::legacy::execution::account_market::read_regular_nofollow(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tushare_lock_mutual_exclusion() {
        let dir = tempfile::tempdir().unwrap();
        let a = FetchLock::acquire(dir.path()).unwrap();
        let b = FetchLock::acquire(dir.path());
        assert!(b.is_err());
        a.ensure_root(dir.path()).unwrap();
        drop(a);
        assert!(FetchLock::acquire(dir.path()).is_ok());
    }
}
