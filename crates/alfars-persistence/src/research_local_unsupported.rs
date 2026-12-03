//! Typed boundary for the Linux-only research-local persistence profile.

use std::path::PathBuf;

use super::{StoreState, error::PersistenceError};

/// Mandatory limits for one checked research-local store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersistenceLimits {
    pub max_key_bytes: usize,
    pub max_record_bytes: u64,
    pub max_records: usize,
    pub max_state_bytes: u64,
    pub max_stale_tmp_entries: usize,
    pub max_task_allocation_bytes: usize,
}

/// Explicit caller-owned research-local root configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResearchLocalPersistenceConfig {
    pub root: PathBuf,
    pub limits: PersistenceLimits,
}

/// Unconstructible handle for the Linux-only research-local backend.
#[derive(Clone)]
pub struct ResearchLocalPersistenceStore {
    _private: (),
}

impl ResearchLocalPersistenceStore {
    /// Reject the unsupported platform before inspecting or mutating the root.
    pub fn open(
        _config: &ResearchLocalPersistenceConfig,
        _schema: String,
    ) -> Result<Self, PersistenceError> {
        unsupported()
    }

    pub fn observe<R>(
        &self,
        _operation: impl FnOnce(&StoreState, &PersistenceLimits) -> Result<R, PersistenceError>,
    ) -> Result<R, PersistenceError> {
        unsupported()
    }

    pub fn observe_with_task_limit<R>(
        &self,
        _max_task_allocation_bytes: usize,
        _operation: impl FnOnce(&StoreState, &PersistenceLimits) -> Result<R, PersistenceError>,
    ) -> Result<R, PersistenceError> {
        unsupported()
    }

    pub fn transaction<R>(
        &self,
        _operation: impl FnOnce(&mut StoreState, &PersistenceLimits) -> Result<R, PersistenceError>,
    ) -> Result<R, PersistenceError> {
        unsupported()
    }

    pub fn transaction_with_task_limit<R>(
        &self,
        _max_task_allocation_bytes: usize,
        _operation: impl FnOnce(&mut StoreState, &PersistenceLimits) -> Result<R, PersistenceError>,
    ) -> Result<R, PersistenceError> {
        unsupported()
    }
}

fn unsupported<T>() -> Result<T, PersistenceError> {
    Err(PersistenceError::ResearchUnsupportedFilesystem(
        "research-local persistence requires Linux".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_unsupported<T>(result: Result<T, PersistenceError>) {
        assert!(matches!(
            result,
            Err(PersistenceError::ResearchUnsupportedFilesystem(reason))
                if reason == "research-local persistence requires Linux"
        ));
    }

    #[test]
    fn research_local_unsupported_platform_before_root_mutation() {
        let directory = tempfile::tempdir().expect("create unsupported-platform root parent");
        let root = directory.path().join("must-not-be-created");
        let config = ResearchLocalPersistenceConfig {
            root: root.clone(),
            limits: PersistenceLimits {
                max_key_bytes: 0,
                max_record_bytes: 0,
                max_records: 0,
                max_state_bytes: 0,
                max_stale_tmp_entries: 0,
                max_task_allocation_bytes: 0,
            },
        };
        assert_unsupported(ResearchLocalPersistenceStore::open(&config, String::new()));
        assert!(!root.exists());

        let store = ResearchLocalPersistenceStore { _private: () };
        assert_unsupported(
            store.observe::<()>(|_, _| panic!("unsupported observe closure must not run")),
        );
        assert_unsupported(store.observe_with_task_limit::<()>(0, |_, _| {
            panic!("unsupported limited observe closure must not run")
        }));
        assert_unsupported(
            store.transaction::<()>(|_, _| panic!("unsupported transaction closure must not run")),
        );
        assert_unsupported(store.transaction_with_task_limit::<()>(0, |_, _| {
            panic!("unsupported limited transaction closure must not run")
        }));
    }
}
