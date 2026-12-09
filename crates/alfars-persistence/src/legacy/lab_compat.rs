//! Quarantined compatibility shims for `alfars-lab` and `alfars-audit` (ADR-009 Stage 1).
//!
//! Consolidates the minimal active surfaces from retired `exchange` (staging/production/audit
//! prefix helpers over `CheckpointStore`) and read-only `event_log` (`Offset` and read-only
//! `EventLogStore::{new, read}`) until Stage 3 `wal` migration removes this module.

use std::sync::{Arc, Mutex};

use crate::{Checkpoint, CheckpointStore, PersistenceError, PersistenceStore, StoreState};

/// Minimal exchange namespace prefixes and `CheckpointStore` forwarding helpers.
pub mod exchange {
    use super::*;

    pub const STAGING_PREFIX: &str = "lab.exchange.staging.";
    pub const PRODUCTION_PREFIX: &str = "lab.exchange.production.";
    pub const AUDIT_PREFIX: &str = "lab.exchange.audit.";

    /// Staging versions must strictly exceed `"0"`. Monotonic tracking across
    /// published versions is owned by `alfars-lab`.
    pub fn publish_staging(
        store: &PersistenceStore,
        package_id: &str,
        version: &str,
        payload: &[u8],
    ) -> Result<(), PersistenceError> {
        if version <= "0" {
            return Err(PersistenceError::KeyInvalid);
        }
        let key = format!("{STAGING_PREFIX}{package_id}.{version}");
        CheckpointStore::new(store).save(&Checkpoint::new(key), payload)
    }

    pub fn deploy_to_production(
        store: &PersistenceStore,
        package_id: &str,
        version: &str,
        payload: &[u8],
    ) -> Result<(), PersistenceError> {
        CheckpointStore::new(store).save(
            &Checkpoint::new(format!("{PRODUCTION_PREFIX}{package_id}.{version}")),
            payload,
        )
    }

    pub fn load_staging(
        store: &PersistenceStore,
        package_id: &str,
        version: &str,
    ) -> Result<Vec<u8>, PersistenceError> {
        CheckpointStore::new(store).load(&Checkpoint::new(format!(
            "{STAGING_PREFIX}{package_id}.{version}"
        )))
    }

    pub fn load_production(
        store: &PersistenceStore,
        package_id: &str,
        version: &str,
    ) -> Result<Vec<u8>, PersistenceError> {
        CheckpointStore::new(store).load(&Checkpoint::new(format!(
            "{PRODUCTION_PREFIX}{package_id}.{version}"
        )))
    }
}

/// Minimal read-only event log compatibility shim pending Stage 3 `wal` wiring.
pub mod event_log {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct Offset(pub u64);

    impl Offset {
        pub fn new(v: u64) -> Self {
            Self(v)
        }

        pub fn as_u64(&self) -> u64 {
            self.0
        }
    }

    pub struct EventLogStore {
        state: Arc<Mutex<StoreState>>,
    }

    impl EventLogStore {
        pub fn new(store: &PersistenceStore) -> Self {
            Self {
                state: Arc::clone(&store.state),
            }
        }

        /// Read-only compatibility shim: validates store lock health fail-closed
        /// and returns an empty slice until downstream consumers migrate to `wal`.
        pub fn read(
            &self,
            _offset: &Offset,
            _limit: usize,
        ) -> Result<Vec<(Offset, Vec<u8>)>, PersistenceError> {
            let _guard = crate::lock_store_state(&self.state)?;
            Ok(Vec::new())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{event_log, exchange};
    use crate::{PersistenceError, PersistenceStore};
    use alfars_core::ids::StorageHandle;

    #[test]
    fn lab_compat_exchange_roundtrip_and_readonly_event_log() {
        let store = PersistenceStore::new(StorageHandle(1), "v1".into());
        assert_eq!(
            exchange::publish_staging(&store, "pkg", "0", b"bad"),
            Err(PersistenceError::KeyInvalid)
        );
        exchange::publish_staging(&store, "pkg", "1", b"staged").unwrap();
        assert_eq!(
            exchange::load_staging(&store, "pkg", "1").unwrap(),
            b"staged"
        );
        exchange::deploy_to_production(&store, "pkg", "1", b"staged").unwrap();
        assert_eq!(
            exchange::load_production(&store, "pkg", "1").unwrap(),
            b"staged"
        );

        let log = event_log::EventLogStore::new(&store);
        assert!(log.read(&event_log::Offset::new(0), 10).unwrap().is_empty());
    }
}
