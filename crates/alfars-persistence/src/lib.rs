//! L1 Control-Plane Persistence (`alfars-persistence`, ADR-009).
//!
//! Provides memory-budgeted atomic checkpoint persistence (`Memory` and Linux
//! `LocalFile` using `ALFARS-CKPT-V2`), cross-platform OS filesystem
//! primitives, and policy-quarantined legacy compatibility adapters under
//! [`legacy`].

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod checkpoint;
pub mod corpus_fs;
pub mod error;
pub mod legacy;
#[cfg_attr(not(target_os = "linux"), path = "research_local_unsupported.rs")]
pub mod research_local;
#[cfg(any(windows, test))]
pub mod windows_worker_fs;

pub use checkpoint::{
    Checkpoint, CheckpointBatchEntry, CheckpointBatchReceipt, CheckpointInsert, CheckpointStore,
};
pub use error::PersistenceError;
pub use research_local::{
    PersistenceLimits, ResearchLocalPersistenceConfig, ResearchLocalPersistenceStore,
};

use alfars_core::ids::StorageHandle;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Shared mutable state of the persistence backend (active checkpoints only).
#[derive(Clone)]
pub struct StoreState {
    pub schema: String,
    pub checkpoints: HashMap<String, Vec<u8>>,
}

impl StoreState {
    pub fn new(schema: String) -> Self {
        Self {
            schema,
            checkpoints: HashMap::new(),
        }
    }
}

/// Storage service handle: entry point for in-memory checkpoint persistence.
#[derive(Clone)]
pub struct PersistenceStore {
    pub state: Arc<Mutex<StoreState>>,
}

impl PersistenceStore {
    /// The `StorageHandle` seam is opaque; the in-memory backend keeps it for
    /// interface compatibility and ignores it.
    pub fn new(_storage: StorageHandle, schema: String) -> Self {
        Self {
            state: Arc::new(Mutex::new(StoreState::new(schema))),
        }
    }
}

pub(crate) fn lock_store_state(
    state: &Mutex<StoreState>,
) -> Result<std::sync::MutexGuard<'_, StoreState>, PersistenceError> {
    state
        .lock()
        .map_err(|_| PersistenceError::Internal("persistence store lock poisoned".into()))
}

#[cfg(test)]
mod lane4_tests {
    use super::*;

    fn store() -> PersistenceStore {
        PersistenceStore::new(StorageHandle(1), "test-schema".into())
    }

    #[test]
    fn persistence_roundtrip_bitwise() {
        let s = store();
        let ck = CheckpointStore::new(&s);
        let key = Checkpoint::new("roundtrip.key");
        let payload = b"roundtrip-bytes";
        ck.save(&key, payload).unwrap();
        assert_eq!(ck.load(&key).unwrap(), payload);
        let st = s.state.lock().unwrap();
        assert_eq!(st.schema, "test-schema");
        assert_eq!(
            st.checkpoints.get(key.as_str()).map(Vec::as_slice),
            Some(payload.as_slice())
        );
    }

    #[test]
    fn persistence_concurrent_atomic_no_duplicate() {
        let s = Arc::new(store());
        let key = Checkpoint::new("concurrent.key");
        let mut handles = Vec::new();
        for i in 0..8u8 {
            let s = Arc::clone(&s);
            let key = key.clone();
            handles.push(std::thread::spawn(move || {
                let ck = CheckpointStore::new(&s);
                ck.save(&key, &[i; 64]).unwrap();
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let st = s.state.lock().unwrap();
        let stored = st.checkpoints.get(key.as_str()).expect("one entry");
        assert_eq!(stored.len(), 64);
        assert!(stored.iter().all(|b| *b == stored[0]));
    }

    #[test]
    fn persistence_poisoned_mutex_fails_closed() {
        let s = Arc::new(store());
        let poison_handle = Arc::clone(&s);
        let _ = std::thread::spawn(move || {
            let _guard = poison_handle.state.lock().unwrap();
            panic!("intentional test poison");
        })
        .join();
        let ck = CheckpointStore::new(&s);
        assert!(matches!(
            ck.load(&Checkpoint::new("any")),
            Err(PersistenceError::Internal(_))
        ));
    }
}
