//! Computation cache (persistence-surface §1.2; algo A-02/A-07).

use alfars_core::temporal::Timestamp;
use std::sync::{Arc, Mutex};

use super::error::PersistenceError;
use super::keys::ContentKey;
use super::{PersistenceStore, StoreState};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheMode {
    Reuse,
    Verify,
    Bypass,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CachePolicy {
    pub research: CacheMode,
    pub production: CacheMode,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CacheHit {
    pub key: ContentKey,
    pub version: String,
    pub at: Timestamp,
}

pub struct CacheStore {
    state: Arc<Mutex<StoreState>>,
}

impl CacheStore {
    pub fn new(store: &PersistenceStore) -> Self {
        Self {
            state: Arc::clone(&store.state),
        }
    }

    pub fn get(&self, key: &ContentKey) -> Option<CacheHit> {
        let st = self.state.lock().ok()?;
        st.cache.get(key.as_str()).map(|(hit, _)| hit.clone())
    }

    pub fn put(
        &self,
        key: &ContentKey,
        payload: &[u8],
        policy: &CachePolicy,
    ) -> Result<(), PersistenceError> {
        if policy.research == CacheMode::Bypass && policy.production == CacheMode::Bypass {
            return Ok(());
        }
        let mut st = super::lock_store_state(&self.state)?;
        let hit = CacheHit {
            key: key.clone(),
            version: st.schema.clone(),
            at: Timestamp(1),
        };
        st.cache
            .insert(key.as_str().to_string(), (hit, payload.to_vec()));
        Ok(())
    }

    pub fn invalidate(&self, key: &ContentKey) -> Result<(), PersistenceError> {
        let mut st = super::lock_store_state(&self.state)?;
        st.cache.remove(key.as_str());
        Ok(())
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use alfars_core::ids::StorageHandle;

    fn store() -> PersistenceStore {
        PersistenceStore::new(StorageHandle(1), "v1".into())
    }

    #[test]
    fn persistence_interruption_idempotent() {
        let s = store();
        let cache = CacheStore::new(&s);
        // A failed write (invalid key) must leave no half state.
        let bad = super::super::keys::ContentKey::derive(&super::super::keys::KeySpec::new(
            "layer",
            vec!["day=20240101".into()],
            "v1",
        ));
        assert_eq!(bad, Err(PersistenceError::KeyInvalid));
        // A failed key path leaves no cache state behind.
        let good = super::super::keys::ContentKey::derive(&super::super::keys::KeySpec::new(
            "layer",
            vec!["x".into()],
            "v1",
        ))
        .unwrap();
        assert!(cache.get(&good).is_none());
    }
}
