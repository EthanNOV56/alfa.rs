use crate::schema::types::DataError;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, RwLock};

// In-memory placeholder store (CR-030a N-1) until the S4 persistence
// skeleton lands. Archive uses it as its physical backing; keys are opaque
// implementation strings.
#[derive(Debug, Clone, Default)]
pub struct Store {
    inner: Arc<RwLock<HashMap<String, Vec<u8>>>>,
    fingerprint_enabled: Arc<AtomicBool>,
    /// Test-only failure injection (acceptance re-review T-2): the
    /// in-memory `put` never fails on its own, so the stitch
    /// append-failure → Pool-rollback path is otherwise unreachable.
    /// DEBT-048 test construction — compiled out of production builds.
    #[cfg(test)]
    fail_puts: Arc<AtomicBool>,
}

impl Store {
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn with_fingerprint_enabled(enabled: bool) -> Self {
        Self {
            inner: Arc::new(RwLock::new(HashMap::new())),
            fingerprint_enabled: Arc::new(AtomicBool::new(enabled)),
            #[cfg(test)]
            fail_puts: Arc::new(AtomicBool::new(false)),
        }
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn get(&self, key: &str) -> Option<Vec<u8>> {
        self.inner.read().ok()?.get(key).cloned()
    }

    /// Fallible write (T-2): a poisoned lock — or the test-only injected
    /// failure — is an explicit `Storage` Err, never a silent drop; archive
    /// callers propagate it so the failure precedes any in-memory index
    /// mutation.
    pub fn put(&self, key: &str, value: Vec<u8>) -> Result<(), DataError> {
        #[cfg(test)]
        if self.fail_puts.load(AtomicOrdering::SeqCst) {
            return Err(DataError::Storage {
                stage: "store-put".to_string(),
                reason: "injected put failure (T-2 test hook)".to_string(),
            });
        }
        let mut map = self.inner.write().map_err(|e| DataError::Storage {
            stage: "store-put".to_string(),
            reason: format!("store lock poisoned: {e}"),
        })?;
        map.insert(key.to_string(), value);
        Ok(())
    }

    /// Remove one physical entry (used by the on-demand materialization
    /// fail-closed rollback when a cap rejection must leave the dataset
    /// unmaterialized, exactly as it was before the attempt).
    pub fn remove(&self, key: &str) {
        if let Ok(mut map) = self.inner.write() {
            map.remove(key);
        }
    }

    /// Conservative live-byte accounting for the retained store entries.
    /// Keys/values plus one map-entry allowance each.
    pub fn retained_bytes(&self) -> u64 {
        let Ok(map) = self.inner.read() else {
            return 0;
        };
        map.iter().fold(0_u64, |sum, (key, value)| {
            sum.saturating_add(key.len() as u64)
                .saturating_add(value.len() as u64)
                .saturating_add(48)
        })
    }

    /// Test-only failure-injection hook (T-2): every subsequent `put`
    /// fails until cleared. Shared through the `Arc`, so the flag set on a
    /// test-held handle reaches the Archive's internal clone.
    #[cfg(test)]
    pub fn set_fail_puts(&self, fail: bool) {
        self.fail_puts.store(fail, AtomicOrdering::SeqCst);
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn keys_with_prefix(&self, prefix: &str) -> Vec<String> {
        let Ok(map) = self.inner.read() else {
            return Vec::new();
        };
        let mut keys: Vec<String> = map
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect();
        keys.sort();
        keys
    }

    pub fn fingerprint_enabled(&self) -> bool {
        self.fingerprint_enabled.load(AtomicOrdering::SeqCst)
    }
}
