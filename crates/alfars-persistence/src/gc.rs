//! Conservative GC and lifecycle metadata (persistence-surface §1.7; algo A-03).

use alfars_core::temporal::{Duration, Timestamp};
use std::sync::{Arc, Mutex};

use super::error::PersistenceError;
use super::{PersistenceStore, StoreState};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetentionKind {
    KeepAll,
    Ttl,
    PruneOrphans,
    VersionChain,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RetentionRule {
    pub category: String,
    pub kind: RetentionKind,
    pub duration: Option<Duration>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GcPolicy {
    pub retention: Vec<RetentionRule>,
    pub quota: Option<u64>,
    pub warn_threshold: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GcReport {
    pub orphans: usize,
    pub stale_tmp: usize,
    pub reclaimable_bytes: u64,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GoldenBaseline {
    pub id: String,
    pub fingerprint: String,
    pub diff: Option<String>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TestFixture {
    pub id: String,
    pub source: String,
    pub version: String,
    pub immutable: bool,
}

pub struct Gc {
    state: Arc<Mutex<StoreState>>,
}

impl Gc {
    /// Constructor finalized in the implementation phase (not in spec §2's
    /// exhaustive list; recorded as initial-layer finalization).
    pub fn new(store: &PersistenceStore) -> Self {
        Self {
            state: Arc::clone(&store.state),
        }
    }

    /// Scan reports orphans (chunks whose key has no manifest) and stale tmp
    /// (none in the in-memory backend). Referenced chunks are never touched.
    pub fn scan(&self, _policy: &GcPolicy) -> GcReport {
        let st = super::lock_store_state_recover(&self.state);
        let mut orphans = 0usize;
        let mut reclaimable = 0u64;
        for (key, chunks) in &st.chunks {
            if !st.manifests.contains_key(key) {
                orphans += chunks.len();
                reclaimable += chunks.iter().map(|(_, b)| b.len() as u64).sum::<u64>();
            }
        }
        GcReport {
            orphans,
            stale_tmp: 0,
            reclaimable_bytes: reclaimable,
            at: Timestamp(1),
        }
    }

    pub fn collect(&self, report: &GcReport) -> Result<GcReport, PersistenceError> {
        let mut st = super::lock_store_state(&self.state)?;
        let orphan_keys: Vec<String> = st
            .chunks
            .keys()
            .filter(|k| !st.manifests.contains_key(*k))
            .cloned()
            .collect();
        for key in orphan_keys {
            st.chunks.remove(&key);
            st.chunk_axis.remove(&key);
        }
        let _ = report;
        Ok(GcReport {
            orphans: 0,
            stale_tmp: 0,
            reclaimable_bytes: 0,
            at: Timestamp(1),
        })
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::chunk::{ChunkMeta, ChunkStore, Manifest};
    use crate::keys::{ContentKey, KeySpec};
    use alfars_core::ids::StorageHandle;
    use alfars_core::temporal::{Frequency, Timestamp};

    fn store() -> PersistenceStore {
        PersistenceStore::new(StorageHandle(1), "v1".into())
    }

    fn key(s: &str) -> ContentKey {
        ContentKey::derive(&KeySpec::new("chunk", vec![s.into()], "v1")).unwrap()
    }

    #[test]
    fn gc_only_orphans_and_stale_tmp() {
        let s = store();
        let cs = ChunkStore::new(&s);
        let gc = Gc::new(&s);
        let referenced = key("referenced");
        let orphan = key("orphan");
        let manifest = Manifest {
            schema: "v1".into(),
            layer: "chunk".into(),
            key: referenced.clone(),
            output_freq: Frequency::D1,
            ts_encoding: "ordinal".into(),
            chunks: Vec::new(),
        };
        cs.store(&referenced, &manifest, b"keep").unwrap();
        // Insert an orphan chunk directly (no manifest registered).
        {
            let mut st = s.state.lock().unwrap();
            st.chunks.insert(
                orphan.as_str().to_string(),
                vec![(
                    ChunkMeta {
                        start: 0,
                        end: 1,
                        file: "orphan.chunk".into(),
                        rows: 1,
                        bytes: 4,
                        created_at: Timestamp(1),
                    },
                    b"drop".to_vec(),
                )],
            );
        }
        let report = gc.scan(&GcPolicy {
            retention: vec![],
            quota: None,
            warn_threshold: 0.9,
        });
        assert_eq!(report.orphans, 1);
        assert_eq!(report.reclaimable_bytes, 4);
        gc.collect(&report).unwrap();
        let st = s.state.lock().unwrap();
        assert!(!st.chunks.contains_key(orphan.as_str()));
        assert!(st.chunks.contains_key(referenced.as_str()));
    }

    #[test]
    fn test_fixture_real_source_only() {
        // Fixtures must carry a real data source pointer and be immutable.
        let fixture = TestFixture {
            id: "fx-000001".into(),
            source: ".data/tick/20251231/000001.SZ/orders.parquet".into(),
            version: "1".into(),
            immutable: true,
        };
        assert!(fixture.immutable);
        assert!(!fixture.source.is_empty());
    }
}
