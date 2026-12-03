//! Persistence service (persistence-surface; algo A-01..A-06).
//!
//! In-memory storage backend: the physical seam (`StorageHandle`) is opaque in
//! the contract skeleton, so this phase implements the storage service as an
//! in-memory store guarded by a mutex. All write paths are atomic under the
//! lock (I-02/I-13); a durable disk backend is a registered follow-up debt.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod artifact;
pub mod cache;
pub mod checkpoint;
pub mod chunk;
pub mod config;
pub use alfars_core::fs_util::corpus_fs;
pub mod error;
pub mod event_log;
pub mod exchange;
pub mod experiment;
pub mod factor_warehouse;
pub mod gc;
pub mod keys;
#[cfg_attr(not(target_os = "linux"), path = "research_local_unsupported.rs")]
pub mod research_local;
pub mod research_transfer;
#[cfg(any(windows, test))]
pub use alfars_core::fs_util::windows_worker_fs;

pub use artifact::{ArtifactStore, ComputedArtifact};
pub use cache::{CacheHit, CacheMode, CachePolicy, CacheStore};
pub use checkpoint::{
    BatchPublisher, BatchSnapshot, Checkpoint, CheckpointInsert, CheckpointStore, ConsumerOffset,
};
pub use chunk::{ChunkMeta, ChunkStore, Manifest};
pub use config::{ConfigLayer, ConfigMergeMode, ConfigStore, ConfigVersion};
pub use error::PersistenceError;
pub use event_log::{BackpressureDecl, BackpressureMode, EventLogStore, Offset};
pub use experiment::{
    ExperimentRecord, ExperimentStore, ReproduceDiff, SamplingDecl, SamplingMethod,
};
pub use factor_warehouse::{
    ArtifactWriteContext, CanonicalArtifactEncoder, CanonicalFactorValueInput,
    CanonicalMissingReason, FactorValueContentId, FactorValueId, FactorValueManifest,
    FactorWarehouseConfig, FactorWarehouseStore, FactorWarehouseView, FamilyQueryIndexCursor,
    FamilyQueryIndexEntry, FamilyQueryIndexKind, FamilyQueryIndexNode, FamilyQueryIndexPage,
    FamilyQueryIndexValue, NamespaceHeadKey, NamespaceHeadRecord, PerformanceSnapshot,
    PerformanceSnapshotId, PreparedArtifact, PreparedFamilyProjectionDelta, PreparedWarehouseBatch,
    StablePanelVersion, WAREHOUSE_FORMAT_VERSION, WarehouseArtifactId, WarehouseArtifactManifest,
    WarehouseArtifactReader, WarehouseBatch, WarehouseBatchCommit, WarehouseBatchDraft,
    WarehouseBatchId, WarehouseBatchTrigger, WarehouseCursor, WarehouseDependencyEdge,
    WarehouseDependencyEdgeId, WarehouseEntityKind, WarehouseForeignId, WarehouseOrphanAuditPage,
    WarehouseOrphanAuditSession, WarehouseOrphanBatchEntry, WarehouseOrphanBatchState,
    WarehouseOrphanObjectEntry, WarehouseOrphanObjectKind, WarehousePage, WarehousePayloadRef,
    WarehouseQuery, WarehouseQueryRoots, WarehouseRow,
};
pub use gc::{Gc, GcPolicy, GcReport, GoldenBaseline, RetentionKind, RetentionRule, TestFixture};
pub use keys::{BuildFingerprint, ContentKey, KeySpec};
pub use research_local::{
    PersistenceLimits, ResearchLocalPersistenceConfig, ResearchLocalPersistenceStore,
};
#[cfg(target_os = "linux")]
pub use research_transfer::ResearchCoordinatorAuthorityBindingInput;
pub use research_transfer::{
    ResearchCoordinatorAuthorityBinding, ResearchCoordinatorAuthorityId,
    ResearchCoordinatorJournalId, ResearchTransferBlobDescriptor, ResearchTransferMediaType,
    ResearchTransferStore, ResearchTransferStoreConfig,
};

use alfars_core::ids::StorageHandle;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Shared mutable state of the in-memory persistence backend.
#[derive(Clone)]
pub struct StoreState {
    pub schema: String,
    pub cache: HashMap<String, (CacheHit, Vec<u8>)>,
    pub chunks: HashMap<String, Vec<(ChunkMeta, Vec<u8>)>>,
    pub chunk_axis: HashMap<String, i64>,
    pub manifests: HashMap<String, Manifest>,
    pub drafts: HashMap<String, BatchSnapshot>,
    pub published: HashMap<String, BatchSnapshot>,
    pub pending_invalidations: HashMap<String, Vec<ContentKey>>,
    pub experiments: HashMap<String, ExperimentRecord>,
    pub checkpoints: HashMap<String, Vec<u8>>,
    pub offsets: HashMap<String, ConsumerOffset>,
    pub configs: HashMap<String, ConfigVersion>,
    pub events: Vec<(Offset, Vec<u8>)>,
    pub artifacts: HashMap<String, (ComputedArtifact, Vec<u8>)>,
    pub next_chunk_id: u64,
    pub next_run_id: u64,
    pub next_event: u64,
}

impl Drop for StoreState {
    fn drop(&mut self) {
        // `DataVersion::supersedes` is a singly linked owner chain. Detach each
        // tail iteratively so closing a durable store cannot recurse through a
        // hostile but admitted depth on the Rust call stack.
        fn drop_supersedes(mut next: Option<Box<alfars_core::ids::DataVersion>>) {
            while let Some(mut node) = next {
                next = node.supersedes.take();
            }
        }

        for snapshot in self.drafts.values_mut() {
            drop_supersedes(snapshot.data_version.supersedes.take());
        }
        for snapshot in self.published.values_mut() {
            drop_supersedes(snapshot.data_version.supersedes.take());
        }
        for experiment in self.experiments.values_mut() {
            drop_supersedes(experiment.inputs.data_version.supersedes.take());
        }
    }
}

impl StoreState {
    pub fn new(schema: String) -> Self {
        Self {
            schema,
            cache: HashMap::new(),
            chunks: HashMap::new(),
            chunk_axis: HashMap::new(),
            manifests: HashMap::new(),
            drafts: HashMap::new(),
            published: HashMap::new(),
            pending_invalidations: HashMap::new(),
            experiments: HashMap::new(),
            checkpoints: HashMap::new(),
            offsets: HashMap::new(),
            configs: HashMap::new(),
            events: Vec::new(),
            artifacts: HashMap::new(),
            next_chunk_id: 0,
            next_run_id: 0,
            next_event: 0,
        }
    }
}

/// Storage service handle: entry point for all sub-stores.
#[derive(Clone)]
pub struct PersistenceStore {
    pub state: Arc<Mutex<StoreState>>,
}

impl PersistenceStore {
    /// The `StorageHandle` seam is opaque in the skeleton; the in-memory
    /// backend keeps it for interface compatibility and ignores it.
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

pub(crate) fn lock_store_state_recover(
    state: &Mutex<StoreState>,
) -> std::sync::MutexGuard<'_, StoreState> {
    state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::cache::CacheStore;
    use crate::experiment::{
        ExperimentInputs, ExperimentOutputs, ExperimentStore, FactorInput, GitInfo, OutputMetrics,
        SamplingDecl, SamplingMethod,
    };
    use alfars_core::ids::DataVersion;
    use alfars_core::ids::StorageHandle;
    use alfars_core::temporal::{Date, DateRange, ResearchCutoff, Timestamp};

    fn store() -> PersistenceStore {
        PersistenceStore::new(StorageHandle(1), "test-schema".into())
    }

    fn key(layer: &str, pre: &[&str]) -> ContentKey {
        KeySpec::new(layer, pre.iter().map(|s| s.to_string()).collect(), "v1")
            .validate()
            .unwrap();
        ContentKey::derive(&KeySpec::new(
            layer,
            pre.iter().map(|s| s.to_string()).collect(),
            "v1",
        ))
        .unwrap()
    }

    fn dv(v: u64) -> DataVersion {
        DataVersion {
            dataset: alfars_core::ids::DatasetHandle(0),
            schema: alfars_core::ids::SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!("dv-{v}"),
            created_at: Timestamp(v),
            supersedes: None,
        }
    }

    fn range(v: u32) -> DateRange {
        DateRange {
            start: Date(v),
            end: Date(v + 1),
        }
    }

    fn record(run_id: &str, config_hash: &str) -> ExperimentRecord {
        ExperimentRecord {
            run_id: run_id.into(),
            inputs: ExperimentInputs {
                factors: vec![FactorInput {
                    key: "f1".into(),
                    version: "1".into(),
                }],
                cutoff: ResearchCutoff::at(Timestamp(100)),
                generation: 0,
                data_version: dv(1),
                range: range(1),
                universe: "sz50".into(),
                sampling: Some(SamplingDecl {
                    method: SamplingMethod::TimeWindow,
                    purpose: "pilot".into(),
                    prefilter_only: true,
                }),
                config_hash: config_hash.into(),
            },
            outputs: ExperimentOutputs {
                metrics: vec![OutputMetrics {
                    name: "ic".into(),
                    raw: vec![("m".into(), 0.1)],
                    real: vec![("m".into(), 0.1)],
                }],
            },
            git: GitInfo {
                commit: "abc123".into(),
                branch: "main".into(),
                dirty: false,
            },
            at: Timestamp(1),
        }
    }

    #[test]
    fn persistence_roundtrip_bitwise() {
        let s = store();
        let cache = CacheStore::new(&s);
        let k = key("cache", &["a"]);
        let payload = b"roundtrip-bytes";
        let policy = CachePolicy {
            research: CacheMode::Reuse,
            production: CacheMode::Reuse,
        };
        cache.put(&k, payload, &policy).unwrap();
        let hit = cache.get(&k).expect("hit");
        assert_eq!(hit.key, k);
        assert_eq!(hit.version, "test-schema");
        // Bitwise payload equality via a second read through the store state.
        let st = s.state.lock().unwrap();
        let stored = st.cache.get(k.as_str()).unwrap();
        assert_eq!(&stored.1, payload);
    }

    #[test]
    fn persistence_concurrent_atomic_no_duplicate() {
        let s = Arc::new(store());
        let k = key("cache", &["conc"]);
        let mut handles = Vec::new();
        for i in 0..8u8 {
            let s = Arc::clone(&s);
            let k = k.clone();
            handles.push(std::thread::spawn(move || {
                let cache = CacheStore::new(&s);
                let policy = CachePolicy {
                    research: CacheMode::Reuse,
                    production: CacheMode::Reuse,
                };
                cache.put(&k, &[i; 64], &policy).unwrap();
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let st = s.state.lock().unwrap();
        let stored = st.cache.get(k.as_str()).expect("one entry");
        assert_eq!(stored.1.len(), 64);
        assert!(stored.1.iter().all(|b| *b == stored.1[0]));
    }

    #[test]
    fn persistence_key_no_date_range() {
        let good = KeySpec::new("layer", vec!["symbol=000001.SZ".into()], "v1");
        assert!(ContentKey::derive(&good).is_ok());
        let bad_digits = KeySpec::new("layer", vec!["day=20240101".into()], "v1");
        assert_eq!(
            ContentKey::derive(&bad_digits),
            Err(PersistenceError::KeyInvalid)
        );
        let bad_iso = KeySpec::new("layer", vec!["from=2024-01-01".into()], "v1");
        assert_eq!(
            ContentKey::derive(&bad_iso),
            Err(PersistenceError::KeyInvalid)
        );
    }

    #[test]
    fn persistence_reproduce_bitwise() {
        let s = store();
        let exp = ExperimentStore::new(&s);
        let run = record("run-1", "cfg-a");
        let run_id = exp.save(run).unwrap();
        assert_eq!(run_id, "run-1");
        let diffs = exp.reproduce(&record("run-1", "cfg-a")).unwrap();
        assert!(
            diffs.is_empty(),
            "same fingerprint must diff empty: {diffs:?}"
        );
        let changed = record("run-1", "cfg-b");
        let diffs = exp.reproduce(&changed).unwrap();
        assert!(!diffs.is_empty(), "config change must surface diffs");
        assert!(diffs.iter().any(|d| d.field == "config_hash"));
    }
}
