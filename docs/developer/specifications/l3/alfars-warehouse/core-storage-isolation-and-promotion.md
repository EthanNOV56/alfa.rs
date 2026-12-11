# `alfars-warehouse::{types, fs_adapter, parquet_io, query_index, store, checkpoint, promotion, retention}` & Stage 3 Surface Specification

> Layer: **L3 Business / Passive Research Artifact Registry Plane (`alfars-warehouse`, Depth-1 L3 Crate · Second L3 Crate)** · Architecture: [alfars-warehouse.md](../../../architecture/modules/l3/alfars-warehouse.md) · Governing ADR: [ADR-018](../../../decisions/ADR-018-l3-research-artifact-registry-warehouse-decomposition.md)

This specification defines the caller-first public and crate-internal contracts for the core content-addressed research artifact registry, cross-platform L1 filesystem adapter, synchronous Arrow/Parquet codecs, path-copy B-tree query index, exclusive authority lease, `WarehouseMode::{ResearchRw, ProductionRo}` isolation, ordinary checkpoints, `audit`-signed `ArtifactClosure` promotion/admission, L3 Mark-phase blob retention, `lib.rs` facade, Stage 1a/1b pruning and defect closures, 13th 7/7 `[strict_lint_ratchet]` lock, CI `--lib` wiring, and Stage 3 Python core surface (`alfars.verify_artifact_closure`, `alfars.promote_warehouse_closure`, `alfars.sweep_warehouse_blobs`, audited PyO3 warehouse binding repairs, and stdlib-only reference oracle).

Companion specification:
- [declarative-and-legacy.md](declarative-and-legacy.md) — Stage 2 vertically absorbed core `declarative` (`DeclarativeFactorWarehouse` JSON catalog & DTOs), policy-quarantined `legacy::{execution_storage, w2_diag}`, complete `legacy_forbid_inherent_impls` core nominal type lock list, retirement criteria, and `Future Extensions (Do Not Implement Yet)`.

## Compliance Baseline

- **Strict Acyclic 9-Module Core DAG (`0` Internal Cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`)**:
  - Pure leaf (`0` internal deps): `types`.
  - Internal edges: `fs_adapter` → `types`; `parquet_io` → `{types, fs_adapter}`; `query_index` → `{types, parquet_io}`; `store` → `{types, fs_adapter, parquet_io, query_index}`; `checkpoint` → `{types, fs_adapter, store}`; `promotion` → `store`; `retention` → `store`; `declarative` → `types`.
  - Peer orthogonality: `checkpoint ⊥ promotion ⊥ retention ⊥ declarative`; `declarative ⊥ {fs_adapter, parquet_io, query_index, store}`.
  - Zero `core → legacy` back-edges; zero crate-root re-exports of `crate::legacy::*`.
- **Target Dependency Profile (`15 prod / 3 dev` → `13 prod / 1 dev`)**:
  - Retained production dependencies (`13`): `alfars-audit`, `alfars-contracts`, `alfars-core`, clean core `alfars-persistence` (zero `alfars_persistence::legacy::*`), `arrow`, `bytes`, `parquet`, `serde`, `serde_json`, `uuid`, clean core `alfars-expr` & `alfars-diag` (for core `declarative`, with legacy traits confined strictly to `legacy::w2_diag`), and clean core `alfars-data` (`PanelWire` confined strictly to `legacy::w2_diag`).
  - Eliminated production dependencies (`2`): `sha2` (replaced by L0a `alfars_core::codec::canonical_json::Sha256Sink`) and `parking_lot` (replaced by `std::sync::Mutex` with `Weak` lock-map pruning).
  - Eliminated dev dependencies (`2`): unused `alfars-data[test-support]` and unused `toml` (retaining `tempfile` only).
- **Double Crate-Wide Legacy Exit & `0/4` Legacy Allowlists in Core**:
  - Exited crate-wide in Stage 1a: `alfars_persistence::legacy::research_transfer` (via `WarehouseAuthorityLease` and relocation of `FactorWarehouseCoordinatorAuthority` to `alfars-distributed`) and `alfars_data::legacy::research` (via calendar-check trait replacement in `legacy::w2_diag` and unit-test decoupling).
  - Confined strictly to `legacy::w2_diag`: `alfars_expr::legacy::factor_warehouse` and `alfars_diag::legacy::factor_evidence`.
- **Caller-First Public Surface**: Every `pub` type, enum variant, constant, trait, and function specified below cites concrete production callers (`crate/file:line` or intra-crate production caller) targeted across ADR-018 Stages 1a–3. Unconsumed symbols are deleted directly or demoted to `pub(crate)` / private.
- **Safety & Lint Ratchet**: `#![forbid(unsafe_code)]`, locked as the **13th / 21** crate (**2nd L3 crate**) in `tools/policy.toml [strict_lint_ratchet]` (7/7 required lints), zero production `.expect()`, zero production `unreachable!`, zero unreasoned `#[allow]`, zero `clippy::unused_self`.

---

## 1. `types` — Pure Core Warehouse Contracts & Measurement Enums Leaf

`types` (`crates/alfars-warehouse/src/types.rs`) is a **pure internal leaf (`0` internal module dependencies)**. It depends strictly on `std`, `serde`, `serde_json`, `alfars-core` (`Sha256Sink`, `ids::is_valid_sha256_hex`), L0b `alfars-contracts` (`domain_ids::{warehouse, diag}`, `governance::artifact_closure::WarehouseMode`), and clean core `alfars_persistence::PersistenceError`. It performs **zero** filesystem I/O and imports **zero** Arrow/Parquet, L2, or `legacy::*` crates.

### 1.1 Constants, Error Adapter & Core Encoding Contracts

```rust
use std::io::Write;
use std::path::PathBuf;

use alfars_contracts::domain_ids::diag::{CohortId, FamilyPolicyId};
use alfars_contracts::domain_ids::warehouse::{
    FactorValueContentId, FactorValueId, NamespaceHeadKey, PerformanceSnapshotId,
    WarehouseArtifactId, WarehouseBatchId, WarehouseDependencyEdgeId, WarehouseForeignId,
    WarehouseIdError,
};
use alfars_persistence::PersistenceError;
use serde::{Deserialize, Serialize};

pub const WAREHOUSE_FORMAT_VERSION: u16 = 1;
pub const ARTIFACT_STORAGE_FORMAT: &str = "warehouse-artifact-raw-sha256-8m";
pub const ARTIFACT_CHUNK_BYTES: usize = 8_388_608;

/// Maps L0b [`WarehouseIdError`] into L1 [`PersistenceError`].
pub fn warehouse_id_error(error: WarehouseIdError) -> PersistenceError;

/// Deterministic streaming byte encoder for content-addressed warehouse artifacts.
pub trait CanonicalArtifactEncoder {
    fn artifact_kind(&self) -> &str;
    fn semantic_version(&self) -> &str;
    fn source_fingerprint(&self) -> &str;
    fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError>;
}
```

#### Stage 2 Vertical Absorption: `BytesArtifactEncoder<'a>`

Consolidates **four** parallel byte-slice `CanonicalArtifactEncoder` implementations across `alfars-lab` (`OwnerBytesEncoder` across `7` production files) and `alfars-warehouse` (`storage.rs::BytesEncoder`, `factor_warehouse_checkpoint.rs::SourceArtifact`, `tests/promotion_and_isolation.rs::SimpleEncoder`) into a single core helper replaced in the same Stage 2 commit (`Replace-Don't-Append`):

```rust
/// Borrowed canonical-bytes implementation of [`CanonicalArtifactEncoder`].
///
/// Replaces all duplicate slice-backed encoder structs across `alfars-lab`
/// and `alfars-warehouse` (ADR-018 Stage 2).
#[derive(Debug, Clone, Copy)]
pub struct BytesArtifactEncoder<'a> {
    pub kind: &'a str,
    pub semantic_version: &'a str,
    pub source_fingerprint: &'a str,
    pub bytes: &'a [u8],
}

impl CanonicalArtifactEncoder for BytesArtifactEncoder<'_> {
    fn artifact_kind(&self) -> &str { self.kind }
    fn semantic_version(&self) -> &str { self.semantic_version }
    fn source_fingerprint(&self) -> &str { self.source_fingerprint }
    fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
        sink.write_all(self.bytes).map_err(|error| {
            PersistenceError::Internal(format!("artifact byte-slice write failed: {error}"))
        })
    }
}
```

### 1.2 Core Manifests, Rows, Batches, Heads, Configuration & Query DTOs

All SHA-256 hashing inside `types` uses L0a `alfars_core::codec::canonical_json::Sha256Sink` (zero `sha2` dependency).

- **Configuration**:
  - `pub struct FactorWarehouseConfig { pub format_version: u16, pub research_namespace: String, pub root: PathBuf, pub max_artifact_bytes: u64, pub max_inline_metadata_bytes: usize, pub max_batch_metadata_bytes: usize, pub max_batch_metadata_rows: usize, pub max_batch_candidates: usize, pub max_query_rows: usize, pub orphan_grace_micros: u64 }` with `pub fn validate(&self) -> Result<(), PersistenceError>`.
- **Artifact & Value Manifests**:
  - `pub struct StablePanelVersion` (`from_owner_bytes`, `validate`)
  - `pub struct FactorValueManifest` (`validate`)
  - `pub struct PerformanceSnapshot` (`derive` [with reasoned `#[allow(clippy::too_many_arguments, reason = "...")]` preserving canonical 10-field digest contract], `validate`)
  - `pub struct ArtifactWriteContext { pub attempted_at_micros: u64, pub code_git_hash: String }` (`validate`)
  - `pub struct WarehouseArtifactManifest` (`plan`, `validate`, `verify_second_pass`, `emit_second_pass`)
  - `pub struct WarehousePayloadRef` (`from_manifest`, `validate`, `encode_canonical`, `decode_canonical`)
  - `pub struct WarehouseArtifactChunk` (emitted by `emit_second_pass`)
- **Rows, Entities, Dependencies, Batches & Heads**:
  - `pub enum WarehouseEntityKind` (`ArtifactChunk` through `DependencyEdge`, `tag(self) -> u16`, `pub(crate) fn from_tag(u16)`)
  - `pub struct WarehouseDependencyEdge` (`derive`, `validate`)
  - `pub struct WarehouseRow` (`draft`, `validate_published`)
  - `pub enum WarehouseBatchTrigger { Cohort, PolicyRevision, AliasOnly }`
  - `pub struct WarehouseBatchDraft` (`assemble`, `validate`, `pub(crate) fn publish`)
  - `pub struct WarehouseBatch` (`digest`, `validate`)
  - `pub struct WarehouseBatchCommit` (`from_batch`, `validate_for`)
  - `pub struct WarehouseQueryRoots` (`derive`, `validate`)
  - `pub struct NamespaceHeadRecord` (`bootstrap`, `successor`, `validate`)
- **Query Index & Generic Query Carriers**:
  - `pub struct FamilyQueryIndexEntry { pub key: Vec<u8>, pub value: Vec<u8> }`
  - `pub struct FamilyQueryIndexCursor` (opaque inner fields; cursor codec in `query_index`)
  - `pub struct FamilyQueryIndexPage { pub entries: Vec<FamilyQueryIndexEntry>, pub next: Option<FamilyQueryIndexCursor> }`
  - `pub enum FamilyQueryIndexKind { CurrentReleases, DecisionHistory, CandidateAliases, PublicationOrder, EntityLookup, DependencyReverse, ReachableArtifacts }`
  - `pub enum FamilyQueryIndexValue { CurrentRelease { .. }, ImmutableRow { .. } }` (`encode`, `decode`)
  - `pub struct FamilyQueryIndexNode` (`empty`, `validate`)
  - `pub struct WarehouseQuery { pub entity_kind: Option<WarehouseEntityKind>, pub entity_id: Option<String>, pub subject_id: Option<String>, pub family_id: Option<String>, pub cohort_id: Option<String>, pub after: Option<WarehouseCursor>, pub limit: usize }`
  - `pub struct WarehouseCursor` (opaque inner cursor variants)
  - `pub struct WarehousePage { pub rows: Vec<WarehouseRow>, pub next: Option<WarehouseCursor> }`
- **Prepared Staging & Orphan Audit DTOs**:
  - `pub struct PreparedArtifact` (`id(&self) -> &WarehouseArtifactId`, `manifest(&self) -> &WarehouseArtifactManifest`; `pub(crate)` field accessors for `store`, `checkpoint`, and `legacy::execution_storage`)
  - `pub struct PreparedFamilyProjectionDelta` (`w1_empty_audit`, `w3_owner_validated`; eliminates production `unreachable!` at `storage.rs:6019` by iterating `[(CurrentReleases, &predecessor.query_roots.current_releases), (DecisionHistory, &predecessor.query_roots.decision_history)]`)
  - `pub struct PreparedWarehouseBatch` (`batch_id(&self) -> &WarehouseBatchId`)
  - `pub struct WarehouseOrphanAuditPage`, `pub struct WarehouseOrphanObjectEntry`, `pub enum WarehouseOrphanObjectKind { OrdinaryArtifact, QueryIndexNode }`, `pub struct WarehouseOrphanBatchEntry`, `pub enum WarehouseOrphanBatchState { CompletePair, BatchOnly, ManifestOnly }`

### 1.3 Five Lightweight Measurement Enums Kept in Clean Core

The five measurement value enums — together with the two copy-only reason payload enums nested directly inside `AttemptPValue` and `PowerStatus` — remain in clean core `types` (zero L2/legacy dependencies) so **L4 `alfars-py` and sibling L3 `alfars-distributed` require zero `alfars_warehouse::legacy` allowlists**:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum FalseDiscoveryRateMethod {
    BenjaminiHochberg,
    BenjaminiYekutieli,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum AttemptNonEvaluationReason {
    PhaseOneIncomplete,
    HoldoutInferenceUnavailable,
    HoldoutObservationReuse,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum AttemptPValue {
    Evaluated { raw_two_sided_p_value: f64 },
    NotEvaluated { reason: AttemptNonEvaluationReason },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum PowerNotEvaluatedReason {
    MissingStandardError,
    NonPositiveStandardError,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum PowerStatus {
    Adequate,
    InadequateForDeclaredEffect,
    NotEvaluated { reason: PowerNotEvaluatedReason },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum OutOfSampleVerdict {
    Fresh,
    Reused,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum MultipleTestingTrigger {
    Cohort(CohortId),
    PolicyRevision(FamilyPolicyId),
}
```

### 1.4 Retired Unused L0b Re-Exports (Stage 1a Pruning Manifest)

The following **9** L0b re-exports have **zero** external callers through `alfars_warehouse::*` and are retired from `alfars-warehouse` in Stage 1a (L0b `alfars-contracts` remains their sole authoritative owner; internal modules import them directly from `alfars_contracts`):

| Retired Re-Export | Authoritative Owner | Baseline Site (`5aaf633`) | External Callers via `alfars_warehouse::*` |
|---|---|---|---|
| `ARTIFACT_CLOSURE_FORMAT_VERSION` | `alfars_contracts::governance::artifact_closure` | `crates/alfars-warehouse/src/lib.rs:21` | `0` |
| `ArtifactClosureIdInputs` | `alfars_contracts::governance::artifact_closure` | `crates/alfars-warehouse/src/lib.rs:21` | `0` |
| `NamespaceHeadKey` | `alfars_contracts::domain_ids::warehouse` | `crates/alfars-warehouse/src/storage.rs:14` | `0` |
| `WarehouseDependencyEdgeId` | `alfars_contracts::domain_ids::warehouse` | `crates/alfars-warehouse/src/storage.rs:15` | `0` |
| `WarehouseIdError` | `alfars_contracts::domain_ids::warehouse` | `crates/alfars-warehouse/src/storage.rs:15` | `0` |
| `CohortAttemptLinkId` | `alfars_contracts::domain_ids::diag` | `crates/alfars-warehouse/src/diag.rs:451` | `0` |
| `FamilyAliasId` | `alfars_contracts::domain_ids::diag` | `crates/alfars-warehouse/src/diag.rs:451` | `0` |
| `SimilaritySnapshotId` | `alfars_contracts::domain_ids::diag` | `crates/alfars-warehouse/src/diag.rs:452` | `0` |
| `W2StatisticalRunId` | `alfars_contracts::domain_ids::diag` | `crates/alfars-warehouse/src/diag.rs:453` | `0` |

### 1.5 Caller-First Audit (`types`)

| `pub` Symbol | Concrete Production Callers (`crate/file:line`) |
|---|---|
| `WAREHOUSE_FORMAT_VERSION` | `crates/alfars-lab/src/factor_research.rs:1295`, `crates/alfars-distributed/src/research.rs:6227`, `crates/alfars-mine/src/tests.rs:1312` |
| `ARTIFACT_STORAGE_FORMAT`, `ARTIFACT_CHUNK_BYTES` | `crates/alfars-lab/src/factor_warehouse.rs:65`, `crates/alfars-warehouse/tests/promotion_and_isolation.rs:18`, `crates/alfars-warehouse/src/store.rs` |
| `warehouse_id_error` | `crates/alfars-lab/src/controlled_opt_full_period.rs:344`, `crates/alfars-warehouse/src/{types,store,checkpoint}.rs` |
| `CanonicalArtifactEncoder` | `crates/alfars-lab/src/{factor_warehouse.rs:67, factor_warehouse_nonevaluable.rs:213}`, `crates/alfars-warehouse/src/{store,parquet_io}.rs` |
| `BytesArtifactEncoder<'a>` *(Stage 2)* | Replaces `OwnerBytesEncoder` at `crates/alfars-lab/src/{factor_warehouse.rs:1804,7725, factor_onboarding.rs:1096, factor_warehouse_streamed.rs:307, factor_warehouse_nonevaluable.rs:268, strat_catalog_source.rs:857, strat_catalog_source_real.rs:1284, local_mine.rs:507, controlled_opt_full_period.rs:711,840}` + `crates/alfars-warehouse/tests/promotion_and_isolation.rs:59` |
| `FactorWarehouseConfig` | `crates/alfars-lab/src/{lib.rs:983, factor_research.rs:1270}`, `crates/alfars-distributed/src/research.rs:1855,1871,5418`, `crates/alfars-py/src/warehouse.rs` (Stage 3) |
| `StablePanelVersion`, `FactorValueManifest`, `PerformanceSnapshot`, `WarehousePayloadRef`, `WarehouseDependencyEdge` | `crates/alfars-lab/src/factor_warehouse.rs:69–82,111–112` |
| `ArtifactWriteContext`, `WarehouseArtifactManifest`, `WarehouseArtifactChunk` | `crates/alfars-lab/src/{factor_warehouse.rs:67,80, factor_research.rs:1690, strat_catalog_source.rs:20, local_mine.rs:20, controlled_opt_full_period.rs:13}`, `crates/alfars-distributed/src/research.rs:7856` |
| `WarehouseEntityKind`, `WarehouseRow`, `WarehouseBatchTrigger`, `WarehouseBatchDraft`, `WarehouseBatch`, `WarehouseBatchCommit`, `WarehouseQueryRoots`, `NamespaceHeadRecord` | `crates/alfars-lab/src/{factor_warehouse.rs:72–82, factor_onboarding.rs:39}`, `crates/alfars-mine/src/lib.rs:66`, `crates/alfars-distributed/src/golden4_tests.rs:1177` |
| `FamilyQueryIndexEntry`, `FamilyQueryIndexCursor`, `FamilyQueryIndexPage`, `FamilyQueryIndexKind`, `FamilyQueryIndexValue`, `FamilyQueryIndexNode` | `crates/alfars-lab/src/factor_warehouse.rs:70–71,6266,6341`, `crates/alfars-mine/src/lib.rs:65` |
| `WarehouseQuery`, `WarehouseCursor`, `WarehousePage` | `crates/alfars-lab/src/{factor_warehouse.rs:82,1146, factor_onboarding.rs:38}`, `crates/alfars-distributed/src/golden4_tests.rs:1176` |
| `PreparedArtifact`, `PreparedFamilyProjectionDelta`, `PreparedWarehouseBatch` | `crates/alfars-lab/src/{factor_warehouse.rs:74, controlled_opt_full_period.rs:13}`, `crates/alfars-warehouse/src/{store,checkpoint}.rs` |
| `WarehouseOrphanAuditPage`, `WarehouseOrphanObjectEntry`, `WarehouseOrphanObjectKind`, `WarehouseOrphanBatchEntry`, `WarehouseOrphanBatchState` | `crates/alfars-warehouse/src/store.rs` (`WarehouseOrphanAuditSession::next_page`), `crates/alfars-warehouse/tests/public_api_contract.rs` |
| `FalseDiscoveryRateMethod` | `crates/alfars-py/src/{factor_warehouse.rs:412,485, cluster_warehouse.rs:52,751}`, `crates/alfars-distributed/src/research.rs:5803`, `crates/alfars-lab/src/factor_onboarding.rs:2042` |
| `PowerStatus`, `PowerNotEvaluatedReason` | `crates/alfars-py/src/factor_warehouse.rs:589–593`, `crates/alfars-lab/src/factor_warehouse.rs:74` |
| `OutOfSampleVerdict` | `crates/alfars-py/src/factor_warehouse.rs:597–600`, `crates/alfars-lab/src/factor_warehouse.rs:72` |
| `AttemptPValue`, `AttemptNonEvaluationReason` | `crates/alfars-py/src/factor_warehouse.rs:684–687`, `crates/alfars-warehouse/src/legacy/w2_diag.rs` |
| `MultipleTestingTrigger` | `crates/alfars-py/src/factor_warehouse.rs:955–956`, `crates/alfars-lab/src/factor_warehouse.rs:3803,5908,6571` |

---

## 2. `fs_adapter` — Cross-Platform L1 Persistence Bridge & Concurrency Hardening

`fs_adapter` (`crates/alfars-warehouse/src/fs_adapter.rs`, strictly crate-internal `pub(crate)` surface) depends strictly on `crate::types`, L0a `Sha256Sink`, and clean core L1 `alfars-persistence` (`fs::unix`, `fs::windows`, `fs::sync_directory`, `atomic::{AtomicWriteOptions, write_bytes_atomic, remove_stale_file_at_fd, cleanup_closed_staging_dirs_nofollow}`, `PersistenceError`). It replaces the monolithic `factor_warehouse_windows.rs` `#[path]` include and scattered OS helpers in `storage.rs`.

### 2.1 In-Process Writer Lock Map — `Weak`-Pruned `std::sync::Mutex` (Defect #6, Eliminates `parking_lot`)

Replaces `OnceLock<StdMutex<HashMap<PathBuf, Arc<parking_lot::Mutex<()>>>>>` (`storage.rs:6305`, which grew without bound and pinned `parking_lot`) with a `Weak`-pruned standard-library table:

```rust
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, Weak};

static LOCAL_WRITER_MUTEXES: OnceLock<Mutex<HashMap<PathBuf, Weak<Mutex<()>>>>> = OnceLock::new();
```

- **Acquisition Protocol (`pub(crate) fn try_acquire_local_writer_mutex(key: &PathBuf) -> Result<LocalWriterMutexGuard, PersistenceError>`)**:
  1. Lock the map; opportunistically prune expired entries (`map.retain(|_, weak| weak.strong_count() > 0)`).
  2. Upgrade existing `Weak` entry or allocate a new `Arc<Mutex<()>>`, storing `Arc::downgrade(&arc)` under `key`.
  3. Call `arc.try_lock()`:
     - `Ok(guard)` → return RAII guard holding `(Arc<Mutex<()>>, MutexGuard)`.
     - `Err(TryLockError::WouldBlock)` → `Err(PersistenceError::WriterBusy)`.
     - `Err(TryLockError::Poisoned(_))` → `Err(PersistenceError::Internal("warehouse local writer mutex poisoned".into()))`.
  4. On guard drop, the last strong `Arc` drops and subsequent acquisitions prune the dead `Weak` entry, guaranteeing $O(\text{active stores})$ memory.
- **Unified Coverage**: BOTH ordinary `with_writer_lock` AND `legacy::execution_storage`'s `with_execution_writer_lock` acquire this same in-process mutex before acquiring OS locks (closing Defect #6's asymmetric lock bypass).
- **Windows `windows_root` cache**: `LocalWarehouseInner::windows_root` switches from `parking_lot::Mutex` to `std::sync::Mutex`, permitting complete removal of `parking_lot` from `crates/alfars-warehouse/Cargo.toml`.

### 2.2 Unified L1 `validate_local_filesystem` (Defect #7 — Eliminates `Command::new("stat")`)

- **L1 Upstream Promotion (`crates/alfars-persistence/src/fs/unix.rs:539`)**:
  - Promote `alfars_persistence::fs::unix::validate_local_filesystem<Fd: AsFd>(fd: Fd) -> Result<(), PersistenceError>` from `pub(crate)` to `pub`, expanding its Linux `fstatfs` `REJECTED_MAGIC` table to the exact **19-entry superset** merging L1's 12 remote/virtual constants (`unix.rs:546–559`) and `alfars-warehouse`'s 10 network/cluster constants (`storage.rs:15429–15438`):

| Hex Magic | Filesystem | Origin |
|---|---|---|
| `0x0000_6969` | NFS (`NFS_SUPER_MAGIC`) | L1 + Warehouse |
| `0x0000_517b` | SMB (`SMB_SUPER_MAGIC`) | L1 + Warehouse |
| `0xff53_4d42` | CIFS (`CIFS_SUPER_MAGIC`) | L1 + Warehouse |
| `0xfe53_4d42` | SMB2 (`SMB2_SUPER_MAGIC`) | Warehouse |
| `0x6e66_7364` | NFSD (`NFSD_SUPER_MAGIC`) | Warehouse |
| `0x00c3_6400` | CephFS (`CEPH_SUPER_MAGIC`) | Warehouse |
| `0x4750_4653` | GPFS / Spectrum Scale | Warehouse |
| `0x0bd0_0bd0` | Lustre (`LL_SUPER_MAGIC`) | Warehouse |
| `0xaad7_aaea` | PanFS | Warehouse |
| `0xbeef_dead` | Cluster/network FS sentinel | Warehouse |
| `0x6573_5546` | FUSE (`FUSE_SUPER_MAGIC`, incl. sshfs/glusterfs) | L1 |
| `0x794c_7630` | OverlayFS (`OVERLAYFS_SUPER_MAGIC`) | L1 |
| `0x0000_9fa0` | `proc` | L1 |
| `0x6265_6572` | `sysfs` | L1 |
| `0x0000_1cd1` | `devpts` | L1 |
| `0x7363_6673` | `securityfs` | L1 |
| `0x6462_6720` | `debugfs` | L1 |
| `0x0027_e0eb` | `cgroup` | L1 |
| `0x6367_7270` | `cgroup2` | L1 |

- **Behavior in `fs_adapter` (`pub(crate) fn validate_local_root_fd(path: &Path) -> Result<(), PersistenceError>`)**:
  - **Linux**: Opens `path` with `alfars_persistence::fs::unix::open_dir_nofollow(path)` and delegates directly to `alfars_persistence::fs::unix::validate_local_filesystem(&dir_fd)`. Deletes `std::process::Command::new("stat")` completely (`0` production subprocesses).
  - **Note on Container CI**: If `fsync_fd` probe is invoked on a read-only mount or test fixture, `validate_local_filesystem` runs identically to L1 `CheckpointStore`'s local directory validation; `open_dir_nofollow` fails closed on symlinks with `PersistenceError::UnsupportedFilesystem`.
  - **Windows**: Delegates to `alfars_persistence::fs::windows::WindowsStableDirectory::open(path)` (which already enforces local fixed drive & reparse-point rejection).

### 2.3 `O_NOFOLLOW` Lock Descriptor Opens (Defect #6)

All lock descriptors (`locks/writer.lock`, `locks/maintenance.lock`, `locks/distributed-authority.lock`, and checkpoint `lease` files) MUST open through `fs_adapter::open_lock_nofollow(parent_dir, name, create, writable)`:
- **Linux**: Anchors parent directory via `open_dir_nofollow` and opens the lock file via `openat_fd` with `UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC` plus:
  - `UnixOpenFlags::RDWR` (and `UnixOpenFlags::CREATE` when `create == true`, mode `0o600`) for writable lock acquisition;
  - `UnixOpenFlags::RDONLY` (never `CREATE` or `RDWR`) for read-only verification paths (`execution_verify_initialized`, closing Defect #2).
  - Verifies via `fstat_fd` that `stat.is_file && !stat.is_symlink && stat.nlink == 1` before returning `File::from(fd)`.
  - Never uses raw `std::fs::OpenOptions::open` on lock paths.
- **Windows**: Opens through `alfars_persistence::fs::windows` non-following lock handles (`FILE_FLAG_OPEN_REPARSE_POINT`, rejecting symlinks/junctions) with read-only vs. read-write access matching `writable`.

### 2.4 Single Unified Atomic Head Writer & Atomic `publication-generation.meta` (Defects #4 & #8)

- **Single Unified Atomic Head Writer (`pub(crate) fn write_atomic_head_file(dir: &AnchoredDir, temp_name: &str, target_name: &str, bytes: &[u8]) -> Result<(), PersistenceError>`)**:
  - Replaces all three baseline duplicates (`storage.rs::write_fixed_head_file`, `factor_warehouse_checkpoint.rs::CheckpointDirectory::write_head`, and `storage.rs::execution_linux_write_head`).
  - Validates `temp_name` is a strictly allowlisted reserved temp name (`".publication-generation.tmp"`, `".namespace-head.tmp"`, or `".head.tmp"`) and `target_name` is a single normal filename with zero path separators.
  - Sequence on Linux (anchored at `dir_fd`):
    1. Clean any stale reserved temp via `alfars_persistence::atomic::remove_stale_file_at_fd(&dir_fd, temp_name, true)`.
    2. Create `temp_name` via `openat_fd(&dir_fd, temp_name, WRONLY | CREATE | EXCL | NOFOLLOW | CLOEXEC, 0o600)`.
    3. `write_all(bytes)` + `sync_all()` + close fd.
    4. Atomically replace `target_name` via `renameat_fd(&dir_fd, temp_name, &dir_fd, target_name)`.
    5. `fsync_fd(&dir_fd)` to make the directory entry durable.
  - Sequence on Windows: Equivalent atomic temp create (`OPEN_REPARSE_POINT`) → write → `sync_all` → atomic replace (`MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH` via L1 `alfars-persistence`) → directory revalidate.
- **Atomic `publication-generation.meta` Creation (Defect #4)**:
  - Replaces non-atomic direct `openat_fd(..., "publication-generation.meta", WRONLY | CREATE | EXCL, 0o600)` + `write_all` (`storage.rs:7729–7745`) with:
    1. Write canonical generation-0 bytes to `".publication-generation.tmp"` via `openat_fd(..., WRONLY | CREATE | EXCL | NOFOLLOW | CLOEXEC, 0o600)` + `write_all` + `sync_all` + close.
    2. Publish non-destructively via `alfars_persistence::fs::unix::renameat_noreplace_fd(&heads_fd, ".publication-generation.tmp", &heads_fd, "publication-generation.meta")`:
       - `Ok(())` → `fsync_fd(&heads_fd)`.
       - `Err(AlreadyExists)` → unlink `".publication-generation.tmp"` via `unlinkat_fd` and verify existing `"publication-generation.meta"` via `read_publication_generation()`.
    3. Guarantees that no crash between `O_CREAT` and `write_all` can ever leave a 0-byte or half-written `publication-generation.meta` visible in `heads/`.

### 2.5 `renameat_noreplace` Immutable Promotion (Defect #8)

Replaces raw `std::fs::rename(&object.staged_path, &object.final_path)` overwrites in `promote_immutable` (`storage.rs:10931`) and `promote_prevalidated_immutable` (`storage.rs:10962`):
- **Linux**: Opens both staged parent directory and final parent directory via `open_dir_nofollow`, then invokes `alfars_persistence::fs::unix::renameat_noreplace_fd(&staged_dir, staged_name, &final_dir, final_name)`:
  - `Ok(())`: verifies final file metadata (and full SHA-256 via `Sha256Sink` in `promote_immutable`, length check in `promote_prevalidated_immutable`), then cleans up empty `staging/<attempt>` directory.
  - `Err(AlreadyExists)`: never overwrites the existing immutable object; verifies existing final object matches `(byte_len, file_sha256)` (returning `Ok(())` and removing redundant staged file + empty `staging/<attempt>` dir on match, or `Err(PersistenceError::Collision(...))` on mismatch).
- **Windows**: Preserves no-clobber link/rename semantics via L1 `alfars-persistence::fs::windows` without overwriting differing content.

### 2.6 TOCTOU-Free `validate_heads_directory_shape`, Synchronized `format` Init & Staging Cleanup (Defects #3 & #9)

- **TOCTOU-Free `validate_heads_directory_shape(exclusive_lock_held: bool)` (Defect #3)**:
  - **Root cause**: Calling `statat_nofollow_fd(&heads_fd, name)` (Linux `storage.rs:7956`) or `open_checkpoint_head(&entry.path())` (Windows `factor_warehouse_windows.rs:555, 788`) outside `with_writer_lock` raced with concurrent writers renaming/unlinking `.publication-generation.tmp` and `.namespace-head.tmp`, turning transient `ENOENT` into fatal `Internal` / `WriterBusy` errors.
  - **Contract**:
    - Validate every directory entry's filename against the closed allowlist (`"publication-generation.meta"`, `".publication-generation.tmp"`, `".namespace-head.tmp"`, or `<64-hex>.head`). Any foreign filename fails closed immediately with `PersistenceError::Integrity`.
    - When `name` is a reserved temp (`".publication-generation.tmp"` | `".namespace-head.tmp"`):
      - If `!exclusive_lock_held` (e.g., `initialize()` preflight or `validate_readonly_root()`): a `NotFound` (`ENOENT`) from `statat_nofollow_fd` / `open_checkpoint_head` MUST be treated as a benign concurrent rename completion (`return Ok(())`), NOT an error.
      - If `exclusive_lock_held` (inside `with_writer_lock` / `with_execution_writer_lock`): `NotFound` is impossible under the lock and any foreign non-file / `nlink != 1` shape fails closed with `PersistenceError::Integrity`; reserved temps are immediately reconciled before the critical section executes.
- **Synchronized `format` Initialization (Defect #9a)**:
  - Replaces the racy `if format_path.exists() { read } else { write_atomic_bytes }` (`storage.rs:6721–6729`) with atomic create-or-verify: attempt `renameat_noreplace_fd` of a temp file containing `LOCAL_STORE_FORMAT` to `<root>/format` + `fsync(root)`; on `AlreadyExists`, unlink the temp file and read-verify that `<root>/format` equals `LOCAL_STORE_FORMAT` (rejecting mismatches with `PersistenceError::Integrity`).
- **Unconditional Empty `staging/<attempt>` Cleanup on Deduplicated Puts (Defect #9b)**:
  - In `FactorWarehouseStore::put_artifact` (`storage.rs:6852–6860`), do NOT create `staging/<attempt>` until confirming `final_path` does not already exist; if a concurrent writer races and creates `final_path` before promotion, remove the staged artifact file and `remove_dir` the empty `staging/<attempt>` directory unconditionally.

---

## 3. `parquet_io` & `query_index` — Synchronous Parquet Codecs & Path-Copy B-Tree Index

### 3.1 `parquet_io` (`→ {types, fs_adapter}`, `arrow`, `parquet`, `bytes`, L0a `Sha256Sink`)

Owns all synchronous Arrow/Parquet schemas, writers, and readers with **zero `tokio`**, **zero `datafusion`**, and **zero `sha2`**:

- **Schema Constants (internal)**:
  - `ARTIFACT_PARQUET_SCHEMA = "alfars.factor-warehouse.artifact-parquet-1"`
  - `QUERY_INDEX_PARQUET_SCHEMA = "alfars.factor-warehouse.query-index-parquet-1"`
  - `BATCH_PARQUET_SCHEMA = "alfars.factor-warehouse.batch-parquet-2"`
  - `BATCH_COMMIT_PARQUET_SCHEMA = "alfars.factor-warehouse.batch-commit-parquet-2"`
  - `ORPHAN_SNAPSHOT_PARQUET_SCHEMA = "alfars.factor-warehouse.orphan-snapshot-parquet-1"`
- **Panic-Free Compression Construction**:
  - Replaces `parquet::basic::ZstdLevel::try_new(1).expect("fixed valid ZSTD level")` (`storage.rs:10120`) with:
    ```rust
    let zstd = parquet::basic::ZstdLevel::try_new(1)
        .map_err(|error| PersistenceError::Internal(format!("invalid ZSTD level: {error}")))?;
    ```
  - Eliminates the crate's sole remaining production `.expect()`.
- **Streaming SHA-256 via L0a `Sha256Sink`**:
  - Replaces all `sha2::Sha256` hashers across `ArtifactPlanningSink`, `ArtifactEmissionSink`, `WarehouseArtifactReader`, and file checksumming with `alfars_core::codec::canonical_json::Sha256Sink`.
- **Public Streaming Reader (`WarehouseArtifactReader`)**:
  ```rust
  pub struct WarehouseArtifactReader { /* private fields */ }

  impl WarehouseArtifactReader {
      pub fn first_writer_context(&self) -> &ArtifactWriteContext;
      // pub(crate) constructor for bounded execution SerializedFileReader without any core -> legacy edge:
      pub(crate) fn from_bounded_serialized(/* ... */) -> Self;
      pub(crate) fn execution_retained_decoder_heap(&self) -> Option<usize>;
  }

  impl std::io::Read for WarehouseArtifactReader { /* ... */ }
  ```
  - Verifies every chunk hash against `manifest.ordered_chunk_hashes[chunk_index]` and final complete SHA-256 against `manifest.complete_payload_sha256` on EOF before returning `Ok(0)`.
  - **Zero `core → legacy` Back-Edge**: `parquet_io` defines a small `pub(crate) struct BoundedChunkFile` implementing `parquet::file::reader::ChunkReader` (wrapping `WarehouseFile`, `maximum_span`, and `physical_length`) so `legacy::execution_storage` constructs `WarehouseArtifactReader` via `from_bounded_serialized` without `parquet_io` importing anything from `legacy/`.
  - Eliminates production `unreachable!` at `storage.rs:12424` with an explicit typed `PersistenceError::Integrity` branch.

### 3.2 `query_index` (`→ {types, parquet_io}`)

Owns the immutable copy-on-write B-tree query index (`QUERY_INDEX_FANOUT = 128`, `QUERY_INDEX_SPLIT = 64`), cursor serialization/validation, and synchronous Parquet leaf reader:

- **Core Responsibilities (strictly `pub(crate)` functions invoked by `store`)**:
  - `canonical_empty_query_root(kind: FamilyQueryIndexKind) -> Result<WarehouseArtifactId, PersistenceError>`
  - `path_copy_insert(...)` — immutable copy-on-write insertion with deterministic node splitting, validating strictly sorted keys and `max_batch_metadata_rows`.
  - `query_family_index_root(...)`, `query_family_index_root_after_key(...)`, `lookup_query_index_entry(...)`, and `collect_generic_query_entries_parquet(...)` — synchronous Parquet leaf traversal with zero `tokio`/`datafusion` and verified node fingerprint checks.
  - `validate_query_index_key`, `validate_query_index_seek_key`, `validate_query_index_value`, `validate_family_index_reference`, `warehouse_query_fingerprint`, `cursor_for_row`, and `row_matches_query`.
  - Eliminates production `unreachable!` at `storage.rs:8882` with explicit exhaustive `match` arms.
- **Test-Only Instrumentation Demotion**:
  - `WarehouseQueryReadStats`, `reset_warehouse_query_read_stats`, and `warehouse_query_read_stats` (`storage.rs:56–82`, currently `#[cfg(test)] pub`) have **zero** external callers and are demoted to `#[cfg(test)] pub(crate)`.

---

## 4. `store` — `FactorWarehouseStore`, `FactorWarehouseView`, `WarehouseAuthorityLease` & Mode Isolation

`store` (`crates/alfars-warehouse/src/store.rs`) depends strictly on `crate::{types, fs_adapter, parquet_io, query_index}`, L0b `WarehouseMode`, and clean core `alfars_persistence::PersistenceError`. It holds **zero** `alfars_persistence::legacy::research_transfer` imports and **zero** CR-183a `execution_*` methods.

### 4.1 `FactorWarehouseStore` Public Contract

```rust
#[derive(Clone)]
pub struct FactorWarehouseStore { /* Arc<LocalWarehouseInner> */ }

impl FactorWarehouseStore {
    pub fn open(config: &FactorWarehouseConfig) -> Result<Self, PersistenceError>;
    pub fn open_research_rw(config: &FactorWarehouseConfig) -> Result<Self, PersistenceError>;
    pub fn open_production_ro(config: &FactorWarehouseConfig) -> Result<Self, PersistenceError>;
    pub fn open_with_mode(
        config: &FactorWarehouseConfig,
        mode: WarehouseMode,
    ) -> Result<Self, PersistenceError>;

    pub fn config(&self) -> &FactorWarehouseConfig;
    pub fn mode(&self) -> WarehouseMode;

    // Mutating operations (all fail closed with PersistenceError::ReadOnlyViolation on ProductionRo):
    pub fn initialize(&self) -> Result<(), PersistenceError>;
    pub fn claim_namespace(
        &self,
        family_id: &WarehouseForeignId,
        context: &ArtifactWriteContext,
    ) -> Result<NamespaceHeadRecord, PersistenceError>;
    pub fn put_artifact(
        &self,
        encoder: &dyn CanonicalArtifactEncoder,
        context: &ArtifactWriteContext,
    ) -> Result<PreparedArtifact, PersistenceError>;
    pub fn prepare_batch(
        &self,
        draft: WarehouseBatchDraft,
        family_projection: PreparedFamilyProjectionDelta,
        artifacts: &[PreparedArtifact],
        context: &ArtifactWriteContext,
    ) -> Result<PreparedWarehouseBatch, PersistenceError>;
    pub fn publish_batch(&self, prepared: &PreparedWarehouseBatch) -> Result<(), PersistenceError>;
    pub fn path_copy_family_index(
        &self,
        root: &WarehouseArtifactId,
        kind: FamilyQueryIndexKind,
        entries: &[FamilyQueryIndexEntry],
        context: &ArtifactWriteContext,
    ) -> Result<(WarehouseArtifactId, Vec<PreparedArtifact>), PersistenceError>;
    pub fn begin_orphan_audit(&self) -> Result<WarehouseOrphanAuditSession, PersistenceError>;

    // Exclusive single-coordinator authority lease (Linux; replaces open_coordinator_authority):
    #[cfg(target_os = "linux")]
    pub fn open_authority_lease(
        &self,
        binding_bytes: &[u8],
        validate_external: impl FnOnce(bool) -> Result<(), PersistenceError>,
        commit_external: impl FnOnce() -> Result<(), PersistenceError>,
    ) -> Result<WarehouseAuthorityLease, PersistenceError>;

    // Read-only operations (zero filesystem writes on ProductionRo):
    pub fn committed_view(&self) -> Result<FactorWarehouseView, PersistenceError>;
    pub fn committed_batch(&self, id: &WarehouseBatchId) -> Result<WarehouseBatch, PersistenceError>;
    pub fn open_artifact(&self, id: &WarehouseArtifactId) -> Result<WarehouseArtifactReader, PersistenceError>;
    pub fn open_owner_bound_artifact(
        &self,
        id: &WarehouseArtifactId,
        owner_kind: WarehouseEntityKind,
        expected_artifact_kind: &str,
        expected_semantic_version: &str,
    ) -> Result<WarehouseArtifactReader, PersistenceError>;
    pub fn committed_entity_rows_exact(
        &self,
        entity_kind: WarehouseEntityKind,
        entity_id: &str,
    ) -> Result<Vec<WarehouseRow>, PersistenceError>;
    pub fn rows(&self, query: &WarehouseQuery) -> Result<WarehousePage, PersistenceError>;
}
```

### 4.2 `WarehouseAuthorityLease` & Double Legacy Exit #1 (Defect #5 Closure)

Replaces `FactorWarehouseCoordinatorAuthority` (`storage.rs:5913–5933`) and `open_coordinator_authority` (`storage.rs:6554–6684`), exiting `alfars_persistence::legacy::research_transfer` **100% crate-wide** in Stage 1a:

```rust
/// Cluster-agnostic exclusive single-coordinator authority lease over a
/// `ResearchRw` [`FactorWarehouseStore`].
///
/// Enforces fail-closed release ordering on `Drop`: in-process authority state
/// is cleared strictly BEFORE the OS `flock` descriptor is dropped.
pub struct WarehouseAuthorityLease {
    store: FactorWarehouseStore,
    #[cfg(target_os = "linux")]
    lock_file: Option<std::fs::File>,
}

impl Drop for WarehouseAuthorityLease {
    fn drop(&mut self) {
        // Defect #5 fix: invalidate in-process authority state BEFORE dropping
        // the OS flock so no writer can observe state == 2 without holding the lock.
        self.store
            .inner
            .coordinator_authority_state
            .store(0, std::sync::atomic::Ordering::Release);
        #[cfg(target_os = "linux")]
        drop(self.lock_file.take());
    }
}
```

- **Exact Acquisition Ordering (`open_authority_lease`)**:
  1. `self.require_writable("open_authority_lease")?` (rejects `ProductionRo` fail-closed).
  2. `self.initialize()?`.
  3. Atomic CAS `coordinator_authority_state`: `0 -> 1` (`AcqRel` / `Acquire`); failure returns `Err(PersistenceError::AuthorityBusy)`.
  4. Validate `binding_bytes` is non-empty.
  5. Open `locks/distributed-authority.lock` via `fs_adapter::open_lock_nofollow(..., create: false, writable: true)` (`O_NOFOLLOW`, closing Defect #6) and acquire `flock_fd(&lock_file, UnixLockMode::ExclusiveNonBlocking)` (`WouldBlock` → `AuthorityBusy`).
  6. Inspect `distributed-authority-binding-v1` (`is_file && !is_symlink && nlink == 1`):
     - If present and stored bytes `!= binding_bytes` → `Err(PersistenceError::AuthorityBindingMismatch(...))`.
     - Let `marker_exists = stored.is_some()`.
  7. Invoke `validate_external(marker_exists)?` (caller validates external journal binding consistency and rejects `(!marker_exists && journal_exists)` with `AuthorityBindingMismatch`).
  8. If `!marker_exists`: write `distributed-authority-binding-v1` atomically via L1 `write_bytes_atomic` (`0o600`, `sync_parent: true`) + `sync_directory`.
  9. Invoke `commit_external()?` (caller commits journal checkpoint via `insert_if_absent_exact`).
  10. Transition `coordinator_authority_state`: `1 -> 2` (`Ordering::Release`) and return `Ok(WarehouseAuthorityLease)`.
  11. **Fail-Closed Error Cleanup**: On any `Err` in steps 4–9, reset `coordinator_authority_state` to `0` (`Ordering::Release`) **strictly before** dropping `lock_file`.
- **Relocation of `FactorWarehouseCoordinatorAuthority` to `alfars-distributed`**:
  - `crates/alfars-distributed/src/research.rs` defines `pub struct FactorWarehouseCoordinatorAuthority { _lease: alfars_warehouse::WarehouseAuthorityLease, binding: ResearchCoordinatorAuthorityBinding }` with `pub fn open(warehouse, binding, journal, transfer)` and `pub fn binding(&self) -> &ResearchCoordinatorAuthorityBinding`, replacing `crates/alfars-distributed/src/research.rs:1213, 1551–1553`.
  - `"alfars-warehouse"` is removed from `tools/policy.toml [architecture.legacy_quarantine]."alfars_persistence::legacy::research_transfer"`.

### 4.3 `FactorWarehouseView` & `WarehouseOrphanAuditSession`

- **`FactorWarehouseView`**:
  - `pub fn head(&self) -> &NamespaceHeadRecord`
  - `pub fn query_family_index(&self, family_id: &WarehouseForeignId, kind: FamilyQueryIndexKind, after: Option<&FamilyQueryIndexCursor>, limit: usize) -> Result<FamilyQueryIndexPage, PersistenceError>`
  - `pub fn query_family_index_after_key(&self, family_id: &WarehouseForeignId, kind: FamilyQueryIndexKind, exclusive_key: Option<Vec<u8>>, limit: usize) -> Result<FamilyQueryIndexPage, PersistenceError>`
  - `pub fn lookup_family_index(&self, family_id: &WarehouseForeignId, kind: FamilyQueryIndexKind, key: &[u8]) -> Result<Option<FamilyQueryIndexEntry>, PersistenceError>`
  - `pub fn current_release_decision_row(&self, release_id: &WarehouseForeignId) -> Result<Option<WarehouseRow>, PersistenceError>`
- **`WarehouseOrphanAuditSession`**:
  - `pub fn next_page(&mut self, limit: usize) -> Result<WarehouseOrphanAuditPage, PersistenceError>`
  - `pub fn close(mut self) -> Result<(), PersistenceError>`
  - `impl Drop for WarehouseOrphanAuditSession` (best-effort no-follow cleanup of `staging/maintenance/audit-<uuid>` before releasing `locks/maintenance.lock`).

### 4.4 `WarehouseMode::{ResearchRw, ProductionRo}` Isolation Truth Table

| Operation Category | `WarehouseMode::ResearchRw` | `WarehouseMode::ProductionRo` |
|---|---|---|
| `initialize`, `claim_namespace`, `put_artifact`, `prepare_batch`, `publish_batch`, `path_copy_family_index`, `begin_orphan_audit`, `open_authority_lease` | Allowed (acquires writer/maintenance/authority locks) | **Fail-closed `Err(PersistenceError::ReadOnlyViolation)`** before touching filesystem |
| `checkpoint_lease`, `save_checkpoint` (`checkpoint.rs`) | Allowed | **Fail-closed `Err(PersistenceError::ReadOnlyViolation)`** before touching filesystem |
| `plan_execution_artifact`, `put_execution_artifact`, `execution_checkpoint_lease`, `save_execution_checkpoint` (`legacy::execution_storage`, Linux, Windows & non-Linux stubs) | Allowed | **Fail-closed `Err(PersistenceError::ReadOnlyViolation)`** before touching filesystem (Defect #1 fix) |
| `promote_closure` (`promotion.rs`) | Allowed | **Fail-closed `Err(ClosureError::ReadOnlyViolation)`** |
| `admit_promoted_closure` (`promotion.rs`) | **Fail-closed `Err(ClosureError::ModeMismatch)`** | Allowed (zero writes to target warehouse) |
| `BlobRetentionPolicy::sweep_for_warehouse` (`retention.rs`) | Allowed | **Fail-closed `Err(PersistenceError::ReadOnlyViolation)`** |
| `committed_view`, `committed_batch`, `open_artifact`, `open_owner_bound_artifact`, `committed_entity_rows_exact`, `rows`, `checkpoint`, `open_checkpoint_artifact`, `reopen_checkpoint_artifact` | Allowed | Allowed via `validate_readonly_root()` with **zero filesystem writes**, zero `O_RDWR` opens, and zero write-side `sync_all()` |

### 4.5 Caller-First Audit (`store`)

| `pub` Symbol | Concrete Production Callers (`crate/file:line`) |
|---|---|
| `FactorWarehouseStore` (`open`, `open_research_rw`, `open_production_ro`, `open_with_mode`, `config`, `mode`) | `crates/alfars-lab/src/{lib.rs:349,697,986, factor_research.rs:1428, factor_warehouse.rs:70}`, `crates/alfars-distributed/src/research.rs:1521,1899`, `crates/alfars-warehouse/src/{promotion,retention,checkpoint}.rs`, `crates/alfars-py/src/warehouse.rs` (Stage 3) |
| `initialize`, `claim_namespace`, `put_artifact`, `prepare_batch`, `publish_batch`, `path_copy_family_index` | `crates/alfars-lab/src/{factor_warehouse.rs, factor_research.rs, factor_onboarding.rs, strat_catalog_source.rs, local_mine.rs}` |
| `committed_view`, `committed_batch`, `open_artifact`, `open_owner_bound_artifact`, `committed_entity_rows_exact`, `rows` | `crates/alfars-lab/src/{factor_warehouse.rs:1146,6250,6780, factor_onboarding.rs:38}`, `crates/alfars-mine/src/lib.rs:65`, `crates/alfars-distributed/src/golden4_tests.rs:1176` |
| `open_authority_lease`, `WarehouseAuthorityLease` | `crates/alfars-distributed/src/research.rs:1213,1551` (`FactorWarehouseCoordinatorAuthority::open`) |
| `begin_orphan_audit`, `WarehouseOrphanAuditSession` (`next_page`, `close`) | `crates/alfars-warehouse/tests/public_api_contract.rs` + `crates/alfars-warehouse/src/store.rs` unit tests *(existing public orphan-audit API retained for maintenance operators)* |
| `FactorWarehouseView` (`head`, `query_family_index`, `query_family_index_after_key`, `lookup_family_index`, `current_release_decision_row`) | `crates/alfars-lab/src/factor_warehouse.rs:6264,6339`, `crates/alfars-mine/src/lib.rs:65` |

---

## 5. `checkpoint`, `promotion`, `retention` — Orthogonal Core Planes

These three modules are mutually orthogonal (`checkpoint ⊥ promotion ⊥ retention`) and sit cleanly above `store`.

### 5.1 `checkpoint` (`→ {types, fs_adapter, store}`)

Dissolves the `{storage ↔ factor_warehouse_checkpoint ↔ factor_warehouse_windows}` SCC into an acyclic core module owning ordinary CR-115 checkpoints (CR-183a `execution_*` checkpoints move to `legacy::execution_storage` in [declarative-and-legacy.md](declarative-and-legacy.md)):

```rust
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseCheckpoint {
    pub format_version: u16,
    pub namespace: String,
    pub key: WarehouseForeignId,
    pub revision: u64,
    pub previous_fingerprint: Option<String>,
    pub state: WarehouseArtifactManifest,
    pub artifacts: Vec<WarehouseArtifactManifest>,
    pub deterministic_fingerprint: String,
}

impl WarehouseCheckpoint {
    pub fn validate(&self) -> Result<(), PersistenceError>;
}

/// Non-clonable, non-serializable OS lease descriptor released strictly on Drop.
pub struct WarehouseCheckpointLease { /* private WarehouseFile */ }
```

- **Store Extension Methods (in `checkpoint.rs` — core module; zero split `legacy/` impls)**:
  - `FactorWarehouseStore::checkpoint(&self, key: &WarehouseForeignId) -> Result<Option<WarehouseCheckpoint>, PersistenceError>`
  - `FactorWarehouseStore::checkpoint_lease(&self, key: &WarehouseForeignId) -> Result<WarehouseCheckpointLease, PersistenceError>` (enforces `self.require_writable("checkpoint_lease")?` and `O_NOFOLLOW` lock open)
  - `FactorWarehouseStore::save_checkpoint(&self, key: &WarehouseForeignId, expected_previous: Option<&str>, state: &PreparedArtifact, artifacts: &[PreparedArtifact]) -> Result<WarehouseCheckpoint, PersistenceError>` (enforces `self.require_writable("save_checkpoint")?`, unified `fs_adapter` atomic head writer, and `renameat_noreplace` promotion)
  - `FactorWarehouseStore::open_checkpoint_artifact(&self, checkpoint: &WarehouseCheckpoint, id: &WarehouseArtifactId) -> Result<WarehouseArtifactReader, PersistenceError>`
  - `FactorWarehouseStore::reopen_checkpoint_artifact(&self, checkpoint: &WarehouseCheckpoint, id: &WarehouseArtifactId) -> Result<PreparedArtifact, PersistenceError>`
- **Internal `pub(crate) struct CheckpointDirectory`**: Anchors `<root>/checkpoints/<namespace_key>/<key>` via `fs_adapter`, delegates head replacement to the single unified `fs_adapter::write_atomic_head_file`, and is reused cleanly by `legacy::execution_storage`.
- **Note on `finish_checkpoint_recovery` under `ProductionRo`**: When `self.mode().is_read_only()`, `checkpoint()` validates object existence and regular-file shape read-only WITHOUT write-side `fsync_fd` on ancestor directories, preserving zero-write `ProductionRo` semantics.
- **Concrete Production Callers**:
  - `WarehouseCheckpoint`, `WarehouseCheckpointLease`, `checkpoint`, `checkpoint_lease`, `save_checkpoint`, `open_checkpoint_artifact`, `reopen_checkpoint_artifact`: `crates/alfars-lab/src/factor_onboarding.rs:1232` (`WarehouseCheckpointLease`, ordinary checkpoints) and `crates/alfars-lab/src/controlled_opt_full_period.rs:97,381,812` (`WarehouseCheckpoint`).

### 5.2 `promotion` (`→ store`, L3 Depth-0 `alfars-audit`, L1 `CheckpointStore`)

```rust
// Demoted to crate-private `const` (zero external callers; callers use `closure_persistence_key`):
const PROMOTED_CLOSURE_KEY_PREFIX: &str = "artifact-closure/v1/";

/// Canonical L1 checkpoint key (`"artifact-closure/v1/<closure_id>"`) for a promoted closure.
pub fn closure_persistence_key(closure_id: &ArtifactClosureId) -> String;

/// Promote a sealed `ArtifactClosure` out of a `ResearchRw` warehouse via signed `AuditEngine`
/// and L1 `CheckpointStore::insert_if_absent_exact` (idempotent on exact replay; fail-closed on conflict).
pub fn promote_closure(
    source: &FactorWarehouseStore,
    closure: &ArtifactClosure,
    target_namespace: &str,
    actor: &str,
    approval: Option<ApprovalId>,
    audit: &mut AuditEngine,
    persistence: &CheckpointStore,
) -> Result<PromotionReceipt, ClosureError>;

/// Admit a promoted `ArtifactClosure` into a `ProductionRo` warehouse with zero writes to `target`,
/// delegating signed audit verification to `AuditEngine::verify_artifact_promotion`.
pub fn admit_promoted_closure(
    target: &FactorWarehouseStore,
    receipt: &PromotionReceipt,
    audit: &AuditEngine,
    persistence: &CheckpointStore,
    max_bytes: usize,
) -> Result<ArtifactClosure, ClosureError>;
```

- **Fail-Closed Guarantees**:
  - `promote_closure` rejects `source.mode() != WarehouseMode::ResearchRw` (`ClosureError::ReadOnlyViolation`), tampered closures (`ClosureError::IntegrityMismatch`), non-canonical actors/namespaces (`ClosureError::InvalidField`), disabled audit signers (`ClosureError::UnsignedPromotion`), and conflicting persisted bundles at the same key (`ClosureError::PersistenceConflict`). Exact replay of an already-promoted `(closure, binding, actor)` verified by `audit.verify_artifact_promotion` is idempotent.
  - `admit_promoted_closure` rejects `target.mode() != WarehouseMode::ProductionRo` (`ClosureError::ModeMismatch`), non-canonical `receipt.persistence_key` (`ClosureError::InvalidField`), oversized payloads (`max_bytes`), forged/mismatched receipts (`ClosureError::IntegrityMismatch`), and unverified audit bindings (`ClosureError::AuditBindingMismatch`).
- **Concrete Production & Integration Callers**:
  - `closure_persistence_key`, `promote_closure`, `admit_promoted_closure`: Stage 3 L4 `crates/alfars-py/src/warehouse.rs` (`verify_artifact_closure`, `promote_warehouse_closure`), `crates/alfars-warehouse/tests/promotion_and_isolation.rs:23,371,386,416`, and `crates/alfars-warehouse/tests/public_api_contract.rs`.

### 5.3 `retention` (`→ store`, L1 `BlobStore`)

Maintains strict L3 Mark (Policy) vs. L1 Sweep (Mechanism) separation. **Prunes zero-caller `BlobRetentionPolicy::with_promotion_receipt`** (and its unreferenced `promotion_receipts: Vec<PromotionReceipt>` field) in Stage 1a:

```rust
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResearchBlobPin {
    pub label: String,
    pub sha256: String,
}

impl ResearchBlobPin {
    pub fn new(
        label: impl Into<String>,
        sha256: impl Into<String>,
    ) -> Result<Self, PersistenceError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarehouseBlobSweepOutcome {
    pub reachable_count: usize,
    pub report: BlobSweepReport,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BlobRetentionPolicy {
    production_closures: Vec<ArtifactClosure>,
    research_pins: Vec<ResearchBlobPin>,
    explicit_digests: BTreeSet<String>,
}

impl BlobRetentionPolicy {
    #[must_use]
    pub fn new() -> Self;
    #[must_use]
    pub fn with_production_closure(mut self, closure: ArtifactClosure) -> Self;
    #[must_use]
    pub fn with_research_pin(mut self, pin: ResearchBlobPin) -> Self;
    #[must_use]
    pub fn with_explicit_digest(mut self, sha256: impl Into<String>) -> Self;
    pub fn compute_reachable_digests(&self) -> Result<HashSet<String>, PersistenceError>;
    pub fn sweep_blob_store(&self, store: &BlobStore) -> Result<WarehouseBlobSweepOutcome, PersistenceError>;
    pub fn sweep_for_warehouse(
        &self,
        warehouse: &FactorWarehouseStore,
        store: &BlobStore,
    ) -> Result<WarehouseBlobSweepOutcome, PersistenceError>;
}
```

- **Fail-Closed Guarantees**:
  - `compute_reachable_digests` verifies `closure.verify_integrity()` for every retained closure and `is_valid_sha256_hex` for every pin and explicit digest **before** invoking `BlobStore::sweep_unreferenced`, ensuring no invalid retention rule can ever trigger accidental physical deletion.
  - `sweep_for_warehouse` enforces `warehouse.mode() == WarehouseMode::ResearchRw`, returning `Err(PersistenceError::ReadOnlyViolation)` on `ProductionRo` without touching `BlobStore`.
- **Concrete Production & Integration Callers**:
  - `BlobRetentionPolicy`, `ResearchBlobPin`, `WarehouseBlobSweepOutcome`: Stage 3 L4 `crates/alfars-py/src/warehouse.rs` (`sweep_warehouse_blobs`), `crates/alfars-warehouse/tests/blob_retention_sweep.rs:14–15,132`, and `crates/alfars-warehouse/tests/public_api_contract.rs`.

---

## 6. `lib.rs` Facade, Strict Lint Ratchet (`13/21`), Stage 1a/1b Pruning & CI `--lib` Integration

### 6.1 Crate Root Attributes & Thin Facade (`crates/alfars-warehouse/src/lib.rs`)

Locked as the **13th / 21** crate (**2nd L3 crate**) in `tools/policy.toml [strict_lint_ratchet]`:

```rust
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod checkpoint;
pub mod declarative; // added in Stage 2
pub(crate) mod fs_adapter;
pub mod legacy;
pub(crate) mod parquet_io;
pub mod promotion;
pub(crate) mod query_index;
pub mod retention;
pub mod store;
pub mod types;
```

- **Strict Structural Guarantees**:
  - `0` `pub use *` globs (`lib.rs`, `storage.rs`, and `diag.rs` globs all deleted).
  - `0` `#[path = ...]` attributes (`factor_warehouse_checkpoint.rs`, `factor_warehouse_windows.rs`, `factor_warehouse_local_mine_tests.rs`, `diag_streamed.rs` dissolved/deleted).
  - `0` `mod.rs` files (Rust 2024 module style).
  - `0` crate-root re-exports of `crate::legacy::*` (all `legacy::{execution_storage, w2_diag}` symbols MUST be imported via explicit `alfars_warehouse::legacy::*` paths guarded by `tools/policy.toml`).
  - Explicit named crate-root re-exports cover ONLY caller-backed L0b governance/ID types (`ArtifactClosure`, `ArtifactClosureId`, `ArtifactClosureInput`, `ArtifactKind`, `ClosureError`, `PromotionBinding`, `PromotionReceipt`, `WarehouseMode`; `CanonicalFactorValueInput`, `CanonicalMissingReason`, `FactorValueContentId`, `FactorValueId`, `PerformanceSnapshotId`, `WarehouseArtifactId`, `WarehouseBatchId`, `WarehouseForeignId`; `CohortId`, `FamilyPolicyId`, `HypothesisAttemptId`, `HypothesisFamilyId`, `MultipleTestingSnapshotId`, `OutOfSampleLedgerEntryId`) and caller-backed core symbols from `types`, `store`, `checkpoint`, `promotion`, `retention`, `parquet_io::WarehouseArtifactReader`, and (Stage 2) `declarative`.

### 6.2 Stage 1a Dead-Code & Manifest Deletion Manifest

| Target | Disposition | Verification Basis |
|---|---|---|
| `diag.rs::freeze_factor_cohort` (`diag.rs:3075`) | **Delete** | `0` callers workspace-wide (all callers call `FactorCohort::freeze`) |
| `retention.rs::BlobRetentionPolicy::with_promotion_receipt` (`retention.rs:86`) + `promotion_receipts` field | **Delete** | `0` callers workspace-wide |
| `4` orphaned `#[cfg(test)] pub fn` (`verify_legacy_resource_cap`, `verify_genuine_unmeasured_holdout`, `verify_genuine_mixed_oos_images`, `factor_library_onboarding_streamed_cohort_parity`) | **Delete** | `#[cfg(test)]` is never visible to downstream crates; dead uncompiled test sites in `alfars-lab` (`factor_warehouse_nonevaluable.rs:627,1088,1388`, `scheduler.rs:12003`) are cleaned up or aligned in lockstep |
| `crates/alfars-warehouse/src/factor_warehouse_local_mine_tests.rs` | **Delete** | Dead pre-ADR-006 test file gated on external local-only receipt paths |
| `9` unused L0b re-exports (§1.4) | **Remove re-export** | `0` external `alfars_warehouse::*` callers |
| `PROMOTED_CLOSURE_KEY_PREFIX` (`promotion.rs:17`) | **Demote to private `const`** | `0` external callers; `closure_persistence_key` is the caller-backed public API |
| `WarehouseQueryReadStats`, `reset_warehouse_query_read_stats`, `warehouse_query_read_stats` | **Demote to `#[cfg(test)] pub(crate)`** | `0` external callers |
| `Cargo.toml` prod deps: `sha2`, `parking_lot` | **Remove** | Replaced by L0a `Sha256Sink` & `std::sync::Mutex` (`15 → 13` prod deps) |
| `Cargo.toml` dev deps: `alfars-data[test-support]`, `toml` | **Remove** | Unused (`3 → 1` dev dep: `tempfile` only) |

### 6.3 Stage 1b Defect Closures, Lint Cleanup, Test Repairs & CI `--lib` Wiring

- **All `10` Concurrency / TOCTOU / Isolation / Subprocess Defects Closed**:
  - Defect #1: `ProductionRo` guard added to `execution_checkpoint_lease` & `save_execution_checkpoint` (Linux, Windows, and non-Linux stubs).
  - Defect #2: `execution_verify_initialized` opens locks `O_RDONLY | O_NOFOLLOW` with zero `O_RDWR` and zero write-side `sync_all()`.
  - Defect #3: `validate_heads_directory_shape` ignores transient-`.tmp` `ENOENT` on lock-free paths and enforces strict validation under `with_writer_lock` on Linux & Windows.
  - Defect #4: Atomic `publication-generation.meta` creation via temp + `sync_all` + `renameat_noreplace_fd` + `fsync_fd`.
  - Defect #5: `WarehouseAuthorityLease::Drop` clears `coordinator_authority_state` strictly *before* dropping OS `flock`.
  - Defect #6: Unified `Weak`-pruned `std::sync::Mutex` `LOCAL_WRITER_MUTEXES` + `O_NOFOLLOW` lock opens across both ordinary and execution locks.
  - Defect #7: `Command::new("stat")` deleted; delegates to unified L1 `alfars_persistence::fs::unix::validate_local_filesystem` (19-entry superset magic table).
  - Defect #8: Single unified `fs_adapter` atomic head writer + `renameat_noreplace` immutable promotion.
  - Defect #9: Atomic `format` create-or-verify + unconditional empty `staging/<attempt>` cleanup on deduplicated puts.
  - Defect #10: Repair all 3 `current_exe()` cross-process lock tests (`storage.rs:1594`, `factor_warehouse_windows.rs:1296, 1586`) to current module test paths AND assert child stdout reports `"1 passed"` (`>= 1` executed test, never silent `0 passed`).
- **Offline `--lib` Test Repairs & Lint Cleanup**:
  - Fix unused `grant` variable in `storage.rs:1320` (reused or removed cleanly).
  - Repair the 2 offline-broken `diag.rs` tests:
    - `factor_warehouse_multiple_testing_r_complete_corpus` (`diag.rs:9624`, reading nonexistent `CARGO_MANIFEST_DIR/tests/golden/math_dossier/fdr_golden.json`) → replace with deterministic self-contained offline R `stats::p.adjust` edge-case & monotonicity/Bonferroni parity table covering empty, tied, boundary, and multi-alpha cases (keeping zero external file dependency).
    - `factor_warehouse_similarity_scipy_golden` (`diag.rs:10219`, spawning `.venv/bin/python` asserting `scipy == 1.17.1`) → replace subprocess shell-out with pinned exact reference constants computed offline for the 20-point Pearson/Spearman/scaled vectors (`tol = 2e-15`), eliminating all Python/venv dependencies from Rust `--lib` tests.
  - Eliminate `1` production `.expect()` (`ZstdLevel`), `3` production `unreachable!` (`storage.rs:6019, 8882, 12424`), `16` bare `#[allow(...)]` (deleting 1 with `freeze_factor_cohort` and converting remaining justified attributes to reasoned `#[allow(..., reason = "...")]`), and `10` `clippy::unused_self` methods.
- **CI & Contract Test Wiring**:
  - Add `-p alfars-warehouse` to the `--lib` test command in both `Makefile` (`test-rust`) and `.github/workflows/ci.yml` (`Workspace integration & core unit tests`).
  - Add `crates/alfars-warehouse/tests/public_api_contract.rs` exercising the public core facade (`FactorWarehouseStore` RW/RO modes, `WarehouseAuthorityLease` fail-closed `Drop` & single-coordinator exclusion, `WarehouseCheckpoint` + `ProductionRo` rejection, `promote_closure` / `admit_promoted_closure`, `BlobRetentionPolicy` Mark → Sweep, `BytesArtifactEncoder` [Stage 2], and `DeclarativeFactorWarehouse` RW/RO isolation [Stage 2]).

---

## 7. Stage 3 Python Core Surface, Audited Binding Repairs & Stdlib-Only Oracle

Stage 3 delivers direct L4 production callers for `promotion` and `retention`, repairs audited PyO3 warehouse bindings across `crates/alfars-py/src/{factor_warehouse.rs, cluster_warehouse.rs, declarative_warehouse.rs}`, and establishes an independent stdlib-only reference oracle. All new functions maintain strict **three-place synchronization** across `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, and `py-alfars/alfars/__init__.pyi` (verified by `py-alfars/tests/test_lib_surface.py`).

### 7.1 New Stateless Python Core Entrypoints (`crates/alfars-py/src/warehouse.rs`)

#### 1. `alfars.verify_artifact_closure`

```python
def verify_artifact_closure(
    closure: str | bytes | Mapping[str, Any],
) -> dict[str, Any]: ...
```

- **Behavior**: Parses `closure` (UTF-8 JSON `str`/`bytes` with strict `deny_unknown_fields`, or Python `Mapping` matching `ArtifactClosure` fields with `payload: bytes | bytearray | Sequence[int]` and optional `materialized_cache_hint: str | None = None`), validates integrity via `ArtifactClosure::verify_integrity()`, and derives the canonical L1 checkpoint key via `alfars_warehouse::closure_persistence_key(&closure.id)`.
- **Return Dict Keys**:
  - `"verified": bool` (always `True` on success)
  - `"format_version": int`
  - `"closure_id": str` (64 lowercase hex)
  - `"kind": str` (`"factor" | "model" | "alpha" | "book" | "run" | "trial_ledger" | "release_package"`)
  - `"source_namespace": str`
  - `"source_artifact_id": str`
  - `"source_batch_id": str | None`
  - `"dependency_ids": list[str]`
  - `"payload_sha256": str`
  - `"payload_bytes": int`
  - `"code_git_hash": str`
  - `"created_at_micros": int`
  - `"persistence_key": str` (`"artifact-closure/v1/<closure_id>"`)
  - `"materialized_cache_hint": str | None`
- **Fail-Closed Exceptions**:
  - `TypeError`: `closure` is not `str | bytes | Mapping`, or a field has an invalid type (including `bool` passed for an integer field).
  - `ValueError`: Malformed JSON, unknown fields, `ClosureError::InvalidField`, `ClosureError::InvalidDependencyOrder`, or `ClosureError::IntegrityMismatch`.

#### 2. `alfars.promote_warehouse_closure`

```python
def promote_warehouse_closure(
    source_root: str | PathLike[str],
    checkpoint_root: str | PathLike[str],
    audit_wal_path: str | PathLike[str],
    closure: str | bytes | Mapping[str, Any],
    target_namespace: str,
    actor: str,
    *,
    source_namespace: str | None = None,
    source_mode: str = "research_rw",
    approval_id: str | None = None,
    production_root: str | PathLike[str] | None = None,
    max_admit_bytes: int = 16_777_216,
    signer_enabled: bool = True,
) -> dict[str, Any]: ...
```

- **Behavior**:
  1. Validates `source_mode` (`"research_rw" | "production_ro"`), parses/validates `closure` (accepting either a pre-sealed `ArtifactClosure` JSON/mapping OR an unsealed input mapping sealed via `ArtifactClosure::seal`), and parses optional `approval_id` (`ApprovalId::parse`).
  2. Opens `FactorWarehouseStore::open_with_mode` at `source_root` (namespace defaults to `closure.source_namespace` when `source_namespace is None`), opens L1 `ResearchLocalPersistenceStore` + `CheckpointStore::from_research_local` at `checkpoint_root`, and opens WAL-backed `AuditEngine::with_wal` at `audit_wal_path` with `SignerHandle::enabled()` / `SignerHandle::disabled()` per `signer_enabled`.
  3. Calls `alfars_warehouse::promote_closure(&source, &closure, target_namespace, actor, approval, &mut audit, &checkpoints)`.
  4. When `production_root` is provided, opens `FactorWarehouseStore::open_production_ro` at `production_root` and verifies read-only admission via `alfars_warehouse::admit_promoted_closure(&target, &receipt, &audit, &checkpoints, max_admit_bytes)` with zero writes to `production_root`.
- **Return Dict Keys**:
  - `"closure_id": str`, `"kind": str`, `"payload_sha256": str`, `"source_namespace": str`, `"target_namespace": str`, `"actor": str`, `"approval_id": str | None`, `"audit_event_id": int`, `"audit_signature_id": int`, `"audit_timestamp": int`, `"persistence_key": str`, `"receipt_digest": str`, `"admitted": bool` (`True` iff `production_root` was supplied and `admit_promoted_closure` succeeded), `"closure_json": str` (canonical JSON of the promoted/admitted `ArtifactClosure`).
- **Fail-Closed Exceptions**:
  - `TypeError`: Non-path arguments or wrong field types.
  - `ValueError`: Invalid `source_mode`, `max_admit_bytes == 0`, invalid `approval_id`, `ClosureError::InvalidField`, `ClosureError::InvalidDependencyOrder`, `ClosureError::IntegrityMismatch`.
  - `PermissionError`: `ClosureError::ReadOnlyViolation` (e.g., `source_mode="production_ro"`), `ClosureError::UnsignedPromotion` (`signer_enabled=False`), or `ClosureError::ModeMismatch`.
  - `AlfarsError`: `ClosureError::PersistenceConflict`, `ClosureError::AuditBindingMismatch`, `ClosureError::AuditError`, `ClosureError::PersistenceError`, or `PersistenceError` storage failures.

#### 3. `alfars.sweep_warehouse_blobs`

```python
def sweep_warehouse_blobs(
    warehouse_root: str | PathLike[str],
    blob_root: str | PathLike[str],
    *,
    mode: str = "research_rw",
    research_namespace: str = "default",
    production_closures: Sequence[str | bytes | Mapping[str, Any]] | None = None,
    research_pins: Sequence[tuple[str, str] | Mapping[str, str]] | None = None,
    explicit_digests: Sequence[str] | None = None,
    max_blob_bytes: int = 67_108_864,
    max_total_bytes: int = 1_073_741_824,
    max_blob_count: int = 65_536,
) -> dict[str, Any]: ...
```

- **Behavior**:
  1. Validates `mode` (`"research_rw" | "production_ro"`), paths (`warehouse_root`, `blob_root`), and bounds. Rejects non-existent `blob_root` with `FileNotFoundError`.
  2. Opens `FactorWarehouseStore::open_with_mode(&wh_cfg, mode)` and L1 `BlobStore::open(&blob_cfg)`.
  3. Builds `alfars_warehouse::BlobRetentionPolicy` via `with_production_closure`, `with_research_pin(ResearchBlobPin::new(label, sha256)?)`, and `with_explicit_digest`.
  4. Executes `policy.sweep_for_warehouse(&warehouse, &blob_store)`.
- **Return Dict Keys**:
  - `"reachable_count": int`
  - `"scanned": int`
  - `"kept": int`
  - `"deleted": int`
  - `"reclaimed_bytes": int`
- **Fail-Closed Exceptions**:
  - `TypeError`: Invalid argument/container types (rejecting `str`/`bytes` passed where a sequence of items is required).
  - `FileNotFoundError`: `blob_root` does not exist.
  - `ValueError`: Invalid `mode`, invalid pin label/digest, invalid `explicit_digests`, or tampered closure (`PersistenceError::InvalidConfig` / `PersistenceError::Integrity`).
  - `PermissionError`: `PersistenceError::ReadOnlyViolation` (`mode="production_ro"` — zero blobs deleted).
  - `AlfarsError`: Underlying L1 `BlobStore` / filesystem errors.

### 7.2 Audited PyO3 Warehouse Binding Repairs (Stage 3)

| File | Verified Baseline Defect | Stage 3 Repair |
|---|---|---|
| `crates/alfars-py/src/factor_warehouse.rs` | `10` PyO3 classes (`GateEvidence`, `FactorCandidate`, `FactorReserveConfig`, `FactorReservation`, `FactorBatchTestConfig`, `FactorBatchEntry`, `FactorWarehouseRecord`, `FactorWarehousePage`, `FactorHistory`, `FactorBatchReport`) lack `__repr__` and class docstrings; `PyGateEvidence` (lines 16–62) and `PyFactorReserveConfig` (lines 246–278) expose zero getters; `2` bare `#[allow(clippy::too_many_arguments)]` (lines 102, 392) | Add concise `__repr__` and class docstrings to all `10` classes; expose read-only getters on `PyGateEvidence` (`definition_doc`, `inspection_report`, `code_id`, `dependency_data`, `version`, `author`) and `PyFactorReserveConfig` (`candidate`); convert both bare `#[allow]` attributes to reasoned `#[allow(..., reason = "...")]`; sync `.pyi` stubs |
| `crates/alfars-py/src/cluster_warehouse.rs` | `7` PyO3 classes (`FactorResearch`, `FactorResearchProfile`, `DistributedTaskLimits`, `MiningWaveSpec`, `MiningWave`, `ResearchWorkerSession`, `ResearchWorkerDrainReceipt`) lack `__repr__` and class docstrings; `2` bare `#[allow(clippy::too_many_arguments)]` (lines 134, 736) | Add concise `__repr__` and class docstrings to all `7` classes; convert both bare `#[allow]` attributes to reasoned `#[allow(..., reason = "...")]`; sync `.pyi` stubs |
| `crates/alfars-py/src/declarative_warehouse.rs` | `PyFactorWarehouseConfig::new` (line 245) instantiates `DeclarativeFactorWarehouse::new(inner.clone())` (unnecessary clone + mutex allocation) just to validate; `PyFactorWarehouse::{get, history, aliases, summary}` (lines 1893, 1908, 1923, 1932) use `map_warehouse_err` instead of `map_readonly_warehouse_err` (returning `AlfarsError` instead of `FileNotFoundError` for missing releases); `4` bare `#[allow(clippy::too_many_arguments)]` (lines 204, 1758, 1842, 1982); imports still point to `alfars_lab` DTOs instead of `alfars_warehouse::declarative` | Call `inner.validate()` directly without cloning or constructing a warehouse handle; map `DeclarativeWarehouseError` structurally via `map_readonly_warehouse_err` consistently across `get`, `history`, `aliases`, `summary`, `list`, `corr_matrix`, `export_catalog`, `reload`; add reasons to all `4` `#[allow]` attributes; import core DTOs directly from `alfars_warehouse::declarative` |

### 7.3 Independent Stdlib-Only Oracle & CI-Gated Python Suite (Stage 3)

- **Oracle (`py-alfars/tests/oracles/warehouse_registry_oracle.py`)**: Pure Python stdlib (`hashlib`, `json`, `os`, `pathlib`, `struct`) with **zero** third-party or `alfars` imports implementing:
  1. Canonical `ArtifactClosureId` domain-separated SHA-256 derivation (`b"alfars.artifact-closure.v1\0"`), `payload_sha256`, and `closure_persistence_key` (`"artifact-closure/v1/<id>"`), confirming `materialized_cache_hint` exclusion.
  2. Canonical `PromotionReceipt` digest derivation and idempotent vs. conflicting bundle verification.
  3. L3 Mark-phase reachable digest union (closures + named pins + explicit digests) and exact orphan reclamation set differential over `<blob_root>/blobs/sha256/`.
  4. Declarative catalog AST-hash/policy-ID SHA-256 derivation (`policy:v1|...`, `family:v1|...`, `def:v1|...`, `rel:v1|...`, `cand:v1|...`) and `ProductionRo` read-only tree-invariance verification (SHA-256 directory snapshot before/after read-only operations).
- **CI Test Suite (`py-alfars/tests/test_warehouse_core.py`, wired into `Makefile` & `.github/workflows/ci.yml`)**: Cross-checks `alfars.verify_artifact_closure`, `alfars.promote_warehouse_closure`, `alfars.sweep_warehouse_blobs`, `FactorWarehouse.open_readonly`, and all repaired `__repr__`/getter/error contracts against the stdlib-only oracle offline in CI.
