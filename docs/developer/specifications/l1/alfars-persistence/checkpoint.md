# `alfars-persistence::checkpoint` Specification

> Layer: **L1 Control-Plane (`alfars-persistence`)** · Architecture: [alfars-persistence.md](../../../architecture/modules/l1/alfars-persistence.md) · Algorithm: [checkpoint-snapshot-and-cas-sweep.md](../../../algorithms/l1/alfars-persistence/checkpoint-snapshot-and-cas-sweep.md) · Governing ADR: [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md)

This specification defines the contract for Domain 4 (`alfars_persistence::checkpoint`): a memory-budgeted, atomic key-value / snapshot checkpoint transaction store unifying `Memory` and `LocalFile` backends, its lean pre-release `ALFARS-CKPT-V2` snapshot wire format, and the complete Stage 1 direct-delete pruning manifest.

## Compliance Baseline

- **DAG Placement**: `checkpoint` depends strictly on `{atomic, fs, compress, error}`. It MUST NEVER import `blob`, `wal`, or `legacy` (`blob ⊥ checkpoint ⊥ wal`).
- **Active Checkpoints Only**: Persisted state holds strictly `(schema: String, checkpoints: HashMap<String, Vec<u8>>)`. All 14 zero-caller zombie `StoreState` fields and ~1,360 LOC of dead serialization codecs are permanently removed.
- **Zero Lock-Poison Recovery**: `lock_store_state_recover` (`PoisonError::into_inner`) is deleted; any poisoned mutex fails closed with `PersistenceError::RecoveryRequired` (durable) or `PersistenceError::Internal` (memory).
- **Zero `alfars-contracts` / Zero `#[allow(dead_code)]`**: `Checkpoint::new` drops its `#[allow(dead_code)]` attribute; all production `expect()`/`unwrap()` calls are eliminated.

---

## 1. Public Types & Configuration

```rust
/// Opaque checkpoint key (UTF-8 string bounded by `PersistenceLimits::max_key_bytes`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Checkpoint(pub String);

impl Checkpoint {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Outcome of an atomic exact insert-if-absent checkpoint operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointInsert {
    Inserted,
    ExistingSame,
}

/// One opaque checkpoint entry in a semantic-blind atomic batch.
#[derive(Debug, PartialEq, Eq)]
pub struct CheckpointBatchEntry {
    pub checkpoint: Checkpoint,
    pub state: Vec<u8>,
}

/// Counts returned after an exact insert-if-absent batch transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointBatchReceipt {
    pub inserted: usize,
    pub existing_same: usize,
}

/// Mandatory strictly positive resource bounds for a durable local checkpoint store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersistenceLimits {
    pub max_key_bytes: usize,
    pub max_record_bytes: u64,
    pub max_records: usize,
    pub max_state_bytes: u64,
    pub max_stale_tmp_entries: usize,
    pub max_task_allocation_bytes: usize,
}

/// Explicit caller-owned configuration for a durable `LocalFile` checkpoint store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResearchLocalPersistenceConfig {
    pub root: PathBuf,
    pub limits: PersistenceLimits,
}
```

### Configuration Preconditions (`ResearchLocalPersistenceConfig`)
1. `schema` MUST be non-empty.
2. All six fields of `PersistenceLimits` MUST be strictly positive (`> 0`).
3. `root` MUST be an existing, absolute, lexically normalized non-root directory (`0o700` on Unix; fixed local NTFS on Windows) on a local durable filesystem (passes `fs::unix::validate_local_filesystem` / `fs::windows::validate_fixed_ntfs_volume`).
4. Exclusive lifetime writer lock (`<root>/locks/writer.lock`) MUST be acquired non-blockingly (`Busy` / `ResearchStoreBusy` if held by another process).

---

## 2. `CheckpointStore` Interface & Pre/Postconditions

`CheckpointStore` supports two backends behind a unified API:
- `CheckpointStore::new(&PersistenceStore)` for the `Memory` backend.
- `CheckpointStore::from_research_local(&ResearchLocalPersistenceStore)` for the Linux durable `LocalFile` (`ALFARS-CKPT-V2`) backend (`ResearchLocalPersistenceStore::open(&config, schema)`).

### Core Methods

| Method | Signature | Atomicity & Allocation Guarantee |
|---|---|---|
| `save` | `(&self, cp: &Checkpoint, state: &[u8]) -> Result<(), PersistenceError>` | Unconditionally upserts `cp -> state`. Checks key/record limits and charges `AllocationBudget` before committing. On `LocalFile`, publishes complete `ALFARS-CKPT-V2` snapshot durably before mutating in-memory map. |
| `load` | `(&self, cp: &Checkpoint) -> Result<Vec<u8>, PersistenceError>` | Under state lock, checks key/record limits and fallibly copies stored bytes via `try_reserve_exact` within `AllocationBudget`. |
| `load_bounded` | `(&self, cp: &Checkpoint, max_bytes: usize) -> Result<Vec<u8>, PersistenceError>` | Equivalent to `load_bounded_with(cp, |_| Ok(max_bytes))`. Validates bound under the same lock as the copy (no metadata/load race). |
| `load_bounded_with` | `<F: FnOnce(&[u8]) -> Result<usize, PersistenceError>>(&self, cp: &Checkpoint, f: F) -> Result<Vec<u8>, PersistenceError>` | Inspects borrowed bytes under state lock to derive caller cap, enforces `stored.len() <= min(caller_cap, limits.max_record_bytes)`, and copies fallibly. |
| `insert_if_absent_exact` | `(&self, cp: &Checkpoint, state: &[u8]) -> Result<CheckpointInsert, PersistenceError>` | Inserts if key is absent (`Inserted`); returns `ExistingSame` if existing bytes are bitwise identical; fails closed with `Conflict` if existing bytes differ. |
| `insert_if_absent_owned_exact` | `(&self, cp: Checkpoint, state: Vec<u8>) -> Result<CheckpointInsert, PersistenceError>` | Move-owned variant avoiding a duplicate byte plane when absent; charges existing `.capacity()` against `AllocationBudget`; identical replay/conflict semantics. |
| `verify_exact` | `(&self, cp: &Checkpoint, expected: &[u8]) -> Result<(), PersistenceError>` | Zero-copy bitwise comparison under state lock (`Ok(())`, `NotFound`, or `Conflict`). |
| `compare_exchange_exact` | `(&self, cp: &Checkpoint, expected: &[u8], replacement: &[u8]) -> Result<(), PersistenceError>` | Atomic CAS under state lock: replaces only when key exists and bitwise equals `expected`. Never mutates on mismatch. |
| `snapshot_exact_batch` | `(&self, cps: &[Checkpoint], max_entries, max_record_bytes, max_total_bytes, max_task_alloc) -> Result<Vec<CheckpointBatchEntry>, PersistenceError>` | Semantic-blind atomic multi-key snapshot under one lock; requires non-empty, strictly ascending (byte-order) deduplicated keys. |
| `insert_if_absent_exact_batch` | `(&self, entries: Vec<CheckpointBatchEntry>, max_entries, max_record_bytes, max_total_bytes, max_task_alloc) -> Result<CheckpointBatchReceipt, PersistenceError>` | All-or-nothing atomic batch insert: validates every entry, duplicate key, limit, and existing conflict **before** mutating any key or publishing the snapshot. |

### Operation Truth Table

| Operation | Key Absent | Key Present, Bytes Equal | Key Present, Bytes Differ | Limit / Budget Exceeded | Store Unhealthy / Forked |
|---|---|---|---|---|---|
| `save(k, v)` | Inserts `v` → `Ok(())` | Overwrites `v` → `Ok(())` | Overwrites `v` → `Ok(())` | `Err(LimitExceeded)` (state unchanged) | `Err(RecoveryRequired)` |
| `load(k)` | `Err(NotFound)` | `Ok(clone(v))` | N/A | `Err(LimitExceeded)` | `Err(RecoveryRequired)` |
| `load_bounded` / `load_bounded_with` | `Err(NotFound)` | `Ok(clone(v))` if `len <= cap` | N/A | `Err(LimitExceeded)` if `len > cap` or budget exceeded | `Err(RecoveryRequired)` |
| `insert_if_absent_exact` / `_owned_exact` | Inserts `v` → `Ok(Inserted)` | No-op → `Ok(ExistingSame)` | `Err(Conflict)` (state unchanged) | `Err(LimitExceeded)` (state unchanged) | `Err(RecoveryRequired)` |
| `verify_exact(k, exp)` | `Err(NotFound)` | `Ok(())` | `Err(Conflict)` | `Err(LimitExceeded)` (key/exp limit) | `Err(RecoveryRequired)` |
| `compare_exchange_exact(k, exp, rep)` | `Err(NotFound)` | Replaces with `rep` → `Ok(())` | `Err(Conflict)` (state unchanged) | `Err(LimitExceeded)` (state unchanged) | `Err(RecoveryRequired)` |
| `snapshot_exact_batch(ks, ...)` | Any key missing → `Err(NotFound)` | Returns all entries in exact key order | N/A (duplicate/unsorted keys → `Err(Conflict)`) | `Err(LimitExceeded)` | `Err(RecoveryRequired)` |
| `insert_if_absent_exact_batch(es, ...)` | Inserts all absent → `Ok(Receipt)` | Counts `existing_same` | **Entire batch aborted** → `Err(Conflict)` (0 mutations) | **Entire batch aborted** → `Err(LimitExceeded)` | `Err(RecoveryRequired)` |

---

## 3. Lean Snapshot Wire Format: `ALFARS-CKPT-V2`

Because the workspace is pre-release and carries zero external wire-compatibility obligation for the 14 dead `StoreState` fields, `LocalFile` replaces the bloated v1 format (`ALFARS-RLOCAL1\0\0`) with the lean **`ALFARS-CKPT-V2`** binary format storing strictly `(schema, checkpoints)`.

### On-Disk Tree Layout (`LocalFile`)

```text
<root>/                             # mode 0o700, local durable FS
├── FORMAT                          # 26 bytes exact: b"alfars-checkpoint-local-v2"
├── locks/                          # mode 0o700
│   └── writer.lock                 # mode 0o600, 0 bytes, non-blocking exclusive flock
└── state/                          # mode 0o700
    └── state-v2.bin                # mode 0o600, ALFARS-CKPT-V2 envelope + body
```

### Envelope & Body Binary Layout (Big-Endian)

| Offset | Length (bytes) | Field | Encoding & Validation Rule |
|---|---|---|---|
| `0` | `16` | `magic` | Fixed ASCII bytes: `b"ALFARS-CKPT-V2\0\0"` |
| `16` | `2` | `wire_version` | `u16::to_be_bytes(2)` (must equal `2`; else `UnsupportedFormat`) |
| `18` | `2` | `flags` | `u16::to_be_bytes(0)` (reserved; non-zero fails closed with `UnsupportedFormat`) |
| `20` | `8` | `body_len` | `u64::to_be_bytes(body.len())`; `60 + body_len <= limits.max_state_bytes` and must match exact file length |
| `28` | `32` | `body_sha256` | `SHA-256(body)`; mismatch fails closed with `Integrity` |
| `60` | `body_len` | `body` | Canonical body encoding (see below) |

#### Canonical Body Layout (`body`)
1. `schema_len: u32` (BE) + `schema_utf8: [u8; schema_len]` — non-empty valid UTF-8, `<= limits.max_key_bytes`.
2. `entry_count: u64` (BE) — `<= limits.max_records`.
3. Repeated `entry_count` times, **sorted strictly ascending by key UTF-8 bytes** (guarantees deterministic byte-for-byte encoding and detects duplicate/unsorted corruption on decode):
   - `key_len: u32` (BE) — `<= limits.max_key_bytes`
   - `key_utf8: [u8; key_len]` — valid UTF-8, strictly `>` previous key
   - `val_len: u64` (BE) — `<= limits.max_record_bytes`
   - `val_bytes: [u8; val_len]`
4. **No trailing bytes**: Decoder MUST verify `cursor == body.len()` after reading `entry_count` entries; trailing bytes fail closed with `Integrity`.

### Durability & Health State Invariants (`LocalFile`)
- **Unified `fs::unix` Primitives**: `checkpoint/local.rs` routes all Linux descriptor-anchored syscalls (`openat`, `mkdirat`, `fstat`, `statat`, `fsync`, `flock`, `renameat`, `renameat_noreplace`, `unlinkat`, directory iteration, `getpid`, `geteuid`, `validate_local_filesystem`) through `crate::fs::unix` with **0** direct `rustix::` references.
- **Fork Detection**: Every `observe`/`transaction` compares current `getpid()` against `opening_pid`; mismatch fails closed with `RecoveryRequired`.
- **Indeterminate Write Latch**: If `renameat` succeeds (or may have succeeded) and parent directory `fsync` fails, the handle latches `health = RECOVERY_REQUIRED` (`Ordering::Release`) and returns `Err(WriteIndeterminate)`. All subsequent calls on any clone fail closed with `Err(RecoveryRequired)` until all clones are dropped and the store is cleanly reopened.

---

## 4. Stage 1 Direct-Delete Pruning Manifest (Zero External Callers)

All items below have **0 external production callers** across the workspace and are directly deleted in Stage 1 without legacy shims:

| Category | Deleted Files / Symbols | Pre-ADR-009 Size / Scope | Disposition |
|---|---|---|---|
| **6 Dead In-Memory Prototype Modules** | `artifact.rs` (`ArtifactStore`, `ComputedArtifact`, `ArtifactFormat`, `ArtifactKind`)<br>`cache.rs` (`CacheStore`, `CacheHit`, `CacheMode`, `CachePolicy`)<br>`chunk.rs` (`ChunkStore`, `ChunkMeta`, `Manifest`)<br>`config.rs` (`ConfigStore`, `ConfigLayer`, `ConfigMergeMode`, `ConfigVersion`)<br>`gc.rs` (185-LOC mock hardcoding `Timestamp(1)`, `stale_tmp = 0`, `GoldenBaseline`, `TestFixture`, `Gc`, `GcPolicy`, `GcReport`, `RetentionKind`, `RetentionRule`)<br>`keys.rs` (`BuildFingerprint`, `ContentKey`, `KeySpec`) | 1,128 LOC across 6 modules | Direct delete (physical reclamation moves to `atomic` stale cleanup + `blob` sweep) |
| **Dead Experiment Module** | `experiment.rs` (`ExperimentStore`, `ExperimentRecord`, `ExperimentInputs`, `ExperimentOutputs`, `FactorInput`, `GitInfo`, `OutputMetrics`, `ReproduceDiff`, `SamplingDecl`, `SamplingMethod`, `code_git_hash`) | 344 LOC | Direct-cut single `alfars-lab` caller of `code_git_hash()` → `alfars_core::provenance::git_hash()`, then delete `experiment.rs` |
| **Dead `checkpoint.rs` Items** | `ConsumerOffset`, `BatchSnapshot`, `CacheInvalidation`, `BatchPublisher`, `CheckpointStore::{offset, save_offset}` | ~150 LOC | Direct delete |
| **Dead `exchange.rs` & `event_log.rs` Items** | `exchange::{ExecutionSnapshot, latest_staging_version}` (removes sole `alfars-contracts` DTO import); `event_log::{BackpressureMode, BackpressureDecl, EventLogStore::append}` | ~60 LOC | Direct delete (thin active callers move to `legacy::lab_compat`) |
| **14 Zombie `StoreState` Fields & Codecs** | `cache`, `chunks`, `chunk_axis`, `manifests`, `drafts`, `published`, `pending_invalidations`, `experiments`, `offsets`, `configs`, `artifacts`, `next_chunk_id`, `next_run_id`, `next_event` (+ `Drop` chain for dead `DataVersion` graphs and ~1,360 LOC of v1 encoders/decoders in `research_local.rs`) | ~1,360 LOC | Direct delete; replaced by `ALFARS-CKPT-V2` |
| **Unsafe Lock Recovery** | `lock_store_state_recover` (`PoisonError::into_inner`) | 7 LOC | Direct delete (fail closed on poison) |
