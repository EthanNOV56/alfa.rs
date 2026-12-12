# `alfars-persistence::blob` Specification

> Layer: **L1 Control-Plane (`alfars-persistence`)** · Architecture: [alfars-persistence.md](../../../architecture/modules/l1/alfars-persistence.md) · Algorithm: [checkpoint-snapshot-and-cas-sweep.md](../../../algorithms/l1/alfars-persistence/checkpoint-snapshot-and-cas-sweep.md) · Governing ADR: [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md)

This specification defines the contract for Domain 3 (`alfars_persistence::blob`): a pure, domain-neutral immutable SHA-256 Content-Addressed Storage (CAS) on-disk object store paired with a physical Mark-and-Sweep **Sweep** executor.

## Compliance Baseline

- **DAG Placement**: `blob` depends strictly on `{atomic, fs, compress, error}`. It MUST NEVER import `checkpoint`, `wal`, or `legacy` (`blob ⊥ checkpoint ⊥ wal`).
- **Zero Business Media Types or Governance DTOs**: `ResearchTransferMediaType`, `ResearchCoordinatorAuthorityId`, `ResearchCoordinatorJournalId`, `ResearchCoordinatorAuthorityBinding`, and `ResearchCoordinatorAuthorityBindingInput` are **stripped out of `blob`** (originally quarantined in `legacy::research_transfer` under ADR-009 and permanently retired in ADR-021 Stage 1a; `alfars-persistence` is 100% legacy-free).
- **Policy vs. Mechanism Separation**: `blob` owns physical storage, streaming digest verification, quota enforcement, and safe physical unlinking (`sweep_unreferenced`). Computing reachability graphs, pinned baselines, and retention windows belongs strictly in L3 (`alfars-warehouse`, `alfars-lab`).

---

## 1. On-Disk Directory Layout & Invariants

```text
<root>/
├── blobs/
│   └── sha256/
│       └── <64-char-lowercase-sha256-hex>          # immutable regular file, byte_len >= 1, nlink == 1
└── staging/
    └── .blob.<pid>.<seq>.<nonce>.tmp               # transient staging file (reclaimed on open/drop; never touched by sweep)
```

### Physical Layout Invariants
1. **Root Admission**: `<root>` MUST be an absolute, normalized, non-symlink existing directory (local durable filesystem via `UnixStableDirectory` on Unix; fixed local NTFS via `WindowsStableDirectory` on Windows).
2. **Closed Shape**:
   - Every entry under `<root>/blobs/sha256/` MUST be a valid 64-character lowercase hexadecimal SHA-256 digest naming a non-empty single-link regular file (`byte_len >= 1`, `nlink == 1`). Any foreign filename, subdirectory, symlink, hard link (`nlink > 1`), or zero-byte file fails closed on `open` and `sweep_unreferenced` with `PersistenceError::Integrity`.
   - In-flight staging files live physically isolated under `<root>/staging/.blob.<pid>.<seq>.<nonce>.tmp` (stale crash temps are cleaned on `BlobStore::open` via crate-internal `atomic::cleanup_closed_temp_files_nofollow`, and unpublished handles unlink on `StagedBlob::drop`).
3. **Immutability**: Once published at `<root>/blobs/sha256/<digest>`, a blob's bytes are strictly write-once and never overwritten in place.

---

## 2. Public Types & Configuration

```rust
/// Configuration and physical resource quotas for a CAS blob store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlobStoreConfig {
    pub root: PathBuf,
    pub max_blob_bytes: u64,            // must be >= 1
    pub max_total_bytes: u64,           // must be >= max_blob_bytes
    pub max_blob_count: usize,          // must be >= 1
    pub buffer_bytes: usize,            // must be in 4_096..=1_048_576
    pub max_task_allocation_bytes: usize, // must be >= buffer_bytes
}

/// Domain-neutral content-addressed blob descriptor (zero media types).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BlobDescriptor {
    pub sha256: String, // validated 64-char lowercase hex (`alfars_core::ids::is_valid_sha256_hex`)
    pub byte_len: u64,  // strictly >= 1
}

/// Outcome of publishing a staged blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlobPublishOutcome {
    Published(BlobDescriptor),
    AlreadyExists(BlobDescriptor), // existing on-disk bytes verified identical
}

/// Handle to an unlinked-on-drop staged blob awaiting atomic publication.
pub struct StagedBlob { /* store ref, descriptor, optional temp_name */ }

/// Physical reclamation summary returned by `sweep_unreferenced`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BlobSweepReport {
    pub scanned: usize,
    pub kept: usize,
    pub deleted: usize,
    pub reclaimed_bytes: u64,
}
```

### Configuration Validation Preconditions (`BlobStoreConfig::validate`)
- `root.is_absolute()` and contains zero `Component::ParentDir` (`..`).
- `max_blob_bytes > 0` and `max_total_bytes >= max_blob_bytes`.
- `max_blob_count > 0`.
- `4_096 <= buffer_bytes <= 1_048_576`.
- `max_task_allocation_bytes >= buffer_bytes`.
- Violation returns `Err(PersistenceError::InvalidConfig(_))`.

---

## 3. Core Operations Contract (`BlobStore`)

```rust
impl BlobStore {
    pub fn open(config: &BlobStoreConfig) -> Result<Self, PersistenceError>;
    pub fn root(&self) -> &Path;
    pub fn contains(&self, sha256: &str) -> Result<bool, PersistenceError>;

    /// Streams `reader` into `<root>/staging/` while computing SHA-256 in a single pass.
    /// When `expected` is `Some(desc)`, verifies exact length and digest before returning.
    /// When `expected` is `None`, derives `BlobDescriptor` from the streamed bytes.
    pub fn stage<R: Read>(
        &self,
        expected: Option<&BlobDescriptor>,
        reader: &mut R,
    ) -> Result<StagedBlob, PersistenceError>;

    /// Convenience helper equivalent to `self.stage(expected, reader)?.publish()`.
    pub fn put<R: Read>(
        &self,
        expected: Option<&BlobDescriptor>,
        reader: &mut R,
    ) -> Result<BlobPublishOutcome, PersistenceError>;

    /// Convenience helper staging and publishing an in-memory byte slice.
    pub fn put_bytes(&self, bytes: &[u8]) -> Result<BlobPublishOutcome, PersistenceError>;

    /// Opens an existing blob, re-verifying full SHA-256 and exact length bounded by
    /// `max_bytes.min(config.max_blob_bytes)` before rewinding the returned handle to offset 0.
    pub fn open_verified(
        &self,
        sha256: &str,
        max_bytes: u64,
    ) -> Result<(BlobDescriptor, File), PersistenceError>;

    /// Reads an existing verified blob into a bounded `Vec<u8>` (fallible `try_reserve_exact`).
    pub fn read_verified(
        &self,
        sha256: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, PersistenceError>;

    /// Returns current tracked object count and total bytes.
    pub fn stats(&self) -> Result<(usize, u64), PersistenceError>;

    /// Physical Mark-and-Sweep Sweep executor (Section 4).
    pub fn sweep_unreferenced(
        &self,
        reachable: &HashSet<String>,
    ) -> Result<BlobSweepReport, PersistenceError>;
}

impl StagedBlob {
    pub fn descriptor(&self) -> &BlobDescriptor;

    /// Atomically publishes staged temp via `rename_no_replace` + parent `fsync` + reopen verification.
    pub fn publish(self) -> Result<BlobPublishOutcome, PersistenceError>;
}
```

### Stage & Publish Truth Table

| Condition | `stage(...)` Behavior | `publish(self)` Behavior | Quota Update |
|---|---|---|---|
| Digest already on disk with **identical** length & SHA-256 | Short-circuits without creating temp file (`temp_path = None`) | Re-verifies on-disk bytes; returns `Ok(AlreadyExists(desc))` | Unchanged (no double count) |
| Digest already on disk with **different** bytes/length (corruption or collision) | Fails closed with `Err(Integrity)` | Fails closed with `Err(Integrity)` | Unchanged |
| Stream length == 0 or exceeds `max_blob_bytes` (or `expected.byte_len`) | Aborts read, removes temp, returns `Err(Integrity)` or `Err(LimitExceeded)` | N/A | Unchanged |
| Stream SHA-256 != `expected.sha256` | Removes temp, returns `Err(Integrity)` | N/A | Unchanged |
| Prospective `blob_count > max_blob_count` or `total_bytes > max_total_bytes` | Rejects before creating temp (`Err(LimitExceeded)`) | Re-checks under mutex before rename (`Err(LimitExceeded)`) | Unchanged |
| Concurrent publisher wins `rename_no_replace` (`EEXIST`) | Both stage independently | Loser removes its temp, hashes winner on disk; if identical → `Ok(AlreadyExists)`, if different → `Err(Integrity)` | Incremented once (by winner) |
| Winner succeeds `rename_no_replace` + parent `fsync` + post-publish reopen verification | N/A | Returns `Ok(Published(desc))` | `blob_count += 1`, `total_bytes += byte_len` |
| `StagedBlob` dropped without calling `publish()` | Temp file removed in `Drop` (on Windows, failed temp cleanup poisons cache fail-closed) | N/A | Unchanged |
| Windows cache poisoned after unconfirmed cleanup | All subsequent calls fail closed with `Err(Integrity)` | All subsequent calls fail closed with `Err(Integrity)` | Frozen |

---

## 4. Physical Mark-and-Sweep Sweep Executor (`sweep_unreferenced`)

`BlobStore::sweep_unreferenced` implements the L1 **Mechanism** half of the ADR-009 Policy/Mechanism GC split (replacing the deleted fake 185-LOC `gc.rs` mock).

### Contract & Preconditions
- **Caller Responsibility (L3 Policy — Wired in `alfars-warehouse::retention::BlobRetentionPolicy`)**: L3 computes the complete `reachable: &HashSet<String>` (covering promoted production `ArtifactClosure`s, `PromotionReceipt`s, named `ResearchBlobPin`s, and explicit digests, enforcing `WarehouseMode::ResearchRw` via `sweep_for_warehouse`) and ensures no concurrent L3 publication can introduce new references absent from `reachable`. Verified end-to-end in `crates/alfars-warehouse/tests/blob_retention_sweep.rs`.
- **L1 Execution Contract**:
  1. Acquires the internal `BlobStore` state mutex so no in-process `publish` races with quota accounting or unlinking.
  2. Traverses **strictly** `<root>/blobs/sha256/` via descriptor-anchored directory iteration (`UnixStableDirectory` / `WindowsStableDirectory`) without following symlinks — **never** touches `<root>/staging/`, so live in-flight `StagedBlob` files remain completely safe and publish cleanly after sweep.
  3. **Phase 1 Full Pre-Validation (Zero Mutations)**: Validates **every** entry in `<root>/blobs/sha256/` before the first unlink — any non-64-hex foreign filename, symlink, subdirectory, or hard-linked file (`nlink > 1`) aborts immediately with `Err(PersistenceError::Integrity)` with zero objects deleted.
  4. **Phase 2 Descriptor-Relative Unlinks**: For each validated entry whose digest is absent from `reachable`, unlinks via `unlink_at(dir, name, false)` (Unix) or `remove_file` (Windows), decrements `(blob_count, total_bytes)`, and accumulates `(deleted, reclaimed_bytes)`.
  5. If `deleted > 0`, flushes `<root>/blobs/sha256/` (`sync_all`) before releasing the mutex.
  6. Returns `Ok(BlobSweepReport { scanned, kept, deleted, reclaimed_bytes })`.

### Sweep Truth Table

| Entry in `<root>/blobs/sha256/` | In `reachable`? | Action | Report Counter |
|---|---|---|---|
| Valid 64-hex regular file (`nlink == 1`) | Yes | Keep untouched | `scanned += 1`, `kept += 1` |
| Valid 64-hex regular file (`nlink == 1`) | No | Unlink via no-follow `unlink_at` + decrement quota | `scanned += 1`, `deleted += 1`, `reclaimed_bytes += len` |
| In-flight `.blob.*.tmp` in `<root>/staging/` | N/A (isolated dir) | Completely untouched by `sweep_unreferenced` | Not in `blobs/sha256/` scan |
| Symlink, directory, hard-linked file (`nlink > 1`), or foreign name | Any | Abort in Phase 1 **before** any unlink | `Err(Integrity)` (zero deletions) |
| `reachable` contains a digest not currently on disk | Yes (absent) | Ignored harmlessly (idempotent) | No error |

---

## 5. Extraction Boundary from Legacy Transfer & Warehouse

- **Absorbed into `blob`**: Pure physical SHA-256 disk storage, single-pass streaming `stage`/`publish`/`open_verified`, Windows poison-state protection, and immutable promotion parity with `alfars-warehouse/src/storage.rs::promote_immutable`.
- **Stripped to `legacy::research_transfer`**: `ResearchTransferMediaType`, `ResearchTransferBlobDescriptor` (with `format_version` + `media_type`), `ResearchCoordinatorAuthorityId`, `ResearchCoordinatorJournalId`, `ResearchCoordinatorAuthorityBinding`, `ResearchCoordinatorAuthorityBindingInput`, and `ResearchTransferStore` thin protocol wrapper delegating 100% of physical CAS storage, staging, publication, reopen verification, and quotas directly to `blob::BlobStore` (zero duplicate CAS engine, zero direct `rustix::` calls).
