# `alfars-persistence::atomic` Specification

> Layer: **L1 Control-Plane (`alfars-persistence`)** · Architecture: [alfars-persistence.md](../../../architecture/modules/l1/alfars-persistence.md) · Algorithm: [secure-fs-and-atomic-durability.md](../../../algorithms/l1/alfars-persistence/secure-fs-and-atomic-durability.md) · Governing ADR: [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md)

This specification defines the contracts for Domain 2 (`alfars_persistence::atomic`), providing cross-platform atomic file replacement, non-replacing immutable publication, atomic multi-file staging directories, deadlock-free process file locks (`atomic::lock`), and safe no-follow cleanup of crash-residual `.tmp` and `.partial-*` artifacts.

## Compliance Baseline

- **DAG Placement**: `atomic` depends strictly on `{fs, compress, error}`. It MUST NEVER import `{blob, checkpoint, wal}` or `legacy`.
- **Durability Contract**: Every successful publication guarantees **both** data durability (`file.sync_all()`) and namespace durability (parent directory `fsync` / Windows stable-directory revalidation + `WRITE_THROUGH`) before returning `Ok`.
- **Policy-Free Cleanup**: Stale temp/staging cleanup implements physical mechanism only (no retention calendars, no business manifest parsing).
- **Consolidation Scope**: Replaces 5+ hand-rolled atomic write / staging helpers across `alfars-lab` (`declarative_warehouse`, `trial_ledger`, `factor_cache`, `research_stage_cache`), `alfars-cli` (`ingest/tushare/client`), `alfars-expr` (`bulk.rs`), `alfars-distributed` (`golden4_operator`/`golden4_worker`), and `alfars-warehouse` (`storage.rs` stale temp reclamation).

---

## 1. Atomic File Publication Primitives

### 1.1 `write_bytes_atomic` (Replacing Publication)

Replaces the 5 hand-rolled atomic write implementations across `alfars-lab` and `alfars-cli`.

```rust
pub struct AtomicWriteOptions {
    pub create_parents: bool,     // default: false (explicit opt-in for cache/ledger paths)
    pub unix_mode: Option<u32>,   // default: Some(0o600)
    pub sync_parent: bool,        // default: true (must stay true for durable state)
}

pub fn write_bytes_atomic(
    path: &Path,
    bytes: &[u8],
    options: &AtomicWriteOptions,
) -> Result<(), PersistenceError>;

/// Streaming variant (aliased as `write_stream_atomic`) for callers (e.g., `alfars-cli`
/// Tushare raw `.json.lz4` archive) that write through `compress::Lz4StreamEncoder`
/// directly into the temporary file.
pub fn write_with_atomic<F>(
    path: &Path,
    options: &AtomicWriteOptions,
    write_fn: F,
) -> Result<(), PersistenceError>
where
    F: FnOnce(&mut File) -> Result<(), PersistenceError>;

pub fn write_stream_atomic<F>(
    path: &Path,
    options: &AtomicWriteOptions,
    write_fn: F,
) -> Result<(), PersistenceError>
where
    F: FnOnce(&mut File) -> Result<(), PersistenceError>;
```

#### Preconditions & Postconditions
- **Preconditions**: `path` has a valid parent directory and a single non-empty UTF-8 literal filename (rejecting `.`, `..`, symlinks on parent where anchored).
- **Temp Naming**: Same parent directory (same mount/volume, guaranteeing atomic rename), format `.<filename>.<pid>.<seq>.<uuid_simple>.tmp`, opened exclusively (`O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC` on Unix; `create_new(true)` + `OPEN_REPARSE_POINT` on Windows).
- **Write + Sync**: Writes full payload, calls `file.sync_all()`, and closes the temp handle before rename.
- **Atomic Replace**:
  - **Unix**: `renameat(parent_fd, tmp_name, parent_fd, target_name)` atomically replaces an existing target without an intermediate absent state, followed by `fsync(parent_fd)` when `sync_parent == true`.
  - **Windows**: Attempts atomic replacement; when destination exists and fallback swap is required, moves existing destination to sibling `.bak.<uuid>`, renames `tmp -> path`, rolls back `backup -> path` if the second rename fails, removes `.bak` on success, and revalidates/flushes the parent `WindowsStableDirectory`.
- **Failure Cleanup**: On any error prior to successful rename, unlinks the temp file (best-effort on Unix; tracked on Windows) and never mutates the pre-existing `path`.

### 1.2 `publish_bytes_no_replace` (Immutable / Write-Once Publication)

Replaces `alfars-expr/src/bulk.rs`, `alfars-lab/src/research_bundle_transport.rs`, and `alfars-distributed/src/golden4_*.rs` write-once publication patterns.

```rust
pub fn publish_bytes_no_replace(
    path: &Path,
    bytes: &[u8],
    options: &AtomicWriteOptions,
) -> Result<(), PersistenceError>;
```

- **Atomicity**: Uses `rename_no_replace_at` (`renameat_with(..., RENAME_NOREPLACE)` on Unix; `MoveFileEx(..., MOVEFILE_WRITE_THROUGH)` without `REPLACE_EXISTING` under held `WindowsStableDirectory` on Windows).
- **Race Semantics**: If two processes race to publish the same `path`, strictly one receives `Ok(())` and the loser unlinks its temp file and receives `Err(PersistenceError::AlreadyExists(_))` (never silently overwriting the winner). Callers requiring content-equality verification on `AlreadyExists` (such as `blob`) re-open and verify the winner.

---

## 2. Atomic Multi-File Staging Directory (`AtomicStageDir`)

Replaces the hand-rolled `.partial-{uuid}` + 64-byte completion marker directory protocol in `alfars-lab/src/research_stage_cache.rs`.

```rust
pub struct AtomicStageDir {
    parent: PathBuf,
    final_name: String,
    stage_name: String,    // "<final_name>.partial-<uuid>"
    stage_path: PathBuf,
    committed: bool,
}

impl AtomicStageDir {
    /// Exclusively creates `<parent>/<final_name>.partial-<uuid>` (mode 0o700 on Unix).
    pub fn create(parent: &Path, final_name: &str) -> Result<Self, PersistenceError>;

    /// Returns the staging directory path where callers write member files.
    pub fn stage_path(&self) -> &Path;

    /// Writes a 64-byte lowercase hex SHA-256 completion marker (`marker_name`),
    /// calls `sync_all()` on the marker and staging directory, atomically renames
    /// `stage_path -> <parent>/<final_name>` (non-replacing), and syncs `parent`.
    pub fn commit_with_marker(
        self,
        marker_name: &str,
        sha256_hex: &str,
    ) -> Result<(), PersistenceError>;

    /// Commits using the standard `"unit"` 64-byte SHA-256 completion marker.
    pub fn commit_unit(self, sha256_hex: &str) -> Result<(), PersistenceError>;
}
```

#### Invariants
- **Marker Format**: `sha256_hex` MUST be exactly 64 ASCII lowercase hex characters (`[0-9a-f]{64}`); otherwise `commit_with_marker` fails closed with `PersistenceError::Integrity` before writing or renaming.
- **Uncommitted Drop**: Dropping an `AtomicStageDir` before `commit_with_marker` returns `Ok` removes the staging directory safely without touching `<parent>/<final_name>`.
- **Completion Order**: Member files (written by caller) → `marker` file written & `sync_all()` → `fs::sync_directory(stage_path)` → `rename_no_replace(stage -> final)` → `fs::sync_directory(parent)`. A crash at any prior step leaves only a `.partial-*` directory (reclaimable by Section 4 cleanup) and never an incomplete `<final_name>`.

---

## 3. Process File Locking (`atomic::lock`)

Provides cross-platform shared/exclusive file locks and deadlock-free multi-file lock sets, absorbing `alfars-expr`, `alfars-warehouse`, and `alfars-distributed` lock code and providing the reserved landing surface for `alfars-data::legacy::research::lake_lock` (`FetchLock`/`FetchLocks`) after `alfars-data::legacy` exits L1.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockMode {
    NonBlocking,
    Blocking,
}

pub struct ExclusiveFileLock { /* File + canonical lock path */ }
pub struct SharedFileLock { /* File + canonical lock path */ }

impl ExclusiveFileLock {
    pub fn acquire(path: &Path, mode: LockMode) -> Result<Self, PersistenceError>;
    pub fn path(&self) -> &Path;
    pub fn retained_allocation_bytes(&self) -> Result<usize, PersistenceError>;
}

impl SharedFileLock {
    pub fn acquire(path: &Path, mode: LockMode) -> Result<Self, PersistenceError>;
    pub fn path(&self) -> &Path;
}

/// Acquires multiple exclusive locks in a strict global total order (canonicalized
/// path lexicographical sort + deduplication) to prevent AB/BA deadlocks.
pub struct FileLockSet {
    locks: Vec<ExclusiveFileLock>,
}

impl FileLockSet {
    pub fn acquire_exclusive<I, P>(paths: I, mode: LockMode) -> Result<Self, PersistenceError>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>;

    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
}
```

### Locking Invariants
- **No-Follow Open**: Lock files are opened with `O_NOFOLLOW | O_CLOEXEC` (Unix) / `OPEN_REPARSE_POINT` (Windows) and verified as single-link regular files (`nlink == 1`) before calling `flock` / `File::try_lock` / `File::lock`.
- **Contention Mapping**: Under `LockMode::NonBlocking`, lock contention MUST return `Err(PersistenceError::Busy(_))`, never block or panic.
- **All-or-Nothing `FileLockSet`**: If acquiring lock $k$ fails, locks $0 \dots k-1$ are dropped (released in reverse order) before returning `Err`.
- **Explicit Unlock on Drop**: `Drop` releases the OS lock (`unlock`) before closing the handle.

---

## 4. Physical Stale-Temp & Staging Cleanup

Directly absorbs and generalizes `alfars-warehouse/src/storage.rs` (`cleanup_maintenance_attempts_nofollow` and `reconcile_reserved_temp_at`) and `research_local.rs` (`cleanup_stale_temps`).

```rust
/// Caller-declared physical filename pattern matching crash-residual entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StaleEntryPattern {
    /// Exact reserved temp filenames (e.g., `[".head.tmp", ".namespace-head.tmp", ".publication-generation.tmp"]`).
    ExactNames(Vec<String>),
    /// Prefix + suffix match (e.g., prefix `".state-v1."`, suffix `".tmp"`, or `".blob."` + `".tmp"`).
    PrefixSuffix { prefix: String, suffix: String },
    /// Staging directories matching `<any>.partial-<uuid>` or explicit prefix `".maintenance-"`.
    StagingDirPrefix(String),
}

pub struct StaleCleanupConfig {
    pub patterns: Vec<StaleEntryPattern>,
    pub max_entries: usize,            // fail-closed upper bound against directory flooding
    pub reject_foreign_entries: bool,  // true for closed-shape dirs (checkpoint/maintenance roots)
    pub max_file_bytes: Option<u64>,   // optional upper size bound for temp files
    pub allow_remove_symlink_entry: bool, // e.g., true for reserved head temps where unlinkat removes link itself
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StaleCleanupReport {
    pub files_removed: usize,
    pub dirs_removed: usize,
    pub bytes_reclaimed: u64,
}

/// Safely scans `root` by descriptor/stable-handle, validates the ENTIRE deletion roster
/// BEFORE the first unlink, removes matching stale entries without following symlinks,
/// and `fsync`s `root` if any entry was removed.
pub fn cleanup_stale_entries_nofollow(
    root: &Path,
    config: &StaleCleanupConfig,
) -> Result<StaleCleanupReport, PersistenceError>;
```

---

## 5. Fault & Concurrency Truth Table

| Scenario | Primitive | Expected Behavior | Post-Condition on Disk |
|---|---|---|---|
| Crash before temp `sync_all()` | `write_bytes_atomic` / `publish_bytes_no_replace` | Process exits mid-write | Old target untouched (or absent); stale `.tmp` left for `cleanup_stale_entries_nofollow` |
| Crash after `renameat`, before parent `fsync` | `write_bytes_atomic` | Next open/caller sees either old or complete new file (never torn bytes) | Target is whole old or whole new payload |
| Concurrent `publish_bytes_no_replace` on same target | `publish_bytes_no_replace` | Winner gets `Ok(())`; loser gets `Err(PersistenceError::AlreadyExists(_))` and cleans its temp | Winner's exact bytes persist untouched |
| Concurrent `write_bytes_atomic` on Windows when target exists | `write_bytes_atomic` | Uses `.bak` swap + rollback on failure; callers requiring mutual exclusion hold `ExclusiveFileLock` | On rename failure, `.bak` restored to `path` and `.tmp` removed |
| Symlink planted at temp path or target directory | All `atomic` primitives | Rejected via `O_NOFOLLOW` / `OPEN_REPARSE_POINT` + `nlink == 1` | Zero writes or unlinks outside anchored directory |
| `FileLockSet` called by Process A `[b, a]` and Process B `[a, b]` | `atomic::lock` | Both sort to `[a, b]` before locking | Deadlock mathematically impossible; loser gets `Busy` (non-blocking) or waits strictly in order (blocking) |
| Stale cleanup finds `count > config.max_entries` | `cleanup_stale_entries_nofollow` | Aborts **before** first unlink (`Err(LimitExceeded)`) | Directory unchanged; zero partial unlinks |
| Stale cleanup encounters hard-linked temp (`nlink > 1`) | `cleanup_stale_entries_nofollow` | Aborts **before** first unlink (`Err(Integrity)`) | Hard-linked target never unlinked |
| Staging dir entry mutated between pre-scan and deletion | `cleanup_stale_entries_nofollow` | Re-inspection mismatch aborts with `Err(Integrity)` | Unmodified entries remain intact; no traversal outside anchored fd |
| Crash during `AtomicStageDir` before `commit_with_marker` | `AtomicStageDir` | Final directory name does not exist; `.partial-<uuid>` remains | Next run treats unit as miss; cleanup safely removes `.partial-<uuid>` |
