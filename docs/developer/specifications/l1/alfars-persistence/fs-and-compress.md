# `alfars-persistence::{error, fs, compress}` Specification

> Layer: **L1 Control-Plane (`alfars-persistence`)** · Architecture: [alfars-persistence.md](../../../architecture/modules/l1/alfars-persistence.md) · Algorithm: [secure-fs-and-atomic-durability.md](../../../algorithms/l1/alfars-persistence/secure-fs-and-atomic-durability.md) · Governing ADR: [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md)

This specification defines the contracts for the L1 Control-Plane foundation leaf (`error`) and its two mutually independent base support domains (`fs` and `compress`, enforcing `fs ⊥ compress`), covering physical error taxonomy, Unix/Windows secure filesystem primitives, cross-platform credential and scratch-directory contracts, and exclusive byte-level `lz4` compression/bounded-decompression primitives.

## Compliance Baseline

- **Zero `alfars-contracts` / L0a-Only Root**: `error`, `fs`, and `compress` depend strictly on `std` and L0a `alfars-core` (zero financial DTOs, zero `alfars-contracts`, zero `alfars-data`, zero `tokio`).
- **Mutual Orthogonality (`fs ⊥ compress`)**: `fs` depends strictly on `error`; `compress` depends strictly on `error` with **zero OS filesystem dependencies**. Neither imports the other.
- **Exclusive `lz4` Ownership & Container-Format Agnosticism**: `compress` is the sole workspace owner of `lz4` (`lz4-sys` C-FFI). Zero `zip`, `crc32fast`, `flate2`, `arrow`, or `parquet` crates are permitted.
- **Panic & Safety Hygiene**: `#![forbid(unsafe_code)]`, zero production `unwrap()`/`expect()`, zero `#[allow(dead_code)]`, and fail-closed lock-poison handling.

---

## 1. Domain 0: Physical Error Taxonomy (`error`)

### 1.1 Domain-Neutral Error Contract

`error` defines pure physical storage, OS filesystem, lock, compression, corruption, hash-chain, and capacity error variants. All `Display` messages MUST remain domain-neutral:
- **Zero hardcoded upper-layer crate names** (explicitly scrubbing pre-ADR-009 `"factor warehouse ..."` wording from `PersistenceError::Display`).
- **Zero `alfars-contracts` conversions**: `From<alfars_contracts::domain_ids::warehouse::WarehouseIdError>` is removed from `alfars-persistence` and relocated into L3 `alfars-warehouse`.

### 1.2 Physical Error Classification & Transitional Mapping

Core persistence domains emit structured `PersistenceError` variants grouped into 8 orthogonal physical classes. Transitional legacy variants carried by active Stage 1–3 callers map deterministically onto these physical classes without changing external error semantics:

| Physical Error Class | Target Core Variant(s) | Physical Semantics | Transitional / Legacy Mapping |
|---|---|---|---|
| **Configuration** | `InvalidConfig(String)`, `NotConfigured` | Caller supplied an invalid root path, non-positive limit, empty schema, or unconfigured store handle | Absorbs `InvalidWarehouseConfig`, `InvalidResearchConfig`, `WarehouseNotConfigured`, `KeyInvalid` |
| **Filesystem / OS** | `UnsupportedFilesystem(String)`, `Io(String)`, `StorageUnavailable` | Rejected network/virtual FS magic, non-NTFS/non-fixed volume, symlink/reparse violation, or OS I/O syscall failure | Absorbs `ResearchUnsupportedFilesystem`, `ResearchIo`, `AtomicWriteFailed` |
| **Concurrency / Lock** | `Busy(String)`, `Conflict(String)`, `ReadOnlyViolation(String)` | Non-blocking lock contention (`EWOULDBLOCK`/`EAGAIN`), CAS mismatch, duplicate/non-ascending key batch, or mutation on read-only handle | Absorbs `WriterBusy`, `ResearchStoreBusy`, `AuthorityBusy`, `ResearchConflict`, `ConcurrentNamespaceUpdate`, `Collision` |
| **Not Found** | `NotFound` | Requested key, blob digest, file, or WAL offset does not exist | Preserved 1:1 (`NotFound`) |
| **Integrity / Corruption** | `Integrity(String)`, `UnsupportedFormat(String)`, `WalCorruption { offset: u64, seq: Option<u64>, detail: String }` | Checksum/SHA-256 mismatch, foreign tree entry, invalid magic/version, or non-tail WAL frame/hash-chain corruption | Absorbs `FingerprintMismatch`, `ResearchIntegrity`, `ResearchUnsupportedFormat`, `TransferIntegrity`, `AuthorityBindingMismatch` |
| **Compression / Bound** | `CompressionFailed(String)`, `DecompressionFailed(String)`, `DecompressionLimitExceeded { requested: u64, limit: u64 }` | LZ4 block/stream encode failure, malformed LZ4 stream, or uncompressed output exceeding caller-declared `max_uncompressed_bytes` | New in Stage 2 (`compress` leaf) |
| **Resource Limit** | `LimitExceeded { stage: String, requested: u64, limit: u64 }` | Key size, record size, record count, total state bytes, stale temp count, or `AllocationBudget` exceeded | Unifies `LimitExceeded(String)`, `ResearchLimitExceeded { .. }`, `TransferLimit { .. }` |
| **Durability / Recovery** | `RecoveryRequired(String)`, `WriteIndeterminate(String)`, `Internal(String)` | Handle inherited across `fork()`, post-rename `fsync` failure leaving write outcome indeterminate, or poisoned mutex (fail-closed, never `into_inner`) | Absorbs `ResearchRecoveryRequired`, `ResearchWriteIndeterminate`, `Internal` |

> **Stage 1 vs. Stage 2 Compatibility**: In Stage 1, existing variant names required by external crates (`alfars-warehouse`, `alfars-distributed`, `alfars-lab`, `alfars-audit`) remain available while all `"factor warehouse ..."` strings are scrubbed to neutral `"storage ..."` / `"persistence ..."` wording and `From<WarehouseIdError>` is removed. In Stage 2, new `compress` and `wal` variants (`CompressionFailed`, `DecompressionFailed`, `DecompressionLimitExceeded`, `WalCorruption`) are added cleanly.

---

## 2. Domain 1: Cross-Platform Secure Filesystem Primitives (`fs`)

### 2.1 Unix Descriptor-Anchored Primitives (`fs::unix`, `#[cfg(unix)]`)

`fs::unix` encapsulates `rustix` exclusively for control-plane filesystem operations, replacing direct `rustix` calls across `alfars-expr`, `alfars-strat`, `alfars-mine`, `alfars-warehouse`, `alfars-distributed`, and `alfars-lab`.

#### Core Handle & Operations
- **`UnixStableDirectory`**:
  - `open(path: &Path) -> Result<Self, PersistenceError>`: Opens an absolute, lexically normalized path (rejecting `.`, `..`, `//`, trailing `/`, and bare `/` where forbidden) by anchoring at `/` and traversing each `Component::Normal` via `openat(parent, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC, 0)`.
  - Retains the opened directory `OwnedFd` (and optional ancestor descriptor chain for ownership revalidation) plus verified `(st_dev, st_ino)`.
  - `open_child_dir(&self, name: &str) -> Result<Self, PersistenceError>`: Single literal component only; enforces `O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC` and same-device (`st_dev`) continuity.
  - `create_dir_private(&self, name: &str) -> Result<Self, PersistenceError>`: `mkdirat(..., 0o700)` followed by `fsync(self)` and `fstat` validation (`FileType::Directory`, mode `0o700`, owner `geteuid()`, same `st_dev`).
  - `create_file_exclusive(&self, name: &str, mode: u32) -> Result<File, PersistenceError>`: `openat(O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode)` (rejects symlinks and pre-existing names).
  - `open_regular_nofollow(&self, name: &str, mode_expect: Option<u32>, max_bytes: Option<u64>) -> Result<File, PersistenceError>`: `openat(O_RDONLY | O_NOFOLLOW | O_CLOEXEC)` + `fstat` asserting `RegularFile`, `st_nlink == 1`, optional exact mode/owner/device match, and bounded `st_size`.
  - `unlink_child(&self, name: &str, remove_dir: bool) -> Result<(), PersistenceError>`: Descriptor-relative `unlinkat` (`AtFlags::empty()` or `AtFlags::REMOVEDIR`), never following symlinks.
  - `sync_all(&self) -> Result<(), PersistenceError>`: `rustix::fs::fsync(&self.fd)`.
  - `free_bytes(&self) -> Result<u64, PersistenceError>`: `rustix::fs::fstatvfs(&self.fd)` returning `f_bavail * f_frsize` (checked multiplication, fail-closed on overflow).
  - `flock_exclusive_nonblocking(file: &File)` / `flock_shared_nonblocking(file: &File)`: Wraps `rustix::fs::flock` mapping `EWOULDBLOCK`/`EAGAIN` → `PersistenceError::Busy` (or legacy `ResearchStoreBusy`).

#### Local Durable Filesystem Admission Truth Table (`fstatfs` on Linux)

`validate_local_filesystem(fd)` inspects `fstatfs(fd).f_type` and enforces fail-closed rejection of remote, userspace, overlay, and kernel virtual filesystems:

| Filesystem Class | Linux `f_type` Magic | Admission Decision | Error Returned |
|---|---|---|---|
| **NFS** | `0x0000_6969` | Reject | `UnsupportedFilesystem` |
| **SMB / CIFS** | `0x517b`, `0xff53_4d42` | Reject | `UnsupportedFilesystem` |
| **FUSE** | `0x6573_5546` | Reject | `UnsupportedFilesystem` |
| **OverlayFS** | `0x794c_7630` | Reject | `UnsupportedFilesystem` |
| **Pseudo / Kernel Virtual** (`proc`, `sysfs`, `devpts`, `securityfs`, `debugfs`, `cgroup`, `cgroup2`) | `0x9fa0`, `0x6265_6572`, `0x1cd1`, `0x7363_6673`, `0x6462_6720`, `0x6367_7270` | Reject | `UnsupportedFilesystem` |
| **Local Block / Standard FS** (`ext4`, `xfs`, `btrfs`, `zfs`, `tmpfs` where explicitly allowed by test harness) | Not in rejected set **AND** `fsync(fd)` probe succeeds | Admit | `Ok(())` |
| **Any FS whose `fsync(fd)` fails** | Any | Reject | `UnsupportedFilesystem` |

---

### 2.2 Windows Physical NTFS & Handle Primitives (`fs::windows`, `#[cfg(any(windows, test))]`)

`fs::windows` consolidates all pure physical Windows filesystem primitives from `windows_worker_fs.rs` and `alfars-warehouse/src/factor_warehouse_windows.rs` (2,110 LOC), leaving **only** the thin `parquet::file::reader::{ChunkReader, Length}` adapter inside L3 `alfars-warehouse`.

#### Public Physical Primitives
- **Path & Volume Admission**:
  - `windows_lexical_absolute(path: &Path) -> Result<PathBuf, PersistenceError>`: Rejects empty paths, forward/back relative components (`.`, `..`), duplicate separators, trailing dot/space, wildcards (`*`, `?`, `[`, `]`), ADS (`:`), control chars, UNC/verbatim prefixes (`\\server\share`, `\\?\`), and reserved DOS device basenames (`CON`, `PRN`, `AUX`, `NUL`, `CLOCK$`, `CONIN$`, `CONOUT$`, `COM1..9`, `LPT1..9`, plus superscripts `¹²³`).
  - `windows_canonical_path(path: &Path) -> Result<PathBuf, PersistenceError>`: Strips `\\?\X:\` verbatim disk prefix into normalized `X:\...` after canonicalization (never used for untrusted pre-admission).
  - `validate_fixed_ntfs_volume(path: &Path) -> Result<(), PersistenceError>`: Verifies `GetDriveType == DRIVE_FIXED` and `GetVolumeInformation` filesystem name equals `"NTFS"`.
- **Stable Anchored Handles & Identity**:
  - `WindowsNodeKind::{File, Directory}`
  - `WindowsFileIdentity { volume_serial: u64, file_index: u64 }`
  - `WindowsStableDirectory`: Holds an ordered ancestor directory handle chain (`FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT`, no delete-share) preventing ancestor rename/rebind while open. Methods: `open`, `create_all`, `revalidate`, `sync_all`, `identity`, `volume_serial`, `retained_allocation_bytes`, plus CR-183a bounded execution variants (`open_execution`, `create_all_execution`, `revalidate_execution`, `sync_all_execution`).
  - `WindowsStableFile` (absorbed from `factor_warehouse_windows::WarehouseFile` physical layer): Holds `(file: File, parent: Arc<WindowsStableDirectory>, identity: WindowsFileIdentity)` with `open`, `metadata`, `sync_all`, `sync_parent`, `try_lock`, `try_lock_shared`, `clone_reader`, `read_exact_at` (`seek_read`), and `Read`/`Write` impls. Immutable opens disable write-share and delete-share.
  - `WindowsCacheContext` & `WindowsStableInput`: Physical cache directory context (`open`, `create_or_open_directory`, `admit_existing_directory`, `try_open_file`, `open_file`, `open_stale_temp`, `create_temp`, `read_directory`, `remove_file`, `publish_no_replace`, `cleanup_poisoned`, `same_physical_root`, `roots_overlap`) and stable verified input reader (`open_stable_input`, `open_stable_source_input`).
- **CR-183a Bounded Execution Path Accounting**:
  - `WindowsExecutionError::{Capacity(&'static str), Io(io::Error), Filesystem(String)}`
  - `WindowsExecutionPathShape { path_bytes, member_count, member_bytes }` with `derive(root, suffix)`, `native_bytes`, `directory_owned_bytes`, `rebound_bytes`, `execution_metadata_scratch_bytes`, `execution_identity_scratch_bytes`, and `execution_inspect_physical_object`.
- **Protected DACL Primitives**:
  - SDDL protected DACL builders (`D:P` — protected from inheritance) granting strictly current owner SID either `FileAllAccess` (`FA`) or `FileReadSynchronize` (`FR`), verified via `windows-permissions` on both creation and reopen.
- **Explicit Exclusion**: Worker provisioning protocol helpers (`provision_worker_credential` enforcing 43-byte base64url + `"credential"` filename, `seal_worker_root`, `inspect_pe_shape`) are **excluded** from `fs::windows` and quarantined in `legacy::worker_protocol`.

---

### 2.3 Unified Cross-Platform Primitives (`fs`, `fs::credential`, `fs::scratch`)

#### Top-Level Cross-Platform Functions (`fs.rs`)
| Function | Signature | Contract & Platform Behavior |
|---|---|---|
| `sync_directory` | `pub fn sync_directory(path: &Path) -> Result<(), PersistenceError>` | Opens directory safely and flushes metadata (`fsync` on Unix; `WindowsStableDirectory::sync_all` on Windows). Never silently skips sync errors on supported platforms. |
| `rename_no_replace` | `pub fn rename_no_replace(src_parent: &StableDir, src: &OsStr, dst_parent: &StableDir, dst: &OsStr) -> Result<(), PersistenceError>` | Atomically moves a single literal component without overwriting an existing destination. Unix: `renameat_with(..., RenameFlags::NOREPLACE)` mapping `EEXIST` → `Conflict`. Windows: `MoveFileEx(..., MOVEFILE_WRITE_THROUGH)` (without `REPLACE_EXISTING`) under revalidated same-volume `WindowsStableDirectory` guards. |
| `free_bytes` | `pub fn free_bytes(path: &Path) -> Result<u64, PersistenceError>` | Returns available bytes for the calling user (`fstatvfs` on Unix; `GetDiskFreeSpaceEx` + revalidated `WindowsStableDirectory` on Windows). Advisory admission metric, not a reservation. |
| `read_regular_nofollow` | `pub fn read_regular_nofollow(root: &Path, relative: &str, max_bytes: usize) -> Result<Vec<u8>, PersistenceError>` | Anchors at `root`, traverses `relative` component-by-component rejecting `.`, `..`, symlinks/reparse points, and reserved DOS names; validates `RegularFile`, `nlink == 1`, and size `<= max_bytes`; performs fallible `try_reserve_exact` read. Pre-provided landing surface for future `alfars-data::legacy::execution::account_market` exit without bridging `alfars-data ⊥ alfars-persistence`. |

#### Unified Secret Credential Reader (`fs::credential`)

Absorbs credential loading from `alfars-mine/src/llm.rs`, `alfars-distributed/src/worker.rs`, and `windows_worker_fs::open_credential`. Remains strictly format-agnostic (zero base64url or `"credential"` filename rules).

```rust
pub struct CredentialReadPolicy {
    pub max_bytes: usize,
    pub allowed_unix_modes: &'static [u32], // e.g., &[0o600] or &[0o400, 0o600]
    pub require_same_owner: bool,           // default: true
    pub reject_nul_bytes: bool,             // caller-configurable (true for text API keys)
}

pub fn read_secret_bytes(
    path: &Path,
    policy: &CredentialReadPolicy,
) -> Result<SecretBytes, PersistenceError>;

pub fn read_private_credential(
    path: &Path,
    max_bytes: usize,
) -> Result<SecretBytes, PersistenceError>;
```

**Security Truth Table for `fs::credential::read_secret_bytes`**:

| Condition | Unix Behavior | Windows Behavior | Outcome |
|---|---|---|---|
| Symlink / Reparse point on leaf or ancestor | Rejected via `O_NOFOLLOW` + `symlink_metadata` | Rejected via `OPEN_REPARSE_POINT` + `WindowsStableDirectory` ancestor chain | `Err(Integrity / UnsupportedFilesystem)` |
| Hard link (`nlink != 1`) or non-regular file (FIFO/dir/device) | Rejected via `fstat` on opened fd | Rejected via `BY_HANDLE_FILE_INFORMATION.nNumberOfLinks != 1` | `Err(Integrity)` |
| Path swapped between stat and open (TOCTOU) | `(st_dev, st_ino)` mismatch between pre-stat and `fstat(fd)` | Ancestor `before_guards` / `after_guards` `(volume_serial, file_index)` mismatch | `Err(Integrity)` |
| Permissive permissions / wrong owner | `mode & 0o777` not in `allowed_unix_modes`, or `st_uid != geteuid()` | Owner SID mismatch or DACL not protected owner-only (`D:P` + `FA`/`FR`) | `Err(Integrity)` |
| File length `> policy.max_bytes` | Bounded read up to `max_bytes + 1`; excess detected without unbounded allocation | Bounded read up to `max_bytes + 1`; excess detected | `Err(LimitExceeded)` |
| Contains `0x00` when `reject_nul_bytes == true` | Buffer zeroized on drop | Buffer zeroized on drop | `Err(Integrity)` |
| Valid private secret | Returned wrapped in `zeroize::Zeroizing<Vec<u8>>` | Returned wrapped in `zeroize::Zeroizing<Vec<u8>>` | `Ok(Zeroizing<Vec<u8>>)` |

#### Anonymous Sandbox Scratch Directories (`fs::scratch`)

Absorbs `crates/alfars-strat/src/model/scratch.rs` (183 LOC), enabling `alfars-strat` to drop both `rustix` and `tempfile`.

```rust
pub struct ScratchDirectory { /* platform-guarded handle chain + path */ }

impl ScratchDirectory {
    /// Creates an exclusive process-local child directory (`<prefix><uuid>`)
    /// under `root` (rejecting any path containing a `target` component).
    pub fn new(root: &Path, prefix: &str) -> Result<Self, PersistenceError>;

    /// Revalidates every ancestor's `(dev, ino)` (Unix) or `(volume_serial, file_index)` (Windows).
    pub fn validate(&self) -> Result<(), PersistenceError>;

    /// Creates an anonymous temporary file (unlinked immediately on Unix;
    /// exclusive DELETE_ON_CLOSE on Windows) after revalidating the chain.
    pub fn anonymous_file(&self) -> Result<File, PersistenceError>;
}
```

- **Preconditions**: `prefix` is a single safe ASCII prefix (no separators, no `..`); `root` does not pass through any component equal (ASCII case-insensitive) to `"target"`.
- **Drop Invariant**: `Drop` first runs `self.validate()`. If ownership/identity changed, `Drop` aborts cleanup without traversing or unlinking a redirected path. Otherwise it removes only the empty generated child directory (`unlinkat(..., AT_REMOVEDIR)` on Unix; `remove_dir` on Windows) — never recursive `remove_dir_all`.

---

## 3. Domain 1b: Pure Byte-Level Compression (`compress`)

`compress` exclusively encapsulates `lz4` (`lz4-sys` C-FFI) for raw byte slices and `Read`/`Write` streams, eliminating direct `lz4` dependencies from L3 `alfars-lab` (`factor_cache.rs`) and L4 `alfars-cli` (`ingest/tushare/client.rs`).

### 3.1 Public API Contract

```rust
/// Compression effort level (maps to LZ4 block / frame encoder settings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionLevel {
    Fast,        // LZ4 default fast mode
    Level(u32),  // Explicit HC/frame level (clamped/validated: 1..=12; e.g., Level(4) for Tushare raw archive)
}

/// Pure LZ4 raw block compression (no length prefix; matches `factor_cache.rs` `.afac` v1 layout).
/// Rejects inputs whose length exceeds `i32::MAX` (LZ4 C-API block limit).
pub fn compress_block(input: &[u8], level: CompressionLevel) -> Result<Vec<u8>, PersistenceError>;

/// Memory-bounded LZ4 raw block decompression when the exact expected uncompressed length is known.
/// Fails closed BEFORE allocation if `expected_len > max_uncompressed_bytes` (`DecompressionLimitExceeded`)
/// or if lengths exceed `i32::MAX` (`LimitExceeded`), and verifies decoded length == `expected_len`.
pub fn decompress_block_exact(
    compressed: &[u8],
    expected_len: usize,
    max_uncompressed_bytes: usize,
) -> Result<Vec<u8>, PersistenceError>;

/// Memory-bounded LZ4 raw block decompression when only an upper safety ceiling is known.
/// Grows geometrically strictly up to `max_uncompressed_bytes` and fails closed on overflow or corruption.
pub fn decompress_block_bounded(
    compressed: &[u8],
    max_uncompressed_bytes: usize,
) -> Result<Vec<u8>, PersistenceError>;

/// Streaming LZ4 frame encoder wrapping any `W: std::io::Write` (zero OS FS coupling).
pub struct Lz4StreamEncoder<W: std::io::Write> { /* encapsulates lz4::Encoder<W> */ }

impl<W: std::io::Write> Lz4StreamEncoder<W> {
    pub fn new(writer: W, level: CompressionLevel) -> Result<Self, PersistenceError>;
    pub fn finish(self) -> Result<W, PersistenceError>; // flushes LZ4 end-mark and returns inner writer
}
impl<W: std::io::Write> std::io::Write for Lz4StreamEncoder<W> { /* ... */ }

/// Memory-bounded streaming LZ4 frame decoder wrapping any `R: std::io::Read`
/// (aliased as `BoundedLz4StreamDecoder<R>`). Tracks cumulative emitted bytes,
/// aborts immediately upon exceeding `max_uncompressed_bytes`, and verifies the
/// LZ4 frame end-mark and checksum on `finish()` / `read_all_bounded()`.
pub struct Lz4StreamDecoder<R: std::io::Read> { /* encapsulates lz4::Decoder<R> + byte budget */ }
pub type BoundedLz4StreamDecoder<R> = Lz4StreamDecoder<R>;

impl<R: std::io::Read> Lz4StreamDecoder<R> {
    pub fn new(reader: R, max_uncompressed_bytes: u64) -> Result<Self, PersistenceError>;
    pub fn bytes_read(&self) -> u64;
    pub fn finish(self) -> Result<R, PersistenceError>;
    pub fn read_all_bounded(self) -> Result<Vec<u8>, PersistenceError>;
}
impl<R: std::io::Read> std::io::Read for Lz4StreamDecoder<R> { /* ... */ }

/// Convenience helper decoding an entire bounded LZ4 frame stream with end-mark verification.
pub fn read_stream_bounded<R: std::io::Read>(
    reader: R,
    max_uncompressed_bytes: u64,
) -> Result<Vec<u8>, PersistenceError>;
```

### 3.2 Decompression-Bomb & Error Truth Table

| Scenario | Block API (`decompress_block_exact` / `decompress_block_bounded`) | Streaming API (`Lz4StreamDecoder` / `read_stream_bounded`) | Expected Error |
|---|---|---|---|
| Valid compressed input within bound | Allocates exact `expected_uncompressed_bytes` via `try_reserve_exact`, decodes, verifies exact length | Streams chunks while `total_emitted <= max_uncompressed_bytes` | `Ok(...)` |
| `expected_uncompressed_bytes > max_uncompressed_bytes` | Fails **before** allocating output buffer | N/A (streaming tracks running counter) | `Err(DecompressionLimitExceeded { requested, limit })` |
| Malicious frame expands past `max_uncompressed_bytes` mid-stream | Fails at `lz4` output buffer ceiling | Stops reading immediately when `emitted + n > max_uncompressed_bytes` | `Err(DecompressionLimitExceeded { requested, limit })` |
| Input exceeds LZ4 `i32::MAX` block limit (`compress_block` / `decompress_block_bounded`) | Fails **before** FFI call (zero integer truncation) | Supported (frame stream handles `> 2 GiB` up to `u64` budget) | `Err(LimitExceeded)` (block only) |
| Truncated / bit-flipped LZ4 payload | Fails with LZ4 decode error or length mismatch | Fails on EOF before LZ4 end-mark or frame checksum mismatch | `Err(DecompressionFailed)` |
| `CompressionLevel::Level(0)` or `Level(> 12)` | Rejected fail-closed at entry | Rejected fail-closed at entry | `Err(InvalidConfig)` |

### 3.3 Negative Boundary (Container-Format Agnostic)

`compress` MUST NEVER:
- Perform file open/create/rename/fsync calls (callers compose `compress` with `atomic` or `fs`).
- Depend on `zip`, `crc32fast`, `flate2`, `arrow`, or `parquet`.
- Know about `.afac` binary headers (`alfars-lab::factor_cache`), Tushare `RawEnvelope` JSON (`alfars-cli`), or Stored-ZIP research bundles (`alfars-lab`).
