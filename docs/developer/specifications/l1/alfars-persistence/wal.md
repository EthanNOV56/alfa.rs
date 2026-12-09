# `alfars-persistence::wal` Specification

> Layer: **L1 Control-Plane (`alfars-persistence`)** · Architecture: [alfars-persistence.md](../../../architecture/modules/l1/alfars-persistence.md) · Algorithm: [hash-chained-wal-and-recovery.md](../../../algorithms/l1/alfars-persistence/hash-chained-wal-and-recovery.md) · Governing ADR: [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md)

This specification defines the contract for Domain 5 (`alfars_persistence::wal`): a pure physical, append-only, SHA-256 hash-chained byte-frame Write-Ahead Log (WAL) supporting `fsync` durability, controlled tail-truncation crash recovery, fail-closed tamper detection, and sequential/offset replay.

## Compliance Baseline

- **DAG Placement**: `wal` depends strictly on `{atomic, fs, compress, error}`. It MUST NEVER import `blob`, `checkpoint`, or `legacy` (`blob ⊥ checkpoint ⊥ wal`).
- **Opaque Bytes Only (Zero Business DTO Coupling)**: `wal` has zero knowledge of `SignedAuditEvent`, `FactorTrialRecord`, or any L0b/L3 schema. Upper-layer consumers serialize domain payloads via L0a `alfars-core::codec` (e.g., canonical JSON or length-delimited binary) and pass opaque `&[u8]` frames to `wal`.
- **Fail-Closed Tamper Integrity**: Any corruption in a committed interior frame, hash-chain break, sequence discontinuity, or payload size violation MUST return `Err(PersistenceError::WalCorruption { .. })` — **silent truncation or skipping of corrupted interior frames is strictly forbidden**.
- **Real L3 Consumers (No Unconsumed Shell)**: Implemented in Stage 2 and wired in Stage 3 to concrete L3 consumer `alfars-audit::wal_log::AuditWalLog` (append-only audit trail durability, verified end-to-end in `crates/alfars-audit/tests/wal_audit_durability.rs`).

---

## 1. Public Types & Configuration

```rust
/// Monotonic 0-based logical frame sequence number within a WAL stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WalSeq(pub u64);

/// Physical byte offset of a frame header from byte 0 of the WAL file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WalOffset(pub u64);

/// Policy governing how `WalStore::open` handles a trailing incomplete frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalOpenMode {
    /// Fail closed on any trailing incomplete frame (zero mutations; suitable for read-only/forensic inspection).
    ReadOnlyStrict,
    /// Open for appending; fail closed even on trailing incomplete frames without truncating.
    ReadWriteStrict,
    /// Open for appending; if and only if the final frame at EOF is a torn/incomplete write
    /// (zero preceding corruption), truncate back to the last valid frame boundary and `fsync`.
    ReadWriteRecoverTail,
}

/// Physical sync cadence for appended frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalSyncPolicy {
    /// Call `file.sync_all()` before returning from every `append` / `append_batch` (default).
    EveryWrite,
    /// Write to OS page cache; caller explicitly invokes `WalStore::sync()` at batch/commit boundaries.
    ExplicitSync,
}

/// Mandatory bounds and physical durability configuration for a WAL file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalConfig {
    pub path: PathBuf,                  // absolute normalized path to the WAL file
    pub open_mode: WalOpenMode,
    pub sync_policy: WalSyncPolicy,
    pub max_frame_payload_bytes: usize, // must be >= 1 (e.g., 16 MiB cap against OOM)
    pub max_file_bytes: u64,            // must be >= header + min frame overhead
    pub unix_mode: u32,                 // default: 0o600
}

/// One verified decoded frame returned during replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalRecord {
    pub seq: WalSeq,
    pub offset: WalOffset,
    pub prev_hash: [u8; 32],
    pub frame_hash: [u8; 32],
    pub payload: Vec<u8>,
}

/// Summary produced when opening and scanning a WAL file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalRecoveryReport {
    pub valid_frames: u64,
    pub valid_bytes: u64,
    pub last_seq: Option<WalSeq>,
    pub head_hash: [u8; 32],           // [0u8; 32] when valid_frames == 0
    pub truncated_tail_bytes: u64,     // non-zero ONLY when ReadWriteRecoverTail trimmed a torn tail
}

/// Current live WAL telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalStats {
    pub frame_count: u64,
    pub file_bytes: u64,
    pub next_seq: WalSeq,
    pub head_hash: [u8; 32],
}
```

### Configuration Preconditions
- `max_frame_payload_bytes >= 1` and `max_frame_payload_bytes <= u32::MAX as usize`.
- `max_file_bytes >= 100 + max_frame_payload_bytes as u64` (minimum 16-byte file header + 84-byte frame envelope + 1 max payload).
- Parent directory of `path` MUST exist as a real local durable directory (or be anchored via `fs::unix` / `fs::windows`), non-symlink.
- In `ReadWrite*` modes, `WalStore::open` acquires a non-blocking `atomic::lock::ExclusiveFileLock` on sibling `<filename>.lock` (mapping contention to `Err(PersistenceError::Busy(_))`).

---

## 2. Binary Wire Format Specification

Every WAL file consists of a 16-byte **File Header** followed by zero or more contiguous **Hash-Chained Frames** (all multi-byte integers encoded in **little-endian**).

### 2.1 File Header (16 bytes, at byte offset `0`)

| Offset | Size (bytes) | Field | Value / Rule |
|---|---|---|---|
| `0` | `8` | `file_magic` | Fixed ASCII bytes: `b"AFWAL001"` |
| `8` | `2` | `format_version` | `1u16.to_le_bytes()` |
| `10` | `2` | `flags` | `0u16.to_le_bytes()` (reserved; non-zero fails closed with `UnsupportedFormat`) |
| `12` | `4` | `header_reserved` | `0u32.to_le_bytes()` (must be zero; else `UnsupportedFormat`) |

### 2.2 Frame Layout (84 bytes overhead + `payload_len` bytes)

| Relative Offset | Size (bytes) | Field | Encoding & Invariant |
|---|---|---|---|
| `0` | `4` | `frame_magic` | Fixed bytes: `b"WFRM"` (`0x57, 0x46, 0x52, 0x4D`) |
| `4` | `2` | `frame_version` | `1u16.to_le_bytes()` |
| `6` | `2` | `frame_flags` | `0u16.to_le_bytes()` (reserved; non-zero → `WalCorruption`) |
| `8` | `8` | `seq` | `u64` LE; MUST equal `0` for first frame and `prev_seq + 1` for every subsequent frame |
| `16` | `4` | `payload_len` | `u32` LE; MUST satisfy `payload_len as usize <= config.max_frame_payload_bytes` |
| `20` | `32` | `prev_hash` | Previous frame's `frame_hash`; genesis frame (`seq == 0`) MUST use `[0u8; 32]` |
| `52` | `payload_len` | `payload` | Opaque caller bytes (`0..=max_frame_payload_bytes`) |
| `52 + payload_len` | `32` | `frame_hash` | Domain-separated SHA-256 digest over frame header + `prev_hash` + `payload` |

*(Total fixed frame overhead = `4 + 2 + 2 + 8 + 4 + 32 + 32 = 84` bytes per frame.)*

### 2.3 Hash-Chain Formula (Domain-Separated)

For frame $i$ with `(frame_version, frame_flags, seq, payload_len, prev_hash, payload)`:

$$
H_i = \text{SHA-256}\Big(\texttt{"alfars.wal.frame.v1\textbackslash0"} \;\|\; \text{frame\_version}_{\text{LE}} \;\|\; \text{frame\_flags}_{\text{LE}} \;\|\; \text{seq}_{\text{LE}} \;\|\; \text{payload\_len}_{\text{LE}} \;\|\; H_{i-1} \;\|\; \text{payload}_i\Big)
$$

where $H_{-1} = \texttt{0x00}^{32}$ (genesis zero hash). Placing `frame_hash` as the trailing 32-byte trailer guarantees that a torn write stopping anywhere inside the header, payload, or trailer fails either EOF length check or SHA-256 verification.

---

## 3. `WalStore` Operations Contract

```rust
pub struct WalStore { /* file, exclusive lock (RW modes), config, current stats, health */ }

impl WalStore {
    /// Opens (or creates + fsyncs header + parent dir on new file in RW mode),
    /// scans & verifies the full hash chain, and applies `open_mode` recovery semantics.
    pub fn open(config: WalConfig) -> Result<(Self, WalRecoveryReport), PersistenceError>;

    /// Appends one opaque frame, updating `next_seq` and `head_hash`.
    /// Rejects `ReadOnlyStrict` with `ReadOnlyViolation` and enforces `max_frame_payload_bytes` & `max_file_bytes`.
    pub fn append(&mut self, payload: &[u8]) -> Result<WalRecord, PersistenceError>;

    /// Appends a slice of payloads atomically in sequence with a single amortized `sync_all()`
    /// (under `WalSyncPolicy::EveryWrite`). Pre-validates every payload length and total file budget
    /// BEFORE writing the first byte so a limit error leaves the file untouched.
    pub fn append_batch(&mut self, payloads: &[&[u8]]) -> Result<Vec<WalRecord>, PersistenceError>;

    /// Sequentially replays up to `max_records` verified frames starting at `from_seq`
    /// (bounded by `max_total_payload_bytes` to protect memory).
    /// Past-end `from_seq` returns `Ok(Vec::new())` (never an error).
    pub fn replay_from(
        &self,
        from_seq: WalSeq,
        max_records: usize,
        max_total_payload_bytes: usize,
    ) -> Result<Vec<WalRecord>, PersistenceError>;

    /// Re-reads and cryptographically verifies the entire on-disk hash chain from offset 0.
    pub fn verify_chain(&self) -> Result<WalRecoveryReport, PersistenceError>;

    /// Flushes OS buffers to durable storage (`file.sync_all()`).
    pub fn sync(&mut self) -> Result<(), PersistenceError>;

    /// Returns current frame count, file byte length, next sequence number, and head hash.
    pub fn stats(&self) -> WalStats;
}
```

---

## 4. Safety, Corruption & Crash-Recovery Truth Table

`WalStore::open` and `WalStore::verify_chain` MUST enforce the following exact classification — **never conflating a torn tail write with interior corruption**:

| File / On-Disk Condition | `ReadOnlyStrict` | `ReadWriteStrict` | `ReadWriteRecoverTail` | Required Error / Outcome |
|---|---|---|---|---|
| **1. Non-existent file** | `Err(NotFound)` | Creates new file, writes 16B header, `sync_all()`, `sync_directory(parent)` | Creates new file, writes 16B header, `sync_all()`, `sync_directory(parent)` | `valid_frames = 0`, `head_hash = [0; 32]`, `truncated_tail_bytes = 0` |
| **2. Intact file** (valid 16B header + $N \ge 0$ valid contiguous frames ending exactly at EOF) | `Ok(report)` | `Ok(report)` | `Ok(report)` | `valid_frames = N`, `truncated_tail_bytes = 0` |
| **3. Empty 0-byte file or truncated file header (`1..15` bytes)** | `Err(WalCorruption)` | `Err(WalCorruption)` | If 0 bytes on freshly crashed create → reject (`WalCorruption`) unless explicitly empty pre-header; never overwrite arbitrary foreign file | **Fail closed** (`WalCorruption`) |
| **4. Invalid file magic or unknown `format_version` / non-zero `flags`** | `Err(UnsupportedFormat)` | `Err(UnsupportedFormat)` | `Err(UnsupportedFormat)` | **Fail closed** (never truncate foreign/newer format) |
| **5. Trailing torn write (EOF before full frame header, payload, or 32B `frame_hash` trailer)** — *all preceding frames $0 \dots k-1$ intact* | `Err(WalCorruption)` | `Err(WalCorruption)` | **Truncates file** to exact end of frame $k-1$ (`set_len(valid_bytes)` + `sync_all()`) | `Ok(report)` with `valid_frames = k`, `truncated_tail_bytes = orig_len - valid_bytes` |
| **6. Trailing zero-filled / torn partial tail whose final frame fails `frame_hash` AND reaches EOF** — *all preceding frames $0 \dots k-1$ intact and `remaining_bytes == frame_total_len` with torn trailer* | `Err(WalCorruption)` | `Err(WalCorruption)` | Truncates **only** if the mismatch is strictly on the final trailing record (no valid frame follows it) and `frame_magic`/`seq` indicate an in-flight tail write; otherwise fail closed | See Algorithm doc for exact boundary condition |
| **7. Interior frame byte flip / tampered payload / `frame_hash` mismatch** (more bytes exist after frame $j$, or valid frame $j+1$ exists) | `Err(WalCorruption { offset, seq, .. })` | `Err(WalCorruption { offset, seq, .. })` | **`Err(WalCorruption { offset, seq, .. })`** (ZERO truncation!) | **Fail closed** — tampering MUST NEVER be silently truncated |
| **8. Hash-chain break (`frame[j].prev_hash != frame[j-1].frame_hash`)** | `Err(WalCorruption)` | `Err(WalCorruption)` | **`Err(WalCorruption)`** (ZERO truncation!) | **Fail closed** |
| **9. Sequence discontinuity (`frame[j].seq != j`)** | `Err(WalCorruption)` | `Err(WalCorruption)` | **`Err(WalCorruption)`** (ZERO truncation!) | **Fail closed** |
| **10. Declared `payload_len > config.max_frame_payload_bytes`** | `Err(WalCorruption)` / `Err(LimitExceeded)` | `Err(WalCorruption)` / `Err(LimitExceeded)` | **`Err(WalCorruption)`** (fails **before** allocating payload buffer) | **Fail closed** (OOM protection) |
| **11. `append` fails mid-write** (e.g., `ENOSPC`) | N/A | Attempts rollback `set_len(prev_valid_bytes)` + `sync_all()`; if rollback fails, latches handle unhealthy (`RecoveryRequired`) | Same rollback + health latch | Never advances `next_seq` or `head_hash` on error |

---

## 5. Implemented L3 Consumer Integration Contract (Stage 3 Complete)

`WalStore` is actively consumed by L3 durability workflows (zero unconsumed shell):

1. **`alfars-audit::wal_log::AuditWalLog` (Append-Only Audit Trail Durability)**:
   - Encodes versioned `SignedAuditEvent` envelopes (`AUDIT_WAL_FORMAT_VERSION = 1`) via L0a `alfars_core::codec::canonical_json::canonical_json_to_vec_bounded` into opaque UTF-8 JSON bytes and appends to `WalStore` (`WalSyncPolicy::EveryWrite`, configurable `WalOpenMode`), with bounded strict decoding via `alfars_core::codec::json::deserialize_json_bounded`.
   - On `open`, `replay` / `replay_all`, and `verify_chain`, validates both physical L1 SHA-256 WAL hash-chain integrity and logical L3 `SignedAuditEvent` invariants (non-empty canonical actor, contiguous `EventId`, `prev` linkage, signed-event enforcement, and `ArtifactPromotion` binding validation) with zero direct `std::fs` writes or manual framing in `alfars-audit`.
2. **End-to-End Integration Contract Tests (`crates/alfars-audit/tests/wal_audit_durability.rs` & `crates/alfars-persistence/tests/control_plane_contracts.rs`)**:
   - Multi-event append + drop + reopen (`ReadOnlyStrict` / `ReadWriteStrict`) + `replay_all` / `replay` + `verify_chain`.
   - Torn-write tail simulation (truncate last frame mid-trailer → `ReadOnlyStrict` & `ReadWriteStrict` fail closed with `WalCorruption` → `ReadWriteRecoverTail` trims with `truncated_tail_bytes > 0`, intact prefix replayed, subsequent append chains cleanly).
   - Interior single-byte tamper simulation (flip 1 bit in frame 0 of a 3-event audit WAL → fail-closed `WalCorruption { seq: Some(0), .. }` in ALL modes including `ReadWriteRecoverTail`, with zero file truncation).
   - Concurrent dual-writer lock contention returning `PersistenceError::Busy` while `ReadOnlyStrict` forensic inspection succeeds.
   - Complementary Snapshot (`CheckpointStore`) + Incremental WAL Replay (`WalStore::replay_from`) with zero cross-coupling.
