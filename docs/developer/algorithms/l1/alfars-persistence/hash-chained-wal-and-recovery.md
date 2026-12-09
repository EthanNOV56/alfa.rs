# `alfars-persistence::wal` Hash-Chained Append-Only Log & Crash-Recovery Algorithms

> Layer: **L1 Control-Plane (`alfars-persistence`)** · Architecture: [alfars-persistence.md](../../../architecture/modules/l1/alfars-persistence.md) · Specification: [wal.md](../../../specifications/l1/alfars-persistence/wal.md)

This document specifies the physical binary framing, cryptographic SHA-256 hash-chain tamper-evidence proof, crash-recovery scanning state machine (distinguishing recoverable tail torn-writes from fail-closed interior corruption), batch `fsync` amortization, and complexity bounds for `alfars_persistence::wal`.

---

## 1. Physical Binary Layout & Byte Alignment

A WAL file is a strictly sequential byte stream with zero in-place overwrites (except controlled tail truncation during `ReadWriteRecoverTail` recovery):

```text
Offset 0                                     Offset 16
+------------+--------+-------+------------+  +-----------------------------------------------------------+
| "AFWAL001" | ver=1  | flg=0 | rsvd=0     |  | Frame 0 | Frame 1 | ... | Frame N-1 | [optional torn tail]|
| (8B ASCII) | (2B LE)| (2B)  | (4B LE)    |  +-----------------------------------------------------------+
+------------+--------+-------+------------+

Single Frame Layout (84 bytes fixed overhead + payload_len bytes):
+---------+-------+-------+--------+---------+------------+--------------------+--------------------+
| "WFRM"  | ver=1 | flg=0 | seq    | len     | prev_hash  | payload            | frame_hash         |
| (4B)    | (2B)  | (2B)  | (8B LE)| (4B LE) | (32B)      | (len bytes)        | (32B SHA-256)      |
+---------+-------+-------+--------+---------+------------+--------------------+--------------------+
  0..4      4..6    6..8    8..16    16..20    20..52       52..(52+len)         (52+len)..(84+len)
```

### Alignment & Framing Design Choices
- **Packed Little-Endian Fixed Header (52 bytes) + Trailing Digest (32 bytes)**:
  - All integers use explicit `from_le_bytes` / `to_le_bytes` decoding with zero `unsafe` struct transmutation (`#![forbid(unsafe_code)]`) and zero padding bytes that could leak uninitialized memory or vary across architectures.
  - Because `frame_hash` sits at the **very end** of the frame (`offset + 52 + payload_len .. offset + 84 + payload_len`), a partial sequential `write_all` interrupted by power loss or `SIGKILL` either terminates short of `84 + payload_len` bytes or leaves an incomplete/zeroed digest trailer.
- **No Unbounded Allocation Before Length Bound Check**:
  - The 52-byte header is always read into a stack array `[u8; 52]`.
  - `payload_len` is checked against `config.max_frame_payload_bytes` **before** allocating any heap buffer.

---

## 2. SHA-256 Hash-Chain Tamper-Evidence Invariants

### Inductive Definition
Let $D = \texttt{"alfars.wal.frame.v1\textbackslash0"}$ (20-byte domain separation tag preventing cross-protocol hash collisions with `checkpoint` or `blob` digests). Define:

$$
H_{-1} = \texttt{0x00}^{32}
$$

$$
H_i = \text{SHA-256}\Big(D \;\|\; \text{ver}_i \;\|\; \text{flg}_i \;\|\; \text{seq}_i \;\|\; \text{len}_i \;\|\; H_{i-1} \;\|\; \text{payload}_i\Big) \quad \text{for } i = 0, 1, \dots, N-1
$$

### Security Properties (Under SHA-256 Collision Resistance)
1. **Single-Bit Modification Detection (Theorem)**:
   Suppose an adversary flips any bit in frame $k$ ($0 \le k < N$) — whether inside `ver_k`, `flg_k`, `seq_k`, `len_k`, `prev_hash_k`, `payload_k`, or `frame_hash_k`:
   - *Case A (Modified header/payload of frame $k$, `frame_hash_k` unchanged)*: Recomputing $H_k'$ yields $H_k' \ne H_k$ with overwhelming probability (second-preimage resistance of SHA-256), immediately failing verification at frame $k$.
   - *Case B (Modified frame $k$ AND recomputed `frame_hash_k'`)*: If $k < N - 1$, frame $k+1$ stores `prev_hash_{k+1} = H_k \ne H_k'`, causing an immediate hash-chain break at frame $k+1$. To hide a modification at frame $k$, the adversary must rewrite **every** subsequent frame $k+1 \dots N-1$, changing the final `head_hash` $H_{N-1}$ (which L3 consumers such as `alfars-audit` anchor in external checkpoints/signatures).
2. **Deletion / Reordering / Insertion Detection**:
   - Deleting any interior frame $k$ breaks both `seq` contiguity (`seq_{k+1} = k + 1 != k`) and `prev_hash` linkage (`H_k != H_{k-1}`).
   - Swapping any two frames breaks both `seq` monotonicity and `prev_hash`.
   - Prefix-truncating frame $0$ fails genesis check (`seq_0 != 0` and `prev_hash_0 != 0x00^32`).

---

## 3. Crash-Recovery & Verification Scanning State Machine

The single most critical correctness invariant of `WalStore::open` is **never confusing interior corruption with a trailing torn write**.

```mermaid
stateDiagram-v2
    [*] --> ReadFileHeader: "open file + acquire ExclusiveFileLock (RW modes)"
    ReadFileHeader --> FailUnsupported: "bad magic / ver!=1 / flg!=0 / rsvd!=0"
    ReadFileHeader --> FailCorruption: "file_len < 16 bytes"
    ReadFileHeader --> ScanLoop: "header valid; offset=16, expected_seq=0, prev_hash=0^32"

    ScanLoop --> CleanComplete: "offset == file_len (exact EOF)"
    ScanLoop --> TrailingShortRead: "remaining < 52 bytes (incomplete frame header)"
    ScanLoop --> ValidateHeader: "read 52B header into stack buffer"

    ValidateHeader --> CheckTailOrCorrupt: "bad magic / ver!=1 / flg!=0 / seq!=expected / prev_hash!=expected / len>max"
    ValidateHeader --> TrailingShortRead: "remaining < 84 + payload_len (truncated payload or trailer)"
    ValidateHeader --> VerifyDigest: "read payload (bounded) + 32B frame_hash"

    VerifyDigest --> AdvanceFrame: "computed_hash == frame_hash"
    VerifyDigest --> CheckTailDigestMismatch: "computed_hash != frame_hash"

    AdvanceFrame --> ScanLoop: "offset += 84 + len; expected_seq += 1; prev_hash = frame_hash"

    CheckTailOrCorrupt --> FailCorruption: "ALWAYS fail closed on seq/prev_hash/len mismatch OR non-EOF bytes"
    CheckTailOrCorrupt --> TrailingShortRead: "strictly partial/zeroed tail header at EOF (no following valid frame)"

    CheckTailDigestMismatch --> FailCorruption: "offset + 84 + len < file_len (INTERIOR frame corrupted!)"
    CheckTailDigestMismatch --> TrailingTornDigest: "offset + 84 + len == file_len (strictly final frame at EOF)"

    TrailingShortRead --> FailCorruption: "mode is ReadOnlyStrict or ReadWriteStrict"
    TrailingShortRead --> TruncateTail: "mode is ReadWriteRecoverTail"

    TrailingTornDigest --> FailCorruption: "mode is ReadOnlyStrict or ReadWriteStrict"
    TrailingTornDigest --> TruncateTail: "mode is ReadWriteRecoverTail (strictly torn final frame)"

    TruncateTail --> RecoveredComplete: "file.set_len(valid_bytes) + file.sync_all()"
    CleanComplete --> [*]
    RecoveredComplete --> [*]
    FailUnsupported --> [*]
    FailCorruption --> [*]
```

### Exact Boundary Rule: Interior Corruption vs. Recoverable Torn Tail

Let `valid_bytes` be the end offset of the last cryptographically verified frame $k-1$, and let `frame_end = valid_bytes + 84 + payload_len`.

1. **Guaranteed Fail-Closed (`Err(WalCorruption)`, ZERO truncation in ALL modes)**:
   - Any frame with `frame_end < file_len` that fails magic, version, flags, `seq`, `prev_hash`, `payload_len > max`, or `frame_hash` check. Because additional bytes exist beyond this frame, it is an **interior** frame; truncating it would silently destroy committed data or hide tampering.
   - Any frame whose `seq != expected_seq` or `prev_hash != expected_prev_hash` (when header magic `"WFRM"` is valid and header is complete) — indicates chain tampering or wrong stream concatenation, not an incomplete tail write.
   - Any frame declaring `payload_len > config.max_frame_payload_bytes` — fails closed before allocation.
2. **Recoverable Torn Tail (ONLY under `WalOpenMode::ReadWriteRecoverTail`)**:
   - Condition A (Short EOF): `file_len - valid_bytes < 52` (incomplete header at EOF), OR header has valid magic `"WFRM"`, `ver == 1`, `flg == 0`, `seq == expected_seq`, `prev_hash == expected_prev_hash`, `payload_len <= max_frame_payload_bytes`, and `frame_end > file_len` (payload or 32B trailer truncated at EOF).
   - Condition B (Torn Final Frame Flush): `frame_end == file_len` (strictly the very last record at EOF), header matches `(WFRM, ver=1, flg=0, expected_seq, expected_prev_hash)`, and `computed_hash != frame_hash` (modeling a filesystem that extended file size before flushing payload/trailer sectors on power loss).
   - Recovery Action: `file.set_len(valid_bytes)?`, `file.sync_all()?`, seek to `valid_bytes`, and report `truncated_tail_bytes = orig_len - valid_bytes`.

> **Design Note for Strict Forensic Audits**: Forensic / audit-verification callers (`alfars-audit` compliance checks) open the WAL with `WalOpenMode::ReadOnlyStrict` (or call `verify_chain()`), which fails closed on **both** interior corruption and any trailing torn bytes so even an unrecovered crash tail is explicitly visible.

---

## 4. Write Path, Batch `fsync` Amortization & Complexity

### Single Append (`append`) & Batch Append (`append_batch`)
1. **Pre-Flight Check (Zero Partial Writes on Limit Error)**:
   - For `append_batch(payloads)`, pre-compute exact encoded byte total:
     $$\Delta B = \sum_{j=0}^{m-1} (84 + |\text{payload}_j|)$$
   - Validate every $|\text{payload}_j| \le \text{max\_frame\_payload\_bytes}$ and `file_bytes + \Delta B <= max_file_bytes` **before** issuing any write syscall.
2. **Single Contiguous Buffer Write**:
   - Encode frames sequentially in a bounded staging buffer (computing chained hashes $H_{\text{next}}, H_{\text{next}+1}, \dots, H_{\text{next}+m-1}$ in memory), seek to `valid_bytes`, and issue `write_all`.
   - **Rollback on Partial Write Error**: If `write_all` returns `Err` (e.g., `ENOSPC`), execute `file.set_len(prev_valid_bytes)` + `file.sync_all()`. If rollback fails, latch `health = RECOVERY_REQUIRED` so no subsequent write can proceed on an indeterminate tail.
3. **`fsync` Amortization**:
   - Under `WalSyncPolicy::EveryWrite`, `append_batch` of $m$ payloads pays **1** `file.sync_all()` instead of $m$ `sync_all()` calls, reducing disk barrier latency by $m\times$ while preserving atomic prefix durability.
   - Under `WalSyncPolicy::ExplicitSync`, callers explicitly invoke `WalStore::sync()` at commit boundaries.

### Time & Space Complexity Summary

Let $F$ be total frames in the WAL, $B_{\text{file}}$ total file bytes, $B_{\max} = \text{max\_frame\_payload\_bytes}$, and $K$ the requested `max_records` in `replay_from`.

| Operation | Time Complexity | Peak RAM Complexity | Disk Barriers (`fsync`) |
|---|---|---|---|
| `WalStore::open` / `verify_chain` | $O(F + B_{\text{file}})$ (single sequential scan + SHA-256) | $O(B_{\max})$ (reuses one bounded scratch buffer across all frames; never loads full file) | `0` (clean) or `1` (tail truncate) or `2` (new file + parent dir) |
| `WalStore::append` | $O(|\text{payload}|)$ | $O(|\text{payload}|)$ | `1` (`EveryWrite`) or `0` (`ExplicitSync`) |
| `WalStore::append_batch(m)` | $O(\sum |\text{payload}_j|)$ | $O(\sum |\text{payload}_j|)$ | `1` amortized (`EveryWrite`) or `0` (`ExplicitSync`) |
| `WalStore::replay_from(seq, K, cap)` | $O(B_{\text{file}})$ sequential scan (re-verifying hashes) | $O(\min(\text{cap}, K \cdot B_{\max}))$ (strictly bounded by `max_total_payload_bytes`) | `0` |

### Large-Log Evolution Note (Future Segmentation / Rotation)
Current Stage 2–3 `wal` targets single-file control-plane streams (audit trails, trial ledgers) bounded by `max_file_bytes` where sequential scan takes milliseconds. Because every frame carries an explicit `u64` `seq` and 32-byte `prev_hash`, future multi-segment log rotation (`wal-000000.log`, `wal-000001.log`) can chain segment $S+1$'s first frame directly onto segment $S$'s final `head_hash` without altering the 84-byte frame wire format.
