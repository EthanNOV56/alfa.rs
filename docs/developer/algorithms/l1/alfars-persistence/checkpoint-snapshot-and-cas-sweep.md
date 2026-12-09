# `alfars-persistence::{checkpoint, blob}` Snapshot Transaction, `ALFARS-CKPT-V2` & CAS Sweep Algorithms

> Layer: **L1 Control-Plane (`alfars-persistence`)** · Architecture: [alfars-persistence.md](../../../architecture/modules/l1/alfars-persistence.md) · Specifications: [checkpoint.md](../../../specifications/l1/alfars-persistence/checkpoint.md) · [blob.md](../../../specifications/l1/alfars-persistence/blob.md)

This document specifies the bounded-memory transaction execution engine and `ALFARS-CKPT-V2` codec for `checkpoint`, alongside single-pass streaming CAS publication and Mark-and-Sweep physical reclamation for `blob`.

---

## 1. Bounded-Memory Checkpoint Transactions (`checkpoint`)

### 1.1 `AllocationBudget` Accounting Model
Every `CheckpointStore` observation and transaction enforces a strict per-operation memory cap `max_task_allocation_bytes` so neither an adversary nor a malformed batch can trigger an aborting OOM panic:
- **`AllocationBudget { used, limit, durable }`**:
  - Tracks live heap capacity (not merely `len()`) via checked addition (`used.checked_add(bytes)`).
  - String/byte copies use `try_reserve_exact(len)` followed immediately by `budget.charge(buf.capacity(), stage)`.
  - `HashMap` insertions preflight `checked_capacity_bytes::<(String, Vec<u8>)>(additional)`, invoke `map.try_reserve(additional)`, and charge the actual bucket capacity delta `(new_cap - old_cap) * sizeof((K, V))`.
- **Retained Live State Tracking (`state_live_bytes: AtomicUsize`)**:
  - Under `LocalFile`, the handle maintains `state_live_bytes` equal to the exact heap footprint of `(schema.capacity() + checkpoints.capacity() * sizeof((String, Vec<u8>)) + sum(k.capacity() + v.capacity()))`.
  - Every `observe_with_task_limit` / `transaction_with_task_limit` subtracts `state_live_bytes` from `min(config.max_task_allocation_bytes, caller_cap)` so retained state and transient transaction buffers share a single unified ceiling.

### 1.2 Double-Buffered Atomic Snapshot Transaction Algorithm
To guarantee **all-or-nothing isolation** (failed mutations or failed disk publications never pollute live memory) **without** an unaccounted infallible `StoreState::clone()`:

1. **Health & Fork Pre-Check**: Verify `getpid() == opening_pid` and `health.load(Acquire) == HEALTHY`; acquire `state` mutex (fail-closed on poison → `RecoveryRequired`); re-verify health under lock.
2. **Fallible Bounded Candidate Clone**:
   - Encode current `state` into canonical `ALFARS-CKPT-V2` body bytes (`predecessor_body`) charging `current_live_bytes` as baseline.
   - Decode `predecessor_body` into a fresh `candidate` map with strict `try_reserve_exact` accounting (`clone_initial = current_live_bytes + predecessor_body.capacity()`).
   - Verify exact accounting parity (`decoded_task == clone_initial + candidate_live_before`), then drop `predecessor_body`.
3. **Mutate Candidate Under Remaining Allowance**:
   - Compute `operation_allowance = effective_limit - (current_live_bytes + candidate_live_before)`.
   - Run caller closure `operation(&mut candidate, &operation_limits)` (e.g., `insert_if_absent_exact_batch` validates all entries, duplicates, limits, and conflicts before mutating `candidate`). If closure returns `Err`, `candidate` drops and live `state` is completely untouched.
4. **Encode & Envelope**:
   - Recompute `candidate_live_after`; verify `current_live_bytes + candidate_live_after <= effective_limit`.
   - Encode `candidate` → `successor_body` (`ALFARS-CKPT-V2` canonical sorted body).
   - Build 60-byte header + SHA-256 envelope (`total <= limits.max_state_bytes`).
5. **Durable Publication (`publish_successor`)**:
   - Create sibling exclusive temp `.state-v2.<pid>.<counter>.<uuid>.tmp` (mode `0o600`, `O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC`).
   - `write_all(envelope)` + `file.sync_all()` + close. (Failure unlinks temp and returns `Io`; handle remains `HEALTHY` and live `state` unchanged.)
   - `renameat(state_fd, tmp, state_fd, "state-v2.bin")`. (Failure unlinks temp and returns `Io`; handle remains `HEALTHY`.)
   - `fsync(state_fd)`. (**If this fails**, outcome on disk is indeterminate: store `health = RECOVERY_REQUIRED`, return `Err(WriteIndeterminate)`, and do **not** swap `*state = candidate`.)
6. **Commit in Memory**:
   - Swap `*state = candidate` and store `state_live_bytes = candidate_live_after` (`Ordering::Release`). Return `Ok(receipt)`.

### 1.3 Health & Fork State Machine (`LocalFile`)

```mermaid
stateDiagram-v2
    [*] --> Healthy: "open(): lock acquired, stale temps cleaned, ALFARS-CKPT-V2 verified, opening_pid recorded"
    Healthy --> Healthy: "observe() or transaction() succeeds"
    Healthy --> Healthy: "Failure BEFORE renameat (temp unlinked, live state untouched)"
    Healthy --> RecoveryRequired: "Failure AFTER renameat (dir fsync error or lost ack) -> WriteIndeterminate"
    Healthy --> RecoveryRequired: "State mutex poisoned -> RecoveryRequired"
    Healthy --> ForkRejected: "getpid() != opening_pid -> RecoveryRequired"
    RecoveryRequired --> RecoveryRequired: "All clones fail closed with RecoveryRequired"
    RecoveryRequired --> [*]: "Drop all clones and reopen store cleanly"
    ForkRejected --> [*]: "Child process cannot use inherited handle"
```

---

## 2. `ALFARS-CKPT-V2` Compact Serialization & Complexity

Removing the 14 dead `StoreState` fields collapses both the wire format and retained-bytes accounting from ~1,360 LOC across 15 heterogeneous maps down to a single sorted key-value table:

```text
+--------------------+---------+-------+-------------+---------------------+-----------------------------+
| Magic (16B)        | Ver(2B) | Flg(2)| BodyLen(8B) | SHA-256(body) (32B) | Canonical Body (BodyLen B)  |
| "ALFARS-CKPT-V2\0\0" | 0x0002 | 0x0000| u64 BE      | [u8; 32]            | schema + N sorted (k, v)    |
+--------------------+---------+-------+-------------+---------------------+-----------------------------+
```

### Encoding Algorithm (`encode_state`)
1. Validate `schema.len() <= max_key_bytes` and `checkpoints.len() <= max_records`.
2. Collect references `keys: Vec<&str>` with `try_reserve_exact(N)` and sort ascending (`sort_unstable`) so on-disk bytes are 100% deterministic regardless of `HashMap` random `RandomState` seed.
3. Pre-compute exact body length $B = 4 + |S| + 8 + \sum_{i=1}^{N} (4 + |k_i| + 8 + |v_i|)$ using checked arithmetic; assert `60 + B <= max_state_bytes` before reserving output buffer.
4. Allocate `Vec<u8>` via `try_reserve_exact(B)` and stream `schema`, `N`, and each `(k_i, v_i)` in one linear pass.

### Decoding Algorithm (`decode_state`)
1. Verify file size `>= 60` and `<= max_state_bytes`; check `magic == b"ALFARS-CKPT-V2\0\0"`, `version == 2`, `flags == 0`, and `60 + body_len == input.len()`.
2. Compute `SHA-256(&input[60..])` in one pass and verify constant-time/exact equality against bytes `[28..60]`.
3. Read `schema` (`<= max_key_bytes`, valid UTF-8) and `entry_count` (`<= max_records`).
4. Reserve `HashMap::with_capacity` fallibly via `try_reserve(entry_count)` charged to `AllocationBudget`.
5. Loop `entry_count` times: read `(k, v)`, verify strict ascending order `prev_key < k` (eliminating duplicate-key smuggling in $O(1)$ extra space), check `|k| <= max_key_bytes` and `|v| <= max_record_bytes`, charge capacities, and insert.
6. Verify `cursor == body.len()` (zero trailing garbage).

### Complexity Comparison

| Phase | Pre-ADR-009 v1 (`15` tables, `DataVersion` chains) | `ALFARS-CKPT-V2` (`checkpoints` only) |
|---|---|---|
| Encode Time | $O(\sum M_t \log M_t + B)$ across 15 tables | $O(N \log N + B)$ where $N = |\text{checkpoints}|$, $B =$ total bytes |
| Decode Time | $O(B)$ across 15 decoders + iterative `Drop` | $O(B)$ single linear pass + single SHA-256 pass |
| Peak Transaction Memory | $O(\text{live} + \text{candidate} + \text{body} + \text{envelope})$ (15 maps) | Strictly $\le \text{max\_task\_allocation\_bytes}$ (1 map) |
| Retained-Bytes Accounting | 15 traversal routines (~230 LOC) | $O(N)$ single loop (~15 LOC) |

---

## 3. Single-Pass Streaming CAS Staging & Idempotent Publish (`blob`)

### Single-Pass Write-While-Hashing (`stage`)
1. Validate caller `expected` descriptor (if provided) and fast-path check whether `<root>/blobs/sha256/<digest>` already exists:
   - If present, stream-hash existing file in `buffer_bytes` chunks (`4 KiB..1 MiB`). If identical → return `StagedBlob { temp_path: None }` (zero write I/O). If different → fail closed `Err(Integrity)`.
2. Check prospective quota `(blob_count + 1, total_bytes + expected_len)` under state mutex; reject early if over limit.
3. Open exclusive temp `.blob.<pid>.<seq>.<nonce>.tmp` inside `<root>/staging/` (`O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC` on Unix; `OpenOptions::create_new(true)` + `FILE_FLAG_OPEN_REPARSE_POINT` under revalidated `WindowsStableDirectory` on Windows).
4. Allocate fixed chunk buffer `buffer_bytes` via `try_reserve_exact` (constant memory independent of blob size).
5. **Single-Pass Loop**: Read chunk → check cumulative `observed <= max_blob_bytes` (and `<= expected.byte_len`) → `temp.write_all(chunk)` → `sha256.update(chunk)`.
6. Finalize digest; verify `observed >= 1` and matches `expected` (if provided). Call `temp.sync_all()` and close handle.

### Concurrent Publish Interleaving Analysis

```mermaid
sequenceDiagram
    participant W1 as "Writer 1 (same digest D)"
    participant W2 as "Writer 2 (same digest D)"
    participant FS as "OS Filesystem (blobs/sha256)"

    par Independent Staging
        W1->>FS: "write + sync .blob.p1.1.tmp (SHA-256 = D)"
        W2->>FS: "write + sync .blob.p2.2.tmp (SHA-256 = D)"
    end

    W1->>FS: "rename_no_replace(.blob.p1.1.tmp -> D)"
    FS-->>W1: "Ok(()) [Winner]"
    W2->>FS: "rename_no_replace(.blob.p2.2.tmp -> D)"
    FS-->>W2: "Err(EEXIST) [Loser]"

    W1->>FS: "fsync(blobs/sha256) + reopen & rehash D"
    W1-->>W1: "blob_count += 1, total_bytes += len -> Ok(Published)"

    W2->>FS: "unlink(.blob.p2.2.tmp) + open & rehash D"
    W2-->>W2: "Hash matches D -> Ok(AlreadyExists) (quota unchanged)"
```

- **Complexity (`stage` + `publish`)**: $O(L)$ I/O and SHA-256 time for blob length $L$; $O(\text{buffer\_bytes})$ = $O(1)$ peak RAM regardless of $L$.

---

## 4. Physical Mark-and-Sweep Sweep Algorithm (`blob::sweep_unreferenced`)

### Separation of Concerns
- **Mark Phase (L3 Policy — `alfars-warehouse::retention::BlobRetentionPolicy`)**: Caller computes `reachable: HashSet<String>` from promoted production `ArtifactClosure`s, `PromotionReceipt`s, named `ResearchBlobPin`s, and explicit digests while enforcing `WarehouseMode::ResearchRw` and preventing concurrent L3 publication of new unindexed roots.
- **Sweep Phase (L1 Mechanism — `BlobStore::sweep_unreferenced`)**:
  1. Acquire `BlobStore` internal `state: Mutex<BlobQuotaState>` (blocking concurrent in-process `publish()` calls so a newly published object cannot race with deletion or quota accounting).
  2. Open `<root>/blobs/sha256/` via descriptor/stable-handle (leaving `<root>/staging/` physically isolated and completely untouched so live in-flight `stage()` temp files remain safe and publish normally after sweep) and iterate all directory entries:
     - If name is not a valid 64-char lowercase hex SHA-256 → abort Phase 1 with `Err(Integrity)` (zero deletions).
     - Stat via `AT_SYMLINK_NOFOLLOW` / `symlink_metadata`, asserting `RegularFile && !is_symlink && nlink == 1` → abort Phase 1 with `Err(Integrity)` (zero deletions) on any symlink, directory, or hard link.
     - Probe `reachable.contains(&digest)` in $O(1)$ expected time:
       - Present → `kept += 1`.
       - Absent → append `(digest, len)` to `to_delete`.
  3. **Phase 2 Unlink**: For each `(digest, len)` in `to_delete`:
     - `unlink_at(blob_dir_fd, digest, false)` (Unix) or `remove_file` + `dir_guard.revalidate()` (Windows).
     - Decrement `state.blob_count` and `state.total_bytes` via saturating accounting; increment `deleted` and `reclaimed_bytes`.
  4. If `deleted > 0`, call `sync_all()` on `<root>/blobs/sha256/` before dropping the mutex.

### Complexity Summary
- Let $M$ be the number of on-disk objects in `blobs/sha256/` and $R$ the size of `reachable_digests`.
- **Time**: $O(M)$ directory scan + $O(M)$ expected $O(1)$ hash-set probes + $O(M - |M \cap R|)$ `unlinkat` syscalls + $O(1)$ directory `fsync`.
- **Space**: $O(U)$ for the candidate deletion roster where $U \le M$ is the count of unreachable objects (each entry is a fixed 64-byte digest + `u64` length).
