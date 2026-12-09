# `alfars-persistence::{fs, compress, atomic}` Secure Filesystem, Locking, Bounded LZ4 & Atomic Durability Algorithms

> Layer: **L1 Control-Plane (`alfars-persistence`)** · Architecture: [alfars-persistence.md](../../../architecture/modules/l1/alfars-persistence.md) · Specifications: [fs-and-compress.md](../../../specifications/l1/alfars-persistence/fs-and-compress.md) · [atomic.md](../../../specifications/l1/alfars-persistence/atomic.md)

This document details the core data structures, anti-TOCTOU traversal algorithms, CR-183a Windows memory-estimation bounds, crash-consistency state machines, deadlock-freedom proofs, and anti-decompression-bomb algorithms underlying `fs`, `compress`, and `atomic`.

---

## 1. Unix Descriptor-Anchored Traversal & Anti-TOCTOU (`fs::unix`)

### Threat Model
Path-based syscalls (`open("/a/b/c")`, `unlink("/a/b/tmp")`) are vulnerable to Time-Of-Check-to-Time-Of-Use (TOCTOU) symlink/rename swaps on any intermediate path component.

### Component-by-Component `openat` Anchoring Algorithm
Given an absolute, lexically normalized path $P = /c_1/c_2/\dots/c_d$ (depth $d$, pre-validated to contain zero `.`, `..`, `//`, or trailing `/`):

1. **Root Anchor**: Open `/` with `O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` → $fd_0$.
2. **Iterative Descent**: For $i = 1 \dots d$:
   - Open $c_i$ relative to $fd_{i-1}$ via `openat(fd_{i-1}, c_i, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC, 0)` → $fd_i$.
   - If any $c_i$ is a symlink, the kernel atomically fails with `ELOOP` before resolving the symlink target.
   - Optionally retain the entire chain $[fd_0, fd_1, \dots, fd_d]$ (as in `ScratchDirectory`) so later `validate()` calls can re-stat each prefix via `statat(CWD, prefix_i, AT_SYMLINK_NOFOLLOW)` and assert `(st_dev, st_ino)` matches `fstat(fd_i)`.
3. **Inode & Filesystem Verification on Held Descriptor**:
   - `fstat(fd_d)`: Verify `FileType::Directory`, exact permission bits (e.g., `0o700`), owner `st_uid == geteuid()`, and same-device continuity `st_dev == parent_dev` (preventing bind-mount or cross-volume substitution).
   - `fstatfs(fd_d)`: Reject remote/userspace/virtual filesystem magics (`NFS`, `SMB`, `CIFS`, `FUSE`, `overlayfs`, `proc`, `sysfs`, `devpts`, `securityfs`, `debugfs`, `cgroup`/`cgroup2`), then issue `fsync(fd_d)` as an active durability probe.
4. **Leaf Operations**: All subsequent creates (`O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC`), stats (`statat(..., AT_SYMLINK_NOFOLLOW)`), renames (`renameat` / `renameat_with(..., RENAME_NOREPLACE)`), and deletions (`unlinkat`) operate strictly on the anchored directory descriptor $fd_d$, making directory-rename redirection impossible after open.

### Complexity
- **Anchor open**: $O(d)$ syscalls (`openat` per component) + $O(1)$ `fstat`/`fstatfs`/`fsync`. Space: $O(1)$ fd (or $O(d)$ fds when full-chain revalidation is retained in `ScratchDirectory`).
- **Child operation**: $O(1)$ syscall relative to $fd_d$.

---

## 2. Windows Ancestor-Guard Chain, CR-183a Memory Model & Protected DACLs (`fs::windows`)

### 2.1 `WindowsStableDirectory` Ancestor Handle Chain
Windows lacks POSIX `openat` for all win32 rename/stat operations. To eliminate ancestor-rename TOCTOU:
1. Parse `X:\c_1\c_2\...\c_d` via strict lexical grammar (`parse_windows_fixed_path_text`): rejects forward slashes, UNC/verbatim prefixes, trailing `.`/space, ADS `:`, wildcards, and reserved DOS device basenames.
2. Verify fixed local NTFS volume (`GetDriveType == DRIVE_FIXED`, `GetVolumeInformation == "NTFS"`).
3. Open every prefix `X:\`, `X:\c_1`, ..., `X:\c_1\...\c_d` with `FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT` and **zero `FILE_SHARE_DELETE`** (retaining `FILE_SHARE_READ | FILE_SHARE_WRITE` only where required).
4. Query `GetFileInformationByHandle` on each handle to verify non-reparse-point directory and record `WindowsFileIdentity { volume_serial, file_index }`, asserting uniform `volume_serial` across the entire chain.
5. Because every ancestor is held open without delete-share, Windows prevents any process from renaming or deleting any ancestor while `WindowsStableDirectory` is alive.
6. **`revalidate()`**: Re-opens or re-queries the chain and asserts every ancestor's `(volume_serial, file_index)` is bit-for-bit identical before and after sensitive operations (such as `MoveFileEx` or `GetDiskFreeSpaceEx`).

### 2.2 CR-183a Deterministic Execution Memory-Budget Model
For bounded-memory execution paths (`WindowsExecutionPathShape`), memory is computed purely from borrowed path geometry `(path_bytes, member_count, member_bytes)` **before** any heap allocation occurs, using checked arithmetic (`checked_add` / `checked_mul`, failing closed with `WindowsExecutionError::Capacity`):

- **Native UTF-16 / Win32 scratch**:
  $$\text{native\_bytes} = 6 \cdot \text{path\_bytes} + 1038$$
- **Ancestor chain heap bytes** (covering `member_count + 1` handles including drive root):
  $$\text{chain\_heap\_bytes} = (\text{member\_count} + 1) \cdot \big(\text{sizeof}(\text{WindowsFileIdentity}) + \text{sizeof}(\text{File})\big)$$
- **Owned `WindowsStableDirectory` footprint**:
  $$\text{directory\_owned\_bytes} = \text{sizeof}(\text{WindowsStableDirectory}) + \text{member\_count} \cdot \text{sizeof}(\text{String}) + \text{member\_bytes} + \text{chain\_heap\_bytes}$$
- **Revalidation rebound peak**:
  $$\text{rebound\_bytes} = \text{sizeof}(\text{DirectoryChain}) + \text{chain\_heap\_bytes} + \text{sizeof}(\text{PathBuf}) + \text{path\_bytes} + \text{native\_bytes} + \text{sizeof}(\text{WString}) + 8$$
- All temporary buffers (`Vec`, `String`, `PathBuf`) are allocated exclusively with `try_reserve_exact` — zero infallible growth paths.

### 2.3 Protected SDDL DACLs
Private files/directories enforce a **protected** DACL (`D:P`, stripping all inherited ACEs from parent folders) containing strictly a single allow ACE for the current process user SID (`FA` = `FILE_ALL_ACCESS` for mutable store roots, `FR` = `FILE_READ_SYNCHRONIZE` for read-only credentials). Both creation and admission inspect the live security descriptor via `windows-permissions` and reject any extra ACE or foreign owner SID.

---

## 3. Cross-Platform Atomic File Replacement & Crash Consistency (`atomic`)

### Crash-Consistency State Machine

```mermaid
stateDiagram-v2
    [*] --> TempCreated: "O_CREAT|O_EXCL|O_NOFOLLOW sibling .tmp"
    TempCreated --> TempSynced: "write_all(payload) + file.sync_all() + close"
    TempCreated --> CleanedOnError: "write or sync fails -> unlink .tmp"

    TempSynced --> ReplacedUnix: "Unix: renameat(tmp -> dst)"
    ReplacedUnix --> Durable: "fsync(parent_fd) succeeds"
    ReplacedUnix --> Indeterminate: "fsync(parent_fd) fails"

    TempSynced --> WinSwapBackup: "Windows (dst exists): rename(dst -> .bak)"
    TempSynced --> WinDirectMove: "Windows (dst absent): MoveFileEx(WRITE_THROUGH)"
    WinSwapBackup --> WinReplace: "rename(tmp -> dst)"
    WinSwapBackup --> CleanedOnError: "backup rename fails -> unlink .tmp"
    WinReplace --> WinCleanupBak: "unlink(.bak) + revalidate/sync parent"
    WinReplace --> WinRolledBack: "replace fails -> rename(.bak -> dst) + unlink .tmp"
    WinDirectMove --> Durable: "revalidate/sync parent succeeds"
    WinCleanupBak --> Durable: "complete"

    CleanedOnError --> [*]
    WinRolledBack --> [*]
    Durable --> [*]
    Indeterminate --> [*]
```

### Crash-Point Safety Analysis
- **Crash in `TempCreated` (before `sync_all`)**: Original `dst` is untouched. Sibling `.tmp` is left orphaned and safely reclaimed by `cleanup_stale_entries_nofollow`.
- **Crash in `TempSynced` (before rename)**: Original `dst` is untouched; `.tmp` contains full synced bytes but is invisible under `dst`.
- **Crash after Unix `renameat`, before `fsync(parent)`**: On journaling local filesystems (`ext4`/`xfs`/`btrfs`), post-recovery `dst` points atomically either to the old inode or the fully-synced new inode — **never** to a zero-length or half-written file.
- **Windows Fallback Rollback**: If `rename(tmp -> dst)` fails after `rename(dst -> .bak)`, the rollback immediately restores `rename(.bak -> dst)` before removing `.tmp`, preserving the prior durable state. (For write-once targets, `publish_bytes_no_replace` avoids the `.bak` path altogether via `MoveFileEx(..., MOVEFILE_WRITE_THROUGH)` without `REPLACE_EXISTING`.)

---

## 4. Deadlock-Free Multi-File Locking (`atomic::lock::FileLockSet`)

### Algorithm
Given an arbitrary iterator of lock file paths $P = [p_1, p_2, \dots, p_k]$:
1. Canonicalize each lock parent directory (creating it if permitted) and form normalized target paths $Q = [\hat{p}_1, \dots, \hat{p}_k]$.
2. Sort $Q$ strictly ascending by OS byte order (`sort_unstable`) and deduplicate (`dedup`) → strictly increasing sequence $\hat{q}_1 < \hat{q}_2 < \dots < \hat{q}_m$ ($m \le k$).
3. Acquire each `ExclusiveFileLock::acquire(\hat{q}_i, mode)` in order $i = 1 \dots m$.
4. If acquisition $j$ returns `Err`, drop the vector holding locks $1 \dots j-1$ (releasing them in reverse order) and return `Err`.

### Deadlock-Freedom Proof (Resource Ordering)
Define a strict total order $\prec$ on all lock files by canonical path bytes. Every process invoking `FileLockSet::acquire_exclusive` acquires locks strictly in ascending order of $\prec$: if a process holds lock $a$ and waits for lock $b$, then $a \prec b$. Suppose for contradiction a wait-for cycle $T_1 \to T_2 \to \dots \to T_r \to T_1$ existed where $T_i$ holds $L_i$ and waits for $L_{i+1}$. Then $L_1 \prec L_2 \prec \dots \prec L_r \prec L_1$, violating irreflexivity of a strict total order. Therefore, no circular wait can occur.

- **Complexity**: $O(k \log k)$ path sort + $O(m)$ `open`/`flock` syscalls; $O(m)$ memory.

---

## 5. Two-Phase Safe Stale-Temp & Staging Cleanup Algorithm

Absorbing `alfars-warehouse::cleanup_maintenance_attempts_nofollow` and `research_local::cleanup_stale_temps`:

1. **Anchor & Bound**: Open `root` via `UnixStableDirectory` / `WindowsStableDirectory`.
2. **Phase 1 — Complete Pre-Validation Roster (Zero Mutations)**:
   - Read directory entries capped at `config.max_entries + safe_known_slack` (failing closed with `LimitExceeded` if exceeded — immune to directory-flooding OOM).
   - Partition names into matched stale entries vs. non-matching entries (if `reject_foreign_entries`, any unknown non-stale name fails with `Integrity`).
   - Sort matched names deterministically for OS-independent behavior.
   - For every matched entry, call `statat(root_fd, name, AT_SYMLINK_NOFOLLOW)` (or Windows reparse-aware inspect):
     - For files: assert `RegularFile` with `st_nlink == 1` (never unlink a hard link!) and optional `st_size <= max_file_bytes` (or symlink itself only when `allow_remove_symlink_entry == true`).
     - For staging directories (`.partial-*`): open child directory by descriptor (`O_DIRECTORY | O_NOFOLLOW`), inspect its closed child roster (asserting all children are single-link regular files, zero subdirectories/symlinks).
   - If **any** entry fails validation, abort immediately — **zero entries unlinked**.
3. **Phase 2 — Revalidated Descriptor-Relative Deletion**:
   - For each staging directory, re-inspect its closed child list under the anchored descriptor (failing with `Integrity` if mutated mid-cleanup), unlink each child via `unlinkat(stage_fd, child, 0)`, then remove the empty staging directory via `unlinkat(root_fd, stage_name, AT_REMOVEDIR)`.
   - For each stale file, invoke `unlinkat(root_fd, name, 0)`.
4. **Durability Sync**: If at least one file or directory was removed, invoke `sync_directory(root_fd)`.

- **Complexity**: $O(E \log E)$ where $E \le \text{max\_entries}$ is the bounded entry count; $O(E)$ memory.

---

## 6. Bounded LZ4 Block & Streaming Decompression (`compress`)

### Threat Model: Decompression Bombs
A tiny valid LZ4 payload (e.g., 10 KiB of zero-run matches) can expand to multiple GiB of zeros, causing OOM crashes if decoded unboundedly.

### Block Decompression Algorithm (`decompress_block_exact` & `decompress_block_bounded`)
1. **Pre-Allocation Guard (`decompress_block_exact`)**:
   - Check `expected_len <= max_uncompressed_bytes`; else return `Err(DecompressionLimitExceeded { requested, limit })` before touching the allocator.
   - Check `i32::try_from(expected_len)` and `i32::try_from(compressed.len())` (LZ4 C-API uses signed 32-bit sizes); overflow fails closed with `Err(LimitExceeded)` before FFI.
2. **Exact Bounded Decode**:
   - Allocate output buffer fallibly via `try_reserve_exact(expected_len)`.
   - Call `lz4::block::decompress_to_buffer(compressed, Some(expected_i32), &mut out)`.
   - Verify returned byte count `== expected_len`; mismatch returns `Err(DecompressionFailed)`.
   - When only an upper ceiling is known (`decompress_block_bounded`), grow geometrically from an initial estimate strictly up to `max_uncompressed_bytes` and fail closed on overflow or corruption.
- **Complexity**: $O(N_{\text{out}})$ time, strictly $\le \min(\text{expected}, \text{max\_uncompressed\_bytes})$ peak memory.

### Streaming Decompression Algorithm (`Lz4StreamDecoder<R>` / `BoundedLz4StreamDecoder<R>`)
1. Wrap `R` inside `lz4::Decoder<R>` with a `u64` counter `emitted = 0` and fixed-size 64 KiB chunk buffer.
2. On every `Read::read(&mut self, buf)` call:
   - Compute `remaining = max_uncompressed_bytes.saturating_sub(self.emitted)`.
   - Read at most `min(buf.len(), remaining)` bytes (or probe 1 byte when `remaining == 0`).
   - If `emitted.checked_add(n) > Some(max_uncompressed_bytes)` or the 1-byte probe returns non-zero, latch `limit_exceeded_requested` and immediately fail without buffering further bytes.
   - Otherwise increment `emitted += n` and return `Ok(n)`.
3. For `read_all_bounded(self)` / `read_stream_bounded`: grow output vector incrementally using `try_reserve` strictly bounded by `max_uncompressed_bytes`, reading until EOF (`Ok(0)`), and **mandatorily invoke `self.finish()?`** to verify the LZ4 frame end-mark and stream checksum (preventing silent acceptance of truncated streams).
- **Complexity**: $O(N_{\text{in}} + N_{\text{out}})$ time; $O(1)$ streaming memory (64 KiB LZ4 ring buffer) or $O(\min(N_{\text{out}}, M_{\max}))$ for `read_all_bounded`.
