# `alfars-warehouse` Isolation, Locking, Atomic Publication, Mark-and-Sweep, Declarative Catalog & Pure-Python Oracle

> Layer: **L3 Business / Passive Research Artifact Registry Plane (`alfars-warehouse`, Depth-1 L3 Crate)** · Governing ADR: [ADR-018](../../../decisions/ADR-018-l3-research-artifact-registry-warehouse-decomposition.md) · Architecture: [alfars-warehouse.md](../../../architecture/modules/l3/alfars-warehouse.md) · Upstream L3 Audit: [hash-chain-wal-decision-replay-and-reconcile.md](../alfars-audit/hash-chain-wal-decision-replay-and-reconcile.md) · Upstream L1 Persistence: [secure-fs-and-atomic-durability.md](../../l1/alfars-persistence/secure-fs-and-atomic-durability.md) & [checkpoint-snapshot-and-cas-sweep.md](../../l1/alfars-persistence/checkpoint-snapshot-and-cas-sweep.md) · Upstream L2 Diagnostics: [multiple-testing-tearsheet-and-oracle.md](../../l2/alfars-diag/multiple-testing-tearsheet-and-oracle.md) · Upstream L0a Codec: [bounded-codec.md](../../l0/alfars-core/bounded-codec.md)

This document specifies the exact crash-consistent concurrency protocols, lock acquisition hierarchy, filesystem admission table, `WarehouseMode` isolation guarantees, canonical `ArtifactClosure` promotion algebra, two-phase L3 Mark + L1 Sweep blob retention mechanics, passive `DeclarativeFactorWarehouse` state machine, and independent stdlib-only pure-Python verification oracle for `crates/alfars-warehouse`:

1. **Section 1 (`fs_adapter` + `store`)**: Global non-blocking lock hierarchy eliminating all 10 audited baseline concurrency/TOCTOU/isolation/subprocess hazards, formal interleaving proof of the `validate_heads_directory_shape()` 16-core vs. 2-core CI race and its two-mode fix, atomic `publication-generation.meta` bootstrap eliminating the Linux 0-byte crash window, fail-closed `WarehouseAuthorityLease::Drop` memory ordering, unified atomic head writer & `renameat_noreplace` promotion, and the unified 19-magic L1 `fstatfs_fd` local-filesystem validation table replacing `Command::new("stat")`.
2. **Section 2 (`store` + `promotion`)**: Formal fail-closed `WarehouseMode::{ResearchRw, ProductionRo}` mutation matrix (covering core store, ordinary checkpoints, repaired `legacy::execution_storage` checkpoints + `O_RDONLY` verification, promotion, retention, and declarative catalog), canonical big-endian SHA-256 `ArtifactClosureId` & `PromotionReceipt` framing with formal proof of `materialized_cache_hint` exclusion, and idempotent `promote_closure` / fail-closed `admit_promoted_closure` over `AuditEngine::verify_artifact_promotion` + L1 `CheckpointStore::insert_if_absent_exact`.
3. **Section 3 (`retention`)**: Two-phase L3 Mark + L1 Sweep blob retention — fail-closed closure & pin validation before disk mutation, exact reachability set union, physical isolation of `<root>/staging/`, Phase-1 illegal-symlink zero-deletion abort, and exact `WarehouseBlobSweepOutcome` / `BlobSweepReport` + staging accounting.
4. **Section 4 (`declarative`, Stage 2)**: Passive `DeclarativeFactorWarehouse` state machine — canonical SHA-256 identity digests via L0a `Sha256Sink` (bit-exact with `sha2`), AST synonym alias deduplication and superseding invariants, `WarehouseMode` read-only/read-write guards, passive policy-revision BH/BY-FDR and statistical power recomputation delegating strictly to clean core L2 `alfars-diag`, and atomic JSON persistence via L1 `write_bytes_atomic`.
5. **Section 5 (Oracle)**: Independent stdlib-only pure-Python reference oracle (`py-alfars/tests/oracles/warehouse_registry_oracle.py`) and exact verification tolerance matrix.
6. **Section 6**: Time, space, and durability-sync complexity summary table.

> **Passive Registry Boundary**: Every algorithm below passively persists, indexes, locks, isolates, promotes, sweeps, or replays artifacts on caller demand. None schedules compute pipelines, executes L2 factor backtests, forks OS subprocesses, calls raw `rustix`/`winsafe` syscalls directly, or renders HTML/Markdown UI boards.

---

## 1. Crash-Consistent Concurrency, Lock Hierarchy & Atomic Publication (`fs_adapter` + `store`)

### 1.1 Global Lock Acquisition Hierarchy & Deadlock-Freedom Proof

All warehouse synchronization routes exclusively through `alfars_warehouse::fs_adapter` over clean core L1 `alfars-persistence` (zero `parking_lot`, zero raw `OpenOptions` lock opens lacking `O_NOFOLLOW`, zero platform divergence between `with_writer_lock` and `with_execution_writer_lock`).

```mermaid
flowchart TB
    L0["Tier 0 · Map Leaf Mutex: LOCAL_WRITER_MUTEXES outer StdMutex (held ns only for Weak lookup/prune; never held across syscalls)"]
    L1["Tier 1 · Maintenance Lock: locks/maintenance.lock (O_NOFOLLOW, LOCK_EX|LOCK_NB; begin_orphan_audit only)"]
    L2["Tier 2 · Per-Key Checkpoint Lease: checkpoints/ns_hash/key/lease (O_NOFOLLOW, LOCK_EX|LOCK_NB; caller-held)"]
    L3["Tier 3 · Per-Root In-Process Writer Mutex: Weak-pruned StdMutex keyed by canonical root or vol:file_idx (try_lock -> WriterBusy)"]
    L4["Tier 4 · Authority Gate: AtomicU8 coordinator_authority_state (Acquire) + locks/distributed-authority.lock (O_NOFOLLOW, LOCK_SH|LOCK_NB or LOCK_EX|LOCK_NB)"]
    L5["Tier 5 · OS Writer Lock: locks/writer.lock via L1 ExclusiveFileLock / UnixBoundLockFile / Windows open_lock (O_NOFOLLOW, nlink==1, LOCK_EX|LOCK_NB -> WriterBusy)"]
    L6["Critical Section · Strict Exclusive Head Check -> Reconcile Stale .tmp -> Atomic Temp + fsync + renameat / renameat_noreplace + parent dir-fsync"]

    L1 --> L3
    L2 -. "caller holds lease, then calls save_checkpoint" .-> L3
    L0 -. "lookup/prune before Tier 3, released immediately" .-> L3
    L3 --> L4 --> L5 --> L6
```

#### Exact Acquisition Protocol (`fs_adapter::with_writer_lock` — Shared by Core & `legacy::execution_storage`)

1. **Tier 3 — `Weak`-Pruned In-Process Writer Mutex (`LOCAL_WRITER_MUTEXES`)**:
   - Replaces the unbounded `HashMap<PathBuf, Arc<parking_lot::Mutex<()>>>` (`crates/alfars-warehouse/src/storage.rs:6305`) with:
     ```text
     OnceLock<std::sync::Mutex<HashMap<LockKey, Weak<std::sync::Mutex<()>>>>>
     ```
     where `LockKey` is `canonical_root: PathBuf` on Linux and `format!("{volume_serial}:{file_index}")` on Windows (`factor_warehouse_windows.rs:502–505`).
   - Lock the outer map `StdMutex` (failing closed with `PersistenceError::Internal` if poisoned), prune stale dead entries (`map.retain(|_, w| w.strong_count() > 0)` opportunistically when `map.len()` exceeds a small threshold or on miss), upgrade an existing `Weak` or insert `Arc::downgrade(&fresh_arc)`, and **immediately drop** the outer map guard before attempting any lock or syscall.
   - Call `mutex.try_lock()`: map `TryLockError::WouldBlock` $\to$ `Err(PersistenceError::WriterBusy)` and `TryLockError::Poisoned` $\to$ `Err(PersistenceError::Internal("writer mutex poisoned"))`.
   - **Symmetry Fix (Defect #6)**: Both `with_writer_lock` and `legacy::execution_storage`'s `with_execution_writer_lock` (Linux and Windows) execute this exact Tier-3 step, eliminating the baseline asymmetry at `storage.rs:15471–15523` and `factor_warehouse_windows.rs:795–839`.
2. **Tier 4 — Authority State & `locks/distributed-authority.lock`**:
   - Read `state = coordinator_authority_state.load(Ordering::Acquire)`:
     - `state == 1` (`Acquiring`): fail closed immediately with `Err(PersistenceError::AuthorityBusy)`.
     - `state == 2` (`Active`): this `FactorWarehouseStore` instance already owns exclusive authority; skip the shared OS flock.
     - `state == 0` (`Inactive`): open `locks/distributed-authority.lock` via L1 descriptor-anchored `O_NOFOLLOW | O_CLOEXEC` (verifying regular file `nlink == 1`; on Windows via `WindowsStableDirectory` + `FILE_FLAG_OPEN_REPARSE_POINT`) and acquire `UnixLockMode::SharedNonBlocking` (`LOCK_SH | LOCK_NB`; `WouldBlock` $\to$ `Err(PersistenceError::AuthorityBusy)`).
3. **Tier 5 — OS Exclusive Writer Lock (`locks/writer.lock`)**:
   - Open `locks/writer.lock` via L1 `ExclusiveFileLock::try_acquire` / `UnixBoundLockFile::acquire_exclusive_nonblocking` (Unix: `open_dir_nofollow` on `locks/` $\to$ `openat_fd(..., RDWR | CREATE | NOFOLLOW | CLOEXEC, 0o600)` $\to$ `flock_fd(ExclusiveNonBlocking)` $\to$ `verify_binding()` asserting `nlink == 1` and `(dev, ino)` continuity between directory, relative entry, and descriptor; Windows: `WindowsStableDirectory` + `FILE_FLAG_OPEN_REPARSE_POINT` + `try_lock()`).
   - Map `PersistenceError::Busy(_)` / `WouldBlock` $\to$ `Err(PersistenceError::WriterBusy)`.
4. **Tier 6 — Exclusive Critical Section & Atomic Publication**:
   - Run strict exclusive `validate_heads_directory_shape_exclusive()` (guaranteed race-free under Tier 3 + Tier 5), unlink any crash-residual `.publication-generation.tmp` / `.namespace-head.tmp` via L1 `remove_stale_file_at_fd` + `fsync_fd(&heads_fd)`, execute `operation()`, revalidate directory bindings on Windows, and release locks in strict reverse RAII order (`writer.lock` $\to$ `distributed-authority.lock` $\to$ `local_writer_mutex`).

#### Proposition (Deadlock Freedom)

No cycle can form in the wait-for graph across any combination of concurrent threads or processes calling `initialize`, `claim_namespace`, `put_artifact`, `prepare_batch`, `publish_batch`, `begin_orphan_audit`, `open_authority_lease`, `checkpoint_lease`, `save_checkpoint`, `execution_checkpoint_lease`, or `save_execution_checkpoint`.

*Proof*:
1. **Strict Acyclic Lock Order**: Every acquisition respects the strict partial order
   $$\texttt{maintenance.lock} \;\prec\; \texttt{checkpoint lease} \;\prec\; \texttt{local\_writer\_mutex[root]} \;\prec\; \texttt{distributed-authority.lock} \;\prec\; \texttt{writer.lock}$$
   while `LOCAL_WRITER_MUTEXES` outer map mutex, L1 `BlobStore::state`, and `DeclarativeFactorWarehouse::state_lock` are pure leaf locks that never invoke another lock while held.
2. **Zero Blocking Edges on Contended Locks**: Every lock at Tiers 1–5 uses strictly non-blocking acquisition (`try_lock` / `LOCK_NB`), immediately returning `Err(WriterBusy | AuthorityBusy)` upon contention rather than blocking. Thus the dynamic wait-for graph has out-degree $0$ on all non-leaf locks, making circular wait mathematically impossible. $\blacksquare$

#### Closure Matrix for All 10 Audited Concurrency, TOCTOU, Isolation & Subprocess Defects

| Defect # | Baseline Hazard (`5aaf633`) | Exact Algorithmic Resolution (Stage 1b) | Section |
|---|---|---|---|
| **#1** | `execution_checkpoint_lease`, `save_execution_checkpoint` (`factor_warehouse_checkpoint.rs:1422, 1529`) + non-Linux stubs (`:1727, 1737`) omit `ProductionRo` check | Unconditional `require_writable(...)` fail-closed guard on all Linux, Windows, and unsupported-OS stubs before opening directories or locks | §2.1 |
| **#2** | `execution_verify_initialized` (`storage.rs:15458–15466`) opens locks with `UnixOpenFlags::RDWR` + `sync_all()` | Open lock descriptors strictly `O_RDONLY \| O_NOFOLLOW \| O_CLOEXEC` (verify `is_file && nlink == 1`), omit `sync_all()` and write-side recovery fsyncs on `ProductionRo` | §1.5, §2.1 |
| **#3** | `validate_heads_directory_shape()` (`storage.rs:6544, 6762, 7950–7975`; Windows `:535–558, 770–793`) stats transient `.tmp` outside `with_writer_lock` $\implies$ `Io(ENOENT)` & spurious `WriterBusy` | Split into tolerant lock-free concurrent inspection (ignoring disappearing reserved `.tmp` without triggering `with_writer_lock`) + strict writer-lock-serialized inspection | §1.2 |
| **#4** | Linux `publication-generation.meta` bootstrap (`storage.rs:7729–7745`) uses direct `O_CREAT \| O_EXCL` + `write_all` (0-byte crash window) | Write `.publication-generation.tmp` + `sync_all` + `renameat_noreplace_fd` + `fsync_fd(&heads_fd)` | §1.3 |
| **#5** | `Drop for FactorWarehouseCoordinatorAuthority` (`storage.rs:5919–5927`) drops OS `flock` *before* clearing `coordinator_authority_state` | `WarehouseAuthorityLease::Drop` executes `state.store(0, Ordering::Release)` **strictly before** dropping the OS exclusive lock handle | §1.4 |
| **#6** | `with_execution_writer_lock` skips `LOCAL_WRITER_MUTEXES`; raw `OpenOptions` omits `O_NOFOLLOW`; unbounded static lock map | Unified `Weak`-pruned `StdMutex` map + L1 `O_NOFOLLOW` descriptor-anchored locks across both core and execution writers | §1.1 |
| **#7** | `validate_local_filesystem()` (`storage.rs:11250–11277`) forks `Command::new("stat")` subprocess | Delete subprocess completely; delegate to unified 19-magic L1 `alfars_persistence::fs::unix::validate_local_filesystem` via `fstatfs_fd` | §1.5 |
| **#8** | 3× duplicated head writers (`write_fixed_head_file`, `CheckpointDirectory::write_head`, `execution_linux_write_head`) + raw `fs::rename` overwrites in `promote_*immutable` | Single unified `fs_adapter` atomic head writer + L1 `renameat_noreplace_fd` (and Windows non-replacing move) with `AlreadyExists` content-verification fallback | §1.3 |
| **#9** | Unsynchronized `format` check-then-write (`storage.rs:6721–6729`) + leaked empty `staging/<attempt>` dirs on deduped puts (`storage.rs:6852–6860`) | Atomic `renameat_noreplace_fd` `format` bootstrap (`AlreadyExists` $\to$ verify equal); defer `create_dirs(attempt_dir)` past `final_path.exists()` and unlink empty `staging/<attempt>` unconditionally | §1.3 |
| **#10** | 3 `current_exe()` cross-process lock tests (`storage.rs:1594`; `factor_warehouse_windows.rs:1296, 1586`) filter stale `"persistence::factor_warehouse::..."` paths, matching `0` child tests | Update child test filter paths to live `alfars_warehouse` module paths and assert child stdout reports `>= 1 passed` (never `0 passed`) | §1.1 |

---

### 1.2 Proof of the `validate_heads_directory_shape()` 16-Core vs. 2-Core CI Race & Two-Mode Fix (Defect #3)

#### Why Pre-ADR-018 Fails Under High Core Concurrency

In the baseline crate, `validate_heads_directory_shape()` is invoked from **three** call sites on Linux (`storage.rs:6544` in `validate_readonly_root`, `storage.rs:6762` in `initialize`, and `storage.rs:7935` inside `with_writer_lock`) and symmetrically on Windows (`factor_warehouse_windows.rs:364, 436, 524`). Crucially, the first two call sites run **outside** `with_writer_lock`, while `put_artifact`, `prepare_batch`, and RW read operations (`ensure_ready()`) invoke `initialize()` concurrently with active `publish_batch` / `claim_namespace` writers.

```mermaid
sequenceDiagram
    participant WA as Writer A (holding writer.lock)
    participant FS as Filesystem (heads/)
    participant RB as Concurrent Caller B (initialize / validate_readonly_root)

    WA->>FS: openat(.namespace-head.tmp, CREAT|EXCL) + write_all + sync_all
    RB->>FS: for_each_dir_entry_fd(heads/) [getdents64]
    FS-->>RB: returns entry '.namespace-head.tmp'
    WA->>FS: renameat(.namespace-head.tmp -> hash.head)
    Note over FS: '.namespace-head.tmp' atomically unlinked from heads/
    RB->>FS: statat_nofollow_fd(heads/, '.namespace-head.tmp') [storage.rs:7956]
    FS-->>RB: Err(ENOENT) -> Failure Mode A (PersistenceError::Internal Io ENOENT)

    Note over WA,RB: Alternate interleaving (B stats BEFORE renameat completes)
    RB->>FS: head_entry_exists_nofollow('.namespace-head.tmp') [storage.rs:6767]
    FS-->>RB: Ok(true) -> needs_head_reconciliation = true
    RB->>FS: with_writer_lock(|| initialize_publication_generation()) [storage.rs:6769]
    FS-->>RB: writer.lock held by WA -> Failure Mode B (spurious WriterBusy)
```

- **Failure Mode A (`Io(ENOENT)` / Windows Sharing Violation)**: `for_each_dir_entry_fd` (`getdents64`) captures the transient `.namespace-head.tmp` (or `.publication-generation.tmp`) during the few microseconds between temp creation and `renameat`. By the time Caller B issues `statat_nofollow_fd(&heads_fd, name)` (`storage.rs:7956`), Writer A has renamed it to `<hash>.head`, yielding `ENOENT` mapped to a fatal `PersistenceError::Internal`. On Windows (`factor_warehouse_windows.rs:555`), calling `open_checkpoint_head(&entry.path())` on an in-flight `.tmp` file additionally triggers `ERROR_SHARING_VIOLATION` / `ERROR_ACCESS_DENIED` while Writer A holds the handle open.
- **Failure Mode B (Spurious `WriterBusy`)**: Even if `statat` executes before `renameat`, lines `storage.rs:6766–6769` inspect `head_entry_exists_nofollow(".publication-generation.tmp") || head_entry_exists_nofollow(".namespace-head.tmp")`, misclassify Writer A's live atomic publication as crash residue, set `needs_head_reconciliation = true`, and invoke `self.with_writer_lock(...)` — which immediately fails with spurious `PersistenceError::WriterBusy` on a concurrent `put_artifact`, `prepare_batch`, or read-path `ensure_ready()` that never needed the writer lock!
- **Why 16-Core vs. 2-Core CI Diverges**: The `openat → write_all → sync_all → renameat` critical window is $\sim 20\text{–}200\;\mu\text{s}$. On a 2-core CI VM with serial OS scheduling, two threads rarely overlap the exact `getdents64 → renameat → statat` microsecond race; on a 16-core workstation running parallel tests, threads execute genuinely simultaneously across hardware cores, exposing both Failure Mode A and Failure Mode B deterministically.

#### Exact Two-Mode Algorithm (`fs_adapter::validate_heads_directory_shape`)

Split head-directory shape verification into two explicit modes parameterized by lock ownership:

| Property | Mode 1: `HeadsValidationMode::Concurrent` (`validate_readonly_root`, lock-free `initialize`) | Mode 2: `HeadsValidationMode::ExclusiveLocked` (inside `with_writer_lock` & `with_execution_writer_lock`) |
|---|---|---|
| **Precondition** | No writer lock held; concurrent writers may be mid-publication | Caller holds Tier-3 `local_writer_mutex` + Tier-5 OS `writer.lock` |
| **Allowed filenames** | `"publication-generation.meta"`, `<64-char-hex>.head`, `".publication-generation.tmp"`, `".namespace-head.tmp"` (any other name $\implies$ `Err(Integrity)`) | Exact same closed filename grammar (any other name $\implies$ `Err(Integrity)`) |
| **Reserved `.tmp` handling (Linux)** | Call `statat_nofollow_fd`: `Err(NotFound)` $\implies$ `Ok(())` (writer completed rename); `Ok(s)` $\implies$ allow symlink or `is_file && nlink == 1`, reject foreign dir/hardlink | Call `statat_nofollow_fd`: `Err(NotFound)` is impossible (report error); `Ok(s)` $\implies$ assert symlink or `is_file && nlink == 1`, then unlink via `reconcile_head_temps()` + `fsync_fd(&heads_fd)` |
| **Reserved `.tmp` handling (Windows)** | Inspect via `fs::symlink_metadata` (reparse-point / directory check only; **never** open the `.tmp` handle via `open_checkpoint_head`); tolerate `NotFound` / `PermissionDenied` | Inspect + remove verified stale `.tmp` file under exclusive lock (`remove_stale_file`) |
| **Official files (`.meta` / `.head`)** | `statat_nofollow_fd` (Linux) / `open_checkpoint_head` (Windows): must be regular file, non-symlink, `nlink == 1` | Same strict invariant |
| **`initialize()` reconciliation trigger** | Trigger `self.with_writer_lock(|| self.initialize_publication_generation())` **strictly iff** `read_heads_file_nofollow("publication-generation.meta")?.is_none()` — **never** on transient `.tmp` sighting | Unconditionally runs `reconcile_head_temps()` inside every acquired writer lock, cleaning genuine crash residue safely under mutual exclusion |

---

### 1.3 Atomic `publication-generation.meta` Bootstrap, Unified Head Writer, `renameat_noreplace` & Staging Hygiene (Defects #4, #8, #9)

#### Atomic `publication-generation.meta` Bootstrap (Defect #4)

Pre-ADR-018 Linux bootstrap (`storage.rs:7729–7745`) created `heads/publication-generation.meta` directly with `openat(O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)` followed by `file.write_all(&bytes)` and `file.sync_all()`. Between `openat` and `write_all`/`sync_all`, the directory entry `heads/publication-generation.meta` is visibly linked on disk at length `0` (or partial bytes). A power loss or `SIGKILL` in that window leaves a 0-byte `publication-generation.meta` on disk; on restart, `read_publication_generation()` fails permanently with `Err(PersistenceError::Integrity("generation decode failed: EOF ..."))`, bricking the store.

**Crash-Consistent Algorithm (under exclusive `writer.lock`)**:
1. Verify `heads/` contains no `.head` files and content domains (`objects/artifacts`, `objects/index`, `batches`, `manifests`) are empty (else fail closed: nonempty warehouse missing generation).
2. Encode canonical generation `0` JSON (`WarehousePublicationGeneration::new(0)`):
   $$\texttt{\{"format\_version":1,"generation":0,"deterministic\_fingerprint":"}H_0\texttt{"\}}$$
   where $H_0 = \operatorname{SHA256}(\texttt{"alfars.warehouse-publication-generation\textbackslash 0"} \| \operatorname{u16\_be}(1) \| \operatorname{u64\_be}(0))$.
3. Reconcile any stale `.publication-generation.tmp` in `heads_fd` via L1 `remove_stale_file_at_fd`.
4. Create `.publication-generation.tmp` via `openat_fd(&heads_fd, ".publication-generation.tmp", WRONLY | CREATE | EXCL | NOFOLLOW | CLOEXEC, 0o600)`, call `write_all(&bytes)` + `file.sync_all()`, and drop `file`.
5. Publish atomically via L1 `renameat_noreplace_fd(&heads_fd, ".publication-generation.tmp", &heads_fd, "publication-generation.meta")` (on Windows: L1 `publish_bytes_no_replace` / `MoveFileExW` without `REPLACE_EXISTING`):
   - **`Ok(())`**: call `fsync_fd(&heads_fd)` to make the directory entry durable.
   - **`Err(AlreadyExists)`**: unlink `.publication-generation.tmp` via `unlinkat_fd`, `fsync_fd(&heads_fd)`, and validate the existing target via `read_publication_generation()`.

| Crash Point | Visible State of `heads/publication-generation.meta` | Recovery Behavior on Next Open |
|---|---|---|
| After step 4 `openat`, before `sync_all` | **Absent** (only `.publication-generation.tmp` exists) | Next `initialize` acquires `writer.lock`, unlinks stale `.tmp`, cleanly bootstraps generation `0` |
| After step 4 `sync_all`, before step 5 `renameat_noreplace` | **Absent** | Same: clean bootstrap of generation `0` |
| After step 5 `renameat_noreplace`, before `fsync_fd(&heads_fd)` | Either **Absent** or **Full synced canonical generation `0`** (atomic inode pointer on journaling FS) | Clean bootstrap if absent, or immediate valid generation `0` read if present; **zero 0-byte window** |
| After `fsync_fd(&heads_fd)` | **Full durable canonical generation `0`** | Immediate valid read |

#### Unified Single Atomic Head Writer & `renameat_noreplace` Immutable Promotion (Defect #8)

1. **Single Atomic Head Replacement Primitive (`fs_adapter::write_head_atomic`)**: Consolidates all three baseline duplicates (`FactorWarehouseStore::write_fixed_head_file` at `storage.rs:7831–7866`, `CheckpointDirectory::write_head` at `factor_warehouse_checkpoint.rs:589–621`, and `execution_linux_write_head` at `storage.rs:15163–15189`) onto one descriptor-anchored routine:
   - Validate `temporary_name in {".publication-generation.tmp", ".namespace-head.tmp", ".head.tmp"}` and single-component `target_name`.
   - Reconcile stale `temporary_name` via L1 `remove_stale_file_at_fd`.
   - `openat_fd(dir_fd, temporary_name, WRONLY | CREATE | EXCL | NOFOLLOW | CLOEXEC, 0o600)` $\to$ `write_all(bytes)` $\to$ `sync_all()` $\to$ close $\to$ `renameat_fd(dir_fd, temporary_name, dir_fd, target_name)` $\to$ `fsync_fd(dir_fd)` (Windows: L1 `write_verified_atomic_file_with_hook` + parent revalidation).
2. **Non-Clobbering Immutable Object Promotion (`fs_adapter::promote_immutable_noreplace`)**: Replaces raw overwrite `fs::rename` / `renameat_cstr` in `promote_immutable` (`storage.rs:10914–10937`), `promote_prevalidated_immutable` (`storage.rs:10944–10967`), and `execution_native_promote_immutable` (`storage.rs:15211–15266`):
   - Open `source_dir_fd` and `final_dir_fd` via `open_dir_nofollow`.
   - Issue L1 `renameat_noreplace_fd(&source_dir_fd, src_name, &final_dir_fd, dst_name)` (Windows: non-replacing `MoveFileExW(..., MOVEFILE_WRITE_THROUGH)`).
   - If `Ok(())`: verify promoted object size/digest (bounded metadata check for prevalidated batches, full SHA-256 for unvalidated promotion), sync `final_dir_fd`, and unlink the now-empty `staging/<attempt>` directory via `unlinkat(staging_fd, attempt, AT_REMOVEDIR)`.
   - If `Err(AlreadyExists)`: unlink staged file + empty `staging/<attempt>`, open existing `final_path` via `O_RDONLY | O_NOFOLLOW | O_CLOEXEC`, assert `fstat.is_file && fstat.nlink == 1`, and verify byte length (and SHA-256 for unvalidated promotion) matches `object` — returning `Ok(())` on identical content-addressed bytes or failing closed with `Err(PersistenceError::Collision)` on mismatch!

#### Synchronized `format` Marker & Empty `staging/<attempt>` Cleanup (Defect #9)

- **`format` marker (`"alfars-factor-warehouse-local-parquet-2"`)**: Instead of the unsynchronized check-then-write at `storage.rs:6721–6729`, write a unique per-attempt temp file in `canonical_root`, `sync_all()`, and publish via `renameat_noreplace_fd(..., "format")`; on `AlreadyExists`, unlink the temp file and read-verify via `O_RDONLY | O_NOFOLLOW` that existing bytes equal `LOCAL_STORE_FORMAT` verbatim; on `Ok(())`, `fsync_fd(&root_fd)`.
- **Deduplicated put staging leak**: In `put_artifact` (`storage.rs:6850–6860`) and `put_query_index_node` (`storage.rs:6904–6915`), test `final_path` existence **before** calling `create_dirs(&attempt_dir)`. When `final_path` already exists, validate in place without creating `staging/<attempt>` at all. When staging is required, remove `staging/<attempt>` on any error path and unconditionally remove the empty `staging/<attempt>` directory immediately after immutable promotion or deduplicated `AlreadyExists` resolution.

---

### 1.4 Fail-Closed `Drop` Ordering for `WarehouseAuthorityLease` (Defect #5)

To exit `alfars_persistence::legacy::research_transfer` crate-wide (ADR-018 D2), `FactorWarehouseStore` exposes a cluster-agnostic `open_authority_lease(...) -> Result<WarehouseAuthorityLease, PersistenceError>`, while `FactorWarehouseCoordinatorAuthority` relocates to its sole consumer (`crates/alfars-distributed/src/research.rs`).

#### State Machine of `coordinator_authority_state: AtomicU8`

| State Value | Meaning | Behavior of In-Process `with_writer_lock` | Behavior of `open_authority_lease` |
|---|---|---|---|
| `0` (`Inactive`) | No in-process authority held | Must acquire OS `LOCK_SH \| LOCK_NB` on `locks/distributed-authority.lock` | `compare_exchange(0, 1, AcqRel, Acquire)` succeeds and enters acquisition |
| `1` (`Acquiring`) | Lease acquisition in progress | Fails closed immediately with `Err(PersistenceError::AuthorityBusy)` | CAS fails $\implies$ `Err(PersistenceError::AuthorityBusy)` |
| `2` (`Active`) | This `FactorWarehouseStore` owns exclusive authority | Skips OS `LOCK_SH` (process already owns `LOCK_EX`) and proceeds directly to `writer.lock` | CAS fails $\implies$ `Err(PersistenceError::AuthorityBusy)` |

#### Split-Brain Proof of Baseline `Drop` Bug (`storage.rs:5919–5927`)

In the pre-ADR-018 implementation:
```rust
// DEFECTIVE baseline ordering (storage.rs:5919-5927):
drop(self.lock_file.take());                                // (A) OS LOCK_EX released FIRST
self.store.inner.coordinator_authority_state.store(0, Release); // (B) AtomicU8 cleared SECOND
```

Consider three concurrent actors: Thread $T_1$ in Process $P_1$ (dropping authority), Process $P_2$ (waiting/polling to take over coordinator authority), and Thread $T_2$ in Process $P_1$ (entering `with_writer_lock`):
1. $T_1$ executes `(A)`: OS releases `LOCK_EX` on `locks/distributed-authority.lock`.
2. $P_2$ acquires `LOCK_EX` on `locks/distributed-authority.lock` and begins publishing batches as sole cluster authority.
3. Before $T_1$ executes `(B)`, $T_2$ executes `coordinator_authority_state.load(Ordering::Acquire)` and observes **`2` (`Active`)**.
4. $T_2$ skips `flock(LOCK_SH)` and mutates the warehouse concurrently with $P_2$ — **split-brain violation of single-authority exclusivity**.

#### Fail-Closed `WarehouseAuthorityLease::Drop` Invariant

```rust
// REMEDIATED fail-closed ordering in WarehouseAuthorityLease::Drop:
// (1) Revoke in-process authority FIRST so no subsequent local writer can bypass LOCK_SH:
self.store
    .inner
    .coordinator_authority_state
    .store(0, Ordering::Release);
// (2) Release the OS exclusive lock handle STRICTLY AFTER (1):
drop(self.lock_file.take());
```

**Happens-Before Proof (Rust / C++11 Memory Model)**:
- Step `(1)` (`state.store(0, Ordering::Release)`) is **sequenced-before** step `(2)` (`close(lock_fd)` releasing OS `LOCK_EX`).
- Process $P_2$ can acquire OS `LOCK_EX` strictly **after** kernel release in `(2)`.
- Any local Thread $T_2$ entering `with_writer_lock` after `(1)` synchronizes via `state.load(Ordering::Acquire)` and observes `0`, forcing it to execute `flock(LOCK_SH | LOCK_NB)` on `locks/distributed-authority.lock`. While `(2)` has not yet run, $T_2$ collides with $T_1$'s own `LOCK_EX` (`Err(AuthorityBusy)`); once $P_2$ acquires `LOCK_EX`, $T_2$ collides with $P_2$'s `LOCK_EX` (`Err(AuthorityBusy)`).
- *(Optional Drain Strengthening)*: Because `with_writer_lock` reads `coordinator_authority_state` *after* acquiring Tier-3 `local_writer_mutex[root]`, briefly acquiring and dropping `local_writer_mutex[root]` between `(1)` and `(2)` (or gating `Drop` on draining any active local writer) additionally guarantees that even a local writer that observed `state == 2` *prior* to `(1)` has completed its `writer.lock` critical section before `(2)` hands OS `LOCK_EX` to $P_2$.

---

### 1.5 Unified L1 `validate_local_filesystem` Superset Magic Table (Defect #7)

Pre-ADR-018 `validate_local_filesystem()` (`storage.rs:11250–11277`) spawns `std::process::Command::new("stat").args(["-f", "-c", "%T"]).arg(root)` in production code — incurring process fork/exec latency, exposing PATH/locale portability hazards, violating L1/L3 OS encapsulation, and duplicating both L1 `alfars_persistence::fs::unix::validate_local_filesystem` (`crates/alfars-persistence/src/fs/unix.rs:539–570`) and the raw `fstatfs_fd` check already in `execution_verify_initialized` (`storage.rs:15426–15443`).

Under ADR-018 Stage 1b, `Command::new("stat")` is deleted permanently. L1 `alfars_persistence::fs::unix` exposes a single authoritative `fstatfs_fd`-based local-filesystem validator enforcing the exact **19-constant superset** of Linux kernel `statfs.f_type` magics (merging L1's 12 constants with `alfars-warehouse`'s 10 constants, 3 overlapping + 7 additional cluster/network filesystems):

| # | Linux `f_type` Hex Constant | Kernel Filesystem | Category | Source Origin |
|---|---|---|---|---|
| 1 | `0x0000_6969` | `NFS_SUPER_MAGIC` (NFS) | Network FS | Both L1 (`unix.rs:547`) & Warehouse (`storage.rs:15433`) |
| 2 | `0x0000_517b` | `SMB_SUPER_MAGIC` (SMB) | Network FS | Both L1 (`unix.rs:548`) & Warehouse (`storage.rs:15436`) |
| 3 | `0xff53_4d42` | `CIFS_SUPER_MAGIC` (CIFS) | Network FS | Both L1 (`unix.rs:549`) & Warehouse (`storage.rs:15430`) |
| 4 | `0xfe53_4d42` | `SMB2_SUPER_MAGIC` (SMB2/SMB3) | Network FS | Warehouse (`storage.rs:15437`) |
| 5 | `0x6e66_7364` | `NFSD_MAGIC` (`nfsd`) | Network FS | Warehouse (`storage.rs:15434`) |
| 6 | `0x00c3_6400` | `CEPH_SUPER_MAGIC` (CephFS) | Distributed Cluster FS | Warehouse (`storage.rs:15429`) |
| 7 | `0x4750_4653` | `GPFS_MAGIC` (IBM GPFS / Spectrum Scale) | Distributed Cluster FS | Warehouse (`storage.rs:15431`) |
| 8 | `0x0bd0_0bd0` | `LUSTRE_SUPER_MAGIC` (Lustre) | Distributed Cluster FS | Warehouse (`storage.rs:15432`) |
| 9 | `0xaad7_aaea` | `PANFS_SUPER_MAGIC` (PanFS) | Distributed Cluster FS | Warehouse (`storage.rs:15435`) |
| 10 | `0xbeef_dead` | `SNFS_MAGIC` (StorNext / SNFS) | Distributed Cluster FS | Warehouse (`storage.rs:15438`) |
| 11 | `0x6573_5546` | `FUSE_SUPER_MAGIC` (FUSE; covers `sshfs`, `glusterfs`) | Userspace / Remote FS | L1 (`unix.rs:550`) |
| 12 | `0x794c_7630` | `OVERLAYFS_SUPER_MAGIC` (overlayfs) | Union / Overlay FS | L1 (`unix.rs:551`) |
| 13 | `0x0000_9fa0` | `PROC_SUPER_MAGIC` (`proc`) | Kernel Pseudo FS | L1 (`unix.rs:552`) |
| 14 | `0x6265_6572` | `SYSFS_MAGIC` (`sysfs`) | Kernel Pseudo FS | L1 (`unix.rs:553`) |
| 15 | `0x0000_1cd1` | `DEVPTS_SUPER_MAGIC` (`devpts`) | Kernel Pseudo FS | L1 (`unix.rs:554`) |
| 16 | `0x7363_6673` | `SECURITYFS_MAGIC` (`securityfs`) | Kernel Pseudo FS | L1 (`unix.rs:555`) |
| 17 | `0x6462_6720` | `DEBUGFS_MAGIC` (`debugfs`) | Kernel Pseudo FS | L1 (`unix.rs:556`) |
| 18 | `0x0027_e0eb` | `CGROUP_SUPER_MAGIC` (`cgroup`) | Kernel Pseudo FS | L1 (`unix.rs:557`) |
| 19 | `0x6367_7270` | `CGROUP2_SUPER_MAGIC` (`cgroup2`) | Kernel Pseudo FS | L1 (`unix.rs:558`) |

**Read-Only vs. Read-Write Probe Discipline (Defects #2 & #7)**:
- Open the target directory with `O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` and execute `fstatfs_fd(&dir_fd)` — zero subprocess forks, $O(1)$ kernel syscall, immune to path-swap TOCTOU.
- Reject any `fs_type` in the 19-magic table with `Err(PersistenceError::UnsupportedFilesystem(...))`.
- On **write-capable paths (`ResearchRw` `initialize`)**, follow `fstatfs_fd` with an active durability probe `fsync_fd(&dir_fd)` (verifying the local filesystem supports directory fsync).
- On **read-only verification paths (`ProductionRo` `validate_readonly_root` and `execution_verify_initialized`)**, perform `fstatfs_fd` strictly read-only without `O_RDWR` lock opens or write-side `sync_all()` calls, ensuring full compatibility with read-only bind mounts (`mount -o ro`).

---

## 2. Physical `WarehouseMode` Isolation & Signed `ArtifactClosure` Promotion (`store` + `promotion`)

### 2.1 Formal Fail-Closed `WarehouseMode` Mutation Matrix

Every `FactorWarehouseStore` handle carries an immutable `mode: WarehouseMode` (`ResearchRw` or `ProductionRo`) set at construction (`open` / `open_research_rw` / `open_production_ro` / `open_with_mode`). Every mutating entrypoint checks `self.require_writable(op)?` as its **very first statement** — before validating disk paths, acquiring any lock, or invoking any syscall. On `ProductionRo`, rejected mutations guarantee **zero bytes and zero inodes** modified on disk (verified via full directory-tree snapshot comparison in `crates/alfars-warehouse/tests/promotion_and_isolation.rs:140–349`).

| Plane / Module | Entrypoint | `ResearchRw` | `ProductionRo` | Lock / Descriptor Discipline on `ProductionRo` |
|---|---|---|---|---|
| **Core `store` (Mutating)** | `initialize`, `claim_namespace`, `put_artifact`, `prepare_batch`, `publish_batch`, `path_copy_family_index`, `begin_orphan_audit`, `open_authority_lease` | Allowed (acquires locks / writes atomically) | **Fail-closed `Err(PersistenceError::ReadOnlyViolation)`** | Zero syscalls, zero dirs created, zero locks touched |
| **Core `store` (Read-Only)** | `committed_view`, `committed_batch`, `rows`, `committed_entity_rows_exact`, `open_artifact`, `open_owner_bound_artifact` | Allowed (`initialize()` then read) | Allowed (`validate_readonly_root()` then read) | Strictly `O_RDONLY \| O_NOFOLLOW \| O_CLOEXEC`; zero `O_CREAT`, zero `O_RDWR`, zero `fsync` |
| **Core `checkpoint` (Mutating)** | `checkpoint_lease`, `save_checkpoint` | Allowed | **Fail-closed `Err(PersistenceError::ReadOnlyViolation)`** | Zero syscalls, zero locks touched |
| **Core `checkpoint` (Read-Only)** | `checkpoint`, `open_checkpoint_artifact`, `reopen_checkpoint_artifact` | Allowed (runs crash-recovery directory `fsync`) | Allowed (**skips** write-side recovery `fsync_fd`) | Strictly `O_RDONLY \| O_NOFOLLOW \| O_CLOEXEC` |
| **`legacy::execution_storage` (Mutating)** | `put_execution_artifact`, **`execution_checkpoint_lease`** *(Defect #1 fixed, incl. non-Linux stub)*, **`save_execution_checkpoint`** *(Defect #1 fixed, incl. non-Linux stub)* | Allowed | **Fail-closed `Err(PersistenceError::ReadOnlyViolation)`** | Zero syscalls, zero locks touched (fixes baseline bypass at `factor_warehouse_checkpoint.rs:1422, 1529, 1727, 1737`) |
| **`legacy::execution_storage` (Read-Only)** | `plan_execution_artifact`, `execution_checkpoint`, `open_execution_checkpoint_artifact` | Allowed | Allowed (**Defect #2 fixed**: `execution_verify_initialized` uses `O_RDONLY` on locks, omits `sync_all()` & recovery `fsync`) | Strictly `O_RDONLY \| O_NOFOLLOW \| O_CLOEXEC` (zero `O_RDWR` on `locks/*.lock`) |
| **Core `promotion`** | `promote_closure(source, ...)` | Allowed (`source.mode() == ResearchRw`) | **Fail-closed `Err(ClosureError::ReadOnlyViolation)`** | Checked before `verify_integrity` or `audit` calls |
| **Core `promotion`** | `admit_promoted_closure(target, ...)` | **Fail-closed `Err(ClosureError::ModeMismatch)`** | Allowed (`target.mode() == ProductionRo`) | **Zero writes** to `target` (target root need not even exist on disk) |
| **Core `retention`** | `BlobRetentionPolicy::sweep_for_warehouse(wh, store)` | Allowed | **Fail-closed `Err(PersistenceError::ReadOnlyViolation)`** | Checked before L3 Mark or L1 Sweep |
| **Core `declarative` (Stage 2)** | `reserve`, `revise_policy*`, internal record mutations | Allowed (`!is_read_only()`) | **Fail-closed `ReadOnlyViolation` / read-only error** | Checked before `state_lock` or `write_bytes_atomic` |
| **Core `declarative` (Stage 2, RO)** | `open_readonly`, `get`, `history`, `aliases`, `list`, `list_filtered`, `summary`, `corr_matrix*`, `reload` | Allowed | Allowed (fails closed if `factor_warehouse_v1.json` absent; never creates files) | Read-only file open + `FileStamp` metadata check only |

---

### 2.2 Canonical `ArtifactClosure` & `PromotionReceipt` SHA-256 Content Addressing

Shared across layers in L0b `crates/alfars-contracts/src/governance/artifact_closure.rs`, both `ArtifactClosureId` and `PromotionReceipt::receipt_digest` use an unambiguous, injective, big-endian length-prefixed binary framing over SHA-256 (`CanonicalHasher`, lines `159–220`):

| Primitive | Exact Byte Encoding | Injectivity Guarantee |
|---|---|---|
| `domain(tag)` | Raw ASCII bytes of `tag` ending in `0x00` | Unprefixed leading tag prevents cross-struct collisions |
| `u8(v)` | `[v]` (`1` byte) | Option tag discriminant |
| `u16(v)` | `v.to_be_bytes()` (`2` bytes, big-endian) | `format_version` |
| `u64(v)` | `v.to_be_bytes()` (`8` bytes, big-endian) | Lengths, byte counts, timestamps, audit IDs |
| `string(s)` | `u64(s.len()) \|\| s.as_bytes()` | Exact UTF-8 **byte** length prevents adjacent-field boundary ambiguity |
| `opt_string(opt)` | `0x00` (`None`) or `0x01 \|\| string(s)` (`Some(s)`) | Distinguishes `None` from `Some("")` |
| `opt_u64(opt)` | `0x00` (`None`) or `0x01 \|\| u64(v)` (`Some(v)`) | Distinguishes `None` from `Some(0)` |

#### Exact Canonical Framing — `ArtifactClosureId::derive` (`artifact_closure.rs:263–305`)

**Domain Tag**: `b"alfars.artifact-closure.v1\0"` (`27` bytes)

| # | Field | Primitive Encoder | Validation Invariant (Fail-Closed `ClosureError`) |
|---|---|---|---|
| 1 | `format_version` | `u16(format_version)` | Must equal `ARTIFACT_CLOSURE_FORMAT_VERSION == 1` (`InvalidField`) |
| 2 | `kind` | `string(kind.as_str())` | Closed 7-variant enum: `"factor"`, `"model"`, `"alpha"`, `"book"`, `"run"`, `"trial_ledger"`, `"release_package"` |
| 3 | `source_namespace` | `string(source_namespace)` | Non-empty, `trim() == self`, zero NUL bytes (`InvalidField`) |
| 4 | `source_artifact_id` | `string(source_artifact_id)` | Non-empty, `trim() == self`, zero NUL bytes (`InvalidField`) |
| 5 | `source_batch_id` | `opt_string(source_batch_id.map(as_str))` | `None` or valid 64-char lowercase hex `WarehouseBatchId` |
| 6 | `dependency_ids` | `u64(len) \|\| string(dep_0) \|\| ... \|\| string(dep_{k-1})` | **Strictly sorted ascending & unique**: $\forall i,\; \text{deps}[i] < \text{deps}[i+1]$ (`InvalidDependencyOrder`) |
| 7 | `recipe_canonical_json` | `string(recipe_canonical_json)` | Non-empty canonical UTF-8 AND valid JSON syntax (`InvalidField`) |
| 8 | `preprocessing_params_json` | `string(preprocessing_params_json)` | Non-empty canonical UTF-8 AND valid JSON syntax (`InvalidField`) |
| 9 | `payload_sha256` | `string(payload_sha256)` | Valid 64-char lowercase hex; `verify_integrity` asserts `== sha256_hex(payload)` (`IntegrityMismatch`) |
| 10 | `payload_bytes` | `u64(payload_bytes)` | `verify_integrity` asserts `== payload.len() as u64` (`IntegrityMismatch`) |
| 11 | `code_git_hash` | `string(code_git_hash)` | Non-empty, `trim() == self`, zero NUL bytes (`InvalidField`) |
| 12 | `created_at_micros` | `u64(created_at_micros)` | Unsigned 64-bit epoch microseconds |
| — | `materialized_cache_hint` | **EXPLICITLY EXCLUDED** | Non-authoritative cache path/hint (never enters `CanonicalHasher`) |

**Proposition (Cache-Hint Invariance & Deterministic Key Ordering)**:
1. *Cache-Hint Exclusion*: Let $C$ be any sealed `ArtifactClosure`, and let $C[h]$ denote $C$ with `materialized_cache_hint` replaced by an arbitrary $h \in \texttt{Option<String>}$. Because `ArtifactClosureIdInputs` (`artifact_closure.rs:234–247`) contains strictly fields 1–12 and structurally omits `materialized_cache_hint`, $\operatorname{derive}(C[h_1]) = \operatorname{derive}(C[h_2]) = C.\texttt{id}$ and `C[h].verify_integrity() == Ok(())` for all $h_1, h_2$. Thus materialized Parquet tables remain pure reconstructible caches and never fork canonical closure identity ([ADR-006](../../../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md)).
2. *Deterministic Dependency Ordering*: Because `validate_sorted_unique_deps` rejects any duplicate or out-of-order pair (`deps[i] >= deps[i+1]`), any finite set of upstream dependency closures has a **unique** canonical sequence representation, making `ArtifactClosureId` a deterministic Merkle-DAG node digest.
3. *Single-Field Tamper Detection*: Because every field 1–12 is length-prefixed or fixed-width in a fixed order and `verify_integrity()` additionally checks `payload.len() == payload_bytes` and `sha256(payload) == payload_sha256`, mutating any single bit of any authoritative field or payload byte changes `derived != self.id` or `actual_sha256 != self.payload_sha256` with probability $1 - 2^{-256}$, failing closed with `ClosureError::IntegrityMismatch`. $\blacksquare$

#### Exact Canonical Framing — `PromotionReceipt::compute_digest` (`artifact_closure.rs:482–503`)

**Domain Tag**: `b"alfars.promotion-receipt.v1\0"` (`28` bytes)

| # | Field | Primitive Encoder |
|---|---|---|
| 1 | `closure_id` | `string(binding.closure_id.as_str())` |
| 2 | `kind` | `string(binding.kind.as_str())` |
| 3 | `payload_sha256` | `string(&binding.payload_sha256)` |
| 4 | `source_namespace` | `string(&binding.source_namespace)` |
| 5 | `target_namespace` | `string(&binding.target_namespace)` |
| 6 | `actor` | `string(actor)` |
| 7 | `approval` | `opt_u64(binding.approval.as_ref().map(\|a\| a.0))` |
| 8 | `audit_event_id` | `u64(audit_event_id)` |
| 9 | `audit_signature_id` | `u64(audit_signature_id)` |
| 10 | `audit_timestamp` | `u64(audit_timestamp)` |
| 11 | `persistence_key` | `string(persistence_key)` |

---

### 2.3 Idempotent `promote_closure` & Fail-Closed `admit_promoted_closure` Protocol (`promotion`)

Promoted closures bridge physically isolated `ResearchRw` and `ProductionRo` deployments exclusively through L3 Depth-0 `alfars-audit` (`AuditEngine`) and L1 `alfars-persistence` (`CheckpointStore`) under canonical key:
$$\texttt{persistence\_key}(c) = \texttt{"artifact-closure/v1/"} \,\|\, c.\texttt{id.as\_str}()$$

```mermaid
sequenceDiagram
    participant RW as ResearchRw Store
    participant PRO as alfars-warehouse::promotion
    participant AUD as L3 Depth-0 AuditEngine
    participant L1 as L1 CheckpointStore
    participant RO as ProductionRo Store

    Note over RW,L1: Phase A · promote_closure (Idempotent, Fail-Closed)
    PRO->>RW: Assert source.mode() == ResearchRw
    PRO->>PRO: closure.verify_integrity() + validate_actor + binding.validate()
    PRO->>L1: load('artifact-closure/v1/{closure_id}')
    alt Existing bundle found (Replay Check)
        PRO->>PRO: Decode PromotedClosureBundle and verify closure & receipt
        PRO->>PRO: Assert exact equality (closure, binding, actor, persistence_key) else PersistenceConflict
        PRO->>AUD: verify_artifact_promotion(&existing.receipt, &existing.closure) [O(1)]
        PRO->>L1: insert_if_absent_exact(key, existing_bytes) -> ExistingSame
        PRO-->>RW: Ok(existing.receipt)
    else PersistenceError::NotFound (Fresh Promotion)
        PRO->>AUD: record_artifact_promotion(actor, &binding) [UnsignedEvent -> UnsignedPromotion]
        AUD-->>PRO: SignedAuditEvent(event_id, signature, at)
        PRO->>PRO: PromotionReceipt::derive(...) + encode PromotedClosureBundle
        PRO->>L1: insert_if_absent_exact(key, bundle_bytes) [Conflict -> PersistenceConflict]
        PRO-->>RW: Ok(receipt)
    end

    Note over AUD,RO: Phase B · admit_promoted_closure (Zero Writes to ProductionRo)
    PRO->>RO: Assert target.mode() == ProductionRo (zero disk I/O on target)
    PRO->>PRO: Assert receipt.persistence_key == 'artifact-closure/v1/' + receipt.closure_id
    PRO->>L1: load_bounded(key, max_bytes) [atomic cap + try_reserve_exact]
    PRO->>PRO: Decode bundle and verify bundle.closure, bundle.receipt, receipt, and exact receipt equality
    PRO->>AUD: verify_artifact_promotion(receipt, &bundle.closure) [O(1) 9-field audit check]
    PRO-->>RO: Ok(bundle.closure)
```

#### Key Correctness Properties (`crates/alfars-warehouse/src/promotion.rs:59–192`)

1. **Idempotent Exact Replay without Duplicate Audit Events**: When `promote_closure` is retried with identical `(closure, target_namespace, actor, approval)` after a partial caller timeout, `persistence.load` finds the persisted `PromotedClosureBundle`, validates closure integrity, receipt digest, 4-way field equality (`closure`, `binding`, `actor`, `persistence_key`), and L3 `audit.verify_artifact_promotion`, and returns the existing `PromotionReceipt` **without appending a duplicate audit event**.
2. **Fail-Closed Conflict Prevention**: Re-promoting the same `closure.id` to a different `target_namespace`, with a different `actor` or `approval`, or over corrupted/foreign bytes already stored at `artifact-closure/v1/<closure_id>` fails closed with `ClosureError::PersistenceConflict` — backed atomically by L1 `CheckpointStore::insert_if_absent_exact` (`crates/alfars-persistence/src/checkpoint.rs:432–481`).
3. **Forged-Bundle & Missing-Audit Immunity**: Even if an attacker writes a mathematically self-consistent forged `(closure, receipt)` directly into L1 `CheckpointStore`, `admit_promoted_closure` delegates to L3 Depth-0 `AuditEngine::verify_artifact_promotion(receipt, &bundle.closure)` (`O(1)` indexed lookup checking all 9 binding fields: `kind == ArtifactPromotion`, `signature`, `at`, `actor`, `closure_id`, `artifact_kind`, `payload_sha256`, `source_namespace`, `target_namespace`, and `approval`), failing closed with `ClosureError::AuditBindingMismatch`.
4. **Unsigned Signer Rejection**: When `AuditEngine` runs with `SignerHandle::disabled()`, `record_artifact_promotion` returns `AuditError::UnsignedEvent`, which `promote_closure` maps to `ClosureError::UnsignedPromotion` before touching `CheckpointStore`.
5. **Bounded Memory Admission**: `admit_promoted_closure` calls L1 `CheckpointStore::load_bounded(&checkpoint, max_bytes)` (`checkpoint.rs:379–425`), which validates `stored.len() <= min(max_bytes, store_max_record_bytes)` and performs `try_reserve_exact` while holding the single observation lock — preventing untrusted oversized bundles from triggering OOM.

---

## 3. Two-Phase L3 Mark + L1 Sweep Blob Retention (`retention`)

`alfars-warehouse::retention` implements strict **Policy vs. Mechanism** separation ([ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md) Stage 3b): L3 owns *which* SHA-256 digests are live (**Mark**), while L1 `alfars_persistence::blob::BlobStore::sweep_unreferenced` owns *how* unreferenced files are physically unlinked (**Sweep**) without embedding any business/governance concepts in L1.

```mermaid
flowchart LR
    subgraph L3["L3 Policy / Mark (alfars-warehouse::retention · Zero Disk Mutations)"]
        MODE["1. WarehouseMode Check (sweep_for_warehouse: require ResearchRw else ReadOnlyViolation)"]
        VAL["2. Fail-Closed Validation: verify_integrity() on every ArtifactClosure + pin labels + 64-hex digests"]
        UNION["3. Compute Exact Union Set R (HashSet of 64-char SHA-256 digests)"]
        MODE --> VAL --> UNION
    end

    subgraph L1["L1 Mechanism / Sweep (alfars-persistence::blob::BlobStore · BlobQuotaState Mutex)"]
        P1["4. Phase 1 Roster Scan on blobs/sha256/ ONLY (never touches staging/): reject foreign names, symlinks, dirs, nlink!=1 -> 0 deletions on abort"]
        P2["5. Phase 2 Descriptor Unlink (unlink_at) + Quota Accounting + dir.sync_all() if deleted > 0"]
        P1 --> P2
    end

    UNION -- "reachable: HashSet of SHA-256 hex" --> P1
```

### 3.1 L3 Mark Phase — Reachability Set Calculation (`BlobRetentionPolicy::compute_reachable_digests`)

Under ADR-018 Stage 1a, the dead `with_promotion_receipt` builder shell (`crates/alfars-warehouse/src/retention.rs:86`) is pruned; live policy roots consist of three caller-backed sources:
1. **Verified promoted production closures** $\mathcal{C}_{\text{prod}}$ (`with_production_closure`);
2. **Named research baseline pins** $\mathcal{P}_{\text{res}}$ (`with_research_pin(ResearchBlobPin { label, sha256 })`);
3. **Explicit 64-char lowercase SHA-256 digests** $\mathcal{D}_{\text{explicit}}$ (`with_explicit_digest`).

#### Exact Reachability Union Equation

$$\mathcal{R} \;=\; \left(\bigcup_{c \in \mathcal{C}_{\text{prod}}} \big\{\, c.\texttt{payload\_sha256},\; c.\texttt{id.as\_str}() \,\big\}\right) \;\cup\; \left(\bigcup_{p \in \mathcal{P}_{\text{res}}} \big\{\, p.\texttt{sha256} \,\big\}\right) \;\cup\; \mathcal{D}_{\text{explicit}}$$

*(Note: Every verified `ArtifactClosure` retains **both** its payload blob digest `c.payload_sha256` and its closure identity digest `c.id`, so content-addressed stores holding either payload blobs or serialized closure envelopes preserve both. Because `R` is a mathematical set [`HashSet<String>`], overlapping digests across closures, research pins, and explicit digests are deduplicated cleanly.)*

#### Fail-Closed Pre-Sweep Validation Order (Zero Disk Mutations on Error)

1. **`sweep_for_warehouse(&warehouse, &store)` Mode Gate**: Assert `warehouse.mode() == WarehouseMode::ResearchRw` **first**; `ProductionRo` immediately returns `Err(PersistenceError::ReadOnlyViolation)` without invoking Mark or Sweep (`retention.rs:171–175`).
2. **Closure Cryptographic Integrity Check**: For every $c \in \mathcal{C}_{\text{prod}}$, run `c.verify_integrity()`. Any single-bit payload tamper, metadata mismatch, or unsorted dependency list returns `Err(PersistenceError::Integrity)` **before L1 `sweep_unreferenced` is called** — guaranteeing **0 deletions** (`tests/blob_retention_sweep.rs:219–249`).
3. **Research Pin & Explicit Digest Validation**: For every $p \in \mathcal{P}_{\text{res}}$, verify `!p.label.is_empty() && p.label.trim() == p.label && !p.label.contains('\0')` (else `InvalidConfig`) and `is_valid_sha256_hex(&p.sha256)` (else `Integrity`); for every $d \in \mathcal{D}_{\text{explicit}}$, verify `is_valid_sha256_hex(d)` (else `Integrity`).

### 3.2 L1 Two-Phase Sweep Mechanism (`BlobStore::sweep_unreferenced`)

Inside `crates/alfars-persistence/src/blob.rs:637–770`:

1. **In-Process Serialization**: Acquire `BlobStore::state: Mutex<BlobQuotaState>`, blocking concurrent `StagedBlob::publish()` calls so a newly published blob cannot race with deletion or corrupt quota counters.
2. **Physical Isolation of `<root>/staging/`**: Open **only** `<root>/blobs/sha256/` via `UnixStableDirectory::open` (Unix) or `WindowsStableDirectory::open` (Windows). `<root>/staging/` is **never scanned, stat'd, or unlinked** — guaranteeing that all active in-flight `StagedBlob` files (`.blob.<pid>.<seq>.<nonce>.tmp`) survive sweep untouched and publish normally afterward (`tests/blob_retention_sweep.rs:118–215`).
3. **Phase 1 — Full Pre-Validation Roster (Zero Mutations)**:
   - Enumerate all entries $E$ in `<root>/blobs/sha256/` (sorted on Windows).
   - For every entry name $e \in E$:
     - Reject any name failing `is_valid_sha256_hex(e)` (`Err(PersistenceError::Integrity)`).
     - Stat without following symlinks (`dir.stat_nofollow(e)` on Unix; `fs::symlink_metadata` on Windows) and assert `!is_symlink && is_file && nlink == 1` (Unix) / `!is_symlink && is_file` (Windows).
     - **Illegal Symlink / Foreign Entry Abort Invariant**: If *any* single entry in `<root>/blobs/sha256/` is a symlink, subdirectory, hard link (`nlink > 1`), or foreign filename — even if its name is a syntactically valid 64-char SHA-256 hex string — Phase 1 aborts immediately with `Err(PersistenceError::Integrity)` before Phase 2 starts, performing **0 unlinks** across both reachable and orphan blobs (`tests/blob_retention_sweep.rs:253–315`).
     - Classify: if $e \in \mathcal{R}$ increment `kept += 1`; else push `(e, meta.size)` onto `to_delete`.
4. **Phase 2 — Descriptor-Relative Unlink, Quota Update & Durability Sync**:
   - For each `(name, size)` in `to_delete`: unlink via `dir.unlink_at(&name, false)` (Unix) or `fs::remove_file(&path)` (Windows), decrement `quota.blob_count` and `quota.total_bytes` via `saturating_sub`, increment `deleted += 1`, and accumulate `reclaimed_bytes = reclaimed_bytes.saturating_add(size)`.
   - On Windows, call `dir_guard.revalidate()` before completing.
   - If `deleted > 0`, call `dir.sync_all()` so deletions are crash-durable before releasing `BlobQuotaState`.

### 3.3 Exact `WarehouseBlobSweepOutcome` & Staging Accounting

| Field / Metric | Exact Rust Type & Path | Semantics & Invariant |
|---|---|---|
| `reachable_count` | `WarehouseBlobSweepOutcome::reachable_count: usize` (`retention.rs:53`) | Exact cardinality $|\mathcal{R}|$ of the distinct reachable SHA-256 digest set computed by L3 Mark. Note $|\mathcal{R}| \ge \texttt{kept}$ because closures retain both `payload_sha256` and `id` even when only payload blobs reside on disk. |
| `scanned` | `BlobSweepReport::scanned: usize` (`blob.rs:124`) | Total validated entries inspected inside `<root>/blobs/sha256/`. Satisfies **`scanned == kept + deleted`** identically on every successful sweep. |
| `kept` *(retained)* | `BlobSweepReport::kept: usize` (`blob.rs:125`) | Count of on-disk CAS blobs retained in `<root>/blobs/sha256/` (`|E ∩ R|`). Exposed as `retained` / `kept` in Python/oracle accounting views. |
| `deleted` | `BlobSweepReport::deleted: usize` (`blob.rs:126`) | Count of unreachable orphan blobs physically unlinked from `<root>/blobs/sha256/` (`|E \ R|`). Strictly `0` on any Phase-1 or L3 Mark error. |
| `reclaimed_bytes` | `BlobSweepReport::reclaimed_bytes: u64` (`blob.rs:127`) | Exact byte sum $\sum_{(e, s) \in E \setminus \mathcal{R}} s$ of physically unlinked blobs; equals `pre_total_bytes - post_total_bytes` in `BlobStore::stats()`. |
| `skipped_staging` *(in-flight invariant)* | Implicitly preserved by L1 `BlobStore` (`<root>/staging/` untouched); reported explicitly on Python `alfars.sweep_warehouse_blobs` / oracle telemetry | Count of in-flight temp files present in `<root>/staging/` that were physically isolated from sweep: `staging_count_before == staging_count_after == skipped_staging`. |

---

## 4. Passive `DeclarativeFactorWarehouse` State Machine & Digests (`declarative`, Stage 2)

Vertically absorbed in ADR-018 Stage 2 from `crates/alfars-lab/src/{declarative_warehouse.rs:1–2208, declarative_warehouse_diag.rs}` (`~2,500+` prod LOC) into clean core `alfars-warehouse::declarative`, `DeclarativeFactorWarehouse` is a strictly **passive** JSON factor-catalog registry: it persists definitions, aliases, lifecycle transitions, graveyard rejections, and persisted correlation snapshots without market-data access, leaving batch runners (`run_declarative_test_batch`), `LabWindowGuard`, and HTML/Markdown renderers in `alfars-lab`.

### 4.1 Read-Only vs. Read-Write Guards, Path Sanitization & Cached `FileStamp` Reload

1. **`WarehouseMode` Isolation**:
   - Constructed writable (`new(config)` $\implies$ `WarehouseMode::ResearchRw`) or read-only (`open_readonly(store_dir, asset_class)` $\implies$ `WarehouseMode::ProductionRo`).
   - `open_readonly` fails closed if `store_dir` or `<store_dir>/<sanitized_asset>/factor_warehouse_v1.json` does not exist — never creating directories or empty state files.
   - Every mutating method (`reserve`, `revise_policy*`, internal batch commit helpers) invokes `ensure_writable()` (returning a `ReadOnlyViolation` error when `mode.is_read_only()`) **before** locking `state_lock` or touching disk.
2. **Asset-Class Path Sanitization (`sanitize_asset_class`)**:
   - Trims whitespace, rejects empty strings, `"."`, and `".."`, maps every character outside `[A-Za-z0-9_-]` to `'_'`, and rejects all-underscore results — preventing directory traversal out of `store_dir`.
3. **Stamped In-Process Cache (`FileStamp` + `state_lock: std::sync::Mutex<Option<CachedWarehouseState>>`)**:
   - Tracks `FileStamp { mtime_nanos, file_len, #[cfg(unix)] ino }` (`declarative_warehouse.rs:821–852`).
   - `load_state_cached` compares live `fs::metadata` stamp against the cached stamp: on exact match, clones in-memory `WarehouseStateFile` without reparsing JSON; on change, parses and validates `schema_version in {1, 2}` (`WAREHOUSE_SCHEMA_VERSION = 2`) and refreshes the cache.

### 4.2 Canonical Identity Digests via L0a `Sha256Sink` (Exact Equivalence with `sha2`)

Under ADR-018 Stage 2, `sha2::Sha256::digest(input.as_bytes())` (`declarative_warehouse.rs:102–109`) is replaced by L0a `alfars_core::codec::canonical_json::Sha256Sink` + `Sha256Hex::from_bytes` (`crates/alfars-core/src/codec/canonical_json.rs:123–178`), keeping `crates/alfars-warehouse/Cargo.toml` 100% free of direct `sha2`. By Merkle–Damgård streaming associativity (proven identically in [alfars-audit §1.2](../alfars-audit/hash-chain-wal-decision-replay-and-reconcile.md#12-bit-for-bit-identity-proof-l0a-sha256sink-vs-direct-sha2sha256)), streaming `input.as_bytes()` through `Sha256Sink` and encoding with `Sha256Hex::from_bytes` yields **0 bitwise difference** vs. legacy `format!("{byte:02x}")` across every persisted catalog file.

#### Complete Table of 7 Canonical SHA-256 Identity Formulas

| # | Identity Field | Exact UTF-8 Preimage Formula | Canonicalization & Format Notes |
|---|---|---|---|
| 1 | `canonical_ast_hash` | `alfars_expr::parse_checked_program(expr, &OperatorRegistry::platform())?.normalized().key().0` $= \operatorname{SHA256}(\texttt{canonical\_ast\_str})$ | Rejects label-only lookahead ops (`fwd_ret`, etc.) prior to parse; mathematically invariant to whitespace and algebraic synonyms normalized by `alfars-expr` |
| 2 | `family_id` | `family:v1\|{asset_class}\|{family_alias.trim()}` | Pipe-delimited ASCII domain prefix `family:v1\|` |
| 3 | `policy_id` | `policy:v1\|{family_id}\|{fdr_method}\|{fdr_alpha:.8}\|{minimum_effect:.8}\|{desired_power:.8}\|{min_monotonicity:.8}\|{min_coverage:.8}\|{min_finite_ratio:.8}\|{require_truncation_audit}` | `fdr_method in {"bh", "by"}`; exact **8-decimal fixed-point** (`{:.8}`) for all 6 `f64` thresholds; Rust lowercase bool (`"true"` / `"false"`) |
| 4 | `definition_id` | `def:v1\|{ast_hash}\|{direction}\|{role.as_str()}` | `direction in {"long", "reverse"}`; `role.as_str() in {"alpha", "context"}` |
| 5 | `release_id` | `rel:v1\|{definition_id}\|{universe}\|{asset_class}\|{revision}` | `universe` defaults to `"default"` when `None`/blank; `revision = 1` initially or `u32::try_from(history[sup].len().saturating_add(1)).unwrap_or(2)` on `supersedes` |
| 6 | `candidate_id` | `cand:v1\|{release_id}\|{name.trim()}\|{tags.join(",")}` | `tags` trimmed, empty entries dropped, sorted ascending (`Vec::sort`), deduplicated (`Vec::dedup`), joined by `","` |
| 7 | `batch_id` / `event_id` | Reserve batch: `reserve-batch\|{release_id}\|{event_seq}`; Policy-rev batch: `policy-rev\|{family_id}\|{new_policy_id}\|{at_micros}`; Decision event: `event\|{release_id}\|{event_seq}\|{decision}` | Monotonic 1-based `event_seq` (`next_event_seq` initialized to `1`) |

### 4.3 Alias Deduplication, Superseding & Anti-Snooping Window Invariants

```mermaid
flowchart TD
    IN["reserve(DeclarativeCandidateInput)"] --> CAN["Canonicalize via alfars-expr: reject label-ops, derive ast_hash, normalize universe & sorted-unique tags"]
    CAN --> SUP{"supersedes is Some(sup)?"}
    SUP -- "Yes" --> CHK{"sup in state.current?"}
    CHK -- "No" --> ERR["Fail closed: release_id not found"]
    CHK -- "Yes" --> REV["revision = history[sup].len() + 1; derive new release_id"]
    SUP -- "No" --> LK{"def_universe_to_release contains 'def_id|universe'?"}
    LK -- "Yes (AST Synonym Hit)" --> AL["Reuse existing release_id & factor_id; backfill None pillar/hypothesis; append DeclarativeAliasRecord iff candidate_id & name not yet present; update alias_count; existing_definition_alias = true"]
    LK -- "No (New Definition)" --> NEW["Allocate factor_id & event_seq; lifecycle=Candidate, freshness=Due, decision='reserve'; insert current + history + aliases + def_universe_to_release; existing_definition_alias = false"]
    REV --> NEW
    AL --> SAVE["L1 write_bytes_atomic (0o600, sync_parent=true)"]
    NEW --> SAVE
```

- **Alias Deduplication Invariant**: Two distinct expressions normalizing to the same `(canonical_ast_hash, direction, role, universe)` collapse to the **same** `definition_id`, `release_id`, and `factor_id` (zero duplicate factor IDs or inflated `next_event_seq`), recording each distinct `(candidate_id, name)` pair in `aliases[release_id]` and keeping `current[release_id].alias_count == aliases[release_id].len()`.
- **Anti-Snooping Tested-Window Overlap**: `tested_windows: BTreeSet<String>` persists `"{definition_id}|{start_iso}|{end_iso}"`. Because ISO-8601 `YYYY-MM-DD` strings sort identically lexicographically and chronologically, `has_overlapping_tested_window` classifies `DeclarativeOosVerdict::Reused` iff there exists an entry for the same `definition_id` satisfying `start_iso <= prev_e && prev_s <= end_iso`.

### 4.4 Passive Policy Revision: Cumulative $M_{\text{cum}}$, FDR, DSR & Statistical Power (Strictly via L2 `alfars-diag`)

`revise_policy_with_external_trials` re-scores every `FactorRole::Alpha` release in `resolved_family_id` using persisted `alpha_attempts` and merged `external_ledger_trials` with **zero market-data access**:

1. **Monotonic Cumulative Trial Count $M_{\text{cum}}$ (Never Shrinks)**:
   - Merge every `(ext_key, p)` from `extra_external_trials` into `state.external_ledger_trials` (clamping finite $p \in [0, 1]$ and mapping non-finite $p \mapsto 1.0$).
   - Each persisted warehouse attempt $a$ in `family_id` defines two keys:
     $$k_{\text{hyp}}(a) = \texttt{"}\{a.\text{start}\}\texttt{|}\{a.\text{end}\}\texttt{|}\{a.\text{universe}\}\texttt{|}\{a.\text{ast\_hash}\}\texttt{"}, \qquad k_{\text{led}}(a) = \texttt{"}\{a.\text{start}\}\texttt{|}\{a.\text{end}\}\texttt{|}\{a.\text{ast\_hash}\}\texttt{"}$$
   - Distinct `(eval_window, universe, ast_hash)` warehouse hypotheses are **never** collapsed; external `TrialLedger` entries whose $k_{\text{led}}$ is already covered by a warehouse attempt are counted once; uncovered external trials enter the family under key `"ext|" + ext_key`.
   - Thus $M_{\text{cum}} = |\{k_{\text{hyp}}(a)\}| + |\{k \in \text{external\_ledger\_trials} : k \notin \{k_{\text{led}}(a)\}\}|$ is strictly **monotonically non-decreasing** across sessions and policy revisions.
2. **BH / BY FDR Recomputation (Delegated to L2 `alfars-diag`)**:
   - Assemble the deduplicated hypotheses in a deterministic `BTreeMap<String, f64>` (`p_by_key`, sorted ascending by key) and unzip `(keys, pvals)`.
   - Delegate strictly to clean core L2 `alfars_diag::by_fdr_nan_safe(&pvals)` (when `fdr_method == "by"`, harmonic multiplier $c(m) = \sum_{k=1}^{m} 1/k$) or `alfars_diag::bh_fdr_nan_safe(&pvals)` (when `fdr_method == "bh"`, $c(m) = 1.0$):
     $$q_{(k)} = \operatorname{clamp}_{[0, 1]}\!\left(\min_{j \ge k} \frac{p_{(j)} \cdot m \cdot c(m)}{j}\right)$$
   - Look up each release's latest attempt `q_val = q_by_hyp.get(&att.hypothesis_key()).unwrap_or(1.0)`.
3. **Statistical Power & DSR Delegation (Strictly to L2 `alfars-diag`)**:
   - When `(att.mean_ic, att.std_rank_ic, att.scored_days)` are all present, finite, `std_ic > 0.0`, and `scored_days >= 2`, compute $\text{SE} = \sigma_{\text{IC}} / \sqrt{T_{\text{days}}}$ and delegate strictly to clean core L2 `alfars_diag::statistical_power(mean_ic, se, fdr_alpha)` (`crates/alfars-diag/src/multiple_testing.rs:619–634`):
     $$\text{power} = \Phi\!\left(\frac{|\mu_{\text{IC}}|}{\text{SE}} - \Phi^{-1}\!\left(1 - \frac{\alpha_{\text{FDR}}}{2}\right)\right)$$
     returning `Adequate` iff `power.is_finite() && power >= desired_power`, `Inadequate` iff `power.is_finite() && power < desired_power`, else `NotEvaluated`.
   - Any Deflated Sharpe Ratio (DSR) calculation in diagnostic/policy views delegates identically to clean core L2 `alfars_diag::deflated_sharpe_from_moments` / `deflated_sharpe_ratio` (powered by L0 `alfars-finmath` normal CDF/quantile with `< 1e-14` error; zero `statrs` anywhere in the workspace).
4. **Fail-Closed Alpha Rejection Predicates (`evaluate_alpha_rejections`, 9 Checks)**:
   A factor passes (`passed = rejections.is_empty()`) iff **all** nine gates pass (any `None` or non-finite metric fails closed):
   1. `!evaluation_failed` (else `"evaluation_failed"`)
   2. `adjusted_q.is_finite() && adjusted_q <= policy.fdr_alpha` (else `"multiple_testing_not_selected"`)
   3. `oos_verdict == DeclarativeOosVerdict::Fresh` (else `"holdout_not_fresh"`)
   4. `mean_ic.is_some_and(|ic| ic.is_finite() && ic >= policy.minimum_effect)` (else `"minimum_effect_not_met"`)
   5. `power_status != DeclarativePowerStatus::Inadequate` (else `"power_not_adequate"`)
   6. `monotonicity.is_some_and(|m| m.is_finite() && m >= policy.min_monotonicity)` (else `"monotonicity_not_met"`)
   7. `coverage.is_some_and(|c| c.is_finite() && c >= policy.min_coverage)` (else `"coverage_too_low"`)
   8. `finite_ratio.is_some_and(|f| f.is_finite() && f >= policy.min_finite_ratio)` (else `"finite_ratio_too_low"`)
   9. `!policy.require_truncation_audit || truncation_max_diff.is_some_and(|d| d.is_finite() && d == 0.0)` (else `"truncation_audit_failed"`)
   *(For `FactorRole::Context`, `evaluate_context_rejections` enforces predicates 1, 7, 8, and 9 only.)*
5. **Deterministic 6-Transition Lifecycle State Machine (`transition_lifecycle`)**:

| Previous `(lifecycle, freshness)` | `passed` | Next `lifecycle` | Next `freshness` | `decision` | `disposition` |
|---|---|---|---|---|---|
| `(Registered, Due)` | `true` | `Registered` | `Valid` | `"revalidate"` | `Revalidated` |
| `(Registered, Due)` | `false` | `Registered` | `Due` | `"confirm_due"` | `RemainsDue` |
| `(Registered, Valid \| Invalid)` | `true` | `Registered` | `Valid` | `"confirm_valid"` | `KeptValid` |
| `(Registered, Valid \| Invalid)` | `false` | `Registered` | `Due` | `"mark_due"` | `MarkedDue` |
| Any non-`Registered` (`Candidate`, `Rejected`, ...) | `true` | `Registered` | `Valid` | `"register"` | `Registered` |
| Any non-`Registered` (`Candidate`, `Rejected`, ...) | `false` | `Rejected` | `Invalid` | `"reject"` | `Rejected` |

Prior history entries for `release_id` have `is_current` flipped to `false`, the updated record (`is_current = true`) is inserted into `state.current` and appended to `state.history[release_id]`, and graveyard-rejected candidates remain permanently persisted (never dropped).

### 4.5 Atomic JSON Persistence via L1 `write_bytes_atomic`

`save_state_atomic` stamps `state.schema_version = 2` and `state.last_updated_micros = now_micros()`, serializes `WarehouseStateFile` via `serde_json::to_vec_pretty` (mapping non-finite floats cleanly to JSON `null` via `serde_opt_f64` / `serde_f64_or_nan` and preserving deterministic `BTreeMap`/`BTreeSet` key ordering), and persists atomically through L1:
```text
alfars_persistence::atomic::write_bytes_atomic(
    &path,
    &encoded,
    &AtomicWriteOptions { create_parents: true, unix_mode: Some(0o600), sync_parent: true },
)
```
ensuring sibling `.tmp` creation (`O_CREAT | O_EXCL | O_NOFOLLOW`), `sync_all()`, atomic rename, and parent directory `fsync` before refreshing the in-memory `FileStamp` cache.

---

## 5. Independent Stdlib-Only Pure-Python Reference Oracle (`py-alfars/tests/oracles/warehouse_registry_oracle.py`)

Under ADR-018 Stage 3, `py-alfars/tests/oracles/warehouse_registry_oracle.py` and CI-gated `py-alfars/tests/test_warehouse_core.py` provide independent offline cross-verification for `alfars-warehouse` and the new 3-place synced Python core entrypoints (`alfars.verify_artifact_closure`, `alfars.promote_warehouse_closure`, `alfars.sweep_warehouse_blobs`; see [verification-and-oracles.md](../../../architecture/verification-and-oracles.md)).

### 5.1 Hard Independence & Stdlib-Only Discipline

- **Permitted imports strictly (Python standard library ONLY)**: `hashlib`, `json`, `math`, `os`, `pathlib`, `struct`, `dataclasses`, `typing`.
- **Strictly forbidden**: `alfars`, `numpy`, `scipy`, `pandas`, `polars`, `pyarrow`, and every other third-party or optional package — hermetically enforced in CI under the `sys.meta_path` optional-dependency blocker.
- **Zero shared implementation**: Every big-endian binary framer, SHA-256 chain hash, promotion/admission state check, two-phase directory mark-and-sweep simulator, BH/BY-FDR step-up loop, and normal CDF/inverse-CDF statistical power calculation is authored independently from the first-principles equations in Sections 2–4.

### 5.2 Four Independent Oracle Families

```mermaid
flowchart LR
    O1["(1) oracle_artifact_closure_digest & oracle_verify_artifact_closure (BE struct + hashlib SHA-256 + cache_hint invariance + 12-field tamper)"] --> GATE["test_warehouse_core.py & test_human_oracles.py (Offline CI Gate)"]
    O2["(2) oracle_promote_and_admit_closure (ResearchRw/ProductionRo modes + PromotionReceipt digest + Audit binding + CheckpointStore exact replay)"] --> GATE
    O3["(3) oracle_mark_and_sweep_blobs (L3 Mark union + L1 Phase-1 lstat/symlink abort + Phase-2 unlink & staging invariance)"] --> GATE
    O4["(4) oracle_declarative_digests_and_policy_revision (7 SHA-256 IDs + alias dedup + M_cum + BH/BY-FDR + math.erfc power + 6-state transitions)"] --> GATE
```

#### (1) `oracle_artifact_closure_digest` & `oracle_verify_artifact_closure`
- Implements §2.2 directly using `struct.pack(">H", ...)`, `struct.pack(">Q", ...)`, `b"\x00"`/`b"\x01"` option tags, and `hashlib.sha256(b"alfars.artifact-closure.v1\x00" + ...)`.
- Validates `format_version == 1`, closed 7-variant `kind`, canonical non-empty UTF-8 strings (`s != "" and s.strip() == s and "\x00" not in s`), strictly sorted unique `dependency_ids`, valid JSON for `recipe_canonical_json` and `preprocessing_params_json`, `payload_bytes == len(payload)`, and `payload_sha256 == hashlib.sha256(payload).hexdigest()`.
- **Explicit invariance & tamper suite**:
  - Asserts `materialized_cache_hint` mutation (`None` $\leftrightarrow$ `"cache/a.parquet"` $\leftrightarrow$ `"cache/b.parquet"`) leaves `id` bit-identical (`0` bitwise diff) and verification `Ok`.
  - Mutates each of the 12 authoritative fields + 1 payload bit one by one and asserts deterministic `IntegrityMismatch` / `InvalidField` / `InvalidDependencyOrder` rejection.

#### (2) `oracle_promote_and_admit_closure`
- Independently encodes `PromotionReceipt.receipt_digest` over `b"alfars.promotion-receipt.v1\x00"` (11 framed fields via `struct.pack` + `hashlib.sha256`) and canonical key `f"artifact-closure/v1/{closure_id}"`.
- Models `ResearchRw` / `ProductionRo` mode guards (`ReadOnlyViolation` when promoting from `ProductionRo`; `ModeMismatch` when admitting into `ResearchRw`), unsigned-audit refusal (`UnsignedPromotion`), idempotent exact replay returning identical receipt without emitting a second audit event, conflicting target-namespace / foreign-bytes refusal (`PersistenceConflict`), bounded bundle load (`len(bundle_bytes) <= max_bytes`), forged-receipt tamper check (`IntegrityMismatch`), and 9-field audit event binding check (`AuditBindingMismatch`).

#### (3) `oracle_mark_and_sweep_blobs`
- Independently implements §3:
  - Enforces `warehouse_mode == "research_rw"` before touching disk (rejects `"production_ro"` with `ReadOnlyViolation` and `0` deletions).
  - Runs `oracle_verify_artifact_closure` on every closure in `production_closures`, validates `ResearchBlobPin` labels and 64-hex digests, and builds exact union set `reachable = {c.payload_sha256, c.id} | {p.sha256} | explicit_digests`.
  - Scans **only** `<blobs_root>/blobs/sha256/` using `os.lstat` (no symlink following): Phase 1 validates every entry (`is_valid_sha256_hex`, `stat.S_ISREG(st.st_mode)`, not symlink, `st.st_nlink == 1` on POSIX), aborting with `0` deletions on any violation; Phase 2 computes exact `kept_digests`, `deleted_digests`, `scanned`, `kept` (`retained`), `deleted`, `reclaimed_bytes`, and verifies `skipped_staging` count in `<blobs_root>/staging/` is strictly unchanged.

#### (4) `oracle_declarative_digests_and_policy_revision`
- Independently computes all 7 UTF-8 SHA-256 digests (`family_id`, `policy_id` with exact Python `f"{val:.8f}"` formatting and lowercase `"true"`/`"false"`, `definition_id`, `release_id`, `candidate_id`, batch/event IDs) via `hashlib.sha256`.
- Verifies alias deduplication under `f"{def_id}|{universe}"`, `ProductionRo` / `read_only` write refusal, monotonic $M_{\text{cum}}$ over warehouse attempts + deduplicated external `TrialLedger` entries, BH/BY step-up FDR q-values (`c(m) = sum(1.0 / k for k in range(1, m + 1))` for BY, backward running min, clamp `[0.0, 1.0]`), two-sided normal statistical power computed purely from stdlib `math.erfc` ($\Phi(z) = \frac{1}{2}\operatorname{erfc}(-z / \sqrt{2})$ with rational-seed + Halley/Newton inversion of $\Phi^{-1}(p)$ to `< 1e-15` accuracy), the 9 fail-closed alpha rejection predicates, and the 6-row lifecycle transition table.

### 5.3 Exact Verification Matrix & Acceptance Tolerances

| # | Oracle Family | Target Rust / Python Entrypoints | Required Verification Scenarios | Acceptance Tolerances |
|---|---|---|---|---|
| **1** | **`oracle_artifact_closure_digest` & `oracle_verify_artifact_closure`** | `ArtifactClosure::{seal, verify_integrity}`, `alfars.verify_artifact_closure` | All 7 `ArtifactKind` variants; `source_batch_id` `None`/`Some`; `materialized_cache_hint` invariance across distinct paths; unsorted/duplicate `dependency_ids`; single-field tamper across all 12 fields + 1-bit payload flip; invalid JSON recipe/preproc | **`0` bitwise diff** on 64-char hex `id` and `payload_sha256`; **exact** fail-closed error-class parity |
| **2** | **`oracle_promote_and_admit_closure`** | `promote_closure`, `admit_promoted_closure`, `alfars.promote_warehouse_closure` | `ResearchRw -> ProductionRo` happy path (0 bytes written to `ProductionRo` root); idempotent exact replay (single audit event); cross-mode `ReadOnlyViolation` & `ModeMismatch`; disabled signer `UnsignedPromotion`; conflicting target namespace / pre-seeded foreign bytes `PersistenceConflict`; forged receipt / forged bundle / missing audit event `IntegrityMismatch` & `AuditBindingMismatch`; `max_bytes` overflow rejection | **`0` bitwise diff** on 64-char hex `receipt_digest` & `persistence_key`; **exact** mode, idempotency, conflict, and audit-binding parity |
| **3** | **`oracle_mark_and_sweep_blobs`** | `BlobRetentionPolicy::{compute_reachable_digests, sweep_blob_store, sweep_for_warehouse}`, `alfars.sweep_warehouse_blobs` | Union of production closures + research pins + explicit digests (including overlapping digests); 2+ orphans reclaimed; in-flight `<root>/staging/` files untouched (`skipped_staging` invariant); `ProductionRo` `ReadOnlyViolation` (0 deletions); tampered closure Mark abort (0 deletions); injected illegal symlink / foreign filename in `blobs/sha256/` Phase-1 abort (0 deletions across both reachable & orphan blobs) | **Exact set equality** on `reachable`, `kept_digests`, `deleted_digests`; **exact integer equality** on `reachable_count`, `scanned`, `kept`/`retained`, `deleted`, `reclaimed_bytes`, `skipped_staging` |
| **4** | **`oracle_declarative_digests_and_policy_revision`** | `DeclarativeFactorWarehouse` (`reserve`, `revise_policy_with_external_trials`, `open_readonly`, `list_filtered`) | Exact 7 SHA-256 digests (`Sha256Sink` vs. `hashlib.sha256`); AST synonym alias deduplication & `supersedes` revision bump; `open_readonly` mutation rejection; monotonic $M_{\text{cum}}$ merging external `TrialLedger` keys; BH vs. BY step-up q-values (incl. NaN/Inf fail-closed `1.0`); `statistical_power` `Adequate`/`Inadequate`/`NotEvaluated`; all 9 alpha rejection codes; all 6 lifecycle transitions + graveyard preservation | **`0` bitwise diff** on all 64-char hex digests; **`atol = 1e-12`** on `adjusted_q_value` and `statistical_power`; **exact** `m_cum`, `power_status`, `admission_rejections`, `lifecycle`, `freshness`, and `disposition` parity |

---

## 6. Time, Space & Durability Complexity Summary

Let $d$ be the filesystem path depth from `/` (or drive root) to `canonical_root`, $H$ the number of entries in `heads/`, $L$ the byte length of a promoted artifact/closure/blob payload, $M$ the number of on-disk blobs in `<root>/blobs/sha256/`, $R = |\mathcal{R}|$ the number of reachable digests computed by L3 Mark, $U = |E \setminus \mathcal{R}| \le M$ the number of unreferenced orphan blobs, $C = |\mathcal{C}_{\text{prod}}|$, $P = |\mathcal{P}_{\text{res}}|$, $N_{\text{rel}}$ the number of declarative factor releases, $A$ the total persisted alpha attempts + external ledger trials in a family, and $S_{\text{json}}$ the serialized size of `factor_warehouse_v1.json`.

| Module & Operation | Time Complexity | Auxiliary Space | Durability / Syscall Profile |
|---|---|---|---|
| `fs_adapter::validate_local_filesystem` (`fstatfs_fd`) | $O(d)$ open + $O(1)$ magic check | $O(1)$ | $d$ `openat` + 1 `fstatfs` (+ 1 `fsync` on RW init); **0 subprocesses** |
| `fs_adapter::with_writer_lock` (`Weak` mutex + authority + `writer.lock`) | $O(1)$ amortized map lookup/prune + $O(H)$ head check | $O(1)$ active locks | 2–3 `openat(O_NOFOLLOW)` + 1–2 `flock(LOCK_NB)` + $O(H)$ `statat` |
| `fs_adapter::write_head_atomic` / `initialize_publication_generation` | $O(|b|)$ | $O(1)$ | 1 `openat(CREAT\|EXCL)` + 1 file `sync_all` + 1 `renameat[_noreplace]` + 1 dir `fsync` |
| `fs_adapter::promote_immutable_noreplace` | $O(1)$ (prevalidated) or $O(L)$ (re-hash) | $O(1)$ (64 KiB stream buf) | 1 `renameat_noreplace` (+ 1 dir `fsync` + 1 `unlinkat(REMOVEDIR)`) |
| `store::WarehouseAuthorityLease::Drop` | $O(1)$ | $O(1)$ | 1 `AtomicU8::store(Release)` $\to$ 1 `close(lock_fd)` |
| `ArtifactClosure::{seal, verify_integrity}` | $O(L + \sum |\text{deps}|)$ | $O(1)$ streaming hash | Pure CPU, 0 I/O |
| `promotion::promote_closure` | $O(L + |b_{\text{bundle}}|)$ | $O(|b_{\text{bundle}}|)$ | $O(1)$ audit lookup/append + 1 L1 `CheckpointStore` tx |
| `promotion::admit_promoted_closure` | $O(L + |b_{\text{bundle}}|)$ | $O(\min(|b_{\text{bundle}}|, \texttt{max\_bytes}))$ | 1 bounded L1 load + $O(1)$ `AuditEngine::verify_artifact_promotion`; **0 writes to `ProductionRo`** |
| `retention::compute_reachable_digests` (L3 Mark) | $O(\sum_{c \in \mathcal{C}_{\text{prod}}} |c| + P + |\mathcal{D}_{\text{explicit}}|)$ | $O(R)$ | Pure CPU, 0 disk I/O |
| `BlobStore::sweep_unreferenced` (L1 Sweep) | $O(M)$ Unix / $O(M \log M)$ Windows + $O(U)$ unlinks | $O(M + U)$ | $M$ `statat(NOFOLLOW)` + $U$ `unlinkat` + 1 dir `fsync` (if $U > 0$); **0 touches on `staging/`** |
| `declarative::reserve` | $O(|\text{expr}| + S_{\text{json}})$ | $O(S_{\text{json}})$ | `Sha256Sink` $O(1)$ hash + 1 L1 `write_bytes_atomic` (`sync_all` + rename + dir `fsync`) |
| `declarative::revise_policy_with_external_trials` | $O(A \log A + N_{\text{rel}} + S_{\text{json}})$ | $O(A + S_{\text{json}})$ | L2 `alfars-diag` BH/BY-FDR $O(A \log A)$ + $O(1)$ `statistical_power` per release + 1 L1 `write_bytes_atomic` |
| `declarative::list_filtered` / `get` / `summary` (RO) | $O(N_{\text{rel}} \log N_{\text{rel}})$ / $O(1)$ / $O(N_{\text{rel}})$ | $O(N_{\text{rel}})$ | 1 `stat` (`FileStamp` check); 0 disk reads on cache hit |
