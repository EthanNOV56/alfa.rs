# `alfars-persistence` Architecture

> Layer: **L1 Control-Plane (`alfars-persistence` · 100% Legacy-Free)** · Governing ADRs: [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md) (Stages 1–4 Complete), amended by [ADR-020](../../../decisions/ADR-020-l3-session-orchestrator-lab-decomposition.md) Stage 1a & [ADR-021](../../../decisions/ADR-021-l3-distributed-coordination-decomposition.md) Stage 1a (**1st 100% Legacy-Free L1 Crate**)
> Scope: **Living architecture & boundaries** — see detailed contracts under [`specifications/l1/alfars-persistence/`](../../../specifications/l1/alfars-persistence/fs-and-compress.md) and algorithms under [`algorithms/l1/alfars-persistence/`](../../../algorithms/l1/alfars-persistence/secure-fs-and-atomic-durability.md).

## Purpose & Responsibility Boundaries

- **Owns**:
  - Pure physical storage, OS filesystem, and byte-compression error taxonomy (`error`), decoupled from financial domain contracts and L3 crate vocabulary.
  - Cross-platform OS-level secure filesystem primitives (`fs`): Unix descriptor-anchored `openat`/`fstatfs`/`unlinkat`/`fsync`/`statvfs`/`flock` operations (`fs::unix`, sole `rustix` file in the crate), Windows NTFS volume checks, stable handles, CR-183a bounded execution path checks, and protected DACLs (`fs::windows`), plus unified `CorpusDirectory`, directory sync, non-replacing rename, read-only secret credential opens (`fs::credential`), and path-hijack-resistant anonymous sandbox temp directories (`fs::scratch`).
  - Pure byte-level compression primitives (`compress`): block compression (`compress_block`), exact memory-bounded block decompression (`decompress_block_exact`), and streaming encode/bounded-decode (`Lz4StreamEncoder`, `read_stream_bounded`), **exclusively encapsulating `lz4`** (`lz4-sys` C-FFI) with zero OS dependencies and zero business DTOs so upper layers never depend directly on concrete compression crates.
  - Cross-platform atomic file/directory publication, process file locking, and crash-residual temp/staging cleanup (`atomic`): durable temp-file + `sync_all` + atomic replace (with Windows rollback) + parent directory `fsync` (`write_bytes_atomic`, `write_with_atomic`), exclusive non-replacing publication (`publish_bytes_no_replace`), `.partial-{uuid}` atomic staging directories with `"unit"` digest completion markers (`AtomicStageDir`), non-blocking exclusive process locks (`atomic::lock::ExclusiveFileLock`), and safe no-follow cleanup of stale `.tmp` / `.partial-*` artifacts (`cleanup_closed_staging_dirs_nofollow`, `remove_stale_file_at_fd`).
  - Content-addressed immutable SHA-256 on-disk object storage and physical Mark-and-Sweep **Sweep** execution (`blob`): persists and verifies immutable blobs and safely unlinks unreachable objects given a caller-provided reachable digest set, with zero business media types or retention policies.
  - Memory-budgeted atomic key-value / snapshot checkpoint storage (`checkpoint`) across `Memory` and `LocalFile` backends for active checkpoints only.
  - Pure physical append-only hash-chained byte-frame logging (`wal`): SHA-256 hash-chain tamper verification, `fsync` durability, crash tail-truncation recovery, and sequential/offset replay with zero business event DTO coupling.
- **Does NOT own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Financial domain DTOs, IDs, or views** → owned by L0b `alfars-contracts` (`alfars-persistence` depends strictly on L0a `alfars-core`).
  - **Container, archive & columnar file formats (`zip`, `crc32fast`, `flate2`, `arrow`, `parquet`)** → `alfars-persistence` provides pure byte-level `lz4` compression only and remains strictly **container-format agnostic**. Stored-ZIP research bundle layouts belong in L3 `alfars-lab`, one-off lake migration archive unpacking belongs in L4 `alfars-cli`, and Parquet columnar encoding belongs in L1 `alfars-data`.
  - **GC retention policies** → reachability calculation, pinning, and retention windows belong in L3 (`alfars-warehouse`, `alfars-lab`); L1 provides physical reclamation mechanisms only (no standalone top-level `gc/` shell).
  - **Market Data-Plane columnar I/O, Parquet/Arrow scans, or frozen DataSpec disk caches** → owned by independent L1 sibling `alfars-data` (`io.rs`, `assemble.rs`, `clickhouse.rs`, `tushare/hive.rs`, `store.rs`); `alfars-data ⊥ alfars-persistence` is bidirectionally enforced.
  - **Distributed coordination transfer/authority protocols & worker provisioning** → owned by L3 `alfars-distributed` (`transfer.rs`, `worker.rs`) over clean L1 `blob` and `fs::{credential, windows}` (both `legacy::research_transfer` and `legacy::worker_protocol` were 100% deleted in [ADR-021](../../../decisions/ADR-021-l3-distributed-coordination-decomposition.md) Stage 1a, leaving `alfars-persistence` as sole workspace owner of `winsafe` and `zeroize`).
  - **Warehouse Parquet leaf readers & manifest protocols** → `parquet::ChunkReader` adapters and `FactorValueManifest` domain protocols belong in L3 `alfars-warehouse`.
  - **Unconsumed placeholder subsystems** → no standalone `gc/` domain and no speculative `cache/`, `chunk/`, `config/`, or `experiment/` domains.

## Three-Plane Placement & L1 Sibling Boundary

Within the workspace's Three-Plane Separation (Business · Execution · Physical), `alfars-persistence` is the **Physical Control-Plane** sibling of `alfars-data` (Physical Data-Plane):

```text
[L3 / L4 Business & Surfaces]   lab · warehouse · distributed · audit · mine · cli
                                        │ (state durability, atomic publish, sweep, WAL, byte lz4, OS FS)
                                        ▼
[L1 Physical Control-Plane]     alfars-persistence  ⊥  alfars-data  [L1 Physical Data-Plane]
                                  │ (L0a only)           │ (L0a + L0b)
                                  ▼                      ▼
[L0 Foundation]                 alfars-core ◀──────── alfars-contracts
```

- `alfars-persistence` and `alfars-data` have **zero dependency edges in either direction** (`independent_siblings = [["alfars-data", "alfars-persistence"]]` in `tools/policy.toml`).
- `alfars-persistence` has **zero** `alfars-contracts`, `arrow`, `parquet`, `datafusion`, `tokio`, `zip`, `crc32fast`, or `flate2` dependencies.

## Control-Plane Core Topology (Rust 2024 Edition)

```mermaid
flowchart TB
    subgraph CORE["L1 Core · alfars-persistence (Acyclic Rust 2024 DAG · #![forbid(unsafe_code)] · Exclusive lz4)"]
        err["error (Pure Physical Storage, FS & Compression Errors · Zero Domain Strings)"]
        fs["fs (fs::unix · fs::windows · fs::credential · fs::scratch · cross-platform OS primitives)"]
        comp["compress (Exclusive lz4 · Block Compress · Bounded Decompress · Streaming Compress/Decompress · Zero OS Deps)"]
        atomic["atomic (write_bytes_atomic · write_with_atomic · publish_bytes_no_replace · AtomicStageDir · ExclusiveFileLock · stale cleanup)"]
        blob["blob (Immutable SHA-256 CAS Object Store · Physical CAS Sweep Executor)"]
        ckpt["checkpoint (Memory-Budgeted Atomic KV / Snapshot Store: Memory + LocalFile)"]
        wal["wal (Append-Only Hash-Chained Byte-Frame Log · fsync · Crash Tail Recovery · Replay)"]

        fs --> err
        comp --> err
        atomic --> fs
        atomic --> comp
        atomic --> err
        blob --> atomic
        blob --> fs
        blob --> comp
        blob --> err
        ckpt --> atomic
        ckpt --> fs
        ckpt --> comp
        ckpt --> err
        wal --> atomic
        wal --> fs
        wal --> comp
        wal --> err
    end
```

```text
crates/alfars-persistence/src/       # 16 core files / 14,123 LOC (11,286 prod / 2,837 test · 0 legacy files — 100% Legacy-Free!)
├── lib.rs                           # `#![forbid(unsafe_code)]`, 7/7 `[strict_lint_ratchet]`, explicit exports (zero `pub use *`), zero `mod.rs`, zero `legacy/`
├── error.rs                         # [Leaf] Pure physical storage, OS FS & compression error taxonomy (zero `alfars-contracts`; `TransferIntegrity`/`TransferLimit` deleted in ADR-021 Stage 1a)
├── fs.rs                            # [Base Support] Cross-platform OS secure filesystem primitives:
├── fs/                              #   `CorpusDirectory`, `sync_directory`, `rename_no_replace`
│   ├── unix.rs                      #   `#[cfg(unix)]` (sole `rustix` file in crate): 6 pub types (`UnixDirectoryChain`, `UnixBoundLockFile`, `UnixStat`, `UnixFsStat`, `UnixOpenFlags`, `UnixLockMode`), 38 zero-leak `pub fn` (`*_fd`/`*_cstr`), crate-internal `UnixStableDirectory`
│   ├── windows.rs                   #   `#[cfg(any(windows, test))]` (sole workspace `winsafe` + `windows-permissions` owner; `rand` dropped in ADR-021 Stage 1a):
│   │                                #   NTFS volume checks, `WindowsStableDirectory`, `WindowsCacheContext`, CR-183a bounded exec paths, protected DACLs
│   ├── windows/
│   │   └── storage.rs               #   `WindowsStableFile`, verified atomic replace (`move_verified_file` / `execution_move_verified_file`), NTFS volume & `windows_wide_string_size_bytes`
│   ├── credential.rs                #   Unified read-only secret credential open (`SecretBytes` [sole workspace `zeroize` owner], `CredentialReadPolicy`, `read_secret_bytes`)
│   └── scratch.rs                   #   Path-hijack-resistant anonymous sandbox temp dirs (`ScratchDirectory`, zero direct `rustix::`)
├── compress.rs                      # [Base Support] Exclusive `lz4` byte-level primitives (`compress_block`, `decompress_block_exact`, `Lz4StreamEncoder`, `read_stream_bounded`; zero OS deps)
├── atomic.rs                        # [Composition] Atomic publication, locking & crash-residual temp cleanup:
├── atomic/                          #   `write_bytes_atomic`, `write_with_atomic`, `publish_bytes_no_replace`, `AtomicStageDir`, `cleanup_closed_staging_dirs_nofollow`, `remove_stale_file_at_fd`
│   └── lock.rs                      #   Cross-platform non-blocking exclusive file lock (`ExclusiveFileLock`)
├── blob.rs                          # [Engine] Immutable SHA-256 CAS object store + physical Mark-and-Sweep Sweep executor (`BlobStore::sweep_unreferenced`)
├── checkpoint.rs                    # [Engine] Memory-budgeted atomic KV / snapshot transaction store (`Memory` + `LocalFile`)
├── checkpoint/
│   ├── local.rs                     #   Linux durable `ALFARS-CKPT-V2` local checkpoint store (`ResearchLocalPersistenceStore`; routes 100% of syscalls through `fs::unix`, zero direct `rustix::`)
│   └── local_unsupported.rs         #   Non-Linux fail-closed typed boundary
└── wal.rs                           # [Engine] Append-only hash-chained byte-frame WAL (`WalStore`, `fsync`, crash tail recovery, replay)
```

### Internal Acyclic Dependency Rules

- **Strict Core DAG (`error ← {fs, compress} ← atomic ← {blob, checkpoint, wal}`)**:
  - `error` is a pure leaf depending only on `std` / L0a `alfars-core` — zero OS I/O, zero `alfars-contracts`.
  - `fs` → `error` (OS-specific system call wrappers and cross-platform secure filesystem primitives).
  - `compress` → `error` (exclusive `lz4` byte-level block/bounded-decompress and streaming primitives; zero OS dependencies, zero business DTOs).
  - **`fs ⊥ compress`**: `fs` and `compress` are independent base support leaves and must never import each other.
  - `atomic` → `{fs, compress, error}` (atomic file/directory durability, process locks, and stale temp/staging reclamation).
  - `blob` → `{atomic, fs, compress, error}` (content-addressed SHA-256 object store and physical CAS sweep executor).
  - `checkpoint` → `{atomic, fs, compress, error}` (memory-budgeted `Memory` / `LocalFile` atomic KV/snapshot store).
  - `wal` → `{atomic, fs, compress, error}` (append-only hash-chained byte-frame log with crash tail-truncation recovery and replay).
  - **`blob ⊥ checkpoint ⊥ wal`**: The three top-level durability engines are strictly orthogonal siblings and must **never** import one another.
- **100% Legacy-Free Core (Historic L1 Milestone)**:
  - All three temporary `legacy/` submodules (`lab_compat`, `research_transfer`, `worker_protocol`) were permanently deleted across [ADR-020](../../../decisions/ADR-020-l3-session-orchestrator-lab-decomposition.md) Stage 1a and [ADR-021](../../../decisions/ADR-021-l3-distributed-coordination-decomposition.md) Stage 1a — making `alfars-persistence` the workspace's **first 100% legacy-free L1 crate** (**4th** 100% legacy-free L1–L3 crate overall).

## Domain Boundaries & Negative Rules

| Module | Owns | Strictly Forbidden |
|---|---|---|
| **`error`** | Physical I/O, filesystem, lock, compression/decompression-bound, corruption, hash-chain, and capacity error variants | `alfars-contracts` dependencies; hardcoded upper-layer crate names (`"factor warehouse ..."`); domain business error codes |
| **`fs`** | Safe descriptor/handle-anchored OS FS ops (`unix`, `windows`), `CorpusDirectory`, `sync_directory`, `rename_no_replace`, `credential`, `scratch` | Worker credential formatting (43B base64url, `"credential"` filename), PE executable inspection, hardware telemetry, Parquet `ChunkReader` adapters, compression codecs |
| **`compress`** | Exclusive `lz4` byte-level block compression (`compress_block`), exact bounded-memory decompression (`decompress_block_exact`), and streaming encode/bounded-decode (`Lz4StreamEncoder`, `read_stream_bounded`) | OS filesystem I/O, container/archive formats (`zip`/`crc32fast`/`flate2`/`parquet`), `.afac` or Tushare schema headers, business DTOs |
| **`atomic`** | `write_bytes_atomic`, `write_with_atomic`, `publish_bytes_no_replace`, `AtomicStageDir`, cross-platform `ExclusiveFileLock`, safe stale cleanup (`cleanup_closed_staging_dirs_nofollow`, `remove_stale_file_at_fd`) | Business manifest schemas, container/archive formats (`zip`/`parquet`), Tushare fetch-state semantics, retention calendars |
| **`blob`** | Immutable SHA-256 content-addressed on-disk object persistence, verification, and physical unreachable-object Sweep (`unlinkat`) | Distributed media-type enums, coordinator authority/journal bindings, signed closure promotion policies, L3 reachability/retention rules |
| **`checkpoint`** | Bounded-memory atomic KV / snapshot transactions (`Memory` + `LocalFile`) storing active `checkpoints` | Dead 14-field zombie `StoreState` tables, backwards wire shims for unused sections, Cache/Experiment state machines |
| **`wal`** | Append-only opaque byte-frame logging, SHA-256 hash-chain tamper verification, `fsync` durability, crash tail-truncation recovery, sequential/offset replay | Business audit/trial event DTOs, domain serialization schemas, container formats, cross-dependencies on `blob` or `checkpoint` |

## Physical GC Policy vs. Mechanism Split, WAL Consumers & Container-Format Boundary

### Physical Reclamation (No Standalone `gc/` Domain)

| Concern | Authoritative Owner | Scope |
|---|---|---|
| **Retention & Reachability Policy** | **L3 (`alfars-warehouse::retention`, `alfars-lab`)** | Computes reachable version/digest sets from promoted `ArtifactClosure`s, receipts, research pins, and explicit digests (`BlobRetentionPolicy`). |
| **Crash-Residual Temp/Staging Cleanup** | **L1 `alfars-persistence::atomic`** (via `fs`) | Safely reclaims stale `.tmp` and `.partial-*` artifacts without following symlinks (absorbed `alfars-warehouse`'s `cleanup_maintenance_attempts_nofollow` and `reconcile_reserved_temp_at`). |
| **Unreferenced CAS Object Sweep** | **L1 `alfars-persistence::blob`** | Receives caller-provided reachable digest set (`BlobStore::sweep_unreferenced`), safely traverses `<root>/blobs/sha256/`, spares `<root>/staging/`, and `unlinkat`s unreachable objects with zero business retention rules. |

### Physical WAL & Real Consumers

- `wal` (`WalStore`) is wired to real L3 durability consumer **`alfars-audit::wal_log::AuditWalLog`**, verified end-to-end (`crates/alfars-audit/tests/wal_audit_durability.rs`) for durable append/reopen/replay, torn-write tail recovery vs. strict fail-closed rejection, interior 1-byte tamper fail-closed integrity across all modes, and concurrent writer lock contention (`Busy`).
- `wal` never encodes business audit or ledger DTOs; L3 callers serialize frames via L0a `alfars-core::codec::canonical_json` and pass opaque bytes to `wal`.

### Byte-Level Compression vs. Container-Format Boundary

- `alfars-persistence::compress` is the **sole workspace owner of `lz4`** (`lz4-sys` C-FFI), exposing safe block/bounded-decompress and streaming byte primitives so L2/L3/L4 crates never depend directly on compression crates.
- `alfars-persistence` remains strictly **container-format agnostic** (zero `zip`, `crc32fast`, `flate2`, `arrow`, `parquet`): Stored-ZIP research bundle layouts remain in L3 `alfars-lab`, one-off lake migration archive unpacking remains in L4 `alfars-cli`, and Parquet columnar encoding remains in L1 `alfars-data`.

## Retired `legacy/` Quarantine (100% Deleted — Historic L1 Milestone)

All three temporary ADR-009 `legacy/` submodules (`legacy.rs` + `legacy/{lab_compat, research_transfer, worker_protocol}.rs`) have been **100% deleted** along with their `tools/policy.toml` allowlists and `24`-type `legacy_forbid_inherent_impls` block (and the historical tombstone specification was retired in [ADR-024](../../../decisions/ADR-024-workspace-zero-legacy-data-strict-lint-and-granularity.md) Stage 5):

| Retired Submodule | Deletion Milestone | Resolution |
|---|---|---|
| `legacy::lab_compat` (`-134` LOC) | [ADR-017](../../../decisions/ADR-017-l3-governance-audit-plane-decomposition.md) / [ADR-020](../../../decisions/ADR-020-l3-session-orchestrator-lab-decomposition.md) Stage 1a | `alfars-audit` migrated onto core `wal::WalStore` & exited in ADR-017; `alfars-lab` inlined exchange prefixes over core `CheckpointStore` & deleted `legacy/lab_compat.rs` in ADR-020 Stage 1a. |
| `legacy::research_transfer` (`-663` LOC) | [ADR-017](../../../decisions/ADR-017-l3-governance-audit-plane-decomposition.md) / [ADR-018](../../../decisions/ADR-018-l3-research-artifact-registry-warehouse-decomposition.md) / [ADR-021](../../../decisions/ADR-021-l3-distributed-coordination-decomposition.md) Stage 1a | `alfars-audit` & `alfars-warehouse` exited in ADR-017/018; ADR-021 Stage 1a promoted `ResearchCoordinatorAuthorityId`/`ResearchCoordinatorJournalId` to L0b `alfars-contracts::domain_ids::distributed`, absorbed thin `transfer.rs` over core `BlobStore` in `alfars-distributed`, and deleted `legacy/research_transfer.rs` + dead `PersistenceError::{TransferIntegrity, TransferLimit}`. |
| `legacy::worker_protocol` (`-1,933` LOC) + `legacy.rs` (`-9` LOC) | [ADR-021](../../../decisions/ADR-021-l3-distributed-coordination-decomposition.md) Stage 1a | Deleted alongside dead `golden4_worker.rs`; dropped Windows `rand` (`6 → 5` Windows deps, `12` prod / `1` dev total) and narrowed/pruned ~37 Windows `pub(crate)` items in `fs/windows.rs`. |

## Cross-Workspace Absorption Map & L1 Sibling Preservation

Physical OS filesystem, byte-compression, atomic publication, and reclamation primitives scattered across upper layers were converged onto `alfars-persistence` in two completed waves while preserving the `alfars-data ⊥ alfars-persistence` boundary:

- **P0 Absorption (Stage 2 — Complete)**:
  - `alfars-strat/src/model/scratch.rs` (183 LOC deleted) → `fs::scratch` (removed `rustix`, production `tempfile`, and `uuid` from `alfars-strat`).
  - `alfars-mine/src/llm.rs` + `alfars-distributed/src/worker.rs` + `windows_worker_fs::open_credential` → `fs::credential` (removed `rustix` from `alfars-mine`).
  - `alfars-expr/src/{corpus.rs, bulk.rs}` Linux `rustix` FS/`flock`/`statvfs`/noreplace → `fs::unix` + `atomic` (removed `rustix` from `alfars-expr`).
  - `alfars-warehouse/src/factor_warehouse_windows.rs` + `storage.rs` `WString` sizing → `fs::windows::storage` (removed `winsafe` from `alfars-warehouse`; warehouse retains thin `parquet::ChunkReader` adapter only).
  - `alfars-warehouse` stale temp reclamation (`cleanup_maintenance_attempts_nofollow`, `reconcile_reserved_temp_at`) → `atomic` (`cleanup_closed_staging_dirs_nofollow`, `remove_stale_file_at_fd`).
- **P1 Absorption & L3/L4 Integration (Stage 3 — Complete)**:
  - `alfars-lab/src/factor_cache.rs` (`lz4::block`) and `alfars-cli/src/ingest/tushare/client.rs` (`lz4::EncoderBuilder`) → `compress` + `atomic` (removed production `lz4` from `alfars-lab` and `alfars-cli`; locked `lz4 = ["alfars-persistence"]` in `tools/policy.toml`).
  - 5+1 hand-rolled atomic writes / staging dirs (`alfars-lab/{declarative_warehouse, trial_ledger, factor_cache, research_stage_cache}.rs`, `alfars-cli/src/ingest/tushare/client.rs`, `alfars-warehouse/src/storage.rs`) → `atomic::{write_bytes_atomic, write_with_atomic, AtomicStageDir}`.
  - All 426 direct `rustix` calls in `alfars-warehouse/{storage, factor_warehouse_checkpoint}.rs`, `alfars-distributed/{golden4_operator, golden4_worker, golden4_tests}.rs`, and `alfars-lab/research_bundle_transport.rs` → `fs::unix` + `atomic` (removed `rustix` from `warehouse`, `distributed`, and `lab`, and pruned dead `flate2` + production `tempfile` from `alfars-lab`).
  - L3 durability & sweep integration: wired `alfars-audit::wal_log::AuditWalLog` onto `wal::WalStore` and `alfars-warehouse::retention::BlobRetentionPolicy` onto `blob::BlobStore::sweep_unreferenced`, backed by end-to-end integration contract suites (`wal_audit_durability`, `blob_retention_sweep`, `control_plane_contracts`).
- **Deferred L1 Sibling Exit (No Speculative Uncalled Surfaces)**:
  - `alfars-data/src/legacy/execution/account_market.rs` and `alfars-data/src/legacy/research/lake_lock.rs` (`FetchLock`/`FetchLocks`) are **not** rewired to `alfars-persistence` while they reside inside `alfars-data`, preserving `alfars-data ⊥ alfars-persistence`. Stage 4 pruned zero-caller speculative surfaces rather than carrying dead code ahead of their exit; when `alfars-data::legacy` exits L1, callers will either reuse `fs`/`atomic::lock` directly or add only the exact primitives consumed at that time.

## Dependency Isolation & Module Disposition Summary

### Dependency Convergence (Mechanically Locked in `tools/policy.toml`)

| Dependency | Pre-ADR-009 Spread | Post-ADR-009 Enforced (`tools/policy.toml`) |
|---|---|---|
| `lz4` (`lz4-sys`) | 2 upper-layer crates (`alfars-lab`, `alfars-cli`) | Strictly `["alfars-persistence"]` (**exclusive**) |
| `rustix` | 8 crates (`persistence`, `data`, `expr`, `strat`, `mine`, `distributed`, `lab`, `warehouse`) | Strictly `["alfars-persistence", "alfars-data"]` (dropping to `["alfars-persistence"]` after `alfars-data::legacy` exits L1) |
| `winsafe` | 3 crates (`persistence`, `warehouse`, `distributed`) | Strictly `["alfars-persistence"]` (**exclusive** — locked `2 → 1` in ADR-021 Stage 1a) |
| `zeroize` | 3 crates (`persistence`, `mine`, `distributed`) | Strictly `["alfars-persistence"]` (**exclusive** — converged onto `fs::credential::SecretBytes`, locked `3 → 2` in ADR-019 and `2 → 1` in ADR-021 Stage 1a) |
| `windows-permissions` | `alfars-persistence` (exclusive) | `alfars-persistence` (exclusive; Windows `rand` dropped in ADR-021 Stage 1a → `12 prod / 1 dev`) |
| `alfars-contracts` in `alfars-persistence` | Coupled via 0-caller `ExecutionSnapshot` & `From<WarehouseIdError>` | **Removed** (L0a `alfars-core` sole workspace dep) |
| Forbidden in `alfars-persistence` | Already absent | Permanently forbidden: `alfars-data`, `alfars-contracts`, `arrow`, `parquet`, `datafusion`, `tokio`, `zip`, `crc32fast`, `flate2` |

### Module Disposition Summary

| Category | Modules / Items | Action | Rationale |
|---|---|---|---|
| **Direct Delete** (0 external callers) | `artifact`, `cache`, `chunk`, `config`, fake `gc.rs` (185 LOC in-memory stub), `keys` (1,128 LOC total); `experiment.rs` (344 LOC, after direct-cutting `alfars-lab::code_git_hash` → `alfars_core::provenance::git_hash`); `checkpoint::{ConsumerOffset, BatchSnapshot, CacheInvalidation, BatchPublisher}`; `exchange::{ExecutionSnapshot, latest_staging_version}`; `event_log::{BackpressureMode, BackpressureDecl, append}`; 14 zombie `StoreState` fields & ~1,360 LOC `research_local` serialization | Delete directly | Zero external callers; removes pure in-memory prototypes and pre-release serialization dead weight without legacy baggage. |
| **Quarantined & 100% Retired (`legacy/`)** | `legacy::lab_compat` (deleted ADR-020 Stage 1a), `legacy::research_transfer` & `legacy::worker_protocol` (deleted ADR-021 Stage 1a) | **100% Deleted** (`-2,813` LOC cumulative) | All external callers migrated to clean core `CheckpointStore`, `WalStore`, `BlobStore`, `fs::credential`, and `fs::windows`; `alfars-persistence` is now **100% legacy-free**. |
| **Core L1 (`error` ← `{fs, compress}` ← `atomic` ← `{blob, checkpoint, wal}`)** | `error`, `fs` (`unix`, `windows`, `credential`, `scratch`), `compress` (exclusive `lz4`), `atomic` (`lock`, stale-temp cleanup), `blob` (+ physical Sweep), `checkpoint`, `wal` | Restructure into Rust 2024 DAG + build `compress`/WAL/sweep + absorb P0/P1 | Domain-neutral, container-format-agnostic, panic-safe Control-Plane durability and single authoritative home for workspace OS FS, byte-level `lz4`, atomic publication, reclamation, and WAL primitives. |

## Architectural Invariants

- **Strict Acyclic 100% Legacy-Free Core & Sibling Orthogonality**: `error` ← `{fs, compress}` ← `atomic` ← `{blob, checkpoint, wal}` with `fs ⊥ compress`, `blob ⊥ checkpoint ⊥ wal`, **zero `legacy/` module**, and zero edges between `alfars-data` and `alfars-persistence`.
- **Heavy/C-FFI Encapsulation & Container Agnosticism**: `alfars-persistence` exclusively owns `lz4` (`lz4-sys`), `winsafe`, `zeroize`, and `windows-permissions`; upper layers never depend directly on those crates, and L1 never imports container/columnar crates (`zip`, `crc32fast`, `flate2`, `arrow`, `parquet`).
- **Policy vs. Mechanism Separation**: L1 executes physical stale-temp cleanup, CAS sweeping, and opaque-byte persistence only; retention policies belong exclusively in L3.
- **Zero Unconsumed Placeholder Domains**: No standalone `gc/` shell and no speculative `cache/`, `chunk/`, `config/`, or `experiment/` modules; `compress` and `wal` ship with verified L3/L4 consumers.
- **L0a-Only Domain Neutrality**: Core domains contain zero financial DTOs (`alfars-contracts`), zero L3 business vocabularies, and zero hardcoded upper-layer crate names in error formatting.
- **Panic & Safety Discipline**: Crate root enforces `#![forbid(unsafe_code)]`; core modules permit zero production `expect()`/`unwrap()`, zero `#[allow(dead_code)]`, and fail-closed lock-poison handling (zero `PoisonError::into_inner`).
- **Durable Publication & Crash-Recovery Contract**: Every on-disk mutation through `atomic`, `blob`, `checkpoint`, and `wal` pairs file-content sync (`sync_all`) with crash-safe atomic publication or hash-chained tail-truncation recovery and parent-directory `fsync`.
