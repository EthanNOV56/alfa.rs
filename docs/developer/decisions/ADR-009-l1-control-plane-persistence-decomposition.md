# ADR-009: First-Principles L1 Control-Plane Persistence Decomposition (`alfars-persistence`), Cross-Workspace OS FS & `lz4` Convergence & Legacy Quarantine

Status: Accepted / Implemented (Stages 1–3 Complete; amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md), and [ADR-007](ADR-007-l0-core-contracts-decomposition.md))

## Problem

After [ADR-007](ADR-007-l0-core-contracts-decomposition.md) decomposed L0 into three pure crates and [ADR-008](ADR-008-l1-data-plane-decomposition.md) decomposed L1 Data-Plane (`alfars-data`) while locking bidirectional `independent_siblings = [["alfars-data", "alfars-persistence"]]` in `tools/policy.toml`, a first-principles audit of L1 Control-Plane (`alfars-persistence`), OS filesystem usage, and compression dependencies across the 21-crate workspace reveals three structural defects:

1. **Severe documentation drift vs. code reality**:
   - Existing `crates/alfars-persistence/src/` totals **17 files / 13,544 LOC** with `#![forbid(unsafe_code)]`, `0` `mod.rs`, `0` `pub use ...::*`, and zero `arrow`, `parquet`, `datafusion`, `tokio`, `lz4`, or `alfars-data`.
   - Living architecture docs previously credited `alfars-persistence` with a hash-chained WAL, on-disk garbage collection, disk caching, chunked storage, experiment tracking, and `lz4` compression. Code inspection shows those capabilities were either unbuilt, pure in-memory stubs, or scattered in upper layers:
     - **No real on-disk WAL exists**: `event_log.rs` is a **123 LOC** in-memory `Vec` with **0 external writes** across the entire workspace.
     - **No real on-disk GC, Cache, Chunk, Artifact, Config, or Experiment store exists**: 6 entire modules (`artifact`, `cache`, `chunk`, `config`, `gc`, `keys`) totaling **1,128 LOC** are pure in-memory prototypes with **0 external callers** (e.g., `gc.rs` is a **185 LOC** mock hardcoding `Timestamp(1)`, `stale_tmp = 0`, and upper-layer `GoldenBaseline`/`TestFixture` types); `experiment.rs` (**344 LOC**) has **0 external callers** apart from a single forwarding call of `code_git_hash()` to `alfars_core::provenance::git_hash()`.
     - **No `lz4` encapsulation exists in L1**: `lz4` (carrying a native `lz4-sys` C-FFI build) is absent from `alfars-persistence` and instead linked directly by upper-layer crates (`alfars-lab/src/factor_cache.rs` via `lz4::block` and `alfars-cli/src/ingest/tushare/client.rs` via `lz4::EncoderBuilder`), violating the workspace's heavy/C-FFI dependency isolation discipline.
2. **Internal imbalance, domain-layer inversion, and safety smells**:
   - `research_local.rs` (**3,525 LOC**) devotes **~1,360 LOC** to serializing **14 zero-caller zombie fields** on `StoreState`.
   - `research_transfer.rs` (**1,385 LOC**) couples content-addressed SHA-256 disk storage with L3 distributed media-type and coordinator-authority DTOs (`ResearchTransferMediaType`, `ResearchCoordinatorAuthorityId`, `ResearchCoordinatorJournalId`, `ResearchCoordinatorAuthorityBinding`, `ResearchCoordinatorAuthorityBindingInput`).
   - `windows_worker_fs.rs` (**4,593 LOC**) couples pure physical NTFS/DACL/handle primitives with L3 worker provisioning protocols (`provision_worker_credential` with 43-byte base64url + `"credential"` filename, `seal_worker_root`, `inspect_pe_shape`).
   - `alfars-persistence` depends on L0b `alfars-contracts` solely because of one 0-caller DTO (`exchange::ExecutionSnapshot` referencing `Fill`) and a 12-line `From<WarehouseIdError>` impl in `error.rs` (whose `Display` strings also hardcode misplaced `"factor warehouse ..."` wording).
   - Production code retains **5** `expect()` calls, **2** `#[allow(dead_code)]` attributes, and **1** `PoisonError::into_inner` recovery.
3. **Cross-workspace fragmentation of physical persistence & C-FFI compression primitives**:
   - While Windows secure filesystem primitives were partially consolidated in `alfars-persistence`, Unix `rustix` filesystem primitives remain diffused across **8 crates** (`alfars-persistence`, `alfars-data`, `alfars-expr`, `alfars-strat`, `alfars-mine`, `alfars-distributed`, `alfars-lab`, `alfars-warehouse`).
   - Hand-rolled atomic file writes, temporary staging directories, and crash-residual temp-file cleanups (such as `cleanup_maintenance_attempts_nofollow` and `reconcile_reserved_temp_at` in `alfars-warehouse`) are scattered across **5+ call sites** (`alfars-lab`, `alfars-warehouse`, `alfars-cli`) with uneven fsync and rollback guarantees.
   - **2,110 LOC** of physical NTFS filesystem primitives remain stranded in L3 `alfars-warehouse/src/factor_warehouse_windows.rs`.
   - Native C-FFI `lz4` compression is duplicated directly across L3 `alfars-lab` and L4 `alfars-cli` instead of being encapsulated behind a safe, bounded L1 persistence primitive.

## Decision

Decompose L1 `alfars-persistence` into a **lean, domain-neutral, container-format-agnostic Control-Plane State Durability, OS Atomic FS & Byte-Compression Primitives** crate (`error` ← `{fs, compress}` ← `atomic` ← `{blob, checkpoint, wal}` + policy-quarantined `legacy/`), deleting all dead in-memory prototypes, isolating `lz4` (`lz4-sys` C-FFI) exclusively inside `compress`, building real physical stale-temp cleanup, CAS sweep, and hash-chained WAL primitives backed by verified L3 consumers, decoupling L0b `alfars-contracts`, and converging cross-workspace OS FS primitives while strictly preserving `alfars-data ⊥ alfars-persistence`.

### 1. Pre-Release Disposition Discipline (Zero Dead-Weight Baggage)

Because the workspace is pre-release and carries no external wire-compatibility contract for unused prototype state:

- **Direct Delete (0 external callers)**:
  - Delete all 6 zero-caller prototype modules: `artifact`, `cache`, `chunk`, `config`, `gc` (old 185 LOC in-memory stub with hardcoded `Timestamp(1)`, `stale_tmp = 0`, and `GoldenBaseline`/`TestFixture` types), and `keys` (1,128 LOC total).
  - Direct-cut the single `alfars-lab` caller of `code_git_hash()` directly to `alfars_core::provenance::git_hash()`, then delete `experiment.rs` (344 LOC).
  - Prune zero-caller types/methods from retained files: `checkpoint.rs` (`ConsumerOffset`, `BatchSnapshot`, `CacheInvalidation`, `BatchPublisher`), `exchange.rs` (`ExecutionSnapshot`, `latest_staging_version`), and `event_log.rs` (`BackpressureMode`, `BackpressureDecl`, `append` — retiring the in-memory `Vec` stub while keeping only the minimal read-only `legacy::lab_compat` shim until replaced).
  - Delete all 14 zero-caller zombie fields on `StoreState` and ~1,360 LOC of zombie serialization in `research_local.rs`, adopting a lean new snapshot wire format storing only real `checkpoints` (no backwards-compatibility shim for dead sections).
- **Policy-Guarded `legacy/` Quarantine (active external callers, misplaced L3/domain semantics)**:
  - Zero core→`legacy/` back-edges; zero inherent `impl` blocks for core types inside `legacy/`; enforced by per-crate allowlists in `tools/policy.toml`:
    - `legacy::research_transfer` (allowlist: `alfars-distributed`, `alfars-warehouse`, `alfars-audit`) — isolates `ResearchTransferMediaType`, `ResearchCoordinatorAuthorityId`, `ResearchCoordinatorJournalId`, `ResearchCoordinatorAuthorityBinding`, `ResearchCoordinatorAuthorityBindingInput`, and transfer protocol wrappers.
    - `legacy::worker_protocol` (allowlist: `alfars-distributed`) — isolates `provision_worker_credential` (43-byte base64url + `"credential"` filename), `seal_worker_root`, and `inspect_pe_shape`.
    - `legacy::lab_compat` (allowlist: `alfars-lab`, `alfars-audit`) — isolates remaining thin external-caller compatibility shims: `exchange` prefix forwarding helpers + `AUDIT_PREFIX`, and read-only `event_log` (`EventLogStore::read` + `Offset`) until downstream callers migrate to `wal`.
- **Complete L0b `alfars-contracts` Decoupling**:
  - Remove `ExecutionSnapshot`, move `From<WarehouseIdError>` back to `alfars-warehouse`, and strip hardcoded `"factor warehouse ..."` strings from `error.rs`. `alfars-persistence` depends strictly on L0a `alfars-core` (zero financial domain DTOs).
- **Production Safety Hygiene**:
  - Eliminate all 5 production `expect()` calls, 2 `#[allow(dead_code)]` suppressions, and 1 `PoisonError::into_inner` recovery.

### 2. Target Control-Plane Core Topology (`error ← {fs, compress} ← atomic ← {blob, checkpoint, wal}`)

All core modules follow Rust 2024 Edition layout (`foo.rs` + `foo/*.rs`, zero `mod.rs`, zero `pub use ...::*`, `#![forbid(unsafe_code)]`, zero speculative placeholder domains):

- **Foundation Leaf (`error`)**: Pure physical storage, OS filesystem, and byte-compression error taxonomy (zero `alfars-contracts`, zero domain-specific wording).
- **Base Support Layer (`{fs, compress}`, `fs ⊥ compress`)**:
  - **`fs`**: Cross-platform OS secure filesystem foundation (depends strictly on `error`):
    - `fs::unix` (`#[cfg(unix)]`, `rustix`): descriptor-anchored directory traversal, `openat(O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC)`, `fstat`/`fstatfs` rejecting network and virtual filesystems, `unlinkat`, `fsync`, `statvfs`, and `flock` primitives.
    - `fs::windows` (`#[cfg(any(windows, test))]`, `cap-std`/`cap-fs-ext`/`winsafe`/`windows-permissions`/`zeroize`): pure physical NTFS volume verification, stable directory/file handles, CR-183a bounded execution path checks, and protected DACLs (consolidating pure physical primitives from `windows_worker_fs` and `alfars-warehouse/src/factor_warehouse_windows.rs`).
    - Unified cross-platform primitives: `sync_directory`, `rename_no_replace`, `free_bytes`, `read_regular_nofollow`, `fs::credential` (unified read-only secret credential open), and `fs::scratch` (path-hijack-resistant anonymous sandbox temp directories absorbed from `alfars-strat/src/model/scratch.rs`).
  - **`compress`**: Pure byte-level compression primitives (depends strictly on `error`; zero OS dependencies, zero business DTOs):
    - Provides block compression, memory-bounded decompression (protecting against decompression bombs), and streaming compression/decompression over raw byte streams.
    - **Exclusively encapsulates `lz4`** (`lz4-sys` C-FFI build), eliminating direct `lz4` dependencies from all upper-layer L2/L3/L4 crates (`alfars-lab`, `alfars-cli`).
- **Composition Layer (`atomic`)**: Cross-platform atomic publication, process locking, and crash-residual temp/staging cleanup (depends strictly on `{fs, compress, error}`):
  - `write_bytes_atomic` (temp file + `sync_all` + cross-platform atomic replace with Windows rollback + parent directory `fsync`).
  - `publish_bytes_no_replace` (exclusive create + `sync_all` + non-replacing publish + parent directory `fsync`).
  - `AtomicStageDir` (`.partial-{uuid}` staging directory + digest completion marker + `sync_all` + atomic directory publication).
  - `lock` (cross-platform shared/exclusive file locks and sorted, deduplicated deadlock-free `FileLockSet`).
  - **Physical stale-temp / staging cleanup** (safe no-follow reclamation of crash-residual `.tmp` and `.partial-*` artifacts, directly absorbing and replacing `alfars-warehouse`'s `cleanup_maintenance_attempts_nofollow` and `reconcile_reserved_temp_at`).
- **Top-Level Durability Engines (`{blob, checkpoint, wal}`, mutually independent)**:
  - **`blob`**: Content-addressed immutable SHA-256 on-disk object store + **Mark-and-Sweep physical Sweep executor** (depends strictly on `atomic` + `{fs, compress}` + `error`). Extracted from the physical core of `research_transfer.rs` and `alfars-warehouse/src/storage.rs::promote_immutable`, with zero business media types or governance semantics; physical Sweep accepts a caller-supplied set of reachable digests and safely traverses and `unlinkat`s unreachable on-disk objects, keeping all retention policies strictly in L3.
  - **`checkpoint`**: Memory-budgeted atomic KV / snapshot transaction store (depends strictly on `atomic` + `{fs, compress}` + `error`), unifying trimmed `checkpoint.rs` and `research_local.rs` across `Memory` and `LocalFile` backends for active `checkpoints` only.
  - **`wal`**: Pure physical append-only hash-chained byte-frame log (depends strictly on `atomic` + `{fs, compress}` + `error`). Provides durable byte-frame appending, SHA-256 hash-chain tamper verification, `fsync` durability guarantees, crash tail-truncation recovery, and sequential/offset replay with zero business event DTO coupling. Built in Stage 2 and wired in Stage 3 to real L3 consumers (such as `alfars-audit` audit-trail persistence and/or `alfars-lab::trial_ledger`) with end-to-end crash-recovery and tamper-detection contract tests so `wal` is never an unconsumed shell.

### 3. GC Policy vs. Mechanism Split & Byte-Compression vs. Container-Format Boundary

- **GC Policy vs. Mechanism (No Standalone `gc/` Top-Level Shell)**:
  - **Retention Policy → L3 (`alfars-warehouse`, `alfars-lab`)**: Deciding which versions/digests are reachable, which baselines are pinned, and what retention window applies.
  - **Physical Reclamation Mechanism → L1 `alfars-persistence`**: Naturally co-located with the owning physical domains — stale crash-residual `.tmp` / `.partial-*` cleanup lives in `atomic` (backed by `fs`), and unreachable CAS object sweeping lives in `blob`. No redundant top-level `gc/` domain is introduced.
- **Exclusive Byte-Level `lz4` Compression (`compress`), Container-Format Agnostic**:
  - `alfars-persistence::compress` is the **sole workspace owner of `lz4`** (`lz4-sys` C-FFI), shielding upper-layer crates (`alfars-lab`, `alfars-cli`) from depending directly on compression libraries while providing bounded-memory decompression safety.
  - `alfars-persistence` remains strictly **container-format agnostic**: zero `zip`, `crc32fast`, `flate2`, `arrow`, `parquet`, `datafusion`, or `tokio`. Multi-entry archive/container formats stay with their owning layers (Stored-ZIP research bundles in L3 `alfars-lab`, one-off lake migration unpacking in L4 `alfars-cli`, Parquet columnar encoding in L1 `alfars-data`).

### Target Topology

```mermaid
flowchart TB
    subgraph CORE["L1 Core · alfars-persistence (Rust 2024 DAG · Zero mod.rs · Zero pub use * · Zero alfars-contracts · Exclusive lz4)"]
        err["error (Pure Physical Storage, FS & Compression Error Leaf)"]
        fs["fs (fs::unix · fs::windows · sync_directory · rename_no_replace · free_bytes · read_regular_nofollow · fs::credential · fs::scratch)"]
        comp["compress (Exclusive lz4 · Block Compress · Bounded Decompress · Streaming Compress/Decompress · Zero OS Deps)"]
        atomic["atomic (write_bytes_atomic · publish_bytes_no_replace · AtomicStageDir · lock / FileLockSet · stale .tmp/.partial cleanup)"]
        blob["blob (Immutable SHA-256 CAS Object Store · Physical Mark-and-Sweep Sweep Executor)"]
        ckpt["checkpoint (Memory-Budgeted Atomic KV / Snapshot Store: Memory + LocalFile)"]
        wal["wal (Append-Only Byte-Frame Log · SHA-256 Hash Chain · fsync · Crash Tail Recovery · Replay)"]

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

    subgraph LEGACY["alfars-persistence::legacy (Policy-Quarantined · Allowlisted · Zero Core Back-Edges)"]
        leg_rt["legacy::research_transfer (distributed · warehouse · audit)"]
        leg_wp["legacy::worker_protocol (distributed)"]
        leg_lc["legacy::lab_compat (lab · audit)"]
    end

    subgraph L0A["L0a · alfars-core (Sole Workspace Dependency)"]
        core_l0["alfars-core (codec · ids · time · provenance)"]
    end

    LEGACY --> CORE
    CORE --> L0A
```

### 4. Cross-Workspace Physical Primitive Absorption & L1 Sibling Boundary

| Priority | Source Locations Absorbed / Wired | Target Domain in `alfars-persistence` | Convergence Outcome |
|---|---|---|---|
| **P0 (Stage 2)** | `alfars-strat/src/model/scratch.rs` (183 LOC) | `fs::scratch` | `alfars-strat` drops `rustix` and `tempfile` |
| **P0 (Stage 2)** | `alfars-mine/src/llm.rs`, `alfars-distributed/src/worker.rs`, `windows_worker_fs::open_credential` | `fs::credential` | `alfars-mine` drops `rustix` |
| **P0 (Stage 2)** | `alfars-expr/src/{corpus.rs, bulk.rs}` Linux `rustix` FS/`flock`/`statvfs`/noreplace | `fs::unix` + `atomic` | `alfars-expr` drops `rustix` |
| **P0 (Stage 2)** | `alfars-warehouse/src/factor_warehouse_windows.rs` (2,110 LOC; warehouse retains thin `parquet::ChunkReader` adapter only) | `fs::windows` | `alfars-warehouse` drops `winsafe` |
| **P0 (Stage 2)** | `alfars-warehouse` stale temp reclamation (`cleanup_maintenance_attempts_nofollow`, `reconcile_reserved_temp_at`) | `atomic` (stale `.tmp`/`.partial-*` cleanup) | Unified crash-residual cleanup with zero business policy in L1 |
| **P1 (Stage 3)** | `alfars-lab/src/factor_cache.rs` (`lz4::block`) + `alfars-cli/src/ingest/tushare/client.rs` (`lz4::EncoderBuilder`) | `compress` + `atomic` | **`alfars-lab` and `alfars-cli` drop production `lz4`**; `lz4` becomes exclusive to `alfars-persistence` |
| **P1 (Stage 3)** | 5 hand-rolled atomic writes / staging dirs (`alfars-lab/{declarative_warehouse, trial_ledger, factor_cache, research_stage_cache}.rs` + `alfars-cli/src/ingest/tushare/client.rs`) | `atomic` | Unified fsync + rollback durability across L3/L4 |
| **P1 (Stage 3)** | Direct `rustix` FS/lock/atomic-publish calls in `alfars-warehouse/{storage, factor_warehouse_checkpoint}.rs`, `alfars-distributed/{golden4_operator, golden4_worker}.rs`, `alfars-lab/research_bundle_transport.rs` | `fs::unix` + `atomic` | `warehouse`, `distributed`, and `lab` drop `rustix`; `alfars-lab` drops dead `flate2` and misplaced production `tempfile` |
| **P1 (Stage 3)** | Real L3 append-only durability consumers (`alfars-audit` audit-trail persistence and/or `alfars-lab::trial_ledger`) + L3 reachable-set sweep callers | `wal` & `blob` (physical Sweep) | End-to-end crash-recovery, hash-chain tamper detection, and policy/mechanism-separated CAS reclamation |
| **Reserved (Post-`alfars-data::legacy` Exit)** | `alfars-data/src/legacy/execution/account_market.rs` (`read_regular_nofollow`) & `alfars-data/src/legacy/research/lake_lock.rs` (`FetchLock`/`FetchLocks`) | Landing surfaces pre-provided at `fs::read_regular_nofollow` & `atomic::lock` | **Never breaks `alfars-data ⊥ alfars-persistence`**; switched only when `alfars-data::legacy` exits L1, allowing `alfars-data` to shed `cap-std`, `cap-fs-ext`, and `rustix` |

**Mechanical Dependency Lock (Stage 3 `tools/policy.toml`)**:
- `lz4` allowlist locked exclusively to `["alfars-persistence"]` (converged from L3 `alfars-lab` + L4 `alfars-cli`).
- `rustix` allowlist converged from 8 crates to strictly `["alfars-persistence", "alfars-data"]` (dropping to `["alfars-persistence"]` once `alfars-data::legacy` exits L1).
- `winsafe` allowlist locked to `["alfars-persistence", "alfars-distributed"]` (where `alfars-distributed` retains host hardware telemetry only).
- `independent_siblings = [["alfars-data", "alfars-persistence"]]` remains bidirectionally enforced without exception.

### 5. Explicitly Rejected Absorption (Negative Boundaries)

The following remain strictly outside `alfars-persistence`:

- **Container, archive & columnar format crates (`zip`, `crc32fast`, `flate2`, `arrow`, `parquet`, `datafusion`)**: Multi-file container formats stay with their domain owners (Stored-ZIP research bundles in L3 `alfars-lab`, one-off lake migration unpacking in L4 `alfars-cli`, Parquet columnar encoding in L1 `alfars-data`).
- **GC retention policies**: Version reachability graphs, pinning rules, and retention-window calendars stay in L3 (`alfars-warehouse`, `alfars-lab`), never inside L1.
- **`alfars-data` Data-Plane I/O & frozen disk caches**: `io.rs`, `assemble.rs`, `clickhouse.rs`, `tushare/hive.rs`, `store.rs`.
- **`alfars-distributed` `winsafe` host hardware telemetry**: System inventory, not persistence.
- **`alfars-warehouse` Parquet `ChunkReader` and `FactorValueManifest` domain protocols**.
- **Unconsumed placeholder domains**: No standalone `gc/` top-level shell and no speculative `cache/`, `chunk/`, `config/`, or `experiment/` domains.

### 6. Non-Negotiable Structural Invariants

1. **Strict Internal Unidirectional DAG**: `error` ← `{fs, compress}` ← `atomic` ← `{blob, checkpoint, wal}`. `fs ⊥ compress` (independent base support leaves), `blob ⊥ checkpoint ⊥ wal` (independent top-level durability engines), and zero `core → legacy/` back-edges.
2. **L0a-Only & Container-Format-Agnostic Root**: `alfars-persistence` depends solely on L0a `alfars-core` — exclusively encapsulating `lz4` for byte-level compression while maintaining zero `alfars-contracts`, `alfars-data`, `arrow`, `parquet`, `datafusion`, `tokio`, `zip`, `crc32fast`, or `flate2`.
3. **One-Way Policy-Guarded Legacy Quarantine**: `legacy/{research_transfer, worker_protocol, lab_compat}` may depend on core domains only, may never write inherent `impl` blocks for core types, and is gated by per-crate allowlists in `tools/policy.toml`.
4. **L1 Independent Siblings Preserved**: `alfars-data ⊥ alfars-persistence` is never bridged for legacy convenience.
5. **Zero Unconsumed Shells & Panic-Safe Core**: Every domain has concrete workspace consumers; `#![forbid(unsafe_code)]`, zero production `expect()`/`unwrap()`, zero `#[allow(dead_code)]`, bounded decompression against memory exhaustion, and fail-closed lock-poison handling across core modules.

## Alternatives Rejected

- **Leaving direct `lz4` dependencies scattered across L3 `alfars-lab` and L4 `alfars-cli`**: Violates the workspace's heavy/C-FFI isolation policy (`lz4` pulls native `lz4-sys` C compilation), forces upper layers to couple directly to a concrete compression crate, and duplicates ad-hoc decompression bounds checks. Isolating `lz4` exclusively inside `alfars-persistence::compress` keeps upper layers decoupled from concrete compression crates and guarantees uniform decompression-bomb protection.
- **Absorbing container/archive formats (`zip`, `flate2`, Parquet) into `alfars-persistence` alongside `lz4`**: Conflates pure byte-level compression with domain container/columnar protocols. Stored-ZIP bundle layouts (`alfars-lab`), one-off migration archives (`alfars-cli`), and Parquet columnar compression (`alfars-data`) are format-level concerns that must remain outside L1 Control-Plane durability.
- **Creating a standalone top-level `gc/` domain or retaining the old in-memory `gc.rs`**: The old 185 LOC `gc.rs` hardcoded `Timestamp(1)`, `stale_tmp = 0`, and upper-layer `GoldenBaseline`/`TestFixture` types. Separating Policy (L3) from Mechanism (L1) places stale `.tmp`/`.partial-*` reclamation directly in `atomic` and unreachable CAS object sweeping directly in `blob`, avoiding an artificial extra domain with split ownership.
- **Deferring `wal` indefinitely vs. keeping `event_log.rs` as an in-memory `Vec`**: Leaving `event_log.rs` as a 123 LOC in-memory stub perpetuates documentation drift while `alfars-audit` and `alfars-lab::trial_ledger` genuinely benefit from a real physical append-only hash-chained log with crash tail-truncation recovery. Building `wal` in Stage 2 and wiring verified L3 consumers in Stage 3 delivers a real engine without creating an empty shell.
- **Fabricating speculative `cache/`, `chunk/`, `config/`, or `experiment/` placeholder domains**: Unlike `wal` and `compress`, none of these four have active workspace consumers requiring L1 persistence ownership; deleting the dead prototypes keeps the surface honest.
- **Breaking `alfars-data ⊥ alfars-persistence` to absorb `alfars-data::legacy::{account_market, lake_lock}` immediately**: Re-introduces cross-plane L1 coupling solely for quarantined legacy modules already slated to exit `alfars-data`. Providing clean landing surfaces (`fs::read_regular_nofollow`, `atomic::lock`) preserves L1 plane orthogonality with zero rework.
- **Maintaining backwards wire-format compatibility for the 14 zombie `StoreState` fields**: Preserves ~1,360 LOC of dead serialization machinery in a pre-release workspace for fields with zero production readers.
- **Keeping `alfars-contracts` attached to `alfars-persistence`**: Breaks physical-plane domain neutrality for one dead DTO (`ExecutionSnapshot`) and a 12-line `From<WarehouseIdError>` adapter belonging in `alfars-warehouse`.

## Staged Migration Plan

Execution is split into three incremental stages, keeping `make check` and `make test` green at every stage boundary:

| Stage | Scope | Entry Criteria | Exit Criteria |
|---|---|---|---|
| **Stage 1: Prune, Quarantine & Decouple** | Delete 6 zero-caller prototype modules (`artifact`, `cache`, `chunk`, `config`, fake `gc.rs`, `keys`) + `experiment.rs` (after direct-cutting `alfars-lab::code_git_hash` to `alfars_core::provenance::git_hash`); prune dead items in `checkpoint`/`exchange`/`event_log`; strip 14 zombie `StoreState` fields & ~1,360 LOC `research_local` serialization to lean checkpoint-only wire format; isolate `legacy/{research_transfer, worker_protocol, lab_compat}`; drop `alfars-contracts` dep (move `From<WarehouseIdError>` to `alfars-warehouse`, scrub `"factor warehouse"` error wording); clear 5 `expect()`, 2 `#[allow(dead_code)]`, 1 `PoisonError::into_inner`; add `tools/policy.toml` legacy quarantine & no-inherent-impl guards. | ADR-009 Stage 0 architecture docs ratified; baseline `make check` and `make test` green. | `alfars-persistence` has zero `alfars-contracts` dep, zero dead prototype modules, zero production `expect()`/`#[allow(dead_code)]`/`PoisonError::into_inner`, policy-guarded `legacy/` allowlists passing `check_policy.py`, and full `make check` + `make test` green. |
| **Stage 2: Core DAG Restructure, `compress` / Physical WAL & Sweep, & P0 Absorption** | Reorganize core into Rust 2024 zero-`mod.rs` DAG (`error` ← `{fs, compress}` ← `atomic` ← `{blob, checkpoint, wal}`); build `compress` (block compress, bounded decompress, streaming compress/decompress encapsulating `lz4`), physical stale `.tmp`/`.partial-*` cleanup in `atomic` (absorbing `alfars-warehouse`'s `cleanup_maintenance_attempts_nofollow` and `reconcile_reserved_temp_at`), physical Mark-and-Sweep Sweep executor in `blob`, and real physical hash-chained append-only `wal`; absorb P0 physical primitives from `alfars-strat/src/model/scratch.rs`, `alfars-mine/src/llm.rs` + `alfars-distributed/src/worker.rs` + `windows_worker_fs::open_credential`, `alfars-expr/src/{corpus,bulk}.rs`, and `alfars-warehouse/src/factor_warehouse_windows.rs` (retaining thin `parquet::ChunkReader` adapter in warehouse). | Stage 1 merged and green; core API and `compress`/WAL/sweep specifications approved. | Acyclic DAG verified (`fs ⊥ compress`, `blob ⊥ checkpoint ⊥ wal`, zero `core → legacy`); `rustix` removed from `strat`, `mine`, and `expr`; `tempfile` removed from `strat`; `winsafe` removed from `warehouse`; unit, bounded-decompression, and crash-recovery tests green for `compress`, `atomic` cleanup, `blob` sweep, and `wal`; `make check` + `make test` green. |
| **Stage 3: P1 Absorption (`lz4`/Atomic/`rustix`), L3 WAL/Sweep Integration, Policy Lock & Cleanup** | Migrate `alfars-lab/src/factor_cache.rs` (`lz4::block`) and `alfars-cli/src/ingest/tushare/client.rs` (`lz4::EncoderBuilder`) to `alfars-persistence::compress` + `atomic` and remove production `lz4` from `alfars-lab` and `alfars-cli`; migrate 5 hand-rolled atomic writes/staging dirs (`alfars-lab` × 4, `alfars-cli` × 1) to `atomic`; migrate direct `rustix` FS/lock/atomic-publish calls in `alfars-warehouse`, `alfars-distributed`, and `alfars-lab` to `fs::unix` + `atomic`; wire real L3 consumers (`alfars-audit` audit-trail durability and/or `alfars-lab::trial_ledger`) onto `wal` with end-to-end crash-recovery and tamper-detection contract tests, and wire L3 retention callers onto `blob` sweep; lock `tools/policy.toml` allowlists (`lz4 = ["alfars-persistence"]`, `rustix = ["alfars-persistence", "alfars-data"]`, `winsafe = ["alfars-persistence", "alfars-distributed"]`); prune dead `flate2` and misplaced production `tempfile` from `alfars-lab`; close ADR-009 status to Implemented. | Stage 2 merged and green. | `lz4` strictly isolated to `alfars-persistence` (`alfars-lab` & `alfars-cli` zero production `lz4`); zero `rustix` in L2/L3/L4 crates (only `alfars-persistence` + quarantined `alfars-data::legacy`); `wal` and `blob` sweep verified end-to-end through active L3 consumers; `tools/policy.toml` locks `lz4`, `rustix`, and `winsafe` mechanically; `alfars-lab` freed of `flate2` and production `tempfile`; `make check` + `make test` + `make demo` green. |

## Consequences

- **Benefits**:
  - Replaces documentation drift with an honest, complete Control-Plane architecture (`error` ← `{fs, compress}` ← `atomic` ← `{blob, checkpoint, wal}`) rooted strictly on L0a `alfars-core` and strictly container-format agnostic (zero `zip`/`crc32fast`/`flate2`/`arrow`/`parquet`/`tokio`).
  - Isolates C-FFI `lz4` (`lz4-sys`) exclusively inside L1 `alfars-persistence::compress`, removing direct `lz4` dependencies from L3 `alfars-lab` and L4 `alfars-cli` while enforcing uniform bounded-memory decompression safety.
  - Delivers real crash-safe physical reclamation (`atomic` stale-temp cleanup + `blob` CAS sweep) and a real append-only hash-chained `wal` backed by active L3 consumers, while shedding ~2.8k+ LOC of dead in-memory prototypes and zombie serialization inside `alfars-persistence` plus ~2.1k LOC of duplicated NTFS code out of `alfars-warehouse`.
  - Converges `rustix` from **8 crates** down to **2** (and **1** once `alfars-data::legacy` exits), removes `winsafe` from `alfars-warehouse`, and unifies 5+ inconsistent atomic-write implementations onto a single audited `atomic` layer.
  - Eliminates cross-plane contamination (`alfars-contracts` coupling, L3 media/worker protocols, GC business policies, and `"factor warehouse"` error strings) via compiler- and policy-enforced boundaries.
- **Trade-offs & Risks**:
  - **Pre-release wire format break in `LocalFile` snapshots**: Dropping the 14 zombie `StoreState` fields invalidated legacy local checkpoint files written under the old schema; acceptable pre-release because no external consumer depended on dead sections, and local test/dev artifacts regenerate deterministically under `ALFARS-CKPT-V2`.
  - **Native `lz4-sys` C build inside L1**: Consolidating `lz4` into `alfars-persistence` concentrates the native C build into a single crate rather than spreading it across L3/L4, keeping the workspace compile graph smaller; L0 crates and `alfars-data` remain completely unaffected because `alfars-data ⊥ alfars-persistence`.
  - **WAL durability & crash-recovery testing rigor**: Verified through both unit tests (`wal.rs`) and end-to-end L3 integration tests (`crates/alfars-audit/tests/wal_audit_durability.rs` and `crates/alfars-persistence/tests/control_plane_contracts.rs`) covering torn-tail truncation recovery, strict-mode fail-closed rejection, interior 1-bit tamper rejection across all modes, and concurrent writer lock contention (`Busy`).
  - **Cross-platform verification during `fs::windows` consolidation**: Verified via `x86_64-pc-windows-msvc` cross-target `rustc` checks (0 errors / 0 warnings on `alfars-persistence` lib & tests) preserving CR-183a bounded execution path accounting and protected DACL invariants.
  - **Deferred retirement of `alfars-data::legacy` OS FS deps**: Preserving `alfars-data ⊥ alfars-persistence` intentionally leaves `rustix`/`cap-std`/`cap-fs-ext` inside `alfars-data::legacy` until those legacy execution/research modules move out of L1; tracked as an explicit policy allowlist in `tools/policy.toml` rather than hidden via a sibling dependency edge.

## Final Verification & Outcome Metrics (Stages 1–3 Complete)

All three migration stages (Stage 1 Prune/Quarantine/Decouple, Stage 2a Core DAG + `compress`/WAL/Sweep, Stage 2b P0 Absorption, Stage 3a P1 Absorption & Policy Lock, and Stage 3b Real L3 WAL/Sweep Integration & Cross-Module Contract Tests) are complete and verified green.

| Metric | Stage 0 Baseline (Pre-ADR-009) | Stage 3b Final (Implemented) | Outcome / Verification |
|---|---|---|---|
| `crates/alfars-persistence/src` Total Size | `13,544 LOC` (17 files; flat root with 7 dead in-memory prototypes + 14 zombie `StoreState` fields + misplaced L3 protocols) | **`19,103 LOC` (20 files)** — **Core: `15,632 LOC` (16 files)** ∥ **Quarantined `legacy/`: `3,471 LOC` (4 files)** | Net `-3,009 LOC` dead/zombie code pruned in Stage 1, then absorbed cross-workspace OS FS (`fs/unix.rs`, `fs/windows/storage.rs`, `credential.rs`, `scratch.rs`), exclusive `compress`, `atomic`, `blob`, and `wal` while shedding `-1,635+ LOC` across L2/L3/L4 callers |
| Core Internal Topology & Layout | Flat modules; no real on-disk WAL, no CAS sweep, no `lz4` encapsulation | **Strict acyclic Rust 2024 DAG**: `error` ← `{fs, compress}` ← `atomic` ← `{blob, checkpoint, wal}` (`fs ⊥ compress`, `blob ⊥ checkpoint ⊥ wal`, `0` `core → legacy/` back-edges) | `0` `mod.rs`, `0` `pub use ...::*`, `#![forbid(unsafe_code)]`, `28` core types guarded by `legacy_forbid_inherent_impls` |
| Workspace Production `rustix` Crates | **8 crates** (`persistence`, `data`, `expr`, `strat`, `mine`, `distributed`, `lab`, `warehouse`) | **2 crates** (`alfars-persistence`, `alfars-data` legacy only) — **`-75%`** | All `426` L3 calls (`lab`/`distributed`/`warehouse`) + all L2/L3 calls (`strat`/`mine`/`expr`) converged to zero-leak `fs::unix`; locked in `tools/policy.toml` |
| Workspace Production `lz4` Crates | **2 upper-layer crates** (`alfars-lab`, `alfars-cli`; peak **3** during Stage 2 migration) | **1 crate** (**`alfars-persistence` exclusive**) | `alfars-lab` (`factor_cache`) & `alfars-cli` (`tushare/client`) migrated to `compress` with bounded-memory anti-bomb decoding; locked `lz4 = ["alfars-persistence"]` |
| Workspace Production `winsafe` Crates | **3 crates** (`persistence`, `warehouse`, `distributed`) | **2 crates** (`alfars-persistence`, `alfars-distributed` hardware telemetry only) | `alfars-warehouse` stripped of `winsafe` via `fs::windows::storage` & `windows_wide_string_size_bytes()`; locked in `tools/policy.toml` |
| L0b `alfars-contracts` in `alfars-persistence` | Coupled (`ExecutionSnapshot` + `From<WarehouseIdError>`) + 10 hardcoded `"factor warehouse"` strings | **Removed (`0` L0b deps)** — strictly L0a `alfars-core` sole workspace dep | `0` `"factor warehouse"` wording; zero `arrow`/`parquet`/`datafusion`/`tokio`/`zip`/`crc32fast`/`flate2`/`alfars-data` |
| `alfars-lab` Dependency Cleanup | Direct `lz4`, `rustix`, dead `flate2`, misplaced production `tempfile` | **All 4 removed** from `[dependencies]` (`tempfile` dev-only, `flate2` `0` workspace-wide) | Verified via `Cargo.toml` audit and cross-crate `test-support` builds |
| Production Safety Hygiene (`alfars-persistence`) | `5` `expect()`, `2` `#[allow(dead_code)]`, `1` `PoisonError::into_inner` | **`0` `unwrap()`, `0` `expect()`, `0` `#[allow(dead_code)]`, `0` `PoisonError::into_inner`** | Enforced via `#![forbid(unsafe_code)]`, `#![cfg_attr(not(test), deny(clippy::unwrap_used))]`, and `tools/check_policy.py` |
| Real L3 Consumers & End-to-End Contract Tests | `0` real WAL consumers; `0` real CAS sweep consumers | **`alfars-audit::wal_log::AuditWalLog`** → L1 `WalStore` (`wal_audit_durability.rs`, 4 tests); **`alfars-warehouse::retention::BlobRetentionPolicy`** → L1 `BlobStore::sweep_unreferenced` (`blob_retention_sweep.rs`, 3 tests); L1 cross-module contracts (`control_plane_contracts.rs`, 3 tests) | Policy vs. Mechanism separation verified end-to-end (zero `std::fs` in L3 `wal_log`/`retention`, zero retention policy or business DTOs in L1) |
| Full Automated Verification Gates | Baseline: `make check` + `make test` (43 suites / 315 Rust + 41 Python) | **`make check`**: PASS (fmt, 15+1 crate clippy `-D warnings`, ruff, cargo-deny, `tools/check_policy.py` **4/4 PASS** across 21 crates / 19 heavy deps / 6 legacy rules, workspace + benches check)<br>**`make test`**: PASS (**47 Rust suites / 380 passed / 0 failed**, incl. `alfars-persistence` 55 lib + 3 integration, `alfars-audit` 18 lib + 4 WAL integration, `alfars-warehouse` 7 integration; **41 Python tests passed**)<br>**`make demo`**: PASS (3/3 synthetic examples; causality audit `Passed: True, max_diff=0.000e+00`) | 100% green across Rust, Python, policy guards, and offline showcase |
