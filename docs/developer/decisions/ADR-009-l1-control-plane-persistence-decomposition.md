# ADR-009: First-Principles L1 Control-Plane Persistence Decomposition (`alfars-persistence`), Cross-Workspace OS FS Convergence & Legacy Quarantine

Status: Accepted (Architecture Ratified; Implementation Stages 1–3 Pending; amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md), and [ADR-007](ADR-007-l0-core-contracts-decomposition.md))

## Problem

After [ADR-007](ADR-007-l0-core-contracts-decomposition.md) decomposed L0 into three pure crates and [ADR-008](ADR-008-l1-data-plane-decomposition.md) decomposed L1 Data-Plane (`alfars-data`) while locking bidirectional `independent_siblings = [["alfars-data", "alfars-persistence"]]` in `tools/policy.toml`, a first-principles audit of L1 Control-Plane (`alfars-persistence`) and OS filesystem usage across the 21-crate workspace reveals three structural defects:

1. **Severe documentation drift vs. code reality**:
   - Existing `crates/alfars-persistence/src/` totals **17 files / 13,544 LOC** with `#![forbid(unsafe_code)]`, `0` `mod.rs`, `0` `pub use ...::*`, and zero `arrow`, `parquet`, `datafusion`, `tokio`, `lz4`, or `alfars-data`.
   - Living architecture docs previously credited `alfars-persistence` with a hash-chained WAL, on-disk garbage collection, disk caching, chunked storage, experiment tracking, and `lz4` compression. Code inspection shows those capabilities were either unbuilt or pure in-memory stubs:
     - **No real on-disk WAL exists**: `event_log.rs` is a **123 LOC** in-memory `Vec` with **0 external writes** across the entire workspace.
     - **No real on-disk GC, Cache, Chunk, Artifact, Config, or Experiment store exists**: 6 entire modules (`artifact`, `cache`, `chunk`, `config`, `gc`, `keys`) totaling **1,128 LOC** are pure in-memory prototypes with **0 external callers** (e.g., `gc.rs` is a **185 LOC** mock hardcoding `Timestamp(1)`, `stale_tmp = 0`, and upper-layer `GoldenBaseline`/`TestFixture` types); `experiment.rs` (**344 LOC**) has **0 external callers** apart from a single forwarding call of `code_git_hash()` to `alfars_core::provenance::git_hash()`.
     - **No `lz4` dependency exists** in `alfars-persistence`.
2. **Internal imbalance, domain-layer inversion, and safety smells**:
   - `research_local.rs` (**3,525 LOC**) devotes **~1,360 LOC** to serializing **14 zero-caller zombie fields** on `StoreState`.
   - `research_transfer.rs` (**1,385 LOC**) couples content-addressed SHA-256 disk storage with L3 distributed media-type and coordinator-authority DTOs (`ResearchTransferMediaType`, `ResearchCoordinatorAuthorityId`, `ResearchCoordinatorJournalId`, `ResearchCoordinatorAuthorityBinding`, `ResearchCoordinatorAuthorityBindingInput`).
   - `windows_worker_fs.rs` (**4,593 LOC**) couples pure physical NTFS/DACL/handle primitives with L3 worker provisioning protocols (`provision_worker_credential` with 43-byte base64url + `"credential"` filename, `seal_worker_root`, `inspect_pe_shape`).
   - `alfars-persistence` depends on L0b `alfars-contracts` solely because of one 0-caller DTO (`exchange::ExecutionSnapshot` referencing `Fill`) and a 12-line `From<WarehouseIdError>` impl in `error.rs` (whose `Display` strings also hardcode misplaced `"factor warehouse ..."` wording).
   - Production code retains **5** `expect()` calls, **2** `#[allow(dead_code)]` attributes, and **1** `PoisonError::into_inner` recovery.
3. **Cross-workspace fragmentation of physical persistence primitives**:
   - While Windows secure filesystem primitives were partially consolidated in `alfars-persistence`, Unix `rustix` filesystem primitives remain diffused across **8 crates** (`alfars-persistence`, `alfars-data`, `alfars-expr`, `alfars-strat`, `alfars-mine`, `alfars-distributed`, `alfars-lab`, `alfars-warehouse`).
   - Hand-rolled atomic file writes, temporary staging directories, and crash-residual temp-file cleanups (such as `cleanup_maintenance_attempts_nofollow` and `reconcile_reserved_temp_at` in `alfars-warehouse`) are scattered across **5+ call sites** (`alfars-lab`, `alfars-warehouse`, `alfars-cli`) with uneven fsync and rollback guarantees.
   - **2,110 LOC** of physical NTFS filesystem primitives remain stranded in L3 `alfars-warehouse/src/factor_warehouse_windows.rs`.

## Decision

Decompose L1 `alfars-persistence` into a **lean, domain-neutral, compression-agnostic 5-Domain Control-Plane State Durability & OS Atomic FS Primitives** crate (`error` ← `fs` ← `atomic` ← `{blob, checkpoint, wal}` + policy-quarantined `legacy/`), deleting all dead in-memory prototypes, building real physical stale-temp cleanup, CAS sweep, and hash-chained WAL primitives backed by verified L3 consumers, decoupling L0b `alfars-contracts`, and converging cross-workspace OS FS primitives while strictly preserving `alfars-data ⊥ alfars-persistence`.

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

### 2. Target 5-Domain Control-Plane Core (+ `error` Foundation Leaf)

All core modules follow Rust 2024 Edition layout (`foo.rs` + `foo/*.rs`, zero `mod.rs`, zero `pub use ...::*`, `#![forbid(unsafe_code)]`, zero speculative placeholder domains):

- **Domain 0 (`error`)**: Pure physical storage and OS filesystem error foundation (zero `alfars-contracts`, zero domain-specific wording).
- **Domain 1 (`fs`)**: Cross-platform OS secure filesystem foundation:
  - `fs::unix` (`#[cfg(unix)]`, `rustix`): descriptor-anchored directory traversal, `openat(O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC)`, `fstat`/`fstatfs` rejecting network and virtual filesystems, `unlinkat`, `fsync`, `statvfs`, and `flock` primitives.
  - `fs::windows` (`#[cfg(any(windows, test))]`, `cap-std`/`cap-fs-ext`/`winsafe`/`windows-permissions`/`zeroize`): pure physical NTFS volume verification, stable directory/file handles, CR-183a bounded execution path checks, and protected DACLs (consolidating pure physical primitives from `windows_worker_fs` and `alfars-warehouse/src/factor_warehouse_windows.rs`).
  - Unified cross-platform primitives: `sync_directory`, `rename_no_replace`, `free_bytes`, `read_regular_nofollow`, `fs::credential` (unified read-only secret credential open), and `fs::scratch` (path-hijack-resistant anonymous sandbox temp directories absorbed from `alfars-strat/src/model/scratch.rs`).
- **Domain 2 (`atomic`)**: Cross-platform atomic publication, process locking, and crash-residual temp/staging cleanup (depends strictly on `fs` + `error`):
  - `write_bytes_atomic` (temp file + `sync_all` + cross-platform atomic replace with Windows rollback + parent directory `fsync`).
  - `publish_bytes_no_replace` (exclusive create + `sync_all` + non-replacing publish + parent directory `fsync`).
  - `AtomicStageDir` (`.partial-{uuid}` staging directory + digest completion marker + `sync_all` + atomic directory publication).
  - `lock` (cross-platform shared/exclusive file locks and sorted, deduplicated deadlock-free `FileLockSet`).
  - **Physical stale-temp / staging cleanup** (safe no-follow reclamation of crash-residual `.tmp` and `.partial-*` artifacts, directly absorbing and replacing `alfars-warehouse`'s `cleanup_maintenance_attempts_nofollow` and `reconcile_reserved_temp_at`).
- **Domain 3 (`blob`)**: Content-addressed immutable SHA-256 on-disk object store + **Mark-and-Sweep physical Sweep executor** (depends strictly on `atomic` + `fs` + `error`):
  - Extracted from the physical core of `research_transfer.rs` and `alfars-warehouse/src/storage.rs::promote_immutable`, with zero business media types or governance semantics.
  - Provides the physical **Sweep** executor for Mark-and-Sweep garbage collection: accepts a caller-supplied set of reachable digests and safely traverses and `unlinkat`s unreachable on-disk objects, keeping all retention policies strictly in L3.
- **Domain 4 (`checkpoint`)**: Memory-budgeted atomic KV / snapshot transaction store (depends strictly on `atomic` + `fs` + `error`), unifying trimmed `checkpoint.rs` and `research_local.rs` across `Memory` and `LocalFile` backends for active `checkpoints` only.
- **Domain 5 (`wal`)**: Pure physical append-only hash-chained byte-frame log (depends strictly on `atomic` + `fs` + `error`):
  - Provides durable byte-frame appending, SHA-256 hash-chain tamper verification, `fsync` durability guarantees, crash tail-truncation recovery, and sequential/offset replay with zero business event DTO coupling.
  - Built in Stage 2 and wired in Stage 3 to real L3 consumers (such as `alfars-audit` audit-trail persistence and/or `alfars-lab::trial_ledger`) with end-to-end crash-recovery and tamper-detection contract tests so `wal` is never an unconsumed shell.

### 3. Physical GC Policy vs. Mechanism Split & Compression-Agnostic Boundary

- **GC Policy vs. Mechanism (No Standalone `gc/` Top-Level Shell)**:
  - **Retention Policy → L3 (`alfars-warehouse`, `alfars-lab`)**: Deciding which versions/digests are reachable, which baselines are pinned, and what retention window applies.
  - **Physical Reclamation Mechanism → L1 `alfars-persistence`**: Naturally co-located with the owning physical domains — stale crash-residual `.tmp` / `.partial-*` cleanup lives in `atomic` (backed by `fs`), and unreachable CAS object sweeping lives in `blob`. No redundant top-level `gc/` domain is introduced.
- **Compression-Agnostic L1 (`zero lz4 / flate2 / zip / zstd`)**:
  - `alfars-persistence` persists opaque bytes and maintains **zero compression or archive codec dependencies**. Compression is chosen strictly by each data/file format owner (Parquet uses Zstd/Snappy, Stored-ZIP research bundles use Deflate in `alfars-lab`, `.afac` caches and Tushare raw archives use LZ4 in `alfars-lab` / `alfars-cli`).

### Target Topology

```mermaid
flowchart TB
    subgraph CORE["L1 Core · alfars-persistence (5-Domain Rust 2024 DAG · Zero mod.rs · Zero pub use * · Zero alfars-contracts · Compression-Agnostic)"]
        err["Domain 0 · error (Pure Physical Storage & FS Error Leaf)"]
        fs["Domain 1 · fs (fs::unix · fs::windows · sync_directory · rename_no_replace · free_bytes · read_regular_nofollow · fs::credential · fs::scratch)"]
        atomic["Domain 2 · atomic (write_bytes_atomic · publish_bytes_no_replace · AtomicStageDir · lock / FileLockSet · stale .tmp/.partial cleanup)"]
        blob["Domain 3 · blob (Immutable SHA-256 CAS Object Store · Physical Mark-and-Sweep Sweep Executor)"]
        ckpt["Domain 4 · checkpoint (Memory-Budgeted Atomic KV / Snapshot Store: Memory + LocalFile)"]
        wal["Domain 5 · wal (Append-Only Byte-Frame Log · SHA-256 Hash Chain · fsync · Crash Tail Recovery · Replay)"]

        fs --> err
        atomic --> fs
        atomic --> err
        blob --> atomic
        blob --> fs
        blob --> err
        ckpt --> atomic
        ckpt --> fs
        ckpt --> err
        wal --> atomic
        wal --> fs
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
| **P1 (Stage 3)** | 5 hand-rolled atomic writes / staging dirs (`alfars-lab/{declarative_warehouse, trial_ledger, factor_cache, research_stage_cache}.rs` + `alfars-cli/src/ingest/tushare/client.rs`) | `atomic` | Unified fsync + rollback durability across L3/L4 |
| **P1 (Stage 3)** | Direct `rustix` FS/lock/atomic-publish calls in `alfars-warehouse/{storage, factor_warehouse_checkpoint}.rs`, `alfars-distributed/{golden4_operator, golden4_worker}.rs`, `alfars-lab/research_bundle_transport.rs` | `fs::unix` + `atomic` | `warehouse`, `distributed`, and `lab` drop `rustix`; `alfars-lab` drops dead `flate2` and misplaced production `tempfile` |
| **P1 (Stage 3)** | Real L3 append-only durability consumers (`alfars-audit` audit-trail persistence and/or `alfars-lab::trial_ledger`) + L3 reachable-set sweep callers | `wal` & `blob` (physical Sweep) | End-to-end crash-recovery, hash-chain tamper detection, and policy/mechanism-separated CAS reclamation |
| **Reserved (Post-`alfars-data::legacy` Exit)** | `alfars-data/src/legacy/execution/account_market.rs` (`read_regular_nofollow`) & `alfars-data/src/legacy/research/lake_lock.rs` (`FetchLock`/`FetchLocks`) | Landing surfaces pre-provided at `fs::read_regular_nofollow` & `atomic::lock` | **Never breaks `alfars-data ⊥ alfars-persistence`**; switched only when `alfars-data::legacy` exits L1, allowing `alfars-data` to shed `cap-std`, `cap-fs-ext`, and `rustix` |

**Mechanical Dependency Lock (Stage 3 `tools/policy.toml`)**:
- `rustix` allowlist converged from 8 crates to strictly `["alfars-persistence", "alfars-data"]` (dropping to `["alfars-persistence"]` once `alfars-data::legacy` exits L1).
- `winsafe` allowlist locked to `["alfars-persistence", "alfars-distributed"]` (where `alfars-distributed` retains host hardware telemetry only).
- `independent_siblings = [["alfars-data", "alfars-persistence"]]` remains bidirectionally enforced without exception.

### 5. Explicitly Rejected Absorption (Negative Boundaries)

The following remain strictly outside `alfars-persistence`:

- **Compression & archive codecs (`lz4`, `flate2`, `zip`, `zstd`)**: Business and file-format codecs stay with their format owners (`alfars-lab` `.afac` LZ4 and Stored-ZIP/CRC32, `alfars-cli` raw vendor `.lz4`/`.zip`, `alfars-data` Parquet Zstd/Snappy).
- **GC retention policies**: Version reachability graphs, pinning rules, and retention-window calendars stay in L3 (`alfars-warehouse`, `alfars-lab`), never inside L1.
- **`alfars-data` Data-Plane I/O & frozen disk caches**: `io.rs`, `assemble.rs`, `clickhouse.rs`, `tushare/hive.rs`, `store.rs`.
- **`alfars-distributed` `winsafe` host hardware telemetry**: System inventory, not persistence.
- **`alfars-warehouse` Parquet `ChunkReader` and `FactorValueManifest` domain protocols**.
- **Unconsumed placeholder domains**: No standalone `gc/` top-level shell and no speculative `cache/`, `chunk/`, `config/`, or `experiment/` domains.

### 6. Non-Negotiable Structural Invariants

1. **Strict Internal Unidirectional 5-Domain DAG**: `error` ← `fs` ← `atomic` ← `{blob, checkpoint, wal}`. `blob`, `checkpoint`, and `wal` sit as orthogonal top-level engines and must **never** depend on each other; no core domain may import `crate::legacy::*`.
2. **L0a-Only & Compression-Agnostic Root**: `alfars-persistence` depends solely on L0a `alfars-core` — zero `alfars-contracts`, zero `alfars-data`, zero `arrow`, `parquet`, `datafusion`, `tokio`, `lz4`, `flate2`, `zip`, or `zstd`.
3. **One-Way Policy-Guarded Legacy Quarantine**: `legacy/{research_transfer, worker_protocol, lab_compat}` may depend on core domains only, may never write inherent `impl` blocks for core types, and is gated by per-crate allowlists in `tools/policy.toml`.
4. **L1 Independent Siblings Preserved**: `alfars-data ⊥ alfars-persistence` is never bridged for legacy convenience.
5. **Zero Unconsumed Shells & Panic-Safe Core**: Every domain has concrete workspace consumers; `#![forbid(unsafe_code)]`, zero production `expect()`/`unwrap()`, zero `#[allow(dead_code)]`, and fail-closed lock-poison handling across core modules.

## Alternatives Rejected

- **Pulling `lz4` (or `flate2`/`zip`/`zstd`) into L1 `alfars-persistence`**: Violates format-agnostic physical layering. Different workspace formats deliberately choose different codecs (Parquet uses Zstd/Snappy, Stored-ZIP research bundles use Deflate, `.afac` factor caches and Tushare raw archives use LZ4). Embedding any specific codec inside `alfars-persistence` bloats every persistence consumer with unrelated compression dependencies and blurs format ownership; L1 persistence must remain purely byte-oriented.
- **Creating a standalone top-level `gc/` domain or retaining the old in-memory `gc.rs`**: The old 185 LOC `gc.rs` hardcoded `Timestamp(1)`, `stale_tmp = 0`, and upper-layer `GoldenBaseline`/`TestFixture` types. Separating Policy (L3) from Mechanism (L1) places stale `.tmp`/`.partial-*` reclamation directly in `atomic` and unreachable CAS object sweeping directly in `blob`, avoiding an artificial sixth domain with split ownership.
- **Deferring `wal` indefinitely vs. keeping `event_log.rs` as an in-memory `Vec`**: Leaving `event_log.rs` as a 123 LOC in-memory stub perpetuates documentation drift while `alfars-audit` and `alfars-lab::trial_ledger` genuinely benefit from a real physical append-only hash-chained log with crash tail-truncation recovery. Building `wal` as Domain 5 in Stage 2 and wiring verified L3 consumers in Stage 3 delivers a real engine without creating an empty shell.
- **Fabricating speculative `cache/`, `chunk/`, `config/`, or `experiment/` placeholder domains**: Unlike `wal`, none of these four have active workspace consumers requiring L1 persistence ownership; deleting the dead prototypes keeps the surface honest.
- **Breaking `alfars-data ⊥ alfars-persistence` to absorb `alfars-data::legacy::{account_market, lake_lock}` immediately**: Re-introduces cross-plane L1 coupling solely for quarantined legacy modules already slated to exit `alfars-data`. Providing clean landing surfaces (`fs::read_regular_nofollow`, `atomic::lock`) preserves L1 plane orthogonality with zero rework.
- **Maintaining backwards wire-format compatibility for the 14 zombie `StoreState` fields**: Preserves ~1,360 LOC of dead serialization machinery in a pre-release workspace for fields with zero production readers.
- **Keeping `alfars-contracts` attached to `alfars-persistence`**: Breaks physical-plane domain neutrality for one dead DTO (`ExecutionSnapshot`) and a 12-line `From<WarehouseIdError>` adapter belonging in `alfars-warehouse`.

## Staged Migration Plan

Execution is split into three incremental stages, keeping `make check` and `make test` green at every stage boundary:

| Stage | Scope | Entry Criteria | Exit Criteria |
|---|---|---|---|
| **Stage 1: Prune, Quarantine & Decouple** | Delete 6 zero-caller prototype modules (`artifact`, `cache`, `chunk`, `config`, fake `gc.rs`, `keys`) + `experiment.rs` (after direct-cutting `alfars-lab::code_git_hash` to `alfars_core::provenance::git_hash`); prune dead items in `checkpoint`/`exchange`/`event_log`; strip 14 zombie `StoreState` fields & ~1,360 LOC `research_local` serialization to lean checkpoint-only wire format; isolate `legacy/{research_transfer, worker_protocol, lab_compat}`; drop `alfars-contracts` dep (move `From<WarehouseIdError>` to `alfars-warehouse`, scrub `"factor warehouse"` error wording); clear 5 `expect()`, 2 `#[allow(dead_code)]`, 1 `PoisonError::into_inner`; add `tools/policy.toml` legacy quarantine & no-inherent-impl guards. | ADR-009 Stage 0 architecture docs ratified; baseline `make check` and `make test` green. | `alfars-persistence` has zero `alfars-contracts` dep, zero dead prototype modules, zero production `expect()`/`#[allow(dead_code)]`/`PoisonError::into_inner`, policy-guarded `legacy/` allowlists passing `check_policy.py`, and full `make check` + `make test` green. |
| **Stage 2: 5-Domain Restructure, Physical WAL/Sweep & P0 Absorption** | Reorganize core into Rust 2024 zero-`mod.rs` 5-domain DAG (`error` ← `fs` ← `atomic` ← `{blob, checkpoint, wal}`); implement physical stale `.tmp`/`.partial-*` cleanup in `atomic` (absorbing `alfars-warehouse`'s `cleanup_maintenance_attempts_nofollow` and `reconcile_reserved_temp_at`), physical Mark-and-Sweep Sweep executor in `blob`, and real physical hash-chained append-only `wal` domain; absorb P0 physical primitives from `alfars-strat/src/model/scratch.rs`, `alfars-mine/src/llm.rs` + `alfars-distributed/src/worker.rs` + `windows_worker_fs::open_credential`, `alfars-expr/src/{corpus,bulk}.rs`, and `alfars-warehouse/src/factor_warehouse_windows.rs` (retaining thin `parquet::ChunkReader` adapter in warehouse). | Stage 1 merged and green; core API and WAL/sweep specifications approved. | Acyclic 5-domain DAG verified (`blob ⊥ checkpoint ⊥ wal`, zero `core → legacy`); `rustix` removed from `strat`, `mine`, and `expr`; `tempfile` removed from `strat`; `winsafe` removed from `warehouse`; unit & crash-recovery tests green for `atomic` cleanup, `blob` sweep, and `wal`; `make check` + `make test` green. |
| **Stage 3: P1 Absorption, L3 WAL/Sweep Integration, Policy Lock & Cleanup** | Migrate 5 hand-rolled atomic writes/staging dirs (`alfars-lab` × 4, `alfars-cli` × 1) to `atomic`; migrate direct `rustix` FS/lock/atomic-publish calls in `alfars-warehouse`, `alfars-distributed`, and `alfars-lab` to `fs::unix` + `atomic`; wire real L3 consumers (`alfars-audit` audit-trail durability and/or `alfars-lab::trial_ledger`) onto `wal` with end-to-end crash-recovery and tamper-detection contract tests, and wire L3 retention callers onto `blob` sweep; lock `tools/policy.toml` allowlists (`rustix = ["alfars-persistence", "alfars-data"]`, `winsafe = ["alfars-persistence", "alfars-distributed"]`); prune dead `flate2` and misplaced production `tempfile` from `alfars-lab`; close ADR-009 status to Implemented. | Stage 2 merged and green. | Zero `rustix` in L2/L3/L4 crates (only `alfars-persistence` + quarantined `alfars-data::legacy`); `wal` and `blob` sweep verified end-to-end through active L3 consumers; `tools/policy.toml` locks `rustix` and `winsafe` mechanically; `alfars-lab` freed of `flate2` and production `tempfile`; `make check` + `make test` + `make demo` green. |

## Consequences

- **Benefits**:
  - Replaces documentation drift with an honest, complete **5-domain** L1 Control-Plane rooted strictly on L0a `alfars-core` and strictly compression-agnostic (zero `lz4`/`flate2`/`zip`/`zstd`).
  - Delivers real crash-safe physical reclamation (`atomic` stale-temp cleanup + `blob` CAS sweep) and a real append-only hash-chained `wal` backed by active L3 consumers, while shedding ~2.8k+ LOC of dead in-memory prototypes and zombie serialization inside `alfars-persistence` plus ~2.1k LOC of duplicated NTFS code out of `alfars-warehouse`.
  - Converges `rustix` from **8 crates** down to **2** (and **1** once `alfars-data::legacy` exits), removes `winsafe` from `alfars-warehouse`, and unifies 5+ inconsistent atomic-write implementations onto a single audited `atomic` layer.
  - Eliminates cross-plane contamination (`alfars-contracts` coupling, L3 media/worker protocols, GC business policies, and `"factor warehouse"` error strings) via compiler- and policy-enforced boundaries.
- **Trade-offs & Risks**:
  - **Pre-release wire format break in `LocalFile` snapshots**: Dropping the 14 zombie `StoreState` fields invalidates legacy local checkpoint files written under the old schema; acceptable pre-release because no external consumer depends on dead sections, and local test/dev artifacts are regenerated deterministically.
  - **WAL durability & crash-recovery testing rigor**: Introducing a real physical `wal` domain requires explicit torn-write, tail-truncation, and SHA-256 chain-tamper contract tests in Stage 2–3 before L3 consumers rely on it for audit/ledger durability.
  - **Cross-platform verification risk during `fs::windows` consolidation**: Moving ~2.1k LOC of NTFS/handle/DACL code from `alfars-warehouse` into `alfars-persistence::fs::windows` requires preserving `#[cfg(any(windows, test))]` host-side unit tests and Windows CI parity so no CR-183a path-containment or DACL invariant regresses.
  - **Deferred retirement of `alfars-data::legacy` OS FS deps**: Preserving `alfars-data ⊥ alfars-persistence` intentionally leaves `rustix`/`cap-std`/`cap-fs-ext` inside `alfars-data::legacy` until those legacy execution/research modules move out of L1; tracked as an explicit policy allowlist rather than hidden via a sibling dependency edge.
