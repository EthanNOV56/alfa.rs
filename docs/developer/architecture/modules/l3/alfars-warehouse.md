# `alfars-warehouse` Architecture

> Layer: **L3 Business / Passive Research Artifact Registry Plane (`alfars-warehouse`, Depth-1 L3 Crate · Second L3 Crate)** · Governing ADR: [ADR-018](../../../decisions/ADR-018-l3-research-artifact-registry-warehouse-decomposition.md) (**Accepted / Implemented — Stages 1a–3 Complete**)
> Scope: **Implemented architecture & boundaries (ADR-018 Stages 1a–3 Complete)** contrasted against the verified pre-ADR-018 baseline (`5aaf633`). Behavioral specifications live in [`specifications/l3/alfars-warehouse/`](../../../specifications/l3/alfars-warehouse/core-storage-isolation-and-promotion.md) and algorithm design notes live in [`algorithms/l3/alfars-warehouse/`](../../../algorithms/l3/alfars-warehouse/isolation-locking-mark-sweep-and-declarative.md).

## Purpose & Responsibility Boundaries

- **Owns (Implemented — ADR-018 Stages 1a–3)**:
  - **Passive research artifact registry, physical research/production mode isolation, signed closure promotion & admission, L3 Mark-phase blob retention, synchronous Parquet leaf indexing, and passive declarative factor-catalog persistence** at L3 Depth 1:
    - **Pure warehouse contracts & measurement enums (`types`)**: Pure leaf owning warehouse configuration, artifact/batch/head manifests and rows, consolidated `BytesArtifactEncoder`, `WarehouseQuery`, and the `5` lightweight measurement enums (`FalseDiscoveryRateMethod`, `PowerStatus`, `OutOfSampleVerdict`, `AttemptPValue`, `MultipleTestingTrigger`) kept in clean core so L4 `alfars-py` and L3 `alfars-distributed` need zero `alfars_warehouse::legacy` allowlists.
    - **Cross-platform L1 persistence adapter (`fs_adapter`)**: Single authoritative Unix + Windows bridge over clean core L1 [`alfars-persistence`](../l1/alfars-persistence.md) — `Weak`-pruned `std::sync::Mutex` writer locks, `O_NOFOLLOW` lock opens, single unified atomic head writer, atomic `publication-generation.meta`, `renameat_noreplace` immutable promotion, synchronized `format` initialization + empty `staging/<attempt>` cleanup, and L1 `fstatfs_fd`-backed `validate_local_filesystem` (replacing `Command::new("stat")`).
    - **Synchronous Arrow/Parquet codecs (`parquet_io`)**: Read/write codecs for content-addressed artifacts, query-index nodes, batches, and commit logs with zero `tokio`.
    - **Path-copy B-tree query index (`query_index`)**: Persistent copy-on-write B-tree index, cursor codec, and synchronous Parquet leaf reader.
    - **Core registry store & exclusive authority lease (`store`)**: `FactorWarehouseStore`, `FactorWarehouseView`, cluster-agnostic `WarehouseAuthorityLease` (fail-closed `Drop` clearing state *before* releasing OS lock), strict `WarehouseMode::{ResearchRw, ProductionRo}` write guards, and orphan audit helpers.
    - **Ordinary warehouse checkpoints (`checkpoint`)**: `WarehouseCheckpoint`, `WarehouseCheckpointLease`, and `CheckpointDirectory` enforcing fail-closed `ProductionRo` isolation.
    - **Signed artifact-closure promotion & admission (`promotion`)**: Promotes sealed `ArtifactClosure` bundles from `ResearchRw` and admits them into `ProductionRo`, delegating audit verification to Depth-0 L3 [`AuditEngine::verify_artifact_promotion`](alfars-audit.md) and atomic state storage to L1 `CheckpointStore`.
    - **L3 Mark-phase blob retention (`retention`)**: `BlobRetentionPolicy`, `ResearchBlobPin`, and `WarehouseBlobSweepOutcome` determining live artifact references and delegating physical Sweep strictly to L1 [`BlobStore::sweep_unreferenced`](../l1/alfars-persistence.md).
    - **Passive declarative factor catalog (`declarative`, absorbed in Stage 2)**: `DeclarativeFactorWarehouse` JSON registry enforcing `WarehouseMode` read-only/read-write isolation over L1 `write_bytes_atomic`, L0a `Sha256Sink`, and clean core [`alfars-expr`](../l2/alfars-expr.md) / [`alfars-diag`](../l2/alfars-diag.md).
    - **Policy-quarantined legacy modules (`legacy::execution_storage`, `legacy::w2_diag`)**: One-way quarantined surfaces (`["alfars-lab"]` allowlist only, zero `core → legacy` edges, zero crate-root re-exports, zero inherent `impl` blocks for core types inside `legacy/`).
- **Passive Registry Principle**:
  - `alfars-warehouse` stores, indexes, isolates, verifies, promotes, and sweeps research artifacts passively on caller demand; it **never schedules compute jobs, runs multi-stage pipelines, shells out to OS commands, or renders UI**.
- **Does NOT Own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **OS syscalls (`rustix`/`winsafe`), subprocesses, raw atomic temp files, process locks & physical CAS sweep** → owned strictly by L1 [`alfars-persistence`](../l1/alfars-persistence.md); `Command::new("stat")` and direct OS crates are permanently forbidden in `alfars-warehouse`.
  - **Cross-layer governance DTOs (`ArtifactClosure`, `WarehouseMode`, `PromotionReceipt`) & domain IDs** → owned strictly by L0b [`alfars-contracts`](../l0/alfars-contracts.md); canonical JSON codecs & `Sha256Sink` live in L0a [`alfars-core`](../l0/README.md).
  - **Immutable audit logs, hash-chained factor/family lifecycle decision ledgers & promotion audit-binding verification** → owned strictly by Depth-0 L3 [`alfars-audit`](alfars-audit.md).
  - **Distributed coordinator authority wrappers & cluster HTTP dispatch (`FactorWarehouseCoordinatorAuthority`)** → owned strictly by sibling L3 `alfars-distributed` (relocated out of `alfars-warehouse` in Stage 1a over cluster-agnostic `WarehouseAuthorityLease`).
  - **Compute scheduling, declarative test batch execution, `LabWindowGuard`, `trial_ledger`, workspace TOML, static libraries & HTML/Markdown factor boards (`run_declarative_test_batch`, `revise_policy`, `factor_board.rs`, `factor_research.rs`, `factor_library.rs`)** → owned strictly by sibling L3 `alfars-lab`.
  - **Mining admission/caches, L2 compute kernels (`alfars-risk`, etc.), async/HTTP runtimes (`tokio`, `reqwest`) & L4 surfaces (`alfars-py`, `alfars-server`, `alfars-cli`)** → permanently outside `alfars-warehouse`.

## Pre-ADR-018 Baseline vs. Implemented Architecture (ADR-018 Stages 1a–3 Complete)

> **Status**: `ADR-018` is **Accepted / Implemented (Stages 1a–3 Complete)**. The left column records the verified baseline (`crates/alfars-warehouse` at commit `5aaf633`); the right column records the verified final implemented state across completed Stages `1a → 1b → 2 → 3`.

| Dimension | Pre-ADR-018 Baseline (Verified, `5aaf633`) | Implemented Architecture (Verified, ADR-018 Stages 1a–3) |
|---|---|---|
| **Crate Footprint & Monoliths** | `9` `src/` files / **`31,257` LOC** (`23,498` prod + `7,759` unit-test) + `2` `tests/` (`1,037` LOC) = **`32,294` Rust LOC**; `5` giant monoliths (`storage.rs` `15,524`, `diag.rs` `10,304`, `checkpoint` `1,749`, `windows` `1,669`, `diag_streamed` `1,316`); dead shells (`freeze_factor_cohort`, `with_promotion_receipt`, `4` test-only `pub fn`, `local_mine_tests.rs`). | **`17` `src/` files (`35,654` LOC)** across **9 acyclic core domains** (`types`, `fs_adapter/{unix,windows}`, `parquet_io`, `query_index`, `store`, `checkpoint`, `promotion`, `retention`, `declarative`) + **`2` quarantined `legacy/` subtrees** (`execution_storage`, `w2_diag/{streamed,replay}`) + thin `lib.rs` (`85` LOC) + **`4` external suites (`1,988` LOC**: `public_api_contract`, `cross_process_locks`, `blob_retention_sweep`, `promotion_and_isolation`) = **`37,642` Rust LOC**; **`-3,147 LOC` (`-3,030 prod / -117 test`)** net reduction in `alfars-lab` (`Replace-Don't-Append`). |
| **Internal Module Graph** | **2 hidden SCCs** `{storage ↔ checkpoint ↔ windows}` and `{diag ↔ diag_streamed}` via `4` `#[path]`, `3` `pub use *`, and split inherent `impl FactorWarehouseStore`. | **Strict acyclic 9-module Rust 2024 core DAG** (`0` cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` core→legacy back-edges, `0` crate-root legacy re-exports, `LegacyExecutionStorageExt` + **`80`** core nominal types locked in `legacy_forbid_inherent_impls`). |
| **Cargo Dependency Profile** | **`15` prod deps** (incl. `sha2`, `parking_lot`) + **`3` dev deps** (incl. unused `alfars-data[test-support]`, `toml`). | **`13` prod deps** (`sha2` → L0a `Sha256Sink`, `parking_lot` → `std::sync::Mutex`, zero `chrono`) + **`1` dev dep** (`tempfile`); clean core `alfars-persistence` only; `alfars-data` (`PanelWire`) confined strictly to `legacy::w2_diag`. |
| **Legacy Quarantine Hygiene** | Consumes **`4` legacy allowlists** (`research_transfer`, `alfars_data::legacy::research`, `alfars_expr::legacy::factor_warehouse`, `alfars_diag::legacy::factor_evidence`); hosts `FactorWarehouseCoordinatorAuthority` for `alfars-distributed`. | **Double crate-wide exit** (`research_transfer` `2 → 1`; `alfars_data::legacy::research` `9 → 8`); **`0/4` legacy allowlists in core**; `expr`/`diag` legacy strictly inside `legacy::w2_diag`; both `alfars_warehouse::legacy::*` allowlists restricted strictly to `["alfars-lab"]` (`0` allowlists required by `alfars-py` or `alfars-distributed`). |
| **Concurrency, Isolation & Safety Ratchet** | **`10` verified concurrency/TOCTOU/isolation/subprocess defects** (incl. `ProductionRo` bypass, `O_RDWR` read-path open, `Command::new("stat")`, split-brain `Drop`, TOCTOU head race, stale cross-process lock tests); `1` prod `.expect()`, `3` `unreachable!`, `16` bare `#[allow]`, `10` `unused_self`; NOT in `[strict_lint_ratchet]`; `--lib` unit tests unrun in CI. | All **`10/10` defects closed** with regression & real cross-process lock tests (plus Linux VFS RCU `st_nlink == 0` concurrent-replace fix & 6 Windows fixes); `#![forbid(unsafe_code)]` + locked as **`13th / 21` `[strict_lint_ratchet]` crate (7/7 lints — 2nd L3 crate)**; **`138` offline `--lib` tests + `17` integration tests** wired into `Makefile` & CI. |
| **Python Surface & Independent Oracle** | `0` standalone core warehouse Python functions (`promotion`/`retention` lack direct L4 Python callers); audited defects in `crates/alfars-py/src/{factor_warehouse.rs, cluster_warehouse.rs, declarative_warehouse.rs}`; `0` independent oracle. | 3-place synced **`alfars.verify_artifact_closure`**, **`alfars.promote_warehouse_closure`**, and **`alfars.sweep_warehouse_blobs`** (`155` classes, `13` functions, `170` exports, `179` `.pyi` decls); all `17` audited `factor_warehouse.rs`/`cluster_warehouse.rs` classes + `declarative_warehouse.rs` repaired (`__repr__`, docstrings, getters, `8` reasoned `#[allow]`, structural error mapping, zero-clone `__repr__`); stdlib-only **`py-alfars/tests/oracles/warehouse_registry_oracle.py`** + CI-gated **`test_warehouse_core.py`**. |

## Cross-Layer Seam: L3 Depth-1 Passive Registry (`alfars-warehouse` ↔ L0/L1/L2/L3/L4)

`alfars-warehouse` sits at **Depth 1 of Layer 3**: it depends strictly downward on Depth-0 L3 `alfars-audit`, L0 (`alfars-core`, `alfars-contracts`), clean core L1 `alfars-persistence`, clean core L2 `alfars-expr` / `alfars-diag` (for `declarative`), and — strictly inside quarantined `legacy::w2_diag` — L1 `alfars-data::PanelWire` and L2 `expr`/`diag` legacy traits. Higher L3 orchestrators (`alfars-lab`, `alfars-distributed`, `alfars-mine`) and L4 surfaces (`alfars`, `alfars-py`, `alfars-server`, `alfars-cli`) depend downward on `alfars-warehouse`:

```text
[Higher L3 Consumers]                                  [L4 Surfaces]
  alfars-lab         (core + legacy::{w2_diag,          alfars         (pure-Rust facade)
                      execution_storage})               alfars-py      (verify/promote/sweep core fns,
  alfars-distributed (core store + WarehouseAuthorityLease;             repaired warehouse bindings;
                      hosts CoordinatorAuthority; 0 legacy)             0 alfars_warehouse::legacy!)
  alfars-mine        (core store / types; 0 legacy)     alfars-server  (read-only board/artifact view)
                                                        alfars-cli     (diagnostic / inspection CLI)
           │                                                        │
           │ Core registry APIs, promotion, retention,              │ Stateless promotion/sweep &
           │ declarative catalog (legacy strictly lab-only)         │ read-only registry inspection
           ▼                                                        ▼
┌───────────────────────────────────────────────────┐  ┌───────────────────────────────────────────────┐
│ L3 Depth-1 · alfars-warehouse Core (0 Legacy ·    │◄─┤ alfars-warehouse::legacy (Policy-Quarantined) │
│ #![forbid(unsafe_code)] · Zero tokio/reqwest)     │  │  Allowlist: ["alfars-lab"] ONLY               │
│ types · fs_adapter · parquet_io · query_index ·   │  │  • legacy::execution_storage                  │
│ store · checkpoint · promotion · retention ·      │  │      (LegacyExecutionStorageExt trait)        │
│ declarative                                       │  │  • legacy::w2_diag (CR-074 W2 + W3 replay)    │
└──────────┬──────────────┬──────────────┬──────────┘  └──────────┬──────────────────────┬─────────────┘
           │              │              │                        │                      │
           ▼              ▼              ▼                        ▼                      ▼
[L3 Depth-0 audit]  [L1 persistence]  [L0a/L0b + L2 core]   [L2 legacy traits]    [L1 alfars-data]
  AuditEngine         Clean Core Only   Sha256Sink · Codecs   expr::legacy::        Clean Core PanelWire
  verify_artifact_    fs · atomic       ArtifactClosure       factor_warehouse      ONLY (Zero
  promotion           blob · checkpoint WarehouseMode         diag::legacy::        legacy::research!)
  factor_decision     (Zero legacy::*)  Clean expr + diag     factor_evidence
```

## Implemented Core & Quarantine Topology (Rust 2024 Edition — ADR-018)

```mermaid
flowchart TB
    subgraph CORE["L3 Depth-1 · alfars-warehouse Core (Acyclic 9-Module Rust 2024 DAG · 0 Legacy Consumed · #![forbid(unsafe_code)])"]
        typ["types (Config · Manifests · Rows · Batches · Heads · BytesArtifactEncoder · WarehouseQuery · 5 Measurement Enums · Pure Leaf)"]
        fsa["fs_adapter (Unix+Windows L1 Bridge · Weak Mutex Locks · O_NOFOLLOW · Unified Atomic Head · renameat_noreplace · L1 fstatfs_fd)"]
        pio["parquet_io (Sync Arrow/Parquet Codecs for Artifacts · Index Nodes · Batches · Commits)"]
        qix["query_index (Path-Copy B-Tree Query Index · Cursor Codec · Sync Leaf Reader)"]
        sto["store (FactorWarehouseStore · FactorWarehouseView · WarehouseAuthorityLease · WarehouseMode · Orphan Audit)"]
        chk["checkpoint (WarehouseCheckpoint · WarehouseCheckpointLease · CheckpointDirectory · ProductionRo Guard)"]
        pro["promotion (Signed ArtifactClosure Promotion & Admission via AuditEngine::verify_artifact_promotion)"]
        ret["retention (L3 Mark-Phase BlobRetentionPolicy · ResearchBlobPin · WarehouseBlobSweepOutcome)"]
        dec["declarative (Stage 2 Absorbed · Passive DeclarativeFactorWarehouse JSON Registry · WarehouseMode Guard)"]

        fsa --> typ
        pio --> typ
        pio --> fsa
        qix --> typ
        qix --> pio
        sto --> typ
        sto --> fsa
        sto --> pio
        sto --> qix
        chk --> typ
        chk --> fsa
        chk --> sto
        pro --> sto
        ret --> sto
        dec --> typ
    end

    subgraph LEGACY["alfars-warehouse::legacy (Policy-Quarantined · Allowlist: alfars-lab Only · Zero Core Back-Edges · Zero Root Re-Exports)"]
        leg_ex["legacy::execution_storage (CR-183a Bounded-Memory Stack · LegacyExecutionStorageExt)"]
        leg_w2["legacy::w2_diag (CR-074 W2 Statistical Registry + Stage 2 W3 Replay Pagination)"]
    end

    leg_ex --> typ
    leg_ex --> fsa
    leg_ex --> pio
    leg_ex --> sto
    leg_ex --> chk
    leg_w2 --> typ
    leg_w2 --> sto
```

```text
crates/alfars-warehouse/src/         # Implemented Rust 2024 Layout (17 files · 0 mod.rs · 0 pub use * · 0 #[path] · 0 SCCs)
├── lib.rs                           # `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet (13/21 — 2nd L3 crate!), thin caller-backed core facade, zero legacy root re-exports
├── types.rs                         # [Pure Leaf · 0 internal deps] Config, manifests, rows, batches, heads, `BytesArtifactEncoder`, `WarehouseQuery`, 5 measurement enums
├── fs_adapter.rs                    # [→ types, L1 alfars-persistence] Cross-platform L1 bridge, `std::sync::Mutex<HashSet<PathBuf>>` local writer lock guard, unified atomic head/staging helpers
├── fs_adapter/
│   ├── unix.rs                      #   Linux `O_NOFOLLOW`, `openat`/`renameat_noreplace_fd`, unified atomic head writer, L1 19-magic `validate_local_filesystem`
│   └── windows.rs                   #   Windows stable directory handles, NTFS verification, unified atomic head writer
├── parquet_io.rs                    # [→ {types, fs_adapter}] Synchronous Arrow/Parquet codecs for artifacts, query-index nodes, batches, commits
├── query_index.rs                   # [→ {types, parquet_io}] Path-copy B-tree query index, cursor codec, sync Parquet leaf reader
├── store.rs                         # [→ {types, fs_adapter, parquet_io, query_index}] `FactorWarehouseStore`, `FactorWarehouseView`, `WarehouseAuthorityLease` (fail-closed `Drop`), `WarehouseMode` enforcement, orphan audit
├── checkpoint.rs                    # [→ {types, fs_adapter, store}] Ordinary `WarehouseCheckpoint`, `WarehouseCheckpointLease`, `CheckpointDirectory` with `ProductionRo` guard
├── promotion.rs                     # [→ store, L3 alfars-audit, L1 CheckpointStore] Signed `ArtifactClosure` promotion & admission via `AuditEngine::verify_artifact_promotion`
├── retention.rs                     # [→ store, L1 BlobStore] L3 Mark-phase `BlobRetentionPolicy`, `ResearchBlobPin`, `WarehouseBlobSweepOutcome` → L1 `BlobStore::sweep_unreferenced`
├── declarative.rs                   # [→ types, L0a Sha256Sink, L1 write_bytes_atomic, clean L2 expr/diag] Stage 2 absorbed passive `DeclarativeFactorWarehouse` JSON registry
├── legacy.rs                        # [Quarantine] Policy-guarded sink; zero core back-edges; 80 core nominal types locked in `legacy_forbid_inherent_impls`
└── legacy/
    ├── execution_storage.rs         #   Allowlist: ["alfars-lab"]; CR-183a bounded-memory `execution_*` Parquet/checkpoint stack via explicit `LegacyExecutionStorageExt` trait (`ProductionRo` & `O_RDWR` fixed)
    ├── w2_diag.rs                   #   Allowlist: ["alfars-lab"]; CR-074 W2 statistical registry; confines `alfars_expr::legacy::factor_warehouse`, `alfars_diag::legacy::factor_evidence`, and `alfars_data::PanelWire`
    └── w2_diag/
        ├── streamed.rs              #   Streamed W2 evaluation & calendar-check `W2FactorValueView` (zero `alfars_data::legacy::research`)
        └── replay.rs                #   Stage 2 absorbed W3 decision/family replay & alias pagination
crates/alfars-warehouse/tests/       # Offline external suites wired into Makefile & CI alongside `--lib` (`17` tests total)
├── public_api_contract.rs           # Offline external public-API contract suite (`7` tests)
├── cross_process_locks.rs           # Live cross-process OS `flock` contention & release verification (`3` tests)
├── blob_retention_sweep.rs          # L3 Mark → L1 Sweep integration suite (`3` tests)
└── promotion_and_isolation.rs       # Signed closure promotion & ResearchRw/ProductionRo isolation suite (`4` tests)
```

### Internal Acyclic Dependency Rules

- **Strict Core DAG (`0` cycles)**:
  - `types` has **0 internal dependencies** (pure leaf).
  - `fs_adapter` → `types` (+ clean core L1 `alfars-persistence`).
  - `parquet_io` → `{types, fs_adapter}` (+ `arrow`, `parquet`, `bytes`).
  - `query_index` → `{types, parquet_io}`.
  - `store` → `{types, fs_adapter, parquet_io, query_index}`.
  - `checkpoint` → `{types, fs_adapter, store}`.
  - `promotion` → `store` (+ L3 `alfars-audit` + L1 `CheckpointStore`).
  - `retention` → `store` (+ L1 `BlobStore`).
  - `declarative` → `types` (+ L0a `Sha256Sink` + L1 `write_bytes_atomic` + clean core `alfars-expr` & `alfars-diag`).
  - **Peer orthogonality**: `checkpoint ⊥ promotion ⊥ retention ⊥ declarative`; `declarative ⊥ {fs_adapter, parquet_io, query_index, store}`.
- **One-Way Legacy Isolation**:
  - `legacy::execution_storage` → core `{types, fs_adapter, parquet_io, store, checkpoint}` via explicit `LegacyExecutionStorageExt` trait on `FactorWarehouseStore`.
  - `legacy::w2_diag` → core `{types, store}` + L2 legacy traits (`alfars_expr::legacy::factor_warehouse`, `alfars_diag::legacy::factor_evidence`) + clean core L1 `alfars_data::PanelWire`.
  - No core module may import `crate::legacy::*`, `alfars_persistence::legacy::*`, `alfars_data::*`, `alfars_expr::legacy::*`, `alfars_diag::legacy::*`, `tokio`, `reqwest`, `rustix`, or `winsafe`.
  - `tools/policy.toml [architecture.legacy_forbid_inherent_impls]` mechanically forbids inherent `impl` blocks for every core nominal type inside `crates/alfars-warehouse/src/legacy/`.

### Core & Quarantine Module Boundaries

| Module | Owns (Target — ADR-018) | Strictly Forbidden |
|---|---|---|
| **`types`** | Config, manifests, rows, batches, heads, consolidated `BytesArtifactEncoder`, `WarehouseQuery`, `5` measurement enums (`FalseDiscoveryRateMethod`, `PowerStatus`, `OutOfSampleVerdict`, `AttemptPValue`, `MultipleTestingTrigger`) | Internal back-edges, filesystem I/O, legacy DTO coupling, unused L0b re-exports |
| **`fs_adapter`** | Unix + Windows L1 `alfars-persistence` bridge, `Weak`-pruned `std::sync::Mutex` writer lock map, `O_NOFOLLOW` lock opens, single unified atomic head writer, atomic `publication-generation.meta`, `renameat_noreplace` promotion, synchronized `format` init + staging cleanup, L1 `fstatfs_fd` local-FS check | `Command::new("stat")` or any subprocess fork, raw `rustix`/`winsafe` deps, `parking_lot`, raw `fs::rename` overwrites, unsynchronized lock-free head `statat` scans, `O_RDWR` on read-only paths |
| **`parquet_io`** | Synchronous Arrow/Parquet codecs for artifacts, query-index nodes, batches, and commits | `tokio`, async I/O, `datafusion`, `alfars-data` |
| **`query_index`** | Path-copy B-tree query index, cursor codec, synchronous Parquet leaf reader | Mutable in-place index rewrites, W2 statistical registry logic |
| **`store`** | `FactorWarehouseStore`, `FactorWarehouseView`, `WarehouseAuthorityLease` (fail-closed `Drop` clearing state *before* releasing lock), fail-closed `WarehouseMode` enforcement, orphan audit helpers | `FactorWarehouseCoordinatorAuthority` (moves to `alfars-distributed`), split inherent impls across files, `alfars_persistence::legacy::*`, CR-183a `execution_*` methods |
| **`checkpoint`** | Ordinary `WarehouseCheckpoint`, `WarehouseCheckpointLease`, `CheckpointDirectory` with strict `ProductionRo` rejection | Unchecked `ProductionRo` writes, duplicated head-writer code, CR-183a execution checkpoints |
| **`promotion`** | Signed `ArtifactClosure` promotion (`promote_closure`) & admission (`admit_promoted_closure`) via `AuditEngine::verify_artifact_promotion` + L1 `CheckpointStore` | Duplicating audit-event verification (owned by `alfars-audit`), mutating `ProductionRo` on read paths |
| **`retention`** | L3 Mark-phase `BlobRetentionPolicy`, `ResearchBlobPin`, `WarehouseBlobSweepOutcome` → L1 `BlobStore::sweep_unreferenced` | Dead `with_promotion_receipt`, direct filesystem deletion (Sweep belongs to L1 `BlobStore`) |
| **`declarative`** | Stage-2 absorbed passive `DeclarativeFactorWarehouse` JSON factor catalog with `WarehouseMode` read-only/read-write guard, L1 `write_bytes_atomic`, L0a `Sha256Sink`, clean core `alfars-expr` + `alfars-diag` | Batch compute runners (`run_declarative_test_batch`), `revise_policy`, `LabWindowGuard`, HTML/Markdown rendering (`alfars-lab`) |
| **`legacy::execution_storage`** | Policy-quarantined (`["alfars-lab"]`) CR-183a bounded-memory `execution_*` Parquet/checkpoint stack via explicit `LegacyExecutionStorageExt` trait, with `ProductionRo` and `O_RDWR` bugs fixed | Inherent `impl FactorWarehouseStore` blocks, core→legacy edges, crate-root re-exports, non-`alfars-lab` consumers |
| **`legacy::w2_diag`** | Policy-quarantined (`["alfars-lab"]`) CR-074 W2 statistical registry (`diag` + `diag_streamed`) + Stage-2 absorbed W3 decision/family replay & alias pagination; confines `expr`/`diag` legacy & `PanelWire` | `alfars_data::legacy::research` imports, dead `freeze_factor_cohort`, core→legacy edges, crate-root re-exports, non-`alfars-lab` consumers |

## Concurrency, TOCTOU, Isolation & Subprocess Bug Register (Closed in Stage 1b)

Every verified baseline defect (`5aaf633`) maps to a concrete Stage 1b structural fix:

| # | Severity | Baseline Location (`5aaf633`) | Defect Summary | Stage 1b Structural Fix |
|---|---|---|---|---|
| **1** | **Critical (Isolation)** | `factor_warehouse_checkpoint.rs:1422, 1529, 1727, 1737` | `execution_checkpoint_lease`, `save_execution_checkpoint`, and non-Linux stubs bypass `WarehouseMode::ProductionRo` checks. | Enforce fail-closed `WarehouseMode::ResearchRw` assertion on all execution-checkpoint lease/save entrypoints across Linux and non-Linux targets before acquiring locks or touching storage. |
| **2** | **High (RO Mount)** | `storage.rs:15458` | `execution_verify_initialized` opens lock files with `UnixOpenFlags::RDWR` and calls `sync_all()` on read-only paths. | Open read-only verification paths strictly read-only without `O_RDWR` or write-side `sync_all()`. |
| **3** | **High (TOCTOU Race)** | `storage.rs:6544, 6762, 7950–7975`; `factor_warehouse_windows.rs:535–558, 770–793` | `validate_heads_directory_shape()` calls `statat_nofollow_fd` on transient `.tmp` files outside `with_writer_lock`, causing `Io(ENOENT)` / spurious `WriterBusy` on 2-core vs. 16-core CI. | Ignore transient temp entries during non-exclusive inspection or serialize shape validation under the writer lock consistently across Linux and Windows in `fs_adapter`. |
| **4** | **High (Durability)** | `storage.rs:7729–7745` | Linux `publication-generation.meta` creation uses direct `O_CREAT \| O_EXCL` + `write_all` (non-atomic on crash). | Publish `publication-generation.meta` atomically via temp file + `sync_all` + `renameat_noreplace` / atomic link + parent directory fsync through `fs_adapter`. |
| **5** | **Critical (Split-Brain)** | `storage.rs:5919–5927` | `Drop for FactorWarehouseCoordinatorAuthority` drops the OS `flock` *before* clearing `coordinator_authority_state`. | Replace with core `WarehouseAuthorityLease` whose `Drop` clears/invalidates authority state strictly *before* dropping the OS lock handle (fail-closed ordering). |
| **6** | **High (Lock Protocol)** | `storage.rs` (`with_execution_writer_lock`, `LOCAL_WRITER_MUTEXES`) | `with_execution_writer_lock` skips `LOCAL_WRITER_MUTEXES`, raw `OpenOptions` lock opens lack `O_NOFOLLOW`, and static lock map grows unboundedly. | Route all writer locks through unified `fs_adapter` helpers using `O_NOFOLLOW` + `Weak`-pruned `std::sync::Mutex` entries (eliminating `parking_lot`). |
| **7** | **High (Subprocess)** | `storage.rs:11250–11277` | `validate_local_filesystem()` forks `Command::new("stat")` in production code, duplicating L1 `fstatfs_fd`. | Delete `Command::new("stat")` and delegate directly to L1 `alfars_persistence::fs::unix::fstatfs_fd` inside `fs_adapter`. |
| **8** | **Medium (Duplication / Overwrite)** | `write_fixed_head_file`, `CheckpointDirectory::write_head`, `execution_linux_write_head`, `promote_*immutable` | Three duplicate atomic head writers plus raw `fs::rename` overwrites in `promote_immutable` / `promote_prevalidated_immutable`. | Converge all head writes onto a single `fs_adapter` atomic head writer and replace raw `fs::rename` immutable promotion with `renameat_noreplace`. |
| **9** | **Medium (Race / Leak)** | `storage.rs` (`format` init, deduped put staging) | Unsynchronized `format` file check-then-write and uncleaned empty `staging/<attempt>` directories on deduplicated puts. | Synchronize `format` creation atomically under lock/no-clobber semantics and clean up empty `staging/<attempt>` directories unconditionally on deduped put paths. |
| **10** | **High (Blind Tests)** | `storage.rs` (`current_exe()` cross-process lock tests) | Three cross-process lock tests pass stale pre-ADR-006 test filters (`"persistence::factor_warehouse::..."`), silently running `0` child tests. | Repair child test filter paths to current `alfars_warehouse` module paths and assert non-zero child test execution (`>= 1` passed) in parent verification. |

## Double Crate-Wide Legacy Exit & Dependency Profile

### Legacy Quarantine Transitions (`tools/policy.toml [architecture.legacy_quarantine]`)

| # | Baseline Consumed Allowlist (`5aaf633`) | Baseline Role in `alfars-warehouse` | ADR-018 Action | Workspace Outcome |
|---|---|---|---|---|
| **1** | `alfars_persistence::legacy::research_transfer` | `FactorWarehouseCoordinatorAuthority` (sole caller: `crates/alfars-distributed/src/research.rs`) | Expose cluster-agnostic `WarehouseAuthorityLease` on `FactorWarehouseStore` (fail-closed `Drop`); relocate `FactorWarehouseCoordinatorAuthority` to `alfars-distributed/src/research.rs` (Stage 1a) | **Exited crate-wide** (`2 → 1`: `alfars-distributed` only) |
| **2** | `alfars_data::legacy::research` | `W2FactorValueView::stable_input_version` (sole impl `alfars-lab/src/records.rs:3305` reads `.calendar` only) + unit test `diag.rs:9448` | Replace with calendar-version check method and decouple `diag.rs:9448` test (Stage 1a) | **Exited crate-wide** (`9 → 8`) |
| **3** | `alfars_expr::legacy::factor_warehouse` | CR-074 W2 statistical registry (`diag.rs`, `diag_streamed.rs`) | Confined strictly inside `alfars_warehouse::legacy::w2_diag` (`0` uses in core) | **0/4 legacy in core** |
| **4** | `alfars_diag::legacy::factor_evidence` | CR-074 W2 statistical registry (`diag.rs`, `diag_streamed.rs`) | Confined strictly inside `alfars_warehouse::legacy::w2_diag` (`0` uses in core) | **0/4 legacy in core** |
| **New** | `alfars_warehouse::legacy::{execution_storage, w2_diag}` | Quarantined CR-183a execution stack & CR-074 W2/W3 registry | Allowlist strictly **`["alfars-lab"]`**; `5` measurement enums stay in core `types` so `alfars-py` and `alfars-distributed` need `0` allowlists | Strict one-way quarantine + `legacy_forbid_inherent_impls` locked |

### Dependency Profile (Pre-ADR-018 Baseline vs. Target ADR-018)

| Dependency Group | Pre-ADR-018 Baseline (`5aaf633`) | Target State (ADR-018 Stages 1a–3) |
|---|---|---|
| **Kept Core Production Dependencies (`10`)** | `alfars-audit`, `alfars-contracts`, `alfars-core`, `alfars-persistence`, `arrow`, `bytes`, `parquet`, `serde`, `serde_json`, `uuid` | **`10` core prod deps** (`alfars-persistence` clean core only — zero `legacy::*`) |
| **Clean Core + Legacy-Scoped Production Dependencies (`3`)** | `alfars-expr`, `alfars-diag`, `alfars-data` | **`3` prod deps**: clean core `alfars-expr` & `alfars-diag` power Stage-2 `declarative.rs` (their legacy traits are confined strictly to `legacy::w2_diag`); clean core `alfars-data` (`PanelWire`) is confined strictly to `legacy::w2_diag` (zero `alfars-data` in core; zero `alfars_data::legacy::research` crate-wide) |
| **Eliminated Production Dependencies (`2`)** | `sha2`, `parking_lot` | **Both removed** (`sha2` → L0a `Sha256Sink`; `parking_lot` → `std::sync::Mutex` with `Weak` map pruning) |
| **Dev Dependencies (`3 → 1`)** | `alfars-data[test-support]` (unused), `tempfile`, `toml` (unused) | **`1` dev dep** (`tempfile` only) |

## Cross-Workspace Absorption Boundaries (`Replace-Don't-Append`)

| Disposition | Capability | Source / Owning Location | Target Action |
|---|---|---|---|
| **Absorb Now (#1 · Stage 2)** | Passive `DeclarativeFactorWarehouse` JSON registry & DTOs (`~2,500+` prod LOC) | `crates/alfars-lab/src/{declarative_warehouse.rs:1–2208, declarative_warehouse_diag.rs}` | Move into core `alfars-warehouse::declarative` using `WarehouseMode`, L1 `write_bytes_atomic`, L0a `Sha256Sink`, and clean core `alfars-expr`/`alfars-diag`; replace `alfars-lab` copies in the same commit (`alfars-lab` retains batch runners, `LabWindowGuard`, HTML/Markdown renderers) |
| **Absorb Now (#2 · Stage 2)** | `BytesArtifactEncoder` (duplicated `4×` across `alfars-lab` [`7` files] & `alfars-warehouse` [`3` files]) | `alfars-lab` & `alfars-warehouse` | Consolidate into a single core `alfars_warehouse::types::BytesArtifactEncoder` and delete all duplicates in the same commit |
| **Absorb Now (#3 · Stage 2)** | W3 decision/family replay & alias pagination (`~430` prod LOC: `replay_w3_decision_history`, `replay_w3_family_context`, `factor_warehouse_aliases`) | `crates/alfars-lab/src/factor_warehouse.rs` | Move into `alfars_warehouse::legacy::w2_diag` and delegate `alfars-lab` callers in the same commit |
| **Reserved (Future L3 ADRs)** | `trial_ledger.rs` (blocked by L2 `alfars-risk::effective_rank_eigen`); `alfars-lab/src/{factor_warehouse*.rs, factor_onboarding.rs, factor_cache.rs, research_stage_cache.rs, package.rs, strat_library.rs, strat_catalog_source.rs, controlled_opt_full_period.rs}`; `alfars-expr::legacy::{factor_warehouse, registry}`; `alfars-strat::legacy::factor_warehouse` | `alfars-lab`, L2 legacy modules | Deferred to later L3 ADRs to preserve Depth-1 isolation and avoid pulling `alfars-risk` or `AlfarsLab` session state |
| **Rejected (Wrong Plane / Crate)** | `run_declarative_test_batch`, `revise_policy`, `LabWindowGuard`, `factor_board.rs`, HTML/Markdown renderers, `factor_research.rs` workspace TOML, `factor_library.rs` static assets (`alfars-lab`); `alfars-mine` admission/cache; `FactorWarehouseCoordinatorAuthority` (moves *out* to `alfars-distributed`); L4 surfaces; L1/L2 engines | Respective owning crates | Permanently outside `alfars-warehouse` |

## Completed 4-Stage Vertical Implementation (`1a → 1b → 2 → 3`)

Full rationale and verified exit criteria live in [ADR-018](../../../decisions/ADR-018-l3-research-artifact-registry-warehouse-decomposition.md#staged-vertical-implementation-roadmap-completed):

1. **Stage 1a (Dead-Code Pruning, Double Legacy Exit, Manifest Slimming & SCC Dissolution)**: Prune dead symbols/files (`freeze_factor_cohort`, `with_promotion_receipt`, `4` orphaned `#[cfg(test)] pub fn`, `factor_warehouse_local_mine_tests.rs`, unused L0b re-exports); drop `sha2`, `parking_lot`, `alfars-data[test-support]`, and `toml` (`15/3 → 13/1`); exit `alfars_persistence::legacy::research_transfer` (introduce `WarehouseAuthorityLease` & relocate `FactorWarehouseCoordinatorAuthority` to `alfars-distributed`) and `alfars_data::legacy::research`; dissolve both SCCs into acyclic core (`types`, `fs_adapter`, `parquet_io`, `query_index`, `store`, `checkpoint`, `promotion`, `retention`) + policy-quarantined `legacy::{execution_storage, w2_diag}` (`LegacyExecutionStorageExt`, `["alfars-lab"]` allowlist, `0` `#[path]`, `0` `pub use *`, `legacy_forbid_inherent_impls` locked).
2. **Stage 1b (Concurrency/TOCTOU/Isolation/Subprocess Fixes, Test Repairs, 13th Strict Lint Ratchet & CI `--lib`)**: Close all `10` verified concurrency/TOCTOU/isolation/subprocess defects (`ProductionRo` guard on `execution_checkpoint*`, `O_RDWR` read-path fix, `validate_heads_directory_shape()` TOCTOU fix, atomic `publication-generation.meta`, fail-closed authority `Drop`, L1 `fstatfs_fd` deleting `Command::new("stat")`, unified atomic head writer + `renameat_noreplace`, `Weak`-pruned `LOCAL_WRITER_MUTEXES` + `O_NOFOLLOW`, synchronized `format` + staging cleanup); fix `storage.rs:1320`, `3` broken `current_exe()` cross-process lock tests, and `2` offline-broken `diag.rs` tests; lock **13th / 21** 7/7 `[strict_lint_ratchet]` crate (**2nd L3 crate**); add `tests/public_api_contract.rs`; wire `alfars-warehouse --lib` into `Makefile` & `.github/workflows/ci.yml`.
3. **Stage 2 (Vertical Cross-Workspace Absorption)**: Absorb `declarative.rs` (`DeclarativeFactorWarehouse` + DTOs), `BytesArtifactEncoder`, and `legacy::w2_diag` W3 replay/alias pagination from `alfars-lab`, replacing upstream duplicates in the same commit (`Replace-Don't-Append`).
4. **Stage 3 (Python Core Surface, Binding Repairs, Stdlib-Only Oracle & Living Docs Closeout)**: Expose 3-place synced `alfars.verify_artifact_closure`, `alfars.promote_warehouse_closure`, and `alfars.sweep_warehouse_blobs` (giving `promotion` and `retention` direct L4 callers); repair audited `crates/alfars-py/src/{factor_warehouse.rs, cluster_warehouse.rs, declarative_warehouse.rs}` bindings; deliver stdlib-only `py-alfars/tests/oracles/warehouse_registry_oracle.py` + CI-gated `py-alfars/tests/test_warehouse_core.py`; synchronize living developer and user-guide documentation.

## Architectural Invariants

- **Strict Acyclic 9-Module Core DAG + One-Way Quarantine**: `types` pure leaf; `fs_adapter` → `types`; `parquet_io` → `{types, fs_adapter}`; `query_index` → `{types, parquet_io}`; `store` → `{types, fs_adapter, parquet_io, query_index}`; `checkpoint` → `{types, fs_adapter, store}`; `promotion` → `store`; `retention` → `store`; `declarative` → `types`; `0` cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` core→legacy edges, `0` crate-root legacy re-exports, and `legacy_forbid_inherent_impls` mechanically enforced in `tools/policy.toml`.
- **Double Crate-Wide Legacy Exit & `13 prod / 1 dev` Manifest**: Zero `alfars_persistence::legacy::research_transfer` or `alfars_data::legacy::research` anywhere in `alfars-warehouse`; `0/4` legacy allowlists consumed in core; `sha2`, `parking_lot`, `alfars-data[test-support]`, and `toml` removed; both `alfars_warehouse::legacy::*` allowlists restricted strictly to `["alfars-lab"]`.
- **Fail-Closed Isolation & Concurrency Integrity**: `WarehouseMode::ProductionRo` enforced uniformly across ordinary, declarative, and legacy execution checkpoint paths; read-only paths never open `O_RDWR`; `WarehouseAuthorityLease::Drop` clears state *before* releasing OS locks; zero subprocess shell-outs (`Command::new("stat")` deleted in favor of L1 `fstatfs_fd`); unified atomic head publication + `renameat_noreplace` immutable promotion + lock-safe head inspection across Linux and Windows.
- **Passive Registry Discipline**: Never embeds compute schedulers, async/network runtimes (`tokio`/`reqwest`), `alfars-risk`, raw OS crates (`rustix`/`winsafe`), or HTML/Markdown UI renderers.
- **Panic-Safe `#![forbid(unsafe_code)]`, 13th 7/7 Strict Lint Ratchet, CI `--lib`, Synchronized Python Surface & Stdlib-Only Oracle**: Locked as **13th / 21** `[strict_lint_ratchet]` crate (**2nd L3 crate**), offline `--lib` + `public_api_contract` + integration suites green in CI, 3-place synced `alfars.verify_artifact_closure` / `alfars.promote_warehouse_closure` / `alfars.sweep_warehouse_blobs`, repaired PyO3 bindings, and stdlib-only `warehouse_registry_oracle.py` + `test_warehouse_core.py`.
