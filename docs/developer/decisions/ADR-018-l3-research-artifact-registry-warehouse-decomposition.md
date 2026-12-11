# ADR-018: First-Principles L3 Passive Research Artifact Registry Plane (`alfars-warehouse`) Decomposition, Concurrency/Isolation Hardening, Double Legacy Exit & Cross-Workspace Absorption

Status: Accepted / Implemented (Stages 1a–3 Complete; Second Decomposed L3 Crate & Depth-1 Passive Registry Plane; **13th / 21** 7/7 `[strict_lint_ratchet]` Crate; amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md), and [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md))

## Problem

With L0 decomposed into three strict crates ([ADR-007](ADR-007-l0-core-contracts-decomposition.md)), L1 split into two bidirectionally independent planes ([ADR-008](ADR-008-l1-data-plane-decomposition.md) and [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md)), all seven L2 pure-compute engines locked into `[strict_lint_ratchet]` ([ADR-010](ADR-010-l2-pure-compute-expression-plane-decomposition.md) through [ADR-016](ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md)), and Depth-0 L3 `alfars-audit` decomposed into a 100% legacy-free leaf ([ADR-017](ADR-017-l3-governance-audit-plane-decomposition.md)), Layer 3 refactoring advances to **Depth-1 `crates/alfars-warehouse`** — the workspace's passive research artifact registry depending downward only on Depth-0 `alfars-audit`, L0/L1/L2 primitives, and zero async or network runtimes (`tokio`/`reqwest`).

A first-principles baseline audit of `crates/alfars-warehouse` at commit `5aaf633` (**`9` `src/` files / `31,257` Rust LOC** comprising `23,498` production + `7,759` unit-test LOC, plus **`2` `tests/` integration files / `1,037` LOC** [`blob_retention_sweep.rs`, `promotion_and_isolation.rs`] = **`32,294` total Rust LOC**) exposes six severe structural, concurrency, isolation, and governance defects:

1. **Five giant monoliths & two hidden strongly connected components (SCCs)**:
   - Nearly the entire crate is concentrated in five monolithic files: `storage.rs` (`15,524` LOC, including `4,148` LOC of unit tests placed at the top of the file and a parallel `2,773`-LOC CR-183a `execution_*` stack), `diag.rs` (`10,304` LOC), `factor_warehouse_checkpoint.rs` (`1,749` LOC), `factor_warehouse_windows.rs` (`1,669` LOC), and `diag_streamed.rs` (`1,316` LOC).
   - Four `#[path]` attributes, three `pub use *` globs (`lib.rs`, `storage.rs`, `diag.rs`), and split inherent `impl FactorWarehouseStore` blocks across files form **two hidden SCCs**: `{storage ↔ factor_warehouse_checkpoint ↔ factor_warehouse_windows}` and `{diag ↔ diag_streamed}`.
2. **Ten concrete concurrency, TOCTOU, isolation & subprocess defects**:
   - **#1 `ProductionRo` isolation bypass**: `execution_checkpoint_lease` (`factor_warehouse_checkpoint.rs:1422`) and `save_execution_checkpoint` (`factor_warehouse_checkpoint.rs:1529`) — together with their non-Linux stubs (`factor_warehouse_checkpoint.rs:1727, 1737`) — omit `WarehouseMode::ProductionRo` guards, permitting writes/leases against read-only production stores.
   - **#2 Read-only mount failure**: `execution_verify_initialized` (`storage.rs:15458`) opens lock descriptors with `UnixOpenFlags::RDWR` and calls `sync_all()` along read-only verification paths.
   - **#3 16-core vs. 2-core CI race (TOCTOU)**: `validate_heads_directory_shape()` (`storage.rs:6544, 6762, 7950–7975`; Windows `factor_warehouse_windows.rs:535–558, 770–793`) executes `statat_nofollow_fd` over transient `.tmp` files outside `with_writer_lock`, triggering `Io(ENOENT)` and spurious `WriterBusy` failures under concurrent writers.
   - **#4 Non-atomic `publication-generation.meta` creation on Linux**: `storage.rs:7729–7745` performs direct `O_CREAT | O_EXCL` followed by `write_all` instead of temp-file + fsync + atomic publication + parent-directory fsync.
   - **#5 Fail-open split-brain window on authority release**: `Drop for FactorWarehouseCoordinatorAuthority` (`storage.rs:5919–5927`) releases the OS `flock` *before* clearing `coordinator_authority_state`, opening a concurrent split-brain window.
   - **#6 Asymmetric lock protocol & unbounded lock map**: `with_execution_writer_lock` bypasses `LOCAL_WRITER_MUTEXES`, raw `OpenOptions` lock opens omit `O_NOFOLLOW`, and the static `LOCAL_WRITER_MUTEXES` table grows without bound.
   - **#7 Hostile production subprocess shell-out**: `validate_local_filesystem()` (`storage.rs:11250–11277`) spawns `Command::new("stat")`, duplicating L1 `alfars_persistence::fs::unix::fstatfs_fd`.
   - **#8 3× duplicated atomic head writers & raw overwrite renames**: `write_fixed_head_file`, `CheckpointDirectory::write_head`, and `execution_linux_write_head` duplicate head-publication logic, while `promote_immutable` and `promote_prevalidated_immutable` use raw `fs::rename` overwrites instead of `renameat_noreplace`.
   - **#9 Unsynchronized `format` check-then-write & leaked staging directories**: Initialization performs an unsynchronized check-then-write on the `format` marker file, and deduplicated puts leave empty `staging/<attempt>` directories behind.
   - **#10 Stale cross-process lock tests silently matching `0` child tests**: Three `current_exe()` cross-process lock tests filter with pre-ADR-006 module paths (`"persistence::factor_warehouse::..."`), causing child invocations to execute zero assertions while reporting success.
3. **Four legacy allowlists, misaligned distributed ownership & bloated `15 prod / 3 dev` manifest**:
   - `alfars-warehouse` consumes **four** legacy allowlists in `tools/policy.toml`: `alfars_persistence::legacy::research_transfer` (solely for `FactorWarehouseCoordinatorAuthority`, consumed exclusively by `crates/alfars-distributed/src/research.rs`), `alfars_data::legacy::research` (solely for `W2FactorValueView::stable_input_version` whose sole implementation `crates/alfars-lab/src/records.rs:3305` reads only `.calendar`, plus one unit test at `diag.rs:9448`), `alfars_expr::legacy::factor_warehouse`, and `alfars_diag::legacy::factor_evidence`.
   - `crates/alfars-warehouse/Cargo.toml` carries **`15 prod / 3 dev`** dependencies, including redundant `sha2` (duplicating L0a `Sha256Sink`), `parking_lot` (replaceable by `std::sync::Mutex`), and two unused dev-dependencies (`alfars-data[test-support]`, `toml`).
4. **Lint-ratchet debt & `147` unrun unit tests excluded from CI**:
   - The crate retains `1` production `.expect()`, `3` production `unreachable!`, `16` bare `#[allow]` attributes without `reason`, `2 + 8` `clippy::unused_self` items, and is NOT yet locked into `tools/policy.toml [strict_lint_ratchet]` (`12/21` crates currently locked).
   - `alfars-warehouse --lib` is absent from `Makefile` and `.github/workflows/ci.yml`, leaving **`147` unit tests unrun in CI** due to an unused variable at `storage.rs:1320`, `2` offline-broken `diag.rs` tests, and the `3` broken `current_exe()` cross-process lock tests.
   - Dead pre-release shells remain in place: `freeze_factor_cohort`, `with_promotion_receipt`, `4` orphaned `#[cfg(test)] pub fn` exports, `factor_warehouse_local_mine_tests.rs`, and unused L0b re-exports.
5. **Cross-workspace registry fragmentation (`~2,930+` prod LOC & 4× encoder duplication in `alfars-lab`)**:
   - Passive declarative factor-catalog storage (`DeclarativeFactorWarehouse` and its DTOs across `crates/alfars-lab/src/declarative_warehouse.rs:1–2208` and `declarative_warehouse_diag.rs`, `~2,500+` prod LOC) lives in `alfars-lab` instead of `alfars-warehouse`.
   - `BytesArtifactEncoder` is duplicated **four times** across `alfars-lab` (`7` files) and `alfars-warehouse` (`3` files).
   - Warehouse W3 decision/family replay & alias pagination (`replay_w3_decision_history`, `replay_w3_family_context`, `factor_warehouse_aliases`, `~430` prod LOC in `crates/alfars-lab/src/factor_warehouse.rs`) lives outside the warehouse registry crate.
6. **Python surface gaps, audited binding defects & missing independent registry oracle**:
   - Core `promotion` and `retention` modules lack standalone stateless Python entrypoints (`alfars.verify_artifact_closure`, `alfars.promote_warehouse_closure`, `alfars.sweep_warehouse_blobs`), leaving `promotion` and `retention` without direct L4 Python callers.
   - Audited bindings in `crates/alfars-py/src/{factor_warehouse.rs, cluster_warehouse.rs, declarative_warehouse.rs}` exhibit missing `__repr__`, incomplete docstrings/getters, `8` unreasoned `#[allow]` attributes, and error-mapping/cloning defects.
   - There is zero independent stdlib-only Python oracle verifying closure signing/admission, retention mark-and-sweep, declarative catalog persistence, and `ProductionRo` isolation invariants.

## Decision

Decompose **L3 Depth-1 `alfars-warehouse`** — the second L3 crate to undergo first-principles decomposition — into a **strictly acyclic 9-module Rust 2024 passive research artifact registry core** (`types`, `fs_adapter`, `parquet_io`, `query_index`, `store`, `checkpoint`, `promotion`, `retention`, `declarative` beneath a thin `lib.rs` facade) plus **two one-way policy-quarantined legacy subtrees** (`legacy::execution_storage`, `legacy::w2_diag`, strictly `["alfars-lab"]`-allowlisted, zero `core → legacy` back-edges, zero crate-root re-exports, zero inherent `impl` blocks for core types inside `legacy/`). Execute a **double crate-wide legacy exit** (`alfars_persistence::legacy::research_transfer` and `alfars_data::legacy::research`) with **0/4 legacy allowlists consumed in core**, fix **all 10 concurrency/TOCTOU/isolation/subprocess defects**, shrink the manifest to **`13 prod / 1 dev`**, lock `alfars-warehouse` as the **13th / 21** 7/7 `[strict_lint_ratchet]` crate (**2nd L3 crate**) with offline `--lib` CI coverage, vertically absorb three fragmented registry capabilities (`declarative`, `BytesArtifactEncoder`, and W3 replay pagination) via `Replace-Don't-Append`, and close out with 3-place synchronized Python entrypoints, repaired PyO3 bindings, and an independent stdlib-only verification oracle.

### 1. Plane Identity, Passive Registry Role & Negative Boundaries (D1)

- **L3 Depth-1 Passive Research Artifact Registry**:
  - `alfars-warehouse` is the workspace's single authoritative owner of **content-addressed research artifact, batch, and head persistence; physical `WarehouseMode::{ResearchRw, ProductionRo}` isolation; `audit`-signed `ArtifactClosure` promotion and admission; L3 Mark-phase blob retention delegating Sweep to L1 `BlobStore`; synchronous Parquet leaf indexing; and passive declarative factor-catalog persistence**.
- **Explicitly Forbidden Boundaries**:
  - **Never a compute scheduler or workflow orchestrator**: Batch test runners, `LabWindowGuard`, research cutoffs, and multi-stage pipelines belong strictly to sibling L3 `alfars-lab`.
  - **Never owns raw OS syscalls or subprocess shell-outs**: All Unix/Windows secure filesystem calls (`fstatfs_fd`, `O_NOFOLLOW`, `renameat_noreplace`, atomic temp publication, locks) delegate strictly through L1 [`alfars-persistence`](../architecture/modules/l1/alfars-persistence.md); `rustix`, `winsafe`, and `Command::new("stat")` are permanently forbidden.
  - **Never pulls async/network runtimes or unrelated L2/L3 crates**: Zero `tokio`, `reqwest`, `alfars-lab`, `alfars-mine`, or `alfars-risk` dependencies.
  - **Never renders UI or serves HTTP**: HTML/Markdown report rendering (`alfars-lab::factor_board`) and HTTP endpoints (`alfars-server`) stay outside `alfars-warehouse`.

### 2. Double Crate-Wide Legacy Exit & 0/4 Legacy Allowlists in Core (D2)

Every legacy allowlist currently consumed by `alfars-warehouse` is either exited crate-wide or isolated strictly behind `alfars_warehouse::legacy`:

1. **Crate-Wide Exit #1 — `alfars_persistence::legacy::research_transfer` (`2 → 1` workspace crates)**:
   - Expose a cluster-agnostic `FactorWarehouseStore::open_authority_lease(...) -> Result<WarehouseAuthorityLease, PersistenceError>` whose `Drop` implementation clears authority state *before* releasing the OS lock (closing Defect #5).
   - Relocate `FactorWarehouseCoordinatorAuthority` to its sole consumer, `crates/alfars-distributed/src/research.rs`.
   - Remove `"alfars-warehouse"` from `tools/policy.toml [architecture.legacy_quarantine]."alfars_persistence::legacy::research_transfer"` (leaving `alfars-distributed` as the sole remaining member).
2. **Crate-Wide Exit #2 — `alfars_data::legacy::research` (`9 → 8` workspace crates)**:
   - Replace `W2FactorValueView::stable_input_version(&self) -> &alfars_data::legacy::research::StablePanelVersion` (sole implementation `crates/alfars-lab/src/records.rs:3305`, which reads only `.calendar`) with a minimal calendar-version check method.
   - Decouple the single unit test at `diag.rs:9448` from `alfars_data::legacy::research`.
   - Remove `"alfars-warehouse"` from `tools/policy.toml [architecture.legacy_quarantine]."alfars_data::legacy::research"`.
3. **0/4 Legacy Allowlists in Core via Policy-Quarantined `alfars_warehouse::legacy` (`["alfars-lab"]` only)**:
   - **`alfars_warehouse::legacy::w2_diag`** (allowlist strictly `["alfars-lab"]`): Confines 100% of the CR-074 W2 statistical registry (`diag.rs` + `diag_streamed.rs` + Stage-2 absorbed W3 replay/alias pagination) and 100% of `alfars_expr::legacy::factor_warehouse`, `alfars_diag::legacy::factor_evidence`, and `alfars_data::PanelWire` usage. Retain the **5 lightweight measurement enums** (`FalseDiscoveryRateMethod`, `PowerStatus`, `OutOfSampleVerdict`, `AttemptPValue`, `MultipleTestingTrigger`) in clean core `types` so `alfars-py` and `alfars-distributed` require **zero** `alfars_warehouse::legacy` allowlists.
   - **`alfars_warehouse::legacy::execution_storage`** (allowlist strictly `["alfars-lab"]`): Isolates the CR-183a bounded-memory `execution_*` Parquet and checkpoint stack behind an explicit `LegacyExecutionStorageExt` trait implemented for `FactorWarehouseStore` — with zero inherent `impl` blocks for core types inside `legacy/` (mechanically enforced via `tools/policy.toml [architecture.legacy_forbid_inherent_impls]`) and with both the `ProductionRo` isolation bypass (Defect #1) and `O_RDWR` read-path bug (Defect #2) repaired.

### 3. Strictly Acyclic 9-Module Rust 2024 Core DAG & Target Dependency Profile (D3)

Dissolve both SCCs (`{storage ↔ checkpoint ↔ windows}` and `{diag ↔ diag_streamed}`) into **9 acyclic core domains** plus `2` one-way quarantined `legacy/` subtrees beneath a thin `lib.rs` facade (`0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` internal cycles, `#![forbid(unsafe_code)]`):

1. **`types`** *(pure leaf, `0` internal deps)*: Warehouse configuration, manifests, artifact rows, batches, heads, consolidated `BytesArtifactEncoder`, `WarehouseQuery`, and the `5` measurement enums (`FalseDiscoveryRateMethod`, `PowerStatus`, `OutOfSampleVerdict`, `AttemptPValue`, `MultipleTestingTrigger`).
2. **`fs_adapter`** *(`→ types`)*: Unified Unix + Windows bridge over L1 `alfars-persistence` — `Weak`-pruned `std::sync::Mutex` local writer lock table, `O_NOFOLLOW` lock descriptor opens, single unified atomic head writer, atomic `publication-generation.meta` publication, `renameat_noreplace` immutable promotion, synchronized `format` initialization + empty `staging/<attempt>` cleanup, and L1 `fstatfs_fd`-backed `validate_local_filesystem` (deleting `Command::new("stat")`).
3. **`parquet_io`** *(`→ {types, fs_adapter}`)*: Synchronous Arrow/Parquet codecs for artifacts, query-index nodes, batches, and commits (zero `tokio`).
4. **`query_index`** *(`→ {types, parquet_io}`)*: Path-copy B-tree query index, cursor codec, and synchronous Parquet leaf reader.
5. **`store`** *(`→ {types, fs_adapter, parquet_io, query_index}`)*: `FactorWarehouseStore`, `FactorWarehouseView`, `WarehouseAuthorityLease` (fail-closed `Drop` clearing state before lock release), fail-closed `WarehouseMode` enforcement, and orphan audit helpers.
6. **`checkpoint`** *(`→ {types, fs_adapter, store}`)*: Ordinary `WarehouseCheckpoint`, `WarehouseCheckpointLease`, and `CheckpointDirectory` with strict `ProductionRo` rejection.
7. **`promotion`** *(`→ store` + L3 Depth-0 `alfars-audit` + L1 `CheckpointStore`)*: Signed `ArtifactClosure` promotion and read-only admission delegating audit verification to `AuditEngine::verify_artifact_promotion`.
8. **`retention`** *(`→ store` + L1 `BlobStore`)*: L3 Mark-phase `BlobRetentionPolicy`, `ResearchBlobPin`, and `WarehouseBlobSweepOutcome` delegating physical Sweep to L1 `BlobStore::sweep_unreferenced` (dead `with_promotion_receipt` pruned).
9. **`declarative`** *(`→ types` + L0a `Sha256Sink` + L1 `write_bytes_atomic` + clean core `alfars-expr` & `alfars-diag`; absorbed in Stage 2 from `alfars-lab`)*: Passive `DeclarativeFactorWarehouse` JSON factor-catalog registry enforcing `WarehouseMode::{ResearchRw, ProductionRo}` isolation.

#### Target Core & Quarantine Topology (ADR-018)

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

    subgraph LEGACY["alfars-warehouse::legacy (Policy-Quarantined · Allowlist: alfars-lab Only · Zero Core Back-Edges · Zero Inherent Core Impls)"]
        leg_ex["legacy::execution_storage (CR-183a Bounded-Memory Stack · LegacyExecutionStorageExt · ProductionRo & O_RDWR Fixed)"]
        leg_w2["legacy::w2_diag (CR-074 W2 Statistical Registry + Stage 2 W3 Replay Pagination · Confines expr/diag Legacy & PanelWire)"]
    end

    subgraph UP["Upstream Dependencies (13 Prod / 1 Dev · Zero tokio · Zero reqwest · Zero research_transfer · Zero alfars_data::legacy::research)"]
        l3a["L3 Depth-0 alfars-audit (AuditEngine::verify_artifact_promotion · factor_decision)"]
        l2c["L2 Clean Core (alfars-expr · alfars-diag) + Legacy Traits Strictly in legacy::w2_diag"]
        l1p["L1 alfars-persistence (Clean Core Only: fs · atomic · blob · checkpoint · Zero legacy::*)"]
        l1d["L1 alfars-data (Clean Core PanelWire Strictly in legacy::w2_diag · Zero legacy::research)"]
        l0["L0a alfars-core (Sha256Sink · Codecs) + L0b alfars-contracts (ArtifactClosure · WarehouseMode · domain_ids)"]
    end

    leg_ex --> typ
    leg_ex --> fsa
    leg_ex --> pio
    leg_ex --> sto
    leg_ex --> chk
    leg_w2 --> typ
    leg_w2 --> sto
    leg_w2 --> l2c
    leg_w2 --> l1d

    pro --> l3a
    pro --> l1p
    ret --> l1p
    fsa --> l1p
    dec --> l1p
    dec --> l2c
    CORE --> l0
```

- **Target Dependency Profile (`15 prod / 3 dev` → `13 prod / 1 dev`)**:
  - **Eliminated production dependencies (`2`)**: `sha2` (replaced by L0a `alfars_core::codec::canonical_json::Sha256Sink`) and `parking_lot` (replaced by `std::sync::Mutex` with `Weak` map pruning).
  - **Eliminated dev dependencies (`2`)**: Unused `alfars-data[test-support]` and unused `toml` (retaining `tempfile` only).
  - **Retained production dependencies (`13`)**: `alfars-audit`, `alfars-contracts`, `alfars-core`, `alfars-persistence` (clean core only), `arrow`, `bytes`, `parquet`, `serde`, `serde_json`, `uuid`, clean core `alfars-expr` & `alfars-diag` (for Stage-2 `declarative.rs`, with legacy traits confined strictly to `legacy::w2_diag`), and clean core `alfars-data` (`PanelWire` confined strictly to `legacy::w2_diag`).
- **Safety Ratchet & Offline CI Coverage**:
  - Lock `crates/alfars-warehouse/src/lib.rs` as the **13th / 21** 7/7 `[strict_lint_ratchet]` crate (**2nd L3 crate**), eliminating all production `.expect()`, `unreachable!`, unreasoned `#[allow]`, and `unused_self` items.
  - Wire `cargo test -p alfars-warehouse --lib` and external `tests/public_api_contract.rs` into `Makefile` and `.github/workflows/ci.yml` alongside existing `blob_retention_sweep` and `promotion_and_isolation` integration suites.

### 4. Cross-Workspace Absorption, Reserved & Rejected Boundaries (`Replace-Don't-Append`) (D4)

Every candidate registry or catalog artifact across the workspace is assigned an explicit disposition:

| Disposition | Capability & Source Location | Target / Owning Crate | Architectural Rationale |
|---|---|---|---|
| **Absorb Now (#1 · Stage 2)** | Passive `DeclarativeFactorWarehouse` JSON registry store & DTOs (`crates/alfars-lab/src/declarative_warehouse.rs:1–2208` + DTOs in `declarative_warehouse_diag.rs`, `~2,500+` prod LOC) | `alfars-warehouse::declarative` (core) | Pure passive catalog persistence enforcing `WarehouseMode::{ResearchRw, ProductionRo}`, L1 `write_bytes_atomic`, L0a `Sha256Sink`, and clean core `alfars-expr`/`alfars-diag`. `alfars-lab` retains batch runners, `LabWindowGuard`, and HTML/Markdown renderers. |
| **Absorb Now (#2 · Stage 2)** | `BytesArtifactEncoder` (currently duplicated **4×** across `alfars-lab` [`7` files] and `alfars-warehouse` [`3` files]) | `alfars-warehouse::types` (core) | Eliminates 4 parallel byte-artifact encoder implementations via a single authoritative core helper replaced across all callers in one commit. |
| **Absorb Now (#3 · Stage 2)** | W3 decision/family replay & alias pagination (`replay_w3_decision_history`, `replay_w3_family_context`, `factor_warehouse_aliases`, `~430` prod LOC from `crates/alfars-lab/src/factor_warehouse.rs`) | `alfars-warehouse::legacy::w2_diag` | Co-locates warehouse-store pagination/replay with the quarantined W2/W3 registry without contaminating clean core modules. |
| **Reserved (Future L3 ADRs)** | `alfars-lab/src/trial_ledger.rs` (blocked by L2 `alfars-risk::effective_rank_eigen`); `alfars-lab/src/{factor_warehouse*.rs, factor_onboarding.rs, factor_cache.rs, research_stage_cache.rs, package.rs, strat_library.rs, strat_catalog_source.rs, controlled_opt_full_period.rs}`; `alfars-expr::legacy::{factor_warehouse, registry}`; `alfars-strat::legacy::factor_warehouse` | Deferred to subsequent L3 ADRs (`alfars-lab` / legacy drainage) | Pulling `trial_ledger.rs` or session-coupled `alfars-lab` modules now would introduce forbidden L2 `alfars-risk` or `AlfarsLab` session dependencies into Depth-1 `alfars-warehouse`. |
| **Rejected (Belongs Elsewhere)** | `run_declarative_test_batch`, `revise_policy`, `LabWindowGuard`, `factor_board.rs`, HTML/Markdown renderers, `factor_research.rs` workspace TOML, `factor_library.rs` static assets (`alfars-lab`); `alfars-mine` admission/cache; `FactorWarehouseCoordinatorAuthority` (moves *out* to `alfars-distributed`); L4 surfaces (`alfars-py`, `alfars-server`, `alfars-cli`); L1/L2 engines | Respective owning crates | Violates `alfars-warehouse`'s passive-registry boundary, introduces UI/orchestration/network coupling, or duplicates L1/L2 primitives. |

### 5. Non-Negotiable Structural Invariants

1. **Strict Acyclic 9-Module Core DAG + One-Way Quarantine**: `types` is a pure leaf; `fs_adapter` → `types`; `parquet_io` → `{types, fs_adapter}`; `query_index` → `{types, parquet_io}`; `store` → `{types, fs_adapter, parquet_io, query_index}`; `checkpoint` → `{types, fs_adapter, store}`; `promotion` → `store`; `retention` → `store`; `declarative` → `types`. Zero `mod.rs`, zero `#[path]`, zero `pub use *`, zero internal cycles, zero `core → legacy` edges, zero crate-root legacy re-exports, and `legacy_forbid_inherent_impls` mechanically locked in `tools/policy.toml`.
2. **Double Crate-Wide Legacy Exit & `13 prod / 1 dev` Manifest**: `"alfars-warehouse"` is removed from both `alfars_persistence::legacy::research_transfer` and `alfars_data::legacy::research` in `tools/policy.toml`; `FactorWarehouseCoordinatorAuthority` lives in `alfars-distributed`; core modules consume `0/4` legacy allowlists; `sha2`, `parking_lot`, `alfars-data[test-support]`, and `toml` are removed from `crates/alfars-warehouse/Cargo.toml`.
3. **Zero Unremediated Concurrency, TOCTOU, Isolation & Subprocess Defects**: All `10` verified defects are resolved — fail-closed `ProductionRo` across ordinary, declarative, and legacy execution checkpoint paths; read-only verification without `O_RDWR`/`sync_all`; lock-synchronized heads inspection without transient-`.tmp` ENOENT races; atomic `publication-generation.meta`; fail-closed `WarehouseAuthorityLease::Drop` clearing state *before* lock release; `Weak`-pruned `std::sync::Mutex` + `O_NOFOLLOW` lock protocol; L1 `fstatfs_fd` replacing `Command::new("stat")`; single unified atomic head writer + `renameat_noreplace`; synchronized `format` init + empty `staging/<attempt>` cleanup; and live cross-process lock verification tests executing real child assertions.
4. **Passive Registry Discipline & `Replace-Don't-Append` Absorption**: `alfars-warehouse` never embeds schedulers, `tokio`/`reqwest`, `alfars-risk`, raw OS crates, or UI renderers; Stage-2 absorption of `declarative.rs`, `BytesArtifactEncoder`, and W3 replay pagination deletes and delegates upstream duplicates in `alfars-lab` in the same commit.
5. **13th 7/7 `[strict_lint_ratchet]` Crate, CI `--lib` Coverage, Synchronized Python Surface & Stdlib-Only Oracle**: `#![forbid(unsafe_code)]`, 7/7 strict lints locked in `tools/policy.toml`, offline `--lib` + `public_api_contract.rs` + integration suites green in CI, 3-place synced `alfars.verify_artifact_closure`, `alfars.promote_warehouse_closure`, and `alfars.sweep_warehouse_blobs`, repaired `crates/alfars-py` warehouse bindings, and stdlib-only `warehouse_registry_oracle.py` + `test_warehouse_core.py` passing offline in CI.

## Alternatives Rejected

- **Keeping `FactorWarehouseCoordinatorAuthority` inside `alfars-warehouse` or quarantining it in `alfars_warehouse::legacy`**: `FactorWarehouseCoordinatorAuthority` has exactly one consumer (`crates/alfars-distributed/src/research.rs`) and is the sole reason `alfars-warehouse` remains pinned on `alfars_persistence::legacy::research_transfer`. Exposing a cluster-agnostic `WarehouseAuthorityLease` on `FactorWarehouseStore` and relocating the coordinator wrapper to `alfars-distributed` exits `research_transfer` cleanly while preserving reusable exclusive-authority locking.
- **Moving the 5 measurement enums (`FalseDiscoveryRateMethod`, `PowerStatus`, `OutOfSampleVerdict`, `AttemptPValue`, `MultipleTestingTrigger`) into `alfars_warehouse::legacy::w2_diag`**: Those five pure value enums are imported by `alfars-py` and `alfars-distributed`. Moving them into `legacy::w2_diag` would force L4 `alfars-py` and sibling L3 `alfars-distributed` onto a new `alfars_warehouse::legacy` allowlist. Keeping them in clean core `types` restricts both `legacy::w2_diag` and `legacy::execution_storage` strictly to `["alfars-lab"]`.
- **Splitting `alfars-warehouse` into multiple Cargo crates (e.g., `alfars-warehouse-core` + `alfars-warehouse-diag`)**: Adds workspace dependency churn without changing layer depth and complicates atomic retirement of quarantined W2/execution stacks. A strict Rust 2024 acyclic module DAG paired with `tools/policy.toml` quarantine and `legacy_forbid_inherent_impls` enforces identical compile-time and policy boundaries inside one crate.
- **Absorbing `alfars-lab::trial_ledger`, `run_declarative_test_batch`, or `factor_board.rs` into `alfars-warehouse`**: `trial_ledger` pulls L2 `alfars-risk::effective_rank_eigen`, while batch runners and HTML/Markdown renderers are active orchestration/presentation workloads belonging in `alfars-lab`. Keeping `alfars-warehouse` strictly passive preserves Depth-1 isolation and avoids pulling L2 risk solvers or UI rendering into the storage plane.
- **Deferring the 10 concurrency/TOCTOU/isolation/subprocess fixes until after legacy drainage**: Leaving a `ProductionRo` write bypass, a split-brain `Drop` ordering bug, a `Command::new("stat")` shell-out, and a 2-core CI race in production code undermines the registry's core isolation guarantee. Stage 1b closes all 10 defects immediately after Stage 1a establishes clean module boundaries.

## Staged Vertical Implementation Roadmap (Completed)

Implementation completed vertically across all four stages following caller-first specifications (`docs/developer/specifications/l3/alfars-warehouse/`) and algorithm design notes (`docs/developer/algorithms/l3/alfars-warehouse/`), keeping `make check` and `make test` green at every stage:

| Stage | Scope | Verified Exit Criteria |
|---|---|---|
| **Stage 1a: Dead-Code Pruning, Double Legacy Exit, Manifest Slimming & SCC Dissolution** *(Complete)* | Pruned dead code (`freeze_factor_cohort`, `with_promotion_receipt`, `4` orphaned `#[cfg(test)] pub fn`, `factor_warehouse_local_mine_tests.rs`, `9` unused L0b re-exports); dropped `sha2`, `parking_lot`, `alfars-data[test-support]`, and `toml` (`15/3 → 13/1`); exited `alfars_persistence::legacy::research_transfer` (introduced `WarehouseAuthorityLease` & relocated `FactorWarehouseCoordinatorAuthority` to `alfars-distributed`) and `alfars_data::legacy::research` (calendar-check trait replacement + unit-test decoupling); dissolved both SCCs into acyclic core (`types`, `fs_adapter/{unix,windows}`, `parquet_io`, `query_index`, `store`, `checkpoint`, `promotion`, `retention`) + policy-quarantined `legacy::{execution_storage, w2_diag}` (`LegacyExecutionStorageExt`, `["alfars-lab"]` allowlist, `0` `#[path]`, `0` `pub use *`, `51` core types locked in `legacy_forbid_inherent_impls`). | `0` internal cycles, `0` `#[path]`, `0` `pub use *`, `0/4` legacy allowlists in core, `2` crate-wide legacy exits (`research_transfer`, `alfars_data::legacy::research`), `13 prod / 1 dev` deps, workspace checks & tests green. |
| **Stage 1b: Concurrency/TOCTOU/Isolation/Subprocess Fixes, Test Repairs, 13th Strict Lint Ratchet & CI `--lib` Wiring** *(Complete)* | Remediated all `10/10` defects (`ProductionRo` guard on `execution_checkpoint*` + non-Linux stubs, `O_RDONLY` lock verification without `sync_all`, two-mode `HeadsValidationMode::{Concurrent, ExclusiveLocked}` + Linux VFS RCU `st_nlink == 0` concurrent-replace fix, atomic `publication-generation.meta`, fail-closed authority `Drop`, L1 `validate_local_filesystem` 19-magic table deleting `Command::new("stat")`, unified atomic head writer + `renameat_noreplace` promotion, unified in-process writer lock + `O_NOFOLLOW`, atomic `format` create-or-verify + unconditional empty `staging/<attempt>` cleanup, plus 6 audited Windows fixes); extracted `tests/cross_process_locks.rs` asserting live child `"1 passed; 0 failed"` & replaced external R/SciPy tests with offline deterministic vectors; removed prod `.expect()`, `unreachable!`, bare `#[allow]`, and `unused_self`; locked **13th / 21** 7/7 `[strict_lint_ratchet]` crate (**2nd L3 crate**); added `tests/public_api_contract.rs`; wired `alfars-warehouse --lib` into `Makefile` & `.github/workflows/ci.yml`. | All `10/10` concurrency/isolation/subprocess defects closed with regression & cross-process lock tests; `13/21` `[strict_lint_ratchet]`; `133/133` parallel `--lib` tests + `15/15` integration tests green offline in CI. |
| **Stage 2: Vertical Cross-Workspace Absorption (`Replace-Don't-Append`)** *(Complete)* | Vertically absorbed and replaced upstream duplicates in the same commit: (1) passive `DeclarativeFactorWarehouse` JSON registry & DTOs into clean core `declarative.rs` (`WarehouseMode`, L1 `write_bytes_atomic`, L0a `Sha256Sink`, pure civil calendar + `Date::from_civil` with zero `chrono`, clean core `alfars-expr`/`alfars-diag`); (2) `BytesArtifactEncoder<'a>` consolidating `6` parallel byte-slice encoders across `alfars-lab` & `alfars-warehouse` into core `types.rs`; (3) W3 decision/family replay & alias pagination into `legacy::w2_diag::replay`; expanded `legacy_forbid_inherent_impls` lock from `51` to **`80`** core nominal types. | **`-3,147 LOC` (`-3,030 prod / -117 test`)** net reduction in `alfars-lab` with `0` parallel stacks, `0` new deps (`13 prod / 1 dev`), `9`-module acyclic core complete, `138/138` `--lib` + `17/17` integration tests green. |
| **Stage 3 (Closeout): 3-Place Python Core Surface, Binding Repairs, Stdlib-Only Oracle & Living Docs** *(Complete)* | Exposed 3-place synced stateless Python core warehouse entrypoints **`alfars.verify_artifact_closure`**, **`alfars.promote_warehouse_closure`**, and **`alfars.sweep_warehouse_blobs`** (`crates/alfars-py/src/warehouse.rs`, `lib.rs`, `py-alfars/alfars/__init__.py`, `py-alfars/alfars/__init__.pyi`), giving `open_research_rw`, `open_production_ro`, `promotion`, and `retention` direct L4 callers; repaired all `17` audited classes in `factor_warehouse.rs` (`10`) & `cluster_warehouse.rs` (`7`) (`__repr__`, docstrings, getters on `GateEvidence` & `FactorReserveConfig`), fixed `declarative_warehouse.rs` (direct `alfars_warehouse::declarative` DTO imports, `inner.validate()`, structural `DeclarativeWarehouseError` mapping, `'md'` error msg, zero-clone `__repr__`, `8` reasoned `#[allow]` across all 3 files) and `test_research_public_surface.py:43`; created stdlib-only **`py-alfars/tests/oracles/warehouse_registry_oracle.py`** (4 families, zero `alfars`/`numpy`/optional deps) + CI-gated **`py-alfars/tests/test_warehouse_core.py`**; updated living documentation to Implemented status. | 3-place Python parity (`155` classes, `13` functions, `170` exports, `179` `.pyi` decls), repaired PyO3 warehouse bindings, stdlib-only oracle + `test_warehouse_core.py` green offline in CI, `make check` & `make test` 100% green. |

## Consequences

- **Expected Benefits**:
  - Establishes the workspace's **second decomposed & 7/7 `[strict_lint_ratchet]`-locked L3 crate (`13/21` total)** as an acyclic, `#![forbid(unsafe_code)]`, passive research artifact registry with **0/4 legacy allowlists in core** and **2 crate-wide legacy exits** (`research_transfer` `2 → 1`; `alfars_data::legacy::research` `9 → 8`).
  - Eliminates all **10 concrete concurrency, TOCTOU, isolation, and subprocess defects** — closing a live `ProductionRo` bypass, an authority split-brain `Drop` window, a `Command::new("stat")` production subprocess fork, and multi-core CI head-validation races — while restoring **`147+` previously unrun unit tests** and real cross-process lock verification to offline CI.
  - Breaks two massive monolith SCCs (`31,257` `src/` LOC across 5 giant files) into 9 focused domains plus strictly isolated `["alfars-lab"]` legacy modules, while consolidating `~2,930+` prod LOC of declarative registry, byte-encoder, and W3 pagination logic out of `alfars-lab`.
- **Trade-offs & Risks**:
  - **Cross-crate coordination in Stages 1a & 2**: Relocating `FactorWarehouseCoordinatorAuthority` to `alfars-distributed`, migrating `alfars-lab` callers onto `LegacyExecutionStorageExt` / `alfars_warehouse::legacy::*`, and vertically absorbing `DeclarativeFactorWarehouse` and `BytesArtifactEncoder` touches `alfars-distributed`, `alfars-lab`, and `alfars-py`; mitigated by caller-first specifications, staged commits, and `tools/check_policy.py`.
  - **Windows & Linux atomic filesystem parity**: Unifying atomic head publication, `O_NOFOLLOW` lock acquisition, and `validate_heads_directory_shape()` locking across Unix and Windows requires strict parity testing on both L1 `alfars-persistence` backends so no platform-specific stub silently bypasses `ProductionRo` or lock ordering.
  - **Quarantined legacy retention**: `legacy::w2_diag` and `legacy::execution_storage` remain temporarily inside `alfars-warehouse` under strict `["alfars-lab"]` allowlists until `alfars-lab` itself undergoes L3 decomposition, intentionally decoupling this milestone from a multi-crate rewrite of `alfars-lab`.

### Verified Baseline (`5aaf633`) vs. Implemented Architecture (ADR-018 Stages 1a–3 Complete)

| Metric | Pre-ADR-018 Baseline (Verified, `5aaf633`) | Implemented Architecture (Verified, ADR-018 Stages 1a–3) |
|---|---|---|
| `crates/alfars-warehouse` Layout & Footprint | `9` `src/` files (`31,257` LOC = `23,498` prod + `7,759` unit-test) + `2` `tests/` (`1,037` LOC) = **`32,294` Rust LOC**; `5` giant monoliths (`storage.rs` `15,524`, `diag.rs` `10,304`, `checkpoint` `1,749`, `windows` `1,669`, `diag_streamed` `1,316`); dead shells (`freeze_factor_cohort`, `with_promotion_receipt`, `4` test-only `pub fn`, `local_mine_tests.rs`) | **`17` `src/` files (`35,654` LOC)** across **9 acyclic core domains** (`types`, `fs_adapter/{unix,windows}`, `parquet_io`, `query_index`, `store`, `checkpoint`, `promotion`, `retention`, `declarative`) + **`2` quarantined `legacy/` subtrees** (`execution_storage`, `w2_diag/{streamed,replay}`) + thin `lib.rs` (`85` LOC) + **`4` integration suites (`1,988` LOC**: `public_api_contract`, `cross_process_locks`, `blob_retention_sweep`, `promotion_and_isolation`) = **`37,642` Rust LOC**; **`-3,147 LOC` (`-3,030 prod / -117 test`)** net reduction in `alfars-lab` (`Replace-Don't-Append`; 6 duplicate encoders collapsed into `BytesArtifactEncoder`) |
| Internal Module Graph | **2 hidden SCCs** `{storage ↔ checkpoint ↔ windows}` and `{diag ↔ diag_streamed}` via `4` `#[path]`, `3` `pub use *`, and split inherent `impl FactorWarehouseStore` | **`0` internal cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` core→legacy edges, `0` inherent core impls in `legacy/`** (`LegacyExecutionStorageExt` + **`80`** core nominal types locked in `legacy_forbid_inherent_impls`) |
| Production & Dev Dependencies | **`15` prod deps** (incl. `sha2`, `parking_lot`) + **`3` dev deps** (incl. unused `alfars-data[test-support]`, `toml`) | **`13` prod deps** (`sha2` → L0a `Sha256Sink`, `parking_lot` → `std::sync::Mutex`, zero `chrono`) + **`1` dev dep** (`tempfile`); clean core `alfars-persistence` only; `alfars-data` (`PanelWire`) strictly in `legacy::w2_diag` |
| Legacy Quarantine Hygiene | Consumes **`4` legacy allowlists** (`research_transfer`, `alfars_data::legacy::research`, `alfars_expr::legacy::factor_warehouse`, `alfars_diag::legacy::factor_evidence`); hosts `FactorWarehouseCoordinatorAuthority` for `alfars-distributed` | **Double crate-wide exit** (`research_transfer` `2 → 1`; `alfars_data::legacy::research` `9 → 8`); **`0/4` legacy allowlists in core**; `expr`/`diag` legacy strictly inside `legacy::w2_diag`; both `alfars_warehouse::legacy::*` allowlists restricted strictly to `["alfars-lab"]` (`0` allowlists needed by `alfars-py` or `alfars-distributed`) |
| Concurrency, Isolation, Lint Ratchet, CI & Oracle | **`10` verified concurrency/TOCTOU/isolation/subprocess defects** (incl. `ProductionRo` bypass, `O_RDWR` read path, `Command::new("stat")`, split-brain `Drop`, TOCTOU race, broken cross-process tests); `1` prod `.expect()`, `3` `unreachable!`, `16` bare `#[allow]`, `10` `unused_self`; NOT in `[strict_lint_ratchet]`; `--lib` unit tests unrun in CI; `0` standalone core Python warehouse fns; `0` independent oracle | All **`10/10` defects closed** (plus Linux VFS RCU `st_nlink == 0` fix & 6 Windows fixes); `#![forbid(unsafe_code)]` + **`13th / 21` 7/7 `[strict_lint_ratchet]` crate (2nd L3 crate)**; **`138` offline `--lib` tests + `17` integration tests (`155` active offline Rust tests)** wired in `Makefile` & CI; 3-place synced `alfars.verify_artifact_closure`, `alfars.promote_warehouse_closure`, `alfars.sweep_warehouse_blobs` (`155` classes, `13` fns, `170` exports, `179` `.pyi` decls); `17` repaired `factor_warehouse.rs`/`cluster_warehouse.rs` classes + `declarative_warehouse.rs` fixes; stdlib-only `warehouse_registry_oracle.py` + CI-gated `test_warehouse_core.py` |
