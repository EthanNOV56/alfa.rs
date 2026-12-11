# ADR-019: First-Principles L3 Expression Mining Plane (`alfars-mine`) Decomposition, L3 Depth-0 Promotion, 4-of-4 Legacy Exit, Half-Manifest Diet & Cross-Workspace Absorption

Status: Accepted / Implemented (Stages 1–3 Complete — Third Decomposed L3 Crate & Depth-0 Expression Mining Leaf; **100% Legacy-Free**, **`18/21` `#![forbid(unsafe_code)]`** & **14th / 21** 7/7 `[strict_lint_ratchet]` Crate; amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md), and [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md))

## Problem

With L0 decomposed into three strict crates ([ADR-007](ADR-007-l0-core-contracts-decomposition.md)), L1 split into two bidirectionally independent planes ([ADR-008](ADR-008-l1-data-plane-decomposition.md) and [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md)), all seven L2 pure-compute engines locked into `[strict_lint_ratchet]` ([ADR-010](ADR-010-l2-pure-compute-expression-plane-decomposition.md) through [ADR-016](ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md)), Depth-0 L3 `alfars-audit` decomposed into a 100% legacy-free governance leaf ([ADR-017](ADR-017-l3-governance-audit-plane-decomposition.md)), and Depth-1 L3 `alfars-warehouse` hardened and decomposed ([ADR-018](ADR-018-l3-research-artifact-registry-warehouse-decomposition.md)), Layer 3 decomposition advances to **`crates/alfars-mine`** — the workspace's expression mining plane.

Although `alfars-mine` currently sits at L3 Depth 2 in `Cargo.toml` because it imports `alfars-audit` and `alfars-warehouse`, a first-principles baseline audit at commit `e155229` (**`14` `src/` files / `10,560` Rust LOC** comprising `6,538` production + `4,022` unit-test LOC, **`0` `tests/` integration files**) reveals that both intra-L3 dependencies belong exclusively to a zero-caller dead v0 admission stub, alongside six severe structural, security, dependency, legacy, and CI defects:

1. **Two severe strongly connected components (SCCs) & `~1,600+` LOC zero-caller dead v0 surface**:
   - `gp.rs` and `source.rs` form a direct mutual import cycle (`gp.rs ↔ source.rs`), while crate root `lib.rs` anchors an eight-module hub-and-spoke SCC `{lib, source, gp, grammar, panel, run, execution, distributed}` (plus `2` `#[path]` test includes: `provider_v1_witness.rs` and `provider_tests.rs`).
   - Roughly **`1,600+` LOC** of v0 scaffolding has zero external production callers: `MineEngine::{new, run, resume, land}` and its 4 stateful fields, the `require_mine_admission` cluster (`MineAdmissionEvidence`, `MineCandidateDeclaration`, `derive_mine_declaration`, `mine_source_declaration_fingerprint`), `FactorPool` (carrying a latent bug in `try_admit` that returns `AdmissionResult::Added` without inserting into `entries`), `MetaLearningAnalyzer`, `ManualSource`, `ExternalModelSource`, `MineFingerprint`, `RollingMineRule`, `EquivalenceCheck`, and the thin `grammar::validate_against_grammar` stub.
2. **Four consumed legacy allowlists & a misplaced non-mining utility**:
   - `alfars-mine` consumes **four** legacy allowlists in `tools/policy.toml`:
     1. `alfars_expr::legacy::factor_warehouse` — used solely in dead `require_mine_admission`.
     2. `alfars_expr::legacy::registry` — used solely in dead `MineEngine::{new, run, resume, land}` and `require_mine_admission`.
     3. `alfars_diag::legacy::factor_evidence` — used solely by `alfars-lab`-exclusive `MinePhaseInputRecord` and `MineInputCheckpoint` (`~240` LOC, zero internal `alfars-mine` callers, carrying `alfars-lab` task-graph fields `stored_graph_id` / `stored_node_task_id`).
     4. `alfars_data::legacy::research` — used solely by `distributed.rs` (`execute_distributed_task`, `resume_distributed_task`), which accepts `&alfars_data::legacy::research::MiningTaskDataView` only to extract train/validation panels, returns, and fingerprints.
   - `source::simple_hash` has **zero** production callers inside `alfars-mine` yet is imported across `28` non-mining sites in `11` unrelated `alfars-lab` modules, creating artificial coupling from unrelated `alfars-lab` subsystems into `alfars-mine`.
3. **Bloated `20 prod / 4 dev` manifest & dead `unsafe` CUDA file (`gpu_similarity.rs`)**:
   - `crates/alfars-mine/Cargo.toml` carries **`20 prod / 4 dev`** dependencies: **`6` completely unused** (`ndarray`, `rand`, `rayon`, `tokio`, `approx`, `proptest`), **`3` dead-subtree-only** (optional `cudarc`, `alfars-audit`, `alfars-warehouse`), and **`4` replaceable** (`zeroize`, `sha2`, `chrono`, `alfars-data[test-support]`).
   - `gpu_similarity.rs` (`464` LOC) is gated `#[cfg(all(feature = "gpu", test))]` with **zero callers workspace-wide** — yet it is the sole reason `alfars-mine` depends on `cudarc`, propagates `alfars-mine/gpu` into `crates/alfars-lab/Cargo.toml:11`, occupies an entry in `tools/policy.toml [unsafe_audit.allowed_files]`, and prevents `crates/alfars-mine/src/lib.rs` from adopting `#![forbid(unsafe_code)]`.
4. **Security, arithmetic, duplication & lint-ratchet gaps**:
   - **Un-zeroized credential memory**: `llm::Secret(Vec<u8>)` lacks drop-time zeroization, and both HTTP paths construct un-zeroized `"Bearer "` authorization header strings.
   - **Raw credential filesystem bypass**: `provider.rs:513` opens `.env` secret files via raw `std::fs::File::open(path)`, bypassing L1 `alfars_persistence::fs::credential::read_secret_bytes` (no `O_NOFOLLOW`, owner/mode, single-link, or anti-TOCTOU checks).
   - **Unchecked arithmetic**: `run.rs:844` computes `self.train_evaluations + self.validation_evaluations` with unchecked `u64` addition.
   - **Structural duplication**: `run_gp_search` contains a `125`-line verbatim copy-paste of `finalize_drafts` (`execution.rs:144–268` vs. `execution.rs:339–467`); `7` ad-hoc SHA-256 wrappers duplicate L0a `Sha256Sink`; `validate_checked_grammar` and `classify_candidate` duplicate grammar checks.
   - **Lint debt**: `4` production `.expect()`, `3` production `unreachable!`, `6` bare `#[allow]` attributes without `reason`, `2` `unreachable_pub`, and `1` `clippy::unused_self` prevent locking `alfars-mine` into `[strict_lint_ratchet]`.
5. **`75` offline `--lib` unit tests excluded from `Makefile` & CI**:
   - `cargo test -p alfars-mine --lib` is omitted from `Makefile` and `.github/workflows/ci.yml` due to `2` stale pre-workspace `include_str!` paths (`tests.rs:1795–1796`: `../pybind.rs`, `../../../alfars/__init__.pyi`) and `1` stale `current_exe()` filter (`provider_tests.rs:281`: `"mine::provider::tests::local_mine_provider_environment_precedence"`), leaving `75` offline unit tests unrun in CI.
6. **Cross-workspace mining duplication, Python surface gaps & missing independent oracle**:
   - Three cohesive mining helper families are duplicated across `alfars-lab` and `alfars-distributed`: operator preflight (`alfars-lab/src/scheduler.rs:1933–1946`, `4` sites), triplicated GP seed derivation / `MineRunRecord` assembly & sealing / `MineExternalSourceBatch` builders / `resolve_recommended_expressions`, and triplicated Provider V2 checkpoint inspection & completed-source verification (`alfars-lab/src/{local_mine.rs, local_mine_named.rs}`).
   - Core grammar validation, allocation preflight, and deterministic GP mining lack standalone stateless Python entrypoints (`alfars.validate_mine_grammar`, `alfars.plan_mine_allocation`, `alfars.run_gp_mine`); `9` audited PyO3 classes across `crates/alfars-py/src/{mine.rs, ns/mine.rs, ns/cluster.rs}` and `py-alfars/alfars/__init__.pyi` carry missing `__repr__`/docstrings/getters, validation gaps, and loose typing; and no independent stdlib-only Python oracle verifies GP determinism, grammar admission, allocation bounds, or canonical/numeric similarity deduplication.

## Decision

Promote **`alfars-mine` from L3 Depth 2 to L3 Depth 0** (zero intra-L3 dependencies, parallel leaf alongside [`alfars-audit`](ADR-017-l3-governance-audit-plane-decomposition.md)) and decompose it into a **strictly acyclic 11-module, 100% legacy-free Rust 2024 expression mining core** (`error`, `hash`, `grammar`, `records`, `evaluator`, `gp`, `search`, `distributed`, `external`, `llm`, `provider` beneath a thin `lib.rs` facade — zero `alfars_mine::legacy` module, zero `mod.rs`, zero `#[path]`, zero `pub use *`, zero SCCs). Execute a **4-of-4 crate-wide legacy exit** making `alfars-mine` the workspace's **3rd 100% legacy-free crate** (after `alfars-risk` and `alfars-audit`) and **2nd 100% legacy-free L3 crate**; execute a **half-manifest dependency diet (`20 prod / 4 dev → 10 prod / 1 dev`)**; delete dead `gpu_similarity.rs` (`464` LOC) to enable **`#![forbid(unsafe_code)]` (`18/21` crates)** and shrink `cudarc` strictly to `["alfars-executor"]`; converge both v1 and v2 credentials onto L1 `alfars-persistence::fs::credential::{SecretBytes, read_secret_bytes}` to exit `heavy_deps.zeroize`; lock `alfars-mine` as the **14th / 21** 7/7 `[strict_lint_ratchet]` crate (**3rd L3 crate**) with offline `--lib` and integration CI coverage; vertically absorb three duplicated mining clusters from `alfars-lab` and `alfars-distributed` via `Replace-Don't-Append`; and close out with 3-place synchronized stateless Python core entrypoints, repaired PyO3 bindings, and an independent stdlib-only verification oracle.

### 1. Plane Identity, Negative Boundaries & L3 Depth-0 Promotion (D1)

- **L3 Depth-0 Expression Mining Leaf**:
  - `alfars-mine` is the workspace's single authoritative owner of **deterministic genetic-programming (GP) expression evolution (`xorshift64*` AST surgery, crossover, and mutation), checked-expression grammar admission, cached panel fitness evaluation (`EvalEngine` + `alfars-diag::{rank_ic, pearson_corr_opt}`), canonical and pairwise numeric similarity deduplication (`|corr| >= 0.95`), canonical mining request/record contracts and allocation preflight, and audited external LLM provider transport and checkpoints (v1 & v2) backed by L1 `alfars-persistence`**.
  - Deleting zero-caller `require_mine_admission` eliminates both `alfars-audit` and `alfars-warehouse` dependencies, promoting `alfars-mine` from L3 Depth 2 to **L3 Depth 0** — an independent L3 leaf depending strictly downward on L0, clean core L1, and clean core L2 (`alfars-expr`, `alfars-diag`) with **zero intra-L3 dependencies**.
- **Explicitly Forbidden Boundaries**:
  - **No warehouse admission registries or governance ledgers**: Artifact storage, promotion, and audit verification belong strictly to `alfars-warehouse` and `alfars-audit`.
  - **No session or TaskGraph orchestration**: `AlfarsLab::mine_*` workflows, `Journal`, `FoldResult`, `MinePhaseInputRecord` / `MineInputCheckpoint`, research cutoffs, and Hive panel acquisition belong strictly to `alfars-lab`.
  - **No distributed coordinator/worker HTTP loops**: Cluster dispatch, lease management, and `MiningTaskDataView` extraction belong strictly to `alfars-distributed`.
  - **No CUDA/GPU probes**: Optional `cudarc` acceleration is owned exclusively by L2 `alfars-executor` (`gpu_t1.rs`).
  - **No low-level crypto, secret, date, or async-runtime duplication**: Zero direct `zeroize`, `sha2`, `chrono`, `tokio`, `rayon`, `ndarray`, or `rand`; zero un-zeroized credential copies and zero raw `std::fs::File::open` calls on secret files.

### 2. 4-of-4 Crate-Wide Legacy Exit → 100% Legacy-Free `alfars-mine` (D2)

All four legacy allowlists currently consumed by `alfars-mine` are exited crate-wide with **zero `alfars_mine::legacy` module**:

1. **Exit #1 — `alfars_expr::legacy::factor_warehouse` (`4 → 3` workspace crates)**:
   - Direct-delete the zero-caller `require_mine_admission` cluster (`MineAdmissionEvidence`, `MineCandidateDeclaration`, `derive_mine_declaration`, `mine_source_declaration_fingerprint`), which is the sole consumer of `alfars_expr::legacy::factor_warehouse` (as well as `alfars-audit` and `alfars-warehouse`).
2. **Exit #2 — `alfars_expr::legacy::registry` (`5 → 4` workspace crates)**:
   - Direct-delete zero-caller `MineEngine::{new, run, resume, land}` (reducing `MineEngine` to a clean zero-field unit struct for its active static distributed methods) together with `require_mine_admission`.
3. **Exit #3 — `alfars_diag::legacy::factor_evidence` (`4 → 3` workspace crates)**:
   - Relocate `alfars-lab`-exclusive `MinePhaseInputRecord` and `MineInputCheckpoint` (`~240` LOC, zero internal `alfars-mine` callers, carrying `alfars-lab` task-graph fields `stored_graph_id` and `stored_node_task_id`) to `crates/alfars-lab/src/mine_phase.rs`.
4. **Exit #4 — `alfars_data::legacy::research` (`8 → 7` workspace crates)**:
   - Decouple `distributed.rs` (`MineEngine::execute_distributed_task`, `MineEngine::resume_distributed_task`) from `&alfars_data::legacy::research::MiningTaskDataView` onto a clean core `PortableMiningPhase` value struct constructed in `~12` lines at the sole caller (`crates/alfars-distributed/src/research.rs:1448`).
5. **Reverse-Relocation of Misplaced `source::simple_hash`**:
   - Move `source::simple_hash` (`28` non-mining call sites across `11` unrelated `alfars-lab` modules, `0` production uses inside `alfars-mine`) into `alfars-lab`, severing artificial coupling from unrelated `alfars-lab` modules into `alfars-mine`.
6. **Workspace Milestone**:
   - `alfars-mine` consumes **`0/4` legacy allowlists** and defines **zero `legacy/` module**, becoming the workspace's **3rd 100% legacy-free crate** (after `alfars-risk` and `alfars-audit`) and **2nd 100% legacy-free L3 crate**.

### 3. Half-Manifest Dependency Diet (`20/4 → 10/1`), `#![forbid(unsafe_code)]` (18/21) & L1 Secret Convergence (D3)

- **Dead `unsafe` Deletion & `#![forbid(unsafe_code)]` (`18/21` crates)**:
  - Delete zero-caller `gpu_similarity.rs` (`464` LOC), remove `cudarc` and the `[features] gpu` flag from `crates/alfars-mine/Cargo.toml`, and remove `"alfars-mine/gpu"` from `crates/alfars-lab/Cargo.toml:11`.
  - Shrink `tools/policy.toml [architecture.heavy_deps].cudarc` to `["alfars-executor"]`, shrink `[unsafe_audit.allowed_files]` from `4 → 3`, and add `crates/alfars-mine/src/lib.rs` to `[unsafe_audit.forbid_crates]` (**`18/21` crates**).
- **L1 Credential Convergence & `zeroize` Exit (`3 → 2` crates)**:
  - Add `SecretBytes::from_bytes(Vec<u8>) -> Self` in L1 `crates/alfars-persistence/src/fs/credential.rs` (amending [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md) strictly within L1 credential ownership).
  - Unify both `llm::Secret` (closing the un-zeroized `Vec<u8>` and `"Bearer "` header leak) and `provider::ProviderSecret` onto L1 `alfars_persistence::fs::credential::SecretBytes`, migrate `provider.rs:513` raw `.env` `std::fs::File::open` onto L1 `read_secret_bytes`, drop `zeroize` from `alfars-mine`, and shrink `tools/policy.toml [architecture.heavy_deps].zeroize` from `3 → 2` (`["alfars-persistence", "alfars-distributed"]`).
- **Half-Manifest Dependency Diet (`20 prod / 4 dev → 10 prod / 1 dev`)**:
  - **Drop `6` completely unused dependencies**: `ndarray`, `rand`, `rayon`, `tokio` (prod); `approx`, `proptest` (dev).
  - **Drop `3` dead-subtree-only dependencies**: optional `cudarc`, `alfars-audit`, `alfars-warehouse`.
  - **Replace `4` redundant dependencies**: `zeroize` (→ L1 `SecretBytes`), `sha2` (→ L0a `Sha256Sink`/`Sha256Hex`/`is_valid_sha256_hex`), `chrono` (→ L0a `Date::to_civil()`), and dev `alfars-data[test-support]` (→ inline 4-line test `ContractDecl`).
  - **Final manifest (`10 prod / 1 dev`)**: `alfars-core`, `alfars-contracts`, `alfars-data` (clean core only), `alfars-persistence` (clean core only), `alfars-expr` (clean core only), `alfars-diag` (clean core only), `reqwest`, `serde`, `serde_json`, `toml`; dev: `tempfile`.
- **Safety Ratchet & Offline CI Coverage**:
  - Eliminate all `4` prod `.expect()`, `3` prod `unreachable!`, `6` bare `#[allow]`, `2` `unreachable_pub`, and `1` `unused_self`, locking `crates/alfars-mine/src/lib.rs` as the **14th / 21** 7/7 `[strict_lint_ratchet]` crate (**3rd L3 crate**).
  - Repair the `2` stale `include_str!` paths (`tests.rs:1795–1796`) and `1` stale `current_exe()` filter (`provider_tests.rs:281`), add external `crates/alfars-mine/tests/public_api_contract.rs`, and wire `cargo test -p alfars-mine --lib` and `--test '*'` into `Makefile` and `.github/workflows/ci.yml`.

### 4. Strictly Acyclic 11-Module Rust 2024 Core DAG (D4)

Dissolve both SCCs (`gp ↔ source` and the 8-node `lib.rs` hub-and-spoke cycle) into **11 acyclic core modules** beneath a thin `lib.rs` facade (`0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` internal cycles, `0` `legacy/` modules, `#![forbid(unsafe_code)]`):

1. **`error`** *(pure leaf, `0` internal deps)*: `MineError` taxonomy (pruning dead warehouse-admission variants where zero callers remain) and error formatting.
2. **`hash`** *(pure leaf, `0` internal deps; L0a `Sha256Sink`/`Sha256Hex`/`is_valid_sha256_hex` + `Date::to_civil()`)*: Single authoritative domain-separated SHA-256 helpers and civil ISO date formatting replacing `7` ad-hoc SHA-256 wrappers and `chrono`.
3. **`grammar`** *(`→ {error}`)*: Unified checked-expression grammar validation (`validate_checked_grammar`, `classify_candidate` sharing one core checker), `CandidateExpr`, `SourceKind`, `SourceProvenance`, `PerturbationDecl`, `PerturbationSpec`, `SimplifyDecl`, and `ProvenanceLog`.
4. **`records`** *(`→ {error, hash, grammar}`)*: Canonical mining contracts and preflight — `MinePhase`, `MineRunRequest`, `MineRunRecord` (fixing unchecked `u64` addition at `run.rs:844` via `checked_add`), `MineCandidateScore`, `MineRunSourceDecl`, `MineExternalModelDecl`, `MineSourcePlanDecl`, `MineTaskAllocationPlan`, `MineGpExecutionDecl`, `MineExternalRequestPlan`, score/equivalence/external-candidate evidence, `MineExternalSourceBatch`, `mine_task_allocation_plan`, plus Stage-2 absorbed `MineRunRequest::validate_operators`, `derive_gp_seed`, `seal_mine_run_record`, and `resolve_recommended_expressions`.
5. **`evaluator`** *(`→ {error, grammar}`)*: `CheckedFitnessEvaluator`, cached `PanelFitnessEvaluator`, `PanelCacheStats`, and clean correlation delegating directly to L2 `alfars_diag::{rank_ic, pearson_corr_opt}`.
6. **`gp`** *(`→ {error, grammar, records}`)*: Deterministic `xorshift64*` GP tree generator, crossover/mutation operators, `GpSource`, `GpSourceConfig`, and `gp_execution_decl` (cycle with `source.rs` permanently eliminated).
7. **`search`** *(`→ {error, grammar, records, evaluator, gp}`)*: `GpSearchResult`, `ExternalSearchResult`, `run_gp_search`, `run_external_search`, and a single deduplicated `finalize_candidates` + pairwise `|corr| >= 0.95` numeric equivalence clustering pass (collapsing the `125`-line verbatim copy-paste in `execution.rs`).
8. **`distributed`** *(`→ {error, hash, records, evaluator, gp, search}`)*: Clean core `PortableMiningPhase`, `DistributedMineDiscoveryPayload`, `DistributedMineCheckpoint`, `validate_distributed_mine_result`, and `MineEngine::{execute_distributed_task, resume_distributed_task}` on zero-field unit struct `MineEngine` (zero `alfars_data::legacy::research`).
9. **`external`** *(`→ {error, hash, grammar, records}`)*: Shared `reqwest::blocking` non-redirect HTTP client, `read_bounded`, L1 `SecretBytes` + `read_secret_bytes` credential loading (zeroized authorization headers), and OpenAI chat-completions request/response envelope shared across v1 and v2.
10. **`llm`** *(`→ {error, hash, grammar, records, external}`)*: External LLM v1 protocol and L1 `CheckpointStore` persistence serving `alfars-lab::scheduler`.
11. **`provider`** *(`→ {error, hash, grammar, records, external}`)*: External LLM v2 named TOML profiles, L1-secured `.env` resolution, 3-state CAS checkpoint, plus Stage-2 absorbed `inspect_provider_checkpoint`, `verify_completed_provider_source`, and `MineProviderSelection` serving `alfars-lab::local_mine`.

#### Target Core Topology (ADR-019)

```mermaid
flowchart TB
    subgraph CORE["L3 Depth-0 · alfars-mine (Acyclic 11-Module Rust 2024 Core DAG · 100% Legacy-Free · #![forbid(unsafe_code)])"]
        err["error (MineError · Pure Leaf)"]
        hsh["hash (Domain SHA-256 via L0a Sha256Sink · Date::to_civil ISO · Pure Leaf)"]
        grm["grammar (validate_checked_grammar · classify_candidate · CandidateExpr · Provenance)"]
        rec["records (MineRunRequest · MineRunRecord · Allocation Plan · Stage 2 Seed/Seal/Recommend)"]
        evl["evaluator (CheckedFitnessEvaluator · PanelFitnessEvaluator · PanelCacheStats · diag corr)"]
        gp["gp (xorshift64* Tree Evolution · Crossover/Mutation · GpSource · gp_execution_decl)"]
        src["search (run_gp_search · run_external_search · Single finalize_candidates · Numeric Dedup)"]
        dst["distributed (PortableMiningPhase · DistributedMinePayload/Checkpoint · Unit MineEngine)"]
        ext["external (Blocking Non-Redirect HTTP · read_bounded · L1 SecretBytes · OpenAI Envelope)"]
        llm["llm (External LLM v1 Protocol · L1 CheckpointStore · Serves alfars-lab::scheduler)"]
        prv["provider (Provider v2 TOML Profiles · L1 .env Secret · 3-State CAS · Stage 2 Inspection)"]

        grm --> err
        rec --> err
        rec --> hsh
        rec --> grm
        evl --> err
        evl --> grm
        gp --> err
        gp --> grm
        gp --> rec
        src --> err
        src --> grm
        src --> rec
        src --> evl
        src --> gp
        dst --> err
        dst --> hsh
        dst --> rec
        dst --> evl
        dst --> gp
        dst --> src
        ext --> err
        ext --> hsh
        ext --> grm
        ext --> rec
        llm --> err
        llm --> hsh
        llm --> grm
        llm --> rec
        llm --> ext
        prv --> err
        prv --> hsh
        prv --> grm
        prv --> rec
        prv --> ext
    end

    subgraph UP["Upstream Dependencies (10 Prod / 1 Dev · Zero Intra-L3 · Zero Legacy · Zero cudarc/zeroize/tokio)"]
        l2["L2 Clean Core (alfars-expr EvalEngine/AST · alfars-diag rank_ic/pearson_corr_opt)"]
        l1["L1 Clean Core (alfars-data Panel/ColumnSlice · alfars-persistence SecretBytes/CheckpointStore)"]
        l0["L0a alfars-core (Sha256Sink · Date::to_civil · Codecs) + L0b alfars-contracts (Domain IDs)"]
        net["HTTP & Serialization (reqwest blocking · serde · serde_json · toml)"]
    end

    evl --> l2
    evl --> l1
    grm --> l2
    gp --> l2
    ext --> l1
    ext --> net
    llm --> l1
    prv --> l1
    prv --> net
    CORE --> l0
```

### 5. Cross-Workspace Absorption, Reserved & Rejected Boundaries (`Replace-Don't-Append`) (D5)

Every candidate mining helper across the workspace is assigned an explicit disposition:

| Disposition | Capability & Source Location | Target / Owning Crate | Architectural Rationale |
|---|---|---|---|
| **Absorb Now (#1 · Stage 2)** | `preflight_mine_operator_request` (`crates/alfars-lab/src/scheduler.rs:1933–1946`, `4` call sites) | `alfars-mine::records` (`MineRunRequest::validate_operators`) | Closed-vocabulary operator validation is a pure mining request invariant with zero `AlfarsLab` session state. |
| **Absorb Now (#2 · Stage 2)** | Triplicated `derive_gp_seed`, triplicated `MineRunRecord` assembly/sealing (`distributed.rs` + `2` sites in `scheduler.rs`), duplicated `MineExternalSourceBatch` completion/ID builders (`scheduler.rs`), and triplicated `resolve_recommended_expressions` (`local_mine.rs`, `local_mine_named.rs`, `alfars-distributed/src/research.rs`) | `alfars-mine::records` (`derive_gp_seed`, `seal_mine_run_record`, batch builders, `resolve_recommended_expressions`) | Eliminates 3× drift across `alfars-mine`, `alfars-lab`, and `alfars-distributed` behind a single deterministic canonical record authority. |
| **Absorb Now (#3 · Stage 2)** | Triplicated Provider V2 checkpoint inspection, completed-source verification, and `MineProviderSelection` (`crates/alfars-lab/src/{local_mine.rs, local_mine_named.rs}`) | `alfars-mine::provider` (`inspect_provider_checkpoint`, `verify_completed_provider_source`, `MineProviderSelection`) | Co-locates Provider V2 checkpoint verification and profile selection with the Provider V2 protocol owner while keeping `AlfarsLab` session orchestration outside `alfars-mine`. |
| **Reserved (Deferred to `alfars-lab` ADR)** | `DirectedMineCandidate`, `directed_definition`, `expand_directed_definitions` (`crates/alfars-lab/src/local_mine.rs:63–205`) | Deferred to `alfars-lab` ADR | `directed_definition` imports `alfars_expr::legacy::{factor_warehouse, registry}`; absorbing it now would break `alfars-mine`'s 100% legacy-free Depth-0 guarantee. |
| **Rejected (Belongs Elsewhere)** | `AlfarsLab::mine_*` workflows, `Journal`, `FoldResult`, `run_mine` TaskGraph wiring, `local_mine_named*.rs` test harness, `local_mine_inputs.rs` Hive/legacy acquisition (`alfars-lab` / `alfars-data`); `DistributedResearchCoordinator` (`alfars-distributed`); ex-post factor correlation & warehouse admission (`alfars-diag` / `alfars-warehouse` / `alfars-lab`); PyO3 bindings (`alfars-py`); **reverse-rejected `source::simple_hash`** (moves *out* to `alfars-lab`) | Respective owning crates | Violates L3 Depth-0 isolation, re-introduces legacy/session/network-coordinator coupling, or has zero mining semantics. |

### 6. Non-Negotiable Structural Invariants

1. **L3 Depth-0 Promotion & Strict Acyclic 11-Module Core DAG**: Zero dependencies on `alfars-audit`, `alfars-warehouse`, `alfars-lab`, or `alfars-distributed`; `error` and `hash` are pure leaves; `0` internal cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, and `0` `legacy/` modules.
2. **4-of-4 Legacy Exit & 100% Legacy-Free Crate**: `"alfars-mine"` is removed from all four `tools/policy.toml [architecture.legacy_quarantine]` allowlists (`alfars_expr::legacy::factor_warehouse`, `alfars_expr::legacy::registry`, `alfars_diag::legacy::factor_evidence`, `alfars_data::legacy::research`); `MinePhaseInputRecord` / `MineInputCheckpoint` and `simple_hash` live in `alfars-lab`; `distributed.rs` consumes clean core `PortableMiningPhase`.
3. **Half-Manifest Diet (`10 prod / 1 dev`), `#![forbid(unsafe_code)]` (`18/21`) & L1 Secret Hygiene**: Dead `gpu_similarity.rs` deleted; `cudarc` shrunk to `["alfars-executor"]`; `[unsafe_audit.allowed_files]` shrunk `4 → 3`; `alfars-mine` added to `[unsafe_audit.forbid_crates]`; `alfars-mine/gpu` removed from `alfars-lab/Cargo.toml:11`; `zeroize` exited (`3 → 2`) via L1 `SecretBytes::from_bytes` + `read_secret_bytes` (zero un-zeroized secrets or raw `.env` `File::open`); `ndarray`, `rand`, `rayon`, `tokio`, `sha2`, `chrono`, `approx`, `proptest`, and `alfars-data[test-support]` removed.
4. **Arithmetic, Deduplication & `Replace-Don't-Append` Integrity**: `run.rs:844` uses checked `u64` addition; `execution.rs` `125`-line copy-paste collapsed into a single `search::finalize_candidates`; `7` ad-hoc SHA-256 wrappers unified in `hash.rs`; Stage-2 absorbed groups delete and replace upstream duplicates in `alfars-lab` and `alfars-distributed` in the same commit.
5. **14th 7/7 `[strict_lint_ratchet]` Crate, Offline CI Coverage, Synchronized Python Surface & Stdlib-Only Oracle**: Zero prod `.expect()`, `unreachable!`, unreasoned `#[allow]`, `unreachable_pub`, or `unused_self`; offline `--lib` (`75+` tests) and `tests/public_api_contract.rs` wired into `Makefile` & CI; 3-place synced `alfars.validate_mine_grammar`, `alfars.plan_mine_allocation`, and `alfars.run_gp_mine`; repaired `9` PyO3 mining classes + `.pyi` stubs; and stdlib-only `mining_gp_oracle.py` + CI-gated `test_mine_core.py`.

## Alternatives Rejected

- **Keeping `require_mine_admission` inside `alfars-mine` (or quarantining it in `alfars_mine::legacy`)**: `require_mine_admission` has zero external callers workspace-wide yet pins `alfars-mine` to L3 Depth 2 (`alfars-audit` + `alfars-warehouse`) and keeps two `alfars_expr::legacy::*` allowlists alive. Direct deletion strictly follows the workspace disposition rule (zero callers → delete) and unlocks L3 Depth-0 promotion.
- **Quarantining `MinePhaseInputRecord` / `MineInputCheckpoint` inside `alfars_mine::legacy`**: Both records carry `alfars-lab` task-graph identifiers (`stored_graph_id`, `stored_node_task_id`), have zero internal `alfars-mine` callers, and are the sole reason `alfars-mine` consumes `alfars_diag::legacy::factor_evidence`. Relocating them to `crates/alfars-lab/src/mine_phase.rs` aligns ownership with their sole consumer and enables a 100% legacy-free `alfars-mine`.
- **Retaining optional `gpu_similarity.rs` / `cudarc` behind `#[cfg(feature = "gpu")]`**: The 464-LOC file is compiled only under `#[cfg(all(feature = "gpu", test))]` with zero callers anywhere in the workspace. Retaining dead `unsafe` CUDA code blocks `#![forbid(unsafe_code)]`, keeps an unnecessary entry in `[unsafe_audit.allowed_files]`, and fragments CUDA ownership away from L2 `alfars-executor`.
- **Keeping `zeroize` and raw `std::fs::File::open` directly in `alfars-mine`**: Violates [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md) owning-layer credential encapsulation and leaves `llm::Secret` un-zeroized while `provider.rs:513` bypasses OS permission/symlink/anti-TOCTOU checks. Adding `SecretBytes::from_bytes(Vec<u8>)` to L1 `alfars-persistence::fs::credential` unifies both protocols, fixes both security defects, and removes `alfars-mine` from `heavy_deps.zeroize`.
- **Absorbing `DirectedMineCandidate` / `directed_definition` / `expand_directed_definitions` in Stage 2**: `directed_definition` (`alfars-lab/src/local_mine.rs:63–205`) depends on `alfars_expr::legacy::{factor_warehouse, registry}`. Absorbing it now would immediately re-contaminate a 100% legacy-free crate; reserving it for the `alfars-lab` ADR keeps the boundary clean.
- **Merging external LLM v1 (`llm`) and Provider v2 (`provider`) protocols into one wire format now**: `llm` serves active `alfars-lab::scheduler` checkpoints over `CheckpointStore`, while `provider` serves `alfars-lab::local_mine` named TOML profiles and 3-state CAS checkpoints. Extracting shared HTTP, bounded-read, L1 `SecretBytes`, and OpenAI envelope plumbing into `external` removes all transport duplication without breaking active v1 or v2 consumers.

## Staged Vertical Implementation Roadmap (Stages 1–3 — Complete)

Implementation proceeded vertically across three stages following caller-first specifications (`docs/developer/specifications/l3/alfars-mine/`) and algorithm design notes (`docs/developer/algorithms/l3/alfars-mine/`), keeping `make check` and `make test` green at every stage:

| Stage | Scope | Verified Exit Results |
|---|---|---|
| **Stage 1: Dead-Surface Pruning, 4-of-4 Legacy Exit, Half-Manifest Diet, Security Fixes, Acyclic 11-Module DAG, `#![forbid(unsafe_code)]` & 14th Strict Lint Ratchet** *(Complete)* | Deleted dead v0 surface (`~1,600+` LOC) & dead `gpu_similarity.rs` (`464` LOC); dropped `alfars-mine/gpu` from `alfars-lab/Cargo.toml`; exited all 4 legacy allowlists (`MinePhaseInputRecord`/`MineInputCheckpoint` + `simple_hash` → `alfars-lab/src/mine_phase.rs`, `PortableMiningPhase` adapter in `alfars-distributed/src/research.rs`); shrunk manifest `20/4 → 10/1`; added L1 `SecretBytes::from_bytes` & unified `llm::Secret` + `provider.rs` `.env` reads onto L1 `SecretBytes`/`read_secret_bytes` (exiting `zeroize`); dissolved both SCCs into acyclic 11-module Rust 2024 core DAG (`error`, `hash`, `grammar` pure leaves); collapsed `125`-line `execution.rs` copy-paste & fixed checked `u64` adds; unified `7` SHA-256 helpers in `hash.rs` & grammar checks in `grammar.rs`; repaired stale `include_str!` / `current_exe()` tests, added `tests/public_api_contract.rs`, wired `-p alfars-mine` into `Makefile` & CI; locked `#![forbid(unsafe_code)]` (`18/21`) & **14th / 21** 7/7 `[strict_lint_ratchet]` crate. | `0` internal cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` `legacy/` modules, `0/4` legacy allowlists consumed, `0` intra-L3 deps (Depth-0 leaf), `10 prod / 1 dev` deps, `cudarc = ["alfars-executor"]`, `zeroize` `3 → 2`, `18/21` `forbid(unsafe_code)`, `14/21` `[strict_lint_ratchet]`, `49` `--lib` + `6` contract tests green in CI. |
| **Stage 2: Vertical Cross-Workspace Absorption (`Replace-Don't-Append`)** *(Complete)* | Vertically absorbed and replaced all upstream duplicates in the same commit: (1) `preflight_mine_operator_request` (`4` sites) → `MineRunRequest::validate_operators` (`records.rs`); (2) triplicated `derive_gp_seed`, `MineRunRecord` assembly/sealing, `MineExternalSourceBatch` builders, and `resolve_recommended_expressions` across `alfars-lab` & `alfars-distributed` → `records.rs`; (3) triplicated Provider V2 checkpoint inspection, completed-source verification, and `MineProviderSelection` across `alfars-lab/src/{local_mine.rs, local_mine_named.rs}` → `provider.rs`. | Net **`-175 LOC`** upstream reduction (`alfars-lab` `-169 LOC`, `alfars-distributed` `-6 LOC`) + **`-64` prod LOC** in `distributed.rs` across `17` deduplicated sites (`0` parallel stacks, `0` zero-caller `pub` symbols, unchanged `10 prod / 1 dev` deps); `55` `--lib` + `7` contract tests green with 0-bit SHA-256 golden parity. |
| **Stage 3 (Closeout): 3-Place Python Core Surface, Binding Repairs, Stdlib-Only Oracle & Living Docs** *(Complete)* | Exposed 3-place synced stateless Python core mining entrypoints **`alfars.validate_mine_grammar`**, **`alfars.plan_mine_allocation`**, and **`alfars.run_gp_mine`** (`crates/alfars-py/src/{mine.rs, lib.rs}`, `py-alfars/alfars/__init__.py`, `py-alfars/alfars/__init__.pyi`); repaired audited defects across all `9` classes in `crates/alfars-py/src/{mine.rs, ns/mine.rs, ns/cluster.rs}` & `.pyi` (`__repr__`, docstrings, `10` `MineConfig` getters, non-bool/non-empty validation, `expand_tilde`, `Literal`/`Sequence`/`dict[str, Any]` precision, reasoned `#[allow]`) plus `_MockMLWorker` test race fix; created independent stdlib-only **`py-alfars/tests/oracles/mining_gp_oracle.py`** (`1,503` LOC, `5` families) + CI-gated **`py-alfars/tests/test_mine_core.py`** (`24` test cases) & **`test_local_mining_lifecycle.py`** wired in `Makefile` & CI; updated living developer documentation. | 3-place Python parity verified (`155` classes, `16` functions, `173` exports, `182` `.pyi` decls), all `9` PyO3 mining classes repaired, stdlib-only oracle hermetic under import blocker, `make check` & `make test` 100% green. |

## Consequences

- **Expected Benefits**:
  - Promotes `alfars-mine` to **L3 Depth 0** (parallel leaf alongside `alfars-audit`) and establishes the workspace's **3rd 100% legacy-free crate** (**2nd 100% legacy-free L3 crate**), shrinking four workspace legacy allowlists (`alfars_expr::legacy::{factor_warehouse, registry}`, `alfars_diag::legacy::factor_evidence`, `alfars_data::legacy::research`).
  - Cuts the dependency manifest in half (`20 prod / 4 dev → 10 prod / 1 dev`), isolates `cudarc` strictly to `alfars-executor`, expands `#![forbid(unsafe_code)]` to **`18/21`** crates, closes two real credential security gaps via L1 `SecretBytes` / `read_secret_bytes`, and locks the **14th / 21** 7/7 `[strict_lint_ratchet]` crate (**3rd L3 crate**).
  - Eliminates both internal SCCs, `~1,600+` LOC of dead v0 code (including a latent `FactorPool::try_admit` bug), `464` LOC of dead unsafe CUDA code, a `125`-line verbatim copy-paste, unchecked `u64` arithmetic, and `28` spurious `simple_hash` imports from unrelated `alfars-lab` modules, while restoring `75+` previously unrun unit tests to offline CI.
- **Trade-offs & Risks**:
  - **Cross-crate coordination in Stages 1 & 2**: Moving `MinePhaseInputRecord` / `MineInputCheckpoint` and `simple_hash` to `alfars-lab`, adding the `~12`-line `PortableMiningPhase` adapter in `alfars-distributed/src/research.rs:1448`, adding `SecretBytes::from_bytes` to L1 `alfars-persistence`, removing `alfars-mine/gpu` from `alfars-lab/Cargo.toml:11`, and deduplicating three helper groups across `alfars-lab` and `alfars-distributed` requires synchronized commits; mitigated by caller-first specs and `tools/check_policy.py`.
  - **Retaining v1 (`llm`) alongside v2 (`provider`)**: Supporting both active external LLM protocols adds one peer module over a shared `external` transport layer, intentionally avoiding breaking `alfars-lab::scheduler` until `alfars-lab` undergoes its own L3 decomposition.
  - **Deferred `DirectedMineCandidate` absorption**: Keeping `directed_definition` in `alfars-lab` leaves one mining-adjacent helper outside `alfars-mine` temporarily, deliberately prioritizing a 100% legacy-free Depth-0 `alfars-mine` over premature coupling to `alfars_expr::legacy::*`.

### Verified Baseline (`e155229`) vs. Implemented State (ADR-019 Stages 1–3 Complete)

| Metric | Pre-ADR-019 Baseline (Verified, `e155229`) | Implemented State (ADR-019 Stages 1–3 Verified) |
|---|---|---|
| `crates/alfars-mine` Layout & Footprint | `14` `src/` files (`10,560` LOC = `6,538` prod + `4,022` unit-test), `0` `tests/` files; `~1,600+` LOC zero-caller dead v0 surface + `464` LOC dead `gpu_similarity.rs` + `125`-line verbatim `execution.rs` copy-paste | **`12` `src/` files (`8,386` LOC = `5,520` prod + `2,866` unit-test; `-2,174` `src/` LOC / `-1,018` prod LOC)** + **`tests/public_api_contract.rs` (`934` LOC)**; zero dead v0 surface, zero `gpu_similarity.rs`, single `search::finalize_candidates`, unified `hash` & `grammar`, plus Stage-2 vertical absorption deleting **`-175 LOC`** across `alfars-lab` (`-169`) & `alfars-distributed` (`-6`) and **`-64` prod LOC** in `distributed.rs` |
| Layer Depth & Internal Module Graph | **L3 Depth 2** (depends on `alfars-audit` & `alfars-warehouse` solely via dead `require_mine_admission`); **2 severe SCCs** (`gp ↔ source` + 8-node `lib.rs` hub-and-spoke) + `2` `#[path]` test includes | **L3 Depth 0** (zero intra-L3 deps, parallel leaf alongside `alfars-audit`); **strict acyclic 11-module Rust 2024 core DAG** (`0` cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` `legacy/` modules) |
| Production & Dev Dependencies | **`20` prod deps** (`6` unused: `ndarray`, `rand`, `rayon`, `tokio` + `2` dev `approx`, `proptest`; `3` dead-only: `cudarc`, `alfars-audit`, `alfars-warehouse`; `4` replaceable: `zeroize`, `sha2`, `chrono`, `alfars-data[test-support]`) + **`4` dev deps** | **`10` prod deps** (`alfars-core`, `alfars-contracts`, clean `alfars-data`, clean `alfars-persistence`, clean `alfars-expr`, clean `alfars-diag`, `reqwest`, `serde`, `serde_json`, `toml`) + **`1` dev dep** (`tempfile`); `cudarc = ["alfars-executor"]`; `zeroize` shrunk `3 → 2` |
| Legacy Quarantine Hygiene | Consumes **`4` legacy allowlists** (`alfars_expr::legacy::{factor_warehouse, registry}`, `alfars_diag::legacy::factor_evidence`, `alfars_data::legacy::research`); hosts misplaced `simple_hash` (`28` non-mining sites in `alfars-lab`) | **4-of-4 crate-wide legacy exit → 100% legacy-free** (**0** consumed allowlists, **0** `alfars_mine::legacy` module; **3rd** 100% legacy-free crate workspace-wide, **2nd** in L3); `MinePhaseInputRecord`/`MineInputCheckpoint` & `simple_hash` relocated to `alfars-lab/src/mine_phase.rs`; `PortableMiningPhase` adapter in `alfars-distributed` |
| Security, Safety Ratchet, CI & Oracle | Un-zeroized `llm::Secret` & `"Bearer "` header; raw `.env` `File::open` (`provider.rs:513`); unchecked `u64` add (`run.rs:844`); dead `unsafe` `gpu_similarity.rs` (`4` prod `.expect()`, `3` `unreachable!`, `6` bare `#[allow]`, `2` `unreachable_pub`, `1` `unused_self`); NOT in `forbid_crates` or `[strict_lint_ratchet]`; `75` `--lib` tests unrun in CI; `0` standalone core Python mining fns; `0` independent oracle | L1 `SecretBytes::from_bytes` + `read_secret_bytes` across v1 & v2; checked `u64` arithmetic; **`#![forbid(unsafe_code)]` (`18/21`)** & **`14th / 21` 7/7 `[strict_lint_ratchet]` crate (3rd L3 crate)**; `55` offline `--lib` (+ `3` ignored) + `7` `public_api_contract` tests wired in `Makefile` & CI; 3-place synced `alfars.validate_mine_grammar`, `alfars.plan_mine_allocation`, `alfars.run_gp_mine` (`155` classes, `16` fns, `173` exports, `182` `.pyi` decls) + `9` repaired PyO3 classes; stdlib-only `mining_gp_oracle.py` (`1,503` LOC, `5` families) + CI-gated `test_mine_core.py` (`24` tests) & `test_local_mining_lifecycle.py` |
