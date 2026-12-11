# `alfars-mine` Architecture

> Layer: **L3 Business / Expression Mining Plane (`alfars-mine`, Depth-0 L3 Leaf · Third Decomposed L3 Crate · 100% Legacy-Free)** · Governing ADR: [ADR-019](../../../decisions/ADR-019-l3-expression-mining-plane-decomposition.md) (**Accepted / Implemented — Stages 1–3 Complete**)
> Specifications: [core-gp-search-and-distributed.md](../../../specifications/l3/alfars-mine/core-gp-search-and-distributed.md) · [external-providers-and-llm.md](../../../specifications/l3/alfars-mine/external-providers-and-llm.md) · Algorithm & Oracle: [gp-similarity-dedup-and-oracle.md](../../../algorithms/l3/alfars-mine/gp-similarity-dedup-and-oracle.md)

## Purpose & Responsibility Boundaries

- **Owns (Target — ADR-019)**:
  - **Deterministic GP expression evolution, checked-expression grammar admission, cached panel fitness evaluation, canonical and pairwise numeric similarity deduplication, canonical mining request/record contracts & allocation preflight, and audited external LLM provider transport/checkpoints (v1 & v2)** at **L3 Depth 0** (zero intra-L3 dependencies, parallel leaf alongside [`alfars-audit`](alfars-audit.md)):
    - **Native error taxonomy (`error`)**: Pure leaf `MineError` with zero internal dependencies.
    - **Canonical hashing & civil date formatting (`hash`)**: Pure leaf consolidating domain-separated SHA-256 digests over L0a `alfars_core::codec::canonical_json::{Sha256Sink, Sha256Hex, is_valid_sha256_hex}` and ISO civil date formatting via L0a `Date::to_civil()` (eliminating `7` ad-hoc SHA-256 wrappers, `sha2`, and `chrono`).
    - **Checked-expression grammar & provenance (`grammar`)**: Single unified grammar validation engine (`validate_checked_grammar`, `classify_candidate`) over clean core L2 [`alfars-expr`](../l2/alfars-expr.md), paired with `CandidateExpr`, `SourceKind`, `SourceProvenance`, `PerturbationDecl`, `PerturbationSpec`, `SimplifyDecl`, and `ProvenanceLog`.
    - **Canonical mining contracts, preflight & sealing (`records`)**: `MinePhase`, `MineRunRequest`, `MineRunRecord` (checked `u64` arithmetic), `MineCandidateScore`, `MineRunSourceDecl`, `MineExternalModelDecl`, `MineSourcePlanDecl`, `MineTaskAllocationPlan`, `MineGpExecutionDecl`, `MineExternalRequestPlan`, score/equivalence/external-candidate evidence, `MineExternalSourceBatch`, `mine_task_allocation_plan`, plus Stage-2 absorbed `MineRunRequest::validate_operators`, `derive_gp_seed`, `seal_mine_run_record`, and `resolve_recommended_expressions`.
    - **Cached panel fitness evaluation (`evaluator`)**: `CheckedFitnessEvaluator`, `PanelFitnessEvaluator`, `PanelCacheStats`, and clean correlation delegating directly to L2 [`alfars-diag`](../l2/alfars-diag.md) (`rank_ic`, `pearson_corr_opt`) over clean core L1 [`alfars-data`](../l1/alfars-data.md) `Panel`/`ColumnSlice` and L2 `EvalEngine`.
    - **Deterministic genetic-programming search engine (`gp`)**: `xorshift64*` AST tree generation, crossover/mutation surgery, `GpSource`, `GpSourceConfig`, and `gp_execution_decl` — cleanly acyclic with zero back-edges into `source` or crate root.
    - **Unified search execution & numeric deduplication (`search`)**: `GpSearchResult`, `ExternalSearchResult`, `run_gp_search`, `run_external_search`, and a single deduplicated `finalize_candidates` + pairwise `|corr| >= 0.95` numeric equivalence clustering pass.
    - **Distributed worker mining contract (`distributed`)**: Clean core `PortableMiningPhase`, `DistributedMineDiscoveryPayload`, `DistributedMineCheckpoint`, `validate_distributed_mine_result`, and static `MineEngine::{execute_distributed_task, resume_distributed_task}` on zero-field unit struct `MineEngine` (zero `alfars_data::legacy::research`).
    - **Shared external LLM transport & L1 credentials (`external`)**: Shared `reqwest::blocking` non-redirect HTTP client, `read_bounded`, L1 [`alfars-persistence`](../l1/alfars-persistence.md) `SecretBytes` + `read_secret_bytes` credential handling (zeroized authorization headers), and OpenAI chat-completions request/response envelope.
    - **External LLM v1 protocol (`llm`)**: v1 external request/response lifecycle and L1 `CheckpointStore` persistence serving `alfars-lab::scheduler`.
    - **External LLM v2 provider profiles (`provider`)**: v2 named TOML provider profiles, L1-secured `.env` resolution, 3-state CAS checkpointing, plus Stage-2 absorbed `inspect_provider_checkpoint`, `verify_completed_provider_source`, and `MineProviderSelection` serving `alfars-lab::local_mine`.
- **L3 Depth-0 Promotion Principle**:
  - Deleting zero-caller `require_mine_admission` drops both `alfars-audit` and `alfars-warehouse` dependencies, promoting `alfars-mine` from L3 Depth 2 to **L3 Depth 0** — an independent L3 leaf depending strictly downward on L0, clean core L1, and clean core L2.
- **Does NOT Own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Warehouse admission registries, factor catalogs & artifact persistence** → owned strictly by L3 [`alfars-warehouse`](alfars-warehouse.md) (dead `require_mine_admission` deleted).
  - **Immutable governance audit trails & factor/family decision ledgers** → owned strictly by Depth-0 L3 [`alfars-audit`](alfars-audit.md).
  - **Session orchestration, TaskGraph wiring, `MinePhaseInputRecord` / `MineInputCheckpoint`, `DirectedMineCandidate`, `AlfarsLab::mine_*`, `Journal`, `FoldResult`, Hive/legacy panel acquisition & `simple_hash`** → owned strictly by sibling L3 `alfars-lab` (`MinePhaseInputRecord`/`MineInputCheckpoint` relocated to `crates/alfars-lab/src/mine_phase.rs`; `simple_hash` relocated out of `alfars-mine` to `alfars-lab`).
  - **Distributed coordinator/worker HTTP loops, leases & `MiningTaskDataView` extraction** → owned strictly by sibling L3 `alfars-distributed` (`research.rs:1448` constructs clean core `PortableMiningPhase`).
  - **CUDA/GPU kernels & `cudarc` isolation** → owned exclusively by L2 [`alfars-executor`](../l2/alfars-executor.md) (`gpu_t1.rs`; dead `gpu_similarity.rs` deleted from `alfars-mine`).
  - **OS secure credential reading, zeroized secret buffers & atomic checkpoint storage** → owned strictly by L1 [`alfars-persistence`](../l1/alfars-persistence.md) (`SecretBytes::from_bytes`, `read_secret_bytes`, `CheckpointStore`; direct `zeroize` and raw `.env` `std::fs::File::open` permanently forbidden in `alfars-mine`).
  - **Expression AST/DAG evaluation, statistical metrics, SHA-256 primitives & calendar math** → owned strictly by L2 [`alfars-expr`](../l2/alfars-expr.md), L2 [`alfars-diag`](../l2/alfars-diag.md), and L0a [`alfars-core`](../l0/README.md) (zero direct `sha2`, `chrono`, `tokio`, `rayon`, `ndarray`, or `rand`).
  - **Python PyO3 bindings & stubs** → owned strictly by L4 `alfars-py` and `py-alfars/`.

## Pre-ADR-019 Baseline (`e155229`) vs. Implemented Architecture (ADR-019 Stages 1–3 Complete)

> **Status**: `ADR-019` is **Implemented (Stages 1–3 Complete)**. The left column records the verified baseline (`crates/alfars-mine` at commit `e155229`); the right column records the verified implemented architecture.

| Dimension | Pre-ADR-019 Baseline (Verified, `e155229`) | Implemented Architecture (ADR-019 Stages 1–3 Verified) |
|---|---|---|
| **Crate Footprint & Dead Surface** | `14` `src/` files / **`10,560` LOC** (`6,538` prod + `4,022` unit-test), `0` `tests/` files; `~1,600+` LOC zero-caller dead v0 surface (`MineEngine::{new,run,resume,land}`, `require_mine_admission`, buggy `FactorPool`, `MetaLearningAnalyzer`, `ManualSource`, `ExternalModelSource`, `MineFingerprint`, `RollingMineRule`, `EquivalenceCheck`, `validate_against_grammar` stub); `464` LOC dead `gpu_similarity.rs`; `125`-line verbatim copy-paste in `execution.rs`. | **`12` `src/` files (`8,386` LOC = `5,520` prod + `2,866` unit-test; `-2,174` `src/` LOC / `-1,018` prod LOC)** + **`tests/public_api_contract.rs` (`934` LOC, `7` tests)**; zero dead v0 surface, zero `gpu_similarity.rs`, single `search::finalize_candidates`, unified `hash` & `grammar`, plus Stage-2 vertical absorption removing **`-175 LOC`** across `alfars-lab` & `alfars-distributed` (`-64` prod LOC in `distributed.rs`). |
| **L3 Layer Depth & Internal Module Graph** | **L3 Depth 2** (`alfars-audit` + `alfars-warehouse` via dead `require_mine_admission`); **2 severe SCCs** (`gp.rs ↔ source.rs` + 8-node `lib.rs` hub-and-spoke) + `2` `#[path]` test includes. | **L3 Depth 0** (zero intra-L3 deps, parallel leaf alongside `alfars-audit`); **strict acyclic 11-module Rust 2024 core DAG** (`0` cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` `legacy/` modules). |
| **Cargo Dependency Profile** | **`20` prod deps / `4` dev deps** (`6` unused: `ndarray`, `rand`, `rayon`, `tokio`, `approx`, `proptest`; `3` dead-subtree-only: `cudarc`, `alfars-audit`, `alfars-warehouse`; `4` replaceable: `zeroize`, `sha2`, `chrono`, `alfars-data[test-support]`). | **Half-manifest `10` prod deps / `1` dev dep** (`alfars-core`, `alfars-contracts`, clean `alfars-data`, clean `alfars-persistence`, clean `alfars-expr`, clean `alfars-diag`, `reqwest`, `serde`, `serde_json`, `toml`; dev `tempfile`); `alfars-mine/gpu` removed from `alfars-lab/Cargo.toml`. |
| **Legacy Quarantine Hygiene** | Consumes **`4` legacy allowlists** (`alfars_expr::legacy::{factor_warehouse, registry}`, `alfars_diag::legacy::factor_evidence`, `alfars_data::legacy::research`); hosts misplaced `source::simple_hash` (`28` non-mining sites in `11` `alfars-lab` modules). | **4-of-4 crate-wide legacy exit → 100% legacy-free** (**0** consumed allowlists, **0** `alfars_mine::legacy` module; workspace's **3rd** 100% legacy-free crate, **2nd** in L3); `MinePhaseInputRecord`/`MineInputCheckpoint` & `simple_hash` relocated to `alfars-lab/src/mine_phase.rs`; `PortableMiningPhase` adapter in `alfars-distributed`. |
| **Security, Safety Ratchet & CI Coverage** | Un-zeroized `llm::Secret(Vec<u8>)` & `"Bearer "` header; raw `.env` `std::fs::File::open` (`provider.rs:513`); unchecked `u64` add (`run.rs:844`); dead `unsafe` `gpu_similarity.rs`; `4` prod `.expect()`, `3` `unreachable!`, `6` bare `#[allow]`, `2` `unreachable_pub`, `1` `unused_self`; NOT in `forbid_crates` or `[strict_lint_ratchet]`; `75` `--lib` tests excluded from CI (`2` stale `include_str!`, `1` stale `current_exe()` filter). | Unified L1 `SecretBytes::from_bytes` + `read_secret_bytes` across v1 & v2; checked `u64` arithmetic; **`#![forbid(unsafe_code)]` (`18/21`)** (`[unsafe_audit.allowed_files]` `4 → 3`, `cudarc = ["alfars-executor"]`, `zeroize` `3 → 2`); locked as **`14th / 21` 7/7 `[strict_lint_ratchet]` crate (3rd L3 crate)**; `55` offline `--lib` (+ `3` ignored) + `7` `public_api_contract` tests wired in `Makefile` & CI. |
| **Python Surface & Independent Oracle** | `0` standalone core mining Python functions; audited defects across `9` classes in `crates/alfars-py/src/{mine.rs, ns/mine.rs, ns/cluster.rs}` & `.pyi`; `0` independent oracle. | 3-place synced **`alfars.validate_mine_grammar`**, **`alfars.plan_mine_allocation`**, and **`alfars.run_gp_mine`** (`155` classes, `16` functions, `173` exports, `182` `.pyi` decls); all `9` PyO3 mining classes & `.pyi` stubs repaired (`__repr__`, docstrings, `10` `MineConfig` getters, validation, `Literal`/`Sequence`/`dict[str, Any]` precision, reasoned `#[allow]`); stdlib-only **`py-alfars/tests/oracles/mining_gp_oracle.py`** (`1,503` LOC, `5` families) + CI-gated **`test_mine_core.py`** (`24` tests) & **`test_local_mining_lifecycle.py`**. |

## Cross-Layer Seam: L3 Depth-0 Expression Mining Leaf (`alfars-mine` ↔ L0/L1/L2/L3/L4)

`alfars-mine` is promoted from Depth 2 to **Depth 0 of Layer 3**: it carries **zero intra-L3 dependencies** (zero `alfars-audit`, zero `alfars-warehouse`, zero `alfars-lab`, zero `alfars-distributed`) and depends strictly downward on L0, clean core L1, and clean core L2. Sibling L3 orchestrators (`alfars-lab`, `alfars-distributed`) and L4 surfaces (`alfars`, `alfars-py`) depend downward on `alfars-mine`:

```text
[Higher L3 Consumers]                                  [L4 Surfaces]
  alfars-lab         (scheduler -> llm, records;         alfars         (pure-Rust facade)
                      local_mine -> provider, search;    alfars-py      (validate_mine_grammar,
                      owns MinePhaseInputRecord &                        plan_mine_allocation,
                      simple_hash)                                       run_gp_mine, 9 repaired
  alfars-distributed (research.rs constructs clean                       mining classes)
                      PortableMiningPhase ->
                      MineEngine::{execute,resume}_distributed_task)
           │                                                        │
           │ Grammar checks, GP/external search, canonical          │ Stateless core mining
           │ records, provider v1/v2 checkpoints & preflight        │ entrypoints & wrappers
           ▼                                                        ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ L3 Depth-0 · alfars-mine (100% Legacy-Free · Zero Intra-L3 · #![forbid(unsafe_code)])    │
│   error · hash · grammar · records · evaluator · gp · search · distributed ·             │
│   external · llm · provider                                                              │
└──────────────────────────┬──────────────────────────────┬────────────────────────────────┘
                           │                              │
                           ▼                              ▼
           [L2 Clean Core (Zero legacy::*)]    [L1 Clean Core (Zero legacy::*)]
             alfars-expr (EvalEngine, AST,       alfars-data (Panel, ColumnSlice)
                          OperatorRegistry)      alfars-persistence (SecretBytes,
             alfars-diag (rank_ic,                                   read_secret_bytes,
                          pearson_corr_opt)                          CheckpointStore)
                           │                              │
                           └──────────────┬───────────────┘
                                          ▼
                       [L0a alfars-core / L0b alfars-contracts]
                         Sha256Sink · Sha256Hex · Date::to_civil
                         Domain IDs · Time/Visibility Primitives
```

## Target Core Topology (Rust 2024 Edition — ADR-019)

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
```

```text
crates/alfars-mine/src/              # Target Rust 2024 Layout (12 files · 0 mod.rs · 0 pub use * · 0 #[path] · 0 legacy/ · 0 SCCs)
├── lib.rs                           # `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet (14/21 — 3rd L3 crate!), thin explicit core re-exports
├── error.rs                         # [Pure Leaf · 0 internal deps] `MineError` taxonomy
├── hash.rs                          # [Pure Leaf · 0 internal deps] Domain-separated SHA-256 via L0a `Sha256Sink`/`Sha256Hex`/`is_valid_sha256_hex` + `Date::to_civil()` ISO formatting
├── grammar.rs                       # [→ {error}] Unified `validate_checked_grammar` & `classify_candidate`, `CandidateExpr`, `SourceKind`, `SourceProvenance`, `PerturbationDecl`, `PerturbationSpec`, `SimplifyDecl`, `ProvenanceLog`
├── records.rs                       # [→ {error, hash, grammar}] `MinePhase`, `MineRunRequest`, `MineRunRecord` (checked `u64` adds), `MineCandidateScore`, `MineRunSourceDecl`, `MineExternalModelDecl`, `MineSourcePlanDecl`, `MineTaskAllocationPlan`, `MineGpExecutionDecl`, `MineExternalRequestPlan`, evidence DTOs, `MineExternalSourceBatch`, `mine_task_allocation_plan`, + Stage-2 `validate_operators`/`derive_gp_seed`/`seal_mine_run_record`/`resolve_recommended_expressions`
├── evaluator.rs                     # [→ {error, grammar}] `CheckedFitnessEvaluator`, `PanelFitnessEvaluator`, `PanelCacheStats`, clean correlation via `alfars_diag::{rank_ic, pearson_corr_opt}`
├── gp.rs                            # [→ {error, grammar, records}] Deterministic `xorshift64*` GP AST evolution, crossover/mutation, `GpSource`, `GpSourceConfig`, `gp_execution_decl`
├── search.rs                        # [→ {error, grammar, records, evaluator, gp}] `GpSearchResult`, `ExternalSearchResult`, `run_gp_search`, `run_external_search`, single deduplicated `finalize_candidates` + pairwise `|corr| >= 0.95` clustering
├── distributed.rs                   # [→ {error, hash, records, evaluator, gp, search}] Clean core `PortableMiningPhase`, `DistributedMineDiscoveryPayload`, `DistributedMineCheckpoint`, `validate_distributed_mine_result`, zero-field unit `MineEngine::{execute_distributed_task, resume_distributed_task}`
├── external.rs                      # [→ {error, hash, grammar, records}] Shared `reqwest::blocking` non-redirect client, `read_bounded`, L1 `SecretBytes`/`read_secret_bytes`, OpenAI chat-completions envelope
├── llm.rs                           # [→ {error, hash, grammar, records, external}] v1 external LLM protocol & L1 `CheckpointStore` persistence (serves `alfars-lab::scheduler`)
└── provider.rs                      # [→ {error, hash, grammar, records, external}] v2 named TOML profiles, L1-secured `.env` resolution, 3-state CAS checkpoint, + Stage-2 `inspect_provider_checkpoint`/`verify_completed_provider_source`/`MineProviderSelection` (serves `alfars-lab::local_mine`)
crates/alfars-mine/tests/            # Offline external contract suite wired into Makefile & CI alongside `--lib`
└── public_api_contract.rs           # Offline external public-API contract suite (Stage 1)
```

### Internal Acyclic Dependency Rules

- **Strict Core DAG (`0` cycles)**:
  - `error` and `hash` have **0 internal dependencies** (pure leaves).
  - `grammar` → `{error}`.
  - `records` → `{error, hash, grammar}`.
  - `evaluator` → `{error, grammar}` (+ clean L1 `alfars-data` + clean L2 `alfars-expr`, `alfars-diag`).
  - `gp` → `{error, grammar, records}` (+ clean L2 `alfars-expr`).
  - `search` → `{error, grammar, records, evaluator, gp}`.
  - `distributed` → `{error, hash, records, evaluator, gp, search}`.
  - `external` → `{error, hash, grammar, records}` (+ clean L1 `alfars-persistence` + `reqwest`).
  - `llm` → `{error, hash, grammar, records, external}` (+ clean L1 `alfars-persistence::CheckpointStore`).
  - `provider` → `{error, hash, grammar, records, external}` (+ clean L1 `alfars-persistence` + `toml`).
  - **Peer orthogonality**: `error ⊥ hash`; `evaluator ⊥ gp ⊥ external`; `distributed ⊥ {external, llm, provider}`; `llm ⊥ provider`.
- **Zero Legacy & Zero Intra-L3**:
  - `alfars-mine` defines **no `legacy/` module**, consumes **zero legacy allowlists** (`0/4`), imports **zero intra-L3 crates** (`alfars-audit`, `alfars-warehouse`, `alfars-lab`, `alfars-distributed`), and forbids `unsafe` crate-wide (`#![forbid(unsafe_code)]`).

### Core Module Boundaries

| Module | Owns (Target — ADR-019) | Strictly Forbidden |
|---|---|---|
| **`error`** | `MineError` taxonomy and display/formatting | Internal back-edges, dead warehouse-admission variants with zero callers |
| **`hash`** | Domain-separated SHA-256 helpers over L0a `Sha256Sink`/`Sha256Hex`/`is_valid_sha256_hex` and `Date::to_civil()` ISO formatting | Direct `sha2`, `chrono`, `source::simple_hash` (relocated to `alfars-lab`), internal back-edges |
| **`grammar`** | Unified `validate_checked_grammar` & `classify_candidate`, `CandidateExpr`, `SourceKind`, `SourceProvenance`, `PerturbationDecl`, `PerturbationSpec`, `SimplifyDecl`, `ProvenanceLog` | Duplicate grammar validators, zero-caller `validate_against_grammar` stub, `alfars_expr::legacy::*` |
| **`records`** | Canonical `MinePhase`, `MineRunRequest`, `MineRunRecord` (checked `u64` adds), `MineCandidateScore`, plan/decl/evidence DTOs, `MineExternalSourceBatch`, `mine_task_allocation_plan`, Stage-2 `validate_operators`, `derive_gp_seed`, `seal_mine_run_record`, `resolve_recommended_expressions` | `MinePhaseInputRecord` / `MineInputCheckpoint` (relocated to `alfars-lab`), `alfars_diag::legacy::*`, unchecked `u64` addition, dead `MineFingerprint`/`RollingMineRule`/`EquivalenceCheck` |
| **`evaluator`** | `CheckedFitnessEvaluator`, cached `PanelFitnessEvaluator`, `PanelCacheStats`, clean correlation delegating to `alfars_diag::{rank_ic, pearson_corr_opt}` | Deprecated raw `FitnessEvaluator` shims where unreferenced, `gpu_similarity.rs` / `cudarc`, `alfars_data::legacy::*` |
| **`gp`** | Deterministic `xorshift64*` GP tree generator, crossover/mutation surgery, `GpSource`, `GpSourceConfig`, `gp_execution_decl` | Cycles with `source.rs`, `rand` crate, non-deterministic RNGs, `ManualSource`/`ExternalModelSource` |
| **`search`** | `GpSearchResult`, `ExternalSearchResult`, `run_gp_search`, `run_external_search`, single deduplicated `finalize_candidates` + pairwise `\|corr\| >= 0.95` numeric clustering | Verbatim copy-paste of finalization loops, dead `FactorPool` / `MetaLearningAnalyzer` |
| **`distributed`** | Clean core `PortableMiningPhase`, `DistributedMineDiscoveryPayload`, `DistributedMineCheckpoint`, `validate_distributed_mine_result`, zero-field unit `MineEngine::{execute_distributed_task, resume_distributed_task}` | `alfars_data::legacy::research::MiningTaskDataView`, coordinator HTTP loops/leases (`alfars-distributed`), dead stateful `MineEngine::{new,run,resume,land}` |
| **`external`** | Shared `reqwest::blocking` non-redirect client, `read_bounded`, L1 `SecretBytes`/`read_secret_bytes` credential loading with zeroized authorization headers, OpenAI chat-completions envelope | Direct `zeroize`, un-zeroized `Vec<u8>` or `"Bearer "` secret copies, raw `std::fs::File::open` on credentials, `tokio`, following HTTP redirects |
| **`llm`** | v1 external LLM request/response protocol and L1 `CheckpointStore` persistence for `alfars-lab::scheduler` | Duplicated HTTP/secret plumbing (owned by `external`), `#[path]` test includes, un-zeroized `Secret` |
| **`provider`** | v2 named TOML profiles, L1-secured `.env` resolution, 3-state CAS checkpoint, Stage-2 `inspect_provider_checkpoint`, `verify_completed_provider_source`, `MineProviderSelection` for `alfars-lab::local_mine` | Raw `std::fs::File::open` on `.env` files, `AlfarsLab` session state, `DirectedMineCandidate` (`alfars-lab`), `#[path]` test includes |

## Security, Bug, Duplication & CI Defect Register (Target Stage 1 Fixes)

| # | Category | Baseline Location (`e155229`) | Defect Summary | Target Stage 1 Structural Fix |
|---|---|---|---|---|
| **1** | **Security (Secret Leak)** | `llm.rs` (`Secret(Vec<u8>)`, `"Bearer "` header) | `llm::Secret` stores raw un-zeroized `Vec<u8>` and constructs un-zeroized `"Bearer "` authorization strings. | Add `SecretBytes::from_bytes(Vec<u8>)` in L1 `alfars-persistence::fs::credential` and unify both `llm` and `provider` secrets + authorization headers onto L1 `SecretBytes` in `external.rs`, exiting `heavy_deps.zeroize`. |
| **2** | **Security (Credential FS Bypass)** | `provider.rs:513` | Opens `.env` credential files with raw `std::fs::File::open(path)`, bypassing L1 `O_NOFOLLOW`, owner/mode, single-link, and anti-TOCTOU verification. | Route `.env` credential reading strictly through L1 `alfars_persistence::fs::credential::read_secret_bytes` via `external.rs`. |
| **3** | **Unsafe Code (Dead CUDA)** | `gpu_similarity.rs` (`464` LOC), `Cargo.toml`, `alfars-lab/Cargo.toml:11` | `#[cfg(all(feature = "gpu", test))]` dead `unsafe` CUDA file with `0` callers workspace-wide keeps `cudarc` in `alfars-mine`, occupies `[unsafe_audit.allowed_files]`, and blocks `#![forbid(unsafe_code)]`. | Delete `gpu_similarity.rs`, drop `cudarc` and `gpu` feature from `alfars-mine` + `alfars-mine/gpu` from `alfars-lab/Cargo.toml:11`, shrink `heavy_deps.cudarc` to `["alfars-executor"]`, shrink `[unsafe_audit.allowed_files]` `4 → 3`, enable `#![forbid(unsafe_code)]` (`18/21`). |
| **4** | **Arithmetic Overflow** | `run.rs:844` | Unchecked `u64` addition (`self.train_evaluations + self.validation_evaluations`) in `MineRunRecord::validate`. | Replace with `self.train_evaluations.checked_add(self.validation_evaluations)` returning an explicit validation error on overflow. |
| **5** | **Duplication (`125` LOC)** | `execution.rs:144–268` vs. `:339–467` | Verbatim `125`-line copy-paste of `finalize_drafts` inside `run_gp_search`. | Collapse both search paths onto a single `search::finalize_candidates` routine. |
| **6** | **Latent Bug & Dead v0 Surface** | `lib.rs` (`FactorPool::try_admit:944–960`, `require_mine_admission`, `MineEngine::{new,run,resume,land}`, `MetaLearningAnalyzer`, etc.) | `~1,600+` LOC zero-caller v0 surface; `FactorPool::try_admit` returns `AdmissionResult::Added` without pushing to `self.entries`. | Direct-delete the entire zero-caller dead v0 surface; reduce `MineEngine` to a zero-field unit struct for its active distributed static methods. |
| **7** | **Hash & Grammar Duplication** | `7` SHA-256 wrappers across crate; `validate_checked_grammar` vs. `classify_candidate`; `source::simple_hash` | Duplicated SHA-256 and grammar checks; `source::simple_hash` has `0` prod uses in `alfars-mine` and `28` unrelated sites in `alfars-lab`. | Consolidate hashing in `hash.rs` (L0a `Sha256Sink`) and grammar checking in `grammar.rs`; relocate `simple_hash` to `alfars-lab`. |
| **8** | **Lint Debt & CI Blindness** | `tests.rs:1795–1796`, `provider_tests.rs:281`, crate-wide lints | `2` stale `include_str!` paths and `1` stale `current_exe()` filter exclude `75` `--lib` tests from `Makefile` & CI; `4` prod `.expect()`, `3` `unreachable!`, `6` bare `#[allow]`, `2` `unreachable_pub`, `1` `unused_self`. | Repair stale test paths/filters, add `tests/public_api_contract.rs`, wire `-p alfars-mine` into `Makefile` & CI, resolve all lint items, and lock **14th / 21** 7/7 `[strict_lint_ratchet]` crate. |

## 4-of-4 Legacy Exit & Half-Manifest Dependency Diet (`20/4 → 10/1`)

### Legacy Quarantine Transitions (`tools/policy.toml [architecture.legacy_quarantine]`)

| # | Baseline Consumed Allowlist (`e155229`) | Baseline Role in `alfars-mine` | ADR-019 Stage-1 Action | Workspace Outcome |
|---|---|---|---|---|
| **1** | `alfars_expr::legacy::factor_warehouse` | Dead `require_mine_admission` cluster (`0` external callers) | Direct-delete `require_mine_admission` cluster | **Exited crate-wide** (`4 → 3` crates) |
| **2** | `alfars_expr::legacy::registry` | Dead `MineEngine::{new,run,resume,land}` + `require_mine_admission` (`0` external callers) | Direct-delete dead `MineEngine` fields/methods & `require_mine_admission` | **Exited crate-wide** (`5 → 4` crates) |
| **3** | `alfars_diag::legacy::factor_evidence` | `alfars-lab`-exclusive `MinePhaseInputRecord` + `MineInputCheckpoint` (`~240` LOC, `0` internal callers) | Relocate to `crates/alfars-lab/src/mine_phase.rs` | **Exited crate-wide** (`4 → 3` crates) |
| **4** | `alfars_data::legacy::research` | `distributed.rs` accepting `&MiningTaskDataView` (`1` caller: `alfars-distributed/src/research.rs:1448`) | Introduce clean core `PortableMiningPhase` constructed in `~12` lines in `alfars-distributed/src/research.rs:1448` | **Exited crate-wide** (`8 → 7` crates) |
| **Bonus** | Misplaced `source::simple_hash` | `28` non-mining call sites across `11` unrelated `alfars-lab` modules (`0` prod uses in `alfars-mine`) | Relocate `simple_hash` to `alfars-lab` | Severs spurious coupling from `11` `alfars-lab` modules into `alfars-mine` |
| **Result** | **0 `alfars_mine::legacy` module** | — | **`0/4` legacy allowlists consumed** | Workspace's **3rd 100% legacy-free crate** (after `alfars-risk` & `alfars-audit`), **2nd in L3** |

### Dependency Profile (Pre-ADR-019 Baseline vs. Target ADR-019)

| Dependency Group | Pre-ADR-019 Baseline (`e155229`) | Target State (ADR-019 Stages 1–3) |
|---|---|---|
| **Kept Core Production Dependencies (`10`)** | `alfars-core`, `alfars-contracts`, `alfars-data`, `alfars-persistence`, `alfars-expr`, `alfars-diag`, `reqwest`, `serde`, `serde_json`, `toml` | **`10` clean prod deps** (`alfars-data`, `alfars-persistence`, `alfars-expr`, `alfars-diag` strictly clean core — zero `legacy::*`) |
| **Dropped Unused Production Dependencies (`4`)** | `ndarray`, `rand`, `rayon`, `tokio` | **All `4` removed** (`0` code references) |
| **Dropped Dead-Subtree Production Dependencies (`3`)** | `cudarc` (optional `gpu`), `alfars-audit`, `alfars-warehouse` | **All `3` removed** (promotes `alfars-mine` to **L3 Depth 0**; shrinks `cudarc` to `["alfars-executor"]`; removes `alfars-mine/gpu` from `alfars-lab/Cargo.toml:11`) |
| **Replaced Redundant Production Dependencies (`3`)** | `zeroize`, `sha2`, `chrono` | **All `3` removed** (`zeroize` → L1 `SecretBytes` [`3 → 2`]; `sha2` → L0a `Sha256Sink`/`Sha256Hex`; `chrono` → L0a `Date::to_civil()`) |
| **Dev Dependencies (`4 → 1`)** | `alfars-data[test-support]`, `approx` (unused), `proptest` (unused), `tempfile` | **`1` dev dep** (`tempfile` only; inline 4-line test `ContractDecl` replaces `alfars-data[test-support]`) |

## Cross-Workspace Absorption Boundaries (`Replace-Don't-Append`)

| Disposition | Capability | Source / Owning Location | Target Action |
|---|---|---|---|
| **Absorb Now (#1 · Stage 2)** | `preflight_mine_operator_request` (`4` sites) | `crates/alfars-lab/src/scheduler.rs:1933–1946` | Move to `MineRunRequest::validate_operators` (`records.rs`); replace all 4 upstream call sites in the same commit |
| **Absorb Now (#2 · Stage 2)** | Triplicated `derive_gp_seed`, triplicated `MineRunRecord` assembly/sealing (`distributed.rs` + `2` sites in `scheduler.rs`), duplicated `MineExternalSourceBatch` completion/ID builders (`scheduler.rs`), triplicated `resolve_recommended_expressions` (`local_mine.rs`, `local_mine_named.rs`, `alfars-distributed/src/research.rs`) | `alfars-mine`, `alfars-lab`, `alfars-distributed` | Consolidate into `alfars-mine::records` (`derive_gp_seed`, `seal_mine_run_record`, batch builders, `resolve_recommended_expressions`) and replace all upstream copies in the same commit |
| **Absorb Now (#3 · Stage 2)** | Triplicated Provider V2 checkpoint inspection, completed-source verification & `MineProviderSelection` | `crates/alfars-lab/src/{local_mine.rs, local_mine_named.rs}` | Consolidate into `alfars-mine::provider` (`inspect_provider_checkpoint`, `verify_completed_provider_source`, `MineProviderSelection`) and replace all upstream copies in the same commit |
| **Reserved (Deferred to `alfars-lab` ADR)** | `DirectedMineCandidate`, `directed_definition`, `expand_directed_definitions` | `crates/alfars-lab/src/local_mine.rs:63–205` | Deferred because `directed_definition` imports `alfars_expr::legacy::{factor_warehouse, registry}`, which would break `alfars-mine`'s 100% legacy-free boundary |
| **Rejected (Wrong Plane / Crate)** | `AlfarsLab::mine_*`, `Journal`, `FoldResult`, `run_mine` TaskGraph wiring, `local_mine_named*.rs` test harness, `local_mine_inputs.rs` Hive/legacy acquisition (`alfars-lab` / `alfars-data`); `DistributedResearchCoordinator` (`alfars-distributed`); ex-post factor correlation & warehouse admission (`alfars-diag` / `alfars-warehouse` / `alfars-lab`); PyO3 bindings (`alfars-py`); **reverse-rejected `source::simple_hash`** (moves *out* to `alfars-lab`) | Respective owning crates | Permanently outside `alfars-mine` |

## 3-Stage Vertical Implementation Summary (`1 → 2 → 3` — Complete)

Full rationale and verified exit metrics live in [ADR-019](../../../decisions/ADR-019-l3-expression-mining-plane-decomposition.md#staged-vertical-implementation-roadmap-stages-13--complete):

1. **Stage 1 (Dead-Surface Pruning, 4-of-4 Legacy Exit, Half-Manifest Diet, Security Fixes, Acyclic 11-Module DAG, `#![forbid(unsafe_code)]` & 14th Strict Lint Ratchet)**: Delete dead v0 surface (`~1,600+` LOC) & dead `gpu_similarity.rs` (`464` LOC); drop `alfars-mine/gpu` from `alfars-lab/Cargo.toml:11`; exit all 4 legacy allowlists (`MinePhaseInputRecord`/`MineInputCheckpoint` → `alfars-lab/src/mine_phase.rs`, `simple_hash` → `alfars-lab`, `PortableMiningPhase` adapter in `alfars-distributed/src/research.rs:1448`); shrink manifest `20/4 → 10/1`; add L1 `SecretBytes::from_bytes` & unify `llm::Secret` + `provider.rs:513` onto L1 `SecretBytes`/`read_secret_bytes`; dissolve both SCCs into the acyclic 11-module Rust 2024 core DAG; collapse `125`-line `execution.rs` copy-paste & fix checked `u64` adds (`run.rs:844`); fix `--lib` CI blockers, add `tests/public_api_contract.rs`, wire `-p alfars-mine` into `Makefile` & CI; lock `#![forbid(unsafe_code)]` (`18/21`) & **14th / 21** 7/7 `[strict_lint_ratchet]` crate.
2. **Stage 2 (Vertical Cross-Workspace Absorption)**: Vertically absorb Groups 1–3 (`MineRunRequest::validate_operators`, `derive_gp_seed` / `seal_mine_run_record` / batch builders / `resolve_recommended_expressions`, and Provider V2 checkpoint inspection / completed-source verification / `MineProviderSelection`) from `alfars-lab` and `alfars-distributed`, deleting and delegating upstream duplicates in the same commit (`Replace-Don't-Append`).
3. **Stage 3 (Python Core Surface, Binding Repairs, Stdlib-Only Oracle & Living Docs Closeout)**: Expose 3-place synced stateless Python core entrypoints `alfars.validate_mine_grammar`, `alfars.plan_mine_allocation`, and `alfars.run_gp_mine`; repair audited `crates/alfars-py/src/{mine.rs, ns/mine.rs, ns/cluster.rs}` & `.pyi` defects across all `9` classes (`__repr__`, docstrings, `MineConfig` getters, validation, `Literal`/`Sequence`/`dict[str, Any]` precision, reasoned `#[allow]`); deliver independent stdlib-only `py-alfars/tests/oracles/mining_gp_oracle.py` + CI-gated `py-alfars/tests/test_mine_core.py`; synchronize living developer documentation.

## Architectural Invariants

- **L3 Depth-0 Promotion & Strict Acyclic 11-Module Core DAG**: Zero intra-L3 dependencies (`alfars-audit`, `alfars-warehouse`, `alfars-lab`, `alfars-distributed`); `error` and `hash` pure leaves; `0` cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, and `0` `legacy/` modules.
- **4-of-4 Legacy Exit & 100% Legacy-Free Crate**: Zero consumed legacy allowlists (`0/4`), zero `alfars_mine::legacy` module (workspace's 3rd 100% legacy-free crate, 2nd in L3); `MinePhaseInputRecord`/`MineInputCheckpoint` and `simple_hash` live in `alfars-lab`; `distributed.rs` operates strictly on clean core `PortableMiningPhase`.
- **Half-Manifest Diet (`10 prod / 1 dev`), `#![forbid(unsafe_code)]` (`18/21`) & L1 Secret Ownership**: Dead `gpu_similarity.rs` deleted (`cudarc` isolated strictly to `alfars-executor`; `[unsafe_audit.allowed_files]` `4 → 3`); both v1 & v2 secrets unified on L1 `alfars-persistence::fs::credential::{SecretBytes, read_secret_bytes}` (`zeroize` `3 → 2`; zero un-zeroized secret copies or raw `.env` `File::open`); zero `ndarray`/`rand`/`rayon`/`tokio`/`sha2`/`chrono`/`approx`/`proptest`/`alfars-data[test-support]`.
- **Deterministic Search & Arithmetic Hygiene**: Single `search::finalize_candidates` deduplication pipeline (`|corr| >= 0.95` over `alfars_diag::pearson_corr_opt`), checked `u64` evaluation totals, unified `hash` (L0a `Sha256Sink`) and `grammar` validation, and `Replace-Don't-Append` Stage-2 consolidation.
- **14th 7/7 Strict Lint Ratchet, Offline CI, Synchronized Python Surface & Stdlib-Only Oracle**: Locked as **14th / 21** `[strict_lint_ratchet]` crate (**3rd L3 crate**), offline `--lib` + `public_api_contract.rs` green in CI, 3-place synced `alfars.validate_mine_grammar` / `alfars.plan_mine_allocation` / `alfars.run_gp_mine`, `9` repaired PyO3 mining classes, and stdlib-only `mining_gp_oracle.py` + `test_mine_core.py`.
