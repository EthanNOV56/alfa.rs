# `alfars-lab` Architecture

> Layer: **L3 Business / Session & Workflow Orchestrator (`alfars-lab`, Depth-2 L3 Crate · Fourth Decomposed L3 Crate)** · Governing ADR: [ADR-020](../../../decisions/ADR-020-l3-session-orchestrator-lab-decomposition.md) (**Implemented — Stages 1a–3 Complete · 15th / 21 7/7 `[strict_lint_ratchet]` Crate**)
> Scope: **Implemented living architecture & boundaries (ADR-020 Stages 1a–3)** contrasted against the verified pre-ADR-020 baseline (`a268b93`). Caller-first behavioral specifications live in [`specifications/l3/alfars-lab/`](../../../specifications/l3/alfars-lab/core-session-pipeline-and-governance.md) and algorithm/oracle design notes in [`algorithms/l3/alfars-lab/`](../../../algorithms/l3/alfars-lab/factor-board-ledger-ml-bundle-and-oracle.md).

## Purpose & Responsibility Boundaries

- **Owns (Target — ADR-020)**:
  - **Research session lifecycle, mechanical point-in-time `cutoff` & monotonic epoch-generation stain enforcement, declarative `DataSpec` / `Pipeline` / `PipelineRunner` orchestration, multi-factor research workflows, trial governance accounting, desensitized ML bundle exchange, declarative warehouse batch/report orchestration, read-only `FactorBoardServer` viewing, and pure-Rust tearsheet rendering** at **L3 Depth 2**:
    - **Pure orchestrator leaves (`error`, `parallel`, `config`, `gates`, `ops`, `release`, `research`, `research_termination`, `reports`)**: Zero-cycle foundation owning `LabError` (including `ResearchBundleError`), `Workers` / `ResearchPool` thread-budgeting (`parallel`), operational gate checks (`gates`), configuration/telemetry/release records, atomic termination sidecar publication (`research_termination`), and report/multiplier specs (`reports`).
    - **Declarative data & factor plane (`dataspec`, `ephemeral_eval`, `factor_library`, `factor_cache`, `factor_postprocess`, `factor_matrix`, `factor_corr`)**: `DataSpec` assembly and PIT window binding, zero-disk ephemeral expression evaluation, curated static factor library assets, content-hashed factor caching, cross-sectional postprocessing orchestration, parallel multi-factor matrix evaluation, and pairwise correlation matrix reporting.
    - **Modeling & optimization orchestration (`ml_bundle`, `daily_styles`, `research_opt`)**: Desensitized `.npy` ML bundle export/import with `0o600` atomic `private_key.json`, `O_NOFOLLOW` verification, and CS transforms delegated to L2 [`alfars-expr`](../l2/alfars-expr.md) (`alfars-expr::kernels::cs`, eliminating `alfars-finmath`); daily style factor orchestration over L2 [`alfars-risk`](../l2/alfars-risk.md); and declarative optimization orchestration over L2 [`alfars-book`](../l2/alfars-book.md).
    - **Execution & tearsheet reporting (`t2_weights`, `pseudo_prod_intraday`, `tearsheet`)**: Explicit-weight execution caching via L1 [`alfars-persistence`](../l1/alfars-persistence.md) atomic writes, pseudo-production intraday replay orchestration over L2 [`alfars-executor`](../l2/alfars-executor.md), and pure-Rust HTML/SVG tearsheet rendering over L2 [`alfars-diag`](../l2/alfars-diag.md).
    - **Governance & read-only serving (`trial_ledger`, `declarative_warehouse`, `factor_board`)**: Cross-process `ExclusiveFileLock`-protected `TrialLedger` multi-testing accounting (BH/BY-FDR, DSR, test-unseal audit), active declarative factor batch runners / `LabWindowGuard` / HTML-Markdown report generators delegating passive storage to L3 [`alfars-warehouse`](alfars-warehouse.md), and the hardened read-only HTTP/1.1 `FactorBoardServer`.
    - **Session & declarative pipeline sink (`session`, `pipeline`, `pipeline_runner`, `live_predict`)**: Core `AlfarsLab` lifecycle, PIT `cutoff` & monotonic epoch-generation stain persistence, `pub(crate)` type-erased `LegacySessionSlots`, Stage-2 absorbed orchestration (`attach_sidecar_table`, `clone_truncated_in_memory`, `export_desensitized_bundle`, `eval_factors_chunked`, `resolve_contract_multipliers_for_request`), `Pipeline` / `PipelineRunner` (`run_pipelines_batch`, `audit_parity_for_lab`, `audit_truncation_for_lab`), and live signal prediction (`predict_live`, `run_pseudo_prod`).
    - **Policy-quarantined legacy orchestration (`legacy::*`)**: Seven strictly one-way quarantined subtrees (`task_graph`, `factor_warehouse`, `strat_legacy`, `opt_portfolio_legacy`, `execution_legacy`, `local_mine_legacy`, `research_bundle_legacy`) confining all `17` remaining upstream legacy allowlists behind explicit `LegacyLab*Ext` traits with zero `core → legacy` back-edges and zero inherent `impl` blocks for core nominal types.
- **Session Orchestrator Principle**:
  - `alfars-lab` coordinates L1–L3 planes under an explicit, fail-closed research epoch (`cutoff`, monotonic `generation`, `DataVersion`); it **orchestrates workflows and enforces causality without re-implementing L0/L2 math kernels, L1 atomic filesystem mechanics, or passive L3 storage registries**.
- **Does NOT Own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Pure scalar/vector math, CS row kernels, ML learners, risk/QP solvers, execution matchers & statistical KPIs** → owned strictly by L0 [`alfars-finmath`](../l0/README.md) and L2 [`alfars-expr`](../l2/alfars-expr.md) through [`alfars-diag`](../l2/alfars-diag.md) (`ml_bundle.rs` CS transforms delegate to `alfars-expr::kernels::cs`, dropping `alfars-finmath`).
  - **OS atomic writes, process file locks, `O_NOFOLLOW` / `0o600` credential security, CAS blobs, checkpoints & WAL** → owned strictly by L1 [`alfars-persistence`](../l1/alfars-persistence.md) (hand-rolled `atomic_write`, raw `fs::write` on keys, and in-process-only RMW locks are forbidden).
  - **SHA-256 primitives & canonical JSON/wire codecs** → owned strictly by L0a [`alfars-core`](../l0/README.md) (`Sha256Sink`; raw `sha2` is forbidden).
  - **Immutable governance audit ledgers & promotion verification** → owned strictly by Depth-0 L3 [`alfars-audit`](alfars-audit.md).
  - **Passive research artifact storage, `ResearchRw`/`ProductionRo` registry isolation & declarative catalog persistence** → owned strictly by Depth-1 L3 [`alfars-warehouse`](alfars-warehouse.md).
  - **GP expression evolution, checked grammar admission & external LLM provider protocols** → owned strictly by Depth-0 L3 [`alfars-mine`](alfars-mine.md).
  - **Distributed coordinator/worker HTTP dispatch & cluster leases** → owned strictly by sibling L3 `alfars-distributed` (`tokio`/`reqwest` remain strictly outside `alfars-lab`).
  - **Python PyO3 DTO wrappers/projections, Axum HTTP routing & write-side vendor CLI ingest** → owned strictly by L4 `alfars-py`, `alfars-server`, and `alfars-cli` (`pyo3`/`numpy`/`axum` permanently forbidden in `alfars-lab`).

## Pre-ADR-020 Baseline (`a268b93`) vs. Implemented Architecture (ADR-020 Stages 1a–3)

> **Status**: `ADR-020` is **Implemented (Stages 1a–3 Complete)**. The left column records the verified pre-ADR-020 baseline (`crates/alfars-lab` at commit `a268b93`); the right column records the verified live implementation across Stages `1a → 1b → 2 → 3`.

| Dimension | Pre-ADR-020 Baseline (Verified, `a268b93`) | Implemented Architecture (ADR-020 Stages 1a–3 Complete) |
|---|---|---|
| **Crate Footprint & Bloat** | `91` `src/` files (`131,369` LOC = `91,025` prod + `39,433` `#[cfg(test)]` + `438` `test-support` + `473` orphans) + `9` `tests/` (`5,434` LOC) = **`136,803` Rust LOC**; `10` monoliths `>3,000` LOC (`scheduler.rs` `15,459` down to `research_opt.rs` `3,271`); `~11,555+` LOC dead/orphan/test-only/broken-lake bloat. | **`11` top-level files / `69` acyclic core files** (`47,632` prod + `3,736` test = `51,368` LOC; max `1,619` prod LOC, `0` single-file dirs) + **`49` one-way quarantined `legacy/` files across `7` subtrees** (`73,082` LOC) + **`10` integration suites** (`6,818` LOC, `46/46` PASS); `-11,931` LOC pruned in Stage 1a-i; **`-1,751` LOC** upstream domino deletions; **`-1,485` prod LOC** absorbed from `alfars-py` (`-48` net workspace prod LOC). |
| **Internal Module Graph** | **Giant 40/54-module SCC** driven by `3` knots (`error.rs:37`, `22`-file scattered `impl AlfarsLab`, `scheduler → strat_lgbm_research` for `Workers::resolve`); `16` prod `#[path]`; `2` `pub use *` globs. | **Strict acyclic core DAG (`0` cycles across all `69` core files)** via `3` surgical cuts (`error`, `parallel`, `session` + `LegacySessionSlots` + `TushareLegacyHooks` + `LegacyLab*Ext`); `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` `core → legacy` edges, `0` inherent core impls in `legacy/` (**`210`** core nominal types locked in `legacy_forbid_inherent_impls`). |
| **Cargo Dependency Profile** | **`33` prod deps / `5` dev deps** (`4` unused prod, `5` replaceable prod incl. `alfars-finmath`/`sha2`, `1` test-only `parquet`, `2` unconditional Linux-only `zip`/`crc32fast`; `3` unused dev); dead `alfars-cli → alfars-lab` dep. | **`23` prod deps (`21` cross-platform + `2` Linux-only `zip`/`crc32fast`) / `3` dev deps** (`-10` prod on Linux / `-12` non-Linux, `-2` dev); `anyhow`/`csv`/`ndarray`/`parking_lot`/`sha2`/`ahash`/`regex`/`uuid`/`alfars-finmath` dropped; `parquet` demoted to dev; dead `alfars-cli` dep removed. |
| **Legacy Quarantine Hygiene** | Consumes **`19 / 23`** workspace `[architecture.legacy_quarantine]` allowlists (sole consumer of `6`); `4` legacy-typed caches inline on `AlfarsLab` + `~10` legacy seams in core modules. | **2 upstream domino deletions** (`alfars_persistence::legacy::lab_compat` [`-135` LOC] & `alfars_book::legacy::optimizer` [`-1,616` LOC] 100% deleted); **`0 / 19` legacy allowlists in core**; `17` remaining upstream allowlists strictly inside `alfars_lab::legacy::*` (`7` quarantined subtrees allowlisted strictly to minimal consumers in `["alfars", "alfars-distributed", "alfars-py", "alfars-server"]`). |
| **Concurrency, HTTP Security & Raw-FS Hygiene** | **`9` critical defects**: `6` in `factor_board.rs` (leaked threads, accept-thread `503` deadlock, wake hang, Slowloris/$O(N^2)$ scan, cache races/leaks/poison, HTTP/1.1 `Host`/EOF/overshoot/`EINTR`/IPv6 bugs), racy `t2_weights.rs:337` `atomic_write`, `0o644` `private_key.json` + TOCTOU in `ml_bundle.rs`, missing cross-process lock in `trial_ledger.rs` + non-atomic `research_termination.rs`. | All **`9/9` defects closed** via `WorkerRegistry` + `RunningGuard` + `250ms` `503`, `5s` Slowloris + $O(N)$ scan + RFC 9112 `Host` guard, single-snapshot `DeclarativeFactorWarehouse` reads + `Arc::ptr_eq`/`404` eviction, L1 `write_bytes_atomic` (`0o600` + `UnixDirectoryChain`/`read_secret_bytes` `O_NOFOLLOW`), and L1 cross-process `ExclusiveFileLock`, backed by stress & regression tests. |
| **Lint Ratchet, CI, Python & Oracle** | `44` prod `.expect()`, `28` `eprintln!`, `20` `unreachable!`, `123` bare `#[allow]`, `~163` `unreachable_pub`, `7` `unused_self`, `8` unused deps; `--lib` omitted from CI (`7` compile-blocker categories + `61` real-lake tests); `~850+` prod LOC orchestration leaked in `alfars-py`; `0` orchestration oracle. | `#![forbid(unsafe_code)]` + **`15th / 21` 7/7 `[strict_lint_ratchet]` crate (4th L3 crate)**; offline `alfars-lab --lib` (`171/171` PASS) + `public_api_contract.rs` (`12/12` PASS) green in `Makefile` & CI; `5` `alfars-py` clusters absorbed (`-1,485` prod LOC); `alfars-py` (`0` bare `#[allow]`, `28` `__repr__`, `35` docstrings, `8` `u32::try_from`, dead `run()` removed, `.pyi` synced) & `alfars-server` (`4/4` tests) repaired; stdlib-only `lab_orchestration_oracle.py` (`1,393` LOC) + CI-gated `test_lab_core.py` (`8/8` PASS) & `9` newly enrolled offline suites (`28` CI Python suites). |

## Cross-Layer Seam: L3 Depth-2 Session Orchestrator (`alfars-lab` ↔ L0/L1/L2/L3/L4)

`alfars-lab` sits at **Depth 2 of Layer 3**: it coordinates Depth-0 (`alfars-audit`, `alfars-mine`), Depth-1 (`alfars-warehouse`), all seven L2 compute engines, and both L1 planes under a strict research epoch, while higher L3 (`alfars-distributed`) and L4 surfaces (`alfars`, `alfars-py`, `alfars-server`) depend downward on `alfars-lab` (with the dead `alfars-cli → alfars-lab` edge removed):

```text
[Sibling L3 Consumer]                                  [L4 Surfaces (Zero alfars-cli dep)]
  alfars-distributed (research bundle & task           alfars         (pure-Rust facade)
                      dispatch; slim authority         alfars-py      (thin PyO3 facade after Stage 2
                      seam reserved for ADR-021)                       absorption of ~850+ prod LOC)
                                                       alfars-server  (hardened Axum FactorBoard viewer)
           │                                                        │
           │ Core session/pipeline/bundle APIs                      │ Declarative session/pipeline/reporting
           │ (legacy surfaces strictly allowlisted)                 │ (legacy endpoints explicitly allowlisted)
           ▼                                                        ▼
┌───────────────────────────────────────────────────┐  ┌───────────────────────────────────────────────┐
│ L3 Depth-2 · alfars-lab Core (0/19 Legacy ·       │◄─┤ alfars-lab::legacy (7 Quarantined Subtrees)   │
│ #![forbid(unsafe_code)] · Zero tokio/reqwest/     │  │  Allowlist: ["alfars", "alfars-distributed",  │
│ pyo3/axum/alfars-finmath/sha2)                    │  │              "alfars-py", "alfars-server"]    │
│  Stratum 0–5: 29 Acyclic Modules                  │  │  • Explicit LegacyLab*Ext traits ONLY         │
│  AlfarsLab + pub(crate) LegacySessionSlots        │  │  • Zero inherent impls for core types         │
└──────────┬──────────────┬──────────────┬──────────┘  └──────────────────────┬────────────────────────┘
           │              │              │                                    │
           ▼              ▼              ▼                                    ▼
[L3 Depth-0 & Depth-1]  [L2 Clean Core (7/7)]   [L1 Clean Core (2/2)]   [17 Upstream Legacy Allowlists]
  alfars-audit (D0)       expr · strat · risk     alfars-data             Confined strictly inside
  alfars-mine  (D0)       book · portfolio        alfars-persistence      alfars_lab::legacy::*
  alfars-warehouse (D1)   executor · diag         (atomic · locks ·       (lab_compat & book::optimizer
                          (Zero alfars-finmath)    checkpoints)            100% deleted workspace-wide!)
           │              │              │
           └──────────────┴──────┬───────┘
                                 ▼
              [L0a alfars-core / L0b alfars-contracts]
                Sha256Sink · Time/VisibilityCtx · Domain IDs & DTOs
```

## Dissolving the 40/54-Module SCC (3 Surgical Cuts)

The baseline 40-module SCC is held together by exactly three structural knots. Breaking those three knots unlocks a clean acyclic DAG immediately:

```mermaid
flowchart LR
    subgraph BEFORE["Pre-ADR-020 Baseline: Giant 40/54-Module SCC (3 Structural Knots)"]
        k1["Knot 1 · error.rs:37 -> super::ResearchBundleError -> lib.rs -> research_bundle.rs"]
        k2["Knot 2 · impl AlfarsLab scattered across 22 files (23 impl blocks) + 4 inline legacy caches"]
        k3["Knot 3 · scheduler.rs -> strat_lgbm_research.rs solely for Workers::resolve"]
        k1 <--> k2
        k2 <--> k3
        k3 <--> k1
    end

    subgraph AFTER["Target ADR-020: Acyclic Core DAG + One-Way Legacy"]
        c1["Cut 1 · error.rs Pure Leaf (owns ResearchBundleError; decoupled from t4 legacy)"]
        c2["Cut 2 · parallel.rs Pure Leaf (lifts Workers & ResearchPool out of strat_lgbm_research)"]
        c3["Cut 3 · session.rs Core AlfarsLab + LegacySessionSlots (legacy attaches downstream via LegacyLab*Ext)"]
        c3 --> c1
        c3 --> c2
    end

    BEFORE --> AFTER
```

| Knot # | Baseline Cycle Mechanism (`a268b93`) | Surgical Cut (Stage 1a) | Resulting Invariant |
|---|---|---|---|
| **1** | `error.rs:37` imports `super::ResearchBundleError` from crate root (`lib.rs`), and `error.rs:35` imports `alfars_portfolio::legacy::t4::T4PortfolioError`, creating an immediate cycle between `error`, `lib`, and `research_bundle` while leaking legacy into `error`. | Move `ResearchBundleError` into `error.rs` and decouple `LabError` from `alfars_portfolio::legacy::t4` so `error` has zero crate-internal or legacy imports. | `error` is a **pure Stratum-0 leaf** (`0` internal deps, `0` legacy imports). |
| **2** | `impl AlfarsLab` is split across `22` files (`23` blocks), and `AlfarsLab` embeds `4` legacy-typed session caches directly (`FactorRegistry`, `TerminationNoticeSnapshot`, `DailyFactorInputs`, `strat_model_versions`). | Consolidate core `AlfarsLab` in `session.rs` with `pub(crate)` type-erased `LegacySessionSlots` (`HashMap<TypeId, Box<dyn Any + Send + Sync>>` + clean `pub(crate)` accessors); move legacy `AlfarsLab` methods into explicit `LegacyLab*Ext` traits inside `legacy/`. | **Zero `core → legacy` back-edges**; `legacy_forbid_inherent_impls` mechanically forbids inherent `impl` blocks for `AlfarsLab` and all core nominal types inside `legacy/`. |
| **3** | `scheduler.rs` imports `strat_lgbm_research.rs` solely to call `Workers::resolve`, locking the task scheduler and ML research modules in a mutual cycle. | Lift `Workers` and `ResearchPool` (from `strat_research_parallel.rs` / `strat_lgbm_research.rs`) into a pure `parallel.rs` leaf module. | `parallel` is a **pure Stratum-0 leaf**; zero scheduler↔strat cycles remain. |

## Target Core & Quarantine Topology (Rust 2024 Edition — ADR-020)

```mermaid
flowchart TB
    subgraph CORE["L3 Depth-2 · alfars-lab Core (11 Top-Level Files · 7 Domain Subtrees · 0 Cycles · 0 Legacy · #![forbid(unsafe_code)])"]
        s0["Foundation Leaves (error · parallel)"]
        s1["Data Plane (data::{data_env, dataspec, ephemeral_eval, factor_record, panel_assembly, panel_lineage})"]
        s2["Session Plane (session::{gates, runtime, state, lab, lifecycle})"]
        s3["Factors Plane (factors::{library, cache, matrix/*, postprocess_kernel, postprocess, corr})"]
        s4["Execution & Reporting (execution::{intraday, reports, tearsheet, t2_weights/*})"]
        s5["Modeling & Optimization (modeling::{label, preview, linear, online, lgbm, ml_bundle, research_opt/*})"]
        s6["Governance & Serving (governance::{trial_ledger, warehouse_diag, warehouse_eval, declarative_warehouse, factor_board})"]
        s7["Pipeline Sink (pipeline::{spec, live_predict, runner/*})"]

        s1 --> s0
        s2 --> s0
        s2 --> s1
        s3 --> s0
        s3 --> s1
        s3 --> s2
        s4 --> s0
        s4 --> s1
        s4 --> s2
        s4 --> s3
        s5 --> s0
        s5 --> s1
        s5 --> s2
        s5 --> s3
        s5 --> s4
        s6 --> s0
        s6 --> s1
        s6 --> s2
        s6 --> s3
        s6 --> s4
        s7 --> s0
        s7 --> s1
        s7 --> s2
        s7 --> s3
        s7 --> s4
        s7 --> s5
        s7 --> s6
    end

    subgraph LEGACY["alfars-lab::legacy (7 One-Way Quarantined Subtrees · Allowlist: alfars · alfars-distributed · alfars-py · alfars-server)"]
        ltg["legacy::task_graph (scheduler · records · stage_cache · lab_methods · tushare_hooks)"]
        lfw["legacy::factor_warehouse (factor_warehouse · onboarding · research · streamed · nonevaluable)"]
        lst["legacy::strat_legacy (catalog · catalog_source · feature_columns · library · run · lgbm_research/*)"]
        lop["legacy::opt_portfolio_legacy (opt_run · portfolio_run · real_opt_fixture)"]
        lex["legacy::execution_legacy (account_backtest · package · paper)"]
        lmn["legacy::local_mine_legacy (local_mine · inputs · mine_phase)"]
        lrb["legacy::research_bundle_legacy (research_bundle · transport [Linux zip/crc32fast])"]
    end

    ltg --> s2
    lfw --> s2
    lst --> s2
    lop --> s2
    lex --> s2
    lmn --> s2
    lrb --> s2
    lrb --> s0
```

```text
crates/alfars-lab/src/               # Reorganized Rust 2024 Layout (11 top-level files · 0 single-file dirs · max 1,619 prod LOC · 0 mod.rs · 0 pub use * · 0 #[path] · 0 SCCs)
├── lib.rs                           # `#![forbid(unsafe_code)]`, explicit core re-exports only (0 legacy root re-exports, 0 flat module aliases)
├── error.rs                         # [Pure Leaf] `LabError` (owns `ResearchBundleError`; decoupled from `t4` legacy)
├── parallel.rs                      # [Pure Leaf] `Workers`, `ResearchPool` thread-budgeting lifted from `strat_lgbm_research`
│
├── session.rs                       # Session domain facade (`AlfarsLab`, caches, `LegacySessionSlots`, `TushareLegacyHooks`)
├── session/                         # 6 cohesive subfiles (0 single-file dirs)
│   ├── gates.rs                     # Operational gate verdicts, preflight checks & reports
│   ├── runtime.rs                   # Telemetry/watchdog/incident (`ops`), release/rollback records, and L1 atomic termination sidecar
│   ├── state.rs                     # Session cache/hook/slot state carriers (`DynamicUniverseDef`, `InMemoryLabState`, `DataSpecOrigin`, `IndustrySpec`, `LegacySessionSlots`, `TushareLegacyHooks`)
│   ├── lab.rs                       # `AlfarsLab` struct, constructors (`new`, `from_data_spec_direct`, `from_parquet_direct`, `from_data_table`), internal accessors
│   ├── in_memory.rs                 # Stage-2 absorbed zero-disk `attach_sidecar_table` & `clone_truncated_in_memory`
│   └── lifecycle.rs                 # PIT `cutoff`/`generation` & window lifecycle, caches (`clear_session_caches`), gates/deploy/watchdog, catalog/styles/ledger/warehouse hooks, prod modes
│
├── data.rs                          # Declarative data domain facade
├── data/                            # 6 cohesive subfiles (replaces former 1-file `dataspec/` subdir)
│   ├── ephemeral_eval.rs            # Zero-disk ephemeral expression panel evaluation over L2 `alfars-expr`
│   ├── dataspec.rs                  # Declarative `DataSpec` panel binding & PIT window validation (std `HashMap`, byte scanner)
│   ├── data_env.rs                  # `LabDataEnv`, date/universe parsers, on-demand column sync/materialization, `FactorDataRefs`
│   ├── panel_lineage.rs             # Wire-identical `NamedDataVersion`, `StablePanelVersion`, `FactorPanelLineage`, revision chains & `factor_market_role`
│   ├── factor_record.rs             # `FactorValueProvenance` and `FactorValueRecord` wire carriers & validation/rehydration
│   └── panel_assembly.rs            # Shared factor panel resolution, chunked materialization & `assemble_factor_panel`
│
├── factors.rs                       # Declarative factor domain facade
├── factors/                         # 6 files + 4-file `matrix/` subdir
│   ├── library.rs                   # Curated static factor library catalog assets (`crates/alfars-lab/assets/factor_library/daily-v1.json`)
│   ├── cache.rs                     # Content-addressed `.afac` factor disk cache (L0a `Sha256Sink` + L1 LZ4/atomic writes)
│   ├── matrix.rs                    # Parallel multi-factor matrix & dynamic universe facade
│   ├── matrix/                      # 5 cohesive subfiles (`types <- universe <- {eval, raw} <- chunked`)
│   │   ├── types.rs                 # Request/outcome DTOs, label-only operator firewall, budget sizing & fingerprinting
│   │   ├── universe.rs              # Primary OHLCV presence masking, inline dynamic universe planning & `eval_universe_mask(s)_matrix`
│   │   ├── eval.rs                  # Shared-panel parallel `run_factor_matrix` evaluator
│   │   ├── raw.rs                   # Unlagged `eval_raw_factor_matrix(_many)`, `plan_field_chunks`, lagged alignment & dynamic members
│   │   └── chunked.rs               # Stage-2 absorbed `plan_budgeted_factor_chunks` & `eval_factors_chunked` fault-isolating retry loop
│   ├── postprocess_kernel.rs        # Pure stateless postprocess specs, $O(N)$ FWL row kernels & folded `daily_styles` preconditions
│   ├── postprocess.rs               # Session-bound cross-sectional postprocessing orchestration (`postprocess_factor*`, `resolve_strat_mask`)
│   └── corr.rs                      # Pairwise cross-sectional factor correlation matrix computation & report
│
├── modeling.rs                      # Declarative modeling, ML bundle & optimization domain facade
├── modeling/                        # 7 files + 3-file `research_opt/` subdir
│   ├── label.rs                     # Forward-return label panel evaluation & evidence wire carriers
│   ├── preview.rs                   # Walk-forward signal preview (`StratPreview`)
│   ├── linear.rs                    # Regularized linear walk-forward & live-row synthesis
│   ├── online.rs                    # Online expert stacking walk-forward & live-row inference
│   ├── lgbm.rs                      # Declarative LightGBM walk-forward & live-row modeling
│   ├── ml_bundle.rs                 # Desensitized `.npy` bundle export/import (CS via `alfars-expr::kernels::cs`)
│   ├── research_opt.rs              # Declarative research optimization & closed-loop backtest facade
│   └── research_opt/                # 3 cohesive subfiles (`spec <- solve <- runner`)
│       ├── spec.rs                  # `ResearchOptSpec`, solver/covariance/risk-budget enums & result/diagnostic carriers
│       ├── solve.rs                 # Lagged context preloading, masked covariance & single-date solver dispatch
│       └── runner.rs                # Causal rebalance scheduling, `run_research_opt` & `run_closed_loop_opt_backtest`
│
├── execution.rs                     # Execution, explicit-weight/quantile backtest & tearsheet domain facade
├── execution/                       # 4 files + 5-file `t2_weights/` subdir
│   ├── intraday.rs                  # Intraday replay & rebalance step orchestration over L2 `alfars-executor`
│   ├── reports.rs                   # `ContractMultiplierSpec`, `ExecutionSpec`, `slice_backtest` & comparison report DTOs
│   ├── tearsheet.rs                 # Pure-Rust HTML/SVG tearsheet renderer over L2 `alfars-diag`
│   ├── t2_weights.rs                # Explicit-weights, quantile backtest & market panel facade + unit tests
│   └── t2_weights/                  # 5 cohesive subfiles (`types <- market <- explicit <- quantile_types <- quantiles`)
│       ├── types.rs                 # Explicit-weights request/report DTOs, binary market codec, lookahead & validation
│       ├── market.rs                # Market panel loading, backward adjustment, source fingerprinting & `load_market_panel`
│       ├── explicit.rs              # `T1`/`T2` execution kernels, NAV summaries, `run_explicit_weights` & `run_signal_backtest`
│       ├── quantile_types.rs        # Quantile DTOs, shared long-only market prep, compact summaries & IC decay
│       └── quantiles.rs             # Parallel `run_quantile_backtest(_many, _many_ext)` runner
│
├── governance.rs                    # Research governance & read-only serving domain facade
├── governance/                      # 5 cohesive subfiles (replaces former 1-file `declarative_warehouse/` subdir)
│   ├── trial_ledger.rs              # Multi-testing governance (`TrialLedger`: BH/BY-FDR, DSR, test-unseal audit)
│   ├── warehouse_diag.rs            # Train-only warehouse diagnostics (distribution, quantiles, IC decay, nearest peers)
│   ├── warehouse_eval.rs            # `LabWindowGuard`, hygiene/truncation checks, alpha quantile eval & MD/HTML renderers
│   ├── declarative_warehouse.rs     # Active Train-only batch runner, policy revision & catalog export over L3 `alfars-warehouse`
│   └── factor_board.rs              # Read-only HTTP/1.1 `FactorBoardServer` (`assets/factor_board.html`)
│
├── pipeline.rs                      # Declarative `Pipeline` & execution runtime domain facade
├── pipeline/                        # 3 files + 8-file `runner/` subdir
│   ├── spec.rs                      # `PipelineSpec`, model/blend/universe DTOs, canonical JSON & matrix comparison helpers
│   ├── live_predict.rs              # Live prediction result canonicalization, max-weight caps & single-step opt solver
│   ├── runner.rs                    # Pure-Rust `PipelineRunner` facade
│   └── runner/                      # 9 cohesive subfiles (`helpers <- {parity, live, pseudo_types, types} <- pseudo_prod / execute <- {audit, batch}`)
│       ├── helpers.rs               # Book/model/execution spec parsers, external factor alignment & universe registration
│       ├── parity.rs                # Detailed matrix, universe & callback parity comparators
│       ├── live.rs                  # `HoistedLiveContext`, `build_hoisted_live_context_pure` & `evaluate_live_step_from_hoisted`
│       ├── pseudo_types.rs          # Pseudo-production target LRU cache, Arrow routing extraction & replay DTOs
│       ├── pseudo_prod.rs           # Chronological day-by-day `run_pseudo_prod_pure` replay & settlement loop
│       ├── types.rs                 # `PipelineModelOutput`, `PipelineSignalOutput`, run/live/truncation options & helpers
│       ├── execute.rs               # `PipelineRunner::run` end-to-end execution stage & signal/opt fingerprinting
│       ├── audit.rs                 # `PipelineRunner::{predict_live, run_pseudo_prod, audit_truncation_table}`
│       └── batch.rs                 # Stage-2 absorbed `run_pipelines_batch`, `audit_parity_for_lab` & `audit_truncation_for_lab`
│
├── legacy.rs                        # One-way policy-quarantined legacy root (0 core back-edges; `legacy_forbid_inherent_impls` locked)
└── legacy/                          # 7 quarantined subtrees (17 upstream allowlists confined here)
    ├── task_graph.rs                # `scheduler`, `records`, `records/stage_cache`, `research_stage_cache`, `lab_methods`, `tushare_hooks`; `LegacyLab{Data,TaskGraph}Ext`
    ├── factor_warehouse.rs          # `onboarding`, `research`, `streamed`, `nonevaluable`; `LegacyLabWarehouseExt`
    ├── strat_legacy.rs              # `catalog`, `catalog_source`, `feature_columns`, `library`, `run`, `lgbm_research/*`; `LegacyLabStratExt`
    ├── opt_portfolio_legacy.rs      # `opt_run`, `portfolio_run`, `real_opt_fixture`; `LegacyLabOptExt`
    ├── execution_legacy.rs          # `account_backtest`, `package`, `paper`; `LegacyLabExecutionExt`
    ├── local_mine_legacy.rs         # `local_mine`, `inputs`, `mine_phase`; `LegacyLabMineExt`
    └── research_bundle_legacy.rs    # `research_bundle`, Linux `transport` (`zip`/`crc32fast`) & `transport_unsupported`; `LegacyLabBundleExt`
crates/alfars-lab/tests/             # Offline external integration suites
└── *.rs                             # 9 offline integration suites (`dataspec`, `declarative_warehouse`, `factor_board`, `factor_library_catalog`, `lab_core`, `pipeline`, `pipeline_runner`, `pseudo_prod_intraday`, `warehouse_diagnostics`) + `public_api_contract.rs` (Stage 1b)
```

### Internal Acyclic Dependency Rules

- **Strict Acyclic File/Submodule Core DAG (`0` cycles across all `69` core files)**:
  - **Foundation leaves (`error`, `parallel`)**: `error` has `0` internal deps; `parallel` depends only on `error`.
  - **Data plane (`data/*`)**: `ephemeral_eval <- dataspec`, `data_env <- panel_lineage <- factor_record`, `data_env <- panel_assembly`; depends only on `{error, parallel}`.
  - **Pure cross-domain leaves (`factors::library`, `factors::postprocess_kernel`, `governance::trial_ledger`)**: zero dependency on `session::{lab, lifecycle}` (`postprocess_kernel` imports only `session::state::IndustrySpec`), allowing `session::lifecycle` to orchestrate them with `0` file-level cycles.
  - **Session plane (`session/*`)**: `gates <- runtime`, `state <- lab <- lifecycle`.
  - **Factors (`factors/*`)**: `postprocess_kernel <- cache`, `matrix/{types <- universe <- {eval, raw}}`, `{postprocess_kernel, cache, matrix} <- postprocess <- corr`.
  - **Execution (`execution/*`)**: `intraday`, `reports`, `tearsheet`, and `t2_weights/{types <- market <- explicit <- quantile_types <- quantiles}`.
  - **Modeling (`modeling/*`)**: `{label, preview, linear, online, lgbm, ml_bundle}` and `research_opt/{spec <- solve <- runner}`.
  - **Governance (`governance/*`)**: `{trial_ledger, warehouse_diag, warehouse_eval} <- declarative_warehouse <- factor_board`.
  - **Pipeline sink (`pipeline/*`)**: `{spec, live_predict}` and `runner/{helpers <- {parity, live, pseudo_types, types} <- pseudo_prod / execute <- audit}`.
- **One-Way Legacy Quarantine**:
  - `legacy::*` may depend on core domain modules (attaching to `AlfarsLab` strictly via `LegacyLab*Ext` traits and `pub(crate)` `LegacySessionSlots` / accessors).
  - **Zero core module** may import `crate::legacy::*` or any of the workspace's `[architecture.legacy_quarantine]` paths (`0 / 19` legacy allowlists in core).
  - `tools/policy.toml [architecture.legacy_forbid_inherent_impls]` mechanically forbids inherent `impl` blocks for `AlfarsLab` and every core nominal type inside `crates/alfars-lab/src/legacy/`.

### Core & Quarantine Module Boundaries

| Domain / Subtree | Owns (Target — ADR-020) | Strictly Forbidden |
|---|---|---|
| **Stratum 0 (`error`, `parallel`, `config`, `gates`, `ops`, `release`, `research`, `research_termination`, `reports`)** | `LabError` (incl. `ResearchBundleError`), `Workers`/`ResearchPool`, operational gates, pruned active config/ops/release/research DTOs, atomic termination sidecar publication, report/multiplier specs | Crate-root back-edges, `alfars_portfolio::legacy::t4`, `alfars_data::legacy::research`, dead B4/B5 scaffolds, raw `create_new` sidecar writes |
| **Stratum 1 (`dataspec`, `ephemeral_eval`, `factor_*`)** | `DataSpec` assembly, zero-disk ephemeral expression eval, factor library, content-hashed cache (`Sha256Sink`), postprocess, parallel matrix, correlation matrix | `ahash`, `regex`, raw `sha2`, `alfars_data::legacy::*`, `alfars_expr::legacy::*`, disk-mutating side effects in `ephemeral_eval` |
| **Stratum 2 (`ml_bundle`, `daily_styles`, `research_opt`)** | Desensitized `.npy` bundle export/import (`0o600` atomic `private_key.json`, `O_NOFOLLOW`), daily style orchestration, declarative optimization orchestration | Duplicated CS math / `alfars-finmath` (delegated to `alfars-expr::kernels::cs`), raw non-atomic `fs::write`, `symlink_metadata → fs::read` TOCTOU |
| **Stratum 3 (`t2_weights`, `pseudo_prod_intraday`, `tearsheet`)** | Explicit-weight caching via L1 `write_bytes_atomic`, intraday replay orchestration, pure-Rust HTML/SVG tearsheet rendering | Hand-rolled `with_extension("tmp")` + `fs::rename`, raw `sha2`, `alfars_executor::legacy::*`, duplicating L2 execution/diagnostic kernels |
| **Stratum 4 (`trial_ledger`, `declarative_warehouse`, `factor_board`)** | L1 `ExclusiveFileLock`-guarded `TrialLedger`, declarative batch runner / `LabWindowGuard` / HTML-MD reporting, hardened read-only HTTP/1.1 `FactorBoardServer` | In-process-only RMW locks, passive catalog duplication (owned by `alfars-warehouse::declarative`), detached worker threads, accept-thread blocking writes, `axum`/`tokio` |
| **Stratum 5 (`session`, `pipeline`, `pipeline_runner`, `live_predict`)** | Core `AlfarsLab`, PIT `cutoff` & monotonic `generation`, `LegacySessionSlots`, Stage-2 absorbed orchestration (`attach_sidecar_table`, `clone_truncated_in_memory`, `export_desensitized_bundle`, `eval_factors_chunked`, `resolve_contract_multipliers_for_request`, `run_pipelines_batch`, `audit_parity_for_lab`, `audit_truncation_for_lab`), `predict_live`, `run_pseudo_prod` | Inline legacy-typed fields on `AlfarsLab`, `crate::legacy::*` imports, `pyo3`, dead `AlfarsLab.run()`, zero-caller methods |
| **`legacy::*` (`7` quarantined subtrees)** | Active legacy task-graph (`scheduler`/`records`/`package`/`paper`/`mine_phase`), W2/W3 warehouse, legacy strat, opt/portfolio, account backtest, local mine, and Linux research-bundle transport workflows | Inherent `impl` blocks for any core type (`legacy_forbid_inherent_impls`), `core → legacy` back-edges, crate-root re-exports, `alfars_persistence::legacy::lab_compat`, `alfars_book::legacy::optimizer`, uncompiled orphans, `local_mine_named*.rs`, broken real-lake fixtures |

## Concurrency, HTTP Security & Raw-FS Defect Register (9 Defects — Target Stage 1b Fixes)

Every verified baseline defect (`a268b93`) maps to a concrete Stage 1b structural fix and regression test:

| # | Severity | Baseline Location (`a268b93`) | Defect Summary | Target Stage 1b Structural Fix |
|---|---|---|---|---|
| **1** | **High (Thread Leak)** | `factor_board.rs:368–378` | Connection worker threads are spawned detached and untracked, leaking past `FactorBoardServer::stop()` and `Drop` (holding warehouse state and temp dirs open). | Track active connection worker handles / bounded worker pool with coordinated shutdown signaling so `stop()` and `Drop` drain and join all worker threads cleanly. |
| **2** | **Critical (Deadlock / DoS)** | `factor_board.rs:379–389` | When `ConnectionGate` is saturated, `accept_loop` synchronously calls `write_response(503)` directly on the accept thread with **no write timeout**, allowing one stalled client to deadlock all listener accepts indefinitely. | Configure a short bounded write timeout or non-blocking best-effort `503` rejection off the critical accept path so no single client can stall `accept_loop`. |
| **3** | **High (Shutdown Hang / Race)** | `factor_board.rs:317–331, 351–401` | Blocking `listener.incoming()` relies on a single self-connect wake probe that can hang if the backlog is full or race with `running` flag updates (`running` stays misleadingly true or races with abnormal exit). | Use non-blocking / poll-timed accept loop (or deterministic wake loop coupled with `stop_flag`) and RAII scope-guard clearing of `running` on every exit path. |
| **4** | **Critical (Slowloris DoS / $O(N^2)$)** | `factor_board.rs:425–478` | Per-`read()` timeout (`IO_TIMEOUT`) resets on every 1-byte trickle — letting a client hold a connection permit for up to `16 KiB × 5 s ≈ 22 hours` — while `find_header_end(&buf)` rescans from byte `0` on every read ($O(N^2)$). | Enforce a strict **total request header deadline** (`Instant::now() + MAX_HEADER_READ_DURATION`) shrinking remaining socket read timeout per iteration, and scan only the newly appended window (`start.saturating_sub(3)`) in $O(N)$ time. |
| **5** | **High (Cache Races / Poison)** | `factor_board.rs` (`BoardState::warehouses` cache paths) | Multi-lock TOCTOU reload, blind cache eviction without `Arc::ptr_eq` identity checks (evicting a freshly reloaded entry), torn multi-lock snapshots, deleted-asset cache leaks, and silent `Mutex` poison swallowing. | Reload under coherent single-snapshot semantics, guard eviction with `Arc::ptr_eq`, prune deleted asset entries deterministically, and handle mutex poisoning fail-closed instead of silently swallowing errors. |
| **6** | **High (HTTP/1.1 Protocol / DNS Rebinding)** | `factor_board.rs:298–304, 445–485` | Missing HTTP/1.1 `Host` header validation (exposing localhost viewers to DNS-rebinding), premature-EOF acceptance (`Ok(0) => break` before `\r\n\r\n`), `MAX_REQUEST_BYTES` overshoot (`+1,024` bytes), `ErrorKind::Interrupted` (`EINTR`) misclassified as timeout/close, and IPv6 `[::1]` URL double-bracketing (`http://[[::1]]:port/`). | Enforce strict localhost/bound-host `Host` validation, reject premature EOF before `\r\n\r\n` with `400`, cap reads at `MAX_REQUEST_BYTES - buf.len() + 1`, retry on `EINTR`, and normalize IPv6 bracket formatting in `url()`. |
| **7** | **High (Racy Raw Write)** | `t2_weights.rs:337–347` | Hand-rolled `atomic_write` writes to deterministic `path.with_extension("tmp")` via `fs::write` + `fs::rename` with zero `fsync`, zero unique temp path, and zero parent-directory sync — racing under concurrent writers and risking torn files on crash. | Delete hand-rolled `atomic_write` and delegate strictly to L1 `alfars_persistence::atomic::write_bytes_atomic` (unique temp file + `sync_all` + atomic rename + parent dir sync). |
| **8** | **Critical (Secret Exposure & TOCTOU)** | `ml_bundle.rs:776–849, 983–1085` | Five raw non-atomic `fs::write` calls (`features.npy`, `labels.npy`, `mask.npy`, `manifest.json`, `private_key.json`); `private_key.json` (the de-anonymization permutation key) written with default umask (`0o644` world-readable instead of `0o600`); and `fs::symlink_metadata` → `fs::read` symlink-swap TOCTOU during bundle verification. | Persist all `5` bundle artifacts via L1 `write_bytes_atomic` (enforcing `unix_mode: Some(0o600)` strictly on `private_key.json`), and replace `symlink_metadata` + `fs::read` with L1 `O_NOFOLLOW` regular-file opens during verification. |
| **9** | **Critical (Lost FDR/DSR Trials & Non-Atomic Sidecar)** | `trial_ledger.rs:384–935`, `research_termination.rs:104–118` | `TrialLedger` synchronizes read-modify-write JSON updates with an in-process per-instance `Mutex<()>` only — zero cross-process lock allows concurrent sessions to silently overwrite updates and undercount cumulative family size $m_{\text{cum}}$ for BH/BY-FDR and DSR; `research_termination::write_sidecar` uses non-atomic `OpenOptions::create_new`. | Guard every `TrialLedger` read-modify-write transaction with L1 cross-process `alfars_persistence::atomic::ExclusiveFileLock` (re-reading under lock before atomic publication), and migrate `research_termination::write_sidecar` onto L1 `write_bytes_atomic`. |

## Domino Deletions, 19-Allowlist Legacy Disposition & Dependency Profile

### Legacy Quarantine Transitions (`tools/policy.toml [architecture.legacy_quarantine]`)

`alfars-lab` consumes **`19` of the workspace's `23`** legacy allowlists at baseline `a268b93` (sole remaining consumer of `6`):

| # | Baseline Consumed Allowlist (`a268b93`) | Baseline Status | ADR-020 Stage-1a Action | Workspace Outcome |
|---|---|---|---|---|
| **1** | `alfars_persistence::legacy::lab_compat` | **Sole consumer** (`134` LOC) | **Domino Deletion #1**: Inline `3` exchange checkpoint prefixes directly over clean core `CheckpointStore`; remove stub `EventLogStore::read`; delete `crates/alfars-persistence/src/legacy/lab_compat.rs`. | **100% deleted workspace-wide (`-134` LOC)**; `alfars-persistence::legacy` becomes strictly `["alfars-distributed"]`-only (retiring in ADR-021) |
| **2** | `alfars_book::legacy::optimizer` | **Sole consumer** (`1,500` LOC) | **Domino Deletion #2**: Migrate `8`-input `scheduler.rs::run_book` (`~5` lines) and `crates/alfars/tests/e2e_full_flow.rs` onto clean core `alfars-book`; delete `crates/alfars-book/src/legacy/optimizer.rs`. | **100% deleted workspace-wide (`-1,500` LOC)**; halves `alfars-book::legacy` (leaving only `neutral_qp`) |
| **3–4** | `alfars_data::legacy::{execution, research}` | Shared (`3` / `7` crates) | Clean `~10` core seams & decouple `AlfarsLab` caches via `LegacySessionSlots`; confine strictly inside `alfars_lab::legacy::*`. | **0 uses in `alfars-lab` core** |
| **5–7** | `alfars_expr::legacy::{factor_warehouse, registry, qcut}` | Shared (`3` / `4` / `2` crates) | Decouple `AlfarsLab::registry` via `LegacySessionSlots`; confine strictly inside `alfars_lab::legacy::*`. | **0 uses in `alfars-lab` core** |
| **8** | `alfars_strat::legacy::factor_warehouse` | Shared (`3` crates) | Decouple `AlfarsLab::strat_model_versions` via `LegacySessionSlots`; confine strictly inside `alfars_lab::legacy::strat_legacy`. | **0 uses in `alfars-lab` core** |
| **9** | `alfars_book::legacy::neutral_qp` | Shared (`3` crates) | Confine strictly inside `alfars_lab::legacy::opt_portfolio_legacy`. | **0 uses in `alfars-lab` core** |
| **10** | `alfars_portfolio::legacy::t4` | Shared (`3` crates) | Decouple `error.rs:35`; confine strictly inside `alfars_lab::legacy::{task_graph, opt_portfolio_legacy}`. | **0 uses in `alfars-lab` core** |
| **11–15** | `alfars_executor::legacy::{matching, research, serial_matrix, account_matrix, portfolio_t4}` | Shared (`research` & `portfolio_t4` **sole consumer**) | Confine all `5` strictly inside `alfars_lab::legacy::{task_graph, execution_legacy, opt_portfolio_legacy}`. | **0 uses in `alfars-lab` core** |
| **16–17** | `alfars_diag::legacy::{factor_evidence, screen}` | Shared (`3` / `2` crates) | Confine strictly inside `alfars_lab::legacy::{task_graph, factor_warehouse}`. | **0 uses in `alfars-lab` core** |
| **18–19** | `alfars_warehouse::legacy::{execution_storage, w2_diag}` | **Sole consumer** | Confine strictly inside `alfars_lab::legacy::{task_graph, factor_warehouse}`. | **0 uses in `alfars-lab` core** |
| **New** | `alfars_lab::legacy::{task_graph, factor_warehouse, strat_legacy, opt_portfolio_legacy, execution_legacy, local_mine_legacy, research_bundle_legacy}` | Policy-quarantined legacy sink | Exact minimal allowlists strictly within `["alfars", "alfars-distributed", "alfars-py", "alfars-server"]`; zero crate-root re-exports; all core nominal types locked in `legacy_forbid_inherent_impls`; `LegacyLab*Ext` traits only. | Workspace allowlists shrink `23 → 21` upstream; **`0/19` legacy in `alfars-lab` core** |

### Dependency Profile (`33 prod / 5 dev` → `23 prod [21 Cross-Platform + 2 Linux-Only] / 3 dev`)

| Dependency Group | Pre-ADR-020 Baseline (`a268b93`) | Target State (ADR-020 Stages 1a–3) |
|---|---|---|
| **Retained Workspace Production Dependencies (`14`)** | `alfars-core`, `alfars-contracts`, `alfars-data`, `alfars-persistence`, `alfars-expr`, `alfars-strat`, `alfars-risk`, `alfars-book`, `alfars-portfolio`, `alfars-executor`, `alfars-diag`, `alfars-audit`, `alfars-warehouse`, `alfars-mine` | **All `14` retained** (core modules import clean core only; all `17` remaining upstream legacy allowlists confined strictly to `alfars_lab::legacy`) |
| **Retained Cross-Platform External Production Dependencies (`7`)** | `arrow`, `chrono`, `rayon`, `serde`, `serde_json`, `toml`, `tracing` | **All `7` retained** (`14 + 7 = 21` cross-platform prod deps) |
| **Linux-Target-Scoped Production Dependencies (`2`)** | `zip`, `crc32fast` (pulled unconditionally on all targets) | Scoped strictly under `[target.'cfg(target_os = "linux")'.dependencies]` for `legacy::research_bundle_legacy` (`21 + 2 = 23` Linux prod deps; `21` on non-Linux) |
| **Dropped Production Dependencies (`9`)** | `anyhow`, `csv`, `ndarray`, `parking_lot` (unused); `sha2` (→ L0a `Sha256Sink`); `ahash` (→ `std::collections::HashMap`); `regex` (→ byte scanner); `uuid` (→ atomic counter); `alfars-finmath` (→ `alfars-expr::kernels::cs`) | **All `9` removed from `alfars-lab`** |
| **Demoted Production Dependency (`1`)** | `parquet` (used only in `#[cfg(test)]` & integration suites) | **Moved from `[dependencies]` to `[dev-dependencies]`** (`-10` total prod deps on Linux / `-12` on non-Linux) |
| **Dev Dependencies (`5 → 3`, `-2`)** | `alfars-data[test-support]`, `tempfile`, plus unused `approx`, `proptest`, `rand_distr` | **`3` dev deps** (`alfars-data[test-support]`, `parquet`, `tempfile`; `approx`/`proptest`/`rand_distr` dropped) |
| **Downstream Consumer Cleanup** | `crates/alfars-cli/Cargo.toml:15` holds dead unused `alfars-lab` dep | **Removed from `crates/alfars-cli/Cargo.toml`** |

## Dead / Orphan / Broken-Test Pruning & `--lib` CI Blocker Inventory

| Category | Verified Baseline (`a268b93`) | Target Stage 1a / 1b Action |
|---|---|---|
| **Uncompiled Orphan Files (`473` LOC)** | `strat_native_campaign_real.rs` (`252` LOC), `strat_opt_history_diagnostic_real.rs` (`221` LOC) | Direct-delete in Stage 1a (`0` module declarations, never compiled). |
| **Unimplemented CR-193 `local_mine_named*.rs` (`3,540` LOC)** | `6` test-only files (`local_mine_named{, _codec, _economics, _inputs, _records, _tests}.rs`, only `2` tests) | Direct-delete in Stage 1a (`0` production callers). |
| **Dead / 100%-Ignored / Broken Real-Lake Test Files (`~7,176` LOC)** | `10` files referencing nonexistent `NativeReplayPermit` and impossible cross-crate `#[cfg(test)]` fixtures | Direct-delete in Stage 1a (cannot compile offline and test deleted pre-ADR-006 interfaces). |
| **Dead B4/B5 Scaffolds & Zero-Caller Surface** | Dead scaffolds in `ops.rs`, `research.rs`, `config.rs`, `3` unwired `DEBT-047` `TaskKind` stations, 0-caller `AlfarsLab` methods, dead Python `AlfarsLab.run()` | Prune in Stage 1a (Rust) and Stage 3 (`AlfarsLab.run()` in Python). |
| **`--lib` CI Compile Blockers (`7` categories + `61` real-lake tests)** | `55` stale `alfars_persistence` warehouse imports, `76` stale/deleted `alfars_diag` imports, `11` impossible cross-crate `#[cfg(test)]` imports, missing `NativeReplayPermit`, `factor_warehouse.rs:7541`, `summarize_additive_range`, `10` broken pre-workspace `include_str!` paths, `61` real-lake tests | Resolve all `7` categories in Stage 1b, gate real-lake tests cleanly, add `tests/public_api_contract.rs`, and wire `cargo test -p alfars-lab --lib` into `Makefile` & CI. |

## Cross-Workspace Absorption, Ejection, Reserved & Rejected Boundaries (`Replace-Don't-Append`)

| Disposition | Capability | Source / Owning Location | Target Action |
|---|---|---|---|
| **Absorb Now (#1 · Stage 2)** | In-memory session state, sidecar attach & zero-disk truncation clone (`~220` LOC) | `crates/alfars-py/src/{lab.rs, lab_direct.rs}` | Move to `AlfarsLab::{attach_sidecar_table, clone_truncated_in_memory}` (`session.rs`) and replace PyO3 copies in the same commit |
| **Absorb Now (#2 · Stage 2)** | Desensitized ML bundle orchestration (`~205` LOC) | `crates/alfars-py/src/ns/ml.rs:510–715` | Move to `AlfarsLab::export_desensitized_bundle` (`session.rs` / `ml_bundle.rs`) and replace PyO3 copy in the same commit |
| **Absorb Now (#3 · Stage 2)** | Budget-aware factor chunk planning & retry loop (`~120` LOC) | `crates/alfars-py/src/ns/factor_ops.rs:189–320` | Move to `AlfarsLab::eval_factors_chunked` (`session.rs`) and replace PyO3 copy in the same commit |
| **Absorb Now (#4 · Stage 2)** | Contract multiplier panel field resolution (`~58` LOC) | `crates/alfars-py/src/lab_backtest.rs:59–116` | Move to `AlfarsLab::resolve_contract_multipliers_for_request` (`session.rs` / `reports.rs`) and replace PyO3 copy in the same commit |
| **Absorb Now (#5 · Stage 2)** | Multi-pipeline shared-factor dedup & non-callback parity/truncation audit orchestration (`~250+` LOC) | `crates/alfars-py/src/pipeline.rs` | Move to `pipeline_runner::{run_pipelines_batch, audit_parity_for_lab, audit_truncation_for_lab}` and replace PyO3 copies in the same commit |
| **Eject / Delegate (Stage 1a–1b)** | `ml_bundle.rs` CS transforms; hand-rolled atomic writes & locks; raw `sha2` | `alfars-expr::kernels::cs`, L1 `alfars-persistence`, L0a `Sha256Sink` | Replace inline copies with owning-plane calls; drop `alfars-finmath` and `sha2` from `alfars-lab` |
| **Reserved (Future ADRs)** | Slim `alfars-distributed` authority seam (ADR-021); future retirement of `17` `alfars_lab::legacy` allowlists; `alfars-server` Axum FactorBoard routes | `alfars-distributed`, L4 refactor | Preserved behind clean seams / policy quarantine until dedicated downstream milestones |
| **Rejected (Wrong Plane / Crate)** | Pure `DataSpec` PyO3 DTO wrappers (`alfars-py/src/dataspec.rs`), PyO3 dict/table projections (`alfars-py/src/reports.rs`), `alfars-cli` write-side ingest, `alfars-distributed` cluster dispatch, moving `zip`/`crc32fast` into L1 `alfars-persistence` | Respective owning crates | Permanently outside `alfars-lab` / `alfars-persistence` |

## 4-Stage Vertical Implementation Summary (`1a → 1b → 2 → 3` — Complete)

Full rationale and verified completion records live in [ADR-020](../../../decisions/ADR-020-l3-session-orchestrator-lab-decomposition.md#staged-vertical-implementation-roadmap-stages-1a3--complete):

1. **Stage 1a (Dead/Orphan Pruning, Double Domino Deletion, Manifest Diet, SCC Dissolution & Quarantine)**: Delete `2` orphans (`473` LOC), `6` `local_mine_named*.rs` (`3,540` LOC), `10` broken real-lake test files (`~7,176` LOC), dead B4/B5 scaffolds & 0-caller methods, and dead `alfars-cli` dep; delete `alfars_persistence::legacy::lab_compat` (`-134` LOC) and `alfars_book::legacy::optimizer` (`-1,500` LOC + `crates/alfars/tests/e2e_full_flow.rs`); shrink manifest `33/5 → 23/3` (`ml_bundle.rs` CS delegation drops `alfars-finmath`; `zip`/`crc32fast` Linux-scoped); execute all `3` SCC cuts (`error`, `parallel`, `session` + `LegacySessionSlots`), remove `16` `#[path]` & `2` `pub use *`, and establish `0/19`-legacy core + `7`-subtree `alfars_lab::legacy` (`LegacyLab*Ext` traits, `legacy_forbid_inherent_impls` locked).
2. **Stage 1b (9 Concurrency/HTTP/FS Fixes, `--lib` CI Wiring & 15th Strict Lint Ratchet)**: Fix all `6` `factor_board.rs` defects + stress tests; migrate `t2_weights.rs:337` & `research_termination.rs:104` to L1 `write_bytes_atomic`; harden `ml_bundle.rs` (`write_bytes_atomic`, `0o600` `private_key.json`, `O_NOFOLLOW`); guard `trial_ledger.rs` with L1 cross-process `ExclusiveFileLock`; eliminate all 7/7 lint debt (`44` `.expect()`, `28` `eprintln!`, `20` `unreachable!`, `123` bare `#[allow]`, `~163` `unreachable_pub`, `7` `unused_self`); resolve all `7` `--lib` compile-blocker categories, add `tests/public_api_contract.rs`, wire `cargo test -p alfars-lab --lib` into `Makefile` & CI, and lock **15th / 21** 7/7 `[strict_lint_ratchet]` crate (**4th L3 crate**).
3. **Stage 2 (Vertical Cross-Workspace Absorption)**: Vertically absorb all `5` pure-Rust orchestration clusters (`~850+` prod LOC) from `crates/alfars-py` into `crates/alfars-lab` (`attach_sidecar_table`, `clone_truncated_in_memory`, `export_desensitized_bundle`, `eval_factors_chunked`, `resolve_contract_multipliers_for_request`, `run_pipelines_batch`, `audit_parity_for_lab`, `audit_truncation_for_lab`), replacing PyO3 copies in the same commit (`Replace-Don't-Append`).
4. **Stage 3 (PyO3 & Axum Repairs, Stdlib-Only Oracle, CI Enrollment & Living Docs Closeout)**: Repair audited `crates/alfars-py` defects (`AlfarsLab` + `6` `*NS` + `20` remaining classes `__repr__`/docstrings, `91` reasoned `#[allow]`, `.pyi` `warmup`/`Literal` fixes, `u32::try_from` bounds, remove dead `AlfarsLab.run()`); harden `crates/alfars-server/src/main.rs`; create stdlib-only `py-alfars/tests/oracles/lab_orchestration_oracle.py` + CI-gated `test_lab_core.py` (+ enroll high-value offline Python suites into CI); close out living documentation (including stale `docs/README.md`, `docs/developer/README.md`, and `docs/user-guide/`).

## Architectural Invariants

- **Strict Acyclic 29-Module Core DAG + One-Way Quarantine**: `error` and `parallel` pure leaves; `0` internal cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` `core → legacy` edges, `0` crate-root legacy re-exports, `AlfarsLab` decoupled via `pub(crate)` `LegacySessionSlots`, and `legacy_forbid_inherent_impls` mechanically locked in `tools/policy.toml` for all core nominal types (`LegacyLab*Ext` traits only).
- **Double Upstream Domino Deletion & 0/19 Core Legacy Hygiene**: `alfars_persistence::legacy::lab_compat` (`-134` LOC) and `alfars_book::legacy::optimizer` (`-1,500` LOC) 100% deleted workspace-wide (`23 → 21` workspace allowlists); `0 / 19` legacy allowlists consumed in `alfars-lab` core; all `17` remaining upstream allowlists confined strictly inside `alfars_lab::legacy::*`.
- **Manifest Diet (`23` Prod / `3` Dev) & Zero Redundant L0/L1/L2 Re-implementations**: `21` cross-platform + `2` Linux-only (`zip`/`crc32fast`) prod deps, `3` dev deps; zero `alfars-finmath`, `sha2`, `anyhow`, `csv`, `ndarray`, `parking_lot`, `ahash`, `regex`, `uuid`, `tokio`, `reqwest`, `pyo3`, or `axum`; dead `alfars-cli → alfars-lab` removed.
- **Zero Unremediated Concurrency, HTTP Security & Raw-FS Defects**: All `9/9` defects closed across `factor_board.rs`, `t2_weights.rs`, `ml_bundle.rs` (`0o600` atomic `private_key.json` + `O_NOFOLLOW`), `trial_ledger.rs` (L1 cross-process `ExclusiveFileLock`), and `research_termination.rs` (L1 `write_bytes_atomic`).
- **15th 7/7 Strict Lint Ratchet, Offline `--lib` CI, Thin L4 Python & Stdlib-Only Oracle**: `#![forbid(unsafe_code)]`, locked as **15th / 21** `[strict_lint_ratchet]` crate (**4th L3 crate**), offline `--lib` + `public_api_contract.rs` green in CI, `5` orchestration clusters vertically absorbed from `alfars-py`, repaired PyO3 & Axum surfaces, and stdlib-only `lab_orchestration_oracle.py` + CI-gated `test_lab_core.py`.
