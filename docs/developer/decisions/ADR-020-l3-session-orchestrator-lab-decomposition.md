# ADR-020: First-Principles L3 Session & Workflow Orchestrator (`alfars-lab`) Decomposition, Double Upstream Domino Deletion, SCC Dissolution, Concurrency/HTTP/FS Hardening, 15th Strict Lint Ratchet & Cross-Workspace Absorption

Status: Accepted (Phase 0A — Architecture Ratified; Fourth Decomposed L3 Crate & L3 Depth-2 Session Orchestrator; Target **15th / 21** 7/7 `[strict_lint_ratchet]` Crate; amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md), [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md), and [ADR-013](ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md))

## Problem

With L0 decomposed into three strict crates ([ADR-007](ADR-007-l0-core-contracts-decomposition.md)), L1 split into two bidirectionally independent planes ([ADR-008](ADR-008-l1-data-plane-decomposition.md) and [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md)), all seven L2 pure-compute engines locked into `[strict_lint_ratchet]` ([ADR-010](ADR-010-l2-pure-compute-expression-plane-decomposition.md) through [ADR-016](ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md)), Depth-0 L3 `alfars-audit` decomposed into a 100% legacy-free governance leaf ([ADR-017](ADR-017-l3-governance-audit-plane-decomposition.md)), Depth-1 L3 `alfars-warehouse` hardened and decomposed ([ADR-018](ADR-018-l3-research-artifact-registry-warehouse-decomposition.md)), and Depth-0 L3 `alfars-mine` promoted and cleared of all legacy coupling ([ADR-019](ADR-019-l3-expression-mining-plane-decomposition.md)), Layer 3 decomposition advances to **`crates/alfars-lab`** — the workspace's largest crate and central L3 Depth-2 research session and workflow orchestrator.

A first-principles baseline audit of `crates/alfars-lab` at commit `a268b93` (**`136,803` total Rust LOC** = **`91` `src/` files / `131,369` LOC** [`91,025` default production + `39,433` `#[cfg(test)]` + `438` `test-support` + `473` uncompiled orphans] + **`9` `tests/` files / `5,434` LOC**, `34` passing CI tests) reveals six severe architectural, concurrency, security, dependency, legacy, and verification defects:

1. **Giant 40/54-module strongly connected component (SCC), 10 monoliths `>3,000` LOC & `~11,555+` LOC dead/orphan/test-only bloat**:
   - Ten monolithic files exceed `3,000` LOC each: `scheduler.rs` (`15,459`), `factor_warehouse.rs` (`7,612`), `pipeline_runner.rs` (`6,617`), `lib.rs` (`5,353`), `t2_weights.rs` (`4,920`), `factor_matrix.rs` (`4,581`), `research_bundle.rs` (`3,508`), `opt_run.rs` (`3,491`), `records.rs` (`3,358`), and `research_opt.rs` (`3,271`).
   - Forty of the `54` active modules collapse into a **single giant SCC** caused by three structural knots: (a) `error.rs:37` holds a direct crate-root back-edge `LabError::ResearchBundle(super::ResearchBundleError)`, (b) `impl AlfarsLab` is scattered across `22` files (`23` inherent `impl` blocks), and (c) a keystone back-edge `scheduler → strat_lgbm_research` exists solely to reach `Workers::resolve`. Sixteen production `#[path]` attributes and `2` `pub use *` globs compound the entanglement.
   - Roughly **`11,555+` LOC** consists of uncompiled orphans, unimplemented test-only scaffolding, broken real-lake fixtures, and dead stubs: `2` uncompiled orphan files (`strat_native_campaign_real.rs`, `strat_opt_history_diagnostic_real.rs`, `473` LOC), `6` test-only unimplemented CR-193 `local_mine_named*.rs` files (`3,540` LOC with only `2` tests), `10` dead / 100%-ignored / broken real-lake test files (`~7,176` LOC referencing nonexistent `NativeReplayPermit` and impossible cross-crate `#[cfg(test)]` fixtures), dead B4/B5 scaffolds (`ops.rs`, `research.rs`, `config.rs`, `3` unwired `DEBT-047` `TaskKind` stations), zero-caller `AlfarsLab` methods, and dead Python `AlfarsLab.run()`.
2. **`19 / 23` workspace legacy allowlists consumed (sole remaining consumer of `6`) + dead `alfars-cli` dependency**:
   - `alfars-lab` consumes **`19` of the workspace's `23`** `[architecture.legacy_quarantine]` allowlists in `tools/policy.toml` — and is the **sole remaining consumer of `6`**: `alfars_persistence::legacy::lab_compat` (`134` LOC), `alfars_book::legacy::optimizer` (`1,500` LOC), `alfars_executor::legacy::{research, portfolio_t4}`, and `alfars_warehouse::legacy::{execution_storage, w2_diag}`.
   - Four legacy-typed session caches live directly inside the core `AlfarsLab` struct (`lib.rs:338–361`: `FactorRegistry`, `TerminationNoticeSnapshot`, `DailyFactorInputs`, and `strat_model_versions`), while `~10` single-line legacy seams leak into otherwise clean declarative core modules (`factor_cache`, `factor_matrix`, `factor_postprocess`, `t2_weights`, `error`, `research_termination`).
   - Additionally, `crates/alfars-cli/Cargo.toml:15` retains an unused dead dependency on `alfars-lab`.
3. **Bloated `33 prod / 5 dev` manifest & L0/L1/L2 duplication**:
   - `crates/alfars-lab/Cargo.toml` carries **`33` production and `5` dev dependencies**: `4` completely unused prod crates (`anyhow`, `csv`, `ndarray`, `parking_lot`), `3` unused dev crates (`approx`, `proptest`, `rand_distr`), `5` redundant/replaceable prod crates (`sha2` duplicating L0a `Sha256Sink`, `ahash` replaceable by `std::collections::HashMap`, `regex` replaceable by a byte scanner, `uuid` replaceable by an atomic counter, and `alfars-finmath` used solely for duplicated cross-sectional math in `ml_bundle.rs` owned by L2 `alfars-expr::kernels::cs`), `1` test-only `parquet` prod dependency, and `2` Linux-only transport dependencies (`zip`, `crc32fast`) pulled unconditionally on all targets.
4. **Nine critical concurrency, HTTP security & raw-FS defects**:
   - **`factor_board.rs` (6 defects)**:
     1. Detached, untracked connection worker threads leak past `FactorBoardServer::stop()` and `Drop`.
     2. Synchronous, timeout-less `503 Service Unavailable` writes execute directly on the accept thread (`accept_loop:380–388`), allowing a stalled client to deadlock the entire listener.
     3. Blocking `accept_loop` wake-connect hang and racy `running` state signaling during shutdown.
     4. Slowloris per-`read()` timeout (up to `16 KiB × 5 s ≈ 22 hours` per permit hold) paired with an $O(N^2)$ full-buffer header scan on every chunk.
     5. Warehouse cache concurrency/lifecycle flaws: TOCTOU reload, blind cache-eviction race lacking `Arc::ptr_eq` identity checks, torn multi-lock snapshots, deleted-asset cache leaks, and silent `Mutex` poison swallowing.
     6. HTTP/1.1 protocol and boundary defects: missing `Host` DNS-rebinding guard, premature-EOF acceptance (`Ok(0) => break`), `MAX_REQUEST_BYTES` overshoot (`+1,024` bytes), `EINTR` misclassification as timeout/close, and IPv6 `[::1]` URL double-bracketing (`http://[[::1]]:port/`).
   - **`t2_weights.rs:337–347` (Defect #7)**: Hand-rolled racy `atomic_write` using deterministic `with_extension("tmp")` + `fs::write` + `fs::rename` with zero `fsync`, zero unique temp naming, and zero parent-directory sync — bypassing L1 `alfars-persistence`.
   - **`ml_bundle.rs:776–849, 983–1085` (Defect #8)**: Five raw non-atomic `fs::write` calls; `private_key.json` (the de-anonymization permutation key!) written with default process umask (`0o644` world-readable instead of `0o600`); and a symlink-swap TOCTOU window (`fs::symlink_metadata` followed by `fs::read` instead of `O_NOFOLLOW`).
   - **`trial_ledger.rs:384–935` & `research_termination.rs:104–118` (Defect #9)**: `TrialLedger` guards read-modify-write persistence with an in-process per-instance `Mutex<()>` only (zero cross-process L1 `ExclusiveFileLock` → concurrent sessions silently drop updates and undercount cumulative family size $m_{\text{cum}}$ for BH/BY-FDR and DSR!), while `research_termination::write_sidecar` uses non-atomic `OpenOptions::create_new` instead of L1 `write_bytes_atomic`.
5. **7/7 `[strict_lint_ratchet]` debt & `--lib` CI blindness**:
   - `alfars-lab` carries `44` production `.expect()`, `28` production `eprintln!`, `20` production `unreachable!`, `123` production bare `#[allow]` attributes without `reason`, `~163` `unreachable_pub` items, `7` production `clippy::unused_self` items, and `8` unused dependencies — keeping it outside `[strict_lint_ratchet]` (`14/21` crates currently locked).
   - `cargo test -p alfars-lab --lib` is omitted from `Makefile` and `.github/workflows/ci.yml` due to `7` compile-blocker categories (`55` stale `alfars_persistence` warehouse imports, `76` stale/deleted `alfars_diag` imports, `11` impossible cross-crate `#[cfg(test)]` imports, missing `NativeReplayPermit`, `factor_warehouse.rs:7541`, `summarize_additive_range`, and `10` broken pre-workspace `include_str!` paths) plus `61` real-lake tests.
6. **Cross-workspace orchestration leakage into L4 `alfars-py`, audited binding defects & missing orchestration oracle**:
   - Five pure-Rust orchestration clusters totaling **`~850+` production LOC** live inside L4 `crates/alfars-py` instead of `alfars-lab`: in-memory session state / sidecar attach / zero-disk truncation clone (`lab.rs`, `lab_direct.rs`), desensitized ML bundle export orchestration (`ns/ml.rs:510–715`), budget-aware factor chunk planning & retry (`ns/factor_ops.rs:189–320`), contract multiplier field resolution (`lab_backtest.rs:59–116`), and multi-pipeline shared-factor deduplication + non-callback parity/truncation audit orchestration (`pipeline.rs`).
   - Audited `crates/alfars-py` surfaces (`AlfarsLab`, `6` `*NS` namespaces, `20` remaining classes, `91` unreasoned `#[allow]` sites, `.pyi` `warmup`/`Literal` drift, unchecked `u32` casts, dead `AlfarsLab.run()`) and `crates/alfars-server/src/main.rs` carry remediable defects; no independent stdlib-only Python oracle verifies epoch-generation stain monotonicity, zero-disk truncation isolation, `TrialLedger` BH/BY-FDR/DSR accounting, ML bundle permutation round-tripping, or chunked factor budget planning; and high-value offline Python suites are excluded from CI.

## Decision

Decompose **L3 Depth-2 `alfars-lab`** — the fourth L3 crate to undergo first-principles decomposition — into a **strictly acyclic Rust 2024 session-orchestrator core** (`29` domain modules across `6` acyclic strata beneath a thin `lib.rs` facade, `#![forbid(unsafe_code)]`, **0/19 legacy allowlists consumed in core**, zero `mod.rs`, zero `#[path]`, zero `pub use *`, zero internal cycles) paired with **seven one-way policy-quarantined legacy subtrees** (`alfars_lab::legacy::{task_graph, factor_warehouse, strat_legacy, opt_portfolio_legacy, execution_legacy, local_mine_legacy, research_bundle_legacy}`, zero `core → legacy` back-edges, zero crate-root legacy re-exports, `legacy_forbid_inherent_impls` locked on all core nominal types, extending `AlfarsLab` strictly via explicit `LegacyLab*Ext` traits over a `pub(crate)` type-erased `LegacySessionSlots` container). Execute **two upstream workspace domino deletions (`-1,634` LOC)** retiring `alfars_persistence::legacy::lab_compat` (`-134` LOC) and `alfars_book::legacy::optimizer` (`-1,500` LOC) 100% workspace-wide; prune `~11,555+` LOC of dead/orphan/broken-test bloat and the dead `alfars-cli → alfars-lab` dependency; slim the manifest from **`33 prod / 5 dev` to `23 prod (21 cross-platform + 2 Linux-only) / 3 dev`** (`-10` prod on Linux / `-12` on non-Linux, `-2` dev); fix **all `9` concurrency, HTTP security, and raw-FS defects**; lock `alfars-lab` as the **15th / 21** 7/7 `[strict_lint_ratchet]` crate (**4th L3 crate**) with offline `--lib` and `tests/public_api_contract.rs` wired into CI; vertically absorb all **`5` pure-Rust orchestration clusters (`~850+` prod LOC)** from L4 `alfars-py` via `Replace-Don't-Append`; and close out with repaired PyO3 & Axum bindings, an independent stdlib-only orchestration oracle (`lab_orchestration_oracle.py`), CI-gated offline Python suites, and synchronized living documentation.

### 1. Plane Identity, L3 Depth-2 Orchestrator Role & Negative Boundaries (D1)

- **L3 Depth-2 Research Session & Workflow Orchestrator**:
  - `alfars-lab` is the workspace's single authoritative owner of **`AlfarsLab` session lifecycle, mechanical point-in-time `cutoff` and monotonic epoch-generation stain enforcement, declarative `DataSpec` / `Pipeline` / `PipelineRunner` execution, `predict_live`, `run_pseudo_prod`, `audit_truncation`, and `audit_parity`, multi-factor matrix / postprocess / correlation / cache orchestration, `TrialLedger` cumulative multi-testing accounting (FDR/DSR), desensitized `ml_bundle` export/import, declarative warehouse batch/HTML-Markdown reporting, the `FactorBoardServer` read-only HTTP viewer, and pure-Rust tearsheet rendering**.
  - Sits strictly at **L3 Depth 2**: depends downward on L0 (`alfars-core`, `alfars-contracts`), L1 (`alfars-data`, `alfars-persistence`), all `7` L2 compute engines (`alfars-expr`, `alfars-strat`, `alfars-risk`, `alfars-book`, `alfars-portfolio`, `alfars-executor`, `alfars-diag`), and lower-depth L3 siblings (`alfars-audit` [Depth 0], `alfars-mine` [Depth 0], `alfars-warehouse` [Depth 1]).
- **Explicitly Forbidden Boundaries**:
  - **Never duplicates L0/L2 pure math kernels**: Cross-sectional transforms in `ml_bundle.rs` delegate strictly to L2 `alfars-expr::kernels::cs`, dropping `alfars-finmath` from `alfars-lab` completely.
  - **Never hand-rolls atomic writes, OS locks, symlink-safe reads, or raw SHA-256**: Delegates all durable atomic writes (`write_bytes_atomic`), `0o600` secret permissions, `O_NOFOLLOW` verification, and cross-process `ExclusiveFileLock` guards to L1 [`alfars-persistence`](../architecture/modules/l1/alfars-persistence.md), and all SHA-256 hashing to L0a `Sha256Sink` (dropping raw `sha2`).
  - **Never embeds L4 surfaces or async/HTTP client runtimes**: Zero `pyo3`, `numpy`, `axum`, `tower-http`, `tokio`, or `reqwest` dependencies.
  - **Never leaks legacy B5/W2/T4/CR imports into core declarative modules**: Core modules (`dataspec`, `pipeline*`, `session`, `ml_bundle`, `factor_*`, `t2_weights`, `trial_ledger`, `factor_board`, etc.) consume **`0 / 19`** legacy allowlists.

### 2. Two Upstream Domino Deletions (`-1,634` LOC), 0/19 Core Legacy Hygiene & Policy-Quarantined `alfars_lab::legacy` (D2)

1. **Upstream Domino Deletion #1 — `alfars_persistence::legacy::lab_compat` (`-134` LOC, 100% Deleted Workspace-Wide)**:
   - `alfars-lab` is the sole workspace consumer of `alfars_persistence::legacy::lab_compat`. Inline the `3` exchange checkpoint key prefixes (`lab.exchange.staging.`, `lab.exchange.production.`) directly over clean core `alfars_persistence::CheckpointStore` and delete the stub `EventLogStore::read`.
   - Removes `crates/alfars-persistence/src/legacy/lab_compat.rs` and deletes `"alfars_persistence::legacy::lab_compat"` from `tools/policy.toml`, leaving `alfars-persistence::legacy` strictly `["alfars-distributed"]`-only (poised for complete retirement in ADR-021; amends [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md)).
2. **Upstream Domino Deletion #2 — `alfars_book::legacy::optimizer` (`-1,500` LOC, 100% Deleted Workspace-Wide)**:
   - `alfars-lab` is the sole workspace consumer of `alfars_book::legacy::optimizer` (used only in `scheduler.rs::run_book` with an 8-input call, plus `crates/alfars/tests/e2e_full_flow.rs`). Migrate `run_book` (`~5` lines) and `crates/alfars/tests/e2e_full_flow.rs` onto clean core `alfars-book` (`kkt`/`qp`/`book`).
   - Deletes `crates/alfars-book/src/legacy/optimizer.rs` (`-1,500` LOC) and removes `"alfars_book::legacy::optimizer"` from `tools/policy.toml` — halving `alfars-book::legacy` (leaving only `neutral_qp`; amends [ADR-013](ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md)).
   - Together, Domino Deletions #1 and #2 reduce workspace `[architecture.legacy_quarantine]` allowlists from `23 → 21` and delete `1,634` LOC of upstream legacy code immediately.
3. **Zero (`0 / 19`) Legacy Allowlists in `alfars-lab` Core**:
   - Eliminate all `~10` single-line legacy seams in core modules (`factor_cache`, `factor_matrix`, `factor_postprocess`, `t2_weights`, `error`, `research_termination`).
   - Decouple the core `AlfarsLab` struct from its `4` legacy-typed session caches (`FactorRegistry`, `TerminationNoticeSnapshot`, `DailyFactorInputs`, `strat_model_versions`) and legacy task-graph state via a `pub(crate)` type-erased **`LegacySessionSlots`** (`HashMap<TypeId, Box<dyn Any + Send + Sync>>` paired with clean `pub(crate)` core accessors), eliminating **100% of `core → legacy` back-edges**.
4. **Policy-Quarantined `crates/alfars-lab/src/legacy/` (`7` Subtrees, `17` Remaining Upstream Allowlists)**:
   - Confine 100% of the remaining `17` upstream legacy allowlists strictly inside seven one-way quarantined subtrees under `crates/alfars-lab/src/legacy/`:
     - `legacy::task_graph` (`scheduler`, `records`, `records_stage_cache`, `research_stage_cache`, `package`, `paper`, `mine_phase`)
     - `legacy::factor_warehouse` (`factor_warehouse`, `factor_warehouse_streamed`, `factor_warehouse_nonevaluable`, `factor_onboarding`, `factor_onboarding_diagnostics`, `factor_research`)
     - `legacy::strat_legacy` (`strat_catalog`, `strat_catalog_source`, `strat_feature_columns`, `strat_label`, `strat_lgbm_*`, `strat_library*`, `strat_linear_research`, `strat_online_research`, `strat_preview`, `strat_run`, `strat_fitted_scores`, `strat_factor_benchmarks`, `strat_research_*`, `strat_replay_allocation`)
     - `legacy::opt_portfolio_legacy` (`opt_run`, `controlled_opt`, `controlled_opt_full_period`, `portfolio_run`)
     - `legacy::execution_legacy` (`account_backtest`)
     - `legacy::local_mine_legacy` (`local_mine`, `local_mine_inputs`)
     - `legacy::research_bundle_legacy` (`research_bundle`, `research_bundle_transport` / `research_bundle_transport_unsupported`)
   - Lock exact allowlists in `tools/policy.toml [architecture.legacy_quarantine]` strictly for `["alfars", "alfars-distributed", "alfars-py", "alfars-server"]` (per-subtree minimal membership), enforce zero crate-root `legacy` re-exports, lock all core nominal types in `tools/policy.toml [architecture.legacy_forbid_inherent_impls]`, and extend `AlfarsLab` from `legacy/` exclusively through explicit **`LegacyLab*Ext`** traits.

### 3. Acyclic Rust 2024 Core DAG (Dissolving the 40-Node SCC) & Dependency Diet (D3)

Dissolve the giant 40/54-module SCC via **three surgical cuts**:

1. **Cut #1 — `error` pure leaf**: Move `ResearchBundleError` into `error.rs` (and decouple `LabError::Portfolio` from `alfars_portfolio::legacy::t4::T4PortfolioError`), severing the `error.rs:37` back-edge into `lib.rs` / `research_bundle.rs` and making `error` a zero-internal-dependency leaf.
2. **Cut #2 — `parallel` pure leaf**: Extract `Workers` / `ResearchPool` (from `strat_research_parallel.rs` / `strat_lgbm_research.rs`) into a zero-internal-dependency `parallel` leaf, severing the keystone `scheduler → strat_lgbm_research` cycle.
3. **Cut #3 — `session` core `AlfarsLab` + `LegacySessionSlots` + `LegacyLab*Ext` traits**: Consolidate core `AlfarsLab` lifecycle and declarative orchestration in `session.rs` with type-erased `LegacySessionSlots` for legacy caches, eliminating all `22`-file scattered inherent `impl AlfarsLab` back-edges; legacy capabilities attach strictly downstream via explicit `LegacyLab*Ext` traits in `legacy/`.

Eliminate all `16` production `#[path]` attributes and both `pub use *` globs, yielding **`29` strictly acyclic core domain modules across `6` strata** beneath a thin `#![forbid(unsafe_code)]` `lib.rs` facade:

- **Stratum 0 — Pure Leaves (`9` modules, `0` internal deps except `→ error`)**: `error`, `parallel`, `config`, `gates`, `ops`, `release`, `research`, `research_termination` (atomic sidecar writer & policy helpers), `reports`.
- **Stratum 1 — Data & Factor Plane (`7` modules)**: `dataspec`, `ephemeral_eval`, `factor_library`, `factor_cache`, `factor_postprocess`, `factor_matrix`, `factor_corr`.
- **Stratum 2 — Modeling & Optimization (`3` modules)**: `ml_bundle` (CS transforms delegated to L2 `alfars-expr::kernels::cs`, `0o600` atomic `private_key.json`, `O_NOFOLLOW` verification), `daily_styles`, `research_opt`.
- **Stratum 3 — Execution & Reporting (`3` modules)**: `t2_weights` (L1 atomic cache publication), `pseudo_prod_intraday`, `tearsheet`.
- **Stratum 4 — Governance & Serving (`3` modules)**: `trial_ledger` (L1 `ExclusiveFileLock`-protected cross-process RMW), `declarative_warehouse` (batch runner, `LabWindowGuard`, HTML/Markdown report rendering over L3 `alfars-warehouse::declarative`), `factor_board` (hardened HTTP/1.1 + tracked worker pool shutdown).
- **Stratum 5 — Top-Level Session & Pipeline Sink (`4` modules)**: `session` (`AlfarsLab` core orchestrator + `LegacySessionSlots` + Stage-2 absorbed session helpers), `pipeline`, `pipeline_runner` (+ Stage-2 multi-pipeline dedup & parity/truncation audits), `live_predict`.
- **Thin Root (`lib.rs`)**: `#![forbid(unsafe_code)]`, **15th / 21** 7/7 `[strict_lint_ratchet]` crate (**4th L3 crate**), explicit core re-exports only (zero `legacy` root re-exports).

#### Target Core & Quarantine Topology (ADR-020)

```mermaid
flowchart TB
    subgraph CORE["L3 Depth-2 · alfars-lab Core (Acyclic 29-Module Rust 2024 DAG · 0/19 Legacy Consumed · #![forbid(unsafe_code)])"]
        s0["Stratum 0 · Pure Leaves (error · parallel · config · gates · ops · release · research · research_termination · reports)"]
        s1["Stratum 1 · Data & Factor Plane (dataspec · ephemeral_eval · factor_library · factor_cache · factor_postprocess · factor_matrix · factor_corr)"]
        s2["Stratum 2 · Modeling & Optimization (ml_bundle via expr::kernels::cs · daily_styles · research_opt)"]
        s3["Stratum 3 · Execution & Reporting (t2_weights via L1 atomic · pseudo_prod_intraday · tearsheet)"]
        s4["Stratum 4 · Governance & Serving (trial_ledger via L1 ExclusiveFileLock · declarative_warehouse · factor_board hardened HTTP/1.1)"]
        s5["Stratum 5 · Session & Pipeline Sink (session AlfarsLab + LegacySessionSlots · pipeline · pipeline_runner · live_predict)"]

        s1 --> s0
        s2 --> s0
        s2 --> s1
        s3 --> s0
        s3 --> s1
        s3 --> s2
        s4 --> s0
        s4 --> s1
        s4 --> s3
        s5 --> s0
        s5 --> s1
        s5 --> s2
        s5 --> s3
        s5 --> s4
    end

    subgraph LEGACY["alfars-lab::legacy (7 One-Way Quarantined Subtrees · Explicit LegacyLab*Ext Traits · Zero Core Back-Edges · Zero Inherent Core Impls)"]
        ltg["legacy::task_graph (scheduler · records · stage_cache · package · paper · mine_phase)"]
        lfw["legacy::factor_warehouse (factor_warehouse* · factor_onboarding* · factor_research)"]
        lst["legacy::strat_legacy (strat_catalog* · strat_lgbm* · strat_linear/online/library/preview/run)"]
        lop["legacy::opt_portfolio_legacy (opt_run · controlled_opt* · portfolio_run)"]
        lex["legacy::execution_legacy (account_backtest)"]
        lmn["legacy::local_mine_legacy (local_mine · local_mine_inputs)"]
        lrb["legacy::research_bundle_legacy (research_bundle · transport [Linux zip/crc32fast])"]
    end

    subgraph UP["Downstream L0–L3 Dependencies (23 Prod [21 Cross-Platform + 2 Linux-Only] / 3 Dev · Zero alfars-finmath/sha2/anyhow/parking_lot)"]
        l3["L3 Lower-Depth Clean Core (alfars-audit · alfars-mine · alfars-warehouse)"]
        l2["L2 Clean Core (expr · strat · risk · book · portfolio · executor · diag)"]
        l1["L1 Clean Core (alfars-data · alfars-persistence atomic/locks/checkpoints)"]
        l0["L0a alfars-core (Sha256Sink · Time/VisibilityCtx) + L0b alfars-contracts"]
        lleg["17 Upstream Legacy Allowlists (Confined Strictly Inside alfars_lab::legacy)"]
    end

    LEGACY --> s5
    LEGACY --> s0
    LEGACY --> lleg
    CORE --> l3
    CORE --> l2
    CORE --> l1
    CORE --> l0
```

- **Target Dependency Diet (`33 prod / 5 dev` → `23 prod [21 cross-platform + 2 Linux-only] / 3 dev`)**:
  - **Drop `9` redundant/unused production dependencies**: `anyhow`, `csv`, `ndarray`, `parking_lot` (all unused in production); `sha2` (→ L0a `Sha256Sink`); `ahash` (→ `std::collections::HashMap`); `regex` (→ byte scanner); `uuid` (→ atomic counter); `alfars-finmath` (→ L2 `alfars-expr::kernels::cs` in `ml_bundle.rs`).
  - **Demote `1` production dependency to dev**: `parquet` (used solely in `#[cfg(test)]` and integration suites).
  - **Scope `2` Linux-only transport dependencies**: Move `zip` and `crc32fast` (used strictly by Linux `research_bundle_transport.rs`) into `[target.'cfg(target_os = "linux")'.dependencies]`, yielding **`21` cross-platform + `2` Linux-only = `23` prod deps** (`-10` prod on Linux, `-12` on non-Linux targets).
  - **Shrink dev dependencies (`5 → 3`, `-2`)**: Drop unused `approx`, `proptest`, and `rand_distr`; retain `alfars-data[test-support]`, `tempfile`, and demoted `parquet`.
  - **Remove dead consumer edge**: Delete unused `alfars-lab` dependency from `crates/alfars-cli/Cargo.toml`.
- **Safety Ratchet & Offline `--lib` CI Coverage**:
  - Resolve all `44` prod `.expect()`, `28` prod `eprintln!`, `20` prod `unreachable!`, `123` prod bare `#[allow]`, `~163` `unreachable_pub`, `7` prod `unused_self`, and `8` unused deps, locking `crates/alfars-lab/src/lib.rs` as the **15th / 21** 7/7 `[strict_lint_ratchet]` crate (**4th L3 crate**).
  - Resolve all `7` `--lib` compile-blocker categories, add external `crates/alfars-lab/tests/public_api_contract.rs`, and wire `cargo test -p alfars-lab --lib` into `Makefile` and `.github/workflows/ci.yml`.

### 4. Cross-Workspace Absorption, Ejection, Reserved & Rejected Boundaries (`Replace-Don't-Append`) (D4)

Every candidate orchestration, compute, or boundary capability is assigned an explicit disposition:

| Disposition | Capability & Source Location | Target / Owning Crate | Architectural Rationale |
|---|---|---|---|
| **Absorb Now (#1 · Stage 2)** | In-memory session state, sidecar table attach & zero-disk truncation clone (`crates/alfars-py/src/{lab.rs, lab_direct.rs}`, `~220` LOC) | `alfars-lab::session` (`AlfarsLab::{attach_sidecar_table, clone_truncated_in_memory}`) | Core session PIT truncation and sidecar attachment belong in the Rust session orchestrator, not duplicated in PyO3 bindings. |
| **Absorb Now (#2 · Stage 2)** | Desensitized ML bundle export orchestration (`crates/alfars-py/src/ns/ml.rs:510–715`, `~205` LOC) | `alfars-lab::session` / `ml_bundle` (`AlfarsLab::export_desensitized_bundle`) | Consolidates feature evaluation, PIT cutoff extraction, and bundle sealing behind a single Rust orchestrator method. |
| **Absorb Now (#3 · Stage 2)** | Budget-aware factor chunk planning & retry loop (`crates/alfars-py/src/ns/factor_ops.rs:189–320`, `~120` LOC) | `alfars-lab::session` (`AlfarsLab::eval_factors_chunked`) | Memory-budgeted factor evaluation and chunk retry is core L3 orchestration needed identically by Rust and Python callers. |
| **Absorb Now (#4 · Stage 2)** | Contract multiplier panel field resolution (`crates/alfars-py/src/lab_backtest.rs:59–116`, `~58` LOC) | `alfars-lab::session` / `reports` (`AlfarsLab::resolve_contract_multipliers_for_request`) | Eliminates binding-layer panel inspection logic by resolving multipliers directly in `alfars-lab`. |
| **Absorb Now (#5 · Stage 2)** | Multi-pipeline shared-factor deduplication & non-callback parity/truncation audit orchestration (`crates/alfars-py/src/pipeline.rs`, `~250+` LOC) | `alfars-lab::pipeline_runner` (`run_pipelines_batch`, `audit_parity_for_lab`, `audit_truncation_for_lab`) | Unifies multi-pipeline factor reuse and PIT causality/parity audit orchestration inside the pure-Rust pipeline runner. |
| **Eject / Delegate (Stage 1a–1b)** | `ml_bundle.rs` CS transforms; hand-rolled atomic writes & locks (`t2_weights.rs`, `ml_bundle.rs`, `trial_ledger.rs`, `research_termination.rs`); raw `sha2` hashing | L2 `alfars-expr::kernels::cs`; L1 `alfars-persistence`; L0a `alfars-core::codec::canonical_json::Sha256Sink` | Restores single authoritative ownership across L0/L1/L2, eliminates `alfars-finmath` and `sha2` from `alfars-lab`, and closes durability/security bugs. |
| **Reserved (Future ADRs)** | Slim `alfars-distributed` authority seam (ADR-021); future retirement of the `17` `alfars_lab::legacy` allowlists once L4 `alfars-py` deprecates legacy W2/T4/CR endpoints; `alfars-server` Axum FactorBoard routes (L4 refactor) | `alfars-distributed` (ADR-021), L4 refactor | Preserves active distributed and Python contracts while cleanly isolating legacy surfaces behind policy quarantine. |
| **Rejected (Belongs Elsewhere)** | Pure `DataSpec` PyO3 DTO wrappers (`alfars-py/src/dataspec.rs`); PyO3 dict/table projections (`alfars-py/src/reports.rs`); write-side ingest (`alfars-cli`); cluster HTTP dispatch (`alfars-distributed`); moving `zip`/`crc32fast` into L1 `alfars-persistence` | Respective owning crates | Preserves thin L4 PyO3/CLI boundaries, L3 distributed isolation, and container-format-agnostic L1 `alfars-persistence` ([ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md)). |

### 5. Non-Negotiable Structural Invariants

1. **Strict Acyclic Core DAG & Complete SCC Dissolution**: `error` and `parallel` are pure leaves; `0` internal cycles across the `29` core modules, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` `core → legacy` back-edges, `0` crate-root legacy re-exports, and `legacy_forbid_inherent_impls` mechanically locked in `tools/policy.toml` for all core nominal types (`AlfarsLab` extended from `legacy/` strictly via `LegacyLab*Ext` traits over `LegacySessionSlots`).
2. **Double Upstream Domino Deletion & 0/19 Core Legacy Hygiene**: `alfars_persistence::legacy::lab_compat` (`-134` LOC) and `alfars_book::legacy::optimizer` (`-1,500` LOC) are 100% deleted workspace-wide (`23 → 21` workspace allowlists); core `alfars-lab` modules consume `0 / 19` legacy allowlists; all remaining `17` upstream legacy allowlists live exclusively inside policy-quarantined `alfars_lab::legacy::*` with minimal `["alfars", "alfars-distributed", "alfars-py", "alfars-server"]` allowlists.
3. **Manifest Diet (`23` Prod / `3` Dev) & Zero Redundant L0/L1/L2 Re-implementations**: `anyhow`, `csv`, `ndarray`, `parking_lot`, `sha2`, `ahash`, `regex`, `uuid`, and `alfars-finmath` dropped; `parquet` demoted to dev; `zip`/`crc32fast` scoped strictly to Linux targets; `approx`/`proptest`/`rand_distr` dropped from dev; dead `alfars-lab` removed from `crates/alfars-cli/Cargo.toml`.
4. **Zero Unremediated Concurrency, HTTP Security & Raw-FS Defects**: All `9` defects are closed — `factor_board.rs` tracked worker pool + non-blocking/timed `503` + clean accept shutdown + total-request Slowloris deadline & incremental header scan + `Arc::ptr_eq` cache eviction / atomic snapshot / poison safety + HTTP/1.1 `Host` guard, premature-EOF rejection, bounded reads, `EINTR` retry, and IPv6 URL formatting; L1 `write_bytes_atomic` across `t2_weights.rs`, `ml_bundle.rs`, and `research_termination.rs`; `0o600` `private_key.json` + `O_NOFOLLOW` verification in `ml_bundle.rs`; and L1 cross-process `ExclusiveFileLock` RMW protection in `trial_ledger.rs`.
5. **15th 7/7 `[strict_lint_ratchet]` Crate, Offline `--lib` CI, Vertical Absorption & Stdlib-Only Oracle**: `#![forbid(unsafe_code)]`, 7/7 strict lints locked in `tools/policy.toml`, offline `--lib` + `tests/public_api_contract.rs` green in `Makefile` & CI, all `5` Stage-2 `alfars-py` orchestration clusters replaced via `Replace-Don't-Append`, repaired `crates/alfars-py` & `crates/alfars-server` surfaces, and stdlib-only `py-alfars/tests/oracles/lab_orchestration_oracle.py` + CI-gated `test_lab_core.py` (plus enrolled offline suites) passing in CI.

## Alternatives Rejected

- **Keeping the `4` legacy-typed caches directly on `AlfarsLab` with a `legacy_internal_seams` exception**: Leaving `FactorRegistry`, `TerminationNoticeSnapshot`, `DailyFactorInputs`, and `strat_model_versions` as typed fields on `AlfarsLab` would permanently preserve `core → legacy` back-edges and force `session.rs` onto multiple legacy allowlists. A `pub(crate)` type-erased `LegacySessionSlots` container decouples `AlfarsLab` completely with zero runtime overhead on hot paths and zero `core → legacy` edges.
- **Splitting `alfars-lab` into multiple Cargo crates (e.g., `alfars-lab-core` + `alfars-lab-legacy`) now**: Multiplying workspace crates before retiring `alfars_lab::legacy` introduces Cargo manifest churn across `alfars`, `alfars-py`, `alfars-distributed`, and `alfars-server` without reducing dependency depth. A strictly acyclic Rust 2024 module DAG paired with `tools/policy.toml` quarantine and `legacy_forbid_inherent_impls` enforces identical compile-time and policy isolation inside one crate while keeping legacy drainage atomic.
- **Deferring Domino Deletions #1 (`lab_compat`) and #2 (`book::legacy::optimizer`) to a later cleanup PR**: Both modules have `alfars-lab` as their sole remaining workspace consumer and require only trivial call-site migrations (`3` checkpoint prefixes and a `5`-line `run_book` update + `e2e_full_flow.rs`). Retiring them in Stage 1a immediately eliminates `1,634` LOC of dead upstream legacy code and prepares `alfars-persistence::legacy` for complete removal in ADR-021.
- **Deferring the `9` concurrency/HTTP/raw-FS fixes until after Stage 2 absorption**: Leaving a world-readable `0o600`-missing de-anonymization key (`private_key.json`), cross-process `TrialLedger` lost updates silently corrupting FDR/DSR counts, accept-thread `503` deadlocks, and Slowloris 22-hour permit holds in production code violates core safety and statistical-governance invariants. Stage 1b closes all `9` defects before any new orchestration code is absorbed.
- **Moving `zip` and `crc32fast` into L1 `alfars-persistence`**: Violates [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md)'s non-negotiable rule that L1 `alfars-persistence` remains container-format-agnostic (zero `zip`/`crc32fast`/`flate2`). Scoping both crates strictly to Linux targets inside `alfars-lab` (`legacy::research_bundle_legacy`) preserves L1 purity while removing them from non-Linux builds.
- **Preserving unimplemented `local_mine_named*.rs` (`3,540` LOC) or broken real-lake test files (`~7,176` LOC) behind `#[cfg(test)]`**: Keeping `~11,555+` LOC of dead/uncompiled/non-compiling code blocks enabling `cargo test -p alfars-lab --lib` in CI and violates the workspace's strict disposition rule (zero active callers → direct delete).

## Staged Vertical Implementation Roadmap (Phase 0A — Planned)

Implementation proceeds vertically across four stages following Phase 0B caller-first specifications (`docs/developer/specifications/l3/alfars-lab/`) and algorithm design notes (`docs/developer/algorithms/l3/alfars-lab/`), keeping `make check` and `make test` green at every stage:

| Stage | Scope | Target Exit Criteria |
|---|---|---|
| **Stage 1a: Dead/Orphan Pruning, Double Domino Deletion, Manifest Diet, SCC Dissolution & Quarantine** | Delete `2` orphan files (`473` LOC), `6` `local_mine_named*.rs` (`3,540` LOC), `10` broken real-lake test files (`~7,176` LOC), dead B4/B5 scaffolds & 0-caller methods, and dead `alfars-cli → alfars-lab` dep; execute Domino Deletions #1 (`alfars_persistence::legacy::lab_compat`, `-134` LOC) & #2 (`alfars_book::legacy::optimizer`, `-1,500` LOC + `crates/alfars/tests/e2e_full_flow.rs`); shrink manifest `33/5 → 23/3` (`21` cross-platform + `2` Linux-only `zip`/`crc32fast`; `ml_bundle.rs` CS delegation drops `alfars-finmath`); apply the `3` SCC cuts (`error`, `parallel`, `session` + `LegacySessionSlots`), remove `16` `#[path]` & `2` `pub use *`, clean `~10` core legacy seams, establish `0/19`-legacy core + `7`-subtree `alfars_lab::legacy` (`LegacyLab*Ext` traits, `legacy_forbid_inherent_impls` locked). | `0` internal cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0/19` legacy allowlists in core, `2` upstream legacy modules 100% deleted (`23 → 21` workspace allowlists), `23 prod / 3 dev` manifest, `make check` & `make test` green. |
| **Stage 1b: 9 Concurrency/HTTP/FS Fixes, `--lib` CI Wiring & 15th Strict Lint Ratchet** | Remediate all `6` `factor_board.rs` concurrency/DoS/HTTP bugs with stress & protocol tests; migrate `t2_weights.rs:337` & `research_termination.rs:104` onto L1 `write_bytes_atomic`; harden `ml_bundle.rs` with atomic writes, `0o600` `private_key.json`, and `O_NOFOLLOW` verification; wrap `trial_ledger.rs` RMW in L1 cross-process `ExclusiveFileLock`; eliminate all `44` prod `.expect()`, `28` `eprintln!`, `20` `unreachable!`, `123` bare `#[allow]`, `~163` `unreachable_pub`, and `7` `unused_self`; resolve all `7` `--lib` compile-blocker categories, add `tests/public_api_contract.rs`, wire `cargo test -p alfars-lab --lib` into `Makefile` & `.github/workflows/ci.yml`, and lock **15th / 21** 7/7 `[strict_lint_ratchet]` crate (**4th L3 crate**). | All `9/9` concurrency/HTTP/raw-FS defects closed with regression tests; `15/21` `[strict_lint_ratchet]`; offline `alfars-lab --lib` + `public_api_contract.rs` passing in `Makefile` & CI. |
| **Stage 2: Vertical Cross-Workspace Absorption (`Replace-Don't-Append`)** | Vertically absorb and replace all `5` pure-Rust orchestration clusters (`~850+` prod LOC) from L4 `crates/alfars-py` in the same commit: (1) `attach_sidecar_table` & `clone_truncated_in_memory` (`lab.rs`, `lab_direct.rs`), (2) `export_desensitized_bundle` (`ns/ml.rs:510–715`), (3) `eval_factors_chunked` (`ns/factor_ops.rs:189–320`), (4) `resolve_contract_multipliers_for_request` (`lab_backtest.rs:59–116`), and (5) `run_pipelines_batch`, `audit_parity_for_lab`, and `audit_truncation_for_lab` (`pipeline.rs`). | `~850+` prod LOC removed from `crates/alfars-py`, `0` parallel stacks, `0` zero-caller `pub` symbols, unchanged `23 prod / 3 dev` manifest, full Rust & Python parity green. |
| **Stage 3 (Closeout): PyO3 & Axum Repairs, Stdlib-Only Oracle, Offline CI Enrollment & Living Docs** | Repair audited `crates/alfars-py` defects (`AlfarsLab` + `6` `*NS` + `20` remaining classes `__repr__`/docstrings, `91` reasoned `#[allow]`, `.pyi` `warmup`/`Literal` fixes, `u32::try_from` bounds, remove dead `AlfarsLab.run()`); harden `crates/alfars-server/src/main.rs`; create stdlib-only `py-alfars/tests/oracles/lab_orchestration_oracle.py` + CI-gated `py-alfars/tests/test_lab_core.py` (+ enroll high-value offline suites into CI); close out living documentation (incl. `docs/README.md`, `docs/developer/README.md`, `docs/user-guide/`). | 3-place Python parity verified, repaired PyO3 & Axum surfaces, stdlib-only oracle hermetic & green in CI, `make check` & `make test` 100% green, all living docs updated to Implemented. |

## Consequences

- **Expected Benefits**:
  - Dissolves the workspace's largest architectural bottleneck — a `136,803`-LOC crate containing a 40/54-module SCC — into a strictly acyclic 29-module Rust 2024 core with `0/19` legacy allowlists consumed in core and one-way policy-quarantined legacy subtrees.
  - Immediately deletes `1,634` LOC of upstream legacy code across two crates (`alfars_persistence::legacy::lab_compat` and `alfars_book::legacy::optimizer`, reducing `alfars-persistence::legacy` strictly to `alfars-distributed` for ADR-021 retirement and halving `alfars-book::legacy`) plus `~11,555+` LOC of dead/orphan/broken-test bloat inside `alfars-lab`.
  - Closes `9` production concurrency, HTTP DoS/DNS-rebinding, secret-permission (`0o600`), symlink-TOCTOU, and cross-process FDR/DSR race defects, while restoring offline `--lib` unit tests to CI and advancing the `[strict_lint_ratchet]` to **`15/21` crates (4/5 L3 crates)**.
  - Reclaims `~850+` production LOC of pure-Rust orchestration logic from L4 `alfars-py`, keeping the Python extension genuinely thin per [ADR-002](ADR-002-thin-python-pyo3-facade.md).
- **Trade-offs & Risks**:
  - **Cross-crate coordination in Stages 1a & 2**: Retiring `lab_compat` and `book::legacy::optimizer`, updating `crates/alfars/tests/e2e_full_flow.rs`, dropping the dead `alfars-cli` dep, migrating callers (`alfars`, `alfars-distributed`, `alfars-py`, `alfars-server`) onto `alfars_lab::legacy::*` / `LegacyLab*Ext`, and absorbing `5` orchestration clusters from `alfars-py` requires tightly sequenced commits; mitigated by Phase 0B caller-first specs and `tools/check_policy.py`.
  - **Type-erased `LegacySessionSlots` discipline**: Using `HashMap<TypeId, Box<dyn Any + Send + Sync>>` decouples `AlfarsLab` from legacy types cleanly, but requires each `legacy/` subtree to use a dedicated private marker/state struct so two legacy modules cannot collide on a `TypeId`.
  - **Temporary retention of `17` upstream allowlists inside `alfars_lab::legacy`**: Keeping the remaining `17` allowlists quarantined in `alfars_lab::legacy` intentionally decouples this architecture milestone from breaking active L4 `alfars-py` W2/T4/CR endpoints, while guaranteeing zero contamination of core declarative pipelines and enabling clean downstream retirement once legacy Python endpoints are deprecated.

### Verified Baseline (`a268b93`) vs. Target Architecture (ADR-020)

| Metric | Pre-ADR-020 Baseline (Verified, `a268b93`) | Target Architecture (ADR-020 Stages 1a–3) |
|---|---|---|
| `crates/alfars-lab` Layout & Footprint | `91` `src/` files (`131,369` LOC = `91,025` prod + `39,433` test + `438` `test-support` + `473` orphans) + `9` `tests/` (`5,434` LOC) = **`136,803` Rust LOC**; `10` monoliths `>3,000` LOC; `~11,555+` LOC dead/orphan/broken-test bloat | **`29` acyclic core domain modules** across `6` strata + **`7` one-way quarantined `legacy/` subtrees** + thin `lib.rs` + `tests/public_api_contract.rs`; `~11,555+` LOC dead/orphan/broken bloat pruned; **`-1,634` LOC** deleted upstream via Domino Deletions #1 & #2; **`~850+` prod LOC** absorbed from `alfars-py` (`Replace-Don't-Append`) |
| Internal Module Graph | **Giant 40/54-module SCC** (`error.rs:37` back-edge, `22`-file scattered `impl AlfarsLab`, `scheduler → strat_lgbm_research` for `Workers::resolve`); `16` prod `#[path]`; `2` `pub use *` globs | **Strict acyclic core DAG (`0` cycles)** via `3` surgical cuts (`error`, `parallel`, `session` + `LegacySessionSlots` + `LegacyLab*Ext`); `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` `core → legacy` edges, `0` inherent core impls in `legacy/` (`legacy_forbid_inherent_impls` locked) |
| Production & Dev Dependencies | **`33` prod deps / `5` dev deps** (`4` unused prod, `5` replaceable prod incl. `alfars-finmath`/`sha2`, `1` test-only `parquet`, `2` unconditional Linux-only `zip`/`crc32fast`; `3` unused dev); dead `alfars-cli → alfars-lab` dep | **`23` prod deps (`21` cross-platform + `2` Linux-only `zip`/`crc32fast`) / `3` dev deps** (`-10` prod on Linux / `-12` non-Linux, `-2` dev); `alfars-finmath`/`sha2`/`anyhow`/`csv`/`ndarray`/`parking_lot`/`ahash`/`regex`/`uuid` dropped; `parquet` demoted to dev; dead `alfars-cli` dep removed |
| Legacy Quarantine Hygiene | Consumes **`19 / 23`** workspace legacy allowlists (sole consumer of `6`); `4` legacy caches inline on `AlfarsLab` + `~10` legacy seams in core modules | **2 upstream domino deletions** (`alfars_persistence::legacy::lab_compat` & `alfars_book::legacy::optimizer` 100% deleted; workspace allowlists `23 → 21`); **`0 / 19` legacy allowlists in core**; `17` remaining allowlists strictly inside `alfars_lab::legacy::*` (`["alfars", "alfars-distributed", "alfars-py", "alfars-server"]`) |
| Concurrency, Security, Lint Ratchet, CI & Oracle | **`9` critical concurrency/HTTP/raw-FS defects** (`6` in `factor_board.rs`, racy `t2_weights.rs:337`, `0o644` `private_key.json` + TOCTOU in `ml_bundle.rs`, no cross-process lock in `trial_ledger.rs` + non-atomic `research_termination.rs`); `44` `.expect()`, `28` `eprintln!`, `20` `unreachable!`, `123` bare `#[allow]`, `~163` `unreachable_pub`, `7` `unused_self`; `--lib` omitted from CI (`7` compile-blocker categories); `0` orchestration oracle | All **`9/9` defects closed** with stress & regression tests; `#![forbid(unsafe_code)]` + **`15th / 21` 7/7 `[strict_lint_ratchet]` crate (4th L3 crate)**; offline `alfars-lab --lib` + `public_api_contract.rs` wired in `Makefile` & CI; repaired `alfars-py` (`91` reasoned `#[allow]`, classes, `.pyi`) & `alfars-server`; stdlib-only `lab_orchestration_oracle.py` + CI-gated `test_lab_core.py` & enrolled offline suites |
