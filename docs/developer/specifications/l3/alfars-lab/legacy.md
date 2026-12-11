# `alfars-lab::legacy` Quarantine, Double Upstream Domino Deletion & Retirement Specification (Temporary · Deletion-Bound)

> **Status: Temporary / Deletion-Bound Quarantine Specification**
> Layer: **L3 Quarantine (`alfars-lab::legacy::{task_graph, factor_warehouse, strat_legacy, opt_portfolio_legacy, execution_legacy, local_mine_legacy, research_bundle_legacy}`)** · Architecture: [alfars-lab.md](../../../architecture/modules/l3/alfars-lab.md) · Governing ADR: [ADR-020](../../../decisions/ADR-020-l3-session-orchestrator-lab-decomposition.md)

This temporary, deletion-bound specification defines:
1. The **two immediate Stage 1a upstream workspace domino deletions (`-1,634` LOC total)** that retire `alfars_persistence::legacy::lab_compat` (`-134` LOC, amending [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md)) and `alfars_book::legacy::optimizer` (`-1,500` LOC, amending [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md)) 100% workspace-wide (`23 → 21` upstream workspace allowlists).
2. The **strictly one-way policy-quarantined `alfars_lab::legacy` boundary** across seven Rust 2024 subtrees (`0` `#[path]`, `0` `mod.rs`, `0` `pub use *`, `0` `core → crate::legacy::*`, `0` crate-root legacy re-exports, `legacy_forbid_inherent_impls` locked on every core nominal type, attaching legacy methods to `AlfarsLab` exclusively through explicit `LegacyLab*Ext` traits over `LegacySessionSlots` and `pub(crate)` core accessors).
3. Exact `tools/policy.toml` `[architecture.legacy_quarantine]` per-subtree allowlists (strictly scoped subsets of `["alfars", "alfars-distributed", "alfars-py", "alfars-server"]`), the complete `[architecture.legacy_forbid_inherent_impls]` core nominal type lock list, required downstream consumer updates (including `crates/alfars/src/lib.rs:77`), the retirement roadmap for the remaining `17` upstream legacy allowlists, and `Future Extensions (Do Not Implement Yet)`.

Companion specification:
- [core-session-pipeline-and-governance.md](core-session-pipeline-and-governance.md) — Core strictly acyclic `alfars-lab` modules across Strata 0–5 (`error`, `parallel`, `gates`, `ops`, `release`, `research_termination`, `reports`, `dataspec`, `ephemeral_eval`, `factor_*`, `ml_bundle`, `daily_styles`, `research_opt`, `t2_weights`, `pseudo_prod_intraday`, `tearsheet`, `trial_ledger`, `declarative_warehouse`, `factor_board`, `session`, `pipeline*`, `live_predict`), Stage 1a manifest diet & dead-code pruning, Stage 1b `9/9` concurrency/HTTP/FS fixes, 15th 7/7 `[strict_lint_ratchet]` & `--lib` CI revival, Stage 2 vertical absorption from `alfars-py`, and Stage 3 surface repairs & oracle.

---

## 1. Stage 1a Double Upstream Domino Deletions (`-1,634` LOC Workspace-Wide)

`alfars-lab` is the **sole remaining workspace consumer** of both `alfars_persistence::legacy::lab_compat` and `alfars_book::legacy::optimizer`. Both are deleted 100% workspace-wide in Stage 1a, shrinking `[architecture.legacy_quarantine]` upstream allowlists from `23 → 21`.

### 1.1 Domino Deletion #1 — `alfars_persistence::legacy::lab_compat` (`-134` LOC, 100% Deleted)

- **Deleted Upstream Surface**:
  - Delete `crates/alfars-persistence/src/legacy/lab_compat.rs` (`134` LOC).
  - Remove `pub mod lab_compat;` from `crates/alfars-persistence/src/legacy.rs`.
  - Delete `"alfars_persistence::legacy::lab_compat" = ["alfars-lab"]` from `tools/policy.toml [architecture.legacy_quarantine]`.
  - **Workspace Consequence**: `alfars-persistence::legacy` retains only `research_transfer` and `worker_protocol` — both strictly `["alfars-distributed"]`-only and poised for complete retirement in ADR-021 (amends [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md)).
- **Exact Migration of All `5` Call Sites in `crates/alfars-lab`**:
  - Define two private constants inside `crates/alfars-lab/src/legacy/task_graph.rs` (migrated from `crates/alfars-lab/src/lib.rs:3145–3319`):
    ```rust
    const EXCHANGE_STAGING_PREFIX: &str = "lab.exchange.staging.";
    const EXCHANGE_PRODUCTION_PREFIX: &str = "lab.exchange.production.";
    ```
  - Migrate all `4` exchange checkpoint calls directly onto clean core `alfars_persistence::{Checkpoint, CheckpointStore}`:
    1. `lib.rs:3163` (`publish_validated_package`): verify `pkg.version.as_str() > "0"` (matching `lab_compat.rs:26`), then `CheckpointStore::new(&persistence).save(&Checkpoint::new(format!("{EXCHANGE_STAGING_PREFIX}{}.{}", pkg.package_id, pkg.version)), &json)`.
    2. `lib.rs:3236` (`deploy_package` idempotency probe): `CheckpointStore::new(&persistence).load(&Checkpoint::new(format!("{EXCHANGE_PRODUCTION_PREFIX}{package_id}.{version}"))).is_ok()`.
    3. `lib.rs:3264` (`deploy_package` staging load): `CheckpointStore::new(&persistence).load(&Checkpoint::new(format!("{EXCHANGE_STAGING_PREFIX}{package_id}.{version}")))`.
    4. `lib.rs:3287` (`deploy_package` production write): `CheckpointStore::new(&persistence).save(&Checkpoint::new(format!("{EXCHANGE_PRODUCTION_PREFIX}{package_id}.{version}")), &payload)`.
  - Migrate the `1` stub `EventLogStore::read` probe at `lib.rs:3376–3382` (`AlfarsLab::watchdog()` in `session.rs`):
    - Baseline `lab_compat::event_log::EventLogStore::read` (`lab_compat.rs:96–103`) merely acquired `store.state` lock and returned `Ok(Vec::new())`.
    - Replace with a clean core `CheckpointStore::new(persistence).list_keys().is_ok()` health check (preserving identical lock-poison fail-closed semantics with zero legacy dependency).

### 1.2 Domino Deletion #2 — `alfars_book::legacy::optimizer` (`-1,500` LOC, 100% Deleted)

- **Deleted Upstream Surface**:
  - Delete `crates/alfars-book/src/legacy/optimizer.rs` (`1,500` LOC).
  - Remove `pub mod optimizer;` from `crates/alfars-book/src/legacy.rs`.
  - Delete `"alfars_book::legacy::optimizer" = ["alfars-lab"]` from `tools/policy.toml [architecture.legacy_quarantine]`.
  - **Workspace Consequence**: Halves `alfars-book::legacy` (leaving only `neutral_qp`; amends [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md)).
- **Exact Migration of All Call Sites**:
  1. **`legacy/task_graph/scheduler.rs::run_book` (migrated from `crates/alfars-lab/src/scheduler.rs:1070–1168`, `8`-input `TaskKind::BookRun` station)**:
     - Replace `alfars_book::legacy::optimizer::{ObjectiveFunction, RelaxLadder, SolverDecl, OptimizerConstraints, Optimizer}` deserialization/execution with clean core `alfars_book`:
       - Parse `signals` (`rows`, `instruments`, `values`) via `SignalValues`, apply `SignalMapping` (`alfars_contracts::alpha::signal::SignalMapping`) to obtain per-date score vectors `alpha`.
       - Parse constraint JSON fields (`long_only`, `market_neutral`, `full_investment`, `min_position`, `max_position`, `leverage_limit`, `turnover_limit`) into clean core `alfars_book::kkt::KktSolveParams` / `alfars_book::qp::{ResearchQpProblem, ResearchQpMode, ResearchQpCovariance, ClarabelSolverDeclaration, solve_research_qp}` (or `alfars_book::kkt::solve_kkt_section` for simplex/box long-only mean-variance when covariance is diagonal/scalar, and `solve_research_qp` for general PSD `CovarianceMatrix` from `inputs[5]`).
       - Construct clean core `alfars_book::Book` metadata (`rebalance_dates`, `assets`, `BookSource::Solver`, deterministic `fingerprint()`) and emit the exact same `"book:{artifact}"` JSON contract (`format_version`, `fingerprint`, `rebalance_dates`, `assets`, `source`, `weights_artifact`, `weights`).
  2. **`crates/alfars-lab/src/scheduler.rs:8282` (legacy unit tests for `BookRun`)**:
     - Migrate test payloads from `alfars_book::legacy::optimizer::*` JSON structs onto the clean core `run_book` JSON schema verified by `run_book`.
  3. **`crates/alfars/tests/e2e_full_flow.rs:188–220` (plus pre-existing stale `TaskKind::FactorRegister`/`Report::Register` references at lines `152,157`)**:
     - Update the `BookRun` JSON input strings (`lines 189–196`) to match the migrated core `run_book` contract, update `TaskGraph` / `Report` imports to `alfars::lab::legacy::task_graph::*`, and repair lines `152,157` (`TaskKind::FactorReserve` / `Report::Reservation`) so `cargo test -p alfars --test e2e_full_flow --no-run` compiles cleanly.

---

## 2. Structural Isolation Invariants for `alfars_lab::legacy`

1. **Strictly One-Way Dependency (`legacy/* → core`, Zero `core → crate::legacy::*`)**:
   - All seven quarantined subtrees under `crates/alfars-lab/src/legacy/` may depend on core Strata 0–5 (`crate::{error, parallel, gates, ops, release, research_termination, reports, dataspec, ephemeral_eval, factor_library, factor_cache, factor_postprocess, factor_matrix, factor_corr, ml_bundle, daily_styles, research_opt, t2_weights, tearsheet, trial_ledger, declarative_warehouse, factor_board, session, pipeline, pipeline_runner, live_predict}`) and on the `17` remaining upstream workspace legacy allowlists.
   - **Zero** core modules (`crates/alfars-lab/src/*.rs` outside `legacy.rs` and `legacy/`) may import `crate::legacy::*` or `super::legacy::*` (`0` entries for `alfars-lab` in `tools/policy.toml [architecture.legacy_internal_seams]`).
2. **Zero Crate-Root Legacy Re-Exports, Zero `#[path]`, Zero `mod.rs`, Zero `pub use *`**:
   - `crates/alfars-lab/src/lib.rs` declares ONLY `pub mod legacy;` — it MUST NEVER `pub use crate::legacy::*` or re-export any symbol from `legacy::*` (mechanically enforced by `tools/check_policy.py:200–215`).
   - All `16` baseline production `#[path]` attributes and both `pub use *` globs (`factor_warehouse.rs:101,105` and deleted `local_mine_named.rs:8`) are eliminated by organizing child files as standard Rust 2024 module trees (`legacy/<subtree>.rs` + `legacy/<subtree>/<child>.rs`) with explicit named re-exports only.
3. **Zero Inherent `impl <CoreType>` Blocks Inside `legacy/` (`legacy_forbid_inherent_impls`)**:
   - `crates/alfars-lab/src/legacy/` MUST NEVER contain `impl AlfarsLab { ... }` or inherent `impl` blocks for any core nominal type.
   - All legacy capabilities attach to `AlfarsLab` strictly via explicit **`LegacyLab*Ext`** extension traits over `AlfarsLab`'s `pub(crate) LegacySessionSlots` and `pub(crate)` core accessors ([core-session-pipeline-and-governance.md §6.1](core-session-pipeline-and-governance.md#61-session-cratesalfars-labsrcsessionrs--core-alfarslab--legacysessionslots)).
   - Mechanically enforced by `tools/policy.toml [architecture.legacy_forbid_inherent_impls]` (§4.2).
4. **Zero-Debt Safety & L0a/L1 Convergence Inside `legacy/`**:
   - All `legacy/*` files compile under crate-wide `#![forbid(unsafe_code)]` and Stage 1b's 7/7 `[strict_lint_ratchet]`.
   - All `sha2::Sha256` calls across `legacy/*` (`records.rs`, `scheduler.rs`, `research_bundle.rs`, `factor_research.rs`, `strat_label.rs`) converge onto L0a `alfars_core::codec::canonical_json::Sha256Sink`; `uuid` in `controlled_opt_full_period.rs:286,323` converges onto an `AtomicU64` + PID counter; `zip`/`crc32fast` remain strictly gated behind `#[cfg(target_os = "linux")]` inside `legacy/research_bundle_legacy`.

---

## 3. Seven Quarantined Subtrees, `LegacyLab*Ext` Traits & Private `LegacySessionSlots` Markers

`crates/alfars-lab/src/legacy.rs` exposes strictly the seven quarantined submodules:

```rust
pub mod execution_legacy;
pub mod factor_warehouse;
pub mod local_mine_legacy;
pub mod opt_portfolio_legacy;
pub mod research_bundle_legacy;
pub mod strat_legacy;
pub mod task_graph;
```

### 3.1 Exact Subtree Layout, `LegacyLab*Ext` Traits & Caller Citations

| Subtree (`alfars_lab::legacy::*`) | Rust 2024 Files Absorbed (Zero `#[path]`, Zero `mod.rs`) | Private `LegacySessionSlots` Marker Struct(s) | Explicit Extension Trait(s) on `AlfarsLab` | Concrete External Production Callers |
|---|---|---|---|---|
| **`legacy::task_graph`** | `task_graph.rs` + `task_graph/{scheduler, records, records_stage_cache, research_stage_cache, package, paper, mine_phase, tushare_hooks}.rs` *(migrating `scheduler.rs::run_book` onto core `alfars-book`, inlining `EXCHANGE_*_PREFIX` retiring `lab_compat`, deleting `TaskKind::{RiskRun, Publish, Backup}` and `CascadeControl`, keeping `ResearchBatch`/`CancelPolicy`/`PreemptionPolicy`/`Report`/`DiagReport`)* | `struct LegacyTaskGraphState` (`graphs: HashMap<TaskId, StoredGraph>`, `next_graph: u64`, `last_node_error: Option<String>`, `registry: FactorRegistry`, `tags: FactorTagStore`, `next_plan: u64`, `next_session: u64`, `participation_cache: Option<CachedParticipationMask>`) | **`pub trait LegacyLabTaskGraphExt`**: `submit`, `enqueue_idempotent`, `execute_enqueued`, `cancel`, `rerun`, `result`, `results`, `preflight`, `refresh`, `paper_session`, `publish`, `approve`, `deploy_package`, `import_package`, `set_capital`, `load_universes`, `universe_define`, `universe_members`, `resolve_outside_participation`.<br>**`pub trait LegacyLabDataExt`**: `bind_tushare_data_env(&mut self, env: AssembledDataEnv)` (binds `data_env` AND installs `TushareLegacyHooks` implementation into `LegacySessionSlots` for Shenwan PIT industry, Barra daily styles, and Tushare tradable states!). | `crates/alfars/tests/{e2e_full_flow.rs, e2e_paper_dual_control.rs}`, `crates/alfars-distributed/src/{research.rs, golden4_tests.rs}`, `crates/alfars-py/src/{lab.rs, tasks.rs, cluster_warehouse.rs, conversions.rs, paper.rs, bundle.rs}`, `crates/alfars-server/src/main.rs` |
| **`legacy::factor_warehouse`** | `factor_warehouse.rs` + `factor_warehouse/{streamed, nonevaluable, onboarding, onboarding_diagnostics, research}.rs` *(eliminating `#[path]` and both `pub use *` globs; absorbing `definition_candidate`, `candidate_warmup`, and `factor_library_candidate` from core `factor_library.rs`)* | `struct LegacyWarehouseState` (`factor_warehouse: Option<FactorWarehouseStore>`, `factor_research_profile: Option<FactorResearchProfile>`, `onboarding_inputs: Option<(String, Arc<DailyFactorInputs>)>`) | **`pub trait LegacyLabWarehouseExt`**: `bind_factor_warehouse`, `bind_factor_warehouse_store`, `factor_warehouse_store`, `has_legacy_factor_warehouse`, `factor_library_candidate`, `submit_factor_batch*`, `onboard_*`, plus `load_factor_warehouse_config`, `FactorResearchProfile`, `FactorCandidateSpec`, `FactorBatch*`, `FactorWarehouseRecord`, `FactorWarehousePage`, `FactorHistory`, `FactorLifecycleUpdate`. | `crates/alfars-distributed/src/{research.rs, coordinator.rs, golden4_tests.rs}`, `crates/alfars-py/src/{factor_warehouse.rs, cluster_warehouse.rs, declarative_warehouse.rs:108,1088}` |
| **`legacy::strat_legacy`** | `strat_legacy.rs` + `strat_legacy/{catalog, catalog_source, feature_columns, label, lgbm_research, lgbm_backtest, library, library_research, linear_research, online_research, preview, run, fitted_scores, factor_benchmarks, replay_allocation, research_allocation, research_spill, parallel_features}.rs` *(eliminating `10` `#[path]` attrs; leaving pure `Workers`/`ResearchPool` in Stratum-0 `parallel.rs` and pure declarative pipeline model execution in Stratum-5 `pipeline_runner.rs`)* | `struct LegacyStratState` (`strat_model_versions: Mutex<HashMap<ModelId, Vec<ModelVersion>>>`, `research_termination: Option<Option<Arc<TerminationNoticeSnapshot>>>`) | **`pub trait LegacyLabStratExt`**: `committed_strat`, `prepare_strat`, `run_strat_committed`, `research_lgbm*`, `research_linear*`, `research_online*`, `preview_factors*`, `strat_catalog_*`, `strat_library_*`, `research_termination_source` (delegating sidecar write to core `research_termination::write_sidecar_atomic`). | `crates/alfars/src/lib.rs:53`, `crates/alfars-py/src/{strat.rs, ns/strat.rs}` |
| **`legacy::opt_portfolio_legacy`** | `opt_portfolio_legacy.rs` + `opt_portfolio_legacy/{opt_run, controlled_opt, controlled_opt_full_period, portfolio_run}.rs` *(eliminating `2` `#[path]` attrs; owns `From<alfars_portfolio::legacy::t4::T4PortfolioError> for LabError`; replaces `uuid` in `controlled_opt_full_period.rs:286,323` with `AtomicU64` + PID)* | Uses `LegacyTaskGraphState` + `LegacyStratState` via `LegacySessionSlots` | **`pub trait LegacyLabOptExt`**: `committed_opt`, `prepare_opt`, `run_opt*`, `run_controlled_opt*`, `prepare_portfolio`, `run_portfolio*`, plus `OptPreparation`, `OptRunRecord`. | `crates/alfars/src/lib.rs:42,55`, `crates/alfars-py/src/{opt.rs, portfolio.rs, ns/opt.rs}` |
| **`legacy::execution_legacy`** | `execution_legacy.rs` (moved from `account_backtest.rs`) | Uses `LegacyTaskGraphState` via `LegacySessionSlots` | **`pub trait LegacyLabExecutionExt`**: `prepare_account_backtest`, `run_account_backtest*`, `committed_account_backtest`, plus `PreparedAccountBacktest`. | `crates/alfars-py/src/{backtest_records.rs, lab.rs}` |
| **`legacy::local_mine_legacy`** | `local_mine_legacy.rs` + `local_mine_legacy/inputs.rs` *(after deleting all `6` CR-193 `local_mine_named*.rs` files and `2` ignored live/recovery test files)* | Uses `LegacyWarehouseState` via `LegacySessionSlots` | **`pub trait LegacyLabMineExt`**: `local_mine_*` workflow lifecycle methods, plus `DirectedMineCandidate`, `MineProviderSelection`, `MineWorkflow*`, `directed_definition`, `expand_directed_definitions`, `insert_directed_definition`. | `crates/alfars-distributed/src/research.rs:33,4162`, `crates/alfars-py/src/{mine.rs, ns/mine.rs}` |
| **`legacy::research_bundle_legacy`** | `research_bundle_legacy.rs` + `#[cfg(target_os = "linux")] mod transport;` (`research_bundle_legacy/transport.rs`, using Linux-only `zip`/`crc32fast`) + `#[cfg(not(target_os = "linux"))] mod transport;` (`research_bundle_legacy/transport_unsupported.rs`, zero `#[cfg_attr(..., path = ...)]` via standard conditional submodule files or cfg-gated inner module!) + `#[cfg(test)] mod tests;` (`research_bundle_legacy/tests.rs`) | Stateless over `AlfarsLab::research_local_persistence()` | **`pub trait LegacyLabBundleExt`**: `export_research_bundle`, `import_research_bundle`, `research_bundle_manifest`, `reopen_research_bundle_root`, plus `RESEARCH_BUNDLE_*`, `ResearchBundleManifest`, `ResearchBundleRoot`, `ResearchBundleRootRecord`, `ResearchBundleImportReceipt`, `ResearchBundleLimits`, `ResearchBundle*` DTOs (`ResearchBundleError` re-exported from core `crate::error::ResearchBundleError`). | `crates/alfars/src/lib.rs:24–33,56–75`, `crates/alfars-py/src/{bundle.rs, ns/bundle.rs}` |

> **Zero `#[path]` Note for `research_bundle_legacy/transport`**: To preserve **zero `#[path]` attributes** everywhere in `crates/alfars-lab`, declare:
> ```rust
> #[cfg(target_os = "linux")]
> mod transport;
> #[cfg(not(target_os = "linux"))]
> mod transport_unsupported;
> #[cfg(not(target_os = "linux"))]
> use transport_unsupported as transport;
> ```
> inside `crates/alfars-lab/src/legacy/research_bundle_legacy.rs` (eliminating the baseline `#[cfg_attr(not(target_os = "linux"), path = "research_bundle_transport_unsupported.rs")]` at `lib.rs:49–53` completely!).

### 3.2 Mandatory Update to `crates/alfars/src/lib.rs` (Stage 1a)

When `research_bundle.rs` moves into `crates/alfars-lab/src/legacy/research_bundle_legacy.rs` and crate-root legacy re-exports are removed from `crates/alfars-lab/src/lib.rs`, Stage 1a MUST update `crates/alfars/src/lib.rs`:

1. **`crates/alfars/src/lib.rs:77` (`include_str!` path)**:
   - Update:
     ```rust
     let rust = include_str!("../../../crates/alfars-lab/src/legacy/research_bundle_legacy.rs");
     ```
     *(was `include_str!("../../../crates/alfars-lab/src/research_bundle.rs")` — would otherwise fail to compile immediately upon file relocation!)*.
2. **`crates/alfars/src/lib.rs:24–33` (facade re-exports)**:
   - Re-export `ResearchBundleError` from core `lab::ResearchBundleError`, and re-export `RESEARCH_BUNDLE_*`, `ResearchBundleArchitecture`, `ResearchBundleCodeHash*`, `ResearchBundleComposition`, `ResearchBundleEdge*`, `ResearchBundleEndianness`, `ResearchBundleExecutionTarget`, `ResearchBundleImportReceipt`, `ResearchBundleLimits`, `ResearchBundleManifest`, `ResearchBundleOperatingSystem`, `ResearchBundleOwner*`, `ResearchBundleProducer`, `ResearchBundleRoot*` explicitly from `lab::legacy::research_bundle_legacy::{...}` (permitted because `"alfars"` is allowlisted for `alfars_lab::legacy::research_bundle_legacy`).
3. **`crates/alfars/src/lib.rs:42–75` (`b23_public_surface_tests`)**:
   - Import `OptRunRecord` and `LegacyLabOptExt` from `crate::lab::legacy::opt_portfolio_legacy`, `LegacyLabStratExt` from `crate::lab::legacy::strat_legacy`, and `LegacyLabBundleExt` from `crate::lab::legacy::research_bundle_legacy`, verifying the exact trait-method function signatures on `AlfarsLab`.

### 3.3 `test-support` Fixture (`real_opt_fixture`)

- `crates/alfars-distributed/src/research.rs:8009` consumes `alfars_lab::real_opt_fixture::real_opt_fixture()` strictly under `#[cfg(all(target_os = "linux", any(test, feature = "test-support")))]`.
- Eliminate `#[path = "real_opt_fixture_tests.rs"]` (`lib.rs:41`) by renaming the file directly to `crates/alfars-lab/src/real_opt_fixture.rs` gated behind `#[cfg(all(target_os = "linux", any(test, feature = "test-support")))]` (replacing its `uuid::Uuid::new_v4()` at line `17` with an `AtomicU64` + PID counter), keeping `0` `#[path]` attributes across the entire crate.

---

## 4. `tools/policy.toml` Mechanical Guardrails (Stage 1a)

### 4.1 `[architecture.legacy_quarantine]` Updates

1. **Delete `2` Retired Upstream Rules** (Domino Deletions #1 & #2):
   - Remove `"alfars_persistence::legacy::lab_compat" = ["alfars-lab"]`
   - Remove `"alfars_book::legacy::optimizer" = ["alfars-lab"]`
2. **Add `7` Minimal Per-Subtree Allowlists for `alfars_lab::legacy`** *(strictly scoped subsets of `["alfars", "alfars-distributed", "alfars-py", "alfars-server"]` — zero unused crate memberships)*:

```toml
"alfars_lab::legacy::task_graph" = [
    "alfars",
    "alfars-distributed",
    "alfars-py",
    "alfars-server",
]
"alfars_lab::legacy::factor_warehouse" = [
    "alfars-distributed",
    "alfars-py",
]
"alfars_lab::legacy::strat_legacy" = [
    "alfars",
    "alfars-py",
]
"alfars_lab::legacy::opt_portfolio_legacy" = [
    "alfars",
    "alfars-py",
]
"alfars_lab::legacy::execution_legacy" = [
    "alfars-py",
]
"alfars_lab::legacy::local_mine_legacy" = [
    "alfars-distributed",
    "alfars-py",
]
"alfars_lab::legacy::research_bundle_legacy" = [
    "alfars",
    "alfars-py",
]
```

### 4.2 `[architecture.legacy_forbid_inherent_impls]` Core Nominal Type Lock List

Every core `pub struct` and `pub enum` in `crates/alfars-lab` (including Stage-2 absorbed core DTOs) is mechanically locked against inherent `impl` blocks inside `crates/alfars-lab/src/legacy/`:

```toml
"crates/alfars-lab/src/legacy" = [
    "AlfarsLab",
    "AlignedMatrixCompareResult",
    "BacktestComparisonOptions",
    "BacktestComparisonRow",
    "BacktestComparisonTable",
    "BacktestCurve",
    "BacktestCurveMetricsInput",
    "BacktestSliceOutput",
    "BlendSpec",
    "BlendWeights",
    "BundleTransform",
    "CachedMarket",
    "CachedPostprocessContext",
    "CausalOosSummary",
    "CheckStatus",
    "ChunkedFactorEvalOptions",
    "ChunkedFactorEvalOutcome",
    "ClosedLoopBacktestResult",
    "ContractMultiplierSpec",
    "DeclarativeBatchOptions",
    "DefinitionReadiness",
    "DeploymentRecord",
    "DesensitizedExportRequest",
    "DesensitizedExportResult",
    "DesensitizedImportResult",
    "DetailedMatrixCompare",
    "DetailedUniverseCompare",
    "DirectLabBuildResult",
    "DirectLabOptions",
    "DynamicUniverseDef",
    "EphemeralEvalResult",
    "EphemeralUniverseSpec",
    "ErrorDisposition",
    "ExecutionSpec",
    "ExplicitExecution",
    "ExplicitMode",
    "ExplicitRebalance",
    "ExplicitSizing",
    "ExplicitTier",
    "ExplicitWeightsReport",
    "ExplicitWeightsRequest",
    "ExternalFactorPanel",
    "FactorBoardConfig",
    "FactorBoardServer",
    "FactorCorrMatrixReport",
    "FactorCorrMethod",
    "FactorCorrRequest",
    "FactorDataRefs",
    "FactorLedgerEntryWithFdr",
    "FactorLedgerSummary",
    "FactorMatrixCandidate",
    "FactorMatrixFailure",
    "FactorMatrixOutcome",
    "FactorMatrixPanelMeta",
    "FactorMatrixRequest",
    "FactorMatrixResource",
    "FactorMatrixTimings",
    "FactorMatrixValue",
    "FactorMatrixValueMeta",
    "FactorPanelLineage",
    "FactorTrialRecord",
    "FactorValueProvenance",
    "FactorValueRecord",
    "FunnelRow",
    "GateCtx",
    "GateKind",
    "GateReport",
    "GateRequest",
    "GateVerdict",
    "HoistedLiveContext",
    "HoistedLiveStepOutput",
    "IcDecayHorizonSummary",
    "InMemoryLabState",
    "IncidentProtocol",
    "IndustrySpec",
    "LabDataEnv",
    "LabDesensitizedBundleRequest",
    "LabError",
    "LabPortfolioErrorKind",
    "LaggedPlaneInput",
    "LgbmSpec",
    "LibraryCatalog",
    "LibraryCounts",
    "LibraryDefinition",
    "LibraryDirection",
    "LibraryField",
    "LibraryReference",
    "LibrarySource",
    "LibraryWarmup",
    "LinearSpec",
    "LiveOptExtras",
    "LiveOptOutcome",
    "LivePredictionResult",
    "MarketPanelRequest",
    "MarketPanelResult",
    "MaterializedDataSpec",
    "MissingIndustryPolicy",
    "ModelSpec",
    "OnlineExpertPipelineSpec",
    "OptDiagnostics",
    "OptSummary",
    "PanelWire",
    "ParityAuditOptions",
    "ParityAuditOutcome",
    "PipelineBatchEntry",
    "PipelineBatchOptions",
    "PipelineBatchOutcome",
    "PipelineBookConfig",
    "PipelineLiveOptions",
    "PipelineModelOutput",
    "PipelineRunOptions",
    "PipelineRunOutcome",
    "PipelineRunner",
    "PipelineSignalOutput",
    "PipelineSpec",
    "PmComparisonRowMetrics",
    "PostprocessConfig",
    "PostprocessCovariate",
    "PostprocessMask",
    "PreflightCheck",
    "PreflightReport",
    "PseudoProdCacheContext",
    "PseudoProdCacheKey",
    "PseudoProdOutcome",
    "PseudoProdParityDayRow",
    "PseudoProdParityReport",
    "PseudoProdRequest",
    "PseudoProdSummaryData",
    "PseudoProdTargetCacheEntry",
    "QuantileBacktestReport",
    "QuantileBacktestRequest",
    "QuantileBudgetTelemetry",
    "QuantileFactorInput",
    "QuantileGroupSummary",
    "QuantileScoreboardRow",
    "QuantileScoreboardTable",
    "QuantileTimings",
    "RawFactorMatrixManyOutput",
    "RawFactorMatrixOutput",
    "RawMatrix",
    "RegressWeightSpec",
    "ReleasePlan",
    "ReleaseStep",
    "ReleaseStepKind",
    "ResearchBundleError",
    "ResearchCovModel",
    "ResearchOptExtras",
    "ResearchOptResult",
    "ResearchOptSolver",
    "ResearchOptSpec",
    "ResearchSignalInput",
    "RiskBudgetsSpec",
    "RollbackPlan",
    "RoutingTableInput",
    "SessionCachedMarket",
    "SessionCachedPostprocess",
    "SessionSourceDigestCache",
    "SidecarJoinInput",
    "SizeSpec",
    "StandardizeSpec",
    "StepStatus",
    "StrategyLedgerEntryWithDsr",
    "StrategyLedgerSummary",
    "StrategyTrialRecord",
    "TearsheetData",
    "TearsheetOptions",
    "TelemetryEvent",
    "TelemetryKind",
    "TestUnsealRecord",
    "TestUnsealSummary",
    "TrialLedger",
    "TrialLedgerConfig",
    "TrialLedgerMode",
    "TrialScopeKey",
    "TrialSplitRole",
    "TruncationAuditOutcome",
    "TruncationAuditReport",
    "TruncationAuditRow",
    "TruncationTableAuditOptions",
    "TruncationViolation",
    "UniverseSpecDto",
    "UniverseStatsOutput",
    "UnknownInitialPolicy",
    "WatchdogReport",
    "WinsorizeSpec",
]
```

*(Note: Stage-2 DTOs — `ChunkedFactorEvalOptions`, `ChunkedFactorEvalOutcome`, `InMemoryLabState`, `LabDesensitizedBundleRequest`, `ParityAuditOptions`, `ParityAuditOutcome`, `PipelineBatchEntry`, `PipelineBatchOptions`, `PipelineBatchOutcome` — are added to this lock list when created in Stage 2; Stage 1a locks all Stage-1 core nominal types immediately.)*

---

## 4.3 Retirement Roadmap for Remaining `17` Upstream Legacy Allowlists

After Stage 1a retires `alfars_persistence::legacy::lab_compat` and `alfars_book::legacy::optimizer`, the `17` remaining upstream legacy allowlists consumed by `alfars-lab` fall into four clean retirement waves:

| Wave / Downstream Milestone | Upstream Allowlists Retired from `alfars-lab` | Sole-Consumer Workspace Deletions Unlocked | Retirement Trigger |
|---|---|---|---|
| **Wave A (L4 `alfars-py` Legacy W2/T4/B5 Deprecation)** | `alfars_warehouse::legacy::{execution_storage, w2_diag}`, `alfars_executor::legacy::{research, portfolio_t4}`, `alfars_diag::legacy::{factor_evidence, screen}`, `alfars_expr::legacy::{factor_warehouse, registry, qcut}`, `alfars_strat::legacy::factor_warehouse` (`10` allowlists) | **100% workspace deletion** of `alfars-warehouse::legacy` (`2` sole-consumer allowlists), `alfars_executor::legacy::{research, portfolio_t4}` (`2` sole-consumer allowlists), `alfars-diag::legacy`, `alfars-expr::legacy`, and `alfars-strat::legacy`! | L4 `alfars-py` deprecates legacy `TaskGraph` / W2 `FactorWarehouseStore` / `FactorOnboarding` / `StratRun` endpoints in favor of declarative `DataSpec` + `Pipeline` + `DeclarativeFactorWarehouse`. |
| **Wave B (L4 `alfars-py` T4 Portfolio / Neutral QP / Account Matrix Deprecation)** | `alfars_book::legacy::neutral_qp`, `alfars_portfolio::legacy::t4`, `alfars_executor::legacy::{matching, account_matrix}` (`4` allowlists) | **100% workspace deletion** of `alfars-book::legacy` and `alfars-portfolio::legacy`! | L4 `alfars-py` deprecates legacy `PortfolioRun` / `AccountBacktest` / `NeutralQp` endpoints in favor of core `alfars-book`, `alfars-portfolio`, and `alfars-executor::nav_account`. |
| **Wave C (ADR-021 `alfars-distributed` & Tushare Core Convergence)** | `alfars_data::legacy::{execution, research}` (`2` allowlists) | Enables retirement of `alfars-data::legacy` once `alfars-cli` and `alfars-distributed` migrate onto core `DataSpec` / `MarketFeed`. | Tushare Shenwan / Barra daily styles / listing-dates migrate to core declarative sidecars, removing `TushareLegacyHooks`. |
| **Wave D (Legacy `serial_matrix` W2/Controlled-Session Retirement)** | `alfars_executor::legacy::serial_matrix` (`1` allowlist — consumed strictly inside `alfars_lab::legacy::*`; **0 uses in core `t2_weights.rs`** per [core-session-pipeline-and-governance.md §4.1](core-session-pipeline-and-governance.md#41-t2_weights-cratesalfars-labsrct2_weightsrs--closing-defect-7--cleaning-its-2-data-layer-legacy-leaks)) | Eliminates `alfars_executor::legacy::serial_matrix` once legacy W2 `FactorBacktestRun` / `ControlledSession` and `alfars-diag::legacy` retire. | L4 `alfars-py` deprecates legacy W2 `FactorBacktestRun` / `MatrixScreenRun` endpoints. |

---

## 5. Future Extensions (Do Not Implement Yet)

The following items are explicitly **out of scope** for ADR-020 Stages 1a–3 and MUST NOT be implemented as speculative zero-caller code:

1. **`alfars-distributed` Slim Authority Trait Seam (ADR-021)**:
   - Decouple `alfars-distributed/src/research.rs` from `alfars_lab::legacy::{task_graph, factor_warehouse, local_mine_legacy}` and retire the final `alfars-persistence::legacy::{research_transfer, worker_protocol}` allowlists behind a slim coordinator authority trait.
2. **`alfars-server` Axum FactorBoard Routes (L4 Server Refactor)**:
   - Mount the read-only `FactorBoardServer` JSON/HTML endpoints inside `alfars-server`'s Axum router (reusing `DeclarativeFactorWarehouse::open_readonly` and shared read-only route handlers without duplicating `factor_board.rs`'s HTTP logic).
3. **`TrialLedger` Migration onto L1 `alfars-persistence::wal::WalStore`**:
   - Replace whole-file JSON rewrite under `ExclusiveFileLock` with append-only hash-chained WAL frames (`alfars_persistence::wal::WalStore`) + periodic compacted snapshots once cross-session trial pools grow beyond tens of thousands of entries.
