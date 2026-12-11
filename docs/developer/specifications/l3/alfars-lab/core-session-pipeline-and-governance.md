# `alfars-lab` Core Session, Data Plane, Modeling, Execution, Governance & Pipeline Specification

> Layer: **L3 Business / Session & Workflow Orchestrator (`alfars-lab`, Depth-2 L3 Crate · Fourth Decomposed L3 Crate)** · Architecture: [alfars-lab.md](../../../architecture/modules/l3/alfars-lab.md) · Governing ADR: [ADR-020](../../../decisions/ADR-020-l3-session-orchestrator-lab-decomposition.md)

This specification defines the caller-first public and crate-internal contracts for the strictly acyclic core of `crates/alfars-lab`: pure Stratum-0 leaves (`error`, `parallel`, `gates`, `ops`, `release`, `research`, `research_termination`, `reports`), declarative data & factor plane (`dataspec`, `ephemeral_eval`, `factor_library`, `factor_cache`, `factor_postprocess`, `factor_matrix`, `factor_corr`), modeling & optimization orchestration (`ml_bundle`, `daily_styles`, `research_opt`), execution & tearsheet reporting (`t2_weights`, `pseudo_prod_intraday`, `tearsheet`), cross-process trial governance & hardened HTTP/1.1 serving (`trial_ledger`, `declarative_warehouse`, `factor_board`), top-level session & pipeline sink (`session`, `pipeline`, `pipeline_runner`, `live_predict`), Stage 1a manifest diet & dead-code/dead-test pruning, Stage 1b concurrency/HTTP/FS defect fixes, 15th 7/7 `[strict_lint_ratchet]` lock & offline `--lib` CI revival, Stage 2 vertical absorption of `5` pure-Rust orchestration clusters from L4 `alfars-py` (`Replace-Don't-Append`), and Stage 3 Python/Axum surface repairs, stdlib-only oracle, and offline CI enrollment.

Companion specification:
- [legacy.md](legacy.md) — Stage 1a double upstream domino deletions (`alfars_persistence::legacy::lab_compat` and `alfars_book::legacy::optimizer`), temporary deletion-bound `alfars_lab::legacy` quarantine (`7` subtrees, `LegacyLab*Ext` traits, `tools/policy.toml` allowlists & `legacy_forbid_inherent_impls` lock list, `crates/alfars/src/lib.rs` `include_str!` update, `17`-allowlist retirement roadmap), and `Future Extensions (Do Not Implement Yet)`.

---

## Compliance Baseline

- **Strictly Acyclic Rust 2024 Core DAG (`0` Cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` `core → crate::legacy::*`)**:
  - Dissolves the baseline `40 / 54`-module SCC via three surgical cuts:
    1. **Cut #1 (`error` pure leaf)**: Moves `ResearchBundleError` into `error.rs` and decouples `LabError::Portfolio` from `alfars_portfolio::legacy::t4::T4PortfolioError` via native `LabPortfolioErrorKind`, severing `error.rs:35,37`.
    2. **Cut #2 (`parallel` pure leaf)**: Lifts `Workers` and `ResearchPool` out of `strat_research_parallel.rs` / `strat_lgbm_research.rs` into `parallel.rs`, severing `scheduler → strat_lgbm_research`.
    3. **Cut #3 (`session` core `AlfarsLab` + `LegacySessionSlots` + `LegacyLab*Ext`)**: Consolidates core `AlfarsLab` in `session.rs`, removes all `4` legacy-typed session fields via `pub(crate) LegacySessionSlots`, and attaches legacy methods downstream exclusively via `LegacyLab*Ext` traits in `legacy/`.
  - Eliminates all `16` baseline production `#[path]` attributes (moving `declarative_warehouse_diag.rs` to Rust 2024 `declarative_warehouse/diag.rs` and migrating all legacy child modules to Rust 2024 directories) and both `pub use *` globs.
  - Direct-deletes dead `config.rs` (`ScreenConfig` and `SynthesizeConfig` have `0` production callers workspace-wide — `alfars-py/src/strat.rs:24–28` wraps `StratRunRequest`, not `alfars_lab::config::SynthesizeConfig`), yielding **`28` active acyclic core modules** across `6` strata beneath thin `lib.rs` (plus `declarative_warehouse/diag.rs` as a private child submodule).
- **Stratified Core Edge Rules**:
  - **Stratum 0 (`error`, `parallel`, `gates`, `ops`, `release`, `research`, `research_termination`, `reports`)**: `error` has `0` internal deps; `parallel` → `{error}`; `gates`, `ops`, `release`, `research`, `research_termination`, `reports` depend at most on `{error, gates}`.
  - **Stratum 1 (`dataspec`, `ephemeral_eval`, `factor_library`, `factor_cache`, `factor_postprocess`, `factor_matrix`, `factor_corr`)** → Stratum 0 (with acyclic intra-stratum ordering: `dataspec` ← `{ephemeral_eval, factor_library}` ← `factor_matrix` ← `{factor_cache, factor_postprocess}` ← `factor_corr`; `factor_library ⊥ ephemeral_eval`).
  - **Stratum 2 (`ml_bundle`, `daily_styles`, `research_opt`)** → Stratum 0–1 (strictly peer-orthogonal: `ml_bundle ⊥ daily_styles ⊥ research_opt`).
  - **Stratum 3 (`t2_weights`, `pseudo_prod_intraday` [`pub(crate)`], `tearsheet`)** → Stratum 0–2 (`pseudo_prod_intraday ⊥ tearsheet`).
  - **Stratum 4 (`trial_ledger`, `declarative_warehouse`, `factor_board`)** → Stratum 0–3 (`trial_ledger ⊥ factor_board`; `factor_board` reads `declarative_warehouse` in `WarehouseMode::ProductionRo` only).
  - **Stratum 5 (`session`, `pipeline`, `pipeline_runner`, `live_predict`)** → Stratum 0–4 (`session` ← `pipeline` ← `live_predict` ← `pipeline_runner`).
- **Caller-First Public Surface**: Every newly proposed `pub` type, enum variant, trait, constant, and function below cites at least one concrete production caller (`crate/file:line`) targeted in its implementing stage.
- **Safety & Lint Ratchet**: `#![forbid(unsafe_code)]`, locked in Stage 1b as the **15th / 21** crate (**4th L3 crate**) in `tools/policy.toml [strict_lint_ratchet]` (7/7 required lints), with offline `cargo test -p alfars-lab --lib` and `tests/public_api_contract.rs` wired into `Makefile` and `.github/workflows/ci.yml`.
- **Target Dependency Diet (`33 prod / 5 dev` → `23 prod [21 cross-platform + 2 Linux-only] / 3 dev`)**: Drops `anyhow`, `csv`, `ndarray`, `parking_lot`, `sha2`, `ahash`, `regex`, `uuid`, and `alfars-finmath`; demotes `parquet` to dev; scopes `zip` and `crc32fast` strictly to `[target.'cfg(target_os = "linux")'.dependencies]`; drops unused dev `approx`, `proptest`, and `rand_distr`; removes dead `alfars-lab` from `crates/alfars-cli/Cargo.toml`.

---

## 1. Stratum 0 — Pure Leaves (`error`, `parallel`, `gates`, `ops`, `release`, `research`, `research_termination`, `reports`)

### 1.1 `error` (`crates/alfars-lab/src/error.rs`) — Zero-Internal-Dep, Zero-Legacy Leaf

`error` owns `LabError`, `LabPortfolioErrorKind`, and `ResearchBundleError`. It depends strictly on `std::fmt`, `std::error::Error`, `alfars_contracts::domain_ids::distributed::{DistributedIdError, DistributedResearchErrorCode}`, `alfars_strat::StratError`, and `alfars_warehouse::declarative::DeclarativeWarehouseError` — **zero crate-internal imports and zero upstream `::legacy::` imports**.

#### Public Contract

```rust
/// Stable domain category for legacy T4 portfolio errors, decoupling `error.rs`
/// from `alfars_portfolio::legacy::t4::T4PortfolioError` while preserving exact
/// Python exception classification in `crates/alfars-py/src/conversions.rs:202–239`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LabPortfolioErrorKind {
    InvalidRequest,
    UnsupportedFormat,
    MissingOwner,
    UnsupportedCapability,
    ResourceLimit,
    OwnerConflict,
    Internal,
}

/// Durable Linux/CPU ResearchBundle request, transport, and reopen error domain
/// (lifted verbatim from `research_bundle.rs:3121–3160` to break SCC Knot #1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResearchBundleError {
    InvalidRequest { detail: String },
    UnsupportedFormat { found: String },
    PlatformIncompatible { found: String },
    Integrity { detail: String },
    Conflict { detail: String },
    SourceNotFound,
    MissingOwner { id: String },
    ResourceLimit { stage: String, requested: u64, limit: u64 },
    Io { detail: String },
    RecoveryRequired { detail: String },
}

#[derive(Debug, Clone, PartialEq)]
pub enum LabError {
    GateBlocked { reason: String },
    TaskNotFound,
    IdempotencyConflict { task_id: String },
    DependencyFailed { task: String, reason: String },
    RecoveryRequired { reason: String },
    Universe { detail: String },
    Lookahead { detail: String },
    ResourceLimit { detail: String },
    AmbiguousExternalRequest { request_id: String },
    Strat(alfars_strat::StratError),
    /// Decoupled from `alfars_portfolio::legacy::t4::T4PortfolioError`.
    /// `From<T4PortfolioError> for LabError` lives strictly inside `legacy::opt_portfolio_legacy`.
    Portfolio { kind: LabPortfolioErrorKind, detail: String },
    ResearchBundle(ResearchBundleError),
    DistributedResearch { code: DistributedResearchErrorCode, detail: String },
    UnsupportedFormat { found: String },
    Internal(String),
}
```

#### Behavioral Invariants & Caller Mapping

- **Lossless Legacy Portfolio Mapping**: `legacy::opt_portfolio_legacy` implements `From<alfars_portfolio::legacy::t4::T4PortfolioError> for LabError`, mapping:
  - `ConservationViolated | BudgetMismatch | InvalidRequest | SourceMismatch | AlignmentInvalid | MergeConflict | PriceUnavailable | SemanticsUndefined` → `LabPortfolioErrorKind::InvalidRequest` (`PyValueError`)
  - `UnsupportedFormat` → `LabPortfolioErrorKind::UnsupportedFormat` (`PyValueError`)
  - `MissingOwner` → `LabPortfolioErrorKind::MissingOwner` (`PyKeyError`)
  - `UnsupportedCapability` → `LabPortfolioErrorKind::UnsupportedCapability` (`PyNotImplementedError`)
  - `ResourceLimit` → `LabPortfolioErrorKind::ResourceLimit` (`PyMemoryError`)
  - `OwnerConflict` → `LabPortfolioErrorKind::OwnerConflict` (`PyRuntimeError`)
  - `Internal` → `LabPortfolioErrorKind::Internal` (`PyRuntimeError`)
- **Concrete Production Callers**:
  - `LabError`: every `alfars-lab` module, `crates/alfars-py/src/conversions.rs:195–273`, `crates/alfars-distributed/src/{research.rs:33, http.rs:16, coordinator.rs:19, worker.rs:17}`, `crates/alfars-server/src/main.rs:22`, `crates/alfars/src/lib.rs:42`.
  - `LabPortfolioErrorKind`: `crates/alfars-py/src/conversions.rs:202–239`, `crates/alfars-lab/src/legacy/opt_portfolio_legacy.rs` (migrated from `portfolio_run.rs:64–2023`), `crates/alfars-lab/src/legacy/task_graph.rs` (migrated from `scheduler.rs:146–400`).
  - `ResearchBundleError`: `crates/alfars-py/src/conversions.rs:240–271`, `crates/alfars/src/lib.rs:29`, `crates/alfars-lab/src/legacy/research_bundle_legacy.rs`.
- **Re-Exports**: `lib.rs` exports `pub use error::{LabError, LabPortfolioErrorKind, ResearchBundleError};` (zero `legacy` root re-exports).

---

### 1.2 `parallel` (`crates/alfars-lab/src/parallel.rs`) — Pure Thread-Budget Leaf

Lifts `Workers` and `ResearchPool` verbatim from `strat_research_parallel.rs:16–350` while leaving legacy `FeatureJob` / `feature_batch` / `feature_stream` (which depend on `DailyFactorInputs`, `FactorRelease`, and `FactorReservation`) inside `legacy::strat_legacy`. Depends strictly on `std`, `rayon`, `tracing`, and `crate::error::LabError` (**zero legacy imports**).

#### Crate-Internal Contract (`pub(crate)` — Zero Unnecessary External Exposure)

```rust
#[derive(Clone, Copy)]
pub(crate) struct Workers(usize);

impl Workers {
    pub(crate) fn count(self) -> usize;
    pub(crate) fn overhead(self) -> Result<u64, LabError>;
    pub(crate) fn admit(self, retained: u64, cap: u64) -> Result<u64, LabError>;
    pub(crate) fn resolve(requested: Option<usize>, default_to_available: bool) -> Result<Self, LabError>;
    pub(crate) fn from_env() -> Result<Self, LabError>;
    pub(crate) fn capped(self, max_jobs: usize) -> Self;
    #[cfg(test)]
    pub(crate) fn for_test(count: usize) -> Self;
}

pub(crate) struct ResearchPool { /* rayon::ThreadPool + explicit JoinHandle accounting */ }

impl ResearchPool {
    pub(crate) fn new(workers: Workers, shared: u64, cap: u64) -> Result<Self, LabError>;
    pub(crate) fn width(&self, costs: &[u64]) -> Result<usize, LabError>;
    pub(crate) fn overhead(&self) -> u64;
    pub(crate) fn map<T: Send>(&self, costs: &[u64], job: impl Fn(usize, u64) -> T + Sync + Send) -> Result<Vec<T>, LabError>;
    pub(crate) fn stream<T: Send>(
        &self,
        costs: &[Result<u64, LabError>],
        job: impl Fn(usize, u64) -> Result<T, LabError> + Sync,
        consume: impl FnMut(usize, T) -> Result<(), LabError>,
    ) -> Result<(), LabError>;
}
```

#### Invariants & Callers

- **Precedence**: `Workers::resolve(requested, default_to_available)` resolves explicit `requested` (`0` fails closed with `LabError::ResourceLimit`) > `RAYON_NUM_THREADS` (invalid/zero fails closed) > (`available_parallelism()` if `default_to_available`, else `1`), clamped to `[1, available_parallelism()]`.
- **Panic & Lint Hardening (Stage 1b)**: Eliminates the baseline `.expect("dispatched cost was admitted")` at `strat_research_parallel.rs:272` by caching the admitted `u64` cost alongside each dispatched task index rather than re-indexing `costs[consumed]`.
- **Concrete Production Callers**: `factor_postprocess.rs:1257,1262,1301,1718`, `factor_corr.rs:372`, `factor_matrix.rs`, `t2_weights.rs:3438`, `legacy/task_graph.rs` (formerly `scheduler.rs:4383`), `legacy/strat_legacy.rs` (formerly `strat_lgbm_research.rs:981,1236`, `strat_linear_research.rs:336`, `strat_catalog.rs:242`, `strat_factor_benchmarks.rs:331`).

---

### 1.3 Remaining Stratum-0 Pure Leaves (`gates`, `ops`, `release`, `research`, `research_termination`, `reports`) & Dead `config.rs` Deletion

| Module | Disposition | Retained Public / Crate-Internal Contract | Production Callers |
|---|---|---|---|
| `config.rs` | **Direct Delete (Stage 1a)** | `ScreenConfig` (`0` callers) and `SynthesizeConfig` (`0` callers; `PySynthesizeConfig` in `alfars-py/src/strat.rs:24–28` wraps `StratRunRequest`) deleted directly; root `pub use config::*` removed. | None (`0` callers verified workspace-wide) |
| `gates.rs` | Retain (pure leaf) | `GateKind`, `GateVerdict`, `GateRequest`, `GateReport`, `PreflightReport`, `PreflightCheck`, `CheckStatus`, `GateCtx`, `evaluate`. | `session.rs` (`lib.rs:2125,2138`), `crates/alfars-py/src/tasks.rs:7–8`, `crates/alfars-server/src/main.rs:21,287–304` |
| `ops.rs` | Prune `9` dead B4/B5 types | Retain `TelemetryKind`, `TelemetryEvent`, `WatchdogReport`, `ErrorDisposition`, `IncidentProtocol`, `watchdog_checks`. **Direct-delete** `StructuredLogDecl`, `PerformanceBudget`, `AlertRecord`, `AlertSeverity`, `AlertStatus`, `DependencyDecl`, `DependencyKind`, `OncallShift`, `RunbookId` (`0` external callers). | `session.rs` (`lib.rs:1049,3363,3371,3397`), `crates/alfars-py/src/tasks.rs:7`, `crates/alfars-server/src/main.rs:21–22,210,378,402–419` |
| `release.rs` | Retain (pure leaf) | `ReleasePlan`, `ReleaseStep`, `ReleaseStepKind`, `StepStatus`, `RollbackPlan`, `DeploymentRecord`. | `session.rs` (`lib.rs:2176,2197,3226`), `crates/alfars-py/src/tasks.rs:7–9`, `crates/alfars-server/src/main.rs:21–22,339–376` |
| `research.rs` | Prune `1` dead B4/B5 type | Retain `ResearchBatch` (holding `Vec<TaskSpec>`? — wait: to prevent Stratum-0 `research.rs` from importing `legacy::task_graph::TaskSpec`, `ResearchBatch` moves into `legacy::task_graph` alongside `TaskSpec`, while pure leaf enums `CancelPolicy` and `PreemptionPolicy` remain in `research.rs` or move with `ResearchBatch` into `legacy::task_graph`! See §1.3 note below). **Direct-delete** `CascadeControl` (`0` external callers). | `crates/alfars-py/src/tasks.rs:7–9,263–348`, `crates/alfars-py/src/lab.rs:1008`, `legacy::task_graph` |
| `research_termination.rs` | Decouple & harden (Defect #9b) | Pure zero-legacy helpers: `pub(crate) fn invalid(detail: impl Display) -> LabError`, `pub(crate) fn termination_policy_tag(fingerprint: Option<&str>, cutoff_micros: Option<u64>) -> serde_json::Value`, `pub(crate) fn decision_at(date: TradingDate) -> Result<Timestamp, LabError>`, and **`pub(crate) fn write_sidecar_atomic(path: &Path, payload: &impl Serialize) -> Result<(), LabError>`** replacing raw `OpenOptions::create_new` (`research_termination.rs:104–118`) with L1 `alfars_persistence::atomic::write_bytes_atomic` (`AtomicWriteOptions { create_parents: true, unix_mode: Some(0o600), sync_parent: true }`). `AlfarsLab::research_termination_source` moves to `legacy::strat_legacy` (`LegacyLabStratExt` using `LegacySessionSlots`). | `legacy/strat_legacy.rs` (formerly `strat_catalog.rs:496`), `legacy/opt_portfolio_legacy.rs` (formerly `controlled_opt_full_period.rs:192,1445`) |
| `reports.rs` | Drop `sha2` → L0a `Sha256Sink` | Retain `ContractMultiplierSpec`, `ExecutionSpec` (`fingerprint()` migrated from `sha2::Sha256` to L0a `alfars_core::codec::canonical_json::Sha256Sink` with identical domain prefix `b"alfars.execution-spec.v1\0"` and 16-hex output), `resolve_contract_multipliers`, `BacktestSliceOutput`, `slice_backtest`, `html_escape`, `QuantileFactorInput`, `QuantileScoreboardRow`, `QuantileScoreboardTable`, `build_quantile_scoreboard*`, `render_quantile_scoreboard_html`, `BacktestCurveMetricsInput`, `PmComparisonRowMetrics`, `BacktestComparisonRow`, `BacktestComparisonTable`, `parse_ymd_dates`, `compute_backtest_comparison_pbo`, `build_backtest_comparison_table*`, `render_backtest_comparison_html`, and `pub use alfars_diag::performance::compute_drawdown`. | `crates/alfars-py/src/{reports.rs:17, lab_backtest.rs:16,61,114, pipeline.rs:2430}`, `pipeline.rs:17`, `pipeline_runner.rs:78` |

> **Zero `core → legacy` Note on `ResearchBatch` (`research.rs`)**: Because `ResearchBatch` contains `pub tasks: Vec<TaskSpec>` (`research.rs:10`) and `TaskSpec` is quarantined in `legacy::task_graph`, `ResearchBatch`, `CancelPolicy`, `PreemptionPolicy`, and `AlfarsLab::preflight(&self, batch: &ResearchBatch)` live in `legacy::task_graph` (`LegacyLabTaskGraphExt`) rather than importing `crate::legacy::task_graph::TaskSpec` from Stratum 0. `CascadeControl` (`0` callers) is deleted directly in Stage 1a. `crates/alfars-py/src/tasks.rs` and `crates/alfars-py/src/lab.rs` (both allowlisted for `alfars_lab::legacy::task_graph`) import them explicitly from `alfars_lab::legacy::task_graph`.

---

## 2. Stratum 1 — Declarative Data & Factor Plane (`dataspec`, `ephemeral_eval`, `factor_library`, `factor_cache`, `factor_postprocess`, `factor_matrix`, `factor_corr`)

All seven Stratum-1 modules maintain **zero `core → crate::legacy::*` imports** and **zero upstream `*::legacy::*` imports**.

### 2.1 `dataspec` (`crates/alfars-lab/src/dataspec.rs`) — `ahash`/`regex` Removal & Core `LabDataEnv` Lift

- **Drop `ahash` (`dataspec.rs:8`)**: Replace `ahash::AHashMap` with `std::collections::HashMap` (removing `ahash` from `Cargo.toml`).
- **Drop `regex` (`dataspec.rs:11, 32–40, 372`)**: Replace `cs_op_regex()` (`\b(?:cs_|group_)[a-zA-Z0-9_]*\s*\(`) with a zero-dependency ASCII byte scanner `fn has_cs_or_group_op(expr: &str) -> bool`:
  - Scans `expr.as_bytes()` for `"cs_"` or `"group_"` preceded by start-of-string or a non-identifier byte (`!(b.is_ascii_alphanumeric() || b == b'_')`), followed by zero or more identifier bytes, zero or more ASCII whitespace bytes, and `b'('`.
  - Exact behavioral equivalence with the baseline regex on all valid and edge-case expressions (verified by unit tests covering `cs_rank(x)`, `group_zscore (x, g)`, `my_cs_rank(x)` false-positive rejection, and `cs_foo` without `(`).
- **Lift Core `LabDataEnv` & `parse_universe_filter` from `scheduler.rs:4794–4850`**:
  - Moves `LabDataEnv` into core `dataspec.rs` (re-exported by `session.rs`), **removing** its legacy field `onboarding_inputs: Option<Arc<DailyFactorInputs>>` (relocated into `LegacySessionSlots` with private marker `LegacyOnboardingSlot`) and keeping clean core fields: `env: AssembledDataEnv`, `pool: alfars_data::Pool`, `universe: Option<String>`, `universe_symbols: Vec<String>`, `onboarding_execution_window: Option<DateRange>`, `data_materialization_peak_bytes: Option<u64>`.
  - Moves `pub fn parse_universe_filter(filter: &str, symbols: &[alfars_data::InstrumentSymbol]) -> Result<Vec<String>, LabError>` into core `dataspec.rs`.
  - **Callers**: `session.rs`, `factor_cache.rs`, `factor_postprocess.rs`, `factor_matrix.rs`, `t2_weights.rs`, `crates/alfars-py/src/lab_direct.rs:23`, `crates/alfars-distributed/src/research.rs:2026`, `legacy/task_graph.rs`.

### 2.2 `ephemeral_eval` (`crates/alfars-lab/src/ephemeral_eval.rs`)

- Retains `EphemeralUniverseSpec`, `EphemeralEvalResult`, `eval_and_project_ephemeral`, `eval_and_project_ephemeral_with_calendar` unchanged (already 0-legacy; depends strictly on `crate::error::LabError`, L1 core `alfars-data`, and L2 core `alfars-expr`).
- **Callers**: `dataspec.rs:29`, `crates/alfars-lab/tests/dataspec.rs`.

### 2.3 `factor_library` (`crates/alfars-lab/src/factor_library.rs`) — Eliminating `GateEvidence` Leak

- **Eliminated Legacy Seam (`factor_library.rs:416`)**:
  - Core `factor_library.rs` retains the pure static JSON catalog (`assets/factor_library/daily-v1.json`) and its read-only DTOs/queries: `LibraryCatalog`, `LibraryCounts`, `LibraryDefinition`, `LibraryDirection`, `LibraryField`, `LibraryReference`, `LibrarySource`, `LibraryWarmup`, `DefinitionReadiness`, `factor_library_catalog()`, `factor_definition(id)`.
  - Moves `definition_candidate(...)`, `candidate_warmup(...)`, and `AlfarsLab::factor_library_candidate(...)` (which construct legacy `FactorCandidateSpec` containing `alfars_expr::legacy::registry::GateEvidence`) into `legacy::factor_warehouse` (`LegacyLabWarehouseExt`).
  - Deletes the `3` broken `REAL_LAKE` real-config tests (`factor_library.rs:733–1160`) in Stage 1a/1b so offline `--lib` compiles cleanly.
- **Callers**: `crates/alfars-lab/tests/factor_library_catalog.rs`, `legacy/factor_warehouse.rs`, `legacy/strat_legacy.rs`.

### 2.4 `factor_matrix` (`crates/alfars-lab/src/factor_matrix.rs`) — Core `FactorValueRecord` Lift & Eliminating `StablePanelVersion` Leak

- **Core `FactorValueRecord` & Shared Market-Role Lift**:
  - Lifts clean core `FactorValueRecord`, `PanelWire`, `FactorValueProvenance`, `FactorDataRefs`, `factor_market_role`, `materialize_dataset_columns_on_demand`, and `parse_date` out of `records.rs:1840` / `scheduler.rs:831,6148,6921` into core `factor_matrix.rs` (re-exported by `legacy::task_graph::records` / `legacy::task_graph::scheduler` for backwards compatibility within `legacy/`).
  - Eliminates **all** `core → legacy::task_graph` edges from `factor_cache`, `factor_postprocess`, `factor_matrix`, `factor_corr`, `research_opt`, `t2_weights`, `declarative_warehouse`, and `pipeline_runner`.
- **Eliminated Legacy Seam (`factor_matrix.rs:28, 1291` & `records.rs:1846`)**:
  - Removes `alfars_data::legacy::research::StablePanelVersion` from core `FactorValueRecord` and `factor_matrix.rs:1291`, replacing the wire field with a core canonical JSON lineage carrier `FactorPanelLineage` (retaining identical deterministic fingerprint serialization via L0a `Sha256Sink`).
  - Legacy W2 factor-warehouse admission (`legacy::factor_warehouse`) constructs `alfars_data::legacy::research::StablePanelVersion` on demand at the W2 admission boundary.
  - Replaces all `sha2::Sha256` calls (`factor_matrix.rs:2189,3254,3343`) with L0a `alfars_core::codec::canonical_json::Sha256Sink`.
  - Uses Stratum-0 `crate::parallel::{ResearchPool, Workers}` instead of `strat_lgbm_research::parallel`.
- **Callers**: `factor_cache.rs`, `factor_postprocess.rs`, `factor_corr.rs`, `declarative_warehouse.rs:33`, `research_opt.rs:46,867`, `pipeline_runner.rs:59–62`, `crates/alfars-py/src/{ns/factor_ops.rs:206,242, lab_backtest.rs:261, pipeline.rs:3059}`.

### 2.5 `factor_cache` (`crates/alfars-lab/src/factor_cache.rs`) & `factor_postprocess` (`crates/alfars-lab/src/factor_postprocess.rs`) — Eliminating `LegacyResearchEnvExt` & `ShenwanLevel` Leaks

- **Eliminated Legacy Seams (`factor_cache.rs:28,1364–1460`, `factor_postprocess.rs:29–30,438–468`)**:
  - Neither module imports `alfars_data::legacy::research::{LegacyResearchEnvExt, universe::ShenwanLevel}`.
  - Instead, both query the dependency-inverted core trait `pub(crate) trait TushareLegacyHooks: Send + Sync` stored in `AlfarsLab::legacy_slots` (§6.2):
    - `factor_cache::cached_pit_shenwan_source_digest` delegates to `TushareLegacyHooks::pit_shenwan_source_digest(...)`.
    - `factor_postprocess` delegates `IndustrySpec::{SwL1, SwL2}` loading to `TushareLegacyHooks::pit_shenwan_industry_panel(...)`.
  - When no Tushare lake hooks are installed (Parquet / DataFrame / `DataSpec` labs), both fail closed with the existing explicit hint (`"Shenwan industry neutralization requires a configured Tushare lake; pass industry=None, size=None and optionally custom neutralize=[...]"`).
- **L0a/L1 Convergence**:
  - `factor_cache.rs:23` drops `sha2::Sha256` in favor of L0a `Sha256Sink` (already uses L1 `write_bytes_atomic` and L1 `compress_block` / `decompress_block_exact`).
  - `factor_postprocess.rs:41` switches `ResearchPool`/`Workers` import to Stratum-0 `crate::parallel::{ResearchPool, Workers}` and absorbs pure `resolve_strat_mask` (formerly `strat_label.rs:135–185`, which already depended solely on `factor_postprocess::{extract_factor_plane_for_target, eval_lagged_plane_for_factor}`).
- **Callers**: `factor_matrix.rs:36`, `factor_corr.rs:17`, `pipeline_runner.rs:84,5622,5683`, `session.rs` (`lib.rs:379–380`), `crates/alfars-py/src/ns/{factor_ops.rs, ml.rs:559}`.

### 2.6 `factor_corr` (`crates/alfars-lab/src/factor_corr.rs`)

- Retains `FactorCorrMethod`, `FactorCorrRequest`, `FactorCorrMatrixReport`, `compute_factor_corr_matrix`.
- Switches `Workers` import (`factor_corr.rs:19`) to Stratum-0 `crate::parallel::Workers` and `FactorValueRecord` (`factor_corr.rs:18`) to Stratum-1 `crate::factor_matrix::FactorValueRecord`.
- **Callers**: `declarative_warehouse.rs:30–32`, `crates/alfars-py/src/ns/factor.rs:392`.

---

## 3. Stratum 2 — Modeling & Optimization Orchestration (`ml_bundle`, `daily_styles`, `research_opt`)

### 3.1 `ml_bundle` (`crates/alfars-lab/src/ml_bundle.rs`) — Dropping `alfars-finmath` & Closing Defect #8

#### 3.1.1 CS Transform Delegation to L2 `alfars-expr::kernels::cs` (Eliminating `alfars-finmath`)

Replaces hand-rolled `transform_cs_slice` (`ml_bundle.rs:230–318`, the **sole** production use of `alfars-finmath` in `crates/alfars-lab`) with direct delegation to L2 `alfars_expr::kernels::cs::standardize_row_in_place`:

| `BundleTransform` | Delegated `alfars_expr::kernels::cs::CsStandardizeMode` | `scale_override` | Bit-Exact Parity Contract |
|---|---|---|---|
| `BundleTransform::CsRank` | `CsStandardizeMode::Rank { lo: -1.0, hi: 1.0, singleton_zero: true }` | `None` | **0-ULP bit-exact** with baseline `2.0 * (avg_rank0 / (k - 1)) - 1.0` and singleton `0.0`. |
| `BundleTransform::CsZscore` | `CsStandardizeMode::ZScore { relative_floor: Some(1e-12), singleton_zero: true }` | `Some(1.0)` | **0-ULP bit-exact** on all finite-moment inputs (`ddof=1`, `singleton_zero = true`, absolute threshold `sd <= 1e-12 -> 0.0`). |
| `BundleTransform::CsRankGauss` | **`CsStandardizeMode::RankGaussVanDerWaerden { singleton_zero: true }`** *(caller-backed addition to `alfars-expr::kernels::cs` consumed directly by `alfars-lab/src/ml_bundle.rs`)* | `None` | **0-ULP bit-exact** with baseline Van der Waerden plotting position `p = 0.5 * ((i + 1 + j) as f64) / ((m + 1) as f64)` clamped to `[1e-12, 1.0 - 1e-12]` (preserving `ml_bundle.rs:1317` `norm_inv_scalar(5.0 / 6.0)` and all existing `features.npy` / `bundle_id` SHA-256 digests without altering existing Hazen `CsStandardizeMode::RankGauss` callers). |

- **Caller-First Upstream Addition (`crates/alfars-expr/src/kernels/cs.rs`)**: Adding `CsStandardizeMode::RankGaussVanDerWaerden { singleton_zero: bool }` in `alfars-expr::kernels::cs` has an immediate concrete production caller (`crates/alfars-lab/src/ml_bundle.rs`), keeps all existing Hazen `CsStandardizeMode::RankGauss` callers (`alfars-strat::preprocess`, `alfars-lab::factor_postprocess`, `alfars-expr` DSL) unchanged, preserves **0-ULP parity** and `bundle_id` cryptographic digests (see [factor-board-ledger-ml-bundle-and-oracle.md §3.1](../../../algorithms/l3/alfars-lab/factor-board-ledger-ml-bundle-and-oracle.md#31-exact-comparison-ml_bundlers230318-vs-l2-alfars_exprkernelscs-dropping-alfars-finmath)), and eliminates `alfars-finmath` from `crates/alfars-lab/Cargo.toml` completely.
- Drops `sha2::Sha256` (`ml_bundle.rs:20,564`) in favor of L0a `alfars_core::codec::canonical_json::Sha256Sink` (preserving identical `BUNDLE_ID_DOMAIN` and SHA-256 hex digests).

#### 3.1.2 Defect #8 Hardening — Atomic Writes, `0o600` `private_key.json` & `O_NOFOLLOW` Verification (Stage 1b)

| Baseline Defect (`ml_bundle.rs`) | Mandatory Stage 1b Contract |
|---|---|
| Five raw non-atomic `fs::write` calls (`lines 786, 792, 799, 816, 844`) risking torn `.npy` / `manifest.json` / `private_key.json` files on crash. | Persist **all `5`** files via L1 `alfars_persistence::atomic::write_bytes_atomic` with `create_parents: true, sync_parent: true`. |
| `private_key.json` (the de-anonymization permutation key containing tickers, dates, feature names, and `asset_perm`) written with default process umask (`0o644` world-readable, `line 844`). | Persist `req.key_path` strictly with `AtomicWriteOptions { create_parents: true, unix_mode: Some(0o600), sync_parent: true }`. Verified on Unix by `metadata.mode() & 0o777 == 0o600` regression test. |
| Symlink-swap TOCTOU window in `verify_desensitized_bundle_dir` (`lines 983–1000, 1068–1085`: `fs::symlink_metadata` followed by separate `fs::read`) and raw `fs::read(key_path)` in `import_desensitized_predictions` (`line 897`). | Open files through a helper `read_regular_file_nofollow(dir: &Path, name: &str) -> Result<Vec<u8>, LabError>`: on Unix, anchor `dir` via L1 `alfars_persistence::fs::unix::open_dir_nofollow(dir)`, open `name` via `openat_fd(&dir_fd, name, UnixOpenFlags::RDONLY | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC, 0)`, assert `fstat_fd(&fd)?.is_file` on the **opened descriptor**, and read directly from `File::from(fd)`. On Windows, anchor via L1 `alfars_persistence::fs::windows::WindowsStableDirectory::open` and read with non-reparse verification. Rejects symlinks, FIFOs, and directories fail-closed with zero stat→open TOCTOU window. |

- **Callers**: `crates/alfars-py/src/ns/ml.rs:505–750`, Stage-2 `AlfarsLab::export_desensitized_bundle` (§6.3 #2), `crates/alfars-lab/src/lib.rs:85–90`.

### 3.2 `daily_styles` (`crates/alfars-lab/src/daily_styles.rs`)

- Retains `AlfarsLab::{daily_style_exposures, daily_style_exposures_many, pure_style_portfolios}` semantics (`Research` mode + explicit cutoff + `epoch_load_error` fail-closed + dynamic field-universe rejection hint) while removing `use alfars_data::legacy::research::LegacyResearchEnvExt` (`daily_styles.rs:4`) and `DailyStyleInput` (`daily_styles.rs:139`).
- Delegates Tushare style-observation loading through `TushareLegacyHooks::daily_style_exposures_many` / `daily_style_exposures` / `pure_style_portfolios` stored in `LegacySessionSlots` (§6.2), keeping core `daily_styles.rs` **0-legacy** and consolidating the public `AlfarsLab` delegation cleanly into `session.rs` (zero scattered inherent `impl AlfarsLab` blocks!).
- **Callers**: `crates/alfars-py/src/ns/opt.rs:78,107,133`.

### 3.3 `research_opt` (`crates/alfars-lab/src/research_opt.rs`)

- Retains `ResearchCovModel`, `ResearchOptSolver`, `ResearchOptSpec`, `ResearchOptExtras`, `ResearchOptResult`, `ResearchSignalInput`, `LaggedPlaneInput`, `RiskBudgetsSpec`, `OptDiagnostics`, `OptSummary`, `ClosedLoopBacktestResult`, `run_research_opt`, `run_closed_loop_opt_backtest`.
- Replaces `use super::strat_label::reject_label_only_ops` (`research_opt.rs:48`) with direct L2 core `alfars_expr::parser::reject_label_only_ops`.
- Replaces `use super::scheduler::{factor_market_role, materialize_dataset_columns_on_demand}` (`research_opt.rs:47`) with Stratum-1 `crate::factor_matrix::{factor_market_role, materialize_dataset_columns_on_demand}`.
- **Callers**: `live_predict.rs:30`, `pipeline_runner.rs:79–83`, `crates/alfars-py/src/{lab_backtest.rs:330,339, ns/opt.rs}`.

---

## 4. Stratum 3 — Execution & Reporting (`t2_weights`, `pseudo_prod_intraday`, `tearsheet`)

### 4.1 `t2_weights` (`crates/alfars-lab/src/t2_weights.rs`) — Closing Defect #7 & Cleaning Its 2 Data-Layer Legacy Leaks

- **Defect #7 Fix (Stage 1b)**:
  - Delete hand-rolled `atomic_write` (`t2_weights.rs:337–347`, which wrote to deterministic `path.with_extension("tmp")` via `fs::write` + `fs::rename` with zero `fsync` and zero parent-dir sync).
  - Replace with L1 `alfars_persistence::atomic::write_bytes_atomic(path, bytes, &AtomicWriteOptions { create_parents: true, unix_mode: Some(0o600), sync_parent: true })`.
  - Add a concurrent multi-writer regression test confirming `write_market_binary` and result-cache writes never race on a shared `.tmp` path or produce torn binary headers (`b"T2W3"`).
- **L0a Convergence**: Replace `sha2::Sha256` (`t2_weights.rs:15, 334`) with L0a `alfars_core::codec::canonical_json::Sha256Sink`.
- **Eliminating Its 2 Data-Layer Legacy Leaks (Stage 1a)**:
  1. **Leak #1 (`t2_weights.rs:1507`: `alfars_data::legacy::execution::compact_cutoff`)**: Replace with a 3-line pure civil helper using `Timestamp::date_in(MarketTz::Utc)` and `date_to_ymd_i64` (zero `alfars_data::legacy::execution` import).
  2. **Leak #2 (`t2_weights.rs:25–27, 1509–1609`: `alfars_data::legacy::research::{LegacyResearchEnvExt, MarketTradableState, ParticipationState, StateBenchmark, daily_listing_dates}`)**: Route Tushare-only `daily_listing_dates` + `daily_tradable_state` resolution through `TushareLegacyHooks::resolve_tushare_tradable_states(...)` stored in `LegacySessionSlots` (§6.2). All Parquet / DataFrame / `DataSpec` labs continue executing the clean core `alfars_executor::evaluate_panel_tradability` path (`t2_weights.rs:1440–1494`).
- **Zero `alfars_executor::legacy::serial_matrix` Imports in Core `t2_weights.rs` (Strict `0 / 19` Core Legacy Invariant)**:
  - `ExplicitTier::T1` delegates to clean core `alfars_executor::t1_nav`; `ExplicitSizing::Nav` delegates to clean core `alfars_executor::run_nav_account_weights`.
  - Core `t2_weights.rs` MUST contain **zero** `alfars_executor::legacy::serial_matrix` imports (enforcing strict `0 / 19` upstream legacy allowlists across all `alfars-lab` core files).
  - The `4` stateless fixed-booksize / quantile slice kernel calls (`t2_weights.rs:2022,2112,3444,3525`: `serial_matrix_signed_general_writeoff`, `serial_matrix_t2_with_cost_schedule_and_skip`, `serial_matrix_t2_with_cost_schedule_gross_and_skip`, `serial_matrix_signed_factor_writeoff_with_schedule_and_skip`) MUST be routed via **one of two zero-legacy-core mechanisms** in Stage 1a:
    1. *(Preferred — zero runtime registration burden for direct `AlfarsLab::from_data_table` & `tests/declarative_warehouse.rs`)*: Promote/re-export those `4` pure stateless slice kernels and their zero-legacy POD input/output carriers (`WeightRowState`, `NoExecutionReason`, `OrderExecutionModel`, `ExecutionBenchmark`, `SizingPolicy`, `FixedBooksizeAdditive`) in clean core `alfars-executor` (zero legacy deps, concrete production caller `alfars-lab/src/t2_weights.rs`), OR
    2. *(Self-contained `alfars-lab` fallback)*: Route them through a zero-legacy `pub(crate) trait FixedBooksizeT2Hook: Send + Sync` stored in `LegacySessionSlots` and implemented strictly inside `legacy::execution_legacy` over `alfars_executor::legacy::serial_matrix` (ensuring `alfars_lab::legacy::execution_legacy` installs the hook for legacy/booksize callers).
  - Under either path, `rg "::legacy::" crates/alfars-lab/src/*.rs` (excluding `legacy.rs` and `legacy/`) returns **`0` matches** across the entire `alfars-lab` core.
- **Callers**: `declarative_warehouse.rs:35–37`, `research_opt.rs:49`, `live_predict.rs:34`, `pipeline_runner.rs:89–94`, `crates/alfars-py/src/{lab_backtest.rs, lab.rs:944, ns/ml.rs:550,646, pipeline.rs:3165}`.

### 4.2 `pseudo_prod_intraday` (`crates/alfars-lab/src/pseudo_prod_intraday.rs`) — Demoted to `pub(crate)`

- Pure matching DTOs and kernels (`IntradayMatchIndex`, `IntradayMatchMode`, `IntradayDayExecutionRequest`, `IntradayReplayConfig`, `execute_intraday_rebalance_step*`, `run_intraday_replay`, `merge_attribution`) already live authoritatively in L2 `alfars-executor::intraday` (ADR-015 Stage 2).
- `pseudo_prod_intraday.rs` is solely an L3 Arrow/Parquet loader (`load_intraday_match_index`) and `LabError` adapter for `pipeline_runner.rs`.
- **Stage 1a Demotion**:
  - Change `pub mod pseudo_prod_intraday;` (`lib.rs:39`) to **`pub(crate) mod pseudo_prod_intraday;`**.
  - Remove the duplicate crate-root `pub use pseudo_prod_intraday::{...};` block (`lib.rs:91–97`), since external crate callers (`alfars-py/src/pipeline.rs:5586,5693`, `crates/alfars/benches/executor_matching.rs:9`) already import `alfars_executor::*` directly and only `crates/alfars-lab/src/pipeline_runner.rs:72–76` and `crates/alfars-lab/tests/pseudo_prod_intraday.rs:16–18` referenced `alfars_lab::pseudo_prod_intraday`.
  - Fold `crates/alfars-lab/tests/pseudo_prod_intraday.rs` into `pseudo_prod_intraday.rs`'s `#[cfg(test)]` module (exercised automatically once `cargo test -p alfars-lab --lib` is wired in Stage 1b), keeping the public surface strictly caller-first with zero duplicate L2 re-exports.

### 4.3 `tearsheet` (`crates/alfars-lab/src/tearsheet.rs`)

- Retains `TearsheetOptions`, `TearsheetData`, `BacktestCurve`, `BacktestComparisonOptions`, `render_quantile_tearsheet_svg`, `render_quantile_tearsheet_html`, `render_backtest_comparison_svg`, `render_backtest_comparison_html` unchanged (`0` legacy imports; depends solely on `crate::error::LabError` and clean core L2 `alfars-diag`).
- **Callers**: `crates/alfars-py/src/reports.rs:23`.

---

## 5. Stratum 4 — Governance & Hardened Serving (`trial_ledger`, `declarative_warehouse`, `factor_board`)

### 5.1 `trial_ledger` (`crates/alfars-lab/src/trial_ledger.rs`) — Closing Defect #9a (Cross-Process Lock & `NotFound` Match)

Retains all public DTOs (`TrialLedgerMode`, `TrialSplitRole`, `TrialScopeKey`, `TrialLedgerConfig`, `FactorTrialRecord`, `FactorLedgerEntryWithFdr`, `FactorLedgerSummary`, `StrategyTrialRecord`, `StrategyLedgerEntryWithDsr`, `StrategyLedgerSummary`, `TestUnsealRecord`, `TestUnsealSummary`, `TrialLedger`, `resolve_trial_ledger_store_dir`, `load_trial_ledger_config_from_toml`).

#### Mandatory Stage 1b Hardening Contracts

1. **Cross-Process L1 `ExclusiveFileLock` RMW Serialization**:
   - Baseline `TrialLedger` held only an in-process per-instance `io_lock: Mutex<()>` (`trial_ledger.rs:527`), allowing two concurrent processes (or two `TrialLedger` instances pointing at the same `store_dir`) to interleave `read_json_if_exists` → mutate → `write_json_atomic`, silently dropping trial records and undercounting cumulative family size $m_{\text{cum}}$ for BH/BY-FDR and $N_{\text{eff}}$ / DSR.
   - Introduce a crate-internal lock helper `acquire_ledger_file_lock(&self, asset_class: &str) -> Result<ExclusiveFileLock, LabError>`:
     - Computes lock path `<store_dir>/<sanitized_asset>/.trial_ledger.lock` (creating `<store_dir>/<sanitized_asset>` first if absent when `mode == Record`).
     - Calls `alfars_persistence::atomic::lock::ExclusiveFileLock::try_acquire(&lock_path)` in a bounded exponential-backoff retry loop (`initial = 5 ms`, doubling capped at `100 ms`, total deadline `10 s`) on `PersistenceError::Busy(_)`.
     - Any non-`Busy` error (symlink rejection, permission error, unsupported FS) or deadline expiry fails closed immediately with `LabError::Internal(...)`.
   - Every mutating RMW method (`record_factor_trial`, `record_strategy_trial`, `record_test_unseal`) MUST acquire **both** the in-process `self.io_lock` mutex (preventing intra-process thread races) **and** the cross-process `ExclusiveFileLock` **before** calling `read_json_if_exists`, then perform deduplication/append and `write_json_atomic`, and drop `ExclusiveFileLock` before releasing `self.io_lock`.
   - `query_factor_ledger`, `query_strategy_ledger`, and `query_test_unseals` remain safe without mutating disk (readers observe complete atomic snapshots published by `write_bytes_atomic`, never torn JSON).
2. **Direct `ErrorKind::NotFound` Match (Eliminating `path.exists()` TOCTOU)**:
   - Replace `if !path.exists() { return Ok(None); } let bytes = fs::read(path)...` (`trial_ledger.rs:384–392`) with direct `match fs::read(path) { Ok(bytes) => ..., Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None), Err(e) => return Err(...) }`.
3. **Mandatory Stage 1b Regression Tests**:
   - Multi-instance concurrent `TrialLedger` stress test (`N` threads with distinct `TrialLedger` handles targeting the same `store_dir`, writing distinct factor/strategy/unseal records concurrently) proving zero lost updates (`m_cum == N_unique`, `n_strategies == K_unique`, `n_test_unseals == U_total`).
   - Stale/contended `ExclusiveFileLock` fail-closed timeout test.
- **Callers**: `session.rs` (`lib.rs:388,3949–4078`), `declarative_warehouse.rs:38`, `pipeline_runner.rs:95`, `crates/alfars-py/src/{trial_ledger.rs:15,88, lab_backtest.rs:17, pipeline.rs:3523}`.

### 5.2 `declarative_warehouse` (`crates/alfars-lab/src/declarative_warehouse.rs`)

- Retains active batch runner (`DeclarativeBatchOptions`, `run_declarative_test_batch`, `run_declarative_revise_policy`), RAII `LabWindowGuard`, HTML/Markdown catalog renderers (`render_catalog_markdown`, `render_catalog_html`), and explicit re-exports of passive storage types from L3 `alfars_warehouse::declarative::*`.
- Eliminates `#[path = "declarative_warehouse_diag.rs"]` (`declarative_warehouse.rs:40`) by moving the file to Rust 2024 `crates/alfars-lab/src/declarative_warehouse/diag.rs` (`mod diag;`).
- Drops `sha2::Sha256` (`declarative_warehouse.rs:11,50–57`) in favor of L0a `Sha256Sink`.
- Replaces `super::records::FactorValueRecord` (`declarative_warehouse.rs:34`) with Stratum-1 `crate::factor_matrix::FactorValueRecord`.
- **Callers**: `factor_board.rs:27`, `session.rs` (`lib.rs:390,4080–4100`), `crates/alfars-py/src/declarative_warehouse.rs:27`, `crates/alfars-lab/tests/{declarative_warehouse.rs, factor_board.rs, warehouse_diagnostics.rs}`.

### 5.3 `factor_board` (`crates/alfars-lab/src/factor_board.rs`) — Closing All 6 Concurrency, DoS, Cache & HTTP/1.1 Security Defects (Stage 1b)

Public surface (`FactorBoardConfig`, `FactorBoardServer::{start, host, port, url, store_dir, is_running, stop}`) remains API-compatible (`crates/alfars-py/src/declarative_warehouse.rs:30,1621`, `crates/alfars-lab/tests/factor_board.rs`) while enforcing **all six security and concurrency contracts**:

| Defect # | Security / Concurrency Contract | Exact Behavioral Specification |
|---|---|---|
| **#1 (Tracked Worker Pool & Clean Shutdown)** | Zero detached connection worker threads may outlive `FactorBoardServer::stop()` or `Drop`. | Replace detached `thread::spawn` (`factor_board.rs:370–378`) with a tracked worker registry (`Mutex<Vec<(u64, JoinHandle<()>)>>` or bounded fixed worker pool with `SyncSender<TcpStream>` + `JoinHandle` vector). When `stop()` / `Drop` runs: (1) set `stop_flag = true`, (2) join the accept thread so no new connections enter, (3) signal active workers (close channel / notify) and join **every** active worker handle before `stop()` returns. `FactorBoardServer::stop()` MUST remain idempotent and safe when called concurrently or twice (`stop()` followed by `Drop`). |
| **#2 (Non-Blocking / Bounded `503` Rejection Off Accept Path)** | Stalled clients when `MAX_CONCURRENT_CONNECTIONS` (`32`) is saturated MUST NEVER deadlock `accept_loop`. | Before writing `503 Service Unavailable` (`factor_board.rs:380–389`), set `stream.set_nonblocking(true)` (or `stream.set_write_timeout(Some(Duration::from_millis(50)))` with best-effort single-shot write); never block indefinitely on `write_all`/`flush` on the accept thread. Drop the stream immediately on `WouldBlock` or error. |
| **#3 (Deterministic Accept Shutdown & RAII `running` Flag)** | Eliminates wake-connect backlog hang and `running` state races (`factor_board.rs:317–331, 351–401`). | Configure `listener.set_nonblocking(true)` and poll `listener.accept()` with a short sleep backoff (`ACCEPT_POLL_INTERVAL = Duration::from_millis(10)` — or bounded wake + non-blocking retry) checking `stop_flag.load(Ordering::Acquire)` on every wake cycle so `stop()` terminates deterministically even if the kernel accept backlog is saturated by hostile clients. Wrap `running` inside an RAII scope guard (`RunningGuard`) inside `accept_loop` so `running.store(false, Ordering::Release)` executes on **every** exit path (normal stop, error, or panic unwind). |
| **#4 (Total-Request Slowloris Deadline & $O(N)$ Incremental Header Scan)** | Caps total header read wall-clock time regardless of trickle rate and eliminates $O(N^2)$ rescans (`factor_board.rs:425–478`). | Record `let deadline = Instant::now() + MAX_HEADER_READ_DURATION` (`MAX_HEADER_READ_DURATION = Duration::from_secs(5)`). On every loop iteration: compute `remaining = deadline.saturating_duration_since(Instant::now())`; if `remaining.is_zero()`, return `408 Request Timeout` immediately; otherwise `stream.set_read_timeout(Some(remaining))`. Track `scan_from = prev_len.saturating_sub(3)` and search `find_header_end(&buf[scan_from..])` in $O(N)$ total time. |
| **#5 (Coherent Warehouse Cache Eviction, Pruning & Fail-Closed Poison Handling)** | Eliminates TOCTOU reload, blind eviction races, torn snapshots, deleted-asset cache leaks, and silent poison swallowing (`factor_board.rs:88–137`). | (a) Never silently ignore a poisoned `warehouses` mutex (`if let Ok(mut guard) = ...` is forbidden — propagate `500 Internal Server Error`). (b) On `wh.reload().is_err()`, evict ONLY if the map still holds the **exact same `Arc`** (`guard.get(asset).is_some_and(|cur| Arc::ptr_eq(cur, &wh))`) so a concurrent fresh reload is never clobbered. (c) When `list_asset_classes` shows an asset was deleted on disk, prune stale cache entries not present in the discovered asset list so deleted stores cannot leak handles or memory. (d) Keep `open_verified_warehouse` fail-closed on reload/open errors without stale fallback. |
| **#6 (HTTP/1.1 `Host` DNS-Rebinding Guard, Premature-EOF Rejection, Exact `MAX_REQUEST_BYTES`, `EINTR` Retry & IPv6 URL Normalization)** | Closes protocol parser, DNS-rebinding, and IPv6 formatting bugs (`factor_board.rs:298–304, 445–544`). | (a) **Exact `MAX_REQUEST_BYTES` (`16_384`)**: cap each `read()` slice to `chunk[..((MAX_REQUEST_BYTES + 1).saturating_sub(buf.len())).min(chunk.len())]` so `buf` never overshoots by `+1,024` bytes; if `buf.len() > MAX_REQUEST_BYTES` without header terminator, return `431 Request Header Fields Too Large`. (b) **`EINTR` retry**: on `Err(e) if e.kind() == ErrorKind::Interrupted`, continue the loop without treating it as timeout/empty close. (c) **Premature EOF**: on `Ok(0)` with non-empty `buf` that has **not** reached `\r\n\r\n` (or `\n\n`), return `400 Bad Request` (`"incomplete HTTP request headers"`), NEVER accept truncated headers! (d) **HTTP/1.1 `Host` header validation (DNS-rebinding defense)**: require a valid `Host` header on HTTP/1.1 requests; verify the host portion (case-insensitive, port stripped, IPv6 brackets normalized) matches the bound listener host or loopback aliases (`localhost`, `127.0.0.1`, `[::1]`) when bound to loopback; reject foreign `Host` headers (e.g., `Host: evil.example:8765`) with `403 Forbidden` (or `400 Bad Request` when `Host` is missing/malformed/duplicated). (e) **IPv6 URL formatting (`factor_board.rs:298–304`)**: strip any pre-existing outer `[` / `]` on `self.host` before wrapping IPv6 literals so `host = "[::1]"` formats `"http://[::1]:{port}/"`, never `"http://[[::1]]:{port}/"`. |

- **Mandatory Stage 1b Stress & Protocol Regression Tests**:
  1. Worker join test: open slow connections, call `server.stop()`, assert `stop()` joins all workers cleanly and temporary `store_dir` deletes cleanly.
  2. Saturation non-deadlock test: hold all `32` slots + stall a 33rd client that never reads `503`; assert a 34th connection completes promptly once a slot frees.
  3. Slowloris total-deadline test: send 1 byte every `200 ms`; assert server terminates with `408` near the total deadline (not per-byte reset).
  4. Protocol tests: foreign `Host: attacker.invalid` → `403`, missing `Host` on `HTTP/1.1` → `400`, premature EOF (`"GET /api/health HTTP/1.1\r\n"` + shutdown write) → `400`, `16_385`-byte header → `431`, IPv6 `"[::1]"` & `"::1"` URL formatting → single brackets `"http://[::1]:{port}/"`.
  5. Cache concurrency test: concurrent `open_verified_warehouse` reloads + deleted asset directory eviction verify zero stale cache retention and `Arc::ptr_eq` eviction safety.

---

## 6. Stratum 5 — Core `session`, `pipeline`, `pipeline_runner`, `live_predict` & Stage 2 Vertical Absorption

### 6.1 `session` (`crates/alfars-lab/src/session.rs`) — Core `AlfarsLab` & `LegacySessionSlots`

`AlfarsLab` is defined in `session.rs` and re-exported at `lib.rs` (`pub use session::{AlfarsLab, DynamicUniverseDef, InMemoryLabState};`). All core lifecycle, PIT epoch, budget, dynamic universe, trial-ledger, declarative warehouse, and Stage-2 absorbed orchestration methods live in `session.rs` (zero scattered inherent `impl AlfarsLab` blocks across `legacy/`).

#### 6.1.1 Type-Erased `LegacySessionSlots` & Dependency-Inverted `TushareLegacyHooks` (Zero `core → legacy`)

Eliminates **all `4` legacy-typed session caches** (`registry: FactorRegistry`, `research_termination: Option<Option<Arc<TerminationNoticeSnapshot>>>`, `onboarding_inputs: Option<(String, Arc<DailyFactorInputs>)>`, `strat_model_versions: Mutex<HashMap<ModelId, Vec<ModelVersion>>>`) plus legacy task-graph fields (`graphs: HashMap<TaskId, StoredGraph>`, `tags: FactorTagStore`, `factor_warehouse: Option<FactorWarehouseStore>`, `factor_research_profile: Option<FactorResearchProfile>`) from the core `AlfarsLab` struct:

```rust
/// Type-erased crate-internal slot map decoupling core `AlfarsLab` from all
/// legacy session state and caches (ADR-020 Cut #3).
///
/// Each `legacy/` subtree MUST use its own private nominal marker/state struct as
/// the `TypeId` key so two subtrees can never collide.
#[derive(Default)]
pub(crate) struct LegacySessionSlots {
    slots: HashMap<TypeId, Box<dyn Any + Send + Sync>>,
}

impl LegacySessionSlots {
    pub(crate) fn get<T: Any + Send + Sync>(&self) -> Option<&T>;
    pub(crate) fn get_mut<T: Any + Send + Sync>(&mut self) -> Option<&mut T>;
    pub(crate) fn get_or_insert_with<T: Any + Send + Sync>(
        &mut self,
        init: impl FnOnce() -> T,
    ) -> &mut T;
    pub(crate) fn insert<T: Any + Send + Sync>(&mut self, value: T) -> Option<T>;
    pub(crate) fn remove<T: Any + Send + Sync>(&mut self) -> Option<T>;
    pub(crate) fn clear(&mut self);
}
```

And to keep Stratum 1–3 core modules (`factor_cache`, `factor_postprocess`, `daily_styles`, `t2_weights`) **100% free of `alfars_data::legacy::*` imports**, core `session.rs` defines a zero-legacy `pub(crate)` port trait stored inside `LegacySessionSlots` (installed by `legacy::task_graph::LegacyLabDataExt::bind_tushare_data_env` whenever a Tushare TOML lake is bound):

```rust
/// Pure core DTO returned by `TushareLegacyHooks::pit_shenwan_industry_panel`.
pub(crate) struct PitIndustryPanelResult {
    pub(crate) codes: Vec<i16>,
    pub(crate) n_labels: usize,
    pub(crate) source_digest: String,
}

/// Dependency-inverted port implemented strictly inside `legacy/` for Tushare-lake
/// capabilities (Shenwan PIT industry, Barra daily styles, Tushare tradable states).
/// Zero legacy types appear in any signature.
pub(crate) trait TushareLegacyHooks: Send + Sync {
    fn pit_shenwan_industry_panel(
        &self,
        env: &LabDataEnv,
        cutoff: Timestamp,
        ctx: ResearchCtx,
        dates: &[TradingDate],
        symbols: &[String],
        spec: IndustrySpec,
    ) -> Result<PitIndustryPanelResult, LabError>;

    fn pit_shenwan_source_digest(
        &self,
        env: &LabDataEnv,
        cutoff: Timestamp,
        ctx: ResearchCtx,
        dates: &[TradingDate],
        spec: IndustrySpec,
    ) -> Result<String, LabError>;

    fn resolve_tushare_tradable_states(
        &self,
        env: &mut LabDataEnv,
        req: &ExplicitWeightsRequest,
        open_values: &[f64],
        close_values: &[f64],
        state_budget: u64,
    ) -> Result<Vec<u8>, LabError>;

    fn daily_style_exposures_many(
        &self,
        env: &mut LabDataEnv,
        ctx: ResearchCtx,
        universe_name: &str,
        rebalance_at: &[Timestamp],
        declaration: &alfars_risk::DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<Vec<alfars_risk::DailyStyleReport>, LabError>;

    fn daily_style_exposures(
        &self,
        env: &mut LabDataEnv,
        ctx: ResearchCtx,
        universe_name: &str,
        rebalance_at: Timestamp,
        declaration: &alfars_risk::DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<alfars_risk::DailyStyleReport, LabError>;

    fn pure_style_portfolios(
        &self,
        env: &mut LabDataEnv,
        ctx: ResearchCtx,
        universe_name: &str,
        rebalance_at: Timestamp,
        declaration: &alfars_risk::DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<alfars_risk::PureStylePortfolioReport, LabError>;
}
```

- **Lifecycle Clearing**: `AlfarsLab::close()` clears `self.legacy_slots.clear()`, `self.data_env = None`, `self.market_cache = None`, `self.postprocess_cache = None`, `self.source_digest_cache.clear()`, and `self.in_memory_state = None`, guaranteeing zero memory/file-descriptor leaks after close.
- **Core `pub(crate)` Accessors for `legacy/`**: `legacy_slots()`, `legacy_slots_mut()`, `tushare_hooks()`, `install_tushare_hooks(...)`, `clock_now()`, `memory_persistence(...)`, `checkpoint_store()`, `research_local_persistence()`, `audit_engine()`, `audit_engine_mut()`, `data_env()`, `data_env_mut()`, `data_pool()`, `epoch_load_error()`, `prod_window()`, `profile()`, `role()`, `writer_role()`, `staging_versions_mut()`, `approved_mut()`, `set_last_deployed(...)`, `capital()`, `push_telemetry(...)`, `append_and_archive(...)`.

#### 6.1.2 Core `AlfarsLab` Invariants & Domino Deletion #1 Convergence

- **Epoch Cutoff & Monotonic `generation` Stain Chain (`EPOCH_KEY = "lab.epoch"`)**:
  - First `set_cutoff(dt)` yields `generation = 0`; every subsequent `set_cutoff(dt)` increments `generation` by `1` (checked overflow fail-closed), persists `{"cutoff": [dt.micros(), generation], "data_range": ...}` under `lab.epoch`, and appends an audit event.
  - On reload from persistence, corrupt `lab.epoch` JSON is captured in `epoch_load_error` and surfaces fail-closed (`LabError::Lookahead`) at the first consumption point — never silently reset.
  - `accept_pseudo_prod` binds `(cutoff, generation, data_version, git_hash, eval_start, eval_end)` under `lab.pp_acceptance`; `enter_prod` verifies identical `(cutoff, generation)` (rejecting cross-generation stained acceptances) and strict P/PP window mutual exclusion (`replay_window.start() > acceptance.eval_end`).
- **Inline Exchange Checkpoints & Clean `watchdog()` (Retiring `alfars_persistence::legacy::lab_compat`)**:
  - Constants `EXCHANGE_STAGING_PREFIX = "lab.exchange.staging."` and `EXCHANGE_PRODUCTION_PREFIX = "lab.exchange.production."` live directly in `legacy::task_graph` over clean core `CheckpointStore::new(&persistence)` (preserving exact version `> "0"` validation and key formatting `"{PREFIX}{package_id}.{version}"`).
  - `AlfarsLab::watchdog()` probes clean core `CheckpointStore::new(persistence).list_keys()` (or store health check on `self.checkpoint_store()`) instead of calling the deleted stub `EventLogStore::read` (`lib.rs:3376–3381`), preserving `WatchdogReport { self_ok: persistence_ok && clock_ok, checks, at }`.
- **Demotion of Test-Only Methods**:
  - `publish_package_exchange_test` (`lib.rs:3136`) and `ingest_replay_to_pool` (`lib.rs:2843`) are demoted to `#[cfg(test)] pub(crate)` (`0` external callers verified).

---

### 6.2 `pipeline`, `pipeline_runner` & `live_predict` — Zero `core → legacy` Declarative Runtime

- **`pipeline.rs`**: Retains all declarative pipeline DTOs (`BlendSpec`, `BlendWeights`, `LinearSpec`, `LgbmSpec`, `OnlineExpertPipelineSpec`, `ModelSpec`, `PipelineBookConfig`, `PipelineSpec`, `UniverseSpecDto`, `TruncationAuditReport`, `TruncationAuditRow`, `canonical_sha256_prefix16`, `hash_external_factor_tensor`). Drops `sha2::Sha256` (`pipeline.rs:15`) → L0a `Sha256Sink`.
- **`live_predict.rs`**: Retains `UnknownInitialPolicy`, `LiveOptOutcome`, `LivePredictionResult`, `LiveOptExtras`, `compute_live_max_weight_caps`, `solve_live_opt_step*`, `resolve_live_as_of_index`, `canonicalize_live_prediction` (`0` legacy imports).
- **`pipeline_runner.rs` — Decoupling Declarative Model Synthesis from `legacy::strat_legacy`**:
  - Core `pipeline_runner.rs` MUST NOT import `crate::legacy::strat_legacy::*` (`0` `core → legacy` edges).
  - Clean declarative model runners used by `PipelineRunner` (`LinearModelSpec` walk-forward/live fit over `alfars_strat::{fit_linear_window, accumulate_per_date_grams, score_linear_live_row}`, `LgbmSpec` walk-forward/live fit over `alfars_strat::{fit_predict_research, ResearchLgbmParams}`, `OnlineExpertPipelineSpec` over `alfars_strat::OnlineExpertConfig`, and `BlendSpec` preview blending over `alfars_strat::{PreviewMethod, blend_live_rows}`) execute directly over a clean zero-legacy core label carrier `LabelPanelCarrier { dates, instruments, values, missing, label_expr, required_purge_sessions }` inside core `pipeline_runner` / `modeling` (using L2 core `alfars_expr::parser::reject_label_only_ops` and Stratum-1 `factor_postprocess::resolve_strat_mask`).
  - Legacy W2/catalog/library/benchmark/spill/allocation workflows (`strat_catalog*`, `strat_library*`, `strat_run`, `strat_feature_columns`, `strat_fitted_scores`, `strat_factor_benchmarks`, `strat_lgbm_backtest`, `strat_replay_allocation`, `strat_research_allocation`, `strat_research_spill`, plus `FactorLabelEvidence` adapters) remain quarantined strictly inside `legacy::strat_legacy`.

---

### 6.3 Stage 2 Vertical Absorption from L4 `crates/alfars-py` (`~850+` Prod LOC, `Replace-Don't-Append`)

Every Stage-2 absorption moves pure-Rust orchestration logic from `crates/alfars-py` into `crates/alfars-lab` and **replaces the PyO3 copy with a thin delegation call in the same commit** (`0` parallel stacks, `0` zero-caller `pub` symbols, `0` new Cargo dependencies).

#### Cluster #1 — In-Memory Session State, Sidecar Attach & Zero-Disk Truncation Clone (`~220` LOC)

- **Replaced PyO3 Source**: `crates/alfars-py/src/lab_direct.rs:34–43, 849–1001` (`InMemoryLabState`, `attach_sidecar_direct_impl`, `clone_truncated_in_memory_impl`) and `crates/alfars-py/src/lab.rs:104, 163, 176`.
- **Target Core Surface (`crates/alfars-lab/src/session.rs`, re-exported at `lib.rs`)**:

```rust
/// Retained in-memory `DataTable` + environment options owned by direct-booted
/// `AlfarsLab` sessions (`from_parquet_direct`, `from_data_table`, `from_data_spec_direct`).
#[derive(Clone)]
pub struct InMemoryLabState {
    pub table: Arc<alfars_data::panel::dataspec::DataTable>,
    pub table_generation: u64,
    pub env_opts: alfars_data::panel::dataspec::InMemoryEnvOptions,
    pub physical_date_col: String,
    pub physical_symbol_col: Option<String>,
    pub full_calendar_days: Option<Arc<[i32]>>,
}

impl AlfarsLab {
    /// Attach or inspect retained in-memory table state for zero-disk sidecar joins and truncation audits.
    pub fn set_in_memory_state(&mut self, state: InMemoryLabState);
    pub fn in_memory_state(&self) -> Option<&InMemoryLabState>;

    /// Left-join `side_table` onto the retained in-memory primary table, update `env_opts`
    /// (`custom_fields`, `fields`, `rename`, `allow_custom_fields`), increment `table_generation`,
    /// rebind `self.data_env`, and return the attached column names.
    pub fn attach_sidecar_table(
        &mut self,
        side_table: &alfars_data::panel::dataspec::DataTable,
        on: &[String],
        fields: Option<&[String]>,
        aliases: Option<&BTreeMap<String, String>>,
    ) -> Result<Vec<String>, LabError>;

    /// Clone a direct-booted Lab physically truncated to `date <= t_star` completely in memory
    /// (zero temp Parquet files): re-discovers symbols solely from `<= t_star` rows (zero
    /// future-symbol leakage), truncates calendar dates to `<= t_star`, sets `cutoff = t_star`,
    /// and preserves `full_calendar_days` for `cal_trading_days_between` (`AF-066`).
    pub fn clone_truncated_in_memory(
        &self,
        t_star: chrono::NaiveDate,
    ) -> Result<(AlfarsLab, Option<(chrono::NaiveDate, chrono::NaiveDate)>), LabError>;
}
```

- **Concrete Production Callers**: `crates/alfars-py/src/lab_direct.rs` (`from_parquet_direct`, `from_dataframe_direct`, `from_data_spec_direct`, `attach_sidecar_direct_impl`, `clone_truncated_in_memory_impl`), `crates/alfars-py/src/lab.rs`, `crates/alfars-lab/src/pipeline_runner.rs` (`audit_truncation_for_lab`, Cluster #5).

#### Cluster #2 — Desensitized ML Bundle Export Orchestration (`~205` LOC)

- **Replaced PyO3 Source**: `crates/alfars-py/src/ns/ml.rs:510–725` (axis alignment, PIT cutoff guard, mask resolution, label evaluation & `purge_gap >= label_horizon + 1` validation, lexicographic symbol sorting, `(T, N, F)` tensor packing, and `ml_bundle::export_desensitized_bundle` invocation).
- **Target Core Surface (`crates/alfars-lab/src/session.rs` + `ml_bundle.rs`, re-exported at `lib.rs`)**:

```rust
/// High-level session request for exporting a zero-PII desensitized ML bundle (`AF-146`).
pub struct LabDesensitizedBundleRequest<'a> {
    pub factors: &'a [&'a crate::factor_matrix::FactorValueRecord],
    pub feature_names: &'a [String],
    pub mask_expr: Option<&'a str>,
    pub mask_factor: Option<&'a crate::factor_matrix::FactorValueRecord>,
    pub label_expr: Option<&'a str>,
    pub purge_gap: Option<usize>,
    pub transform: crate::ml_bundle::BundleTransform,
    pub seed: u64,
    pub bundle_dir: &'a Path,
    pub key_path: &'a Path,
}

impl AlfarsLab {
    /// Validate factor axes & PIT cutoff (`max_date <= cutoff`), resolve mask and optional
    /// label (enforcing `purge_gap >= required_purge_sessions + 1` fail-closed with
    /// `LabError::Lookahead`), canonically sort symbols, pack `(T, N, F)` tensors, and emit
    /// the hardened zero-PII bundle via `ml_bundle::export_desensitized_bundle`.
    pub fn export_desensitized_bundle(
        &mut self,
        req: &LabDesensitizedBundleRequest<'_>,
    ) -> Result<crate::ml_bundle::DesensitizedExportResult, LabError>;
}
```

- **Concrete Production Callers**: `crates/alfars-py/src/ns/ml.rs` (`MlNS::export_bundle`), `crates/alfars-lab/tests/public_api_contract.rs`.

#### Cluster #3 — Budget-Aware Factor Chunk Planning & Single-Candidate Retry Loop (`~120` LOC)

- **Replaced PyO3 Source**: `crates/alfars-py/src/ns/factor_ops.rs:189–320` (`max_union_fields` budget formula, `default_chunk` heuristic, `plan_field_chunks` batch execution, precondition error short-circuit vs multi-candidate chunk fallback to single-candidate retries, and cumulative `caller_retained_bytes` accounting).
- **Target Core Surface (`crates/alfars-lab/src/session.rs`, re-exported at `lib.rs`)**:

```rust
pub struct ChunkedFactorEvalOptions<'a> {
    pub universe: Option<&'a str>,
    pub mask: Option<&'a str>,
    pub market: &'a str,
    pub frequency: alfars_core::time::Frequency,
    pub max_bytes: u64,
    pub max_threads: Option<usize>,
    pub cache_dir: Option<&'a Path>,
    pub batch_size: Option<usize>,
    pub strict: bool,
}

pub struct ChunkedFactorEvalOutcome {
    pub n_batches: usize,
    pub succeeded: usize,
    pub failures: Vec<(String, String)>,
}

impl AlfarsLab {
    /// Plan memory-budgeted field chunks and evaluate `candidates`, streaming each produced
    /// `(key, FactorValueRecord, resolved_symbols)` into `on_record`. On non-precondition
    /// multi-candidate batch failure, automatically isolates faults by retrying candidates
    /// individually while tracking cumulative retained bytes.
    pub fn eval_factors_chunked(
        &mut self,
        candidates: &[crate::factor_matrix::FactorMatrixCandidate],
        opts: &ChunkedFactorEvalOptions<'_>,
        on_record: &mut dyn FnMut(
            String,
            crate::factor_matrix::FactorValueRecord,
            Option<Vec<String>>,
        ) -> Result<u64, LabError>,
    ) -> Result<ChunkedFactorEvalOutcome, LabError>;
}
```

- **Concrete Production Callers**: `crates/alfars-py/src/ns/factor_ops.rs` (`eval_many_impl`).

#### Cluster #4 — Contract Multiplier Panel Field Resolution (`~58` LOC)

- **Replaced PyO3 Source**: `crates/alfars-py/src/lab_backtest.rs:59–116` (`resolve_req_contract_multipliers`).
- **Target Core Surface (`crates/alfars-lab/src/session.rs`)**:

```rust
impl AlfarsLab {
    /// Resolve per-asset contract multipliers for a backtest request (`AF-119`).
    /// For `ContractMultiplierSpec::Field(name)`, loads the unadjusted panel field over
    /// `[dates.first(), dates.last()]` bounded by `research_cutoff` and delegates validation
    /// to `reports::resolve_contract_multipliers`.
    pub fn resolve_contract_multipliers_for_request(
        &mut self,
        spec: &Option<crate::reports::ContractMultiplierSpec>,
        dates: &[alfars_core::time::TradingDate],
        symbols: &[String],
        research_cutoff: alfars_core::time::Timestamp,
        max_bytes: u64,
        max_threads: Option<usize>,
    ) -> Result<Option<Vec<f64>>, LabError>;
}
```

- **Concrete Production Callers**: `crates/alfars-py/src/lab_backtest.rs` (all `3` backtest dispatch paths: closed-loop opt, signal backtest, explicit weights), `crates/alfars-lab/src/pipeline_runner.rs`.

#### Cluster #5 — Multi-Pipeline Shared-Factor Deduplication & Non-Callback Parity / Truncation Audit Orchestration (`~250+` LOC)

- **Replaced PyO3 Source**: `crates/alfars-py/src/pipeline.rs:3355–3530` (`run_pipelines_for_lab`), `4425–4890` (non-callback `Pipeline` branch of `audit_truncation_for_lab`), and `5848–5923` (`audit_parity_for_lab`).
- **Target Core Surface (`crates/alfars-lab/src/pipeline_runner.rs`)**:

```rust
pub struct PipelineBatchEntry<'a> {
    pub name: String,
    pub spec: &'a PipelineSpec,
    pub external_factors: HashMap<String, ExternalFactorPanel>,
    pub fingerprint_override: Option<String>,
}

pub struct PipelineBatchOptions {
    pub fit_window: Option<(NaiveDate, NaiveDate)>,
    pub inference_window: Option<(NaiveDate, NaiveDate)>,
    pub default_mask: Option<String>,
    pub max_threads: Option<usize>,
    pub run_backtest: bool,
    pub record_trial_ledger: bool,
}

pub struct PipelineBatchOutcome {
    pub runs: Vec<(String, PipelineRunOutcome)>,
    pub n_eff: Option<f64>,
    pub dsr_cum: BTreeMap<String, f64>,
}

pub struct ParityAuditOptions {
    pub fit_window: Option<(NaiveDate, NaiveDate)>,
    pub window: Option<(NaiveDate, NaiveDate)>,
    pub initial_cash: f64,
    pub lot_rounding: Option<alfars_portfolio::LotRoundingPolicy>,
    pub sell_before_buy: bool,
    pub refit_mode: alfars_strat::LiveRefitMode,
    pub execution_override: Option<ExecutionSpec>,
    pub max_threads: Option<usize>,
    pub default_mask: Option<String>,
}

pub struct ParityAuditOutcome {
    pub matrix_run: PipelineRunOutcome,
    pub pseudo_prod: PseudoProdOutcome,
    pub parity: PseudoProdParityReport,
}

impl PipelineRunner {
    /// Deduplicate shared `(effective_mask, expr)` factors across all pipelines, evaluate
    /// each unique factor once via `eval_lagged_factors_batch`, execute each pipeline
    /// reusing the shared factor cache, and query `TrialLedger` `n_eff` / `dsr_cum` when active.
    pub fn run_pipelines_batch(
        lab: &mut AlfarsLab,
        entries: &[PipelineBatchEntry<'_>],
        opts: &PipelineBatchOptions,
    ) -> Result<PipelineBatchOutcome, LabError>;

    /// Align `execution_override` / `lot_rounding` onto a cloned `PipelineSpec`, run both
    /// matrix backtest (`PipelineRunner::run`) and chronological bar-mode pseudo-production
    /// (`PipelineRunner::run_pseudo_prod`), and return the structured parity report (`AF-152`).
    pub fn audit_parity_for_lab(
        lab: &mut AlfarsLab,
        spec: &PipelineSpec,
        opts: &ParityAuditOptions,
    ) -> Result<ParityAuditOutcome, LabError>;

    /// Execute pure-Rust physical future-truncation audit directly against a direct-booted
    /// `AlfarsLab`'s retained `InMemoryLabState` (using `AlfarsLab::clone_truncated_in_memory`,
    /// zero temp files) across all `cutoffs` (`AF-100`).
    pub fn audit_truncation_for_lab(
        lab: &mut AlfarsLab,
        spec: &PipelineSpec,
        cutoffs: &[NaiveDate],
        tol: f64,
        opts: &TruncationTableAuditOptions,
    ) -> Result<TruncationAuditOutcome, LabError>;
}
```

- **Note on Python Callback Branch**: `audit_truncation` with a Python callable `builder_fn(lab)` necessarily stays a thin PyO3 bridge in `crates/alfars-py/src/pipeline.rs` (calling `AlfarsLab::clone_truncated_in_memory` from Cluster #1 so zero truncation logic is duplicated!), while the declarative `Pipeline` branch delegates 100% to `PipelineRunner::audit_truncation_for_lab`.
- **Concrete Production Callers**: `crates/alfars-py/src/pipeline.rs` (`run_pipelines_for_lab`, `audit_truncation_for_lab`, `audit_parity_for_lab`), `crates/alfars-lab/tests/pipeline_runner.rs`, `crates/alfars-lab/tests/public_api_contract.rs`.

---

## 7. Stage 1a Manifest Diet, Dead-Code/Dead-Test Pruning & Stage 1b Ratchet / `--lib` CI Revival

### 7.1 Cargo Manifest Diet (`33 prod / 5 dev` → `23 prod [21 Cross-Platform + 2 Linux-Only] / 3 dev`)

| Group | Dependencies | Stage 1a Action | Exact Replacement / Rationale |
|---|---|---|---|
| **Dropped Prod (`9`)** | `anyhow`, `csv`, `ndarray`, `parking_lot` | Remove | `0` production references (`unused_crate_dependencies` clean). |
| | `sha2` | Remove | Converged onto L0a `alfars_core::codec::canonical_json::Sha256Sink` across `ml_bundle`, `reports`, `t2_weights`, `factor_cache`, `factor_matrix`, `declarative_warehouse`, `pipeline`, `legacy/*`. |
| | `ahash` | Remove | Replaced in `dataspec.rs:8` by `std::collections::HashMap`. |
| | `regex` | Remove | Replaced in `dataspec.rs:11,32–40` by `has_cs_or_group_op(&str)` byte scanner (and test-only `scheduler.rs:13101` replaced with string checks). |
| | `uuid` | Remove | Only `3` sites (`strat_native_campaign_real.rs:116` deleted; `controlled_opt_full_period.rs:286,323` & `real_opt_fixture_tests.rs:17` replaced by `AtomicU64` + PID counter). |
| | `alfars-finmath` | Remove | Sole use (`ml_bundle.rs:264`) delegated to L2 `alfars_expr::kernels::cs::standardize_row_in_place`. |
| **Demoted Prod → Dev (`1`)** | `parquet` | Move to `[dev-dependencies]` | Used solely in `#[cfg(test)]` and integration suites. |
| **Linux-Scoped Prod (`2`)** | `zip`, `crc32fast` | Move to `[target.'cfg(target_os = "linux")'.dependencies]` | Consumed exclusively by Linux `legacy/research_bundle_legacy/transport.rs`. |
| **Retained Cross-Platform Prod (`21`)** | `14` workspace (`alfars-core`, `alfars-contracts`, `alfars-data`, `alfars-persistence`, `alfars-expr`, `alfars-strat`, `alfars-risk`, `alfars-book`, `alfars-portfolio`, `alfars-executor`, `alfars-diag`, `alfars-audit`, `alfars-warehouse`, `alfars-mine`) + `7` external (`arrow`, `chrono`, `rayon`, `serde`, `serde_json`, `toml`, `tracing`) | Retain | Minimal L3 Depth-2 orchestrator dependency closure. |
| **Dropped Dev (`3`)** | `approx`, `proptest`, `rand_distr` | Remove | `0` references across all unit/integration tests. |
| **Retained Dev (`3`)** | `alfars-data[test-support]`, `parquet` *(demoted)*, `tempfile` | Retain | Offline unit & integration fixtures. |
| **Dead Downstream Consumer Edge** | `alfars-lab` in `crates/alfars-cli/Cargo.toml:15` | Remove | `0` references to `alfars_lab` in `crates/alfars-cli/src/`. |

### 7.2 Stage 1a Dead-Code & Dead-Test Direct-Deletion Manifest (`~11,555+` LOC)

| Category | Exact Files / Items Deleted | Verified LOC | Disposition Rationale |
|---|---|---|---|
| **Uncompiled Orphan Files (`2`)** | `src/strat_native_campaign_real.rs` (`252`), `src/strat_opt_history_diagnostic_real.rs` (`221`) | **`473`** | Zero `mod` declarations anywhere; never compiled. |
| **Unimplemented CR-193 `local_mine_named*` (`6`)** | `src/local_mine_named.rs` (`1,109`), `src/local_mine_named_codec.rs` (`125`), `src/local_mine_named_economics.rs` (`868`), `src/local_mine_named_inputs.rs` (`321`), `src/local_mine_named_records.rs` (`671`), `src/local_mine_named_tests.rs` (`446`) | **`3,540`** | Test-only (`#[cfg(test)]`) with `0` production callers and only `2` real-lake tests. |
| **Dead / 100%-Ignored / Broken Real-Lake Test Files (`10`)** | `src/controlled_opt_full_period_tests.rs` (`1,105`), `src/local_mine_provider_test.rs` (`140`), `src/local_mine_recovery_tests.rs` (`646`), `src/security_code_history_real.rs` (`298`), `src/strat_catalog_source_real.rs` (`1,392`), `src/strat_fitted_scores_real.rs` (`185`), `src/strat_full_period_real.rs` (`366`), `src/strat_opt_allocation_real.rs` (`440`), `src/strat_replay_allocation_real.rs` (`1,438`), `src/strat_suspended_positions_tests.rs` (`121`) + `ResearchProjection::Native(NativeReplayPermit)` dead test variant (`strat_lgbm_research.rs:43–85`) | **`~6,131+`** *(plus real-lake test blocks inside `factor_library.rs`, `factor_warehouse_nonevaluable.rs`, `strat_lgbm_backtest.rs` totaling `~7,176` LOC)* | Reference deleted `NativeReplayPermit`, impossible cross-crate `#[cfg(test)]` `REAL_LAKE` fixtures, or paid live endpoints; `100%` ignored or uncompilable offline. |
| **Dead B4/B5 Scaffolds & Unwired `TaskKind` Stations** | Entire `src/config.rs` (`79` LOC: `ScreenConfig`, `SynthesizeConfig`); `9` dead `ops.rs` types (`StructuredLogDecl`, `PerformanceBudget`, `AlertRecord`, `AlertSeverity`, `AlertStatus`, `DependencyDecl`, `DependencyKind`, `OncallShift`, `RunbookId`); `research.rs::CascadeControl`; **`3` unwired `DEBT-047` `TaskKind` variants (`RiskRun`, `Publish`, `Backup`)** in `scheduler.rs:95–98`, `crates/alfars-py/src/conversions.rs:43–46,65–68`, and `crates/alfars-server/src/main.rs:75–78`; demote test-only `AlfarsLab::{publish_package_exchange_test, ingest_replay_to_pool}` to `#[cfg(test)] pub(crate)`. | **`~365+`** | Zero active production callers (`RiskRun`/`Publish`/`Backup` only returned `"station entry not wired (B5/DEBT-047)"`). |

### 7.3 Stage 1b: 15th 7/7 `[strict_lint_ratchet]` Crate & Offline `--lib` CI Revival

1. **Crate-Root Lint Attributes (`crates/alfars-lab/src/lib.rs`)**:
   ```rust
   #![forbid(unsafe_code)]
   #![cfg_attr(
       not(test),
       deny(
           unreachable_pub,
           unused_crate_dependencies,
           clippy::unwrap_used,
           clippy::expect_used,
           clippy::panic,
           clippy::print_stdout,
           clippy::print_stderr,
           clippy::unused_self,
           clippy::allow_attributes_without_reason,
       )
   )]
   ```
   Register `"crates/alfars-lab/src/lib.rs"` in `tools/policy.toml [strict_lint_ratchet].crates` (**15th / 21** crate, **4th L3 crate**).
2. **Zero-Debt Lint Remediation Targets**:
   - Eliminate all `44` production `.expect()` calls → checked `?` / explicit `LabError::Internal` returns.
   - Eliminate all `28` production `eprintln!` calls → `tracing::debug!` / `tracing::warn!`.
   - Eliminate all `20` production `unreachable!` macros → explicit error arms or exhaustive matching.
   - Annotate all surviving production `#[allow(...)]` attributes (`123` baseline bare sites) with explicit `reason = "..."` (or delete obsolete ones).
   - Resolve all `~163` `unreachable_pub` items (demoting internal helpers to `pub(crate)` / `pub(super)` / private) and all `7` production `clippy::unused_self` methods.
3. **Offline `--lib` CI Revival (All `7` Compile-Blocker Categories)**:
   - Update `55` stale `alfars_persistence` warehouse test imports → clean `alfars_warehouse::*` / `alfars_persistence::*`.
   - Update `76` stale/deleted `alfars_diag` test imports → clean `alfars_diag::*`.
   - Delete `11` impossible cross-crate `#[cfg(test)]` imports (`alfars_data::legacy::research::factor_coverage::tests::{REAL_LAKE, configured_fixture}`).
   - Delete nonexistent `NativeReplayPermit` references (`strat_lgbm_research.rs:44`, `strat_replay_allocation_real.rs`).
   - Fix `factor_warehouse.rs:7541` stale test constructor/signature.
   - Fix `summarize_additive_range` stale test imports (`scheduler.rs:13800` → `alfars_executor::legacy::serial_matrix::summarize_additive_range`).
   - Fix/retire `10` broken pre-workspace `include_str!` paths (`factor_research.rs:241–833`, `scheduler.rs:7169–7170, 13080–13091`).
   - Gate remaining real-lake unit tests cleanly with `#[ignore = "requires local real market lake"]` so `cargo test -p alfars-lab --lib` passes 100% offline in CI.
4. **External Contract Suite & CI Wiring**:
   - Add offline `crates/alfars-lab/tests/public_api_contract.rs` exercising core `AlfarsLab` lifecycle, PIT `cutoff` + monotonic `generation` stain chain, P/PP mutual exclusion, `DataSpec` / `PipelineRunner` round-trip, `TrialLedger` FDR/DSR + cross-process lock, `ml_bundle` export (`0o600` + `O_NOFOLLOW`) / import, and hardened `FactorBoardServer` HTTP/1.1 + shutdown contracts.
   - Add `-p alfars-lab` to `Makefile` `test-rust` `--lib` command and `.github/workflows/ci.yml` Rust `--lib` test step.

---

## 8. Stage 3 — PyO3 & Axum Surface Repairs, Stdlib-Only Oracle & Offline CI Enrollment

### 8.1 Audited `crates/alfars-py` & `.pyi` Surface Repairs

| Audit Item | Exact Live Location & Required Stage 3 Fix |
|---|---|
| **Dead `AlfarsLab.run()`** | Delete `fn run(...)` at `crates/alfars-py/src/lab.rs:1073–1084` (which unconditionally raised `PyTypeError("run() dispatch: no target types registered (FactorPanel/Book land with B5 wiring)")`), remove `def run(...)` from `py-alfars/alfars/__init__.pyi:908`, and verify 3-place sync via `test_lib_surface.py`. |
| **Unchecked `as u32` Casts (`8` sites)** | Replace unchecked integer truncation casts with `u32::try_from(...).map_err(|_| PyValueError::new_err("..."))?` at `crates/alfars-py/src/lab.rs:959,960,973,974` (`refresh` and `paper_session` window day bounds), `crates/alfars-py/src/strat.rs:940,1218` (`days as u32`), and `crates/alfars-py/src/conversions.rs:569,570` (validated calendar month/day bounds). |
| **Bare `#[allow(...)]` Attributes (`91` sites)** | Add explicit `reason = "..."` to all `91` bare `#[allow(...)]` attributes across `crates/alfars-py/src/` (or remove obsolete attributes). |
| **Missing `__repr__` (`27` classes) & Docstrings (`35` items)** | Implement concise, deterministic `__repr__` across all `27` audited `#[pyclass]` types lacking `__repr__` (including `AlfarsLab`, `6` `*NS` namespace handles [`DataNS`, `UniverseNS`, `FactorNS`, `StratNS`, `OptNS`, `MlNS`, `BundleNS`, `MineNS`, `ClusterNS`], and the remaining audited DTO/report/session classes), and add concise docstrings across all `35` audited undocumented classes/methods. |
| **`.pyi` Stub `warmup` / `Literal` Drift** | Synchronize `py-alfars/alfars/__init__.pyi` signatures against live `#[pyo3(signature = ...)]` definitions in `crates/alfars-py/src/{lab.rs, ns/*.rs, pipeline.rs, reports.rs}` — specifically verifying `warmup: int = 1` (`backtest`, `.pyi:620`), `warmup: int | Literal["auto"] = "auto"` (`backtest_quantiles*`, `.pyi:822,856`), `min_obs_policy: Literal["raise", "skip_day"]`, `lot_rounding: Literal["floor", "nearest", "greedy_topup"]`, `transform: Literal["cs_rank", "cs_rank_gauss", "cs_zscore"]`, and `refit_mode: Literal["frozen", "expanding", "rolling"]` so `test_stub_member_and_signature_sync` passes with zero drift. |

### 8.2 Audited `crates/alfars-server/src/main.rs` Hardening

| Baseline Defect (`crates/alfars-server/src/main.rs`) | Stage 3 Fix |
|---|---|
| `main.rs:501` binds `"0.0.0.0:{port}"` unconditionally (exposing unauthenticated mutation endpoints to all interfaces). | Default host to `"127.0.0.1"` (`ALFARS_HOST` env opt-in) and validate port parsing cleanly. |
| `main.rs:206` returns hardcoded `"version": "0.5.0"`. | Return `env!("CARGO_PKG_VERSION")`. |
| `main.rs:294` silently defaults unknown `GateKind` strings to `GateKind::SubmitGate`. | Fail closed with `(StatusCode::BAD_REQUEST, format!("unknown GateKind '{other}'"))`. |
| `main.rs:75,77,78` accepts deleted unwired `DEBT-047` `TaskKind::{RiskRun, Publish, Backup}`. | Remove those `3` arms (return `400 BAD_REQUEST` for unknown `TaskKind`). |
| `main.rs:38–46` maps `Lookahead`/`Universe`/`ResourceLimit` to `500` and leaks `{e:?}` Debug text. | Map `Lookahead` / `Universe` / `GateBlocked` / `IdempotencyConflict` → `400 BAD_REQUEST`, `TaskNotFound` → `404 NOT_FOUND`, `ResourceLimit` → `429 TOO_MANY_REQUESTS`, others → `500 INTERNAL_SERVER_ERROR` with sanitized `Display` messages. |
| `main.rs:502–504` uses `.expect("bind")`, `.expect("serve")`, and `println!`. | Return `Result<(), Box<dyn std::error::Error>>` from `main()` using `?` and log bind address via `tracing::info!`. |
| Legacy `AlfarsLab` imports (`main.rs:20–24`). | Import `TaskGraph`, `TaskId`, `TaskKind`, `TaskSpec`, `RetryPolicy`, `ErrorClass`, `ResearchPackage`, `LegacyLabTaskGraphExt` explicitly from `alfars_lab::legacy::task_graph`. |

### 8.3 Independent Stdlib-Only Oracle & Offline Python CI Enrollment

1. **`py-alfars/tests/oracles/lab_orchestration_oracle.py`** *(100% Python stdlib only — `math`, `hashlib`, `json`, `struct`, `pathlib`, `datetime`; zero `numpy`/`scipy`/`pandas`/`alfars` imports)*:
   - **Oracle Family 1 — Epoch Cutoff, Monotonic Generation Stain & P/PP Mutual Exclusion**: Pure reference state machine for `lab.epoch` (`cutoff`, `generation`), `lab.pp_acceptance`, cross-generation stain rejection, and strict `replay_start > pp_eval_end` mutual exclusion.
   - **Oracle Family 2 — Zero-Disk Physical Truncation Invariance**: Reference row-filtering, symbol re-discovery strictly `<= t_star`, calendar truncation, and element-wise `max_abs_diff <= tol` certification.
   - **Oracle Family 3 — `TrialLedger` Multi-Testing Governance**: Independent pure-Python BH-FDR, BY-FDR, conservative non-finite `p -> 1.0` family size $m_{\text{cum}}$, pairwise aligned return correlation matrix, `n_eff_corr`, eigenvalue participation-ratio `n_eff_eigen` (via pure-Python Jacobi symmetric eigensolver), sample Sharpe std, and cumulative DSR benchmark/score.
   - **Oracle Family 4 — Desensitized `ml_bundle` Permutation, Purge & Integrity Round-Trip**: Independent SplitMix64 PRNG, Fisher-Yates axis permutations, trailing `purge_gap` label erasure to `NaN`, `.npy` v1.0 header/payload codec, domain-separated SHA-256 `bundle_id`, and exact inverse permutation restoration.
   - **Oracle Family 5 — Budget-Aware Factor Chunk Planning & Contract Multiplier Resolution**: Reference `max_union_fields` / `chunk_size` greedy field-union bin packing and `Scalar`/`Map` (product-prefix case-insensitive)/`Field` (last finite value) contract multiplier resolver.
2. **CI-Gated `py-alfars/tests/test_lab_core.py`**:
   - Cross-checks live `alfars` against all `5` oracle families with explicit tolerances (`tol = 0.0` for truncation/permutation/bundle-ID exactness, `tol = 1e-10` for FDR/DSR/eigenvalue floats), plus regression tests for `0o600` `private_key.json`, `O_NOFOLLOW` symlink rejection, `FactorBoardServer` `Host` DNS-rebinding & Slowloris/EOF rejections, `AlfarsLab.run` removal, and `27` `__repr__` contracts.
3. **Offline Python CI Enrollment (`Makefile` & `.github/workflows/ci.yml`)**:
   - Enroll `tests/test_lab_core.py` alongside existing high-value offline suites not yet wired in CI: `tests/test_dataspec_pit_joins.py`, `tests/test_declarative_factor_warehouse.py`, `tests/test_factor_board_server.py`, `tests/test_batch_eval_and_reentrancy.py`, `tests/test_pipeline_regressions.py`, `tests/test_lab_workflow_regressions.py`, `tests/test_pit_universe_filtering.py`, `tests/test_intraday_bar_and_futures_contracts.py`, and `tests/test_strat_and_risk_contracts.py` (verifying every enrolled suite runs 100% offline with zero `.data/` lake dependencies).
