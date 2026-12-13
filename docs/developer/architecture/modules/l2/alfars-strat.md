# `alfars-strat` Architecture

> Layer: **L2 Pure-Compute Alpha Modeling Plane (`alfars-strat`)** · Governing ADR: [ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md) (**Implemented — Stages 1–3 Complete**)
> Scope: **Living architecture & implemented boundaries** — behavioral specifications live under [`specifications/`](../../../specifications/README.md) (`schedule-and-preprocess.md`, `linear-and-online.md`, `lgbm.md`) and algorithm design notes under [`algorithms/`](../../../algorithms/README.md) (`purged-walkforward-and-linear-solvers.md`, `online-experts-and-causality.md`, `bounded-block-lgbm-and-ffi.md`).

## Purpose & Responsibility Boundaries

- **Owns (Implemented — ADR-011)**:
  - Pure alpha-modeling error taxonomy and pipeline stage identifiers (`error`: `StratError`, `StratStage`) with zero internal module dependencies and zero storage/registry conflict variants.
  - Walk-forward and live-refit date scheduling (`schedule`: `FitMode`, `LiveRefitMode`, `resolve_walkforward_windows`, `build_walkforward_schedule`, `resolve_live_refit_train_window`, `walk_forward_windows`).
  - Borrowed-view feature preprocessing and purged target matrix construction (`preprocess`: zero-copy `FactorPanelView<'a>`, `FeatureTransformKind`, `ImputePolicy`, `transform_cs_row_in_place`, `transform_and_impute_cs_row`, parallel `prepare_feature_matrix` honoring caller `ThreadPool::install` budgets and delegating median quantiles to `alfars_expr::kernels::cs::sorted_quantile`, and `compute_fwd_ret_plane` consuming `alfars_expr::parser::LabelFwdNode`).
  - Stateless signal preview and live-row blending (`synthesis`: `PreviewMethod`, `MissingPolicy`, `preview`, `preview_ext`, `blend_live_rows`), accelerated in [ADR-025](../../../decisions/ADR-025-akshare-first-class-source-alpha-zoo-and-engine-perf.md) via Rayon date-parallel unit-stride contiguous `f64` blending and reused rank scratch (`10x–24x` speedup over serial synthesis and `2x–26x` over NumPy/SciPy).
  - Purged walk-forward regularized linear models and live scoring (`linear`: `LinearModelKind`, `LinearWfConfig`, `GramStats`, `PrefixGrams`, `LinearWindowFit`, `fit_linear_window`, `score_linear_live_row`, `post_zscore_plane`, plus `pub(crate)` internal solvers `purged_date_tscv_splits`, `solve_ridge_gram`, `solve_cd_gram`, `project_bounded_simplex`).
  - Strictly causal online expert stacking and live scoring (`online`: `OnlineExpertMethod::{parse, as_str}`, `OnlineLossKind::{parse, as_str}`, `OnlineExpertConfig`, `OnlineExpertOutput::summarize`, `LiveOnlineExpertOutcome`, `run_online_expert`, `live_weights_as_of`, `predict_online_live_row`, `score_online_expert_live_row`, `build_expert_planes`).
  - Native LightGBM hyperparameter resolution, C-API FFI bridge, and booster training/inference (`lgbm`: zero-I/O read-only `FeatureColumnSource` trait port; `lgbm::params` `LgbmTrainingDecl`, `NATIVE_LGBM_PACKAGE_VERSION`, `ResearchLgbmParams`, `native_lightgbm_parameters`, `is_multiclass_objective`, and monotone/JSON resolvers; `lgbm::ffi` sole audited `unsafe` RAII C-API bridge; `lgbm::booster` `FittedLgbmPredictor`, `NativeLgbmFit`, `ResearchLgbmFit`, `fit_predict_research`, `fit_native_lightgbm`, and pure model-bytes inference `predict_booster_bytes` — zero CR-082 warehouse dependencies).
- **Does NOT own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Physical disk I/O, scratch spill files, or checkpoint persistence** → owned by L1 `alfars-persistence` and orchestrated by L3 `alfars-lab` (disk-backed `FeatureColumns` and ignored real-lake `bounded_real.rs` witness tests move to L3 `alfars-lab` beside `strat_research_spill.rs`; `PersistenceStore` and hardcoded `"lab.strat.model.{series_fingerprint}"` checkpoints are removed from L2).
  - **L1 market-data panel storage or `alfars_data::legacy::*` types** → owned by L1 `alfars-data` (`alfars-strat` drops `alfars-data` completely from both prod and dev dependencies and exits `tools/policy.toml`'s `"alfars_data::legacy::research"` allowlist).
  - **L0b signal domain contracts & IDs** → owned by L0b `alfars-contracts` (pass-through `src/signal.rs` is deleted; callers import `SignalValues`, `StratId`, `SignalHealth`, `SignalMapping`, `SamplingSemantics`, `MappingShape`, and `SignConvention` directly from `alfars-contracts`).
  - **SHA-256 canonical hashing** → owned by L0a `alfars-core` (`Sha256Sink` / `Sha256Hex` replace direct `sha2`).
  - **Causal expression compilation & stateless CS row kernels** → owned by L2 `alfars-expr` (invoked via `alfars_expr::kernels::cs` and `alfars_expr::parser::LabelFwdNode`, never duplicated; `assign_percentiles` is deleted in favor of `standardize_row_in_place`).
  - **CR-082 warehouse carriers & legacy builtin contracts** → quarantined under policy-guarded `alfars_strat::legacy::factor_warehouse` with zero crate-root re-exports and zero `core → legacy` back-edges until L3 migration completes.
  - **Speculative runtime registries / fake polymorphism** → `ModelContract`, `ModelRegistry` (`RefCell` pub-sub), `NativeLightgbmModel`, `ModelFitInput`, and `ModelPredictInput` are deleted directly.
  - **Reserved for Future ADRs (explicitly out of ADR-011 scope)**:
    - `alfars-lab` `ml_bundle.rs` CS transforms / `acklam_norm_inv` (future `alfars-lab` cleanup → L0 `alfars-finmath` + L2 `alfars-expr`).
    - `alfars-lab` `research_opt.rs::transform_alpha` (future `alfars-book` / `alfars-lab` ADR).
    - `project_bounded_simplex` duplication across `alfars-book ⊥ alfars-strat` (future `alfars-book` ADR → candidate L0 `alfars-finmath` lift).
    - `label_evidence.rs` & `strat_factor_benchmarks.rs` (future `alfars-diag` / `alfars-lab` ADR).

## Baseline vs. Implemented Architecture (ADR-011)

> **Status**: `ADR-011` is **Implemented (Stages 1–3 Complete)**. The left column records the pre-ADR-011 baseline; the right column records the verified post-Stage-3 state of `crates/alfars-strat`.

| Dimension | Pre-ADR-011 Baseline (Verified) | Implemented Architecture (ADR-011 — Stages 1–3 Complete) |
|---|---|---|
| **Crate Footprint & Layout** | `26` `src/` files / **`12,531 LOC`** (`8,800` prod + `3,731` test) + `3` `tests/*.rs` (`996 LOC`) = **`13,527 LOC`**; `1` `mod.rs` (`src/model/mod.rs`), `1` glob export (`pub use factor_warehouse::*;`), `3` `#[path]` attributes (`ref.rs`, `bounded_real.rs`, `alignment_tests.rs`). | **`14` `src/` files** / **`11,035 LOC`** (**`7,542` prod** + `3,493` unit-test) + `1` `tests/public_api_contract.rs` (`173 LOC`) = **`11,208 LOC`** (**-2,319 total / -1,258 prod LOC** net after absorbing ~1,150 LOC of 6 pure L2 primitives from `alfars-lab`); **`0` `mod.rs`**, **`0` `pub use *`**, **`0` `#[path]`**. |
| **Internal Module Graph** | **11 of 21** prod leaf modules trapped in **1 giant SCC** (**8 mutual cycles**, **209–379 elementary cycles**). | **Strict acyclic 7-domain core DAG (`0` cycles)**: `error` ← `{schedule, preprocess, lgbm::params}`; `preprocess` ← `{synthesis, linear, online}`; `lgbm::params` ← `lgbm::ffi` ← `lgbm::booster`; `core` ← `legacy::factor_warehouse`. |
| **L1 Dependencies & Disk I/O** | Depends on both **`alfars-persistence`** (`ScratchDirectory`/`std::fs::File` in `columns.rs`, `PersistenceStore` in `native_lightgbm.rs`) and **`alfars-data`** (`PanelWire` in `synthesis.rs`, `alfars_data::legacy::research` in `factor_warehouse.rs` & `bounded_real.rs`); allowlisted in `alfars_data::legacy::research`. | **Zero L1 Production Dependencies** (`0` `alfars-persistence`, `0` `alfars-data` prod/dev, `0` legacy allowlists, `0` prod disk I/O, `0` `RefCell` pub-sub); joins `{alfars-risk, alfars-book, alfars-portfolio}`. |
| **Cargo Dependency Profile** | **`14` prod deps** (unused `chrono`/`rayon`; removable `alfars-persistence`, `alfars-data`, `ndarray`, `sha2`) + **`4` dev deps** (unused `approx`/`proptest`; removable `alfars-data[test-support]`, `tempfile`). | **`9` prod deps** (`alfars-core`, `alfars-contracts`, `alfars-expr`, `lightgbm3`, `lightgbm3-sys`, `nalgebra`, `rayon`, `serde`, `serde_json`) + **`0` dev deps** (`rayon` used strictly by parallel `prepare_feature_matrix`; `sha2` delegated to L0a `Sha256Sink`). |
| **Quarantine & Core Boundaries** | `factor_warehouse.rs` (`1,404` prod LOC) glob-exported at root; `signal.rs` pass-through; `ModelContract`/`ModelRegistry` fake polymorphism; `StratCommonLabel` couples to `StablePanelVersion`/`FactorLabelEvidence`. | `legacy::factor_warehouse` quarantined in `tools/policy.toml` (allowlist `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`, 0 root re-exports, 0 core back-edges, `legacy_forbid_inherent_impls`); `signal.rs` deleted (direct-cut to `alfars-contracts`); `StratCommonLabel` uses `label_panel_version_fingerprint: String` + `StratLabelEvidenceView<'a>`. |
| **Safety, Lints & Visibility** | Not in `[strict_lint_ratchet]`; `9` prod `.expect()`, `8` bare `#[allow]`, `3` prod `unreachable!`; `15` prod `unsafe` blocks in `model/gbdt_blocks.rs`; internal linear solvers over-exposed as `pub`. | Locked in **`[strict_lint_ratchet]` (7/7 lints, `6/21` crates)**; `#![deny(unsafe_code)]` at crate root with `unsafe` confined solely to `lgbm/ffi.rs` (`tools/policy.toml [unsafe_audit.allowed_files]`); `0` prod `.unwrap()`/`.expect()`/`unreachable!`/bare `#[allow]`; internal solvers `pub(crate)`. |
| **Offline CI, Oracles & Python Surface** | `alfars-strat --lib` (`74` tests) fails to compile (`Cargo.lock` path) & hits local lake (`alignment_tests.rs:38`), skipped in `Makefile`/CI; `walk_forward_oracle.py` missing; `test_af015`, `test_factor_warehouse.py`, and `test_strat_ranked_catalog.py` broken; 2 `.pyi` union omissions + 4 Python surface inconsistencies. | **`54` `--lib` + `1` contract Rust tests**, **`57` newly wired offline Strat Python contract tests**, and independent **`py-alfars/tests/oracles/walk_forward_oracle.py`** (**26** tests in `test_human_oracles.py`) green in `Makefile` & CI; 3-place Python surface unified (`OnlineExpertResult.dates` epoch-day `int` + `.date_strs`, `LinearSpec.fingerprint`, cleaned `StratPreview.to_factor`, `PyOnlineExpertResult` accepted in `conversions.rs`/`lab_backtest.rs`, `.pyi` unions complete). |

## Cross-Layer Seam: Zero-L1 Boundary (`alfars-strat` ↔ L0/L2/L3)

Under ADR-011, `alfars-strat` has **zero dependencies on L1 (`alfars-data` or `alfars-persistence`)**. All storage, spilling, panel loading, and checkpointing stay above `alfars-strat` in L3 `alfars-lab` and cross into L2 exclusively as borrowed slices, read-only trait ports, or in-memory value artifacts:

```text
[L3 Orchestration · alfars-lab]
  Owns PersistenceStore, disk-backed FeatureColumns (ScratchDirectory),
  PanelWire loading, FactorLabelEvidence, and LgbmArtifactSeries checkpoints.
        │
        │ Injects:
        │  • &dyn FeatureColumnSource (zero-I/O columnar feature feed for lgbm::ffi)
        │  • FactorPanelView<'a>      (zero-copy borrowed panel view for synthesis/preprocess)
        │  • Booster model bytes / &LgbmArtifactSeries (for core predict_booster_bytes / legacy predict_lgbm_window)
        │  • StratLabelEvidenceView<'a> + label_panel_version_fingerprint (for legacy StratCommonLabel)
        ▼
[L2 Pure-Compute Alpha Modeling Plane · alfars-strat (Zero L1 Prod Deps · Zero Disk IO)]
  error · schedule · preprocess · synthesis · linear · online · lgbm/{params, ffi, booster}
  (+ one-way quarantined legacy::factor_warehouse)
        │                               │                               │
        │ (kernels::cs · LabelFwdNode)  │ (SignalValues · StratId ·     │ (TradingDate · DateRange ·
        │                               │  MissingReason)               │  Sha256Sink · Sha256Hex)
        ▼                               ▼                               ▼
[L2 alfars-expr]               [L0b alfars-contracts]           [L0a alfars-core]
```

- **Causal feature vs. purged target boundary**: `alfars-expr` evaluates strictly causal feature expressions (`parse_checked_*`); `alfars-strat::preprocess::compute_fwd_ret_plane` consumes `alfars_expr::parser::LabelFwdNode` to compute explicitly purged non-causal forward-return training targets.
- **Zero L1 legacy allowlists**: Replacing `StablePanelVersion`/`FactorLabelEvidence` in `StratCommonLabel` and moving `bounded_real.rs` to `alfars-lab` removes `"alfars-strat"` from `tools/policy.toml`'s `"alfars_data::legacy::research"` allowlist completely.

## Implemented Core Topology (Rust 2024 Edition)

```mermaid
flowchart TB
    subgraph CORE["L2 Core · alfars-strat (Acyclic Rust 2024 DAG · Zero L1 Prod Deps · #![deny(unsafe_code)])"]
        err["error (StratError · StratStage · 0 Internal Deps)"]
        sched["schedule (FitMode · LiveRefitMode · Walk-Forward & Live-Refit Schedulers)"]
        prep["preprocess (FactorPanelView · CS Row Transform/Impute · Parallel prepare_feature_matrix · compute_fwd_ret_plane)"]
        synth["synthesis (PreviewMethod · MissingPolicy · preview · preview_ext · blend_live_rows)"]
        lin["linear (LinearModelKind · LinearWfConfig · GramStats · fit_linear_window · score_linear_live_row · pub(crate) Solvers)"]
        onl["online (OnlineExpertMethod · OnlineExpertConfig · run_online_expert · score_online_expert_live_row · build_expert_planes)"]

        subgraph LGBM["lgbm (Isolated lightgbm3 / lightgbm3-sys · FeatureColumnSource Trait · Zero CR-082 Deps)"]
            lg_p["lgbm::params (LgbmTrainingDecl · ResearchLgbmParams · Monotone & JSON Param Resolvers)"]
            lg_f["lgbm::ffi (Sole Audited unsafe File · RAII LightGBM C-API Bridge)"]
            lg_b["lgbm::booster (FittedLgbmPredictor · fit_native_lightgbm · fit_predict_research · predict_booster_bytes)"]
            lg_f --> lg_p
            lg_b --> lg_f
            lg_b --> lg_p
        end

        sched --> err
        prep --> err
        synth --> prep
        synth --> err
        lin --> prep
        lin --> err
        onl --> prep
        onl --> err
        lg_p --> err
        lg_f --> err
        lg_b --> err
    end

    subgraph LEGACY["alfars-strat::legacy (Policy-Quarantined · Allowlisted · Zero Core Back-Edges)"]
        leg_fw["legacy::factor_warehouse (CR-082 Carriers · StratTrainingBatch · LgbmArtifactSeries · train_native_lightgbm_series · predict_lgbm_window)"]
    end

    LEGACY --> CORE
```

```text
crates/alfars-strat/src/             # Implemented Rust 2024 Layout (14 files · 0 mod.rs · 0 pub use * · 0 #[path])
├── lib.rs                           # `#![deny(unsafe_code)]`, 7/7 strict lint ratchet, caller-backed exports, zero legacy root re-exports
├── error.rs                         # [Leaf · 0 internal deps] `StratError` (pruned) + `StratStage`
├── schedule.rs                      # [Leaf → error] `FitMode`, `LiveRefitMode`, walk-forward & live-refit date schedulers
├── preprocess.rs                    # [Leaf → error] `FactorPanelView<'a>`, `FeatureTransformKind`, `ImputePolicy`, CS row transforms, parallel `prepare_feature_matrix`, `compute_fwd_ret_plane`
├── synthesis.rs                     # [→ {preprocess, error}] `PreviewMethod`, `MissingPolicy`, `preview`, `preview_ext`, `blend_live_rows`
├── linear.rs                        # [→ {preprocess, error}] `LinearModelKind`, `LinearWfConfig`, `GramStats`, `PrefixGrams`, `LinearWindowFit`, `fit_linear_window`, `score_linear_live_row`, `post_zscore_plane`, `pub(crate)` solvers
├── online.rs                        # [→ {preprocess, error}] `OnlineExpertMethod` (+ parse/as_str), `OnlineLossKind` (+ parse/as_str), `OnlineExpertConfig`, `OnlineExpertOutput` (+ summarize), `LiveOnlineExpertOutcome`, `run_online_expert`, `live_weights_as_of`, `predict_online_live_row`, `score_online_expert_live_row`, `build_expert_planes`
├── lgbm.rs                          # [→ error] `FeatureColumnSource` zero-I/O read-only trait port + LightGBM submodule façade
├── lgbm/
│   ├── params.rs                    #   [→ error] `LgbmTrainingDecl`, `NATIVE_LGBM_PACKAGE_VERSION`, `ResearchLgbmParams`, `native_lightgbm_parameters`, `is_multiclass_objective`, monotone & JSON param resolvers (zero CR-082 deps)
│   ├── ffi.rs                       #   [→ {params, error}] Sole `unsafe` file (`#![allow(unsafe_code, reason = "...")]`), RAII LightGBM C-API bridge, `fit_native_columns`, `training_allocation`
│   └── booster.rs                   #   [→ {params, ffi, error}] `FittedLgbmPredictor`, `NativeLgbmFit`, `ResearchLgbmFit`, `fit_predict_research`, `fit_native_lightgbm`, `predict_booster_bytes` (zero CR-082 deps)
├── legacy.rs                        # [Quarantine] Policy-guarded sink; zero core back-edges; zero inherent impls on core types
└── legacy/
    └── factor_warehouse.rs          #   CR-082 warehouse carriers (`StratTrainingBatch`, `LgbmWindowArtifact`, `LgbmArtifactSeries`, `StratCommonLabel`, ...), pure adapters `train_native_lightgbm_series` & `predict_lgbm_window` (delegating to core `lgbm::booster`), `synthesize_owner_builtin`, `LegacyStratContract`, `MissingHandling`, `ModelVersion`, `WeightVersion`, slimmed 4-variant `BuiltinMethod`/`SynthesisMethod`
```

### Internal Acyclic Dependency Rules

- **Strict Core DAG (`0` cycles)**:
  - `error` has **0 internal dependencies** (pure leaf; moving `StratStage` here eliminates the baseline `error <-> factor_warehouse` cycle).
  - `schedule` → `error`; `preprocess` → `error`; `lgbm::params` → `error`.
  - `synthesis` → `{preprocess, error}`; `linear` → `{preprocess, error}`; `online` → `{preprocess, error}`.
  - `lgbm::ffi` → `{lgbm::params, error}`; `lgbm::booster` → `{lgbm::params, lgbm::ffi, error}`.
  - **Peer orthogonality**: `schedule ⊥ {preprocess, synthesis, linear, online, lgbm}` and `synthesis ⊥ linear ⊥ online ⊥ lgbm`.
- **One-Way Legacy Isolation**:
  - `legacy::factor_warehouse` → Core domains only. No core module may import `crate::legacy::*`.
  - `legacy/` is mechanically forbidden from defining inherent `impl` blocks on core `alfars-strat` types via `tools/policy.toml [architecture.legacy_forbid_inherent_impls]`.

## Core Module Boundaries & Visibility

| Module | Owns | Strictly Forbidden |
|---|---|---|
| **`error`** | `StratError` (recoverable contract, input, model, validation, and resource-limit errors) and `StratStage` | `DegradedFit`, `ModelRegistrationConflict`, `std::io::Error` disk storage errors, L3 registry errors |
| **`schedule`** | `FitMode`, `LiveRefitMode`, `resolve_walkforward_windows`, `build_walkforward_schedule`, `resolve_live_refit_train_window`, `walk_forward_windows` | Model fitting, panel data access, wall-clock or OS I/O |
| **`preprocess`** | `FactorPanelView<'a>`, `FeatureTransformKind`, `ImputePolicy`, `transform_cs_row_in_place`, `transform_and_impute_cs_row`, parallel `prepare_feature_matrix` (`rayon` + `alfars_expr::kernels::cs::sorted_quantile`), `compute_fwd_ret_plane` (`alfars_expr::parser::LabelFwdNode`) | `alfars_data::PanelWire`, hand-rolled duplicate median/percentile implementations, disk spilling |
| **`synthesis`** | `PreviewMethod`, `MissingPolicy`, `preview`, `preview_ext`, `blend_live_rows` | Legacy `FactorValue` synthesis paths, duplicate `assign_percentiles`, `ndarray`, `sha2`, `alfars-data` imports |
| **`linear`** | `LinearModelKind`, `LinearWfConfig`, `GramStats`, `PrefixGrams`, `LinearWindowFit`, `fit_linear_window`, `score_linear_live_row`, `post_zscore_plane`; `pub(crate)` internal solvers (`purged_date_tscv_splits`, `solve_ridge_gram`, `solve_cd_gram`, `project_bounded_simplex`) | Exposing internal solvers as `pub`, dead `model/linear.rs` duplicate linear model, `ndarray` |
| **`online`** | `OnlineExpertMethod` (`parse`, `as_str`), `OnlineLossKind` (`parse`, `as_str`), `OnlineExpertConfig`, `OnlineExpertOutput` (`summarize`), `LiveOnlineExpertOutcome`, `run_online_expert`, `live_weights_as_of`, `predict_online_live_row`, `score_online_expert_live_row`, `build_expert_planes` | Dead `online.rs` (`InitWeights`/`MwuConfig`/`MwuLoss`), look-ahead updates violating `s + purge_gap <= t` |
| **`lgbm`** (`params`, `ffi`, `booster`) | Zero-I/O `FeatureColumnSource` trait; `LgbmTrainingDecl`, `NATIVE_LGBM_PACKAGE_VERSION`, `ResearchLgbmParams`, `native_lightgbm_parameters`, `is_multiclass_objective`, monotone & JSON param resolvers (`params`); sole audited `unsafe` RAII LightGBM C-API bridge (`ffi`); `FittedLgbmPredictor`, `NativeLgbmFit`, `ResearchLgbmFit`, `fit_predict_research`, `fit_native_lightgbm`, pure model-bytes `predict_booster_bytes` (`booster`) | `alfars-persistence`, `ScratchDirectory`, `PersistenceStore`, `std::fs::File`, `ModelContract`/`ModelRegistry` `RefCell` pub-sub, CR-082 warehouse types (`StratTrainingBatch`, `LgbmWindowArtifact`, `LgbmArtifactSeries`, `StratResourcePlan`, `StratTrainingLayout`, `StratCommonLabelMissingReason`, `FactorReleaseId`), `unsafe` outside `lgbm/ffi.rs` |

## Policy-Quarantined `legacy/` Boundary & L0b Direct-Cut

### L0b Direct-Cut (`alfars-contracts`)

- Delete pass-through `crates/alfars-strat/src/signal.rs`.
- Migrate all downstream callers (`alfars-diag`, `alfars-lab`, `alfars-py`) to import `SignalValues`, `StratId`, `SignalHealth`, `SignalMapping`, `SamplingSemantics`, `MappingShape`, and `SignConvention` directly from L0b `alfars-contracts`.

### Quarantined Submodule (`tools/policy.toml [architecture.legacy_quarantine]`)

| Legacy Submodule | Quarantined Responsibility | Zero-Duplication & Policy Rules | Exit Direction |
|---|---|---|---|
| `legacy::factor_warehouse` | CR-082 warehouse carriers (`factor_warehouse.rs` incl. `StratTrainingBatch`, `LgbmWindowArtifact`, `LgbmArtifactSeries`, `StratResourcePlan`, `StratTrainingLayout`, `StratCommonLabelMissingReason`, decoupled `StratCommonLabel`), pure value-returning adapters `train_native_lightgbm_series` (delegating to `lgbm::booster::fit_native_lightgbm`) and `predict_lgbm_window` (delegating to `lgbm::booster::predict_booster_bytes`), `synthesize_owner_builtin`, `LegacyStratContract`, `MissingHandling`, `ModelVersion`, `WeightVersion`, slimmed 4-variant `BuiltinMethod`/`SynthesisMethod` | Allowlist strictly `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`; zero crate-root `pub use`; zero `core → legacy` back-edges; `legacy_forbid_inherent_impls` protecting core types; zero `alfars-data` imports; zero duplicate GBDT compute logic | Retire or relocate into L3 `alfars-warehouse` / `alfars-lab` |

Pure LightGBM configuration and matrix fit/predict primitives (`LgbmTrainingDecl`, `NATIVE_LGBM_PACKAGE_VERSION`, `ResearchLgbmParams`, `FittedLgbmPredictor`, `NativeLgbmFit`, `ResearchLgbmFit`, `fit_predict_research`, `fit_native_lightgbm`, `predict_booster_bytes`) remain in core `lgbm` and `StratStage` remains in core `error` with zero CR-082 warehouse dependencies, eliminating any `core → legacy` back-edge while ensuring active research paths never import `alfars_strat::legacy::*`.

## Cross-Workspace Primitive Absorption (Replace-Don't-Append)

Six pure L2 alpha-modeling primitives (`~1,150 LOC`) are absorbed vertically from L3 `alfars-lab` in Stage 2a, deleting the original L3 copies in the same stage:

| # | Absorbed Capability | Replaced Location in L3 `alfars-lab` | Target Module in `alfars-strat` |
|---|---|---|---|
| **1** | **Walk-Forward & Live-Refit Schedulers** (`~351 LOC`) | Date-window & live-refit schedule helpers | `schedule` (`FitMode`, `LiveRefitMode`, `resolve_walkforward_windows`, `build_walkforward_schedule`, `resolve_live_refit_train_window`, `walk_forward_windows`) |
| **2** | **Single-Row Live Scoring & Blending** (`~290 LOC`) | Live row linear/online inference & blend loops | `linear::score_linear_live_row`, `online::{LiveOnlineExpertOutcome, score_online_expert_live_row}`, `synthesis::blend_live_rows` |
| **3** | **Feature Packing, Gram Loop & Expert Planes** (`~230 LOC`) | Parallel matrix packing (with hand-rolled median), per-date `GramStats` loop, expert plane builders | `preprocess::prepare_feature_matrix` (`rayon` + `alfars_expr::kernels::cs::sorted_quantile`), `linear` per-date `GramStats` loop, `online::build_expert_planes` |
| **4** | **LightGBM Monotone & JSON Param Resolvers** (`~165 LOC`) | Monotone-constraint parsing & JSON param conversion helpers | `lgbm::params` (`resolve_lgbm_monotone_constraints`, `parse_monotone_from_json_value`, `monotone_to_json_value`, `json_lgbm_params_to_string_map`) |
| **5** | **Online-Expert Parse/Format & Summaries** (`~76 LOC`) | Enum string parsing/formatting & summary metrics | `online` (`OnlineExpertMethod::{parse, as_str}`, `OnlineLossKind::{parse, as_str}`, `OnlineExpertOutput::summarize`) |
| **6** | **Purged Forward-Return Target Matrix** (`~39 LOC`) | Forward-return target construction over `LabelFwdNode` | `preprocess::compute_fwd_ret_plane` (consuming `alfars_expr::parser::LabelFwdNode`) |

## Dependency Isolation, Disposition & Safety/CI Target Lockdown

### Dependency Profile (Current Baseline vs. Target ADR-011)

| Dependency Group | Current Baseline | Target ADR-011 |
|---|---|---|
| **L1 Physical Plane Deps** | `alfars-persistence`, `alfars-data` (+ dev `alfars-data[test-support]`), allowlisted in `alfars_data::legacy::research` | **Both removed completely (`0` L1 deps, `0` legacy allowlists, `0` prod disk I/O)** |
| **Unused / Redundant Prod Deps** | `chrono` (unused), `ndarray` (legacy synthesis), `sha2` (direct hashing) | **All 3 removed** (`sha2` replaced by L0a `Sha256Sink` / `Sha256Hex`) |
| **Retained Parallel & Math Deps** | `nalgebra`, `rayon` (unused at baseline), `serde`, `serde_json` | `nalgebra`, `rayon` (solely for parallel `prepare_feature_matrix` honoring caller `ThreadPool::install`), `serde`, `serde_json` |
| **Isolated Heavy C++ ML Deps** | `lightgbm3`, `lightgbm3-sys` (required; confined to `model/gbdt*.rs`) | `lightgbm3`, `lightgbm3-sys` (required — no cross-crate feature churn yet; 100% confined to `lgbm/{params, booster, ffi}.rs`) |
| **Dev Dependencies** | `alfars-data[test-support]`, `approx` (unused), `proptest` (unused), `tempfile` | **`0` dev dependencies** (all 4 removed; pure deterministic offline unit tests) |
| **Permitted Workspace Prod Deps** | `alfars-core`, `alfars-contracts`, `alfars-expr`, `alfars-data`, `alfars-persistence` | **`alfars-core`, `alfars-contracts`, `alfars-expr` only** (**9 total prod deps**, **0 dev deps**) |

### Module & Item Disposition Summary

| Category | Modules / Items | Planned Action |
|---|---|---|
| **Direct Delete (`~2,250+` prod LOC)** | `stream.rs` (`208`), `model/linear.rs` (`226`), `online.rs` (`42`), `WeightLedger` (`~103`), `SynthesisParamVersion` (`5`), `StratContract::{fit, combine, stream, resolve_missing}` (`153`), legacy `FactorValue` synthesis paths in `synthesis.rs` (`~1,490`, incl. 7 unused `BuiltinMethod` variants & duplicate `RidgeAccum`/`PcaAccum`/`IcAccum`), `ModelContract` (`65`), `ModelRegistry` (`178`), `NativeLightgbmModel`, `ModelStreaming`/`ModelFitInput`/`ModelPredictInput`, `StratError::{DegradedFit, ModelRegistrationConflict}`, duplicate `assign_percentiles`, pass-through `signal.rs` | Delete directly (zero external callers or fake polymorphism / pass-through) |
| **Move to L3 `alfars-lab`** | Disk-backed `FeatureColumns` (`ScratchDirectory` + `std::fs::File`) and ignored real-lake `bounded_real.rs` witness tests | Relocate beside `strat_research_spill.rs`; L2 consumes `&dyn FeatureColumnSource` |
| **Direct-Cut to L0b** | `SignalValues`, `StratId`, `SignalHealth`, `SignalMapping`, `SamplingSemantics`, `MappingShape`, `SignConvention` | Callers import directly from `alfars-contracts` |
| **Quarantine (`legacy/`)** | `legacy::factor_warehouse` (CR-082 carriers incl. `StratTrainingBatch`, `LgbmWindowArtifact`, `LgbmArtifactSeries`, `synthesize_owner_builtin`, `LegacyStratContract`, `MissingHandling`, `ModelVersion`, `WeightVersion`, 4-variant `BuiltinMethod`/`SynthesisMethod`, decoupled `StratCommonLabel`, plus pure delegating adapters `train_native_lightgbm_series` & `predict_lgbm_window`) | Policy-guarded allowlist `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]` + `legacy_forbid_inherent_impls` in `tools/policy.toml`; zero `core → legacy` back-edges |
| **Core 7-Domain DAG + 6 Absorptions** | `error`, `schedule`, `preprocess`, `synthesis`, `linear`, `online`, `lgbm/{params, ffi, booster}` | Acyclic Rust 2024 tree (`0` `mod.rs`, `0` `pub use *`, `0` `#[path]`), absorb 6 L2 primitives from `alfars-lab`, internal linear solvers `pub(crate)` |

### Safety Ratchet, Independent Oracle & Surface Lockdown (Verified)

1. **Crate-root unsafe & strict lint ratchet**: `#![deny(unsafe_code)]` at crate root, `#![allow(unsafe_code, reason = "...")]` exclusively on `lgbm/ffi.rs` (moving the `tools/policy.toml [unsafe_audit.allowed_files]` entry from `model/gbdt_blocks.rs` to `lgbm/ffi.rs`), eliminate all `9` prod `.expect()`, `8` bare `#[allow]`, and `3` prod `unreachable!`, and register `crates/alfars-strat/src/lib.rs` in `tools/policy.toml [strict_lint_ratchet]` (**7/7 lints**, 6th workspace crate).
2. **Offline Rust & Python CI coverage**: Fix stale `Cargo.lock` path and local-lake `alignment_tests.rs`, fold duplicate `tests/*.rs` suites into `--lib`, repair `test_strat_synthesis_v1.py::test_af015`, `test_factor_warehouse.py` (3 pre-ADR-005 paths), and `test_strat_ranked_catalog.py:142`, and wire `cargo test -p alfars-strat --lib` plus offline Strat Python tests into `Makefile` and `.github/workflows/ci.yml`.
3. **Independent pure-Python reference oracle**: Author `py-alfars/tests/oracles/walk_forward_oracle.py` (zero `alfars` imports, NumPy/SciPy reference for `linear_wf` and `online_expert`) and gate it in `test_human_oracles.py` / CI.
4. **Pre-release Python surface unification (three-place sync)**: Unify `OnlineExpertResult.dates` → `list[int]` epoch days + `.date_strs`, add `LinearSpec.fingerprint`, fix `StratPreview.to_factor(include_fitted)`, accept `PyOnlineExpertResult` in `conversions.rs` & `lab_backtest.rs`, and add the 2 missing `.pyi` unions (`Pipeline.models` + `OnlineExpertSpec`; `OptNS.{backtest, optimize}` + `OnlineExpertResult`).

## Completed Migration Sequence (Stages 1a–3)

Full stage entry/exit criteria live in [ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md#staged-migration-plan):

1. **Stage 1a**: Prune ~2,250+ prod LOC of dead code, delete `signal.rs` & direct-cut L0b imports, delete `assign_percentiles` & direct `sha2`, drop `chrono`/`ndarray`/`sha2`, and revive offline `alfars-strat --lib`.
2. **Stage 1b**: Invert `FeatureColumnSource` & move disk `FeatureColumns` + `bounded_real.rs` to `alfars-lab`, dissolve `ModelContract`/`ModelRegistry`/`NativeLightgbmModel` into core `lgbm::booster::predict_booster_bytes` + thin `legacy::factor_warehouse::predict_lgbm_window` adapter (keeping `StratTrainingBatch`/`LgbmWindowArtifact`/`LgbmArtifactSeries`/`train_native_lightgbm_series` in `legacy::factor_warehouse` delegating to core `lgbm::booster`), decouple `preview` (`FactorPanelView<'a>`) & `StratCommonLabel` (`StratLabelEvidenceView<'a>` + fingerprint string), drop `alfars-persistence` & `alfars-data` + all 4 dev-deps, exit `alfars_data::legacy::research`, quarantine `legacy::factor_warehouse`, and restructure into the acyclic 7-domain Rust 2024 DAG (`lgbm/ffi.rs` sole `unsafe` file).
3. **Stage 2a**: Vertically absorb all 6 pure L2 modeling primitives (~1,150 LOC) from `alfars-lab` (Replace-Don't-Append).
4. **Stage 2b**: Demote internal linear solvers to `pub(crate)`, deduplicate `tests/*.rs` into `--lib`, zero out `.expect()`/bare `#[allow]`/`unreachable!`, and lock `alfars-strat` into `[strict_lint_ratchet]` (7/7, 6th crate).
5. **Stage 3**: Unify Python surface (3-place sync), deliver `walk_forward_oracle.py`, repair & wire offline Rust `--lib` and Strat Python tests into `Makefile`/CI, and close out living docs and user guides.

## Architectural Invariants

- **Strict Acyclic Core DAG & Rust 2024 Layout**: `error` ← `{schedule, preprocess, lgbm::params}`; `preprocess` ← `{synthesis, linear, online}`; `lgbm::params` ← `lgbm::ffi` ← `lgbm::booster`; `schedule ⊥ {preprocess, synthesis, linear, online, lgbm}`; `synthesis ⊥ linear ⊥ online ⊥ lgbm`; zero `core → legacy/` back-edges; `0` `mod.rs`, `0` `pub use *`, `0` `#[path]`.
- **Zero L1 Production Dependencies & Zero Disk I/O**: `alfars-strat` depends strictly on `alfars-core`, `alfars-contracts`, and `alfars-expr` — zero `alfars-data`, zero `alfars-persistence`, zero `alfars_data::legacy::*` allowlists, zero production `std::fs`/`std::io`, and zero `RefCell` pub-sub state.
- **Localized LightGBM C-API Isolation**: `lightgbm3` / `lightgbm3-sys` stay confined 100% to `lgbm/{params, booster, ffi}.rs`, with `unsafe` permitted solely inside audited `lgbm/ffi.rs` under crate-root `#![deny(unsafe_code)]`.
- **Strict PIT Causality & Purged Targets**: Walk-forward training windows and online expert updates (`s + purge_gap <= t`) enforce truncation invariance (`audit_truncation(..., tol=0.0)`); non-causal forward-return targets enter solely through `preprocess::compute_fwd_ret_plane` over `alfars_expr::parser::LabelFwdNode`.
- **One-Way Policy-Guarded Quarantine**: `legacy::factor_warehouse` is allowlist-locked (`["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`), excluded from crate-root re-exports, and prohibited from inherent `impl` blocks on core types.
- **Panic-Safe, Oracle-Verified & CI-Gated**: Locked in `tools/policy.toml [strict_lint_ratchet]` (7/7), zero production `.unwrap()`/`.expect()`/`unreachable!`/bare `#[allow]`, zero direct `sha2`, independently verified by `walk_forward_oracle.py`, and running offline in `Makefile` & CI.
