# ADR-011: First-Principles L2 Pure-Compute Alpha Modeling Plane (`alfars-strat`) Decomposition, Zero-L1 Decoupling & Legacy Quarantine

Status: Accepted / Implemented (Stages 1–3 Complete — amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md), and [ADR-007](ADR-007-l0-core-contracts-decomposition.md); coordinates with [ADR-008](ADR-008-l1-data-plane-decomposition.md), [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md), and [ADR-010](ADR-010-l2-pure-compute-expression-plane-decomposition.md))

## Problem

With L0 decomposed into three strict crates ([ADR-007](ADR-007-l0-core-contracts-decomposition.md)), L1 split into two bidirectionally independent planes (`alfars-data` under [ADR-008](ADR-008-l1-data-plane-decomposition.md) and `alfars-persistence` under [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md)), and L2 Depth-0 `alfars-expr` decomposed into a pure-compute expression plane ([ADR-010](ADR-010-l2-pure-compute-expression-plane-decomposition.md)), refactoring advances along Route B (`alfars-expr → alfars-strat → alfars-risk → alfars-book → alfars-portfolio → alfars-executor → alfars-diag`) to Depth-1 **`crates/alfars-strat`**.

A first-principles baseline audit of `crates/alfars-strat` (**26 `src/` files / 12,531 LOC** comprising `8,800` production + `3,731` unit-test LOC, plus **3 `tests/*.rs` files / 996 LOC** = **13,527 Rust LOC**; `1` `mod.rs` at `src/model/mod.rs`, `1` glob re-export `pub use factor_warehouse::*;`, and `3` `#[path]` attributes for `ref.rs`, `bounded_real.rs`, and `alignment_tests.rs`) exposes five structural defects:

1. **Severe internal dependency cycle collapse**:
   - **11 of 21 production leaf modules** are trapped in **1 giant strongly connected component (SCC)** containing **8 mutual cycles** and **209–379 elementary cycles** (interleaving `error`, `factor_warehouse`, `contract`, `method`, `synthesis`, `stream`, `weight`, `version`, and `model/*`).
2. **L2 purity violations — physical disk I/O, L1 `alfars-persistence`/`alfars-data` coupling & fake polymorphism**:
   - Two production files couple an L2 compute crate directly to L1 `alfars-persistence` and raw OS disk I/O:
     - `src/model/columns.rs` owns disk-spilled `FeatureColumns` built on `alfars_persistence::ScratchDirectory` and `std::fs::File`.
     - `src/model/native_lightgbm.rs` holds a `PersistenceStore` and hardcodes an L3 checkpoint key (`"lab.strat.model.{series_fingerprint}"`), even though its sole caller (`alfars-lab/src/strat_run.rs`) already owns `PersistenceStore` and loads `LgbmArtifactSeries` directly.
   - `ModelContract` (`65 LOC`) and `ModelRegistry` (`178 LOC`, a `RefCell`-based pub-sub registry with **7 zero-caller methods**) exist solely to wrap `NativeLightgbmModel`, whose `fit()` method unconditionally fails.
   - `src/factor_warehouse.rs` (`1,404 prod LOC`) pulls `alfars-data` (`alfars_data::legacy::research::{StablePanelVersion, FactorLabelEvidence}`) and direct `sha2`. Consequently, `tools/policy.toml` allowlists `"alfars-strat"` under `"alfars_data::legacy::research"` solely for `StratCommonLabel` and ignored real-lake test `src/model/bounded_real.rs`. Meanwhile `preview`/`preview_ext` accepts `&alfars_data::PanelWire` instead of a borrowed slice view, and pass-through `src/signal.rs` re-exports L0b `alfars-contracts` signal types.
3. **~2,250+ production LOC of zero-caller dead code & dependency bloat**:
   - Zero external production callers reference `stream.rs` (`208 LOC`), `model/linear.rs` (`226 LOC`), `online.rs` (`42 LOC`), `WeightLedger` (`~103 LOC`), `SynthesisParamVersion` (`5 LOC`), `StratContract::{fit, combine, stream, resolve_missing}` (`153 LOC`), legacy `FactorValue` synthesis paths in `synthesis.rs` (`~1,490 LOC`, including 7 of 11 unused `BuiltinMethod` variants and duplicate `RidgeAccum`/`PcaAccum`/`IcAccum`), `ModelStreaming`/`ModelFitInput`, `StratError::{DegradedFit, ModelRegistrationConflict}`, and duplicate `assign_percentiles` (superseded by `alfars_expr::kernels::cs::standardize_row_in_place`).
   - `crates/alfars-strat/Cargo.toml` carries **14 production dependencies** (including unused `chrono` and `rayon`, plus removable `alfars-persistence`, `alfars-data`, `ndarray`, and `sha2`) and **4 dev dependencies** (unused `approx` and `proptest`, plus removable `alfars-data[test-support]` and `tempfile`).
   - An exhaustive audit of all **45 existing workspace `legacy/` files** (`57,650 LOC` across `alfars-contracts`, `alfars-data`, `alfars-persistence`, and `alfars-expr`) confirmed that **0 LOC** belong in `alfars-strat` and **0 files** are exclusively `alfars-strat`-only domino-deletions.
4. **Cross-workspace fragmentation of pure L2 alpha-modeling primitives inside L3 `alfars-lab`**:
   - Six pure, in-memory L2 modeling primitives (**~1,150 LOC**) live inside L3 `alfars-lab` instead of `alfars-strat`: walk-forward and live-refit date schedulers (`~351 LOC`), single-row live scoring and blending kernels (`~290 LOC`), parallel feature matrix packing / per-date Gram accumulation / expert plane builders (`~230 LOC`, including a hand-rolled median duplicating `alfars_expr::kernels::cs::sorted_quantile`), LightGBM monotone-constraint and JSON hyperparameter resolvers (`~165 LOC`), online-expert enum parse/format and summary metrics (`~76 LOC`), and the pure purged forward-return target plane kernel (`compute_fwd_ret_plane`, `~39 LOC`).
5. **Lint debt, broken offline `--lib` CI coverage, missing independent oracle & pre-release Python surface drift**:
   - Although all **15 production `unsafe` blocks** are already cleanly confined to `src/model/gbdt_blocks.rs` (LightGBM C-API FFI RAII handles, allowlisted in `tools/policy.toml`), `alfars-strat` is omitted from `[strict_lint_ratchet]`, carries **9 production `.expect()`**, **8 bare `#[allow(...)]`** without `reason`, and **3 production `unreachable!`**, and over-exposes internal solvers (`purged_date_tscv_splits`, `solve_ridge_gram`, `solve_cd_gram`, `project_bounded_simplex`).
   - `cargo test -p alfars-strat --lib` (`74` tests) fails to compile (`src/model/gbdt.rs:1114` `include_str!(.../Cargo.lock)` stale path) and `alignment_tests.rs:38` hits a local TuShare lake unignored, forcing `Makefile` and CI to omit `alfars-strat --lib`; meanwhile the 3 integration test files (`tests/*.rs`) duplicate inline unit tests.
   - On the Python verification and API surface: `py-alfars/tests/test_strat_synthesis_v1.py::test_af015` fails due to AF-057 canonical symbol ordering; `test_factor_warehouse.py` carries 3 pre-ADR-005 source paths; `test_strat_ranked_catalog.py:142` has a broken import; `walk_forward_oracle.py` cited in [`engineering-workflow.md`](../architecture/engineering-workflow.md) does not yet exist; and the Python surface has **2 `.pyi` union omissions** plus **4 inconsistencies** (`OnlineExpertResult.dates` returning strings rather than epoch-day `int`, missing `LinearSpec.fingerprint`, silently ignored `StratPreview.to_factor(include_fitted)` parameter, and `conversions.rs`/`lab_backtest.rs` rejecting `PyOnlineExpertResult`).

## Decision

Decompose L2 `alfars-strat` into a **pure, deterministic, zero-L1-dependency, I/O-free Alpha Modeling Engine** organized as an acyclic 7-domain Rust 2024 DAG (`error` ← `{schedule, preprocess, lgbm}`; `preprocess` ← `{synthesis, linear, online}`; `core` ← `legacy::factor_warehouse`), joining `{alfars-risk, alfars-book, alfars-portfolio}` as a **Zero L1 Production Dependencies** L2 crate while isolating LightGBM C-API FFI strictly inside `lgbm/ffi.rs`, absorbing six pure modeling primitives from L3 `alfars-lab`, locking the 7/7 strict lint ratchet, restoring full offline `--lib` & Python CI coverage with an independent mathematical oracle, and unifying the pre-release Python surface.

### 1. Zero `alfars-persistence`, Zero Disk I/O & Dissolution of Fake Polymorphism (Q1)

- **Invert feature-column I/O via a pure trait port (`FeatureColumnSource`)**:
  - Define a zero-I/O, read-only trait `FeatureColumnSource` in `alfars-strat::lgbm`, consumed directly by `lgbm/ffi.rs` (`&dyn FeatureColumnSource` or generic `C: FeatureColumnSource`).
  - Move disk-backed `FeatureColumns` (currently built on `ScratchDirectory` and `std::fs::File`) and the ignored real-lake witness tests in `src/model/bounded_real.rs` up to L3 `alfars-lab` beside `strat_research_spill.rs`.
- **Dissolve `ModelContract` / `ModelRegistry` / `NativeLightgbmModel`**:
  - Delete `ModelContract`, `ModelRegistry` (`RefCell` pub-sub), `NativeLightgbmModel`, `ModelFitInput`, and `ModelPredictInput`.
  - Provide pure model-bytes inference `predict_booster_bytes` in core `alfars-strat::lgbm::booster` together with a pure, value-returning CR-082 adapter `legacy::factor_warehouse::predict_lgbm_window(&LgbmArtifactSeries, ordinal, ...)` delegating directly to `predict_booster_bytes`; its sole caller (`alfars-lab/src/strat_run.rs`) passes its already-loaded `LgbmArtifactSeries` and retains lightweight version state directly without L2 checkpoint side effects.
- **Outcome**: `alfars-strat` removes `alfars-persistence` 100%, retains **0 production `std::fs`/`std::io`** calls, and eliminates all `RefCell` pub-sub state from L2.

### 2. Complete Zero-L1 Decoupling (`0 alfars-data`, `0` Legacy Allowlists) & CR-082 Quarantine (Q2 & Q5)

- **Decouple `preview` / `preview_ext` and delete pass-through `src/signal.rs`**:
  - Replace `&alfars_data::PanelWire` inputs on `preview` and `preview_ext` with a zero-copy borrowed `FactorPanelView<'a>` in `alfars-strat::preprocess`.
  - Delete pass-through `src/signal.rs` and migrate downstream crates (`alfars-diag`, `alfars-lab`, `alfars-py`) to import L0b types (`SignalValues`, `StratId`, `SignalHealth`, `SignalMapping`, `SamplingSemantics`, `MappingShape`, `SignConvention`) directly from `alfars-contracts`.
- **Decouple CR-082 `StratCommonLabel` from `alfars_data::legacy::research`**:
  - Replace `StratCommonLabel.label_panel_version: StablePanelVersion` with `label_panel_version_fingerprint: String`.
  - Replace `StratCommonLabel::derive`'s `FactorLabelEvidence` parameter with a pure borrowed `StratLabelEvidenceView<'a>`, adapted at the sole production caller (`alfars-lab/src/strat_run.rs:554`) and updated in the unit fixture (`alfars-diag/src/strat.rs:350`).
  - **Outcome**: `crates/alfars-strat/Cargo.toml` drops `alfars-data` completely (production and dev), exits the `tools/policy.toml` `"alfars_data::legacy::research"` allowlist completely (**0 legacy allowlists**), and joins `{alfars-risk, alfars-book, alfars-portfolio}` as a **Zero L1 Production Dependencies** L2 crate.
- **Quarantine CR-082 warehouse carriers (`alfars_strat::legacy::factor_warehouse`)**:
  - Isolate remaining active-caller CR-082 warehouse carriers (`factor_warehouse.rs` including `StratTrainingBatch`, `LgbmWindowArtifact`, `LgbmArtifactSeries`, `synthesize_owner_builtin`, `LegacyStratContract`, `MissingHandling`, `ModelVersion`, `WeightVersion`, and the slimmed 4-variant `BuiltinMethod`/`SynthesisMethod`) plus pure value-returning adapters `train_native_lightgbm_series` (delegating to core `lgbm::booster::fit_native_lightgbm`) and `predict_lgbm_window` (delegating to core `lgbm::booster::predict_booster_bytes`) inside `tools/policy.toml`-guarded **`alfars_strat::legacy::factor_warehouse`**:
    - Because `StratTrainingBatch` references CR-082 warehouse types (`StratResourcePlan`, `StratTrainingLayout`, `StratCommonLabelMissingReason`, `FactorReleaseId`), keeping `StratTrainingBatch`, `LgbmWindowArtifact`, `LgbmArtifactSeries`, and their adapters in `legacy::factor_warehouse` guarantees zero `core → legacy` back-edges.
    - Per-crate allowlist locked strictly to `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`.
    - Zero crate-root `pub use` re-exports (`pub use factor_warehouse::*;` deleted).
    - Zero `core → legacy` back-edges.
    - `[architecture.legacy_forbid_inherent_impls]` protecting core `alfars-strat` types.
  - Keep pure LightGBM config and matrix fit/predict primitives (`LgbmTrainingDecl`, `NATIVE_LGBM_PACKAGE_VERSION`, `ResearchLgbmParams` in `lgbm::params`; `FittedLgbmPredictor`, `NativeLgbmFit`, `ResearchLgbmFit`, `fit_predict_research`, `fit_native_lightgbm`, `predict_booster_bytes` in `lgbm::booster`) in core `lgbm` and `StratStage` in core `error` — with zero CR-082 warehouse dependencies — so active research paths never import `legacy`.

### 3. Direct Dead-Code Deletion, Dependency Convergence & Six Cross-Workspace Absorptions (Q3)

- **Direct-delete ~2,250+ production LOC with zero external callers**:
  - Delete `stream.rs` (`208`), `model/linear.rs` (`226`), `online.rs` (`42`), `WeightLedger` (`~103`), `SynthesisParamVersion` (`5`), `StratContract::{fit, combine, stream, resolve_missing}` (`153`), legacy `FactorValue` paths in `synthesis.rs` (`~1,490`, including 7 unused `BuiltinMethod` variants and duplicate `RidgeAccum`/`PcaAccum`/`IcAccum`), `ModelStreaming`/`ModelFitInput`, `StratError::{DegradedFit, ModelRegistrationConflict}`, and duplicate `assign_percentiles` (delegating to `alfars_expr::kernels::cs::standardize_row_in_place`).
- **Vertically absorb all 6 pure L2 modeling primitives (~1,150 LOC) from L3 `alfars-lab` (Replace-Don't-Append)**:

| # | Source Capability Replaced in L3 `alfars-lab` | Target Module in `alfars-strat` | Convergence Outcome |
|---|---|---|---|
| **1** | Walk-forward & live-refit date schedulers (`~351 LOC`) | `schedule` (`FitMode`, `LiveRefitMode`, `resolve_walkforward_windows`, `build_walkforward_schedule`, `resolve_live_refit_train_window`, `walk_forward_windows`) | Single authoritative date-window & refit scheduler for linear, online, and GBDT workflows |
| **2** | Single-row live scoring & blending kernels (`~290 LOC`) | `linear::score_linear_live_row`, `online::{LiveOnlineExpertOutcome, score_online_expert_live_row}`, `synthesis::blend_live_rows` | Train-time and live-scoring parity verified inside L2; zero duplicate inference math in L3 |
| **3** | Feature matrix packing, per-date Gram accumulation & expert plane builders (`~230 LOC`) | `preprocess::prepare_feature_matrix` (parallel slice-based, reusing `alfars_expr::kernels::cs::sorted_quantile` instead of hand-rolled median), `linear` per-date `GramStats` loop, `online::build_expert_planes` | Eliminates duplicate median/imputation logic and consolidates parallel matrix assembly under caller `ThreadPool::install` budgets |
| **4** | LightGBM monotone-constraint & JSON hyperparameter resolvers (`~165 LOC`) | `lgbm::params` (`resolve_lgbm_monotone_constraints`, `parse_monotone_from_json_value`, `monotone_to_json_value`, `json_lgbm_params_to_string_map`) | All LightGBM hyperparameter validation and monotone mapping owned by L2 `lgbm::params` |
| **5** | Online-expert enum parse/format & summary metrics (`~76 LOC`) | `online` (`OnlineExpertMethod::{parse, as_str}`, `OnlineLossKind::{parse, as_str}`, `OnlineExpertOutput::summarize`) | Uniform parse/format/summary contracts matching `LinearModelKind` |
| **6** | Pure forward-return target matrix kernel (`~39 LOC`) | `preprocess::compute_fwd_ret_plane` (consuming `alfars_expr::parser::LabelFwdNode`) | Establishes a crisp causal boundary: `alfars-expr` evaluates strictly causal features while `alfars-strat` constructs explicitly purged non-causal training targets |

- **Dependency convergence**:
  - Retain `rayon` strictly for parallel `preprocess::prepare_feature_matrix` (honoring caller `ThreadPool::install` budgets).
  - Replace direct `sha2` usage with L0a `alfars_core::codec::canonical_json::Sha256Sink` / `Sha256Hex`.
  - Converge `crates/alfars-strat/Cargo.toml` to **9 production dependencies** (`alfars-core`, `alfars-contracts`, `alfars-expr`, `lightgbm3`, `lightgbm3-sys`, `nalgebra`, `rayon`, `serde`, `serde_json` — dropping `alfars-persistence`, `alfars-data`, `chrono`, `ndarray`, `sha2`) and **0 dev dependencies** (dropping `alfars-data[test-support]`, `approx`, `proptest`, `tempfile`).
- **Explicitly Reserved for Future ADRs (Preventing Scope Creep)**:
  - `alfars-lab` `ml_bundle.rs` CS transforms / `acklam_norm_inv` → deferred to future `alfars-lab` cleanup (converging onto L0 `alfars-finmath` + L2 `alfars-expr`).
  - `alfars-lab` `research_opt.rs::transform_alpha` → deferred to future `alfars-book` / `alfars-lab` ADR.
  - `project_bounded_simplex` duplication across `alfars-book ⊥ alfars-strat` → deferred to future `alfars-book` ADR (candidate L0 `alfars-finmath` lift).
  - `label_evidence.rs` & `strat_factor_benchmarks.rs` → deferred to future `alfars-diag` / `alfars-lab` ADR.

### 4. `lightgbm3` / `lightgbm3-sys` Isolation Without Premature Feature Churn (Q4)

- Keep `lightgbm3` and `lightgbm3-sys` as required dependencies of `alfars-strat` in ADR-011 rather than introducing cross-crate `#[cfg(feature = "lgbm")]` conditional-compilation sprawl across L3/L4 callers before a non-LightGBM build target requires it.
- Confine 100% of `lightgbm3` / `lightgbm3-sys` imports cleanly inside `crates/alfars-strat/src/lgbm/{params, booster, ffi}.rs` so future optional feature gating remains a localized single-module seam.

### 5. Target Acyclic Rust 2024 7-Domain DAG, Visibility Tightening & 7/7 Strict Lint Ratchet (Q7)

Break all **8 mutual cycles** (`209–379` elementary cycles) by restructuring `alfars-strat` into a strict acyclic Rust 2024 Edition module tree (`0` `mod.rs`, `0` `pub use *`, `0` `#[path]`, `0` internal cycles):

- **`error`** (leaf, `0` internal deps): `StratError` (without `DegradedFit` or `ModelRegistrationConflict`) and `StratStage`.
- **`schedule`** (→ `error`): `FitMode`, `LiveRefitMode`, `resolve_walkforward_windows`, `build_walkforward_schedule`, `resolve_live_refit_train_window`, `walk_forward_windows`.
- **`preprocess`** (→ `error`): `FactorPanelView<'a>`, `FeatureTransformKind`, `ImputePolicy`, `transform_cs_row_in_place`, `transform_and_impute_cs_row`, parallel `prepare_feature_matrix`, `compute_fwd_ret_plane`.
- **`synthesis`** (→ `{preprocess, error}`): `PreviewMethod`, `MissingPolicy`, `preview`, `preview_ext`, `blend_live_rows`.
- **`linear`** (→ `{preprocess, error}`): `LinearModelKind`, `LinearWfConfig`, `GramStats`, `PrefixGrams`, `LinearWindowFit`, `fit_linear_window`, `score_linear_live_row`, `post_zscore_plane`; internal solvers (`purged_date_tscv_splits`, `solve_ridge_gram`, `solve_cd_gram`, `project_bounded_simplex`) demoted to `pub(crate)`.
- **`online`** (→ `{preprocess, error}`): `OnlineExpertMethod` (`parse`, `as_str`), `OnlineLossKind` (`parse`, `as_str`), `OnlineExpertConfig`, `OnlineExpertOutput` (`summarize`), `LiveOnlineExpertOutcome`, `run_online_expert`, `live_weights_as_of`, `predict_online_live_row`, `score_online_expert_live_row`, `build_expert_planes`.
- **`lgbm`** (→ `error`): `FeatureColumnSource` trait + acyclic submodules `lgbm/params.rs` ← `lgbm/ffi.rs` ← `lgbm/booster.rs`.
  - `lgbm/params.rs`: `LgbmTrainingDecl`, `NATIVE_LGBM_PACKAGE_VERSION`, `ResearchLgbmParams`, `native_lightgbm_parameters`, `is_multiclass_objective`, monotone-constraint and JSON hyperparameter resolvers (zero CR-082 warehouse dependencies).
  - `lgbm/ffi.rs`: **Sole `unsafe` file in `alfars-strat`** (`#![allow(unsafe_code, reason = "...")]` on the FFI bridge module, updated in `tools/policy.toml [unsafe_audit.allowed_files]`), `fit_native_columns`, `training_allocation`, RAII LightGBM C-API handles over `FeatureColumnSource`.
  - `lgbm/booster.rs`: `FittedLgbmPredictor`, `NativeLgbmFit`, `ResearchLgbmFit`, `fit_predict_research`, `fit_native_lightgbm` (pure matrix fit/predict), and `predict_booster_bytes` (pure model-bytes inference) — zero CR-082 warehouse dependencies.
- **`legacy/factor_warehouse`** (→ Core domains only): One-way policy-guarded quarantine (`0` crate-root re-exports, `0` `core → legacy` edges, `legacy_forbid_inherent_impls`), retaining CR-082 warehouse carriers (`StratTrainingBatch`, `LgbmWindowArtifact`, `LgbmArtifactSeries`, `StratCommonLabel`, etc.) and pure value-returning adapters `train_native_lightgbm_series` (delegating to `lgbm::booster::fit_native_lightgbm`) and `predict_lgbm_window` (delegating to `lgbm::booster::predict_booster_bytes`).

**Safety & Lint Ratchet**:
- Enforce `#![deny(unsafe_code)]` at crate root (`crates/alfars-strat/src/lib.rs`) with `#![allow(unsafe_code, reason = "...")]` permitted exclusively on `lgbm/ffi.rs` (moving the `tools/policy.toml [unsafe_audit.allowed_files]` entry from `src/model/gbdt_blocks.rs` to `src/lgbm/ffi.rs`).
- Eliminate all **9 production `.expect()`**, **8 bare `#[allow(...)]`**, and **3 production `unreachable!`**.
- Lock `crates/alfars-strat/src/lib.rs` into `tools/policy.toml [strict_lint_ratchet]` (**7/7 required lints**, 6th locked crate in the workspace).
- Deduplicate the 3 redundant integration test files (`tests/*.rs`) into `--lib` unit tests alongside `pub(crate)` internal solver visibility.

### Implemented Topology (Stages 1a–3 Complete)

```mermaid
flowchart TB
    subgraph CORE["L2 Core · alfars-strat (Acyclic Rust 2024 DAG · Zero L1 Prod Deps · Zero Disk IO · 7/7 Strict Lint Ratchet)"]
        err["error (StratError · StratStage · 0 Internal Deps)"]
        sched["schedule (FitMode · LiveRefitMode · Walk-Forward & Live-Refit Schedulers)"]
        prep["preprocess (FactorPanelView · CS Row Transform/Impute · Parallel prepare_feature_matrix · compute_fwd_ret_plane)"]
        synth["synthesis (PreviewMethod · MissingPolicy · preview · preview_ext · blend_live_rows)"]
        lin["linear (LinearWfConfig · GramStats · fit_linear_window · score_linear_live_row · pub(crate) Solvers)"]
        onl["online (OnlineExpertConfig · run_online_expert · score_online_expert_live_row · build_expert_planes)"]

        subgraph LGBM["lgbm (Isolated lightgbm3 / lightgbm3-sys · FeatureColumnSource Port · Zero CR-082 Deps)"]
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

    subgraph LEGACY["alfars-strat::legacy (Policy-Quarantined · Allowlist: alfars/diag/lab/py · Zero Core Back-Edges)"]
        leg_fw["legacy::factor_warehouse (CR-082 Carriers · StratTrainingBatch · LgbmArtifactSeries · train_native_lightgbm_series · predict_lgbm_window)"]
    end

    subgraph UP["Permitted Upstream Workspace Deps (Zero L1 alfars-data · Zero L1 alfars-persistence)"]
        l2e["L2 alfars-expr (kernels::cs · parser::LabelFwdNode)"]
        l0b["L0b alfars-contracts (SignalValues · StratId · MissingReason)"]
        l0a["L0a alfars-core (TradingDate · DateRange · Sha256Sink · Sha256Hex)"]
    end

    LEGACY --> CORE
    CORE --> l2e
    CORE --> l0b
    CORE --> l0a
```

### 6. Full Offline CI, Independent Oracle & Pre-Release Python Surface Unification (Q6)

- **Restore offline Rust `--lib` unit testing in `Makefile` & CI**:
  - Fix the stale workspace `Cargo.lock` path in `gbdt` tests, replace local TuShare lake paths in `alignment_tests.rs` with deterministic offline synthetic fixtures, and move real-lake `bounded_real.rs` witness tests to L3 `alfars-lab`.
  - Wire `cargo test -p alfars-strat --lib` into `Makefile` (`test-rust`) and `.github/workflows/ci.yml`.
- **Independent pure-Python reference oracle (`walk_forward_oracle.py`)**:
  - Author pure-Python NumPy/SciPy **`py-alfars/tests/oracles/walk_forward_oracle.py`** (zero `alfars` imports) cross-checking `linear_wf` (purged rolling/expanding Ridge/OLS/Lasso/ElasticNet) and `online_expert` (Fixed-Share and Discounted-MWU weight updates and causality), wired into `py-alfars/tests/test_human_oracles.py` and CI.
- **Repair and wire offline Strat Python contract tests**:
  - Fix `py-alfars/tests/test_strat_synthesis_v1.py::test_af015` (AF-057 canonical symbol order), update the 3 pre-ADR-005 source paths in `test_factor_warehouse.py`, fix the broken import at `test_strat_ranked_catalog.py:142`, and wire offline (non-`--extra oracle`) Strat Python contract tests into `make test` and CI.
- **Unify pre-release Python surface inconsistencies (maintaining three-place sync across `crates/alfars-py`, `py-alfars/alfars/__init__.py`, and `py-alfars/alfars/__init__.pyi`)**:
  1. `OnlineExpertResult.dates` returns `list[int]` epoch days (consistent with other result surfaces) alongside `.date_strs` (`list[str]` ISO dates).
  2. Add `LinearSpec.fingerprint` (matching `LgbmSpec` and `OnlineExpertSpec`).
  3. Fix `StratPreview.to_factor` by removing the silently ignored `include_fitted` parameter or aligning its behavior with actual semantics.
  4. Accept `PyOnlineExpertResult` directly in `conversions.rs` and `lab_backtest.rs`, and add the 2 missing `.pyi` unions (`Pipeline.models` + `OnlineExpertSpec`; `OptNS.{backtest, optimize}` + `OnlineExpertResult`).

### 7. Non-Negotiable Structural Invariants

1. **Strict Acyclic Core DAG & Rust 2024 Layout**: `error` ← `{schedule, preprocess, lgbm::params}`; `preprocess` ← `{synthesis, linear, online}`; `lgbm::params` ← `lgbm::ffi` ← `lgbm::booster`; `schedule ⊥ {preprocess, synthesis, linear, online, lgbm}` and `synthesis ⊥ linear ⊥ online ⊥ lgbm`; zero `core → legacy/` back-edges; `0` `mod.rs`, `0` `pub use *`, `0` `#[path]`.
2. **Zero L1 Production Dependencies & Zero Disk I/O**: `alfars-strat` depends strictly on L0a `alfars-core`, L0b `alfars-contracts`, and L2 `alfars-expr` — zero `alfars-data`, zero `alfars-persistence`, zero `alfars_data::legacy::*` allowlists, zero production `std::fs`/`std::io`, and zero `RefCell` pub-sub registries.
3. **Single-File Audited FFI Isolation**: Crate root enforces `#![deny(unsafe_code)]`; `lightgbm3`/`lightgbm3-sys` live strictly inside `lgbm/{params, booster, ffi}.rs`, with `unsafe` permitted exclusively in `lgbm/ffi.rs` (`tools/policy.toml [unsafe_audit.allowed_files]`).
4. **Crisp Causal Feature vs. Purged Target Boundary**: `alfars-expr` evaluates strictly causal features (`parse_checked_*`); `alfars-strat::preprocess::compute_fwd_ret_plane` constructs explicitly purged non-causal training targets from `alfars_expr::parser::LabelFwdNode`.
5. **One-Way Policy-Guarded Legacy Quarantine**: `legacy::factor_warehouse` is restricted to allowlist `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]` in `tools/policy.toml`, forbidden from crate-root re-exports, forbidden from `core → legacy` edges, and forbidden from inherent `impl` blocks on core types.
6. **Panic-Safe Lint Ratchet, Independent Oracle & Offline CI**: `alfars-strat` locked in `tools/policy.toml [strict_lint_ratchet]` (7/7 lints), zero production `.unwrap()`/`.expect()`/`unreachable!`/bare `#[allow]`, zero direct `sha2`, full offline `--lib` + Python contract tests + `walk_forward_oracle.py` green in CI, and three-place Python surface sync verified.

## Alternatives Rejected

- **Keeping disk-backed `FeatureColumns` or `PersistenceStore` inside `alfars-strat`**: Perpetuates L2-to-L1 control-plane coupling (`alfars-persistence`), leaks L3 checkpoint key conventions (`"lab.strat.model.{series_fingerprint}"`) into L2, and prevents deterministic pure-compute unit testing. Inverting reads through `FeatureColumnSource` and passing loaded `LgbmArtifactSeries` eliminates 100% of disk I/O from `alfars-strat`.
- **Retaining `ModelContract` / `ModelRegistry` (`RefCell` pub-sub) for hypothetical future model backends**: Preserves `243 LOC` of speculative single-implementation indirection whose `fit()` unconditionally fails and whose 7 registry methods have zero callers. Value-returning `lgbm::booster::predict_booster_bytes` paired with the thin `legacy::factor_warehouse::predict_lgbm_window` adapter matches ADR-006's pure L2 design without introducing a `core → legacy` edge.
- **Keeping `alfars-data` solely for `PanelWire` in `preview` or `StratCommonLabel` (`StablePanelVersion`/`FactorLabelEvidence`)**: Prevents `alfars-strat` from achieving Zero L1 Production Dependencies and forces `"alfars-strat"` to remain in `tools/policy.toml`'s `"alfars_data::legacy::research"` allowlist for a single struct field and one preview entry point.
- **Feature-gating `lightgbm3` / `lightgbm3-sys` behind `#[cfg(feature = "lgbm")]` in ADR-011**: Spreads conditional-compilation boilerplate across L3/L4 crates (`alfars-lab`, `alfars-py`, `alfars-cli`, `alfars`) without an immediate consumer. Confining all LightGBM bindings cleanly to `lgbm/{params, booster, ffi}.rs` keeps future optional gating trivial without premature churn.
- **Quarantining the ~2,250+ LOC of zero-caller code (`stream.rs`, `model/linear.rs`, `online.rs`, `WeightLedger`, unused `BuiltinMethod` variants, legacy `FactorValue` paths) instead of deleting it**: Violates strict pre-release zero-caller disposition discipline and keeps dead `ndarray`/accumulator stacks alive.
- **Absorbing `ml_bundle.rs`, `research_opt.rs::transform_alpha`, `book ⊥ strat` simplex projection, or `label_evidence.rs`/`strat_factor_benchmarks.rs` inside ADR-011**: Pulls L0 (`finmath`), L2 (`book`, `diag`), and L3 (`lab`) concerns outside `alfars-strat`'s boundary; keeping them explicitly reserved for dedicated follow-up ADRs keeps ADR-011 tightly scoped.
- **Splitting `alfars-strat` into separate `alfars-strat-linear` and `alfars-strat-lgbm` crates now**: Adds cross-crate Cargo boilerplate while `lightgbm3` is already isolated exclusively to `alfars-strat`. An internal acyclic 7-domain module DAG delivers full internal separation at zero workspace-graph cost.

## Staged Migration Plan

Implementation begins after Phase 0B specifications (`specifications/l2/alfars-strat/`) and algorithm design notes (`algorithms/l2/alfars-strat/`) are ratified, sliced vertically into five stages so `make check` and `make test` stay green at every step:

| Stage | Scope | Entry Criteria | Exit Criteria |
|---|---|---|---|
| **Stage 1a: Prune Dead Code, L0b Direct-Cut & `--lib` Revival** | Direct-delete ~2,250+ prod LOC of 0-caller code (`stream.rs`, `model/linear.rs`, `online.rs`, `WeightLedger`, `SynthesisParamVersion`, dead `StratContract` methods, dead `synthesis.rs` `FactorValue` paths + 7 unused `BuiltinMethod` variants, `ModelStreaming`/`ModelFitInput`, `StratError::{DegradedFit, ModelRegistrationConflict}`); delete `signal.rs` and migrate downstream L0b imports directly to `alfars-contracts`; delete duplicate `assign_percentiles` (→ `alfars_expr::kernels::cs::standardize_row_in_place`); replace direct `sha2` with L0a `Sha256Sink`/`Sha256Hex`; drop `chrono`, `ndarray`, `sha2`; fix stale `Cargo.lock` path & offline `alignment_tests.rs` fixtures to revive `cargo test -p alfars-strat --lib`. | ADR-011 architecture, Phase 0B specs, and algorithm design notes ratified; baseline `make check` and `make test` green. | Zero dead 0-caller modules/methods; zero `signal.rs` pass-through; zero direct `sha2`, `chrono`, `ndarray`; `cargo test -p alfars-strat --lib` compiles and passes offline; `make check` + `make test` green. |
| **Stage 1b: Zero-L1 Decoupling, Legacy Quarantine & Acyclic 7-Domain DAG** | Define `FeatureColumnSource` trait and move disk `FeatureColumns` + `bounded_real.rs` to `alfars-lab`; dissolve `ModelContract`/`ModelRegistry`/`NativeLightgbmModel` into core `lgbm::booster::predict_booster_bytes` + thin `legacy::factor_warehouse::predict_lgbm_window` adapter (and keep `StratTrainingBatch`/`LgbmWindowArtifact`/`LgbmArtifactSeries`/`train_native_lightgbm_series` in `legacy::factor_warehouse` delegating to core `lgbm::booster`); decouple `preview`/`preview_ext` via `FactorPanelView<'a>` and `StratCommonLabel` via `label_panel_version_fingerprint: String` + `StratLabelEvidenceView<'a>`; drop `alfars-persistence` & `alfars-data` (prod + dev) + `approx`/`proptest`/`tempfile` from `alfars-strat/Cargo.toml`; exit `alfars_data::legacy::research` allowlist; quarantine `legacy::factor_warehouse` in `tools/policy.toml` (allowlist `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`, 0 root re-exports, 0 core back-edges, `legacy_forbid_inherent_impls`); restructure to acyclic Rust 2024 7-domain DAG (`0` cycles, `0` `mod.rs`, `0` `pub use *`, `0` `#[path]`); move `unsafe_audit.allowed_files` entry to `lgbm/ffi.rs`. | Stage 1a merged and green. | `alfars-strat` has **9 prod deps**, **0 dev deps**, **0 L1 deps**, **0 legacy allowlists**, **0 prod disk I/O**, **0 internal cycles**; `legacy::factor_warehouse` & `lgbm/ffi.rs` verified by `check_policy.py`; `make check` + `make test` green. |
| **Stage 2a: Vertical Absorption of 6 Pure L2 Primitives** | Vertically absorb all 6 pure L2 primitives from `alfars-lab` (`~1,150 LOC`, Replace-Don't-Append): (1) `schedule` walk-forward & live-refit schedulers; (2) `linear::score_linear_live_row`, `online::{LiveOnlineExpertOutcome, score_online_expert_live_row}`, `synthesis::blend_live_rows`; (3) parallel `preprocess::prepare_feature_matrix` (using `rayon` + `alfars_expr::kernels::cs::sorted_quantile`), per-date `GramStats` loop, `online::build_expert_planes`; (4) `lgbm::params` monotone-constraint & JSON hyperparameter resolvers; (5) `online` parse/format & `OnlineExpertOutput::summarize`; (6) `preprocess::compute_fwd_ret_plane` consuming `alfars_expr::parser::LabelFwdNode`. Delete all 6 original copies in `alfars-lab` in the same stage. | Stage 1b merged and green. | Zero duplicate schedulers, live scoring/blending, feature packing/median, LightGBM param resolvers, online summaries, or forward-return plane builders in `alfars-lab`; all callers delegated to `alfars-strat`; `make check` + `make test` green. |
| **Stage 2b: Visibility Tightening & 7/7 Strict Lint Ratchet** | Demote internal solvers (`purged_date_tscv_splits`, `solve_ridge_gram`, `solve_cd_gram`, `project_bounded_simplex`) to `pub(crate)`; deduplicate the 3 redundant `tests/*.rs` integration suites into `--lib` unit tests; eliminate all 9 prod `.expect()`, 8 bare `#[allow]`, and 3 prod `unreachable!`; enforce `#![deny(unsafe_code)]` at crate root (`allow(unsafe_code, reason = ...)` strictly on `lgbm/ffi.rs`); lock `crates/alfars-strat/src/lib.rs` into `tools/policy.toml [strict_lint_ratchet]` (7/7 lints, 6th locked crate). | Stage 2a merged and green. | Internal solvers `pub(crate)`; 0 redundant `tests/*.rs` duplicates; 0 prod `.unwrap()`/`.expect()`/`unreachable!`/bare `#[allow]`; `alfars-strat` passing 7/7 `[strict_lint_ratchet]` in `check_policy.py`; `make check` + `make test` green. |
| **Stage 3: Python Surface Unification, Independent Oracle, CI Wiring & Closeout** | Unify pre-release Python surface in 3-place sync (`OnlineExpertResult.dates` → `list[int]` epoch days + `.date_strs`; add `LinearSpec.fingerprint`; fix `StratPreview.to_factor` `include_fitted`; accept `PyOnlineExpertResult` in `conversions.rs` & `lab_backtest.rs`; add 2 missing `.pyi` unions); implement pure-Python NumPy/SciPy `py-alfars/tests/oracles/walk_forward_oracle.py` (`linear_wf` + `online_expert`) and wire into `test_human_oracles.py`; fix `test_strat_synthesis_v1.py::test_af015`, 3 pre-ADR-005 paths in `test_factor_warehouse.py`, and `test_strat_ranked_catalog.py:142`; wire `cargo test -p alfars-strat --lib` and offline Strat Python tests into `Makefile` & `.github/workflows/ci.yml`; update user guides, living docs, and ADR-011 status to Implemented. | Stage 2b merged and green. | Three-place Python surface sync + `walk_forward_oracle.py` + `alfars-strat --lib` + offline Strat Python tests all green in `Makefile` & CI; `make check` + `make test` + `make demo` green; docs closed out. |

## Consequences

- **Expected Benefits**:
  - Elevates `alfars-strat` to a **Zero L1 Production Dependencies** pure-compute L2 crate (dropping `alfars-persistence`, `alfars-data`, `chrono`, `ndarray`, `sha2`, and all 4 dev-deps, and exiting `alfars_data::legacy::research` completely).
  - Eliminates the giant 11-module SCC (`8` mutual cycles / `209–379` elementary cycles), sheds **~2,250+ prod LOC** of zero-caller dead code and fake `RefCell` polymorphism, and consolidates **~1,150 LOC** of fragmented L2 modeling logic from L3 `alfars-lab` into a single authoritative engine.
  - Locks `alfars-strat` into the **7/7 strict lint ratchet** (6th workspace crate), restores offline `--lib` CI testing, introduces an independent pure-Python NumPy/SciPy walk-forward/online-expert oracle (`walk_forward_oracle.py`), and removes pre-release Python surface inconsistencies.
- **Trade-offs & Risks**:
  - **Cross-crate call-site churn in `alfars-lab`, `alfars-diag`, and `alfars-py`**: Deleting `signal.rs`, moving disk `FeatureColumns` to `alfars-lab`, replacing `ModelRegistry` with core `predict_booster_bytes` + `legacy::factor_warehouse::predict_lgbm_window`, adapting `StratCommonLabel` to `StratLabelEvidenceView<'a>`, and quarantining `legacy::factor_warehouse` touches L2–L4 callers in Stages 1a–1b; mitigated by internal single-workspace refactoring and policy-guarded allowlists.
  - **Pre-release Python API adjustments**: Switching `OnlineExpertResult.dates` from ISO strings to epoch-day `int` (with `.date_strs` added) and cleaning up `StratPreview.to_factor(include_fitted)` adjusts pre-release Python signatures; mitigated by three-place synchronization checks (`tests/test_lib_surface.py`) and updated offline Strat contract tests in Stage 3.
  - **Deferred cross-crate cleanups**: Leaving `ml_bundle.rs`, `research_opt.rs::transform_alpha`, `project_bounded_simplex` across `book ⊥ strat`, and `label_evidence.rs`/`strat_factor_benchmarks.rs` for future ADRs keeps ADR-011 focused and low-risk at the cost of carrying minor known follow-up items into later Route B/L3 milestones.

### Baseline vs. Verified Post-ADR-011 Architectural Metrics

| Metric | Pre-ADR-011 Baseline (Verified) | Post-ADR-011 Actual (Verified — Stages 1–3 Complete) |
|---|---|---|
| `crates/alfars-strat` Footprint & Layout | `26` `src/` files (`12,531 LOC` = `8,800` prod + `3,731` test) + `3` `tests/` (`996 LOC`) = **`13,527 LOC`**; `1` `mod.rs`, `1` `pub use *`, `3` `#[path]`; `~2,250+` prod LOC dead 0-caller code | **`14` `src/` files** (`11,035 LOC` = **`7,542` prod** + `3,493` unit-test) + `1` `tests/public_api_contract.rs` (`173 LOC`) = **`11,208 LOC`** (**-2,319 total LOC / -1,258 prod LOC** net even after absorbing ~1,150 LOC of 6 pure L2 primitives from `alfars-lab`); **`0` `mod.rs`**, **`0` `pub use *`**, **`0` `#[path]`** |
| Internal Module Graph | `11/21` prod leaf modules in **1 giant SCC** (`8` mutual cycles, `209–379` elementary cycles) | **0 internal cycles** (strict 7-domain core DAG: `error`, `schedule`, `preprocess`, `synthesis`, `linear`, `online`, `lgbm/{params, booster, ffi}` + one-way `legacy/factor_warehouse`) |
| Production & Dev Dependencies | **`14` prod deps** (`alfars-persistence`, `alfars-data`, `chrono`, `ndarray`, `sha2`, etc.) + **`4` dev deps** (`alfars-data[test-support]`, `approx`, `proptest`, `tempfile`); allowlisted in `alfars_data::legacy::research` | **`9` prod deps** (`alfars-core`, `alfars-contracts`, `alfars-expr`, `lightgbm3`, `lightgbm3-sys`, `nalgebra`, `rayon`, `serde`, `serde_json`), **`0` dev deps**; **Zero L1 prod deps**, **0 legacy allowlists**, **0 prod disk I/O**, **0 direct `sha2`** |
| Quarantine & Core Boundaries | `factor_warehouse.rs` (`1,404` prod LOC) glob-exported at crate root; `signal.rs` L0b pass-through; `ModelContract`/`ModelRegistry` `RefCell` pub-sub; `FeatureColumns` disk I/O in L2 | `legacy::factor_warehouse` quarantined in `tools/policy.toml` (allowlist `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`, 0 root re-exports, 0 core back-edges, `legacy_forbid_inherent_impls`, holding CR-082 `StratTrainingBatch`/`LgbmArtifactSeries` + thin `train_native_lightgbm_series`/`predict_lgbm_window` adapters); L0b direct-cut to `alfars-contracts`; `FeatureColumnSource` port in L2 & disk spill in `alfars-lab`; pure core `predict_booster_bytes` |
| Safety Ratchet, Oracles & Offline CI | Not in `[strict_lint_ratchet]`; `9` prod `.expect()`, `8` bare `#[allow]`, `3` prod `unreachable!`; `15` prod `unsafe` in `model/gbdt_blocks.rs`; `--lib` (`74` tests) fails to compile & excluded from CI; `walk_forward_oracle.py` missing; Python test failures & 6 surface gaps | **7/7 `[strict_lint_ratchet]`** (**6/21** locked crates); `#![deny(unsafe_code)]` at root with audited FFI solely in `lgbm/ffi.rs`; **0** prod `.unwrap()`/`.expect()`/`unreachable!`/bare `#[allow]`; **`54` `--lib` + `1` contract Rust tests**, **`57` newly CI-wired offline Strat Python tests**, and independent **`walk_forward_oracle.py`** (**26** tests in `test_human_oracles.py`) green in `Makefile` & CI; 3-place Python surface unified |
