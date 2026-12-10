# `alfars-strat::{error, schedule, preprocess, synthesis}` Specification

> Layer: **L2 Pure-Compute Alpha Modeling Plane (`alfars-strat` Foundation)** · Architecture: [alfars-strat.md](../../../architecture/modules/l2/alfars-strat.md) · Governing ADR: [ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md)

This specification defines the public contracts for the four foundational, zero-I/O modules of `alfars-strat`: the zero-internal-dependency error leaf (`error`), unified walk-forward and live-refit scheduling (`schedule`), zero-copy cross-sectional preprocessing and purged label computation (`preprocess`), and multi-factor preview/live blending (`synthesis`), together with the Stage 1a direct-deletion manifest.

## Compliance Baseline

- **Strict Acyclic Foundation DAG**: `error` has **0 internal dependencies**; `schedule` → `{error}`; `preprocess` → `{error}`; `synthesis` → `{error, preprocess}`. Zero `core → legacy` back-edges exist.
- **Zero Physical I/O & Zero L1 Coupling**: None of `{error, schedule, preprocess, synthesis}` may import `alfars-data`, `alfars-persistence`, `std::fs`, `std::path`, `ndarray`, or direct `sha2`.
- **Kernel Single-Ownership**: Cross-sectional standardization (`cs_rank`, `cs_zscore`, `cs_rank_gauss`) and quantile medians delegate strictly to `alfars_expr::kernels::cs::{standardize_row_in_place, sorted_quantile}`. Forward-return label specs consume `alfars_expr::parser::{LabelFwdNode, LabelFwdOpKind}`.
- **Caller-First Public Surface**: Every retained or newly introduced `pub` type, enum, method, or free function cites concrete production callers (`crate/file:line`) targeted in ADR-011 Stages 1–3. Zero-caller legacy APIs are deleted directly.
- **Safety & Hygiene**: `#![forbid(unsafe_code)]`, zero production `.unwrap()` / `.expect()` / `assert!` / `unreachable!`, zero `#[allow(dead_code)]`, Rust 2024 module layout (`0` `mod.rs`, `0` `pub use *`).

---

## 1. `error` — Pure Error Taxonomy & Pipeline Stage Leaf

`error` is a **0-internal-dependency leaf** depending solely on `alfars_contracts::alpha::signal::SignalError`, `serde`, and `std::fmt`. Relocating `StratStage` from `factor_warehouse.rs` into `error.rs` permanently breaks the baseline `error <-> factor_warehouse` cycle.

### 1.1 `StratStage`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StratStage {
    OwnerReplay,
    InputMaterialization,
    BuiltinFit,
    NativeTraining,
    ModelPersistence,
    SignalAssembly,
    OwnerEncoding,
    DiagComparison,
}
```

- **Concrete Production Callers**:
  - `alfars-strat/src/error.rs` (`StratError::ResourceLimit { requested, limit, stage }`)
  - `alfars-strat/src/synthesis.rs` (`preview` / `preview_ext` memory ceiling checks → `StratStage::SignalAssembly`)
  - `alfars-strat/src/lgbm/{ffi,booster}.rs` (model byte ceiling checks → `StratStage::ModelPersistence`)
  - `alfars-strat/src/legacy/factor_warehouse.rs` (`StratStageAllocation`, `StratResourcePlan::derive`, `StratCommonLabel::derive`, `train_native_lightgbm_series`)
  - `alfars-lab/src/strat_run.rs:331,370,432,441,448,608,615,1439`
  - `alfars-py/src/conversions.rs:185` (`StratError::ResourceLimit` → Python `MemoryError`)

### 1.2 `StratError` (Pruned Taxonomy)

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StratError {
    InvalidRequest { detail: String },
    FitInput { detail: String },
    Model { detail: String },
    OwnerMismatch { detail: String },
    ArtifactMismatch { detail: String },
    LegacyStratRecord,
    UnsupportedFormat { found: u16 },
    ResourceLimit { requested: u64, limit: u64, stage: StratStage },
    Internal { detail: String },
}
```

#### Variant Caller Audit & Pruning Disposition

| Variant | Disposition | Concrete Production Callers | Notes |
|---|---|---|---|
| `InvalidRequest { detail }` | **Retain** | `alfars-strat/src/{schedule,preprocess,synthesis,linear,online,lgbm}.rs`, `alfars-strat/src/legacy/factor_warehouse.rs`, `alfars-lab/src/{strat_run.rs:533,541, strat_preview.rs, strat_linear_research.rs, strat_lgbm_research.rs, strat_online_research.rs}`, `alfars-py/src/conversions.rs:193` | Maps to Python `ValueError`. |
| `FitInput { detail }` | **Retain** | `alfars-strat/src/linear.rs` (SVD fallback errors, baseline `linear_wf.rs:573,580`), `alfars-strat/src/legacy/factor_warehouse.rs` (`synthesize_owner_builtin`, baseline `synthesis.rs:2022,2064`) | Distinguishes numerical / insufficient-observation fit failures. |
| `Model { detail }` | **Retain** | `alfars-strat/src/lgbm/{ffi,booster}.rs` (baseline `gbdt.rs:22,329,874,914,955,987,1034`, `gbdt_blocks.rs:18`) | Wraps LightGBM C-API / `lightgbm3` errors. |
| `OwnerMismatch { detail }` | **Retain** | `alfars-strat/src/legacy/factor_warehouse.rs`, `alfars-lab/src/strat_run.rs` (34 sites, e.g. `:526,626,896`), `alfars-py/src/conversions.rs:194` | CR-082 replay & fingerprint integrity checks; maps to `ValueError`. |
| `ArtifactMismatch { detail }` | **Retain** | `alfars-strat/src/lgbm/booster.rs` (restart parity, baseline `gbdt.rs:977`), `alfars-strat/src/legacy/factor_warehouse.rs` (`predict_lgbm_window`, `LgbmArtifactSeries::validate`), `alfars-py/src/conversions.rs:195` | Maps to `ValueError`. |
| `LegacyStratRecord` | **Retain** | `alfars-strat/src/legacy/factor_warehouse.rs` (`StratRecord::validate` on `format_version == 0`, baseline `factor_warehouse.rs:1373`) | Rejects unversioned pre-CR-082 wire records. |
| `UnsupportedFormat { found }` | **Retain** | `alfars-strat/src/legacy/factor_warehouse.rs` (`format_version != 1`, baseline `factor_warehouse.rs:447,607,1375`), `alfars-py/src/conversions.rs:197` | Maps to `ValueError`. |
| `ResourceLimit { requested, limit, stage }` | **Retain** | `alfars-strat/src/synthesis.rs`, `alfars-strat/src/lgbm/{ffi,booster}.rs`, `alfars-strat/src/legacy/factor_warehouse.rs`, `alfars-lab/src/strat_run.rs:331,370,432,441,448`, `alfars-py/src/conversions.rs:185`, `alfars-py/src/ns/strat.rs:586,652,711,875,1036,1147` | Maps to Python `MemoryError`. |
| `Internal { detail }` | **Retain** | `From<SignalError> for StratError`, `alfars-strat/src/legacy/factor_warehouse.rs` (canonical JSON encoding failure) | Catch-all invariant / serialization error. |
| `DegradedFit { degradation }` | **Delete (Stage 1a)** | **0 callers** (`L3Degradation` deleted with `stream.rs`) | Dead streaming degradation enum. |
| `ModelRegistrationConflict { id }` | **Delete (Stage 1b)** | Only in deleted `model/registry.rs:84` | Deleted with `ModelRegistry`. |
| `UnknownModel(ModelId)` | **Delete (Stage 1b)** | Only in deleted `model/registry.rs:94,134,141` (0 external callers) | **Cycle guard**: `ModelId` moves into `legacy::factor_warehouse`; retaining `UnknownModel(ModelId)` on core `StratError` would violate zero `core → legacy` back-edges. |
| `WeightConflict { detail }` | **Delete (Stage 1b)** | Only in deleted `model/registry.rs:101,107,116` (0 external callers) | Only raised by `ModelRegistry::restore_version`. |
| `ContractViolation { detail }` | **Delete (Stage 1a)** | Only in deleted `stream.rs:168,174`, `contract.rs:194,200`, and deleted `FactorValue` paths in `synthesis.rs:1316,1322,2218` (0 callers post-Stage 1a) | Verified zero callers after Stage 1a deletion; `alfars-py/src/conversions.rs:193` removes the dead match arm. |

- **Conversion Trait**: `impl From<alfars_contracts::alpha::signal::SignalError> for StratError` maps any L0b signal construction error into `StratError::Internal { detail: error.to_string() }` (caller: `alfars-strat/src/synthesis.rs`, `alfars-lab/src/strat_library_research.rs:1390`, `alfars-lab/src/strat_run.rs:1645`).

---

## 2. `schedule` — Walk-Forward & Live-Refit Scheduling

`schedule` consolidates the pure date-axis window resolution, expanding/rolling cadence slicing, and live-refit boundary calculations previously duplicated across `alfars-lab/src/{strat_label.rs, live_predict.rs, strat_run.rs}`. It depends strictly on `alfars_core::time::{DateRange, TradingDate}` and `crate::error::StratError`.

### 2.1 Mode Enums & Window Value Structs

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FitMode {
    #[default]
    Expanding,
    Rolling,
}

impl FitMode {
    pub fn parse(raw: &str) -> Result<Self, StratError>;
    pub const fn as_str(self) -> &'static str;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LiveRefitMode {
    /// Snap the latest refit date onto the exact backtest cadence grid (`fit_start + k * cadence_days`).
    #[default]
    AnchoredCadence,
    /// Freeze the training window at the declared `fit_window` end date.
    FixedFitWindow,
    /// Refit using all causal data available up to `t_exec - 1 - effective_purge`.
    LatestExpanding,
}

impl LiveRefitMode {
    pub fn parse(raw: &str) -> Result<Self, StratError>;
    pub const fn as_str(self) -> &'static str;
}

/// Resolved inclusive row-index bounds for `(fit_window, inference_window)` on a sorted trading calendar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkForwardBounds {
    pub fit_start: usize,
    pub fit_end: usize,
    pub inf_start: usize,
    pub inf_end: usize,
}

/// One walk-forward refit window in inclusive row indices on the shared `dates` axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkForwardWindow {
    pub train_start: usize,
    pub train_end: usize,
    pub inf_start: usize,
    pub inf_end: usize,
}

/// One CR-082 calendar-date walk-forward slice `(training_window, inference_window, inference_session_count)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DateWalkForwardChunk {
    pub training_window: DateRange,
    pub inference_window: DateRange,
    pub inference_rows: usize,
}
```

#### Canonical String Parsing Tables

- `FitMode::parse` (case-insensitive, trimmed): `"expanding"` → `Expanding`, `"rolling"` → `Rolling`; any other string returns `StratError::InvalidRequest`.
- `LiveRefitMode::parse` (case-insensitive, trimmed): `"anchored_cadence"` | `"anchored"` → `AnchoredCadence`; `"fixed_fit_window"` | `"fixed"` → `FixedFitWindow`; `"latest_expanding"` | `"latest"` → `LatestExpanding`; any other string returns `StratError::InvalidRequest`.

### 2.2 Scheduling Functions & Invariants

```rust
pub fn resolve_walkforward_windows(
    dates: &[TradingDate],
    fit_window: DateRange,
    inference_window: DateRange,
) -> Result<WalkForwardBounds, StratError>;

pub fn build_walkforward_schedule(
    fit_start: usize,
    inf_start: usize,
    inf_end: usize,
    cadence_days: usize,
    fit_mode: FitMode,
    rolling_window_days: Option<usize>,
    effective_purge: usize,
) -> Result<Vec<WalkForwardWindow>, StratError>;

#[allow(clippy::too_many_arguments)]
pub fn resolve_live_refit_train_window(
    dates: &[TradingDate],
    as_of_idx: usize,
    fit_window: DateRange,
    cadence_days: usize,
    fit_mode: FitMode,
    rolling_window_days: Option<usize>,
    effective_purge: usize,
    refit_mode: LiveRefitMode,
) -> Result<(usize, usize), StratError>;

pub fn walk_forward_windows(
    dates: &[TradingDate],
    fit: DateRange,
    inference: DateRange,
    cadence: usize,
) -> Result<Vec<DateWalkForwardChunk>, StratError>;
```

#### Exact Preconditions, Purge-Gap Invariants & Error Conditions

1. **`resolve_walkforward_windows`**:
   - **Preconditions**: `dates` is sorted ascending and non-empty; `fit_window.end() < inference_window.start()`.
   - **Resolution**:
     - `fit_start`: first index `i` where `dates[i] >= TradingDate::from(fit_window.start())`.
     - `fit_end`: last index `i` where `dates[i] <= TradingDate::from(fit_window.end())`.
     - `inf_start`: first index `i` where `dates[i] >= TradingDate::from(inference_window.start())`.
     - `inf_end`: last index `i` where `dates[i] <= TradingDate::from(inference_window.end())`.
   - **Errors (`StratError::InvalidRequest`)**: Empty `dates`; `fit_window.end() >= inference_window.start()`; empty intersection for `fit_window` or `inference_window` (`fit_start > fit_end` or `inf_start > inf_end`); or `fit_end >= inf_start` on the trading calendar.
   - **L3 Research Cutoff Seam (`LabError::Lookahead` preservation)**: `resolve_walkforward_windows` is deliberately **cutoff-free** so `alfars-strat` stays decoupled from L3 research epoch governance. Immediately after receiving `bounds`, L3 `alfars-lab` checks `if let Some(cut) = self.cutoff_date() && dates[bounds.inf_end] > TradingDate::from(cut)` and returns `LabError::Lookahead` (preserving the Python `LookaheadError` exception contract in `alfars-py/src/conversions.rs:182`).

2. **`build_walkforward_schedule`**:
   - **Preconditions**: `cadence_days >= 1`; `inf_start <= inf_end`; if `fit_mode == FitMode::Rolling`, `rolling_window_days` MUST be `Some(w)` with `w >= 1` (otherwise `StratError::InvalidRequest`).
   - **Chunk Generation**: Iterates `start = inf_start`, stepping by `cadence_days` up to `inf_end`:
     - `end = (start + cadence_days - 1).min(inf_end)`.
     - **Strict Purge-Gap Invariant**: `train_end = start.checked_sub(effective_purge + 1)` — guaranteeing `train_end + effective_purge < start` so no training label at `train_end` (spanning `effective_purge` future sessions) can overlap `start`. If `start <= effective_purge` or `train_end < fit_start`, returns `StratError::InvalidRequest`.
     - `train_start`:
       - `FitMode::Expanding`: `fit_start`.
       - `FitMode::Rolling`: `train_end.saturating_sub(w - 1).max(fit_start)`.
   - **Postcondition**: Output is non-empty; windows partition `[inf_start, inf_end]` contiguously without overlap; every window satisfies `fit_start <= train_start <= train_end` and `train_end + effective_purge < inf_start <= inf_end`.

3. **`resolve_live_refit_train_window`**:
   - **Live Execution Index Semantics**: At close of bar `as_of_idx`, predictions govern next-session execution `t_exec = as_of_idx + 1`. The strictest causally matured training date index is therefore `latest_causal_end = t_exec.checked_sub(effective_purge + 1)` (i.e., `as_of_idx.checked_sub(effective_purge)`), guaranteeing `train_end + effective_purge < t_exec`.
   - **Resolution by `LiveRefitMode`**:
     - `FixedFitWindow`: `train_end = fit_end.min(latest_causal_end)`.
     - `LatestExpanding`: `train_end = latest_causal_end`.
     - `AnchoredCadence`: Let `inf_anchor = fit_end + 1`. If `t_exec < inf_anchor`, falls back to `fit_end.min(latest_causal_end)`; otherwise snaps to the last cadence boundary `step_start = inf_anchor + ((t_exec - inf_anchor) / cadence_days) * cadence_days` and computes `train_end = step_start.checked_sub(effective_purge + 1)` (guaranteeing bit-exact refit alignment with `build_walkforward_schedule` on every date inside the backtest grid).
   - **`train_start` Resolution**: `fit_start` for `Expanding`; `train_end.saturating_sub(w - 1).max(fit_start)` for `Rolling` (requiring `rolling_window_days = Some(w >= 1)`).
   - **Errors (`StratError::InvalidRequest`)**: `dates.is_empty()`, `as_of_idx >= dates.len()`, `cadence_days == 0`, missing/zero `rolling_window_days` under `Rolling`, `fit_window` empty, `as_of_idx < effective_purge`, or `train_end < fit_start`.

4. **`walk_forward_windows`** (CR-082 calendar-date chunks):
   - **Preconditions**: `dates` sorted ascending; `cadence >= 1`; `fit` and `inference` non-empty subsets of `dates`; `fit.end()` is the immediate calendar predecessor of `inference.start()` (`fit_last + 1 == inf_first`).
   - **Chunk Generation**: Partitions `inference` rows into chunks of size `cadence`. For each chunk starting at `chunk_start_row` and ending at `chunk_end_row`:
     - `training_window = DateRange::new(dates[fit_first].date(), dates[chunk_start_row - 1].date())`
     - `inference_window = DateRange::new(dates[chunk_start_row].date(), dates[chunk_end_row].date())`
     - `inference_rows = chunk_end_row - chunk_start_row + 1`.
   - **Errors (`StratError::InvalidRequest`)**: Invalid cadence, empty windows, or non-contiguous `fit`/`inference` boundary.

### 2.3 Concrete Production Callers (`schedule`)

| Symbol | Concrete Production Callers |
|---|---|
| `FitMode` (`parse`, `as_str`) | `alfars-lab/src/strat_linear_research.rs:152,402,594,739`, `alfars-lab/src/strat_lgbm_research.rs:642,992,1175,1292`, `alfars-lab/src/pipeline_runner.rs:2511,2579`, `alfars-py/src/ns/strat.rs:803,990` |
| `LiveRefitMode` (`parse`, `as_str`) | `alfars-lab/src/strat_linear_research.rs:642,742`, `alfars-lab/src/strat_lgbm_research.rs:1225,1295`, `alfars-lab/src/pipeline_runner.rs:49,2572,2645` |
| `WalkForwardBounds` & `resolve_walkforward_windows` | `alfars-lab/src/strat_linear_research.rs:373`, `alfars-lab/src/strat_online_research.rs:389`, `alfars-lab/src/strat_lgbm_research.rs:917` |
| `WalkForwardWindow` & `build_walkforward_schedule` | `alfars-lab/src/strat_linear_research.rs:397`, `alfars-lab/src/strat_lgbm_research.rs:987` |
| `resolve_live_refit_train_window` | `alfars-lab/src/strat_linear_research.rs:734`, `alfars-lab/src/strat_lgbm_research.rs:1287` |
| `DateWalkForwardChunk` & `walk_forward_windows` | `alfars-lab/src/strat_run.rs:262,714,936,1465` |

---

## 3. `preprocess` — Zero-Copy Views, Row Transforms & Purged Labels

`preprocess` decouples `alfars-strat` from `alfars_data::PanelWire` via a zero-copy borrowed view (`FactorPanelView<'a>`), centralizes cross-sectional feature transforms and imputation, absorbs parallel feature matrix assembly (`prepare_feature_matrix`), and absorbs forward-return label evaluation (`compute_fwd_ret_plane`).

### 3.1 `FactorPanelView<'a>`

```rust
/// Zero-copy borrowed view over an aligned `(n_dates × n_instruments)` row-major factor panel.
#[derive(Debug, Clone, Copy)]
pub struct FactorPanelView<'a> {
    pub dates: &'a [TradingDate],
    pub instruments: &'a [InstrumentId],
    pub values: &'a [Option<f64>],
    pub missing: &'a [Option<MissingReason>],
}

impl<'a> FactorPanelView<'a> {
    pub const fn n_dates(&self) -> usize;
    pub const fn n_instruments(&self) -> usize;
    pub fn validate(&self) -> Result<usize, StratError>;
}
```

- **Shape Invariant (`validate`)**: `cells = dates.len().checked_mul(instruments.len())` must not overflow, `values.len() == cells`, and `missing.len() == cells`; otherwise returns `StratError::InvalidRequest`.
- **Decoupling Guarantee**: L3 `alfars-lab` constructs `FactorPanelView` via zero-copy slice borrowing from `alfars_data::PanelWire` or `FactorValueRecord` without copying any buffers and without `alfars-strat` depending on `alfars-data`.

### 3.2 `FeatureTransformKind` & `ImputePolicy`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FeatureTransformKind {
    None,
    #[default]
    CsRank,
    CsZScore,
    CsRankGauss,
}

impl FeatureTransformKind {
    pub fn parse(raw: &str) -> Result<Self, StratError>;
    pub const fn as_str(self) -> &'static str;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImputePolicy {
    #[default]
    Zero,
    Median,
    Drop,
}

impl ImputePolicy {
    pub fn parse(raw: &str) -> Result<Self, StratError>;
    pub const fn as_str(self) -> &'static str;
}
```

- **`FeatureTransformKind::parse`** (case-insensitive, trimmed): `"none"` | `"raw"` → `None`; `"cs_rank"` | `"rank"` → `CsRank`; `"cs_zscore"` | `"zscore"` → `CsZScore`; `"cs_rank_gauss"` | `"rank_gauss"` → `CsRankGauss`.
- **`ImputePolicy::parse`** (case-insensitive, trimmed): `"zero"` → `Zero`; `"median"` → `Median`; `"drop"` → `Drop`.

### 3.3 Cross-Sectional Row & Parallel Feature Matrix Kernels

```rust
/// Apply a cross-sectional transform in-place over finite entries of a single date row.
pub fn transform_cs_row_in_place(row: &mut [f64], transform: FeatureTransformKind);

/// Mask non-active cells to `NaN`, apply `transform`, and impute missing active cells per `impute`.
pub fn transform_and_impute_cs_row(
    vals: &[f64],
    mask: Option<&[bool]>,
    transform: FeatureTransformKind,
    impute: ImputePolicy,
) -> Vec<f64>;

/// Assemble and cross-sectionally transform an `(n_dates × n_assets × n_features)` row-major matrix.
///
/// Parallelizes across date rows via `rayon::par_chunks_mut`, honoring any caller-installed
/// `rayon::ThreadPool::install(...)` thread cap.
pub fn prepare_feature_matrix(
    panels: &[FactorPanelView<'_>],
    mask_active: Option<&[bool]>,
    transform: FeatureTransformKind,
    impute: Option<ImputePolicy>,
) -> Result<(Vec<f64>, Vec<Option<MissingReason>>), StratError>;
```

#### Behavioral Contract & Truth Tables

1. **`transform_cs_row_in_place`** delegates directly to `alfars_expr::kernels::cs::standardize_row_in_place`:
   - `FeatureTransformKind::None`: no-op.
   - `FeatureTransformKind::CsRank`: `CsStandardizeMode::Rank { lo: -0.5, hi: 0.5, singleton_zero: true }` (single finite observation maps to `0.0`, ties receive mid-rank).
   - `FeatureTransformKind::CsZScore`: `CsStandardizeMode::ZScore { ddof: 1, eps: 1e-12 }` (fewer than 2 finite values or `std <= 1e-12` yields `NaN`).
   - `FeatureTransformKind::CsRankGauss`: `CsStandardizeMode::RankGauss { mode: RankGaussMode::VanDerWaerden }` (`Φ⁻¹(rank / (n + 1))`, exact Acklam rational inverse-normal).
2. **`transform_and_impute_cs_row`**:
   - Precondition: `mask.map_or(true, |m| m.len() == vals.len())`. Non-active or non-finite entries are zeroed to `f64::NAN` prior to transform.
   - After `transform_cs_row_in_place(&mut out, transform)`:
     - `ImputePolicy::Zero`: every active cell (`mask[i] == true`) that is non-finite is replaced with `0.0`; inactive cells remain `f64::NAN`.
     - `ImputePolicy::Median`: collects finite active values and computes `med = alfars_expr::kernels::cs::sorted_quantile(&finite, 0.5)` (falling back to `0.0` if no finite active value exists); replaces non-finite active cells with `med`; inactive cells remain `f64::NAN`.
     - `ImputePolicy::Drop`: leaves non-finite active cells as `f64::NAN`.
3. **`prepare_feature_matrix`**:
   - **Preconditions**: `panels` non-empty; every `FactorPanelView` passes `validate()` and shares identical `dates` and `instruments`; if `mask_active` is `Some(m)`, `m.len() == n_dates * n_assets`. Otherwise returns `StratError::InvalidRequest`.
   - **Hard-Reason Masking**: For each cell `(t, a)`, if `mask_active[cell] == Some(false)` or any input panel carries `Some(MissingReason::NotTradable)` or `Some(MissingReason::NotInUniverse)`, the cell is excluded from cross-sectional transforms and receives `NotTradable` (highest precedence) or `NotInUniverse` in the returned `missing` mask.
   - **Crucial `impute: Option<ImputePolicy>` Semantics** (preserving linear vs. LightGBM parity):

| `impute` Argument | Typical Caller | Missing Active Feature Entry `(t, a, k)` | Resulting Cell Missing Status `(t, a)` |
|---|---|---|---|
| `None` | LightGBM (`strat_lgbm_research.rs:1003,1302`) | Left as `f64::NAN` for LightGBM's native missing-value split routing | `None` if **at least 1** feature is finite; `Some(MissingReason::Missing)` only if **all** features are non-finite |
| `Some(ImputePolicy::Zero)` | Linear (`strat_linear_research.rs:423,745`) | Replaced with `0.0` (only when active) | `None` (all active cells finite) |
| `Some(ImputePolicy::Median)` | Linear (`strat_linear_research.rs:423,745`) | Replaced with per-(date, feature) `alfars_expr::kernels::cs::sorted_quantile(&finite, 0.5)` (or `0.0` if all-NaN) | `None` (all active cells finite) |
| `Some(ImputePolicy::Drop)` | Linear (`strat_linear_research.rs:423,745`) | Left as `f64::NAN` | `Some(MissingReason::Missing)` if **any** feature `k` is non-finite |

   - **Determinism**: Each date row `t` is computed independently inside `rayon::par_chunks_mut`; results are bit-for-bit identical for any thread count (`1..=N`).

### 3.4 Purged Forward-Return Label Kernel

```rust
/// Compute a dense row-major `(n_dates × n_assets)` forward-return plane from a validated
/// `alfars_expr::parser::LabelFwdNode` and a dense price plane.
pub fn compute_fwd_ret_plane(
    node: &alfars_expr::parser::LabelFwdNode,
    price_plane: &[f64],
    n_dates: usize,
    n_assets: usize,
) -> Result<Vec<f64>, StratError>;
```

- **Preconditions**: `price_plane.len() == n_dates.checked_mul(n_assets)` and `node.horizon >= 1`; otherwise returns `StratError::InvalidRequest`.
- **Exact Semantics**:
  - Output initialized to `f64::NAN` of length `n_dates * n_assets`.
  - `LabelFwdOpKind::Forward`: for `t in 0..n_dates.saturating_sub(h)` and each asset `a`, `p0 = price_plane[t * n_assets + a]`, `p1 = price_plane[(t + h) * n_assets + a]`; if `p0.is_finite() && p1.is_finite() && p0 > 0.0 && p1 > 0.0`, writes `p1 / p0 - 1.0`, else `f64::NAN`. Trailing `h` rows remain `f64::NAN`.
  - `LabelFwdOpKind::CloseToClose`: for `t in h..n_dates` and each asset `a`, `p0 = price_plane[(t - h) * n_assets + a]`, `p1 = price_plane[t * n_assets + a]`; if `p0.is_finite() && p1.is_finite() && p0 > 0.0 && p1 > 0.0`, writes `p1 / p0 - 1.0`, else `f64::NAN`. Leading `h` rows remain `f64::NAN`.

### 3.5 Concrete Production Callers (`preprocess`)

| Symbol | Concrete Production Callers |
|---|---|
| `FactorPanelView<'a>` | `alfars-strat/src/synthesis.rs`, `alfars-strat/src/online.rs`, `alfars-lab/src/strat_preview.rs:311`, `alfars-lab/src/strat_linear_research.rs:423,745`, `alfars-lab/src/strat_lgbm_research.rs:999,1298`, `alfars-lab/src/strat_online_research.rs:473,756` |
| `FeatureTransformKind` (`parse`, `as_str`) | `alfars-lab/src/strat_linear_research.rs:162`, `alfars-lab/src/strat_lgbm_research.rs:646`, `alfars-lab/src/strat_online_research.rs:84`, `alfars-lab/src/live_predict.rs:16`, `alfars-lab/src/pipeline_runner.rs:537,2580,2653`, `alfars-py/src/ns/strat.rs:804,991,1113` |
| `ImputePolicy` (`parse`, `as_str`) | `alfars-lab/src/strat_linear_research.rs:163`, `alfars-lab/src/strat_lgbm_research.rs:1350`, `alfars-lab/src/live_predict.rs:16`, `alfars-py/src/ns/strat.rs:993` |
| `transform_cs_row_in_place` | `alfars-strat/src/{synthesis,preprocess,online}.rs`, `alfars-lab/src/strat_lgbm_research.rs:1375` |
| `transform_and_impute_cs_row` | `alfars-strat/src/{linear,online}.rs`, `alfars-lab/src/live_predict.rs:143` |
| `prepare_feature_matrix` | `alfars-lab/src/strat_linear_research.rs:423,745`, `alfars-lab/src/strat_lgbm_research.rs:999,1298` |
| `compute_fwd_ret_plane` | `alfars-lab/src/strat_label.rs:945` |

---

## 4. `synthesis` — Preview Blending & Live Row Synthesis

`synthesis` implements pure cross-sectional multi-factor blending over zero-copy `FactorPanelView<'a>` panels and single-bar live signal vectors. It has **zero** dependency on `legacy::factor_warehouse::BuiltinMethod` or `alfars-data`.

### 4.1 `PreviewMethod` & `MissingPolicy`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewMethod {
    EqualWeight,
    RankAverage,
    ZScoreAverage,
    RankGaussAverage,
}

impl PreviewMethod {
    pub fn parse(raw: &str) -> Result<Self, StratError>;
    pub const fn as_str(self) -> &'static str;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MissingPolicy {
    #[default]
    Renormalize,
    Zero,
    Drop,
}

impl MissingPolicy {
    pub fn parse(raw: &str) -> Result<Self, StratError>;
}
```

- **`PreviewMethod::parse`** (case-insensitive, trimmed): `"equal_weight"` → `EqualWeight`; `"rank_average"` | `"rank_avg"` → `RankAverage`; `"zscore_average"` | `"zscore_avg"` → `ZScoreAverage`; `"rank_gauss_average"` | `"rank_gauss_avg"` → `RankGaussAverage`.
- **`MissingPolicy::parse`** (case-insensitive, trimmed): `"renormalize"` → `Renormalize`; `"zero"` → `Zero`; `"drop"` → `Drop`.

### 4.2 Synthesis Functions

```rust
/// Unweighted preview blend with `MissingPolicy::Renormalize` and no external participation mask.
pub fn preview(
    method: PreviewMethod,
    panels: &[FactorPanelView<'_>],
    max_bytes: usize,
) -> Result<SignalValues, StratError>;

/// Full preview blend with optional non-negative factor weights, participation mask, and missing policy.
pub fn preview_ext(
    method: PreviewMethod,
    panels: &[FactorPanelView<'_>],
    weights: Option<&[f64]>,
    mask: Option<&[bool]>,
    missing_policy: MissingPolicy,
    max_bytes: usize,
) -> Result<SignalValues, StratError>;

/// Blend multiple unlagged bar-`as_of` cross-sectional signal vectors for live/pseudo-prod inference.
pub fn blend_live_rows(
    rows: &[Vec<f64>],
    method: &str,
    weights: Option<&[f64]>,
    mask: Option<&[bool]>,
) -> Result<Vec<f64>, StratError>;
```

#### Memory Budget & Axis Preconditions (`preview` / `preview_ext`)
- `panels` must be non-empty; every panel must pass `validate()` and share exact `dates` and `instruments`.
- If `weights` is `Some(w)`: `w.len() == panels.len()`, every `w[k]` finite and `>= 0.0`, and `sum(w) > 0.0` (normalized internally to `w[k] / sum(w)`).
- If `mask` is `Some(m)`: `m.len() == cells`.
- Memory guard: `required_bytes` (output `values` + `missing` + per-date working buffers) is checked against `max_bytes`; exceeding `max_bytes` returns `StratError::ResourceLimit { requested, limit: max_bytes as u64, stage: StratStage::SignalAssembly }`.

#### Missing-Value & Transform Truth Table (`preview_ext`)

1. **Per-Factor Cross-Sectional Standardization** (applied per date `t` over active cells where `mask` is not `false` and no hard missing reason applies):
   - `EqualWeight`: raw finite values unchanged.
   - `RankAverage`: `alfars_expr::kernels::cs::standardize_row_in_place(&mut buf, CsStandardizeMode::Rank { lo: -0.5, hi: 0.5, singleton_zero: false })`.
     > **Singleton Parity Note**: `RankAverage` intentionally sets `singleton_zero: false` (a single finite observation yields `NaN`), preserving exact bit-parity with baseline `assign_percentiles` (`n < 2 ⇒ NaN`). By contrast, `FeatureTransformKind::CsRank` (used by `linear` / `online` feature matrices) sets `singleton_zero: true` (single finite observation yields `0.0`).
   - `ZScoreAverage`: `CsStandardizeMode::ZScore { ddof: 1, eps: 1e-12 }`.
   - `RankGaussAverage`: `CsStandardizeMode::RankGauss { mode: RankGaussMode::VanDerWaerden }`.

2. **Cell-Level Combining & Missing Reason Precedence**:

| Cell Condition | `MissingPolicy::Renormalize` | `MissingPolicy::Zero` | `MissingPolicy::Drop` | Output `missing[cell]` |
|---|---|---|---|---|
| Any panel has `NotTradable` | `NaN` | `NaN` | `NaN` | `Some(MissingReason::NotTradable)` |
| No `NotTradable`, but `mask[cell] == Some(false)` or any panel has `NotInUniverse` | `NaN` | `NaN` | `NaN` | `Some(MissingReason::NotInUniverse)` |
| Active; all `K` factors finite | `Σ w_k x_k / Σ w_k` | `Σ w_k x_k` | `Σ w_k x_k` | `None` |
| Active; subset `S ⊂ {0..K}` finite (`Σ_{k∈S} w_k > 0`) | `Σ_{k∈S} w_k x_k / Σ_{k∈S} w_k` | `Σ_{k∈S} w_k x_k` (missing treated as `0.0`) | `NaN` | `None` (`Renormalize`/`Zero`); `Some(MissingReason::Missing)` (`Drop`) |
| Active; subset finite has `Σ_{k∈S} w_k == 0` or `S = ∅`, and any panel has `MissingReason::Zero` | `NaN` | `0.0` (if `S ≠ ∅`) else `NaN` | `NaN` | `Some(MissingReason::Zero)` when `NaN` |
| Active; `S = ∅` and no `Zero` reason | `NaN` | `NaN` | `NaN` | `Some(MissingReason::Missing)` |

3. **`blend_live_rows` Semantics** (absorbed from `alfars-lab/src/live_predict.rs:344-426`):
   - Supported `method` tokens (case-insensitive, trimmed):
     - `"rank_average"` | `"rank_avg"`: transforms each row via `FeatureTransformKind::CsRank` (`singleton_zero: true`), then renormalized weighted average over finite entries (`den > 1e-12`).
     - `"zscore_average"` | `"zscore_avg"` | `"zscore_weighted"`: transforms each row via `FeatureTransformKind::CsZScore`, then renormalized weighted average (`den > 1e-12`).
     - `"rank_gauss_average"` | `"rank_gauss_avg"`: transforms each row via `FeatureTransformKind::CsRankGauss`, then renormalized weighted average (`den > 1e-12`).
     - `"equal_weight"` | `"average"`: raw rows, renormalized weighted average (`den > 1e-12`).
     - `"weighted_sum"` | `"linear"`: raw rows, **unnormalized** weighted sum `Σ w_k x_k` over finite entries (does **not** divide by `Σ w_k`; returns `NaN` when no finite entry has `|w_k| > 0` or `count == 0`).
   - Any other `method` string, empty `rows`, ragged row lengths, weight count mismatch, non-finite weight, or mask length mismatch returns `StratError::InvalidRequest`.

### 4.3 Concrete Production Callers (`synthesis`)

| Symbol | Concrete Production Callers |
|---|---|
| `PreviewMethod` (`parse`, `as_str`) | `alfars-lab/src/strat_preview.rs:76-77,97,120`, `alfars-lab/src/strat_linear_research.rs:356`, `alfars-lab/src/strat_online_research.rs:366`, `alfars-lab/src/strat_lgbm_research.rs:894`, `alfars-py/src/ns/strat.rs:436` |
| `MissingPolicy` (`parse`) | `alfars-lab/src/strat_preview.rs:89,100,123`, `alfars-lab/src/strat_linear_research.rs:359`, `alfars-lab/src/strat_online_research.rs:369`, `alfars-lab/src/strat_lgbm_research.rs:897`, `alfars-py/src/ns/strat.rs:438` |
| `preview` & `preview_ext` | `alfars-lab/src/strat_preview.rs:312` (`preview_ext`; `preview` delegates to `preview_ext` for unweighted research baselines) |
| `blend_live_rows` | `alfars-lab/src/pipeline_runner.rs:2756` |

---

## 5. Stage 1a Direct-Deletion Manifest

The following dead modules, symbols, and duplicate wrappers have **zero external production callers** (or migrate directly to L0b / `alfars-expr`) and are **deleted directly** in ADR-011 Stage 1a without quarantine:

| Deleted Item | Baseline Location | Caller Audit / Replacement |
|---|---|---|
| `stream.rs` (`FitAccumulator`, `L3Degradation`, `plan_l3_fit`, `StreamCombiner`) | `crates/alfars-strat/src/stream.rs` | **0 external callers**; delete file and `StratError::DegradedFit`. |
| `model/linear.rs` (`LinearModel`) | `crates/alfars-strat/src/model/linear.rs` | **0 external callers**; superseded by `linear` (`linear_wf.rs`). |
| `online.rs` (`MwuConfig`, `MwuLoss`, `InitWeights`) | `crates/alfars-strat/src/online.rs` | **0 external callers**; superseded by `online` (`online_expert.rs`). |
| `WeightLedger` | `crates/alfars-strat/src/weight.rs` | **0 external callers**; delete struct while moving active `WeightVersion`/`WeightAdjustmentRecord`/`AdjustmentTrigger`/`BuiltinPayload` into `legacy::factor_warehouse`. |
| `SynthesisParamVersion` | `crates/alfars-strat/src/version.rs` | **0 external callers**; delete enum while moving active `SynthesisParamVersionId` into `legacy::factor_warehouse`. |
| Dead `StratContract` methods (`fit`, `combine`, `stream`, `resolve_missing`, `window_from_factors`, `panel_from_factors`, `preview`, `preview_ext`) | `crates/alfars-strat/src/contract.rs`, `synthesis.rs` | **0 external callers** for the 6 `FactorValue` methods/helpers; `preview` / `preview_ext` become free functions in `synthesis.rs`. Remaining declarative fingerprint struct moves to `legacy::factor_warehouse::LegacyStratContract`. |
| Dead `synthesis.rs` `FactorValue` synthesis paths (`Shape`, `validate_factors`, `fit_synthesis`, `combine_factors`, `resolve_missing`) | `crates/alfars-strat/src/synthesis.rs:23,28,1185,1284,2187` | **0 external callers**; eliminates `ndarray` dependency from `alfars-strat`. |
| 7 unused `BuiltinMethod` variants (`SignalWeighted`, `ICIRWeighted`, `FactorZooCompress`, `RidgeCombine`, `StateAware`, `FactorComfortZone`, `Mwu`) | `crates/alfars-strat/src/method.rs:15-54` | **0 external callers** for the 7 dead variants; slimmed 4-variant `BuiltinMethod` (`EqualWeight`, `RankAverage`, `ICWeighted`, `InverseVolatility`) moves to `legacy::factor_warehouse`. |
| Duplicate `assign_percentiles` | `crates/alfars-strat/src/synthesis.rs:121` | Replace sole external call at `alfars-lab/src/strat_library_research.rs:1319` with `alfars_expr::kernels::cs::standardize_row_in_place(&mut buf, CsStandardizeMode::Rank { lo: 0.0, hi: 1.0, singleton_zero: false })` and delete `assign_percentiles`. |
| `signal.rs` & `contract.rs` L0b re-export shims | `crates/alfars-strat/src/signal.rs:1-3`, `contract.rs:14,16,46` | Direct-cut: downstream callers import `InfoSet`, `Signal`, `SignalArtifactRef`, `SignalCtx`, `SignalError`, `SignalHealth`, `SignalValues`, `SignalMapping`, `MappingShape`, `SignConvention` from `alfars_contracts::alpha::signal` and `StratId`, `SamplingSemantics` from `alfars_contracts::domain_ids::strat_risk` (full migration table in [legacy.md](legacy.md#5-l0b-direct-cut-migration-table-signalrs--alfars-contracts)). |

---

## 6. Future Extensions (Do Not Implement Yet)

- **Multi-horizon label transforms**: Extending `compute_fwd_ret_plane` with custom volatility-scaled or excess-return label nodes is deferred until `alfars-expr::parser` introduces a corresponding label AST node with a concrete production caller.
- **Parallel preview synthesis**: `preview_ext` currently processes date rows sequentially; `rayon` parallelization over dates is deferred until benchmarks demonstrate preview synthesis is a bottleneck on multi-thousand-asset panels.
