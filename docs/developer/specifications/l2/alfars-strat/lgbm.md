# `alfars-strat::lgbm` Specification

> Layer: **L2 Pure-Compute Alpha Modeling Plane (`alfars-strat` LightGBM Isolation)** · Architecture: [alfars-strat.md](../../../architecture/modules/l2/alfars-strat.md) · Governing ADR: [ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md)

This specification defines the public contracts for the LightGBM isolation subtree (`lgbm.rs` ← `lgbm/{params, ffi, booster}.rs`), the zero-I/O `FeatureColumnSource` trait port that ejects disk scratch files to L3 `alfars-lab`, the sole audited `unsafe` C-API file boundary (`lgbm/ffi.rs`), and the Stage 1b deletion manifest removing fake `ModelContract` / `ModelRegistry` polymorphism.

## Compliance Baseline

- **Strict Acyclic Submodule DAG**: `lgbm/params.rs` → `{error}`; `lgbm/ffi.rs` → `{error, lgbm::FeatureColumnSource, lgbm::params}`; `lgbm/booster.rs` → `{error, lgbm::FeatureColumnSource, lgbm::params, lgbm::ffi}`. Zero `ffi → booster` back-edges and zero `core → legacy` imports.
- **Zero CR-082 Warehouse Dependencies**: `lgbm/{params, ffi, booster}` MUST NEVER import `StratTrainingBatch`, `LgbmArtifactSeries`, `LgbmWindowArtifact`, `ModelSnapshot`, or any other CR-082 carrier (those live strictly in `legacy::factor_warehouse`).
- **Zero Physical Disk / OS I/O**: `alfars-strat` removes `alfars-persistence`, `std::fs`, and `std::path` completely. Disk-backed feature column spilling (`FeatureColumns`, `ScratchDirectory`) relocates to L3 `alfars-lab` and plugs into `lgbm` solely through the read-only `FeatureColumnSource` trait.
- **Sole Audited `unsafe` File**: Crate root `crates/alfars-strat/src/lib.rs` sets `#![deny(unsafe_code)]`; `lgbm/ffi.rs` is the **sole** file in `alfars-strat` permitted to carry `#![allow(unsafe_code, reason = "...")]` and the sole `alfars-strat` entry in `tools/policy.toml [unsafe_audit.allowed_files]`.
- **Single Owner of `lightgbm3` / `lightgbm3-sys`**: No other workspace crate may depend on `lightgbm3` or `lightgbm3-sys`.

---

## 1. `lgbm` Root — Zero-I/O `FeatureColumnSource` Port & L3 Relocation

### 1.1 `FeatureColumnSource` Trait

```rust
/// Zero-I/O, read-only columnar feature source consumed by LightGBM block dataset assembly.
///
/// Object-safe so callers may supply either stack-backed in-memory matrices or L3 disk-spilled
/// column stores without coupling `alfars-strat` to filesystem or scratch-directory primitives.
pub trait FeatureColumnSource {
    /// Number of feature columns.
    fn features(&self) -> usize;

    /// Total number of rows addressable in `0..self.rows()`.
    fn rows(&self) -> usize;

    /// Verify internal invariants (integrity hashes, sealed state, or buffer bounds) prior to
    /// and immediately following C-API training.
    fn validate(&self) -> Result<(), StratError>;

    /// Stream `(sample_position, value)` pairs for `feature` at each row index in `rows`.
    fn gather_column(
        &self,
        feature: usize,
        rows: &[usize],
        consume: &mut dyn FnMut(usize, f64),
    ) -> Result<(), StratError>;

    /// Materialize a contiguous row-major `(rows.len() × self.features())` block for inference.
    fn read_rows(&self, rows: &[usize]) -> Result<Vec<f64>, StratError>;
}
```

#### Exact Preconditions & Invariants
- `features() >= 1` and `rows() >= 1` for any valid training source; `validate()` MUST fail with `StratError::InvalidRequest` or `StratError::ArtifactMismatch` if underlying storage was not sealed, truncated, or corrupted.
- `gather_column(feature, rows, consume)`: invokes `consume(position, value)` for `position in 0..rows.len()` with the feature value at `(rows[position], feature)`. Out-of-bounds `feature >= self.features()` or `row >= self.rows()` returns `StratError::InvalidRequest`.
- `read_rows(rows)`: returns a `Vec<f64>` of exact length `rows.len() * self.features()` in row-major order.

### 1.2 L3 `alfars-lab` Disk `FeatureColumns` Relocation Contract

During Stage 1b, `crates/alfars-strat/src/model/columns.rs` (disk-backed `FeatureColumns` using `alfars_persistence::ScratchDirectory` + `std::fs::File`, plus `bounded_real` scratch helpers) is relocated into L3 `crates/alfars-lab/src/` (retaining `scratch_file`, `write_column`, `seal`, `read_column`, `write_order`, `read_order`) and implements `alfars_strat::lgbm::FeatureColumnSource`.

- **Concrete Production Callers**:
  - `alfars-strat/src/lgbm/ffi.rs` (`dataset` builder calling `features`, `rows`, `validate`, `gather_column`)
  - `alfars-strat/src/lgbm/booster.rs` (`fit_native_columns` calling `features`, `rows`, `validate`, `read_rows`)
  - `alfars-lab/src/strat_library_research.rs:18,1225,1327,1357,1507` (constructs disk `FeatureColumns`, passes `&columns` as `&dyn FeatureColumnSource` to `fit_native_columns`)
  - `alfars-lab/src/strat_catalog.rs:242,639` (disk column cache & order read/write)
  - `alfars-lab/src/strat_research_spill.rs:7,20,89` (bounded scratch-file spill lifecycle)

---

## 2. `lgbm::params` — Training Declarations, Overrides & Monotone/JSON Resolvers

`lgbm::params` owns pinned native LightGBM build metadata, CR-082 training parameter declarations, research hyperparameter overrides, and the monotone-constraint & JSON parameter resolvers absorbed from `alfars-lab/src/{strat_lgbm_research.rs, pipeline_runner.rs}`.

### 2.1 Constants & `LgbmTrainingDecl`

```rust
pub const NATIVE_LGBM_PACKAGE_VERSION: &str = "lightgbm3-1.0.10/lightgbm3-sys-1.0.8/lightgbm-4.6.0";

pub fn native_lgbm_producer_code_hash() -> &'static str; // delegates to alfars_core::provenance::git_hash()

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LgbmTrainingDecl {
    pub cadence_days: usize,
    #[serde(deserialize_with = "deserialize_string_map")]
    pub parameters: std::collections::BTreeMap<String, String>,
    pub seed: u64,
    pub num_threads: usize,
    pub histogram_pool_size_mb: usize,
    pub package_version: String,
    pub producer_code_hash: String,
    pub max_model_bytes_per_window: usize,
    pub max_artifact_series_bytes: usize,
}

impl LgbmTrainingDecl {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cadence_days: usize,
        parameters: std::collections::BTreeMap<String, String>,
        seed: u64,
        num_threads: usize,
        histogram_pool_size_mb: usize,
        max_model_bytes_per_window: usize,
        max_artifact_series_bytes: usize,
    ) -> Result<Self, StratError>;

    pub fn validate(&self) -> Result<(), StratError>;
    pub fn validate_submission(&self) -> Result<(), StratError>;
}

/// Convert a validated `LgbmTrainingDecl` into the JSON parameter object consumed by `lightgbm3`.
pub fn native_lightgbm_parameters(declaration: &LgbmTrainingDecl) -> Result<serde_json::Value, StratError>;

/// Returns `true` for `"multiclass"` and `"multiclassova"`.
pub fn is_multiclass_objective(objective: &str) -> bool;
```

#### `LgbmTrainingDecl` Validation Invariants (`StratError::InvalidRequest`)
- Strict 16-key parameter allowlist (`objective`, `metric`, `boosting_type`, `num_leaves`, `max_depth`, `learning_rate`, `n_estimators`, `min_data_in_leaf`, `feature_fraction`, `bagging_fraction`, `bagging_freq`, `lambda_l1`, `lambda_l2`, `max_bin`, `deterministic`, `force_col_wise`); duplicate keys rejected by `deserialize_string_map`.
- `cadence_days >= 1`, `num_threads == 1`, `package_version == NATIVE_LGBM_PACKAGE_VERSION`, `max_bin == "255"`, `min_data_in_leaf >= 20`.
- `native_lightgbm_parameters` translates `"n_estimators"` → `"num_iterations"`, parses bool/int/float strings into typed JSON scalars, and forces `verbosity = -1`, `device_type = "cpu"`, `feature_pre_filter = false`.

### 2.2 `ResearchLgbmParams`

```rust
#[derive(Debug, Clone)]
pub struct ResearchLgbmParams {
    pub objective: String,
    pub metric: String,
    pub boosting_type: String,
    pub num_leaves: usize,
    pub max_depth: i32,
    pub learning_rate: f64,
    pub n_estimators: usize,
    pub min_data_in_leaf: usize,
    pub feature_fraction: f64,
    pub bagging_fraction: f64,
    pub bagging_freq: usize,
    pub lambda_l1: f64,
    pub lambda_l2: f64,
    pub max_bin: usize,
    pub deterministic: bool,
    pub force_col_wise: bool,
    pub seed: u64,
    pub num_threads: usize,
    pub histogram_pool_size_mb: usize,
    pub include_model_text: bool,
    pub num_class: Option<usize>,
    pub monotone_constraints: Option<Vec<i8>>,
}

impl ResearchLgbmParams {
    pub fn defaults(n_estimators: usize) -> Self;
    pub fn apply_overrides(
        &mut self,
        overrides: &std::collections::BTreeMap<String, String>,
    ) -> Result<(), StratError>;
    pub fn validate(&self) -> Result<(), StratError>;
    pub fn to_json(&self) -> serde_json::Value;
    pub(crate) fn to_booster_json(&self) -> serde_json::Value;
}
```

#### Key Behavioral Invariants (`ResearchLgbmParams`)
- **Sklearn Alias Resolution (`apply_overrides`)**: Maps `min_child_samples` → `min_data_in_leaf`, `colsample_bytree` → `feature_fraction`, `subsample` → `bagging_fraction`, `subsample_freq` → `bagging_freq`, `reg_alpha` → `lambda_l1`, `reg_lambda` → `lambda_l2`, `random_state` → `seed`, `num_iterations` → `n_estimators`. Unknown keys return `StratError::InvalidRequest`.
- **Bagging Auto-Enable**: If `bagging_fraction < 1.0` and `bagging_freq` was not explicitly provided (`bagging_freq == 0`), `apply_overrides` sets `bagging_freq = 1` so LightGBM does not silently ignore subsampling.
- **Multiclass Default Metric**: When `is_multiclass_objective(&self.objective)` is true and `metric` was not explicitly overridden (still `"l2"`), sets `metric = "multi_logloss"`. `validate()` requires `num_class >= Some(3)` for multiclass objectives and rejects `num_class.is_some()` for non-multiclass objectives.
- **Booster CSV Serialization (`to_booster_json`)**: Emits `monotone_constraints` as a comma-separated string (`"1,-1,0"`) rather than a JSON array so `lightgbm3`'s `k=v` formatter matches LightGBM C++ `StringToArray<int8_t>` without bracket parsing errors.

### 2.3 Absorbed Monotone Constraint & JSON Parameter Resolvers

Absorbed from `alfars-lab/src/strat_lgbm_research.rs:698-747` and `alfars-lab/src/pipeline_runner.rs:338-485`:

```rust
/// Parsed representation of `monotone_constraints` from declarative JSON / Python inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedMonotoneConstraints {
    Positional(Vec<i8>),
    Named(std::collections::BTreeMap<String, i8>),
}

/// Resolve positional or named monotone constraints against ordered `feature_names`.
///
/// Validates every value ∈ `{-1, 0, 1}`, checks positional length == `feature_names.len()`,
/// rejects unknown named feature keys (leaving unspecified features at `0`), and returns
/// `Ok(None)` when no constraint is active (all `0` or neither map nor slice provided).
pub fn resolve_lgbm_monotone_constraints(
    feature_names: &[String],
    positional: Option<&[i8]>,
    named: Option<&std::collections::BTreeMap<String, i8>>,
) -> Result<Option<Vec<i8>>, StratError>;

/// Parse a JSON value (array of `-1|0|1` ints, object `{feature: -1|0|1}`, or CSV string)
/// into `ParsedMonotoneConstraints`. Rejects booleans, floats, empty containers, or values ∉ `{-1, 0, 1}`.
pub fn parse_monotone_from_json_value(
    value: &serde_json::Value,
) -> Result<ParsedMonotoneConstraints, StratError>;

/// Canonicalize `ParsedMonotoneConstraints` back into `serde_json::Value` (array or object).
pub fn monotone_to_json_value(constraints: &ParsedMonotoneConstraints) -> serde_json::Value;

/// Convert a JSON `lgbm_params` map into the `BTreeMap<String, String>` expected by `ResearchLgbmParams::apply_overrides`.
///
/// Formats `monotone_constraints` arrays as CSV (`"1,0,-1"`) and rejects nested objects/nulls.
pub fn json_lgbm_params_to_string_map(
    params: &std::collections::BTreeMap<String, serde_json::Value>,
) -> Result<std::collections::BTreeMap<String, String>, StratError>;
```

### 2.4 Concrete Production Callers (`lgbm::params`)

| Symbol | Concrete Production Callers |
|---|---|
| `NATIVE_LGBM_PACKAGE_VERSION` & `native_lgbm_producer_code_hash` | `alfars-strat/src/lgbm/params.rs`, `alfars-strat/src/legacy/factor_warehouse.rs`, `alfars-lab/src/strat_run.rs:1469`, `alfars-lab/src/strat_library_research.rs:1476` |
| `LgbmTrainingDecl` (`new`, `validate`, `validate_submission`) | `alfars-strat/src/lgbm/{ffi,booster}.rs`, `alfars-strat/src/legacy/factor_warehouse.rs`, `alfars-lab/src/strat_library_research.rs:1472`, `alfars-py/src/strat.rs:241` |
| `native_lightgbm_parameters` | `alfars-strat/src/lgbm/{ffi,booster}.rs` |
| `is_multiclass_objective` | `alfars-strat/src/lgbm/{params,booster}.rs`, `alfars-lab/src/strat_lgbm_research.rs:943,1268` |
| `ResearchLgbmParams` (`defaults`, `apply_overrides`, `validate`, `to_json`) | `alfars-lab/src/strat_lgbm_research.rs:867,1244`, `alfars-strat/src/lgbm/booster.rs` |
| `resolve_lgbm_monotone_constraints` | `alfars-lab/src/strat_lgbm_research.rs:877,1252` |
| `ParsedMonotoneConstraints` & `parse_monotone_from_json_value` | `alfars-lab/src/pipeline_runner.rs:442`, `alfars-py/src/pipeline.rs:719` |
| `monotone_to_json_value` | `alfars-py/src/pipeline.rs:756,771,848,855` |
| `json_lgbm_params_to_string_map` | `alfars-lab/src/pipeline_runner.rs:495` |

---

## 3. `lgbm::ffi` — Sole Audited LightGBM C-API FFI Boundary

`lgbm::ffi` isolates every raw `lightgbm3_sys` C-API call behind RAII handle guards and bounded memory accounting.

### 3.1 Safety & Policy Contract

- File header: `#![allow(unsafe_code, reason = "Audited LightGBM C-API block dataset and booster FFI per ADR-011")]`.
- `tools/policy.toml [unsafe_audit.allowed_files]`: replaces `crates/alfars-strat/src/model/gbdt_blocks.rs` with `crates/alfars-strat/src/lgbm/ffi.rs`.
- Every `unsafe` block MUST carry an explicit `// SAFETY:` comment proving pointer validity, NUL-termination of `CString` parameters, non-null handle ownership, and exact buffer sizes.
- Raw `DatasetHandle` and `BoosterHandle` MUST be wrapped in private RAII structs implementing `Drop` (`LGBM_DatasetFree`, `LGBM_BoosterFree`) so error early-returns can never leak native allocations.

### 3.2 Public Items & Acyclic `ffi ← booster` Seam

```rust
/// Row block size used for bounded streaming prediction over `FeatureColumnSource`.
pub const FEATURE_BLOCK_ROWS: usize = 4096;

/// Logical native memory estimate in bytes (excluding undocumented C++ allocator overhead):
/// dataset bins (~4 B/cell) + learner vectors (~128 B/row) + histogram pool (`histogram_mb << 20`).
/// Returns `None` on overflow or if `rows > i32::MAX` / `features == 0` / `features > i32::MAX`.
pub fn training_allocation(rows: usize, features: usize, histogram_mb: usize) -> Option<usize>;

/// Internal crate seam: construct C-API dataset column-by-column from `FeatureColumnSource`,
/// train the LightGBM booster for `n_estimators` iterations, serialize model text within
/// `declaration.max_model_bytes_per_window`, extract gain feature importances, and drop all
/// native training handles before returning `(model_bytes, feature_importance)`.
pub(super) fn train_columns_raw(
    declaration: &LgbmTrainingDecl,
    columns: &dyn FeatureColumnSource,
    rows: &[usize],
    labels: &[f32],
) -> Result<(Vec<u8>, Vec<f64>), StratError>;
```

> **Cycle-Breaking Split (`ffi` ← `booster`)**: In the baseline codebase, `model/gbdt_blocks.rs:14` imported `FittedLgbmPredictor` and `NativeLgbmFit` from `model/gbdt.rs`. Under ADR-011's strictly acyclic `params ← ffi ← booster` DAG, `lgbm/ffi.rs` owns **only** `FEATURE_BLOCK_ROWS`, `training_allocation`, and `pub(super) fn train_columns_raw` (zero imports from `lgbm/booster.rs`). The 100%-safe post-training prediction and restart-parity verification loop lives in `lgbm/booster.rs::fit_native_columns` (keeping safe prediction code outside the `unsafe`-allowed file).

### 3.3 Concrete Production Callers (`lgbm::ffi`)

| Symbol | Concrete Production Callers |
|---|---|
| `FEATURE_BLOCK_ROWS` | `alfars-strat/src/lgbm/booster.rs` (`fit_native_columns`), `alfars-lab/src/strat_research_allocation.rs:253` |
| `training_allocation` | `alfars-lab/src/strat_research_allocation.rs:187` |
| `pub(super) fn train_columns_raw` | `alfars-strat/src/lgbm/booster.rs` (`fit_native_columns`) |

---

## 4. `lgbm::booster` — Pure Booster Training & Prediction

`lgbm::booster` provides safe Rust wrappers over `lightgbm3::{Booster, Dataset, ImportanceType}` plus block-wise `FeatureColumnSource` training/verification. It has **zero** dependency on `legacy::factor_warehouse`.

### 4.1 Public Types

```rust
/// Restored immutable LightGBM booster for repeated bounded-block prediction.
pub struct FittedLgbmPredictor { /* opaque booster + features */ }

impl FittedLgbmPredictor {
    pub fn new(model_bytes: &[u8], features: usize) -> Result<Self, StratError>;
    pub fn model_text(&self) -> Result<String, StratError>;
    pub fn predict(&self, values: &[f64]) -> Result<Vec<f64>, StratError>;
}

/// Output of production-pinned native LightGBM training with restart verification.
pub struct NativeLgbmFit {
    pub model_bytes: Vec<u8>,
    pub predictions: Vec<f64>,
    pub feature_importance: Vec<f64>,
}

/// Output of research-mode walk-forward LightGBM fit/predict.
pub struct ResearchLgbmFit {
    pub predictions: Vec<f64>,
    pub fitted_predictions: Option<Vec<f64>>,
    pub model_text: String,
    pub feature_importance: Vec<f64>,
}
```

### 4.2 Public Functions

```rust
/// Fast research LightGBM fit + out-of-sample (and optional in-sample) prediction without redundant reload.
pub fn fit_predict_research(
    params: &ResearchLgbmParams,
    training_features: &[f64],
    labels: &[f32],
    inference_features: &[f64],
    fitted_features: Option<&[f64]>,
    feature_count: usize,
) -> Result<ResearchLgbmFit, StratError>;

/// Pinned native LightGBM fit + restart-verified prediction over dense row-major feature slices.
pub fn fit_native_lightgbm(
    declaration: &LgbmTrainingDecl,
    training_features: &[f64],
    labels: &[f32],
    inference_features: &[f64],
    feature_count: usize,
) -> Result<NativeLgbmFit, StratError>;

/// Restore a serialized LightGBM booster text buffer and predict on a row-major feature slice (`num_threads=1`).
pub fn predict_booster_bytes(
    model_bytes: &[u8],
    row_major_features: &[f64],
    feature_count: usize,
) -> Result<Vec<f64>, StratError>;

/// Column-streamed native LightGBM training + restart-verified block prediction over `FeatureColumnSource`.
pub fn fit_native_columns(
    declaration: &LgbmTrainingDecl,
    columns: &dyn FeatureColumnSource,
    rows: &[usize],
    labels: &[f32],
    inference: std::ops::Range<usize>,
) -> Result<NativeLgbmFit, StratError>;
```

#### Behavioral Invariants (`lgbm::booster`)
1. **Multiclass Label Mapping & Scalar Reduction**:
   - When `is_multiclass_objective(&params.objective)` is true (`k = num_class >= 3`), labels must be finite integers (`|v - v.round()| <= 1e-5`) either in `0..=(k - 1)` or (for `k == 3`) in `{-1, 0, +1}` (shifted to `{0, 1, 2}`).
   - Raw `n_rows * k` class probabilities `p_c` are reduced to a scalar expected score `Σ_{c=0}^{k-1} (-1 + 2c / (k - 1)) · p_c ∈ [-1, +1]`.
2. **Restart Bit-Parity Verification (`fit_native_lightgbm`, `fit_native_columns`)**:
   - After training and enforcing `model_bytes.len() <= declaration.max_model_bytes_per_window` (`StratError::ResourceLimit { stage: StratStage::ModelPersistence }`), the booster is restored from serialized text and re-predicted on `inference_features` (or `FEATURE_BLOCK_ROWS` blocks via `columns.read_rows`). Any bit-level divergence (`left.to_bits() != right.to_bits()`) fails hard with `StratError::ArtifactMismatch` (or `StratError::Model` in column path).
   - `fit_native_columns` calls `columns.validate()` both before `ffi::train_columns_raw` and after block prediction completes.
3. **Finite Output Guard**: Non-finite predictions or non-finite gain feature importances fail hard with `StratError::Model`.

### 4.3 Concrete Production Callers (`lgbm::booster`)

| Symbol | Concrete Production Callers |
|---|---|
| `FittedLgbmPredictor` (`new`, `model_text`, `predict`) | `alfars-strat/src/lgbm/booster.rs` (`fit_native_columns`), `alfars-lab/src/strat_library_research.rs:1544` |
| `NativeLgbmFit` | `alfars-strat/src/lgbm/booster.rs`, `alfars-strat/src/legacy/factor_warehouse.rs` (`train_native_lightgbm_series`), `alfars-lab/src/strat_library_research.rs:1507` |
| `ResearchLgbmFit` & `fit_predict_research` | `alfars-lab/src/strat_lgbm_research.rs:1098,1360` |
| `fit_native_lightgbm` | `alfars-strat/src/legacy/factor_warehouse.rs` (`train_native_lightgbm_series`), `alfars-strat/tests/gbdt_tests.rs` |
| `predict_booster_bytes` | `alfars-strat/src/lgbm/booster.rs` (`fit_native_lightgbm`), `alfars-strat/src/legacy/factor_warehouse.rs` (`predict_lgbm_window`) |
| `fit_native_columns` | `alfars-lab/src/strat_library_research.rs:1507` |

---

## 5. Stage 1b Deletion Manifest — Fake Model Polymorphism & Registry Removal

The baseline `model/{contract, registry, native_lightgbm}.rs` abstraction wraps a single concrete implementation (`NativeLightgbmModel`) behind a `Mutex<ModelRegistry>` trait-object registry while coupling `alfars-strat` to `alfars-persistence::PersistenceStore`. All of the following symbols are **deleted directly** in ADR-011 Stage 1b:

| Deleted Symbol | Baseline File | Replacement / Caller Migration |
|---|---|---|
| `ModelContract` trait | `model/contract.rs` | Deleted (fake single-impl polymorphism). |
| `ModelInputSchema`, `ModelOutputSchema`, `ModelOutputKind`, `ResourceDecl`, `ModelStreaming`, `ModelFitInput`, `ModelPredictInput` | `model/contract.rs` | Deleted (`strat_run.rs` calls `legacy::factor_warehouse::predict_lgbm_window` directly with explicit `(&LgbmWindowArtifact, &StratTrainingBatch)` / slice inputs instead of wrapping `ModelPredictInput`). |
| `ModelRegistry` | `model/registry.rs` | Deleted; `alfars-lab/src/lib.rs:357,467,493-496,582` removes the `strat_models: Mutex<ModelRegistry>` field completely (eliminating `StratError::ModelRegistrationConflict`, `StratError::UnknownModel`, and `StratError::WeightConflict`). |
| `NativeLightgbmModel` | `model/native_lightgbm.rs` | Deleted; removes `alfars-persistence` dependency from `alfars-strat/Cargo.toml` permanently. |
| `NATIVE_LGBM_REGISTRY_MEMORY_FLOOR_BYTES` | `factor_warehouse.rs:80` | Deleted (sole caller was deleted `NativeLightgbmModel::resource_decl`). |

---

## 6. Future Extensions (Do Not Implement Yet)

- **Custom Objective / Sample Weights in `ResearchLgbmParams`**: Passing per-row sample weights (`Dataset::set_weight`) or ranking groups (`lambdarank` / `xendcg`) is deferred until a concrete research pipeline specification requires group-level ranking objectives.
- **Zero-Copy Arrow / Polars `FeatureColumnSource` Adapter**: Adding an Arrow columnar implementation of `FeatureColumnSource` belongs in L3 `alfars-lab` (not `alfars-strat`) if in-memory zero-copy column streaming is later needed.
