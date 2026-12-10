# `alfars-strat` Bounded-Memory Block LightGBM, RAII FFI Isolation & Deterministic Inference

> Layer: **L2 Pure-Compute Alpha Modeling Plane (`alfars-strat`)** · Governing ADR: [ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md) · Architecture: [alfars-strat.md](../../../architecture/modules/l2/alfars-strat.md)

This document specifies the zero-I/O `FeatureColumnSource` port and two-pass bounded-memory LightGBM dataset builder (`lgbm::ffi`), the peak-RAM allocation model (`training_allocation`), the compile-time-checked RAII FFI handle lifetimes and error/serialization protocols, and the determinism, canonical feature ordering, monotone-constraint, multiclass-reduction, and bit-exact replay invariants across `lgbm::{params, ffi, booster}`.

---

## 1. Zero-I/O `FeatureColumnSource` Port & Bounded-Memory Block Construction

### 1.1 Inverting Column Storage Behind `FeatureColumnSource`
Constructing a dense `f64` training matrix for `lightgbm3::Dataset::from_slice` requires $8 \cdot R \cdot F$ bytes of resident RAM ($R$ training rows, $F$ features) simultaneously with LightGBM's binned dataset and learner buffers. Streaming features in blocks removes those $8 \cdot R \cdot F$ bytes, but putting disk-backed staging directly inside L2 `alfars-strat` couples a pure-compute crate to L1 `alfars-persistence` (`ScratchDirectory`) and `std::fs::File`.

Under ADR-011, `alfars-strat::lgbm` defines a pure, read-only, zero-I/O trait port:

```text
trait FeatureColumnSource {
    fn rows(&self) -> usize;
    fn features(&self) -> usize;
    fn validate(&self) -> Result<(), StratError>;
    fn gather_column(
        &self,
        feature: usize,
        rows: &[usize],
        consume: &mut dyn FnMut(usize, f64),
    ) -> Result<(), StratError>;
    fn read_rows(&self, rows: &[usize]) -> Result<Vec<f64>, StratError>;
}
```

- **L3 disk-backed implementation (`FeatureColumns`, relocated to `alfars-lab` beside `strat_research_spill.rs`)**:
  - Stores each sealed feature column as an anonymous little-endian 8-byte `f64` file inside a guarded `alfars_persistence::fs::scratch::ScratchDirectory` (`IO_BYTES = 64 KiB` `BufReader`/`BufWriter`, plus optional 4-byte `u32` sorted order files; see [secure-fs-and-atomic-durability.md](../../l1/alfars-persistence/secure-fs-and-atomic-durability.md)).
  - Declares `columns: Vec<Option<File>>` and `orders: Vec<Option<(File, usize)>>` **before** `directory: ScratchDirectory` in struct field order so Rust's deterministic drop sequence closes every file handle before removing the directory (required on Windows).
  - Implements `gather_column` via monotonic forward relative seeks (`reader.seek_relative((row - next) * 8)`) after enforcing strictly increasing in-bounds `rows`, and `read_rows` by gathering up to `FEATURE_BLOCK_ROWS = 4096` rows into a single contiguous row-major `Vec<f64>` of length `rows.len() * features`.
- **Outcome**: L2 `alfars-strat` drops `alfars-persistence` and all `std::fs`/`std::io` calls completely while preserving byte-for-byte identical memory bounds, disk staging semantics, and pure in-memory unit testability.

### 1.2 Two-Pass Histogram Binning, Block Row Streaming & Acyclic `ffi ← booster` Split
To preserve ADR-011's strictly acyclic `lgbm::params ← lgbm::ffi ← lgbm::booster` DAG (breaking the baseline `gbdt_blocks.rs → gbdt.rs` cycle where FFI code imported `FittedLgbmPredictor` and `NativeLgbmFit`), bounded block training splits cleanly across two modules:

- **`lgbm::ffi::train_columns_raw(declaration, columns, rows, labels) -> Result<(Vec<u8>, Vec<f64>), StratError>`** *(sole audited `unsafe` file; zero imports from `lgbm::booster`)*: builds the binned C-API `Dataset` bit-for-bit identically to `lightgbm3::Dataset::from_slice` without materializing an $R \times F$ raw `f64` matrix, trains `Training<'a>`, serializes `model_bytes`, extracts full-precision gain importances, and explicitly drops `Dataset` before returning.
- **`lgbm::booster::fit_native_columns(declaration, columns, rows, labels, inference) -> Result<NativeLgbmFit, StratError>`** *(100%-safe Rust)*: validates `columns` and `inference`, delegates training to `ffi::train_columns_raw(...)`, then restores `FittedLgbmPredictor` and streams `FEATURE_BLOCK_ROWS = 4096` inference blocks with bit-exact restart verification.

```mermaid
flowchart TB
    subgraph FFI["lgbm::ffi::train_columns_raw (Sole Audited unsafe Module)"]
        V["Validate: nrows, width in 1..=i32::MAX; finite f32 labels; rows strictly increasing & < columns.rows()"] --> P1
        subgraph P1["Pass 1 — Sampled Histogram Bin Construction (<= 200,000 rows)"]
            S1["LGBM_GetSampleCount(nrows, empty_params) -> count <= 200_000"] --> S2["LGBM_SampleIndices(nrows, empty_params) -> strictly increasing samples"]
            S2 --> S3["Per feature f in 0..F: gather_column(f, sampled_rows) keeping |v| > 1e-35 or NaN"]
            S3 --> S4["LGBM_DatasetCreateFromSampledColumn(...) -> binned Dataset shell"]
        end
        S4 --> D1["Explicit drop(values, indices, ptrs, counts, samples, sampled_rows)"]
        D1 --> P2
        subgraph P2["Pass 2 — Bounded Block Row Push (FEATURE_BLOCK_ROWS = 4096)"]
            B1["For rows_block in rows.chunks(4096): columns.read_rows(rows_block)"] --> B2["LGBM_DatasetPushRows(dataset, block, FLOAT64, block.len(), width, pushed)"]
            B2 --> B3["Verify pushed == nrows; LGBM_DatasetSetField('label', labels, FLOAT32)"]
        end
        B3 --> TR["train(declaration, &dataset, F) -> (model_bytes, gain_importance)"]
        TR --> D2["Drop Training then drop(dataset) before returning (model_bytes, gain_importance)"]
    end
    subgraph BOOST["lgbm::booster::fit_native_columns (100% Safe Rust)"]
        INF["Restore FittedLgbmPredictor; stream 4096-row inference blocks; verify to_bits() restart parity; columns.validate()"]
    end
    D2 --> INF
```

Implementation invariants that guarantee **bit-exact bin-mapper parity** with dense `Dataset::from_slice`:
1. **Identical empty-parameter sampling**: Passing `c""` to `LGBM_GetSampleCount` and `LGBM_SampleIndices` reproduces `Dataset::from_slice`'s default bin-construction sample (`bin_construct_sample_cnt = 200_000`, `max_bin = 255`) independently of Booster `seed`. Both `0 < count <= nrows && count <= 200_000` and strict monotonicity of returned indices are verified before allocation.
2. **Exact sparse sample encoding matching `CreateFromMat`**: Because both `rows` and `samples` are strictly increasing, `sampled_rows[pos] = rows[samples[pos]]` is strictly increasing for single-pass forward seeking. Each `gather_column` callback pushes `(value, position as i32)` (sampled-row-relative index) **if and only if** `value.abs() > 1e-35 || value.is_nan()` — matching LightGBM's internal zero-sparsity cutoff in `CreateFromMat`.
3. **Strict phase non-overlap**:
   - All Pass 1 sample buffers are explicitly dropped via `drop((values, indices, value_pointers, index_pointers, counts, samples, sampled_rows))` *before* allocating the first Pass 2 `4096`-row push block.
   - `lgbm::ffi::train_columns_raw` drops both `Training<'a>` and `Dataset` before returning `(model_bytes, feature_importance)`, guaranteeing all native training memory is released *before* `lgbm::booster::fit_native_columns` constructs `FittedLgbmPredictor` and streams inference blocks.
   - `columns.validate()?` runs both on entry and after the final inference block to detect out-of-band scratch directory tampering.

### 1.3 Peak Logical Memory Model (`training_allocation`)
`training_allocation(rows, features, histogram_mb) -> Option<usize>` computes the deterministic logical owned-memory bound (in bytes, excluding undocumented C allocator overhead) using checked arithmetic throughout, returning `None` if `rows > i32::MAX`, `features == 0`, `features > i32::MAX`, or any intermediate product overflows.

Let $R = \text{rows}$, $F = \text{features}$, $H = \text{histogram\_mb}$, and $R_s = \min(R,\ 200{,}000)$:

$$\begin{aligned}
\text{bins} &= 4 \cdot R \cdot F && \text{(conservative 4 B/cell binned LightGBM dataset)} \\
\text{sample} &= 12 \cdot R_s \cdot F + 80 \cdot F + 12 \cdot R_s && \text{(Pass 1: } \texttt{f64}+\texttt{i32} \text{ per sampled cell, Vec/ptr metadata, index arrays)} \\
\text{blocks} &= 8 \cdot 4096 \cdot F + 4096 \cdot 32 + 64\,\text{KiB} && \text{(Pass 2: one 4096-row } \texttt{f64} \text{ block + row staging + 64 KiB reader)} \\
\text{learner} &= 128 \cdot R + H \cdot 1\,\text{MiB} && \text{(Training: gradients/hessians/scores at 128 B/row + histogram pool)}
\end{aligned}$$

Because Pass 1 (`sample`), Pass 2 (`blocks`), and boosting (`learner`) are strictly non-overlapping in lifetime:

$$\text{training\_allocation}(R, F, H) = \text{bins} + \max(\text{sample},\ \text{blocks},\ \text{learner}) + 12 \cdot R + 8 \cdot F$$

where $12 \cdot R$ covers caller-retained row indices (`usize`, 8 B) plus `f32` labels (4 B), and $8 \cdot F$ covers `feature_importance: Vec<f64>`. For a large panel with $R = 500{,}000$, $F = 100$, $H = 32\,\text{MiB}$, eliminating the dense $8 \cdot R \cdot F = 400\,\text{MB}$ raw matrix reduces the transient peak beside `bins` ($200\,\text{MB}$) to $\max(242.4\,\text{MB},\ 3.4\,\text{MB},\ 97.6\,\text{MB}) = 242.4\,\text{MB}$ (and for $R = 2{,}000{,}000$, `sample` stays capped at $R_s = 200{,}000$ while dense raw storage would have required $1.6\,\text{GB}$).

---

## 2. RAII FFI Handle Lifetimes & Safety Invariants (`lgbm::ffi`)

### 2.1 Single-File Audited `unsafe` Isolation & Acyclic Surface
- Crate root `crates/alfars-strat/src/lib.rs` enforces `#![deny(unsafe_code)]`.
- `crates/alfars-strat/src/lgbm/ffi.rs` is the **sole** module permitted `#![allow(unsafe_code, reason = "...")]` (registered in `tools/policy.toml [unsafe_audit.allowed_files]`, superseding baseline `src/model/gbdt_blocks.rs`).
- **Narrow acyclic surface (`params ← ffi ← booster`)**: `lgbm::ffi` exposes strictly `FEATURE_BLOCK_ROWS`, `training_allocation`, and `pub(super) fn train_columns_raw(...) -> Result<(Vec<u8>, Vec<f64>), StratError>` with zero imports from `lgbm::booster`, keeping 100%-safe post-training prediction and restart verification (`lgbm::booster::fit_native_columns`) outside the `unsafe`-allowed file.
- All **15** production `unsafe` blocks are strictly synchronous LightGBM C-API invocations: no raw pointer escapes its owning RAII wrapper, no Rust slice is mutated concurrently across threads, and every buffer capacity is pre-verified before crossing FFI.

### 2.2 Compile-Time Drop Ordering (`Dataset` & `Training<'a>`)
LightGBM requires a `BoosterHandle` created from a `DatasetHandle` to be freed **before** its underlying `DatasetHandle`. Rather than relying on manual call ordering, `lgbm::ffi` encodes this C-API precondition into Rust's type system:

```rust
struct Dataset(ffi::DatasetHandle);      // Drop -> if !self.0.is_null() { LGBM_DatasetFree(self.0) }

struct Training<'a> {
    handle: ffi::BoosterHandle,          // Drop -> if !self.handle.is_null() { LGBM_BoosterFree(self.handle) }
    dataset: &'a Dataset,                // Compile-time borrow proves Dataset outlives Training<'a>
}
```

- Because `Training<'a>` holds `&'a Dataset`, Rust's borrow checker statically forbids dropping `Dataset` while `Training<'a>` is live, guaranteeing `LGBM_BoosterFree` always precedes `LGBM_DatasetFree` across both normal returns and early `?` error unwinding.
- Both constructors initialize the handle slot to `ptr::null_mut()`, verify `code == 0` via `checked(...)`, and explicitly reject null handles (`handle.is_null()`) before returning.

### 2.3 Error Extraction, CString Hygiene & Two-Phase Model Serialization
1. **NUL-terminated string hygiene**: Constant C-API strings use Rust `c""` / `c"label"` C-string literals; dynamic space-separated `"key=value"` parameter strings built from `native_lightgbm_parameters` pass through `CString::new(encoded)` to guarantee zero interior NUL bytes.
2. **Thread-local error extraction (`checked(code)`)**: Whenever any C call returns `code != 0`, `checked` immediately invokes `LGBM_GetLastError()` on the same thread (guaranteed non-null, NUL-terminated thread-local string), converts via `CStr::from_ptr(ptr).to_string_lossy()`, and maps to `StratError::Model`.
3. **Two-phase `LGBM_BoosterSaveModelToString` with pre-allocation cap check**:
   - **Phase 1 (Size query)**: Calls `LGBM_BoosterSaveModelToString(handle, 0, -1, 0, 0, &mut length, ptr::null_mut())` with zero buffer length and null output pointer.
   - **Pre-allocation cap enforcement**: Converts `length` to `size: usize`, rejects `size == 0`, and checks `size - 1 <= declaration.max_model_bytes_per_window` *before* allocating — returning `StratError::ResourceLimit { requested: size - 1, limit, stage: StratStage::ModelPersistence }` if exceeded.
   - **Phase 2 (Bounded copy & validation)**: Allocates via `bytes.try_reserve_exact(size)` + `resize(size, 0)`, re-invokes `LGBM_BoosterSaveModelToString(..., length, &mut actual, ptr)`, verifies `actual == length && bytes.last() == Some(&0)`, pops the trailing NUL, validates UTF-8 (`std::str::from_utf8`), and rejects any embedded NUL (`bytes.contains(&0)`).
4. **Live-Booster gain importance & width verification**:
   - Queries `LGBM_BoosterGetNumFeature` and rejects any mismatch with `features`.
   - Extracts `C_API_FEATURE_IMPORTANCE_GAIN` at `iteration = 0` directly from the live `Training.handle` *before* dropping it: LightGBM's live Booster retains full IEEE-754 double-precision split gains, whereas restoring from serialized model text rounds printed gains (while preserving bit-exact tree predictions). Every entry is checked for finiteness.

---

## 3. Determinism, Canonical Feature Ordering, Monotone Constraints & Multiclass Dispatch

### 3.1 Pinned Runtime Profile & Determinism Locks (`lgbm::params`)
- **Pinned C++ package tuple**: `NATIVE_LGBM_PACKAGE_VERSION = "lightgbm3-1.0.10/lightgbm3-sys-1.0.8/lightgbm-4.6.0"`.
- **Bin-mapper parity lock**: Both `LgbmTrainingDecl` and `ResearchLgbmParams` enforce `max_bin == 255` (matching LightGBM's default `Dataset` bin mapper so `Dataset` construction and `Booster` training never disagree), `device_type = "cpu"`, `feature_pre_filter = false`, and `verbosity = -1`.
- **Strict production profile (`LgbmTrainingDecl`)**:
  - Enforces a closed 16-key allowlist (`objective`, `metric`, `boosting_type`, `num_leaves`, `max_depth`, `learning_rate`, `n_estimators`, `min_data_in_leaf`, `feature_fraction`, `bagging_fraction`, `bagging_freq`, `lambda_l1`, `lambda_l2`, `max_bin`, `deterministic`, `force_col_wise`), explicitly forbidding `seed`, `num_threads`, `histogram_pool_size`, and `force_row_wise` inside the string map (those are typed struct fields).
  - Locks `num_threads == 1`, `deterministic == "true"`, `force_col_wise == "true"`, `objective == "regression"`, `metric == "l2"`, `boosting_type == "gbdt"`, `min_data_in_leaf >= 20`, `feature_fraction == "1.0"`, `bagging_fraction == "1.0"`, `bagging_freq == "0"`, `num_leaves in [2, 131_072]`, `max_depth in [1, 64]`, `n_estimators in [1, 10_000]`, `learning_rate in (0, 1]`, `lambda_l1 >= 0`, `lambda_l2 >= 0`. Translates `n_estimators` $\to$ `num_iterations`.
- **Research profile (`ResearchLgbmParams`)**:
  - Defaults: `objective = "regression"`, `metric = "l2"`, `boosting_type = "gbdt"`, `num_leaves = 7`, `max_depth = 3`, `learning_rate = 0.05`, `min_data_in_leaf = 20`, `feature_fraction = 1.0`, `bagging_fraction = 1.0`, `bagging_freq = 0`, `lambda_l1 = 0.0`, `lambda_l2 = 0.0`, `max_bin = 255`, `deterministic = true`, `force_col_wise = true`, `seed = 17`, `num_threads = 1`, `histogram_pool_size_mb = 32`.
  - Normalizes scikit-learn aliases (`min_child_samples -> min_data_in_leaf`, `colsample_bytree -> feature_fraction`, `subsample -> bagging_fraction`, `subsample_freq -> bagging_freq`, `reg_alpha -> lambda_l1`, `reg_lambda -> lambda_l2`, `random_state -> seed`, `num_iterations -> n_estimators`).
  - **Silent-bagging safeguard (AF-105)**: LightGBM C++ silently ignores `bagging_fraction < 1.0` whenever `bagging_freq == 0`. `apply_overrides` automatically sets `bagging_freq = 1` when `bagging_fraction < 1.0` and the caller did not explicitly pass `bagging_freq` or `subsample_freq`.
  - **Multi-window LPT parallelism without thread oversubscription**: When walk-forward research fits multiple windows concurrently via Rayon (`window_workers > 1`), per-window LightGBM `num_threads` is automatically pinned to `1` (unless explicitly overridden) to preserve `deterministic = true` and avoid nested thread contention; expanding windows are dispatched in reverse order (Largest Processing Time first) and re-sorted by window index `w_idx` for deterministic output assembly.
- **C++ Thread-Safety Red Lines (Concurrent Rayon Window Training)**:
  1. **No OpenMP (`USE_OPENMP=OFF` via `default-features = false`)**: Both `lightgbm3 = { version = "=1.0.10", default-features = false }` and `lightgbm3-sys = { version = "=1.0.8", default-features = false }` MUST disable the default `openmp` feature so `lightgbm3-sys`'s CMake build sets `USE_OPENMP=OFF` (verified mechanically by `lgbm::params::tests::strat_lightgbm3_dependency_tuple_exact`). Enabling OpenMP under outer Rayon parallelism causes nested thread-pool oversubscription and unsynchronized OpenMP global state contention across walk-forward workers.
  2. **Fail-Closed Ban on Ranking Objectives & Metrics (`DCGCalculator` Data-Race UB)**: In LightGBM 4.6.0 (`lightgbm3-sys-1.0.8`), `LambdarankNDCG::Init` and `NDCGMetric::NDCGMetric` unconditionally call `DCGCalculator::Init(label_gain)`, mutating unsynchronized process-global `static std::vector<double>` buffers (`label_gain_`, `discount_`). Under concurrent Rayon walk-forward training (`window_workers > 1`), this triggers C++ data-race UB and heap corruption — and `alfars-strat` never passes query groups (`group` field) anyway. Consequently, `ResearchLgbmParams::validate()` rejects any ranking `objective` or comma/whitespace-separated `metric` token (`lambdarank`, `rank_xendcg`, `xendcg`, `xe_ndcg`, `xe_ndcg_mart`, `xendcg_mart`, `ndcg`, `map`, `mean_average_precision`, case-insensitive and stripping `@k` suffixes) with `StratError::InvalidRequest`, while `LgbmTrainingDecl::validate()` locks `objective == "regression"` and `metric == "l2"`.

### 3.2 Canonical Feature Ordering & Monotone Constraints (`lgbm::params`)
1. **Canonical feature ordering under `colsample_bytree` / `feature_fraction` (AF-109)**:
   - LightGBM's feature-subsampling RNG (`feature_fraction < 1.0`) samples columns by positional index `0..F`. Passing factor sets in arbitrary dictionary/hash order across `run_pipeline`, `predict_live`, and `run_pseudo_prod` would draw different column subsets and diverge silently.
   - `resolve_canonical_model_features` preserves caller order (deduplicated) when `spec.features` is explicit, and otherwise sorts factor keys lexicographically (`sort` + `dedup`).
   - **Positional misalignment guard (`validate_lgbm_spec_monotone_af109`)**: Rejects positional `monotone_constraints` arrays/CSV strings whenever `LgbmSpec.features` is omitted (`None`), requiring callers either to pass explicit `features=[...]` or a name-keyed mapping `{"feat": 1}` so canonical sorting cannot shift a constraint onto a different feature.
2. **JSON & named monotone resolvers (absorbed into `lgbm::params`)**:
   - `parse_monotone_from_json_value`: parses JSON `Null` $\to$ `(None, None)`, `Object` $\to$ named `BTreeMap<String, i8>`, `Array` $\to$ positional `Vec<i8>`, and `String` (stripping outer `[`/`]`/`(`/`)` and splitting on `,`) $\to$ positional `Vec<i8>`, rejecting any value outside `{-1, 0, 1}`.
   - `monotone_to_json_value` & `json_lgbm_params_to_string_map`: round-trip JSON constraint representations and flatten typed JSON parameter maps (`Bool`, `Number`, `String`, dropping `Null`) to `BTreeMap<String, String>`.
   - `resolve_lgbm_monotone_constraints`: rejects conflicting simultaneous named and `lgbm_params["monotone_constraints"]` inputs, rejects empty maps and unknown feature names (fail-closed), maps each named entry to exact slot(s) in `vec![0_i8; feature_names.len()]` (unspecified features default to `0`), and verifies `mc.len() == feature_names.len()`.
3. **C++ `StringToArray<int8_t>` serialization fix (`to_booster_json`)**:
   - `lightgbm3::Booster::train` serializes JSON parameter maps using `format!("{k}={v}")`. Leaving `monotone_constraints` as a JSON array `[1,-1]` passes literal square brackets to LightGBM C++ (`StringToArray<int8_t>`), which strips only quotation marks and splits on `,`, failing to enforce constraints cleanly.
   - `ResearchLgbmParams::to_booster_json()` re-encodes `monotone_constraints` as a comma-separated string `"1,-1"` for the C++ booster, while `to_json()` retains the canonical JSON integer array `[1, -1]` for run metadata and fingerprinting.

### 3.3 Multiclass vs. Regression Objective Dispatch
- **Detection (`is_multiclass_objective`)**: Matches `"multiclass"` and `"multiclassova"`.
- **Validation & default metric**: Requires `num_class = Some(k)` with $k \ge 3$ (rejecting `num_class` on non-multiclass objectives). When `metric` is not explicitly overridden and remains `"l2"`, `apply_overrides` automatically switches `metric` to `"multi_logloss"`.
- **Label normalization (`prepare_multiclass_labels`)**:
  - Verifies every `f32` training label is finite and within `1e-5` of an integer.
  - Accepts `0..=k - 1` directly. For `k == 3`, additionally accepts signed ternary labels `{-1, 0, +1}` and shifts them bijectively via $c \mapsto c + 1$ onto `{0, 1, 2}` (yielding bit-identical trees and predictions to `{0, 1, 2}`).
- **Ordinal probability-to-scalar reduction (`reduce_multiclass_probs`)**:
  - LightGBM emits `n_rows * k` class probabilities $(p_{i, 0}, \dots, p_{i, k-1})$. Each row reduces to a bounded directional alpha score on $[-1, +1]$:
    $$s_c = -1 + \frac{2 c}{k - 1} \quad (c = 0, \dots, k - 1), \qquad \hat{y}_i = \sum_{c=0}^{k-1} s_c \cdot p_{i, c}$$
  - For $k = 3$, $s = (-1, 0, +1)$ so $\hat{y}_i = P(2) - P(0) \in [-1, +1]$.
  - `FittedLgbmPredictor::predict` dispatches automatically: when raw output length equals `n_rows` it returns finite regression predictions directly; when raw output length equals `n_rows * k` with $k \ge 3$ it invokes `reduce_multiclass_probs`.

### 3.4 Bit-Exact Training-to-Replay Parity (`FittedLgbmPredictor` & `predict_booster_bytes`)
1. **Single-threaded deterministic prediction**: Both `predict_booster_bytes` (pure model-bytes inference in `lgbm::booster`) and `FittedLgbmPredictor` restore `Booster::from_string`, assert exact `booster.num_features() == feature_count`, and invoke `predict_with_params(..., "num_threads=1")` so floating-point tree-leaf summation order is strictly deterministic.
2. **Mandatory restart round-trip check**:
   - Dense `fit_native_lightgbm` serializes the trained Booster to `model_bytes`, verifies `model_bytes.len() <= max_model_bytes_per_window`, immediately replays via `predict_booster_bytes`, and asserts `restored[i].to_bits() == predictions[i].to_bits()` for every row (`StratError::ArtifactMismatch` on any discrepancy).
   - Bounded `lgbm::booster::fit_native_columns` delegates training to `lgbm::ffi::train_columns_raw`, then constructs both `predictor = FittedLgbmPredictor::new(&model_bytes, F)` and `restored = FittedLgbmPredictor::new(predictor.model_text()?.as_bytes(), F)`, verifying bit-exact `to_bits()` agreement across every `4096`-row inference block.
   - Quarantined CR-082 `legacy::factor_warehouse::predict_lgbm_window` delegates to core `predict_booster_bytes` and verifies `actual.to_bits() == expected.to_bits()` on every stored non-null window prediction.
3. **Missing-value eligibility masking**: LightGBM routes `f64::NAN` features down learned default branches and returns a finite leaf value even for rows where **every** feature is `NaN`. Callers track row eligibility (`row.iter().any(|v| v.is_finite())` and `cell_missing[cell].is_none()`) and mask all-`NaN` or out-of-universe rows back to `None` / `f64::NAN`, ensuring absent instruments never receive phantom bias-only predictions.

---

## 4. Complexity & Memory Summary

Let $R$ be training rows, $R_{\text{inf}}$ inference rows, $R_s = \min(R, 200{,}000)$, $F$ features, $B = 4096$ (`FEATURE_BLOCK_ROWS`), $E$ boosting iterations (`n_estimators`), and $L$ leaves per tree (`num_leaves`).

| Stage / Operation | Time Complexity | Peak Owned Memory |
|---|---|---|
| Pass 1: `sample_indices` + `gather_column` + `LGBM_DatasetCreateFromSampledColumn` | $O(R_s \cdot F \log R_s)$ (binning) | $\text{bins} + 12 R_s F + 80 F + 12 R_s$ |
| Pass 2: `read_rows(4096)` + `LGBM_DatasetPushRows` + `SetField` | $O(R \cdot F)$ (sequential blocks) | $\text{bins} + 8 B F + 32 B + 64\,\text{KiB}$ |
| Boosting: `LGBM_BoosterUpdateOneIter` ($E$ rounds) | $O(E \cdot R \cdot F)$ (histogram GBDT) | $\text{bins} + 128 R + H\,\text{MiB}$ |
| Two-phase `LGBM_BoosterSaveModelToString` | $O(\text{model\_bytes})$ | $\le \text{max\_model\_bytes\_per\_window} + 1$ |
| Block inference (`FittedLgbmPredictor::predict`) | $O(R_{\text{inf}} \cdot E \cdot \log L)$ | $O(B \cdot F + R_{\text{inf}})$ |
| `resolve_lgbm_monotone_constraints` / JSON resolvers | $O(F \cdot |\text{map}|)$ | $O(F)$ |
