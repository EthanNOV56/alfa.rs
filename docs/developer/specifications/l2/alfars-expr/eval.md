# `alfars-expr::eval` Specification

> Layer: **L2 Pure-Compute Expression Plane (`alfars-expr` Evaluation Backend)** · Architecture: [alfars-expr.md](../../../architecture/modules/l2/alfars-expr.md) · Governing ADR: [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md)

This specification defines the evaluation engine (`EvalEngine`), request and participation contracts (`ExprInput`, `PreparedEvalRequest`, `Participation`), memory-bounded CSE and partitioned evaluation (`scalar_cache_slots`, `ScalarPartition`), factor output container (`FactorValue`), causal single-session lag (`lag_factor_panel_once`), the L1 `Panel` read-accessor seam, `#![forbid(unsafe_code)]` lockdown, and offline CI testing contracts.

## Compliance Baseline

- **Sole L1 `alfars-data` Consumer in `alfars-expr`**: `eval` (with internalized `eval/partition`, breaking baseline `eval <-> eval_partition`, `error <-> version <-> eval`, and `eval <-> registry -> cs -> eval`) is the **only** core module permitted to import L1 `alfars-data` public read surfaces (`Panel`, `PanelCore`, `PanelWire`, `PanelVersion`, `QualityMark`, `VectorSlice`, `NeighborView`, `EventView`).
- **Zero `alfars_data::legacy::*` & Zero `storage::sources::*`**: Core `eval` holds **zero** `alfars_data::legacy::*` imports (achieved by removing `FactorValue.input_version_wire` in favor of L3 `FactorValueRecord`) and **zero** raw reaches into `alfars_data::storage::sources::*`.
- **Zero Direct `sha2`**: Instance fingerprinting delegates exclusively to L0a `alfars_core::codec::Sha256Sink` and `alfars_core::ids::Sha256Hex`.
- **Unsafe-Free & Panic-Free**: `#![forbid(unsafe_code)]` locked in `crates/alfars-expr/src/lib.rs` and `tools/policy.toml [unsafe_audit.forbid_crates]`; zero `ndarray::s![]`, zero production `.unwrap()` / `.expect()` / `assert!`.

---

## 1. L1 `Panel` Read-Accessor Seam

Replaces all direct calls to `alfars_data::storage::sources::{stable_category_hash_i64, lookup_category_label, lookup_instrument_symbol}` (`eval.rs:1298-1300, 1979, 1987, 3894, 3910, 3941, 3969-3972`) with public read accessors on L1 `alfars_data::panel::Panel`:

```rust
// In crates/alfars-data/src/panel/core.rs (impl Panel):
impl Panel {
    /// Resolve a 52-bit category hash emitted during L1 data ingestion back to
    /// its canonical UTF-8 label, if present in the L1 label table.
    pub fn lookup_category_label(&self, hash: i64) -> Option<Arc<str>>;

    /// Resolve a panel `InstrumentId` back to its canonical symbol string, if known.
    pub fn lookup_instrument_symbol(&self, id: InstrumentId) -> Option<Arc<str>>;
}
```

- **Concrete Production Callers**:
  - `Panel::lookup_instrument_symbol`: `alfars-expr/src/eval.rs:1298` (synthetic `symbol` column materialization, hashed via pure L0a `alfars_core::ids::stable_category_hash_i64`).
  - `Panel::lookup_category_label`: `alfars-expr/src/eval.rs:1979, 1987, 3894, 3910, 3941, 3969` (`startswith`, `endswith`, `contains_str`, `str_slice`).
- **String Hash Resolution Precedence in `eval`**:
  1. Request-local derived labels produced by `str_slice` during the current evaluation (stored in an evaluation-local `HashMap<i64, Arc<str>>`, zero global static mutation).
  2. Parsed expression string literals from `request.expression.string_literal(hash)` (populated by `parser` via pure L0a `stable_category_hash_i64`, ensuring patterns like `"600"` resolve offline even when absent from Parquet sources).
  3. L1 data labels via `ctx.scalar_panel.lookup_category_label(hash)`.

---

## 2. Core Public API Surface (Caller-Verified)

### 2.1 Inputs, Requests, Participation & Partition Planning

| Public Symbol | Signature / Key Methods | Concrete Production Callers |
|---|---|---|
| `ExprInput` | `enum ExprInput { Panel(Box<Panel>), Vector(VectorSlice), Neighbor(NeighborView), Event(EventView) }`; `ExprInput::panel(Panel) -> Self` | `alfars-lab/src/{scheduler.rs:36,3966, factor_matrix.rs:29, ephemeral_eval.rs, strat_label.rs:18, strat_library_research.rs:15}`, `alfars-mine/src/panel.rs:13` |
| `CheckedInputRequirement` | `field(&self) -> &FieldName`, `frequency(&self) -> Frequency`, `dtype(&self) -> ValueType` | `alfars-expr/src/eval.rs:256` (`PreparedEvalRequest::required_inputs`) |
| `Participation` | `struct Participation { pub members: Vec<BTreeSet<InstrumentId>>, pub min_count: usize, pub fingerprint: String }` | `alfars-lab/src/{factor_matrix.rs:29, strat_label.rs:18}`, `alfars-mine/src/panel.rs:31,192` |
| `PreparedEvalRequest` | `new(factor_id, CheckedExpr, Vec<ExprInput>, market, window, participation, registry)`, `new_shared(..., Arc<[ExprInput]>, ...)`, `new_shared_with_dense_mask(..., Option<(Arc<Vec<u8>>, usize, String)>, ...)`, `with_calendar_days(Option<Arc<[i32]>>)`, `expression()`, `required_inputs()`, `executable_operator_closure()`, `pub calendar_days: Option<Arc<[i32]>>` | `alfars-lab/src/{scheduler.rs:3966,3976, factor_matrix.rs:1126,2058,2518,2859,3116, ephemeral_eval.rs:248,258,342, strat_label.rs:830}`, `alfars-mine/src/panel.rs:286` |
| `scalar_cache_slots` | `pub fn scalar_cache_slots(expression: &CheckedExpr) -> Result<usize, FactorError>` | `alfars-lab/src/{factor_matrix.rs:806, scheduler.rs:5834, strat_library_research.rs:71}` |
| `ScalarPartition` | `ScalarPartition::new(expression: &CheckedExpr, registry: &OperatorRegistry, minimum_observations: u64, all_available_history: bool) -> Result<Self, FactorError>`, `peak_shape(&self, rows: usize, columns: usize) -> (usize, usize)` | `alfars-lab/src/{strat_library_research.rs:63, factor_library.rs:745}` |
| `EvalEngine` | `new(&OperatorRegistry)`, `estimate_memory(&self, request: &PreparedEvalRequest) -> Result<usize, FactorError>`, `evaluate_batch(&self, request: &PreparedEvalRequest) -> Result<FactorValue, FactorError>`, `evaluate_raw_matrix(&self, request: &PreparedEvalRequest) -> Result<Vec<f64>, FactorError>`, `evaluate_partitioned(&self, request: &PreparedEvalRequest, partition: &ScalarPartition) -> Result<FactorValue, FactorError>` | `alfars-lab/src/{scheduler.rs:3966, factor_matrix.rs:1136,2074,2529,3122,3148, ephemeral_eval.rs:260,343, strat_library_research.rs:360}`, `alfars-mine/src/panel.rs:306,394` |
| `operator_output_hygiene` | `pub fn operator_output_hygiene(values: impl IntoIterator<Item = f64>) -> Result<(), FactorError>` | `alfars-expr/src/eval.rs:1209` (and integration/contract tests) |

> **Direct `&PreparedEvalRequest` Signatures**: Deleting the zero-caller compatibility bridge `EvalRequest` / `PreparedEvalRequestSource` simplifies `estimate_memory`, `evaluate_batch`, `evaluate_raw_matrix`, and `evaluate_partitioned` to accept `&PreparedEvalRequest` directly.

### 2.2 `FactorValue` & Removal of `input_version_wire`

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct FactorValue {
    pub id: alfars_contracts::domain_ids::expr::FactorId,
    pub expression: Expr,
    pub market: String,
    pub version: FactorVersion,
    panel: PanelCore,
    pub input_version: PanelVersion,
    pub instance_fingerprint: String,
    pub marks: Vec<QualityMark>,
    pub mask_fingerprint: Option<String>,
}
```

- **Retained Methods**: `try_new`, `dates`, `instruments`, `values`, `missing`, `panel`, `input_version`, `instance_fingerprint`, `mask_fingerprint`, `version`, `rebind_projected_input_version` (`alfars-lab/src/factor_matrix.rs:1284`), `with_panel` (`alfars-lab/src/factor_matrix.rs:1678`), `publish(&self, reason: RevisionReason) -> Result<Self, FactorError>` (immutable revision creation; rejects `RevisionReason::Initial` when `self.version.seq > 1` with `FactorError::VersionConflict`).
- **L3 Provenance Seam (Zero `alfars_data::legacy::*` in Core)**:
  - **REMOVE** `pub input_version_wire: Option<alfars_data::legacy::research::StablePanelVersion>`, `FactorValue::bind_input_version_wire`, and `FactorValue::input_version_wire()` from `FactorValue`.
  - L3 `alfars-lab` (`alfars-lab/src/{records.rs:2008,3172, scheduler.rs:4030, factor_matrix.rs:1304, strat_library_research.rs:397}`) already stores `stable_input_version: StablePanelVersion` directly on `FactorValueRecord` (`records.rs:2019`); Stage 3 passes `StablePanelVersion` directly into `FactorValueRecord::from_value(...)` without threading it through L2 `FactorValue`.
- **Zero-Panic Channel Access**: `FactorValue::values(&self) -> &[f64]` and `FactorValue::missing(&self) -> &[Option<MissingReason>]` eliminate the baseline `.expect("FactorValue constructor enforces one channel")` calls (`eval.rs:4350, 4361`) via safe slice fallback (`&[]` unreachable after `try_new` single-channel enforcement) or verified single-channel accessor on `PanelCore`.
- **Unified `cs_qbucket` Dispatch**: `eval` dispatches DSL `cs_qbucket(x, k)` to `kernels::cs::cs_qcut` (+1 offset for 1-based buckets `1..=k`), deleting the approximate `f64` duplicate (`kernels.rs:5406`).

### 2.3 Causal Single-Session Panel Lag (`lag_factor_panel_once`)

Canonical single placement in `eval` (re-exported at crate root `pub use eval::lag_factor_panel_once;`), preserving `kernels`'s zero-`alfars-data` boundary:

```rust
/// Applies the sole one-session causal factor lag to a single-channel `PanelWire`.
/// - Row 0 is unavailable (`values = None`; preserves `MissingReason::NotInUniverse`
///   from raw row 0, otherwise `MissingReason::Missing`).
/// - Row `t >= 1` carries strictly decision-day `t - 1` value AND membership
///   (`raw.missing[t - 1]`), never peeking at day-`t` EOD membership or halts (CR-205).
/// Downstream consumers MUST NOT lag again.
pub fn lag_factor_panel_once(
    raw: &alfars_data::PanelWire,
) -> Result<alfars_data::PanelWire, FactorError>;
```

- **Concrete Production Callers**:
  - `alfars-mine/src/panel.rs:309, 397` (`score_prepared`, `lagged_values_prepared`)
  - `alfars-lab/src/factor_onboarding_diagnostics.rs:1258`
- **Preconditions**: `raw.channel_count == 1`, non-empty `dates` and `instruments`, checked `dates * instruments == raw.values.len() == raw.missing.len()`, else returns `Err(FactorError::ContractViolation)`.

---

## 3. Direct-Deleted Zero-Caller Evaluation APIs

Deleted directly in Stage 1 (zero external production callers):

- `EvalRequest`, `PreparedEvalRequestSource` (and private `Sealed` trait), `PreparedEvalRequest::check`
- `FactorStream` (`advance`, `replay`) and `EvalEngine::evaluate_stream`
- `DebugSnapshot`, `SnapshotStage`, and `EvalEngine::debug_snapshot`

---

## 4. Execution, Memory-Budget, CSE, Causality & Safety Contracts

### 4.1 Request Admission & Hygiene Ordering

Every evaluation entrypoint (`evaluate_batch`, `evaluate_raw_matrix`, `evaluate_partitioned`) enforces fail-closed checks in deterministic order:

1. **Registry & Capability Closure**: `request.expression.require_executable(&self.registry)?`, structural evaluation capability, and leaf constructibility precede inspecting opaque input carriers.
2. **Window Guard**: `request.window.is_some()` returns `Err(ContractViolation)` (windowing must be performed via a Data-owned projected `Panel`).
3. **Input & Participation Binding**: Proves every `CheckedInputRequirement` is present in bound carriers (`Err(Lookup)` if absent), verifies vector slice axis/dimension alignment and absence of unsupported vector `MissingReason`, validates participation mask row alignment, non-empty `fingerprint`, `min_count <= n_instr`, and absence of off-axis `InstrumentId`s.
4. **Entry Hygiene**: Rejects any `±Inf` in scalar or vector input carriers with `Err(FactorError::Numerical)`.
5. **Output Hygiene**: Rejects any `±Inf` produced by any terminal operator kernel with `Err(FactorError::Numerical)`.

### 4.2 Iterative CSE, Memory Accounting & Partition Equivalence

- **Explicit-Worklist DAG Evaluation**: Evaluates nodes iteratively (zero recursion) keyed by admitted `Expr` allocation pointer so demanded `Let` bindings execute once and unused `Let` bindings are never entered.
- **Eager Slot Release**: Tracks `remaining_consumers` per node and drops each intermediate `Array2<f64>` immediately when its last consumer exits. Peak live scalar slots equal `scalar_cache_slots(&expression)` (conservatively counting the newly inserted result before releasing its children).
- **Memory Estimate (`estimate_memory`)**: `live_slots * rows * instruments * 8 + max_ts_window * instruments * 8` with checked arithmetic (`Err(ResourceLimit)` on overflow), where `live_slots = (scalar_cache_slots + 1).min(unique_nodes)`.
- **Bounded Partition Evaluation (`ScalarPartition` & `evaluate_partitioned`)**:
  - Shares the exact registry-driven operator lookback & recursiveness classification with `CheckedExpr::warmup_requirements`.
  - Rejects recursive cross-sectional expressions (`all_history && cross_section`) with `Err(FactorError::ResourceLimit)` because neither date slicing nor asset slicing is sound.
  - Non-recursive expressions slice along dates (`date_block = 128` with `overlap = root.lookback.max(source_lookback)`); pure-TS recursive expressions slice along assets (`asset_block = 64`, full history).
  - **Bit-Exact Equivalence & Error Determinism**: For every supported expression, `evaluate_partitioned` produces bit-identical output to `evaluate_batch` (and selects the earliest genuine failing DAG worklist node across slices rather than whichever slice fails first).

### 4.3 Three-Stage Participation & PIT Causality Contract

1. **Time-Series Operators (Mask-Free)**: Rolling/recursive TS operators consume full-history instrument columns so late universe entrants retain valid pre-entry lookback windows without artificial gaps.
2. **Cross-Sectional & Group Operators (Masked)**: Evaluate strictly over each date's active PIT members (`is_member(r, c)`). Rows whose valid-member count drops below `participation.min_count` fail closed (`Err`), never emitting unstable statistics.
3. **Output-Stage Scoping**: Non-member cells are masked to `NaN` with `MissingReason::NotInUniverse` (never generic `Missing`) and `mask_fingerprint` rides into `FactorValue.instance_fingerprint`.
4. **Zero Look-Ahead (`audit_truncation(..., tol = 0.0)`)**: Truncating any input `Panel` at any historical date `T_cut` MUST leave all evaluated outputs for dates `t <= T_cut` bit-for-bit identical (`max_abs_diff == 0.0`) across every causal operator in `OperatorRegistry::platform()`.

### 4.4 `#![forbid(unsafe_code)]` Lockdown

- **Production Replacement (`eval.rs:1195`)**: Replace `Arc::make_mut(panel).slice_mut(ndarray::s![..valid_from, ..]).fill(f64::NAN)` (which forced crate-wide omission from `#![forbid(unsafe_code)]` due to `ndarray::s![]` expanding with `#[allow(unsafe_code)]`) with safe row-slice clearing:
  ```rust
  let panel_mut = Arc::make_mut(panel);
  let clear_rows = valid_from.min(panel_mut.nrows());
  if let Some(flat) = panel_mut.as_slice_mut() {
      let end = clear_rows.saturating_mul(panel_mut.ncols());
      if let Some(prefix) = flat.get_mut(..end) {
          prefix.fill(f64::NAN);
      }
  } else {
      for r in 0..clear_rows {
          panel_mut.row_mut(r).fill(f64::NAN);
      }
  }
  ```
- **Test Replacement (`reference_compact_tests.rs:1485-1501`)**: Replace all 9 test-side `ndarray::s![]` macro calls with safe `ndarray::SliceInfo` / `Axis(0)` row indexing helpers.
- **Crate & Policy Lock**: Add `#![forbid(unsafe_code)]` to `crates/alfars-expr/src/lib.rs` and register `"crates/alfars-expr/src/lib.rs"` in `tools/policy.toml [unsafe_audit.forbid_crates]`.

---

## 5. Offline Unit-Test Decoupling & CI Restoration Contract

To restore full offline verification of all **461 `alfars-expr --lib` unit tests** and `crates/alfars/tests/expr_operator_expansion.rs` on clean CI runners without local TuShare lake data:

1. **Decouple `--lib` Unit Tests from Local Lake & External Fixtures**:
   - Remove all references in `crates/alfars-expr/src/{tests.rs, property_tests.rs, reference_compact_tests.rs, eval.rs}` to `alfars_data::legacy::research::oracle_export`, `alfars_data::legacy::research::universe::UniverseLake`, `ALFARS_EXPR_EVIDENCE_ROOT`, and missing `tests/golden/expr_corpus/` files.
   - Replace those inputs with deterministic in-memory synthetic fixtures explicitly labeled as synthetic (covering edge cases: subnormals, near-one `log`, small `exp`, tie ranks, missing masks, multi-instrument panels, and truncation equivalence).
2. **Domino-Delete L1 Oracle Export Harness**: Once `alfars-expr --lib` no longer imports `oracle_export`, domino-delete `crates/alfars-data/src/legacy/research/oracle_export.rs` (`1,649 LOC`).
3. **Delete Silent-Skip Early-Return Tests**: Delete both silent-skip tests in `crates/alfars-expr/tests/expr_contracts.rs:8-78` (`dd_near_one_log_matches_all_golden_real_operands_bit_exact` and `dd_small_exp_matches_all_34056_golden_real_operands_bit_exact`, which silently returned early whenever `tests/golden/expr_corpus/*.json` was absent) and cover certified DD parity via always-running deterministic synthetic unit tests.
4. **CI & Makefile Wiring**: Add both `cargo test -p alfars-expr --lib` and `cargo test -p alfars --test expr_operator_expansion` to `Makefile` (`test` target) and `.github/workflows/ci.yml`.
