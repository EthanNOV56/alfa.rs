# `alfars-expr::{error, ast, operator, checked, parser}` Specification

> Layer: **L2 Pure-Compute Expression Plane (`alfars-expr` Frontend)** · Architecture: [alfars-expr.md](../../../architecture/modules/l2/alfars-expr.md) · Governing ADR: [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md)

This specification defines the contracts for the pure, I/O-free expression frontend DAG (`error` ← `ast` ← `operator` ← `checked` ← `parser`) and the L0a (`alfars-core`) / L0b (`alfars-contracts`) seams that decouple expression compilation from L1 `alfars-data`.

## Compliance Baseline

- **Strict Acyclic Frontend DAG**: `error` has **0 internal dependencies**; `ast` → `{error}` (`ast ⊥ numerics`); `operator` → `{ast, error}` (breaking baseline `ast <-> operator`); `checked` → `{operator, ast, error}`; `parser` → `{checked, operator, ast, error}`.
- **Zero L1 `alfars-data` Coupling**: None of `{error, ast, operator, checked, parser}` may import `alfars_data::*` (including `FieldName`, `storage::sources::*`, or `legacy::*`).
- **Zero Direct `sha2`**: Canonical hashing and construction fingerprints delegate exclusively to L0a `alfars_core::codec::Sha256Sink` and `alfars_core::ids::Sha256Hex`.
- **Caller-First Public Surface**: Every newly added `pub` type or method cites concrete production callers (`crate/file:line`) targeted in ADR-010 Stages 1–3. Zero-caller legacy APIs are deleted directly.
- **Safety & Hygiene**: `#![forbid(unsafe_code)]`, zero production `.unwrap()` / `.expect()` / `assert!`, zero `#[allow(dead_code)]`, Rust 2024 module layout (`0` `mod.rs`, `0` `pub use *`).

---

## 1. L0a & L0b Frontend Decoupling Seams

### 1.1 L0a `alfars-core::ids` Primitives

Moving field naming and deterministic category hashing into L0a `alfars-core` removes all L1 `alfars-data` imports from the expression frontend and kernels:

| Symbol | Target Module | Exact Contract | Concrete Production Callers |
|---|---|---|---|
| `FieldName(pub String)` | `alfars_core::ids` (re-exported by `alfars-data`) | Newtype over canonical `[freq_prefix:]field` identifier (`new(impl Into<String>)`, `as_str(&self) -> &str`, `allocated_bytes(&self) -> u64`, `has_valid_prefix(&self) -> bool` using `alfars_core::ids::parse_freq`; derives `Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize`). `alfars-data` preserves `FieldName::try_new` validation semantics via `DataError::UnsupportedFrequency` where required. | `alfars-expr/src/ast.rs:40,517`, `alfars-expr/src/operator.rs:74`, `alfars-expr/src/checked.rs:78,103`, `alfars-expr/src/eval.rs:68,74,297`, `alfars-data/src/schema/types.rs:570`, `alfars-data/src/panel/core.rs:64` |
| `pub const fn stable_category_hash_i64(label: &str) -> i64` | `alfars_core::ids` | Pure, stateless 64-bit FNV-1a (`offset = 0xcbf2_9ce4_8422_2325`, `prime = 0x0100_0000_01b3`) masked to 52 positive bits (`h & ((1u64 << 52) - 1)`, remapping `0 → 1`) so every hash lies in `1..=2^52 - 1`, round-trips losslessly through IEEE-754 `f64` and `v.round() as i64`, never collides with `-1` missing group sentinels, and is 100% invariant under physical future truncation. | `alfars-expr/src/parser.rs:980`, `alfars-expr/src/calendar_resample.rs:36-64`, `alfars-expr/src/eval.rs:1300,3972`, `alfars-data/src/schema/master.rs:169`, `alfars-data/src/storage/sources.rs:1442-1467`, `alfars-data/src/panel/dense.rs:188`, `alfars-data/src/feed/stream.rs:1099-1207`, `alfars-data/src/panel/dataspec/memory_env.rs:568` |
| `Sha256Sink` & `Sha256Hex` | `alfars_core::codec::Sha256Sink`, `alfars_core::ids::Sha256Hex` | Existing L0a streaming SHA-256 sink and 64-char lowercase hex encoder; replaces all direct `sha2` crate imports across `alfars-expr` (`ast`, `operator`, `checked`, `eval`, `legacy/{qcut, factor_warehouse}`). | `alfars-expr/src/ast.rs:417-424`, `alfars-expr/src/operator.rs`, `alfars-expr/src/checked.rs`, `alfars-expr/src/eval.rs:4289,4330` |

> **Purity vs. Reverse Label Resolution**: `alfars_core::ids::stable_category_hash_i64` performs **no global interning** (zero `OnceLock`/`RwLock` state in L0a). String literals hashed during parsing are recorded inside `CheckedExpr`'s request-immutable literal table (`pub(crate) fn string_literal(&self, hash: i64) -> Option<&str>`), while panel column category/symbol lookups use public read accessors on L1 `Panel` (specified in [eval.md](eval.md#1-l1-panel-read-accessor-seam)).

### 1.2 L0b `alfars-contracts::domain_ids::expr` Direct-Cut & `FactorDirection` Sink

- **Direct-Cut of 6 Factor IDs & 7 Lifecycle/Freshness/Admission Enums**: Remove crate-root re-exports of `FactorId`, `FactorDefinitionId`, `FactorEvaluationId`, `FactorReleaseId`, `FactorCandidateId`, `FactorResearchScopeId`, `FactorLifecycle`, `FactorFreshness`, `FactorAdmissionVerdict`, `FactorAdmissionRejection`, `FactorAdmissionDisposition`, `FactorDueReason`, and `FactorFreshnessVerdict` from `alfars-expr/src/lib.rs`. All downstream crates (`alfars-book`, `alfars-diag`, `alfars-distributed`, `alfars-lab`, `alfars-mine`, `alfars-py`, `alfars-strat`, `alfars-warehouse`) import these directly from `alfars_contracts::domain_ids::expr`.
- **Sink `FactorDirection` into L0b `alfars-contracts::domain_ids::expr`**:
  ```rust
  #[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
  pub enum FactorDirection {
      Long,
      Reverse,
  }
  ```
  - **Concrete Production Callers**: `alfars-diag/src/factor_evidence.rs:15`, `alfars-distributed/src/research.rs:4025`, `alfars-executor/src/serial_matrix.rs:21`, `alfars-lab/src/{factor_library.rs:12, factor_matrix.rs:32, factor_warehouse.rs:48, local_mine.rs:68, scheduler.rs:42, strat_library.rs:12}`, `alfars-py/src/{declarative_warehouse.rs:87, diag.rs:45, factor.rs:199, factor_warehouse.rs:130}`.

---

## 2. `error` — Pure Error Taxonomy & Revision Value Leaf

`error` is a **0-internal-dependency leaf** depending strictly on `alfars-core::time::{Frequency, TradingDate}` and `alfars-contracts::domain_ids::expr::FactorIdError`.

### 2.1 Revision Value Types (Breaking `error <-> version <-> eval`)

`FactorVersion` and `RevisionReason` are pure value types with zero dependency on `FactorValue` or golden-diff harnesses. Relocating them from deleted `version.rs` into leaf `error` permanently breaks the baseline `error <-> version <-> eval` cycle:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RevisionReason {
    Initial,
    ImplementationChange,
    UpstreamDataChange,
    ParameterChange,
    MarketReparameterized,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactorVersion {
    pub seq: usize,
    pub reason: RevisionReason,
    pub supersedes: Option<Box<FactorVersion>>,
}
```

- **Concrete Production Callers**: `alfars-expr/src/error.rs:49-52` (`FactorError::VersionConflict`), `alfars-expr/src/eval.rs:4238,4470` (`FactorValue::version`, `FactorValue::publish`), `alfars-lab/src/records.rs:2177,2290,3150`, `alfars-lab/src/factor_research.rs:1495`, `alfars-lab/src/lib.rs:900`, `alfars-mine/src/lib.rs:424`.

### 2.2 `ReferenceKind` & `FactorError`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceKind {
    Operator,
    Factor,
    Contract,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FactorError {
    Parse { source: String },
    UnknownOperator { name: String },
    ContractViolation { detail: String },
    GateRejected { reason: String },
    Numerical { detail: String },
    ResourceLimit { detail: String },
    InsufficientFormation {
        date: TradingDate,
        required_bins: usize,
        occupied_bins: usize,
    },
    NeverFormed {
        date: TradingDate,
        required_bins: usize,
        occupied_bins: usize,
    },
    NoLookahead { at: TradingDate },
    VersionConflict {
        have: FactorVersion,
        want: FactorVersion,
    },
    Lookup {
        kind: ReferenceKind,
        key: String,
    },
    FrequencyGuardrail {
        from: Frequency,
        to: Frequency,
    },
}
```

- **Trait Implementations**: `Display`, `std::error::Error`, and `From<alfars_contracts::domain_ids::expr::FactorIdError>` (mapping to `ContractViolation { detail }`).
- **Directly Deleted Variants (Zero External Callers)**:
  - `FactorError::GoldenDrift { report: GoldenDiffReport }` (deleted with `GoldenBaseline`, `GoldenDiffReport`, `GoldenViolation` in `version.rs`).
  - `FactorError::Storage { reason: String }` (physical storage errors belong exclusively in L1 `alfars-persistence`; `alfars-expr` performs zero disk I/O).

---

## 3. `ast` — Expression IR, Structural Admission & `Expr::render_source()`

`ast` depends strictly on `{error}` and L0a `alfars-core` (`ast ⊥ numerics`, zero `operator` dependency).

### 3.1 Structural Admission Bounds & Core Types

```rust
pub const MAX_PROGRAM_NODES: usize = 10_000;
pub const MAX_PROGRAM_EDGES: usize = 40_000;
pub const MAX_PROGRAM_DEPTH: usize = 10_000;
```

- **Core Types**: `ValueType { Scalar, Vector }`, `VecReduceOp { Std, Mean, Sum, Min, Max, Count }`, `GroupKeyDecl { Field(FieldName), Frequency(Frequency) }`, `Literal { Boolean(bool), Integer(i64), Float(f64), Null }`, `StructuralStats { unique_nodes, edges, max_depth }`, `FactorKey(pub String)`, and `Expr` (12 variants: `Literal`, `Column`, `VectorInput`, `VectorReduce`, `VectorIndex`, `Binary`, `Unary`, `Call`, `Let`, `Align`, `GroupBy`, `Conditional`).
- **Pure Helpers**: `freq_str`, `parse_freq` (delegating to `alfars_core::ids::parse_freq`), `split_field` (re-export of `alfars_core::ids::split_field`), `rule_str`, `parse_rule`, `vec_reduce_name`, `field_to_string`.
- **Cycle-Breaking (`ast <-> operator`)**:
  - Delete deprecated `Expr::validate(&self, registry: &OperatorRegistry)` (superseded by `OperatorRegistry::check_expr`).
  - Provide `pub(crate) fn operator_names(&self) -> Vec<String>` in `ast` (pure AST traversal with zero `operator` import). `impl Expr { pub fn operators(&self) -> Vec<OperatorId> }` moves to `operator` (Section 4), preserving caller compatibility (`alfars-lab/src/{lib.rs:862, package.rs:330, factor_matrix.rs:229}`) while eliminating `ast → operator`.

### 3.2 Structural Admission, Iterative Drop & Canonicalization

- **`Expr::admit(&self) -> Result<StructuralStats, FactorError>`**: Iterative explicit-stack graph admission (zero recursion). Rejects cycles, dangling shared `Arc<Expr>` outside an active `Let` scope, `unique_nodes > MAX_PROGRAM_NODES`, `edges > MAX_PROGRAM_EDGES`, and `max_depth > MAX_PROGRAM_DEPTH` with `FactorError::ResourceLimit`.
- **`Expr::canonical(&self) -> String` & `canonical_for_version(&self, version: &str) -> Result<String, FactorError>`**:
  - Supports `"expr-canonical-v2"` (default, emits `ref(%slot)` for active `Let` bindings and normalizes bare fields to `1d:<name>`) and `"expr-canonical-v1"` (historical replay). Unknown versions return `Err(ContractViolation)`.
  - Commutative binary operators (`add`, `mul`) sort child canonical ropes lexicographically.
  - Signed zero floats normalize `-0.0 → 0.0`; integers with `|v| > 2^53` emit `lit_int(v)` to avoid `f64` precision loss.
  - **Panic-Free**: Zero `.expect()` calls (removing baseline `ast.rs:388,400,1176` `.expect()`).
- **`Expr::key(&self) -> FactorKey`**: Computes lowercase 64-char SHA-256 hex of `self.canonical().as_bytes()` via `alfars_core::codec::Sha256Sink` + `alfars_core::ids::Sha256Hex`.
- **Iterative `Drop` & `PartialEq`**: Both use explicit heap worklists so deep DAGs up to `MAX_PROGRAM_DEPTH = 10_000` never overflow the call stack.

### 3.3 Absorbed Primitive: `Expr::render_source()`

Replaces the external AST-to-DSL printer in `alfars-mine/src/gp.rs:653-692`.

```rust
impl Expr {
    /// Render an admitted `Expr` into canonical, parseable DSL source text using
    /// an iterative explicit worklist (zero recursion, zero panics).
    pub fn render_source(&self) -> Result<String, FactorError>;
}
```

- **Concrete Production Callers**:
  - `alfars-mine/src/gp.rs:92` (`Individual::from_tree`, replacing `render(&tree)`)
  - `alfars-mine/src/gp.rs:534` (`GpSource::mutate`, replacing `render(&ind.tree)`)
- **Non-Goal Boundary**: GP tree evolution, crossover, mutation, and node-path traversal remain strictly in `alfars-mine`.
- **Rendering Truth Table**:

| `Expr` Variant | Rendered DSL Source | Notes |
|---|---|---|
| `Literal(Boolean(b))` | `"true"` / `"false"` | Lowercase boolean keyword |
| `Literal(Integer(i))` | `"{i}"` | Exact decimal representation |
| `Literal(Float(f))` | Finite decimal (`"0.0"` if `f == 0.0`) | Non-finite float returns `Err(Numerical)` (never emits `"inf"`/`"NaN"` unless `Literal::Null`) |
| `Literal(Null)` | `"null"` | Explicit null keyword |
| `Column(field)` | `"{field}"` | Preserves frequency prefix if present (e.g. `1d:close`) |
| `VectorInput(name)` | `"vec({name})"` | Canonical vector-channel syntax |
| `VectorReduce { expr, op }` | `"{vec_reduce_name(op)}({expr})"` | e.g. `vec_mean(vec(ret))` |
| `VectorIndex { expr, index }` | `"vec_index({expr}, {index})"` | Zero-based index |
| `Unary { op, expr }` | `"{op}({expr})"` | Call-form unambiguous precedence |
| `Binary { left, op, right }` | `"{op}({left}, {right})"` | Call-form avoids precedence/associativity drift |
| `Call { name, args }` | `"{name}({a0}, {a1}, ...)"` | Comma-space separated arguments |
| `Let { name, binding, body }` | `"{name} = {binding}; {body}"` | Rejects cycles or un-admitted DAGs via `self.admit()?` before rendering |
| `Align { expr, rule, target }` | `"align({expr}, {rule_str(rule)}, {freq_str(target)})"` | Canonical resample target syntax |
| `GroupBy { expr, keys }` | `"group_by({expr}, [{k0}, ...])"` | Comma-separated field/frequency keys |
| `Conditional { condition, then_expr, else_expr }` | `"if({condition}, {then_expr}, {else_expr})"` | Canonical conditional form |

- **Round-Trip Invariant**: For every admitted `Expr` `e` whose operators are registered in `registry`, parsing `e.render_source()?` via `parse_checked_expression` (when `e` has no `Let`) or `parse_checked_program` produces a `CheckedExpr` with identical `canonical()` and `FactorKey`.

---

## 4. `operator` — Contracts, Boundary Semantics & `OperatorRegistry`

`operator` depends strictly on `{ast, error}` and L0a `alfars-core` (`FieldName`, `Sha256Sink`, `Sha256Hex`).

### 4.1 Retained Public Types & Registry Methods

- **Identity & Versioning**: `OperatorId(pub String)` (`from_name`), `OperatorVersion(pub u32)`.
- **Schema & Semantics Descriptors**: `ArgSpec`, `OutputSpec`, `ValueDomain { Numeric, Boolean }`, `OperatorDep`, `OperatorDepKind { Field(FieldName), Operator(OperatorId) }`, `BoundarySemantics { window_fill, empty_input, all_missing }`, `WindowFill { NaN, Partial { min_periods }, Reject }`, `EmptyInput { NaN, Reject }`, `AllMissing { NaN, Reject, Zero, One }`, `DomainSemantics { zero_division, negative_value }`, `ZeroDivision { NaN, Reject }`, `NegativeValue { Allow, SignSensitive }`, `RankSemantics { tie_rule, rank_stability }`, `TieRule { Average, Competition, StableBreak }`, `RankStability { Stable, Unstable }`, `OperatorContract` (`required_args`, `shape_error`).
- **Construction Metadata**: `ConstructionArgRole { Value, Parameter }`, `OperatorSyntax { Binary, Unary, Call, VectorReduce, VectorIndex }`, `ConstructionDomain { Any, NormalizedFiniteF64, PositiveWindowLiteral, NonnegativeFiniteParameter, ClosedUnitInterval, PositiveUnitInterval, NonEmptyIdentifier }`, `OperatorCapability { Executable, DeclaredOnly { detail } }`, `ConstructionArg`, `OperatorDescriptor`.
- **`OperatorRegistry`**:
  - `OperatorRegistry::platform() -> Self`: Canonical built-in operator set. **Never** registers forward-looking label operators (`fwd_ret`, `fwd_ret_c2c`).
  - `register(&mut self, contract: OperatorContract) -> Result<OperatorId, FactorError>`
  - `get(&self, id: &OperatorId) -> Option<&OperatorContract>`
  - `resolve(&self, name: &str) -> Option<&OperatorContract>`
  - `descriptor(&self, name: &str) -> Option<&OperatorDescriptor>`
  - `list(&self) -> Vec<OperatorId>`
  - `exact_snapshot_matches(&self, other: &Self) -> bool`
- **AST Operator Projection (`operator → ast`)**:
  - `impl Expr { pub fn operators(&self) -> Vec<OperatorId> }` (delegates to `self.operator_names()`). Concrete callers: `alfars-lab/src/{lib.rs:862, package.rs:330, factor_matrix.rs:229}`.
- **Construction Fingerprint**: Computed via `alfars_core::codec::Sha256Sink` + `alfars_core::ids::Sha256Hex` (zero direct `sha2`).

### 4.2 Directly Deleted Dead Types & Methods (Zero External Callers)

- `PreflightProbe`, `PreflightBoundary`, `PreflightReport`, and `OperatorRegistry::preflight(...)` are deleted directly.

---

## 5. `checked` — Checked DAG & Registry-Driven `warmup_requirements`

`checked` depends strictly on `{operator, ast, error}` and L0a `alfars-core`.

### 5.1 Retained Public Types & Methods

- `ExprStructuralStats` (`unique_nodes()`, `child_edges()`, `maximum_depth()`).
- `OperatorConstructionClosureEntry` (`operator()`, `operator_version()`, `construction_schema_version()`, `construction_fingerprint()`).
- `CheckedExpr`:
  - Accessors: `canonical()`, `key()`, `root_type()`, `root_frequency()`, `structural()`, `referenced_fields() -> &[FieldName]`, `operator_construction_closure()`, `normalized()`, `into_normalized()`.
  - Validation: `exact_matches_registry(&self, registry: &OperatorRegistry) -> Result<(), FactorError>`, `require_executable(&self, registry: &OperatorRegistry) -> Result<(), FactorError>` (zero `.expect()` — returns `Err(UnknownOperator)` if descriptor absent).
  - Entrypoint on `OperatorRegistry` (defined in `checked`): `OperatorRegistry::check_expr(&self, raw: Expr) -> Result<CheckedExpr, FactorError>`.
  - Crate-internal string literal table: `pub(crate) fn string_literal(&self, hash: i64) -> Option<&str>` (and `pub(crate) fn with_string_literals(...)`), populated by `parser` so `eval` can resolve literal pattern strings without touching L1 global statics.

### 5.2 Directly Deleted Dead Types & Methods (Zero External Callers)

- `ExprDraftId`, `ExprBuilder<'registry>`, and `OperatorRegistry::builder(&self)` are deleted directly.

### 5.3 Absorbed Primitive: `CheckedExpr::warmup_requirements(&OperatorRegistry)`

Replaces the stale 6-operator warmup copy in `alfars-lab/src/factor_library.rs:241-323` and unifies lookback classification with `eval::ScalarPartition`.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmupRequirements {
    /// Minimum observations required for the first non-warmup output row (>= 1).
    pub minimum_observations: u64,
    /// True iff any demanded operator has unbounded recursive history dependence
    /// (e.g. `ema`, `sma`, `ffill`, `cumsum`, `ts_ewm_*`, `volume_clock_vpin`, `resample_calendar`).
    pub all_available_history: bool,
}

impl CheckedExpr {
    /// Compute exact registry-driven warmup requirements over all demanded DAG nodes.
    /// Fails closed if `self` does not match `registry` or contains an unrecognized
    /// executable descriptor or non-static window parameter.
    pub fn warmup_requirements(
        &self,
        registry: &OperatorRegistry,
    ) -> Result<WarmupRequirements, FactorError>;
}
```

- **Concrete Production Callers**:
  1. `alfars-lab/src/factor_library.rs:241-323, 369` (replaces local `fn warmup(expression: &CheckedExpr) -> Result<LibraryWarmup, String>`).
  2. `alfars-expr/src/eval_partition.rs:334` (target `eval/partition.rs`: `ScalarPartition::new` shares the exact same registry-driven operator support classification table so warmup inference and partition overlap cannot drift).
- **Operator Warmup Classification Truth Table**:

| Operator Class | Examples | `extra_lookback` | `all_available_history` |
|---|---|---|---|
| **Leaves & Pointwise / CS / Group / String / Pricing** | `Literal`, `Column`, `add`, `log`, `cs_rank`, `group_zscore`, `startswith`, `bs_call`, `norm_inv` | `0` | Inherited from children (`OR`) |
| **Unbounded Recursive / Stateful** | `sma`, `ema`, `ffill`, `ts_ema_var`, `ts_ewm_mean`, `cumsum`, `ts_streak`, `ts_cumprod`, `ts_cummax`, `ts_cummin`, `ts_expanding_mean`, `ts_expanding_std`, `ts_ema_dynamic`, `ts_ewm_var`, `ts_ewm_std`, `ts_ewm_cov`, `ts_ewm_beta`, `ts_ewm_alpha`, `ts_ewm_resid`, `volume_clock_vpin`, `resample_calendar` | `0` | `true` |
| **Lag / Difference** | `ts_delay(x, w)`, `ts_delta(x, w)` | `w` (needs `w + 1` obs) | Inherited from children |
| **Returns** | `returns(x)` → `1`; `returns(x, k)` → `k` | `k` (default `1`) | Inherited from children |
| **Windowed Rolling & Correlation-Graph** | All `ts_*` with `ConstructionDomain::PositiveWindowLiteral` (`w`/`window`), `ts_rsquare`, `ekop_pin_mle`, `cs_mean_abs_tscorr`, `cs_topk_corr_mean`, `cs_topk_corr_csad` | `w - 1` (needs `w` obs) | Inherited from children |
| **`Let { binding, body }`** | Demanded edges only (unused bindings are skipped) | Propagates `body` | Propagates `body` |
| **Unknown / Mismatched / Dynamic Window** | Descriptor absent, version mismatch, or non-integer/non-positive window | `Err(ContractViolation)` | Fail closed |

- **Composition Rule**: Iterative post-order over demanded DAG edges. Every leaf starts at `minimum_observations = 1, all_available_history = false`. For an operator node with child requirements `{(L_i, R_i)}`:
  - `minimum_observations = max_i(L_i).checked_add(extra_lookback)` (`Err(ResourceLimit)` on `u64` overflow).
  - `all_available_history = any_i(R_i) || op_is_recursive`.

---

## 6. `parser` — Checked Causal Parser & Explicit Non-Causal Label-Mode AST Gate

`parser` depends strictly on `{checked, operator, ast, error}` and L0a `alfars-core` (`stable_category_hash_i64`, `parse_freq`).

### 6.1 Parser Resource Bounds & Causal Entrypoints

```rust
pub const MAX_SOURCE_BYTES: usize = 1_048_576;
pub const MAX_LEXICAL_TOKENS: usize = 80_000;

pub fn parse_checked_expression(
    expression: &str,
    registry: &OperatorRegistry,
) -> Result<CheckedExpr, FactorError>;

pub fn parse_checked_program(
    program: &str,
    registry: &OperatorRegistry,
) -> Result<CheckedExpr, FactorError>;
```

- **100% PIT-Safe Guarantee**: Neither `parse_checked_expression` nor `parse_checked_program` ever accepts `fwd_ret` or `fwd_ret_c2c` (they fail closed with `FactorError::UnknownOperator`).
- **String Literal Hashing**: Lexed `Tok::Str(text)` computes `hash = alfars_core::ids::stable_category_hash_i64(&text)`, emits `Expr::Literal(Literal::Integer(hash))`, and attaches `(hash, Arc::from(text))` to the resulting `CheckedExpr` literal table (zero `alfars-data` calls).
- **Directly Deleted Deprecated Shims (Zero Production Callers)**: `parse_expression` and `parse_program` are deleted (the lone test caller at `alfars-lab/src/scheduler.rs:10380` migrates to `parse_checked_program`).

### 6.2 Absorbed Primitive: AST-Backed Label-Mode Syntax Guard & Compiler

Replaces the fragile raw-byte parenthesis scanner in `alfars-lab/src/strat_label.rs:36-256` with canonical lexer/AST validation while preserving the strict firewall between causal factor evaluation and non-causal label generation.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LabelFwdOpKind {
    /// `fwd_ret(price, h)`: `price[t + h] / price[t] - 1.0`, settles at `t + h` -> `settlement_offset = h`.
    Forward,
    /// `fwd_ret_c2c(price, h)`: `price[t] / price[t - h] - 1.0`, settles at `t` -> `settlement_offset = 0`.
    CloseToClose,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LabelFwdNode {
    pub placeholder: String,
    pub kind: LabelFwdOpKind,
    pub inner: CheckedExpr,
    pub horizon: usize,
}

impl LabelFwdNode {
    pub fn settlement_offset(&self) -> usize {
        match self.kind {
            LabelFwdOpKind::Forward => self.horizon,
            LabelFwdOpKind::CloseToClose => 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CheckedLabelExpr {
    pub original_source: String,
    pub rewritten: CheckedExpr,
    pub fwd_nodes: Vec<LabelFwdNode>,
    pub required_purge_sessions: usize,
}

/// Fail-closed AST/token-level causal firewall: rejects any call-position
/// invocation of `fwd_ret` or `fwd_ret_c2c` in causal factor/feature source,
/// ignoring `#` comments and quoted string literals.
pub fn reject_label_only_ops(source: &str) -> Result<(), FactorError>;

/// Explicit non-causal label-mode AST compiler: lexes and parses `source`,
/// extracts every `fwd_ret(price, h)` / `fwd_ret_c2c(price, h)` node, validates
/// each causal `inner` price expression and the placeholder-rewritten outer
/// expression against `registry`, and computes `required_purge_sessions`.
pub fn parse_checked_label_expression(
    source: &str,
    registry: &OperatorRegistry,
) -> Result<CheckedLabelExpr, FactorError>;
```

- **Concrete Production Callers**:
  - `reject_label_only_ops`: `alfars-py/src/ns/factor_ops.rs:31,163`, `alfars-py/src/ns/factor.rs:597,743`, `alfars-lab/src/declarative_warehouse.rs:1172`, `alfars-lab/src/factor_matrix.rs:334`, `alfars-lab/src/pipeline_runner.rs:829,1874`, `alfars-lab/src/research_opt.rs:926,930`, `alfars-lab/src/strat_label.rs:608,624`.
  - `parse_checked_label_expression`: `alfars-lab/src/strat_label.rs:1030` (invoked via `evaluate_strat_label` by `alfars-lab/src/strat_lgbm_research.rs:976,1276`, `alfars-lab/src/strat_linear_research.rs:386,725`, `alfars-lab/src/strat_online_research.rs:445,731`, `alfars-py/src/ns/ml.rs:595`).

#### Label-Mode Firewall & Compiler Truth Table

| Input Case | `parse_checked_expression` | `reject_label_only_ops` | `parse_checked_label_expression` |
|---|---|---|---|
| Pure causal expression (`cs_rank(close)`) | `Ok(CheckedExpr)` | `Ok(())` | `Ok(CheckedLabelExpr { fwd_nodes: [], required_purge_sessions: 0, .. })` |
| `fwd_ret(close, 5)` | `Err(UnknownOperator)` | `Err(ContractViolation)` (mapped by Lab to `LabError::Lookahead`) | `Ok` (`placeholder = "__alfars_fwd_ret_0__"`, `horizon = 5`, `required_purge_sessions = 5`) |
| `fwd_ret_c2c(close, 5)` | `Err(UnknownOperator)` | `Err(ContractViolation)` | `Ok` (`kind = CloseToClose`, `horizon = 5`, `required_purge_sessions = 0`) |
| `cs_demean(fwd_ret(close, 5) - fwd_ret(open, 1))` | `Err(UnknownOperator)` | `Err(ContractViolation)` | `Ok` (2 nodes, `required_purge_sessions = max(5, 1) = 5`) |
| Nested `fwd_ret(fwd_ret(close, 2), 3)` | `Err(UnknownOperator)` | `Err(ContractViolation)` | `Err(ContractViolation)` ("nested fwd_ret is not supported") |
| Bad arity `fwd_ret(close)` or `fwd_ret(close, 5, 1)` | `Err(UnknownOperator)` | `Err(ContractViolation)` | `Err(ContractViolation)` ("requires exactly 2 arguments") |
| Bad horizon `fwd_ret(close, 0)` / `fwd_ret(close, -1)` / `fwd_ret(close, 1.5)` | `Err(UnknownOperator)` | `Err(ContractViolation)` | `Err(ContractViolation)` ("horizon must be a positive integer >= 1") |
| Comment `# fwd_ret(close, 5)\nclose` or string `eq_str(symbol, "fwd_ret(1,2)")` | `Ok(CheckedExpr)` | `Ok(())` (lexer skips comments & string literals — fixes raw-byte scanner false positive) | `Ok` (`fwd_nodes: []`, `required_purge_sessions = 0`) |
| Empty/whitespace input or exceeds `MAX_SOURCE_BYTES`/`MAX_LEXICAL_TOKENS` | `Err(Parse / ResourceLimit)` | `Err(Parse / ResourceLimit)` | `Err(Parse / ResourceLimit)` |

---

## 7. Future Extensions (Do Not Implement Yet)

- **Stage-1 Tabular DSL Convergence (`ADR-008 Frozen Debt #1`)**: Unifying `alfars-data/src/panel/dataspec/dsl*.rs` and `joins_deriv.rs` (`2,902 LOC`) onto `alfars-expr`'s acyclic frontend AST and parser is **explicitly deferred** per [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md) (§2, Q1) to a dedicated Stage-1/Stage-2 `DataSpec` unification ADR. Do not add speculative `DslAst` or tabular-join variants to `alfars-expr::{ast, parser}` in ADR-010 Stages 1–3.
