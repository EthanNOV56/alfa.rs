# `alfars-book::legacy` Quarantine & Direct-Deletion Specification (Temporary · Deletion-Bound)

> **Status: Temporary / Deletion-Bound Quarantine Specification**
> Layer: **L2 Quarantine (`alfars-book::legacy::{optimizer, neutral_qp}`)** · Architecture: [alfars-book.md](../../../architecture/modules/l2/alfars-book.md) · Governing ADR: [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md)

This temporary, deletion-bound specification defines the two policy-guarded quarantine modules inside `alfars-book` (`legacy::optimizer` and `legacy::neutral_qp`), records the complete Stage 1a zero-caller direct-deletion manifest, specifies the triple legacy domino exit (`alfars_risk::legacy::book_compat`, `alfars_expr::legacy::qcut`, `alfars_data::legacy::research`), locks the exact `tools/policy.toml` rules, and states concrete retirement triggers.

---

## 1. Structural Isolation Invariants

1. **Strictly One-Way Dependency (`legacy → core`, Zero `core → legacy`)**:
   - `legacy::optimizer` may import only `crate::{error, numerics, book}`, L0a `alfars-core`, L0b `alfars-contracts`, `alfars-risk` (core only — zero `alfars_risk::legacy::book_compat`), `nalgebra`, and `serde`.
   - `legacy::neutral_qp` may import only `crate::{error, numerics, book, qp}`, L0a `alfars-core`, L0b `alfars-contracts`, `alfars-risk` (core only), `clarabel::algebra::CscMatrix` (strictly for CSC problem artifact capture, delegating all settings/cones/solving to core `crate::qp`), and `serde`.
   - **Zero** core modules (`error`, `numerics`, `book`, `heuristic`, `erc`, `prep`, `kkt`, `qp`, `controls`) may import `crate::legacy::*` (**0** entries for `alfars-book` in `tools/policy.toml [architecture.legacy_internal_seams]`).
   - **Zero** cross-dependency between the two legacy shells (`legacy::neutral_qp ⊥ legacy::optimizer`): promoting `optimize_neutral` from `Optimizer::optimize_neutral(&mut self, ...)` to a stateless free function severs `neutral_qp -> optimizer` and eliminates `clippy::unused_self`.
2. **Zero Crate-Root Re-Exports**:
   - `crates/alfars-book/src/lib.rs` MUST NOT `pub use` any symbol from `legacy::optimizer` or `legacy::neutral_qp`. All allowlisted external callers import explicitly via `alfars_book::legacy::optimizer::*` or `alfars_book::legacy::neutral_qp::*`.
3. **Zero Inherent Core `impl` Blocks**:
   - `crates/alfars-book/src/legacy/` MUST NEVER define inherent `impl <CoreType>` blocks for any core `alfars-book` nominal type, enforced mechanically by `tools/policy.toml [architecture.legacy_forbid_inherent_impls]`.
4. **Zero Duplicate Clarabel Solver Wrapper & Zero Direct `sha2` / `serde_json` / `ndarray`**:
   - `legacy::neutral_qp` delegates Clarabel settings, cone assembly, and solving to core `crate::qp::{ClarabelSolverDeclaration, LinearQpSettings, build_linear_cones, solve_linear_qp}`.
   - `legacy::neutral_qp` converges all SHA-256 hashing and exact JSON byte counting onto L0a `alfars_core::codec::canonical_json::{Sha256Sink, canonical_json_to_vec, canonical_json_exact_len}` and `Sha256Hex`, deleting `sha2`, `serde_json`, and `JsonByteCounter`.
   - `legacy::optimizer` removes `ndarray` completely (operating directly on flat row-major `&[f64]` slices from `CovarianceView::covariance.as_slice()`) and delegates simplex/box projection to core `crate::numerics::project_box_simplex`.
5. **Monotonic Shrinkage Only**:
   - No new public types, fields, or capabilities may be added to `legacy/`. Zero-caller symbols are deleted directly in Stage 1a (§4).

---

## 2. Quarantined Module 1: `alfars_book::legacy::optimizer`

- **File**: `crates/alfars-book/src/legacy/optimizer.rs`
- **Allowlist (`tools/policy.toml`)**: `["alfars", "alfars-lab"]`
- **Sole External Production Caller**: `crates/alfars-lab/src/scheduler.rs:1093-1142` (`run_book`), plus test caller `crates/alfars-lab/src/scheduler.rs:8438-8466` (`lane4_constraints_assembly_only`) and workspace facade `crates/alfars/src/lib.rs:9`.

### 2.1 Caller-Backed Public Inventory

| Group | Quarantined Symbols | Baseline Origin | Verified Callers |
|---|---|---|---|
| **Absorbed `DEBT-081` Constraint DTOs** | `ConstraintKind`, `GroupDecl`, `ConstraintDecl`, `PortfolioBudget` | `crates/alfars-risk/src/legacy/book_compat.rs:21-59` | `legacy::optimizer::assemble`, `crates/alfars-lab/src/scheduler.rs:8440-8464` (updated from `alfars_risk::legacy::book_compat`) |
| **Book-Local Factor Spec** | `FactorExposureSpec { pub dimension: String }` (replaces dummy `alfars_risk::legacy::book_compat::Exposure` inside `FactorExposureConstraint.dimension`) | Replaces `constraints.rs:29,142-147` | `FactorExposureConstraint.dimension` (serialized/deserialized inside `OptimizerConstraints` at `scheduler.rs:1099`; closes `alfars-book` dependency on `alfars_risk::legacy::book_compat::Exposure`) |
| **Assembled Constraints** | `GroupConstraint`, `FactorExposureConstraint`, `CashBufferConstraint`, `MaintenanceMarginConstraint`, `OptimizerConstraints`, `assemble`, `check_group_feasibility` | `crates/alfars-book/src/constraints.rs:18-44,58-207` | `crates/alfars-lab/src/scheduler.rs:1099,1141,8464` |
| **Objective Declarations** | `ObjectiveForm`, `ObjectiveFunction`, `ObjectiveParam`, `ObjectiveParamKey`, `ParamClass` | `crates/alfars-book/src/objective.rs:5-47` | `crates/alfars-lab/src/scheduler.rs:1093,1130` |
| **Legacy Solver & Relax Declarations** | `SolverDecl`, `CovTreatment`, `Regularization`, `RelaxLadder` | `crates/alfars-book/src/numerics.rs:5-26`, `relax.rs:9-13` | `crates/alfars-lab/src/scheduler.rs:1095,1097,1132,1134` |
| **Stateful Legacy Optimizer** | `Optimizer` (`new`, `Default`, `declare_objective(&mut self, objective: &ObjectiveFunction)`, `declare_relax_ladder`, `declare_solver`, `optimize`) | `crates/alfars-book/src/lib.rs:100-336,403-407` + internal `solver.rs` PGD/CCD engine | `crates/alfars-lab/src/scheduler.rs:1129-1142` |

### 2.2 Behavioral & Cleanup Contracts inside `legacy::optimizer`

- **Removed `ndarray` & Unified Projection**: Internal `solve_mv` and `solve` operate directly on `&[f64]` row-major covariance slices (`view.covariance.as_slice()`); `project` delegates to core `crate::numerics::project_box_simplex` (deleting duplicate `solver::project_box_hyperplane`).
- **Removed Dead `BlackLittermanViews` & Bare `#[allow]`**: `declare_objective(&mut self, objective: &ObjectiveFunction)` drops the dead `views: Option<&BlackLittermanViews>` parameter (`scheduler.rs:1130` always passed `None`). Deserializing `ObjectiveForm::BlackLitterman` returns `Err(FeasibilityError::Declaration { reason: "BlackLitterman views removed in ADR-013".into() })`. Internal `solve` groups its arguments into a private `LegacySolveRequest<'a>` struct, eliminating bare `#[allow(clippy::too_many_arguments)]` (`solver.rs:485`).
- **Honest Documentation of Legacy Limitations**:
  - `RelaxLadder` execution in `Optimizer::optimize` relaxes `PositionCap`, `Turnover`, and `Leverage` only; `RelaxCategory::GroupCap | RelaxCategory::FactorExposure` remain documented no-ops (matching baseline `lib.rs:281`) and are **not** silently fixed or expanded in quarantined code.
  - `Optimizer` retains internal `RefCell<Vec<RelaxEvent>>` only while quarantined (`!Sync`); new workflows MUST use stateless core solvers (`kkt`, `qp`, `erc`, `controls`).
  - `map_positions` (`lib.rs:410-500`) has **0 external callers** and becomes private inside `legacy::optimizer`.

---

## 3. Quarantined Module 2: `alfars_book::legacy::neutral_qp`

- **File**: `crates/alfars-book/src/legacy/neutral_qp.rs`
- **Allowlist (`tools/policy.toml`)**: `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`
- **Purpose**: Quarantines the CR-083 warehouse benchmark-neutral QP profile, L3 `OptRun` memory-preflight accounting (including its 13 checkpoint role names), and immutable solve artifacts until L3 `alfars-lab` / `alfars-diag` refactoring retires or relocates them.

### 3.1 Caller-Backed Public Inventory

| Symbol | Methods Retained (Verified Caller-Backed) | Verified External Production Callers |
|---|---|---|
| `OptIdError`, `OptRunId`, `WeightArtifactId` | Re-exported from `alfars_contracts::domain_ids::opt` | `crates/alfars-lab/src/{opt_run.rs:9-10,1825, research_bundle.rs:15, portfolio_run.rs:2261,2270-2271, lib.rs:2339}`, `crates/alfars-py/src/{opt.rs:450, ns/opt.rs:902, portfolio.rs:26}` |
| `ChinaStyleExposureDimension` | `validate(&self) -> Result<(), FeasibilityError>` (added for Stage 3 Python ctor) | `crates/alfars-py/src/opt.rs:225,239`, `crates/alfars-lab/src/real_opt_fixture_tests.rs:364` |
| `ChinaStyleExposureSet` | `validate(&self) -> Result<(), FeasibilityError>` (added for Stage 3 Python ctor) | `crates/alfars-py/src/opt.rs:267,275`, `OptRunRequest.style_set` |
| `NeutralObjectiveDeclaration` | `validate(&self) -> Result<(), FeasibilityError>` (added for Stage 3 Python ctor) | `crates/alfars-py/src/opt.rs:330,338`, `OptRunRequest.objective` |
| `NeutralConstraintDeclaration` | `validate(&self) -> Result<(), FeasibilityError>` (added for Stage 3 Python ctor) | `crates/alfars-py/src/opt.rs:391,400`, `OptRunRequest.constraints` |
| `OptRunRequest` | `validate(&self)` (delegates to sub-declaration `.validate()` + core `ClarabelSolverDeclaration::validate`), `deterministic_fingerprint(&self)` | `crates/alfars-lab/src/opt_run.rs:10,1262,1343,1409,1471,1485,1780`, `crates/alfars-py/src/opt.rs:425,453,466,475,498` |
| `NeutralOptInput` | `from_signal_ref`, `asset_keys` (**pruned**: 0-caller `expected_returns`, `request_fingerprint`) | `crates/alfars-lab/src/opt_run.rs:9,1390,1759,1807,1850` |
| `NeutralityInputs<'a>` | Fields `{ industries, benchmark, styles }` | `crates/alfars-diag/src/lib.rs:483`, `crates/alfars-lab/src/opt_run.rs:9,1811,1858` |
| `OptResourcePlan` | Serde carrier (**pruned**: all 12 zero-caller getters) | `crates/alfars-lab/src/opt_run.rs:1272,1396,1454,1670,1822` |
| `OptResourceUsage` | Fields `{ sessions, source_owner_bytes }` | `crates/alfars-lab/src/opt_run.rs:1675` |
| `OptProblemArtifact` | `problem_fingerprint`, `request_fingerprint` | `crates/alfars-lab/src/opt_run.rs:9,365,382,428,440,540,568,1147,1200,1829,1840,1846-1848,1923,1940,1944,2076,2287,2314` |
| `OptSolveEvidence` | `problem_fingerprint`, `status`, `signal_fingerprint`, `solver_producer_code_hash`, `weight_content_id`, `deterministic_fingerprint` (**pruned**: 13 zero-caller getters) | `crates/alfars-diag/src/lib.rs:482,535,551,552`, `crates/alfars-lab/src/opt_run.rs:10,367,372,430,441,542,574,1160,1199,1825,1842,1847,1849,1886,1918,1954,2307,2313`, `crates/alfars-lab/src/research_bundle.rs:1715` |
| `OptSolveOutput` | `asset_keys`, `weights`, `evidence`, `problem` | `crates/alfars-lab/src/opt_run.rs:10,1404,1825-1832,1918-1944` |
| `derive_weight_artifact_id` | Free function | `crates/alfars-lab/src/opt_run.rs:223`, `legacy::neutral_qp::optimize_neutral` |
| `preflight_neutral_resource_plan` | Free function (uses `canonical_json_exact_len`, core `qp::LinearQpSettings::standard`, `alfars_risk::dense_lw_workspace_bytes`) | `crates/alfars-lab/src/opt_run.rs:1670` |
| `optimize_neutral` | **Stateless free function** (promoted from `Optimizer::optimize_neutral(&mut self, ...)`; delegates solve to core `crate::qp::solve_linear_qp`) | `crates/alfars-lab/src/opt_run.rs:1816-1823` (updated from `Optimizer::new().optimize_neutral(...)`; preserves `opt_run.rs:2793` source check) |

### 3.2 L0a Codec & Bit-Exact Fingerprint Preservation (`legacy::neutral_qp`)

- **SHA-256 Digest Helpers**: Replaces `sha2::Sha256` and `write!(&mut output, "{byte:02x}").expect("write to String")` (`benchmark_neutral_qp.rs:29-37`) with L0a `alfars_core::codec::canonical_json::Sha256Sink` and `alfars_core::ids::Sha256Hex::<()>::from_bytes(digest).into_inner()`. Preserves all domain tags (`b"alfars.opt-request\0"`, `b"alfars.opt-problem\0"`, `b"alfars.opt-weights\0"`, `b"alfars.opt-signal-owner\0"`, `b"alfars.opt-solve-evidence\0"`, `b"alfars.opt-clarabel-producer\0"`) and every SHA-256 fingerprint bit-for-bit.
- **Exact JSON Byte Counting**: Replaces hand-rolled `JsonByteCounter` (`benchmark_neutral_qp.rs:387-411`) and `serde_json::to_vec` (`benchmark_neutral_qp.rs:212`) with L0a `canonical_json_exact_len` and `canonical_json_to_vec`, preserving `OptResourcePlan::input_bytes` / `logical_bytes` and `OptSolveEvidence::deterministic_fingerprint` bit-for-bit.

---

## 4. Stage 1a Zero-Caller Direct-Deletion Manifest

Every symbol, method, getter, test file, and `#[cfg(test)]` shim below has **verified zero external production callers** across the workspace and is **deleted directly** (never quarantined into `legacy/`):

| Deleted Item | Baseline Location | Verification / Rationale |
|---|---|---|
| `pub fn _unused(_r: RiskModelId)` | `crates/alfars-book/src/lib.rs:559` | **0 callers**; placeholder function. |
| `risk_model.rs` (`SharedRiskModelId`) | `crates/alfars-book/src/risk_model.rs:1-10`, `lib.rs:28,61` | **0 external callers** (`tests.rs:74` only). |
| `SecurityFilter`, `SecurityFilterRule` | `crates/alfars-book/src/constraints.rs:47-56`, `lib.rs:48` | **0 callers** workspace-wide. |
| `BlackLittermanViews` (`validate`) | `crates/alfars-book/src/lib.rs:76-98,105`, `solver.rs:452-482` | **0 external callers** (`scheduler.rs:1130` passes `None`). |
| `signal_proportional_weights` | `crates/alfars-book/src/lib.rs:505-525` | **0 external callers** (`tests.rs:749` only). |
| `volatility_inverse_weights` | `crates/alfars-book/src/lib.rs:529-557` | **0 external callers** (`tests.rs:767` only); eliminates production `assert_eq!` panic at `lib.rs:532`. |
| `Optimizer::{assemble_constraints, take_pending_relax_events, take_pending_relax_facts, build_relax_decision_fact, to_book}` | `crates/alfars-book/src/lib.rs:120-124,201-207,340-400` | **0 external production callers**; eliminates 3 `clippy::unused_self` and bare `#[allow(dead_code)]` at `lib.rs:121`. |
| `Book::with_weights_artifact` | `crates/alfars-book/src/book.rs:228-231` | **0 callers** workspace-wide. |
| `FeasibilityError::{SolveDegenerate, ModelError}` | `crates/alfars-book/src/error.rs:17-19,23-26` | **0 callers**; breaks `error -> book` and `error -> RiskModelId`. |
| Unused `RelaxEventId` re-export | `crates/alfars-book/src/relax.rs:31`, `lib.rs:57` | **0 callers** via `alfars-book` (callers use `alfars_contracts::domain_ids::strat_risk::RelaxEventId`). |
| 12 `OptResourcePlan` getters (`assets`, `groups`, `sessions`, `styles`, `rows`, `p_nonzeros`, `a_nonzeros`, `input_bytes`, `matrix_bytes`, `risk_workspace_bytes`, `output_artifact_bytes`, `logical_bytes`) | `crates/alfars-book/src/benchmark_neutral_qp.rs:447-484` | **0 external callers** (internal tests access private fields directly). |
| 13 `OptSolveEvidence` getters (`request_fingerprint`, `iterations`, `objective_value`, `weight_sum_residual`, `max_industry_residual`, `max_style_residual`, `max_bound_residual`, `covariance_fingerprint`, `membership_fingerprint`, `benchmark_fingerprint`, `style_fingerprint`, `strat_fingerprint`, `resource_plan`) | `crates/alfars-book/src/benchmark_neutral_qp.rs:510,519-549,561` | **0 external production callers** (retains the 5 active getters + `deterministic_fingerprint`). |
| 2 `NeutralOptInput` getters (`expected_returns`, `request_fingerprint`) | `crates/alfars-book/src/benchmark_neutral_qp.rs:349-355` | **0 external callers** (retains `from_signal_ref` and `asset_keys`). |
| Dense & compact control solvers (`LongOnlyControlInput`, `CompactLongOnlyControlInput`, `solve_long_only_controls`, `solve_long_only_controls_with_pins`, `solve_compact_long_only_controls`, `controls_compact::Plan::new`) | `crates/alfars-book/src/controls.rs:33-80,302-694`, `controls_compact.rs:57-126`, `lib.rs:14-17` | **0 external production callers** (`alfars-lab/src/{controlled_opt.rs:4-8,30, controlled_opt_stream.rs, controlled_opt_tests.rs}` are all `#[cfg(test)]` — migrated to `solve_projected_long_only_controls` or local test coverage); eliminates `unreachable!()` at `controls.rs:483`. |
| 5 broken cross-crate `#[cfg(test)] pub use` helpers (`projected_pattern_allocation`, `test_numerical_zero`, `test_finalize_controlled_weights`, `test_real_neutral_inputs`, `test_real_neutral_resource_plan`) | `crates/alfars-book/src/lib.rs:12-13,18-19,31-35`, `controls.rs:15-16,749-779`, `controls_compact.rs:217-301`, `benchmark_neutral_qp.rs:1457-1606` | Broken cross-crate `cfg(test)` pattern (downstreams cannot compile dependency `cfg(test)` exports); migrate/remove test-only calls in `alfars-lab/src/{opt_run.rs:2628,2635, strat_opt_allocation_real.rs:408, controlled_opt_tests.rs:570-632}`. |
| `crates/alfars-book/tests/decision_facts.rs` | `crates/alfars-book/tests/decision_facts.rs:1-58` | Only tested deleted `Optimizer::build_relax_decision_fact`. |
| `JsonByteCounter` & hand-rolled `Sha256` hex formatter | `crates/alfars-book/src/benchmark_neutral_qp.rs:24-37,387-411` | Replaced by L0a `Sha256Sink`, `Sha256Hex`, and `canonical_json_exact_len`; eliminates `.expect("write to String")` at line 34. |
| Dead Python `OptPreparation` shim (Stage 3) | `crates/alfars-py/src/opt.rs:873-889`, `lib.rs:79,174`, `__init__.py:104,188`, `__init__.pyi:2557-2561,5764` | **0 Python constructors or return paths**. |

---

## 5. Triple Legacy Domino Exit Table

ADR-013 retires all **3** legacy quarantine allowlists currently consumed by `alfars-book` (`3 → 0` consumed allowlists; `0` L1 production or dev dependencies):

| Consumed Allowlist | Baseline (`63f1e40`) | ADR-013 Migration Action | Target Post-ADR-013 State |
|---|---|---|---|
| **`alfars_risk::legacy::book_compat`** | **4 crates** (`alfars`, `alfars-book`, `alfars-diag`, `alfars-lab`); `crates/alfars-risk/src/legacy/book_compat.rs` is `80 LOC` (7 types) | Move `ConstraintDeclId` → core `alfars_book::book`; move `ConstraintDecl`, `ConstraintKind`, `GroupDecl`, `PortfolioBudget` → `alfars_book::legacy::optimizer`; replace `FactorExposureConstraint.dimension` with book-local `FactorExposureSpec` (dropping `Exposure`); update `alfars-lab/src/scheduler.rs:8440`; remove stale `"alfars"` entry; delete those 5 types from `alfars-risk/src/legacy/book_compat.rs`. | Closes **`DEBT-081`**; shrinks `book_compat.rs` **`80 → ~25 LOC`** (`Exposure` & `RiskAssessment` only) and allowlist **`4 → 1` crate (`["alfars-diag"]` only)** |
| **`alfars_expr::legacy::qcut`** | **5 crates** (`alfars-book`, `alfars-diag`, `alfars-executor`, `alfars-lab`, `alfars-py`); 4 test-only lines at `controls.rs:1235,1239` & `controls_projected_tests.rs:114,118` | Replace 4 test lines with deterministic synthetic target weight vectors; drop `alfars-expr` from `crates/alfars-book/Cargo.toml [dev-dependencies]`. | Shrinks allowlist **`5 → 4` crates**; zero `alfars-expr` dependency in `alfars-book` |
| **`alfars_data::legacy::research`** | **10 crates** (dev-test-only local-lake fixtures in `benchmark_neutral_qp.rs`, `controls.rs`, `controls_compact_tests.rs`, `controls_projected_tests.rs`) | Replace all private local-lake `--lib` tests with deterministic offline synthetic L0 `data_views` test doubles (`BenchmarkWeightView`, `IndustryMembershipView`, `DailyReturnView`, `DailyStyleProjectionView`, `TerminationNoticeView`); drop `alfars-data[test-support]`, `approx`, and `proptest` from `[dev-dependencies]`. | Shrinks allowlist **`10 → 9` crates**; completes **zero-L1 exit** (**7 prod / 0 dev deps**) and revives offline `cargo test -p alfars-book --lib` in CI |

---

## 6. Mechanical Policy Gates (`tools/policy.toml`)

Enforced mechanically by `tools/check_policy.py` on every `make check`:

```toml
[architecture.legacy_quarantine]
# Stage 1a: close DEBT-081 (shrink alfars_risk::legacy::book_compat 4 -> 1 crate)
"alfars_risk::legacy::book_compat" = [
    "alfars-diag",
]

# Stage 1a: quarantine active legacy optimizer & CR-083 neutral_qp shells
"alfars_book::legacy::optimizer" = [
    "alfars",
    "alfars-lab",
]
"alfars_book::legacy::neutral_qp" = [
    "alfars",
    "alfars-diag",
    "alfars-lab",
    "alfars-py",
]

# Stage 1b: remove "alfars-book" from both "alfars_expr::legacy::qcut" (5 -> 4)
# and "alfars_data::legacy::research" (10 -> 9).

[architecture.legacy_forbid_inherent_impls]
"crates/alfars-book/src/legacy" = [
    "AlphaTransform",
    "AssetBoxInputs",
    "Book",
    "BookId",
    "BookSource",
    "ClarabelSolverDeclaration",
    "ConstraintDeclId",
    "ConstraintSource",
    "ConstraintViolation",
    "DisqualifiedPolicy",
    "FeasibilityError",
    "GroupRiskBudgetSpec",
    "HeuristicWeights",
    "KktSolveParams",
    "LongOnlyControlOutput",
    "LongOnlyControls",
    "NumericalQualityMarkers",
    "PortfolioMode",
    "PreparedSection",
    "ProjectedLongOnlyControlInput",
    "RebalanceHysteresisInput",
    "RelaxEvent",
    "RelaxStep",
    "ResearchQpCovariance",
    "ResearchQpMode",
    "ResearchQpProblem",
    "ResearchQpSolution",
    "RiskBudgetSolution",
    "SectionPrepInput",
    "SignalAllocation",
    "SignalMatrixView",
    "SolveStatus",
]

[strict_lint_ratchet]
# Stage 1b: add "crates/alfars-book/src/lib.rs" as the 8th locked workspace crate (7/7 lints)
```

---

## 7. Concrete Retirement Triggers & Exit Criteria

`crates/alfars-book/src/legacy.rs` and `crates/alfars-book/src/legacy/{optimizer.rs, neutral_qp.rs}` (together with their `tools/policy.toml` entries) MUST be deleted once their respective upstream L2/L3 workflows complete migration:

1. **Retirement of `alfars_book::legacy::optimizer` (Allowlist: `["alfars", "alfars-lab"]`)**:
   - **Trigger**: L3 `alfars-lab` refactoring migrates `crates/alfars-lab/src/scheduler.rs::run_book` (`scheduler.rs:1093-1142`) off the stateful legacy `Optimizer` onto stateless core `alfars-book::{kkt, qp, erc, prep}` and retires `lane4_constraints_assembly_only` (`scheduler.rs:8438-8466`).
   - **Exit Verification**: `rg "alfars_book::legacy::optimizer" crates/` returns zero matches; `legacy/optimizer.rs` and its `tools/policy.toml` allowlist entry are deleted.
2. **Retirement of `alfars_book::legacy::neutral_qp` (Allowlist: `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`)**:
   - **Trigger**: L2 `alfars-diag` and L3 `alfars-lab` refactoring relocates the L3 `OptRun` 13-role memory preflight (`preflight_neutral_resource_plan`) and warehouse artifact envelopes (`OptRunRequest`, `OptProblemArtifact`, `OptSolveEvidence`) into L3 `alfars-lab` (or retires CR-083 warehouse neutral runs in favor of unified `BookSpec`/`ResearchQpProblem`), leaving `alfars-book` with zero warehouse-specific types.
   - **Exit Verification**: `rg "alfars_book::legacy::neutral_qp" crates/` returns zero matches; `legacy/neutral_qp.rs`, `legacy.rs`, and the remaining `tools/policy.toml` quarantine and `legacy_forbid_inherent_impls` entries for `alfars-book` are deleted completely.
