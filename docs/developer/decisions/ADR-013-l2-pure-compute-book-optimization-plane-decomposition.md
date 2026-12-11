# ADR-013: First-Principles L2 Pure-Compute Book Construction & Optimization Plane (`alfars-book`) Decomposition, Triple Legacy Exit, Cross-Workspace Absorption & Quarantine

Status: Accepted (Phase 0A Architecture — Implementation Pending — amends [ADR-001](ADR-001-layered-rust-workspace.md), [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md), and [ADR-007](ADR-007-l0-core-contracts-decomposition.md); coordinates with [ADR-008](ADR-008-l1-data-plane-decomposition.md), [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md), [ADR-010](ADR-010-l2-pure-compute-expression-plane-decomposition.md), [ADR-011](ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md), and [ADR-012](ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md))

## Problem

With L0 decomposed into three strict crates ([ADR-007](ADR-007-l0-core-contracts-decomposition.md)), L1 split into two independent planes (`alfars-data` under [ADR-008](ADR-008-l1-data-plane-decomposition.md) and `alfars-persistence` under [ADR-009](ADR-009-l1-control-plane-persistence-decomposition.md)), and the first three L2 crates decomposed (`alfars-expr` under [ADR-010](ADR-010-l2-pure-compute-expression-plane-decomposition.md), `alfars-strat` under [ADR-011](ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md), and Depth-0 `alfars-risk` under [ADR-012](ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md)), Route B refactoring (`alfars-expr → alfars-strat → alfars-risk → alfars-book → alfars-portfolio → alfars-executor → alfars-diag`) advances to Depth-1 **`crates/alfars-book`** — the sole workspace owner of `clarabel` and `amd`, sitting immediately downstream of `alfars-risk` in the unidirectional L2 allocation pipeline (`alfars-risk → alfars-book → alfars-portfolio → alfars-executor`).

A first-principles baseline audit of `crates/alfars-book` at commit `63f1e40` (**19 `src/` files / `12,240 LOC`** comprising `7,809` production + `4,431` unit-test LOC, plus **3 `tests/*.rs` files / `1,301 LOC`** [`kkt_qp_dust_tests.rs`, `qp_erc_solver.rs`, `decision_facts.rs`] = **`13,541 Rust LOC`**; `0` `mod.rs`, `0` `pub use *`, **`4` `#[path = "..."]` attributes** at `controls.rs:12,18,895` and `controls_projected.rs:567`) exposes six structural defects:

1. **Internal dependency cycle collapse, 6 parallel optimizer engines & inaccurate "QP/SOCP" claims**:
   - Including `lib.rs`, **12 of 16 production modules** collapse into a single strongly connected component (`{benchmark_neutral_qp, book, constraints, controls, controls_compact, controls_projected, erc, error, kkt, lib, research_qp, solver}`); excluding `lib.rs`, two cyclic SCCs remain (`{benchmark_neutral_qp, book, constraints, error}` and `{controls, controls_compact, controls_projected}`). Four non-standard `#[path = "..."]` attributes scatter submodule and test files across the root directory.
   - Six parallel optimizer engines coexist with significant code duplication and drift:
     1. `kkt.rs` (exact dual-bisection / active-set KKT solver);
     2. `research_qp.rs` (research Markowitz/L1-turnover Clarabel QP solver);
     3. `erc.rs` (Spinu Newton + Roncalli CCD risk-budgeting solver);
     4. `controls*.rs` (three Clarabel variants — dense and compact have **0 external production callers**, while projected has 1 external production caller and hardcodes `k != 7` style factors and `MarketTz::AsiaShanghai`);
     5. `benchmark_neutral_qp.rs` (a fourth independent Clarabel CSC builder bundled with ~390 LOC of L3 `OptRun` memory preflight, 13 checkpoint role names, `ChinaStyleExposure*`, and hardcoded `AsiaShanghai`);
     6. Legacy stateful `!Sync` `RefCell` `Optimizer` + `solver.rs` (sole external production caller: `alfars-lab/src/scheduler.rs::run_book`; carries a naive duplicate `solve_risk_parity_ccd`, duplicate `project_box_hyperplane`, and a silent no-op bug on `RelaxCategory::GroupCap | FactorExposure => {}`).
   - Crate docs and living architecture tables inaccurately describe `alfars-book` as a "QP/SOCP" solver: all four Clarabel formulations use strictly `ZeroConeT` and `NonnegativeConeT` (**linearly constrained convex QP** — **0 `SecondOrderConeT` cones** exist anywhere in the crate).
2. **Dead public surface & zero-caller bloat**:
   - Numerous crate-root exports and helper APIs have **zero external production callers**: `pub fn _unused`, `SharedRiskModelId`, `SecurityFilter*`, `BlackLittermanViews`, `signal_proportional_weights`, `volatility_inverse_weights` (which carries a production `assert_eq!` panic), `Optimizer::{assemble_constraints, take_pending_relax_events, take_pending_relax_facts, build_relax_decision_fact, to_book}`, `Book::with_weights_artifact`, dead `FeasibilityError::{SolveDegenerate, ModelError}`, unused `RelaxEventId` re-export, 12 `OptResourcePlan` and 13 `OptSolveEvidence` zero-caller getters, 5 broken cross-crate `#[cfg(test)] pub use` helpers (`projected_pattern_allocation`, `test_numerical_zero`, `test_finalize_controlled_weights`, `test_real_neutral_inputs`, `test_real_neutral_resource_plan`), `tests/decision_facts.rs`, and the dead unconstructable Python `OptPreparation` shim.
3. **Dependency bloat & triple legacy quarantine entanglement**:
   - `crates/alfars-book/Cargo.toml` carries **11 production dependencies** (`alfars-core`, `alfars-contracts`, `alfars-risk`, `clarabel`, `amd`, `nalgebra`, `ndarray` [4 dead lines in `solver.rs`], `serde`, `serde_json` [only 4 production hashing/byte-counting sites plus a hand-rolled `std::io::Write` `JsonByteCounter`], `sha2` [hashing only], unused `chrono` [0 uses]) and **4 dev dependencies** (`alfars-data[test-support]`, `alfars-expr`, unused `approx`, unused `proptest`).
   - `alfars-book` simultaneously occupies **3 separate `tools/policy.toml` legacy quarantine allowlists**:
     1. `alfars_risk::legacy::book_compat` (`DEBT-081` constraint DTOs consumed in `constraints.rs`, `lib.rs`, and `solver.rs`);
     2. `alfars_expr::legacy::qcut` (4 test-only lines at `controls.rs:1235,1239` and `controls_projected_tests.rs:114,118`);
     3. `alfars_data::legacy::research` (dev-test-only local-lake fixtures in `benchmark_neutral_qp.rs`, `controls.rs`, `controls_compact_tests.rs`, and `controls_projected_tests.rs`).
4. **Cross-workspace fragmentation of pure single-book construction logic in L3 `alfars-lab`**:
   - Roughly **1,000 LOC** of pure, I/O-free single-book portfolio construction logic lives stranded in L3 `alfars-lab`:
     - `alfars-lab/src/research_opt.rs` and `alfars-lab/src/live_predict.rs` contain ~510 LOC of verbatim copy-paste for ADV box caps, disqualified-asset pinning, active/pinned partitioning, unavoidable box-clamp turnover feasibility floor, causal weight drift, off-rebalance hard exits, and rebalance hysteresis, alongside `resolve_group_risk_budgets` (~131 LOC, reserved in [ADR-012](ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md)), `transform_alpha` (~95 LOC, reserved in [ADR-011](ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md)), and a buggy duplicate `safe_clamp`.
     - `alfars-lab/src/t2_weights.rs` holds ~307 LOC of lightweight heuristic single-book weight construction (`SignalAllocation`, `signal_to_weights*`, `tie_break_hash`) with 3 active production callers (`t2_weights.rs`, `pipeline_runner.rs`, and `alfars-py/src/lab_backtest.rs`).
5. **Lint debt & completely broken `--lib` unit-test compilation**:
   - Although `#![forbid(unsafe_code)]` is already enforced, `alfars-book` is not yet locked into `tools/policy.toml [strict_lint_ratchet]` and carries **7 production `.expect()`**, **2 production `assert_eq!`/`unreachable!`**, **4 `clippy::unused_self`**, **5 bare `#[allow]`**, **6+ `unreachable_pub`**, and **3 `unused_crate_dependencies`**.
   - `cargo test -p alfars-book --lib` **fails to compile** (~25 compiler errors: 5 broken pre-split `include_str!` paths, stale `use crate::diag::DiagEngine`, missing `LegacyResearch*` trait imports, private `daily_styles::tests` imports, and unused variables in `tests.rs`), leaving all 49 offline unit tests omitted from `Makefile` and CI.
6. **Missing independent math oracle, no-op benchmark & Python surface drift**:
   - `py-alfars/tests/oracles/qp_optimizer_oracle.py` cited in [`engineering-workflow.md`](../architecture/engineering-workflow.md) does not yet exist; `crates/alfars/benches/opt_solve.rs` builds legacy declarations without ever running a solver.
   - The Python book/optimization surface carries the dead `OptPreparation` shim, 5 unvalidated neutral declaration constructors, 11 missing `__repr__` implementations, 3 `.pyi` inaccuracies, 4 bare `#[allow]` attributes in `opt_spec.rs`/`ns/opt.rs`, a duplicated 45-line `PyBookSpec::new` branch, and an unwired offline `py-alfars/tests/test_research_ergonomics.py`.

## Decision

Decompose L2 Depth-1 `alfars-book` into the workspace's **single authoritative, pure-compute, zero-L1-dependency, `#![forbid(unsafe_code)]` Single-Book Portfolio Construction & Optimization Plane** — spanning both lightweight heuristic weight construction (`heuristic`) and constrained linearly constrained convex QP / exact KKT / ERC risk-budgeting optimization (`prep`, `kkt`, `qp`, `controls`, `erc`). Organize the crate as a strictly acyclic Rust 2024 DAG (`error` ← `{numerics, book, heuristic, erc}`; `{error, numerics}` ← `{prep, kkt}`; `{error, numerics, kkt}` ← `qp` ← `controls`; plus two one-way policy-quarantined shells `legacy::{optimizer, neutral_qp}`), retire all three consumed legacy quarantine allowlists (shrinking `alfars_risk::legacy::book_compat` to `["alfars-diag"]` only and completing zero-L1 exit), vertically absorb four pure single-book capability groups from L3 `alfars-lab` (`Replace-Don't-Append`), shrink `Cargo.toml` to **7 prod / 0 dev deps**, lock `alfars-book` as the **8th** `[strict_lint_ratchet]` crate, revive offline `--lib` CI coverage, and deliver an independent offline pure-NumPy/stdlib reference oracle (`qp_optimizer_oracle.py`), real solver benchmarks, and a synchronized Python surface.

### 1. Unified Single-Book Portfolio Construction Plane, Strict 0-Caller Deletion & Two-Module `legacy/` Quarantine (D1)

- **Clean quantitative pipeline separation**:
  - `alfars-expr` (label-free factors & binning via `cs_qcut`) → `alfars-strat` (supervised alpha prediction & model-synthesis weights) → `alfars-risk` (ex-ante risk & style models) → **`alfars-book` (single-book asset weight construction: heuristic allocation + constrained convex optimization)** → `alfars-portfolio` (multi-book netting, capital conservation & rounding) → `alfars-executor` (T+1 fills, lot rules & market impact) → `alfars-diag` (read-only ex-post analytics).
- **Unified single-book scope (heuristic + optimization)**:
  - `alfars-book` (L2 Depth 1, sole workspace owner of `clarabel` and `amd`) turns cross-sectional scores/signals + ex-ante risk + single-book constraints into target asset weights $w^*$ across two complementary modes:
    - **Lightweight rule-based / heuristic allocation (`heuristic`)**: Top-K selection with `top_hold` hysteresis and rank-centered dollar-neutral construction — zero Clarabel and zero risk-model overhead for optimization-less `strat` and factor-layer backtests.
    - **Constrained convex optimization & risk budgeting (`prep`, `kkt`, `qp`, `controls`, `erc`)**: single-section alpha/constraint/pinning/drift/hysteresis prep, exact dual-bisection/active-set KKT projection, linearly constrained convex QP via Clarabel (`ZeroConeT` + `NonnegativeConeT` only — **zero SOCP cones**), generalized projected long-only controls, and Spinu Newton / Roncalli CCD risk budgeting.
- **Direct-delete all zero-external-production-caller dead code**:
  - Delete `pub fn _unused`, `SharedRiskModelId`, `SecurityFilter`, `SecurityFilterRule`, `BlackLittermanViews`, `signal_proportional_weights`, `volatility_inverse_weights` (eliminating its production `assert_eq!` panic), `Optimizer::{assemble_constraints, take_pending_relax_events, take_pending_relax_facts, build_relax_decision_fact, to_book}`, `Book::with_weights_artifact`, dead `FeasibilityError::{SolveDegenerate, ModelError}`, unused `RelaxEventId` re-export, 12 `OptResourcePlan` and 13 `OptSolveEvidence` zero-caller getters, 0-production-caller dense and compact control solvers (`solve_long_only_controls`, `solve_long_only_controls_with_pins`, `solve_compact_long_only_controls`, `LongOnlyControlInput`, `CompactLongOnlyControlInput` — migrating test-only `alfars-lab` callers to `solve_projected_long_only_controls` or local tests), all 5 broken cross-crate `#[cfg(test)] pub use` helpers (`projected_pattern_allocation`, `test_numerical_zero`, `test_finalize_controlled_weights`, `test_real_neutral_inputs`, `test_real_neutral_resource_plan`), `tests/decision_facts.rs`, and the dead Python `OptPreparation` shim.
- **Policy-quarantine two active-caller `legacy/` shells (`tools/policy.toml [architecture.legacy_quarantine]`)**:
  1. **`alfars_book::legacy::optimizer`** (`allowlist = ["alfars", "alfars-lab"]`):
     - Quarantines the legacy stateful `!Sync` `Optimizer` + `solver` PGD/CCD engine (sole external production caller: `alfars-lab/src/scheduler.rs::run_book`) together with the `DEBT-081` constraint DTOs absorbed from `alfars-risk` (`ConstraintDecl`, `ConstraintKind`, `GroupDecl`, `PortfolioBudget`, `OptimizerConstraints`, `ObjectiveFunction`, `SolverDecl`, `RelaxLadder`).
     - Delegates simplex/box projection cleanly to core `numerics` and risk-parity/attribution math to `erc`/`alfars-risk`; zero `core → legacy` back-edges; zero crate-root `pub use`; protected by `legacy_forbid_inherent_impls`.
  2. **`alfars_book::legacy::neutral_qp`** (`allowlist = ["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`):
     - Quarantines the CR-083 warehouse benchmark-neutral QP and L3 `OptRun` memory-preflight shell (`OptRunRequest`, `ChinaStyleExposureDimension`, `ChinaStyleExposureSet`, `NeutralObjectiveDeclaration`, `NeutralConstraintDeclaration`, `NeutralOptInput`, `OptResourcePlan`, `OptResourceUsage`, `OptProblemArtifact`, `OptSolveEvidence`, `OptSolveOutput`, `preflight_neutral_resource_plan`, `optimize_neutral`).
     - **Must delegate Clarabel CSC construction, settings translation, solving, and `ClarabelSolverDeclaration` to core `qp` (zero duplicate Clarabel solver wrapper)**; zero `core → legacy` back-edges; zero crate-root `pub use`; protected by `legacy_forbid_inherent_impls`.

### 2. Triple Legacy Domino Retirement & Complete Zero-L1 Exit (D2)

Retire all three legacy quarantine allowlists currently consumed by `alfars-book` in `tools/policy.toml`:

1. **Close `DEBT-081` & shrink `alfars_risk::legacy::book_compat` (4 → 1 crate)**:
   - Move `ConstraintDeclId` into core `book` (as a metadata handle field) and move `ConstraintDecl`, `ConstraintKind`, `GroupDecl`, and `PortfolioBudget` into `alfars_book::legacy::optimizer` (with a book-local factor exposure spec dropping the dummy `alfars_risk::legacy::book_compat::Exposure` dependency).
   - Update `alfars-lab/src/scheduler.rs` and remove the stale `"alfars"` entry.
   - Delete those 5 types from `crates/alfars-risk/src/legacy/book_compat.rs` (shrinking it from ~80 LOC to ~25 LOC, retaining strictly `Exposure` and `RiskAssessment` for future `alfars-diag` retirement) and shrink `tools/policy.toml`'s `alfars_risk::legacy::book_compat` allowlist to **`["alfars-diag"]` only**.
2. **Exit `alfars_expr::legacy::qcut` (5 → 4 crates) & drop `alfars-expr` dev-dep**:
   - Replace the 4 test-only lines at `controls.rs:1235,1239` and `controls_projected_tests.rs:114,118` with deterministic synthetic target vectors.
   - Remove `alfars-expr` from `crates/alfars-book/Cargo.toml` and remove `"alfars-book"` from `tools/policy.toml`'s `alfars_expr::legacy::qcut` allowlist.
3. **Complete Zero-L1 Exit from `alfars_data::legacy::research` (10 → 9 crates)**:
   - Replace all private local-lake `--lib` tests with deterministic, offline, in-memory synthetic L0 `data_views` test doubles (`BenchmarkWeightView`, `IndustryMembershipView`, `DailyReturnView`, `DailyStyleProjectionView`, `TerminationNoticeView`).
   - Drop `alfars-data[test-support]` from `[dev-dependencies]` and remove `"alfars-book"` from `tools/policy.toml`'s `alfars_data::legacy::research` allowlist (**0 L1 production or dev deps**, **0 consumed legacy allowlists**).
   - Fix all ~25 broken `--lib` compile errors and wire `cargo test -p alfars-book --lib` into `Makefile` and `.github/workflows/ci.yml`.

### 3. Vertical Cross-Workspace Absorption from L3 `alfars-lab` (4 Groups, Replace-Don't-Append) & Intra-Crate Unification (D3)

Absorb four pure-compute single-book capability groups vertically from L3 `alfars-lab` and unify internal duplicated math routines, deleting all original copies in the same stage:

| # | Source Capability Replaced | Target Module in `alfars-book` | Convergence Outcome |
|---|---|---|---|
| **1** | Group risk-budget resolution & key normalization (`resolve_group_risk_budgets`, `group_labels_row_from_ids`, `normalize_group_key` in `alfars-lab/src/research_opt.rs`, `~131 LOC`; reserved in [ADR-012](ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md)) | `erc` | Co-locates hierarchical/group risk-budget resolution directly with `solve_risk_budget` |
| **2** | Cross-sectional alpha preprocessing (`AlphaTransform`, `transform_alpha` in `alfars-lab/src/research_opt.rs`, `~95 LOC`; reserved in [ADR-011](ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md)) | `prep` | Eliminates optimization-specific alpha rescaling from L3 `alfars-lab` |
| **3** | Unified single-section constraint prep, pinning, turnover-feasibility floor, causal drift, hard exits & rebalance hysteresis (`DisqualifiedPolicy`, `pinned_disqualified_weight`, ADV box caps, active/pinned partitioning, `min_feasible_turnover`, `drift_weights_causal`, `apply_off_rebalance_hard_exits`, `should_rebalance_hysteresis` across `alfars-lab/src/{research_opt.rs, live_predict.rs}`, `~510 LOC` verbatim copy-paste + buggy duplicate `safe_clamp`) | `prep` | Single audited constraint-prep & weight-transition kernel shared by research backtesting and live prediction; deletes ~510 LOC of L3 duplication and the buggy duplicate `safe_clamp` |
| **4** | Lightweight heuristic single-book weight construction (`SignalAllocation`, `signal_to_weights*`, `tie_break_hash` in `alfars-lab/src/t2_weights.rs`, `~307 LOC`; 3 active prod callers in `t2_weights.rs`, `pipeline_runner.rs`, `alfars-py/src/lab_backtest.rs`) | `heuristic` | Gives `alfars-book` authoritative ownership of both heuristic and convex single-book weight construction with zero Clarabel/risk overhead |

- **Intra-crate unifications**:
  - Merge `research_qp::project_bounded_simplex` and `solver::project_box_hyperplane` into one canonical routine `numerics::project_box_simplex` (leaving `alfars-strat`'s 50-LOC `pub(crate)` helper decoupled rather than polluting L0).
  - Consolidate Clarabel CSC builders, settings translation, and solve wrappers into core `qp`, reused by `controls` and `legacy::neutral_qp`.
- **Explicitly Reserved for Future ADRs (Preventing Scope Creep)**:
  - Lifting `project_bounded_simplex` to an L0 math primitive across L2 siblings (unjustified for a single 50-LOC `alfars-strat` helper).
  - `alfars_risk::legacy::book_compat::{Exposure, RiskAssessment}` retirement/relocation → future `alfars-diag` ADR.
  - `alfars-portfolio::t4_target::project_long_only_weights` → future `alfars-portfolio` ADR.
  - L3 `ResearchOptSpec` expression strings and `OptSummary` / `OptDiagnostics` aggregation → remain in L3 `alfars-lab`.
- **Explicitly Rejected from `alfars-book`**:
  - Quantile-bucket diagnostic assignment (`build_quantile_assignment`, `build_quantile_weights`) → belongs to ex-post analytics in `alfars-diag`.
  - Expression-coupled `qcut2weight` / `tradable_qcut2weight` → would re-introduce an `alfars-expr::legacy::qcut` dependency into `alfars-book`.
  - Multi-sleeve book netting, capital rounding, and portfolio deadzone logic → owned strictly by Depth-2 `alfars-portfolio`.
  - `chrono::NaiveDate` anchor string parsing → belongs in L3 `alfars-lab` / L0a `alfars-core`.

### 4. Minimal 7-Prod / 0-Dev Dependency Profile & 8th 7/7 `[strict_lint_ratchet]` Crate (D4)

- **Minimal Cargo dependency profile**:
  - Converge `crates/alfars-book/Cargo.toml` to **7 production dependencies** (`alfars-core`, `alfars-contracts`, `alfars-risk`, `clarabel`, `amd`, `nalgebra`, `serde`) and **0 dev dependencies** — dropping `chrono`, `ndarray`, `sha2`, `serde_json`, `alfars-data[test-support]`, `alfars-expr`, `approx`, and `proptest`.
  - Converge all SHA-256 hashing and exact JSON byte counting onto L0a `alfars_core::codec::canonical_json::{Sha256Sink, canonical_json_to_vec, canonical_json_exact_len}` and `Sha256Hex`, eliminating direct `sha2`, `serde_json`, and the hand-rolled `std::io::Write` `JsonByteCounter`.
  - Keep `clarabel` and `amd` isolated exclusively in `alfars-book` via `tools/policy.toml [architecture.heavy_deps]`.
- **7/7 Strict Lint Ratchet (`8/21` workspace crates upon completion)**:
  - Eliminate all **7 production `.expect()`**, **2 production `assert_eq!`/`unreachable!`**, **4 `clippy::unused_self`**, **5 bare `#[allow]`**, **6+ `unreachable_pub`**, and **3 `unused_crate_dependencies`**.
  - Lock `"crates/alfars-book/src/lib.rs"` into `tools/policy.toml [strict_lint_ratchet]` (**7/7 required lints**, **8th** locked crate in the workspace) alongside existing `#![forbid(unsafe_code)]`.

### 5. Acyclic Rust 2024 Domain DAG & Market/Dimension-Agnostic `controls` + `book` (D5)

Break the 12-module root SCC and 2 internal SCCs into a strictly acyclic Rust 2024 module tree (`0` internal cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`):

- **`error`** (leaf, `0` internal deps): pruned `FeasibilityError` (`Declaration`, `InfeasibleSet`, `ResourceLimit`, `ConstraintConflict { name, version }`, `ConstraintViolation { name, amount, threshold }`) with clean `Display`.
- **`numerics`** (→ `error`): `BOX_BOUND_TOL`, `safe_clamp`, unified `project_box_simplex`, `clean_numerical_zero_weights`.
- **`book`** (→ `error`): metadata-only `Book`, `BookId`, `BookSource`, `SolveStatus`, `NumericalQualityMarkers`, `ConstraintViolation`, `ConstraintSource`, `ConstraintDeclId` (absorbed from `alfars-risk`), `RelaxStep`, `RelaxEvent`, explicit `MarketTz` on `Book::verified_metadata` (with clean legacy caller defaulting), and L0a canonical hashing.
- **`heuristic`** (→ `error`): `SignalAllocation`, `signal_to_weights*`, `tie_break_hash` (absorbed from `alfars-lab/src/t2_weights.rs`).
- **`erc`** (→ `error`): Spinu Newton + Roncalli CCD `solve_risk_budget`, `RiskBudgetSolution`, plus `resolve_group_risk_budgets`, `group_labels_row_from_ids`, and `normalize_group_key` (absorbed from `alfars-lab/src/research_opt.rs`).
- **`prep`** (→ `{error, numerics}`): `AlphaTransform`, `transform_alpha`, `DisqualifiedPolicy`, `pinned_disqualified_weight`, ADV box caps, active/pinned partitioning, `min_feasible_turnover`, `drift_weights_causal`, `apply_off_rebalance_hard_exits`, `should_rebalance_hysteresis` (absorbed from `alfars-lab/src/{research_opt.rs, live_predict.rs}`).
- **`kkt`** (→ `{error, numerics}`): `KktSolveParams`, `solve_kkt_section`, `solve_l1_capped_simplex`, and `pub(crate)` `enforce_min_pos_weight_active_set` & dust-free fallback.
- **`qp`** (→ `{error, numerics, kkt}`): `ClarabelSolverDeclaration`, shared Clarabel CSC/settings/solve helper (linearly constrained convex QP: `ZeroConeT` + `NonnegativeConeT` only), `ResearchQpProblem`, `ResearchQpMode`, `ResearchQpCovariance`, `ResearchQpSolution`, `solve_research_qp`.
- **`controls`** (→ `{error, numerics, qp}`): market- and dimension-agnostic `LongOnlyControls`, `ProjectedLongOnlyControlInput`, `LongOnlyControlOutput`, `solve_projected_long_only_controls`, and `amd` factorization fill bound — generalized to arbitrary $K = \text{styles.style\_names().len()} \ge 1$ style factors (deleting hardcoded `k != 7`) and `styles.declaration().market_tz` (deleting hardcoded `MarketTz::AsiaShanghai`).
- **`legacy::optimizer`** (→ `{error, numerics, book}`; allowlist `["alfars", "alfars-lab"]`): quarantined legacy stateful `Optimizer` + `solver` + absorbed `DEBT-081` constraint DTOs.
- **`legacy::neutral_qp`** (→ `{error, numerics, qp, book}`; allowlist `["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`): quarantined CR-083 warehouse benchmark-neutral QP & L3 `OptRun` preflight shell delegating Clarabel solving to core `qp`.

#### Target Topology (ADR-013 — Planned)

```mermaid
flowchart TB
    subgraph CORE["L2 Core · alfars-book (Acyclic Rust 2024 DAG · Zero L1 Deps · #![forbid(unsafe_code)] · 7/7 Strict Lint Ratchet)"]
        err["error (Pruned FeasibilityError · 0 Internal Deps)"]
        num["numerics (BOX_BOUND_TOL · safe_clamp · project_box_simplex · clean_numerical_zero_weights)"]
        bk["book (Metadata Book · BookId · ConstraintDeclId · RelaxEvent · Explicit MarketTz)"]
        heu["heuristic (SignalAllocation · signal_to_weights · tie_break_hash)"]
        erc["erc (Spinu Newton & Roncalli CCD · solve_risk_budget · resolve_group_risk_budgets)"]
        prep["prep (AlphaTransform · Pinning · ADV Caps · Turnover Floor · Causal Drift · Hard Exits · Hysteresis)"]
        kkt["kkt (KktSolveParams · solve_kkt_section · Active-Set Dust Enforcement)"]
        qp["qp (ClarabelSolverDeclaration · Shared Convex QP CSC Helper · solve_research_qp)"]
        ctrl["controls (Dynamic-K & MarketTz solve_projected_long_only_controls · amd Fill Bound)"]

        num --> err
        bk --> err
        heu --> err
        erc --> err
        prep --> num
        prep --> err
        kkt --> num
        kkt --> err
        qp --> kkt
        qp --> num
        qp --> err
        ctrl --> qp
        ctrl --> num
        ctrl --> err
    end

    subgraph LEGACY["alfars-book::legacy (Policy-Quarantined · Zero Core Back-Edges · Zero Root Re-Exports)"]
        leg_opt["legacy::optimizer (Allowlist: alfars/lab · Legacy Optimizer/solver + Absorbed DEBT-081 DTOs)"]
        leg_nqp["legacy::neutral_qp (Allowlist: alfars/diag/lab/py · CR-083 OptRun Preflight · Delegates QP to core::qp)"]
    end

    subgraph UP["Permitted Upstream Workspace Deps (Zero L1 alfars-data · Zero L1 alfars-persistence · Zero alfars-expr)"]
        l2_risk["L2 Depth-0 alfars-risk (CovarianceView · CovarianceRef · spectral · attribution · styles)"]
        l0b["L0b alfars-contracts (Signal · BenchmarkWeightView · IndustryMembershipView · DailyReturnView · DailyStyleProjectionView · TerminationNoticeView)"]
        l0a["L0a alfars-core (TradingDate · Timestamp · MarketTz · Sha256Sink · canonical_json_exact_len · Sha256Hex)"]
    end

    leg_opt --> bk
    leg_opt --> num
    leg_opt --> err
    leg_nqp --> qp
    leg_nqp --> bk
    leg_nqp --> num
    leg_nqp --> err

    CORE --> l2_risk
    CORE --> l0b
    CORE --> l0a
    LEGACY --> l2_risk
    LEGACY --> l0b
    LEGACY --> l0a
```

### 6. Independent Pure-NumPy Oracle, Python Surface Cleanup, Real Solver Benchmark & Living Docs (D6)

- **Independent pure-NumPy/stdlib reference oracle (`qp_optimizer_oracle.py`)**:
  - Author offline **`py-alfars/tests/oracles/qp_optimizer_oracle.py`** using pure NumPy and Python stdlib only (zero `scipy`, zero `cvxpy`, zero `clarabel`, zero `alfars` runtime imports), gated in `py-alfars/tests/test_human_oracles.py` and CI across four independent verification families:
    1. Analytical equality-constrained Markowitz KKT linear system;
    2. Independent pure-NumPy dual-bisection / breakpoint KKT solver;
    3. Independent pure-NumPy primal-dual / ADMM / PGD linearly constrained convex QP oracle plus exact KKT optimality certificate (primal feasibility, L1 subdifferential stationarity, and dual complementarity);
    4. Independent pure-NumPy Spinu log-barrier Newton ERC / risk-budgeting oracle.
- **Python surface cleanup (three-place sync across `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, `py-alfars/alfars/__init__.pyi`)**:
  - Delete the dead unconstructable `OptPreparation` shim.
  - Expose top-level stateless `alfars.solve_kkt(...)`.
  - Add construction-time validation to all 5 neutral declaration classes (`ChinaStyleExposureDimension`, `ChinaStyleExposureSet`, `NeutralObjectiveDeclaration`, `ClarabelSolverDeclaration`, `NeutralConstraintDeclaration`).
  - Add `__repr__` across book/opt PyO3 classes, fix the 3 `.pyi` inaccuracies (`OptNS.backtest` → `BacktestResult`, `benchmark_weights` removing false `Mapping`, `BookSpec.from_dict`), remove 4 bare `#[allow]` attributes in `opt_spec.rs`/`ns/opt.rs`, deduplicate the 45-line `PyBookSpec::new` branch in `ns/opt.rs`, and wire offline `py-alfars/tests/test_research_ergonomics.py` into `Makefile` and CI.
- **Real solver Criterion benchmark & living docs closeout**:
  - Upgrade `crates/alfars/benches/opt_solve.rs` to benchmark real core solvers (`solve_kkt_section`, `solve_research_qp`, `solve_risk_budget`) rather than declaration-only legacy setup.
  - Correct inaccurate "QP/SOCP" claims across living docs (linearly constrained convex QP: `ZeroConeT` + `NonnegativeConeT` only) and rewrite the `alfars-book` section of `docs/user-guide/optimization-and-risk.md` in Stage 3 closeout.

### 7. Non-Negotiable Structural Invariants

1. **Strict Acyclic Core DAG & Rust 2024 Layout**: `error` ← `{numerics, book, heuristic, erc}`; `{error, numerics}` ← `{prep, kkt}`; `{error, numerics, kkt}` ← `qp` ← `controls`; zero `core → legacy/` back-edges; `0` `mod.rs`, `0` `pub use *`, `0` `#[path]`.
2. **Complete Zero-L1 & Zero-Allowlist Exit (7 Prod / 0 Dev Deps)**: `alfars-book` depends strictly on `alfars-core`, `alfars-contracts`, `alfars-risk`, `clarabel`, `amd`, `nalgebra`, and `serde` (`0` dev deps, `0` `alfars-data`, `0` `alfars-persistence`, `0` `alfars-expr`, `0` direct `sha2`/`serde_json`/`ndarray`/`chrono`, `0` consumed legacy quarantine allowlists); `clarabel` and `amd` remain exclusively isolated in `alfars-book`.
3. **Unified Single-Book Construction & Linearly Constrained Convex QP Honesty**: `alfars-book` is the single authoritative owner of single-book asset weight construction (heuristic + convex QP/KKT/ERC) without pulling multi-sleeve netting (`alfars-portfolio`) or ex-post analytics (`alfars-diag`); Clarabel formulations use `ZeroConeT` + `NonnegativeConeT` only (zero duplicated solver builders across `qp`, `controls`, and `legacy::neutral_qp`).
4. **Triple Legacy Domino Exit & Policy-Guarded Two-Module Quarantine**: `DEBT-081` is closed (`alfars_risk::legacy::book_compat` shrunk to `["alfars-diag"]` only); `legacy::optimizer` (`["alfars", "alfars-lab"]`) and `legacy::neutral_qp` (`["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`) enforce zero crate-root re-exports, zero `core → legacy` back-edges, and `legacy_forbid_inherent_impls`, with `legacy::neutral_qp` delegating Clarabel solving to core `qp`.
5. **Market- & Dimension-Agnostic Core (`controls` & `book`)**: `solve_projected_long_only_controls` operates dynamically over arbitrary $K = \text{styles.style\_names().len()} \ge 1$ and `styles.declaration().market_tz` (zero hardcoded `k != 7` or `MarketTz::AsiaShanghai`); `Book::verified_metadata` accepts explicit `MarketTz`.
6. **Panic-Safe `#![forbid(unsafe_code)]`, 8th 7/7 Strict Lint Ratchet, Offline `--lib` CI & Pure-NumPy Oracle**: `alfars-book` retains `#![forbid(unsafe_code)]`, joins `tools/policy.toml [strict_lint_ratchet]` (**7/7**, 8th locked crate), carries zero production `.unwrap()`/`.expect()`/`assert_eq!`/`unreachable!`/bare `#[allow]`/`unused_self`, compiles and runs `cargo test -p alfars-book --lib` 100% offline in `Makefile` & CI, and passes independent pure-NumPy `qp_optimizer_oracle.py` and 3-place Python surface sync.

## Alternatives Rejected

- **Leaving lightweight heuristic allocation (`SignalAllocation`/`signal_to_weights*`) in L3 `alfars-lab` (`t2_weights.rs`)**: Splits single-book weight construction across L2 and L3, forcing `alfars-py/src/lab_backtest.rs` and `pipeline_runner.rs` to pull L3 orchestration helpers for pure deterministic cross-sectional weight rules. Hosting `heuristic` as a lean, Clarabel-free core module in `alfars-book` unifies all single-book weight construction at L2 Depth 1 with zero solver overhead.
- **Sinking `DEBT-081` constraint DTOs down into L0b `alfars-contracts` or leaving them permanently in `alfars_risk::legacy::book_compat`**: Sinking legacy optimizer declarations into L0b violates L0 minimalism ([ADR-007](ADR-007-l0-core-contracts-decomposition.md)); leaving them in `alfars-risk` prolongs `DEBT-081` indefinitely. Absorbing `ConstraintDeclId` into core `book` and the remaining 4 DTOs into `alfars_book::legacy::optimizer` shrinks `alfars_risk::legacy::book_compat` from 4 crates down to `["alfars-diag"]` only.
- **Keeping zero-production-caller dense/compact `solve_long_only_controls*` variants or retaining a separate Clarabel CSC builder in `legacy::neutral_qp`**: Violates strict 0-caller deletion and Replace-Don't-Append discipline, preserving four parallel Clarabel integrations that diverge in solver settings and numerical cleanup.
- **Lifting `project_bounded_simplex` into L0 `alfars-core` / `alfars-finmath` to share with `alfars-strat`**: Pollutes L0 scalar/primitive crates solely to deduplicate one 50-LOC `pub(crate)` helper in `alfars-strat`; unifying `research_qp::project_bounded_simplex` and `solver::project_box_hyperplane` inside `alfars-book::numerics` removes intra-crate duplication without cross-layer bloat.
- **Requiring `scipy`, `cvxpy`, or `clarabel-python` for `qp_optimizer_oracle.py`**: Introduces heavy optional runtime dependencies that break minimal offline CI environments and risk circularly validating Clarabel against Clarabel; pure-NumPy/stdlib analytical KKT, dual-bisection, primal-dual/ADMM/PGD + KKT optimality certificates, and Spinu Newton oracles run hermetically offline with zero external solver dependencies.
- **Retaining inaccurate "QP/SOCP" terminology in crate docs and workspace tables**: Misrepresents the actual cone formulation (`ZeroConeT` + `NonnegativeConeT` only; zero `SecondOrderConeT` cones). Documenting linearly constrained convex QP accurately prevents false assumptions about second-order cone risk constraints.
- **Absorbing `build_quantile_assignment` (`alfars-diag`), `qcut2weight` (`alfars-expr::legacy::qcut`), or multi-sleeve netting (`alfars-portfolio`) into `alfars-book`**: Breaches single-owner L2 boundaries and would re-entangle `alfars-book` with `alfars-expr` or multi-book capital allocation.

## Staged Vertical Implementation Plan

Implementation will proceed vertically across four stages (1a, 1b, 2, 3) after Phase 0B specifications (`docs/developer/specifications/l2/alfars-book/`) and algorithm design notes (`docs/developer/algorithms/l2/alfars-book/`) are ratified, keeping `make check` and `make test` green at every stage:

| Stage | Scope | Entry Criteria | Exit Criteria |
|---|---|---|---|
| **Stage 1a: Dead-Code Deletion, `DEBT-081` Retirement, Two-Module `legacy/` Quarantine, L0a Codec Convergence & Acyclic Core DAG** | Direct-delete all 0-external-prod-caller dead code (`_unused`, `SharedRiskModelId`, `SecurityFilter*`, `BlackLittermanViews`, `signal_proportional_weights`, `volatility_inverse_weights`, dead `Optimizer` methods, `Book::with_weights_artifact`, dead `FeasibilityError` variants, unused `RelaxEventId` re-export, 12 `OptResourcePlan` & 13 `OptSolveEvidence` 0-caller getters, 0-prod-caller dense/compact `solve_long_only_controls*` & `solve_compact_long_only_controls` migrating test-only `alfars-lab` callers, 5 broken `#[cfg(test)] pub use` helpers, `tests/decision_facts.rs`); close `DEBT-081` by moving `ConstraintDeclId` to core `book` and `ConstraintDecl`/`ConstraintKind`/`GroupDecl`/`PortfolioBudget` to `alfars_book::legacy::optimizer` (updating `alfars-lab/src/scheduler.rs`, deleting them from `alfars-risk/src/legacy/book_compat.rs`, shrinking its allowlist 4 → 1 crate `["alfars-diag"]`); quarantine `legacy::optimizer` (`["alfars", "alfars-lab"]`) and `legacy::neutral_qp` (`["alfars", "alfars-diag", "alfars-lab", "alfars-py"]`, delegating Clarabel CSC/solving & `ClarabelSolverDeclaration` to core `qp`) with `legacy_forbid_inherent_impls`; converge all SHA-256 & exact JSON byte counting onto L0a `Sha256Sink`/`canonical_json_to_vec`/`canonical_json_exact_len`/`Sha256Hex` (dropping `chrono`, `ndarray`, `sha2`, `serde_json` and `JsonByteCounter`); restructure into the acyclic Rust 2024 layout (`0` cycles, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`). | ADR-013 Phase 0A architecture, Phase 0B specs, and algorithm design notes ratified; baseline `make check` and `make test` green. | Zero 0-caller dead code; `DEBT-081` closed (`alfars_risk::legacy::book_compat` allowlist = `["alfars-diag"]`); `0` internal cycles / `0` `mod.rs` / `0` `#[path]` / `0` `pub use *`; `legacy::{optimizer, neutral_qp}` verified by `check_policy.py` with zero duplicate Clarabel wrapper; `chrono`/`ndarray`/`sha2`/`serde_json` removed; `make check` + `make test` green. |
| **Stage 1b: Market/Dimension-Agnostic `controls` + `book`, Complete Zero-L1 & `qcut` Exit, Offline `--lib` Revival & 8th 7/7 Strict Lint Ratchet** | Generalize `controls::solve_projected_long_only_controls` to arbitrary $K = \text{styles.style\_names().len()} \ge 1$ and `styles.declaration().market_tz` (removing hardcoded `k != 7` and `MarketTz::AsiaShanghai`) and add explicit `MarketTz` to `Book::verified_metadata`; replace the 4 `alfars_expr::legacy::qcut` test lines with synthetic target vectors and remove `alfars-expr` dev-dep + allowlist entry; replace all private local-lake `--lib` tests with deterministic offline synthetic L0 `data_views` doubles (`BenchmarkWeightView`, `IndustryMembershipView`, `DailyReturnView`, `DailyStyleProjectionView`, `TerminationNoticeView`), remove `alfars-data[test-support]`, `approx`, and `proptest` → **7 prod / 0 dev deps**, and remove `"alfars-book"` from `alfars_data::legacy::research`; fix all ~25 broken `--lib` compile errors and wire `cargo test -p alfars-book --lib` into `Makefile` & CI; eliminate all `7` prod `.expect()`, `2` prod `assert_eq!`/`unreachable!`, `4` `unused_self`, `5` bare `#[allow]`, `6+` `unreachable_pub`, and `3` unused deps; lock `crates/alfars-book/src/lib.rs` into `[strict_lint_ratchet]` (**7/7**, 8th locked crate). | Stage 1a merged and green. | `alfars-book` has **7 prod / 0 dev deps**, **0 L1 deps**, **0 consumed legacy allowlists**, **8th `[strict_lint_ratchet]` crate (7/7)**; dynamic-$K$ & `MarketTz` `controls` tests green; `cargo test -p alfars-book --lib` compiles and passes 100% offline in `Makefile` & CI; `make check` + `make test` green. |
| **Stage 2: Vertical Cross-Workspace Absorption from L3 `alfars-lab` (4 Groups, Replace-Don't-Append) & Intra-Crate Unification** | Vertically absorb all 4 pure single-book capability groups from L3 `alfars-lab` and delete originals in the same stage: (1) `resolve_group_risk_budgets`, `group_labels_row_from_ids`, `normalize_group_key` (`research_opt.rs`) → `erc`; (2) `AlphaTransform`, `transform_alpha` (`research_opt.rs`) → `prep`; (3) unified single-section constraint prep, pinning, ADV box caps, active/pinned partitioning, `min_feasible_turnover`, `drift_weights_causal`, `apply_off_rebalance_hard_exits`, `should_rebalance_hysteresis` (`research_opt.rs` & `live_predict.rs`, deleting ~510 LOC verbatim copy-paste and buggy duplicate `safe_clamp`) → `prep`; (4) `SignalAllocation`, `signal_to_weights*`, `tie_break_hash` (`t2_weights.rs`) → `heuristic` (updating `t2_weights.rs`, `pipeline_runner.rs`, `alfars-py/src/lab_backtest.rs`); unify `project_bounded_simplex` & `project_box_hyperplane` into canonical `numerics::project_box_simplex`. | Stage 1b merged and green. | Zero duplicate single-book prep/pinning/drift/hysteresis, risk-budget resolution, alpha transform, or heuristic allocation left in `alfars-lab`; single canonical `numerics::project_box_simplex`; full equivalence & truncation-invariance tests green; `make check` + `make test` green. |
| **Stage 3: Pure-NumPy `qp_optimizer_oracle.py`, Python Surface Cleanup, Real Solver Benchmark, CI Wiring & Closeout** | Author offline pure-NumPy/stdlib `py-alfars/tests/oracles/qp_optimizer_oracle.py` (zero `scipy`/`cvxpy`/`clarabel`/`alfars` deps: analytical Markowitz KKT, dual-bisection/breakpoint KKT, primal-dual/ADMM/PGD QP + exact KKT certificate, Spinu log-barrier Newton ERC) wired into `test_human_oracles.py` & CI; clean up Python 3-place surface (`lib.rs`, `__init__.py`, `__init__.pyi`: delete dead `OptPreparation`, expose stateless `alfars.solve_kkt`, add validation to all 5 neutral declaration constructors, add `__repr__` across book/opt PyO3 classes, fix 3 `.pyi` inaccuracies, remove 4 bare `#[allow]` in `opt_spec.rs`/`ns/opt.rs`, deduplicate 45-line `PyBookSpec::new` branch, wire offline `test_research_ergonomics.py` into `Makefile` & CI); upgrade `crates/alfars/benches/opt_solve.rs` to benchmark real core solvers (`solve_kkt_section`, `solve_research_qp`, `solve_risk_budget`); rewrite `docs/user-guide/optimization-and-risk.md` `alfars-book` section and close out living docs & ADR-013 status to Implemented. | Stage 2 merged and green. | `qp_optimizer_oracle.py`, `alfars-book --lib`, offline `test_research_ergonomics.py`, real `opt_solve` benchmark compilation, and 3-place Python surface sync all green in `Makefile` & CI; `make check` + `make test` + `make demo` green; docs closed out. |

## Consequences

- **Expected Benefits**:
  - Establishes a single authoritative L2 Depth-1 plane for all single-book weight construction (both zero-solver heuristics and constrained convex QP/KKT/ERC) while removing ~1,000 LOC of duplicated or misplaced pure construction code from L3 `alfars-lab`.
  - Retires all three legacy quarantine dependencies (`DEBT-081` closed with `alfars_risk::legacy::book_compat` shrunk 4 → 1 crate `["alfars-diag"]`; `alfars_expr::legacy::qcut` 5 → 4 crates; `alfars_data::legacy::research` 10 → 9 crates), completes zero-L1 exit, and trims `Cargo.toml` from **11 prod / 4 dev** to **7 prod / 0 dev deps**.
  - Breaks the 12-module SCC and consolidates four Clarabel wrappers + six parallel engines into a clean acyclic Rust 2024 DAG, fixes hardcoded 7-factor/CST assumptions in `controls`, restores 49+ offline `--lib` unit tests into CI, locks `alfars-book` as the **8th** 7/7 strict-lint crate, and closes the M3 independent oracle gap with offline pure-NumPy `qp_optimizer_oracle.py`.
- **Trade-offs & Risks**:
  - **Cross-crate import churn across `alfars-risk`, `alfars-lab`, `alfars-diag`, `alfars`, and `alfars-py`**: Closing `DEBT-081`, quarantining `legacy::{optimizer, neutral_qp}`, removing zero-caller dense/compact control solvers, and vertically absorbing 4 capability groups from `alfars-lab` touches multiple L2–L4 callers; mitigated by staged vertical migration, caller-first Phase 0B specs, and `check_policy.py` enforcement.
  - **Temporary two-module quarantine**: Retaining `legacy::optimizer` (for `alfars-lab/src/scheduler.rs::run_book`) and `legacy::neutral_qp` (for CR-083 warehouse preflight/run flows) defers their ultimate retirement to future L3 `alfars-lab` / `alfars-diag` refactoring, while preventing duplicate Clarabel solver code via mandatory delegation to core `qp`.
  - **Oracle convergence tolerances**: Pure-NumPy primal-dual / ADMM / PGD QP and Spinu Newton ERC oracles require well-conditioned test suites and explicit KKT optimality certificates (`primal_res`, `stationarity_res`, `comp_slackness`) to achieve deterministic, flake-free tolerances against Clarabel interior-point solves.

### Current Baseline vs. Target Architectural Metrics (Phase 0A Approved — Implementation Pending)

| Metric | Current Baseline (Verified, `63f1e40`) | Target Architecture (ADR-013 — Planned) |
|---|---|---|
| `crates/alfars-book` Footprint & Layout | `19` `src/` files (`12,240 LOC` = `7,809` prod + `4,431` unit-test) + `3` `tests/` (`1,301 LOC`) = **`13,541 LOC`**; **`4` `#[path]` attachments**; `6` parallel optimizer engines; large dead 0-caller surface + `tests/decision_facts.rs` | Acyclic Rust 2024 layout (**`0` `mod.rs`**, **`0` `pub use *`**, **`0` `#[path]`**); all 0-caller dead code, 0-prod-caller dense/compact control solvers, 5 broken `#[cfg(test)] pub use` helpers & `tests/decision_facts.rs` deleted; ~1,000 LOC across 4 pure construction groups absorbed from `alfars-lab` (~510 LOC copy-paste eliminated) |
| Internal Module Graph | **12 of 16 prod modules** in 1 cyclic SCC (incl. `lib.rs`); 2 cyclic SCCs excl. `lib.rs` (`{benchmark_neutral_qp, book, constraints, error}` + `{controls, controls_compact, controls_projected}`) | **0 internal cycles** (strict 9-domain core DAG: `error` ← `{numerics, book, heuristic, erc}`, `{error, numerics}` ← `{prep, kkt}`, `{error, numerics, kkt}` ← `qp` ← `controls`, plus one-way `legacy::{optimizer, neutral_qp}`) |
| Production & Dev Dependencies | **`11` prod deps** (`alfars-core`, `alfars-contracts`, `alfars-risk`, `clarabel`, `amd`, `nalgebra`, `ndarray`, `serde`, `serde_json`, `sha2`, unused `chrono`) + **`4` dev deps** (`alfars-data[test-support]`, `alfars-expr`, unused `approx`, unused `proptest`) | **`7` prod deps** (`alfars-core`, `alfars-contracts`, `alfars-risk`, `clarabel`, `amd`, `nalgebra`, `serde`) + **`0` dev deps**; **Zero L1 prod/dev deps**, **0 `alfars-expr`**, **0 direct `sha2`/`serde_json`/`ndarray`/`chrono`**; `clarabel`/`amd` exclusively isolated |
| Legacy Quarantine & Triple Domino Exit | Consumes **3 legacy allowlists** (`alfars_risk::legacy::book_compat` [4 crates], `alfars_expr::legacy::qcut` [5 crates], `alfars_data::legacy::research` [10 crates]); 4 separate Clarabel CSC wrappers; hardcoded `k != 7` & `AsiaShanghai` in `controls` | **0 consumed legacy allowlists** (`DEBT-081` closed → `alfars_risk::legacy::book_compat` = `["alfars-diag"]` only; `qcut` 5 → 4; `research` 10 → 9); two policy-guarded `legacy/{optimizer, neutral_qp}` shells (`0` root re-exports, `0` core back-edges, `legacy_forbid_inherent_impls`, `neutral_qp` delegates QP to core `qp`); dynamic-$K$ & `MarketTz` `controls` + explicit `MarketTz` on `Book::verified_metadata`; strictly linearly constrained convex QP (`ZeroConeT` + `NonnegativeConeT` only) |
| Safety Ratchet, Offline CI, Oracles & Python Surface | `#![forbid(unsafe_code)]`, not in `[strict_lint_ratchet]`; `7` prod `.expect()`, `2` prod `assert_eq!`/`unreachable!`, `4` `unused_self`, `5` bare `#[allow]`, `6+` `unreachable_pub`, `3` unused deps; **`cargo test -p alfars-book --lib` fails to compile (~25 errors)**; `qp_optimizer_oracle.py` missing; `opt_solve.rs` runs no solver; Python `OptPreparation` dead shim, 5 unvalidated ctors, 11 missing `__repr__`, 3 `.pyi` bugs, unwired `test_research_ergonomics.py` | `#![forbid(unsafe_code)]` + **`[strict_lint_ratchet]` (7/7 lints, `8/21` locked crates)**; **0** prod `.unwrap()`/`.expect()`/`assert_eq!`/`unreachable!`/bare `#[allow]`/`unused_self`; offline synthetic L0 `data_views` `--lib` suite green in `Makefile` & CI; offline pure-NumPy **`qp_optimizer_oracle.py`** in `test_human_oracles.py`; real `opt_solve.rs` Criterion solver benchmark; 3-place synced Python surface (`alfars.solve_kkt`, dead `OptPreparation` deleted, 5 validated ctors, `__repr__`, 3 `.pyi` fixes, offline `test_research_ergonomics.py` wired) |
