# `alfars-book::{kkt, qp, erc, controls}` & Stage 3 Surface Specification

> Layer: **L2 Pure-Compute Book Construction & Optimization Plane (`alfars-book` Core Solvers + L4 Python Surface, Benchmarks & Offline Oracle)** · Architecture: [alfars-book.md](../../../architecture/modules/l2/alfars-book.md) · Governing ADR: [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md)

This specification defines the public and crate-internal contracts for the four core optimization engines (`kkt`, `qp`, `erc`, `controls`), the shared Clarabel linearly constrained convex QP (`ZeroConeT` + `NonnegativeConeT` only — **zero SOCP cones**) execution layer, the dynamic-$K$ and `MarketTz` generalization of projected long-only controls, and the ADR-013 Stage 3 Python surface, Criterion benchmark, and offline pure-NumPy oracle contracts.

## Compliance Baseline

- **Strict Acyclic Solver DAG**: `erc` → `error`; `kkt` → `{error, numerics}`; `qp` → `{error, numerics, kkt}`; `controls` → `{error, numerics, qp}`. Zero `core → legacy` back-edges; `erc ⊥ kkt ⊥ qp ⊥ controls` (`erc` never pulls Clarabel; `kkt` never pulls Clarabel).
- **Sole Workspace Owner of `clarabel` & `amd` (Linearly Constrained Convex QP Honesty)**: Every Clarabel formulation across `qp`, `controls`, and delegated [`legacy::neutral_qp`](legacy.md#3-quarantined-module-2-alfars_booklegacyneutral_qp) uses strictly `ZeroConeT` and `NonnegativeConeT` (**0 `SecondOrderConeT` cones**). All Clarabel settings construction and `DefaultSolver` invocations route through one shared `pub(crate)` helper in `qp` (zero duplicate Clarabel solver wrappers).
- **Complete Zero-L1 & Zero-Allowlist Exit**: Zero `alfars-data`, zero `alfars-persistence`, zero `alfars-expr`, zero `alfars_expr::legacy::qcut` (4 test lines replaced with deterministic synthetic targets), and zero `alfars_data::legacy::research` (offline synthetic L0 `data_views` doubles restore `cargo test -p alfars-book --lib` in `Makefile` and CI).
- **Safety & 7/7 Strict Lint Ratchet**: `#![forbid(unsafe_code)]`, 8th locked `[strict_lint_ratchet]` crate, zero production `.expect()` (eliminating all 5 `.expect()` in `controls_projected.rs`), zero `unreachable!()` (eliminating `controls.rs:483`), zero bare `#[allow(clippy::too_many_arguments)]` (eliminating all 3 in `kkt.rs` via parameter structs), Rust 2024 layout (`0` `mod.rs`, `0` `pub use *`, `0` `#[path]`).

---

## 1. `kkt` — Exact Dual-Bisection / Active-Set KKT Optimizer

`kkt` (`crates/alfars-book/src/kkt.rs`) solves the strictly convex L1-turnover-penalized box-constrained simplex QP without Clarabel:

$$\min_{lb \le h \le ub,\; \mathbf{1}^\top h = \text{target\_sum}} \frac{\gamma}{2}\|h\|_2^2 - \alpha^\top h + \lambda_{\text{tc}}\|h - h_{\text{prev}}\|_1$$

with optional per-group concentration caps (projected dual subgradient ascent + smooth multi-day glidepath when initial holdings exceed the group cap by more than `max_turnover_1way`), optional hard 1-way turnover cap (`0.5 * ||h - h_prev||_1 <= cap` via exact 1D bisection on `lam_tc`), and optional iterative active-set minimum-position dust elimination (`min_pos_weight`).

### 1.1 Public Surface

```rust
/// Parameters for single-section exact KKT optimization (`solve_kkt_section`).
#[derive(Debug, Clone, PartialEq)]
pub struct KktSolveParams {
    /// L2 concentration aversion (`gamma / 2 * ||h||_2^2`, strictly finite `> 0.0`).
    pub gamma: f64,
    /// L1 turnover penalty (`lam_tc * ||h - h_prev||_1`, finite `>= 0.0`).
    pub lam_tc: f64,
    /// Optional per-group weight cap (`sum_{i in g} h_i <= cap`, finite `> 0.0`).
    pub max_group_weight: Option<f64>,
    /// Optional hard 1-way turnover cap (`0.5 * ||h - h_prev||_1 <= cap`, finite `>= 0.0`).
    pub max_turnover_1way: Option<f64>,
    /// Minimum non-zero position weight for dust elimination (`0.0` disables; finite `>= 0.0`).
    pub min_pos_weight: f64,
    /// Target portfolio weight sum (`sum(h) == target_sum`, finite).
    pub target_sum: f64,
}

impl Default for KktSolveParams { /* gamma: 10.0, lam_tc: 0.45, target_sum: 1.0, rest None/0.0 */ }

/// Exact single-section KKT optimizer supporting group caps, hard 1-way turnover cap,
/// and iterative active-set dust elimination.
pub fn solve_kkt_section(
    alpha: &[f64],
    h_prev: &[f64],
    lb: &[f64],
    ub: &[f64],
    group_ids: Option<&[i64]>,
    params: &KktSolveParams,
) -> Result<Vec<f64>, FeasibilityError>;

/// Exact global optimum of the box-constrained L1-turnover capped-simplex subproblem
/// (no group caps, no turnover bisection, no dust cleanup).
pub fn solve_l1_capped_simplex(
    alpha: &[f64],
    h_prev: &[f64],
    lb: &[f64],
    ub: &[f64],
    gamma: f64,
    lam_tc: f64,
    target_sum: f64,
) -> Result<Vec<f64>, FeasibilityError>;
```

### 1.2 Crate-Internal Clean Parameter Structs (`pub(crate)`)

To eliminate all 3 bare `#[allow(clippy::too_many_arguments)]` attributes (`kkt.rs:56,691,892`) and remove the `#[doc(hidden)] pub fn` leak on `discrete_dust_free_fallback` (`kkt.rs:891-893`), internal helpers accept structured views:

```rust
/// Pre-validated inputs for zero-allocation safeguarded exact-Newton / bisection simplex solve.
pub(crate) struct SimplexProblem<'a> {
    pub alpha: &'a [f64],
    pub h_prev: &'a [f64],
    pub lb: &'a [f64],
    pub ub_safe: &'a [f64],
    pub sum_lb: f64,
    pub sum_ub: f64,
    pub gamma: f64,
    pub lam_tc: f64,
    pub target_sum: f64,
}

/// Zero-allocation safeguarded exact-Newton / bisection inner solver; returns optimal multiplier `nu`.
pub(crate) fn solve_l1_capped_simplex_into(
    prob: &SimplexProblem<'_>,
    nu_hint: Option<f64>,
    out: &mut [f64],
) -> f64;

/// Shared context for iterative active-set minimum-position dust elimination and discrete fallback.
pub(crate) struct DustEnforcementContext<'a> {
    pub alpha: &'a [f64],
    pub h_prev: &'a [f64],
    pub orig_lb: &'a [f64],
    pub orig_ub: &'a [f64],
    pub group_ctx: Option<(&'a [usize], &'a [f64])>,
    pub gamma: f64,
    pub lam_tc: f64,
    pub min_pos_weight: f64,
    pub target_sum: f64,
    pub max_turnover_1way: Option<f64>,
}

/// Iterative active-set fixed-point dust elimination (up to 16 rounds) with discrete worst-alpha
/// turnover-budgeted fallback (shared by `kkt::solve_kkt_section` and `qp::solve_research_qp`).
pub(crate) fn enforce_min_pos_weight_active_set<F>(
    initial_h: Vec<f64>,
    ctx: &DustEnforcementContext<'_>,
    solve_bounds: &mut F,
) -> Vec<f64>
where
    F: FnMut(&[f64], &[f64]) -> Result<Vec<f64>, FeasibilityError>;

/// Deterministic discrete worst-alpha turnover-budgeted fallback guaranteeing zero dust
/// (`w[i] == 0 || w[i] >= min_pos_weight` for non-locked assets) and `turnover_1way <= max_to + 1e-6`.
/// Demoted from `#[doc(hidden)] pub fn` to `pub(crate)` (unit tests move into `kkt.rs`'s offline `--lib` suite).
pub(crate) fn discrete_dust_free_fallback(ctx: &DustEnforcementContext<'_>) -> Vec<f64>;
```

### 1.3 Invariants, Edge Conditions & Concrete Callers (`kkt`)

- **Validation (`FeasibilityError::Declaration`)**: Rejects mismatched vector lengths, mismatched `group_ids.len()`, non-finite or non-positive `gamma`, non-finite or negative `lam_tc` / `min_pos_weight` / `max_turnover_1way`, non-finite or non-positive `max_group_weight`, non-finite `target_sum`, any non-finite element in `alpha`/`h_prev`/`lb`/`ub`, or any genuine box inversion `lb[i] > ub[i] + BOX_BOUND_TOL`. Tiny floating-point inversions `0 < lb[i] - ub[i] <= BOX_BOUND_TOL` clamp `ub_safe[i] = ub[i].max(lb[i])`.
- **All-Cash Vol-Overlay Short-Circuit (AF-042)**: When `|target_sum| <= 1e-12`, all `|lb[i]| <= 1e-12`, and all `ub_safe[i] >= -1e-12`, returns `Ok(vec![0.0; n])` immediately without interfering with market-neutral solves (`lb[i] < 0` with `target_sum == 0.0`).
- **Concrete Production Callers**:
  - `KktSolveParams` & `solve_kkt_section`: `crates/alfars-lab/src/research_opt.rs:20,2398-2411`, `crates/alfars-lab/src/live_predict.rs:11,696-709`, `crates/alfars-py/src/ns/opt.rs:180-193`, Stage 3 top-level `alfars.solve_kkt` (`crates/alfars-py/src/opt.rs`), `crates/alfars/benches/opt_solve.rs`.
  - `solve_l1_capped_simplex`: existing crate-root primitive verified in `crates/alfars-book/tests/kkt_qp_dust_tests.rs:361` and `crates/alfars-book/src/research_qp.rs:1088`.
  - `enforce_min_pos_weight_active_set` (`pub(crate)`): `crates/alfars-book/src/kkt.rs`, `crates/alfars-book/src/qp.rs` (`research_qp.rs:29,946`).

---

## 2. `qp` — Shared Linearly Constrained Convex QP Layer & Research QP Solver

`qp` (`crates/alfars-book/src/qp.rs`) is the **single authoritative Clarabel integration point** in the workspace, owning `ClarabelSolverDeclaration`, the shared `pub(crate)` Clarabel CSC/settings/cone/solve runner (reused by `controls` and `legacy::neutral_qp`), and the decoupled `solve_research_qp` solver.

### 2.1 `ClarabelSolverDeclaration`

```rust
/// Validated Clarabel interior-point linearly constrained convex QP solver settings
/// (moved from `benchmark_neutral_qp.rs:98-101` into core `qp`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClarabelSolverDeclaration {
    pub tolerance: f64,
    pub max_iterations: usize,
}

impl ClarabelSolverDeclaration {
    /// Reject non-finite `tolerance`, `tolerance <= 0.0`, `tolerance > 1e-4`,
    /// `max_iterations == 0`, or `max_iterations > 1_000_000`.
    pub fn validate(&self) -> Result<(), FeasibilityError>;
}
```

- **Concrete Production Callers**:
  - `controls::LongOnlyControls.solver` (`crates/alfars-lab/src/controlled_opt.rs:3,51`, `crates/alfars-lab/src/controlled_opt_full_period.rs:565`)
  - `legacy::neutral_qp::OptRunRequest.solver` (`crates/alfars-lab/src/opt_run.rs:1471`, `crates/alfars-lab/src/real_opt_fixture_tests.rs:384`)
  - `crates/alfars-py/src/opt.rs:363,371` (`PyClarabelSolverDeclaration::new` calls `validate()` in Stage 3)

### 2.2 Shared `pub(crate)` Clarabel Linearly Constrained Convex QP Runner

Zero other modules in `alfars-book` (including `controls` and `legacy::neutral_qp`) may call `clarabel::solver::DefaultSettingsBuilder` or `clarabel::solver::DefaultSolver::new` directly:

```rust
/// Optional pre-solve symbolic KKT/factorization fill-bound assertion (used by `controls`
/// after `amd::order` preflight to verify Clarabel's QDLDL pattern before interior-point iterations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SparseFactorCheck {
    pub expected_kkt_entries: usize,
    pub max_factor_entries: usize,
}

/// Unified settings builder parameters for single-threaded deterministic QDLDL Clarabel solves.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LinearQpSettings {
    pub max_iterations: u32,
    pub tol_feas: f64,
    pub tol_gap_abs: f64,
    pub tol_gap_rel: f64,
    pub presolve_enable: bool,
    pub input_sparse_dropzeros: bool,
    pub static_regularization_constant: Option<f64>,
}

impl LinearQpSettings {
    /// Standard deterministic single-threaded QDLDL profile (`research_qp` and `legacy::neutral_qp`).
    pub(crate) fn standard(tolerance: f64, max_iterations: usize) -> Self;

    /// Build a validated `clarabel::solver::DefaultSettings<f64>` (`verbose = false`,
    /// `max_threads = 1`, `direct_solve_method = "qdldl"`).
    pub(crate) fn build(self) -> Result<clarabel::solver::DefaultSettings<f64>, FeasibilityError>;
}

/// Assemble a column-sorted Clarabel CSC matrix from column-wise `(row, val)` entries,
/// dropping exact `0.0` entries (used by `solve_research_qp`).
pub(crate) fn build_csc(
    nrows: usize,
    ncols: usize,
    cols: Vec<Vec<(usize, f64)>>,
) -> clarabel::algebra::CscMatrix<f64>;

/// Construct linear cone list strictly from `ZeroConeT` (equalities) and `NonnegativeConeT`
/// (inequalities). Never emits `SecondOrderConeT`.
pub(crate) fn build_linear_cones(
    eq_rows: usize,
    ineq_rows: usize,
) -> Vec<clarabel::solver::SupportedConeT<f64>>;

/// Raw Clarabel interior-point outcome returned by `solve_linear_qp`.
pub(crate) struct LinearQpSolveOutput {
    pub x: Vec<f64>,
    pub status: clarabel::solver::SolverStatus,
    pub iterations: usize,
    pub r_prim: f64,
    pub r_dual: f64,
    pub obj_val: f64,
    pub obj_val_dual: f64,
}

/// Construct `DefaultSolver`, enforce optional `SparseFactorCheck` against `solver.info.linsolver`,
/// run `solver.solve()`, and return the raw primal solution and diagnostics.
pub(crate) fn solve_linear_qp(
    p: &clarabel::algebra::CscMatrix<f64>,
    q: &[f64],
    a: &clarabel::algebra::CscMatrix<f64>,
    b: &[f64],
    cones: &[clarabel::solver::SupportedConeT<f64>],
    settings: clarabel::solver::DefaultSettings<f64>,
    factor_check: Option<SparseFactorCheck>,
) -> Result<LinearQpSolveOutput, FeasibilityError>;
```

- **Reuse Guarantees**:
  - `qp::solve_research_qp` uses `build_csc`, `build_linear_cones`, `LinearQpSettings::standard`, and `solve_linear_qp(..., None)`.
  - `controls::solve_projected_long_only_controls` uses `build_linear_cones`, `LinearQpSettings` (`presolve_enable = false`, `input_sparse_dropzeros = false`, `static_regularization_constant = Some(1e-10)`), and `solve_linear_qp(..., Some(SparseFactorCheck { ... }))`.
  - `legacy::neutral_qp::{preflight_neutral_resource_plan, optimize_neutral}` uses `ClarabelSolverDeclaration`, `build_linear_cones`, `LinearQpSettings::standard`, and `solve_linear_qp(..., None)` — zero duplicate Clarabel solver code.

### 2.3 Research QP Surface (`ResearchQpProblem`, `solve_research_qp`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResearchQpMode {
    LongOnly,
    MarketNeutral,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ResearchQpCovariance<'a> {
    None,
    /// Per-asset variances (length `n`).
    Diagonal(&'a [f64]),
    /// Row-major symmetric PSD covariance matrix (length `n * n`).
    Dense(&'a [f64]),
}

/// Complete single-section linearly constrained convex QP specification.
pub struct ResearchQpProblem<'a> {
    pub mode: ResearchQpMode,
    pub alpha: &'a [f64],
    pub h_prev: &'a [f64],
    pub lb: &'a [f64],
    pub ub: &'a [f64],
    pub covariance: ResearchQpCovariance<'a>,
    pub risk_aversion: f64,
    pub regularization_l2: f64,
    pub turnover_l1: f64,
    pub turnover_l2: f64,
    pub max_turnover_1way: Option<f64>,
    pub min_pos_weight: f64,
    pub target_sum: f64,
    pub gross_limit: Option<f64>,
    pub group_ids: Option<&'a [i64]>,
    pub group_neutral: bool,
    pub max_group_weight: Option<f64>,
    pub styles: Option<&'a [f64]>,
    pub n_styles: usize,
    pub style_neutral: bool,
    pub style_bounds: Option<&'a [f64]>,
    pub benchmark_weights: Option<&'a [f64]>,
    pub active_risk: bool,
    pub max_active_weight: Option<f64>,
    pub enforce_target_sum: bool,
    pub net_bounds: Option<(f64, f64)>,
    pub solver_tol: f64,
    pub solver_max_iter: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResearchQpSolution {
    pub weights: Vec<f64>,
    pub status: String,
    pub iterations: usize,
    pub max_constraint_residual: f64,
}

pub fn solve_research_qp(
    prob: &ResearchQpProblem<'_>,
) -> Result<ResearchQpSolution, FeasibilityError>;
```

- **Objective & Constraint Semantics**:
  - Exact $\frac{1}{2}$ scaling matching `kkt` when `covariance = None`:
    $$\min\; \frac{\gamma_{\text{risk}}}{2}(w - w_b)^\top \Sigma (w - w_b) + \frac{\rho_2}{2}\|w - w_b\|_2^2 + \frac{\tau_2}{2}\|w - h_{\text{prev}}\|_2^2 - \alpha^\top w + \tau_1\|w - h_{\text{prev}}\|_1$$
    (with $w_b = 0$ when `!active_risk || benchmark_weights.is_none()`).
  - Active-weight box tightening (AF-128): intersects `[lb, ub]` with `[w_b - delta, w_b + delta]`; rejects genuine inversion with `FeasibilityError::InfeasibleSet`.
  - Short-circuits empty `n == 0`, long-only all-cash vol-overlay rows (AF-042), and provably zero-optimal rows (AF-117) without invoking Clarabel.
  - Post-solve cleanup: invokes `crate::kkt::enforce_min_pos_weight_active_set` when `LongOnly && enforce_target_sum && min_pos_weight > 0.0 && target_sum > 1e-9`; clamps negative interior-point dust `[-clamp_tol, 0)` on `eff_lb >= 0` and re-projects onto the bounded simplex via unified `crate::numerics::project_box_simplex` (deleting baseline duplicate `research_qp::project_bounded_simplex`); zeroes isolated dust cells `< solver_tol.min(1e-9)` only if residual does not worsen beyond `cur_res.max(clamp_tol)`.
  - Accepts `SolverStatus::Solved | SolverStatus::AlmostSolved` (`"solved"` / `"almost_solved"`); rejects all other statuses or non-finite weights with `FeasibilityError::InfeasibleSet`.
- **Concrete Production Callers**:
  - `crates/alfars-lab/src/research_opt.rs:20-21,2516-2548`, `crates/alfars-lab/src/live_predict.rs:11-12,846-875`, `crates/alfars/benches/opt_solve.rs`.

---

## 3. `erc` — Convex Risk Budgeting (Spinu Newton + Roncalli CCD) & Group Budget Resolution

`erc` (`crates/alfars-book/src/erc.rs`) depends strictly on `crate::error::FeasibilityError`, `alfars_risk::{portfolio_variance, portfolio_vol, risk_contributions}`, and `nalgebra`. In **Stage 2 (`Replace-Don't-Append`)**, it vertically absorbs hierarchical/group risk-budget resolution from `crates/alfars-lab/src/research_opt.rs:1728-1858` (reserved in [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md)).

### 3.1 Public Surface

```rust
/// Solution and diagnostics for a convex Risk Budgeting / ERC solve.
#[derive(Debug, Clone, PartialEq)]
pub struct RiskBudgetSolution {
    pub weights: Vec<f64>,
    pub risk_contributions: Vec<f64>,
    pub portfolio_vol: f64,
    pub max_budget_error: f64,
    pub iterations: usize,
    pub converged: bool,
    pub method: String,
}

/// Solve the Spinu (2013) strictly convex risk-budgeting problem via damped Newton with
/// Cholesky Hessian solve and Armijo backtracking, falling back automatically to
/// Roncalli (2013) Cyclical Coordinate Descent (CCD) if Newton fails or stalls.
///
/// Assets with `budgets[i] <= 0.0` or non-finite budgets are excluded (`w[i] = 0.0`,
/// `risk_contributions[i] = 0.0`); remaining positive budgets are renormalized to sum to 1.
pub fn solve_risk_budget(
    cov: &[f64],
    n: usize,
    budgets: &[f64],
    target_sum: f64,
    tol: f64,
    max_iter: usize,
) -> Result<RiskBudgetSolution, FeasibilityError>;

/// Hierarchical group risk-budget specification (strictly L2-pure; L3 expression-field
/// variants remain in `alfars-lab::research_opt::RiskBudgetsSpec`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GroupRiskBudgetSpec<'a> {
    /// Split total risk budget equally across the `K_active` distinct active groups
    /// (`1 / K_active`), then equally across each group's `n_g` active members.
    EqualGroup,
    /// Map group label -> group budget `w_g` (normalizing integer-valued numeric strings
    /// such as `"1.0"` -> `"1"`), renormalizing over active positive-budget groups and
    /// splitting equally within each group. Unmapped or zero-budget groups receive `0.0`.
    GroupMap(&'a std::collections::BTreeMap<String, f64>),
}

/// Convert integer group IDs into canonical `Option<String>` group labels, resolving
/// string-valued `group_labels` when present and treating unmapped `-1` sentinels as `None`.
pub fn group_labels_row_from_ids(
    group_ids: &[i64],
    group_labels: Option<&std::collections::BTreeMap<i64, String>>,
    group_map: Option<&std::collections::BTreeMap<String, i64>>,
) -> Vec<Option<String>>;

/// Resolve per-asset risk budgets over active asset indices `act_idx` for `EqualGroup`
/// or `GroupMap` hierarchical risk budgeting.
pub fn resolve_group_risk_budgets(
    spec: GroupRiskBudgetSpec<'_>,
    act_idx: &[usize],
    group_ids_row: &[Option<String>],
) -> Result<Vec<f64>, FeasibilityError>;
```

- **Internal Key Normalization Helper (`pub(crate)`)**: `pub(crate) fn normalize_group_key(raw: &str) -> String` trims whitespace and canonicalizes finite integer-valued floats (`"1.0"` → `"1"`) within `[i64::MIN, i64::MAX]`; retained at `pub(crate)` visibility (matching baseline private `fn` at `research_opt.rs:1728`) because it is called strictly inside `resolve_group_risk_budgets` (zero external callers).
- **Preconditions & Failure Modes**:
  - `solve_risk_budget`: handles `n == 0` (`method = "empty"`), `target_sum == 0.0` (`method = "zero_target"`), and single active asset `m == 1` (`method = "closed_form"`). Rejects dimension overflow, `cov.len() != n * n`, `budgets.len() != n`, non-finite/negative `target_sum`, invalid `tol`/`max_iter`, zero active positive budgets, or non-finite covariance entries with `FeasibilityError::Declaration`; rejects non-positive active variance or non-positive portfolio variance with `FeasibilityError::InfeasibleSet`.
  - `resolve_group_risk_budgets`: rejects `k_active == 0` (`EqualGroup`) or non-finite / `<= 0.0` total active group weight (`GroupMap`) with `FeasibilityError::Declaration`.
- **Concrete Production Callers (`erc`)**:
  - `RiskBudgetSolution` & `solve_risk_budget`: `crates/alfars-lab/src/research_opt.rs:21,2182`, `crates/alfars-lab/src/live_predict.rs:12,506`, `crates/alfars/benches/opt_solve.rs`.
  - `GroupRiskBudgetSpec`, `group_labels_row_from_ids`, `resolve_group_risk_budgets`: `crates/alfars-lab/src/research_opt.rs:2159-2177`, `crates/alfars-lab/src/live_predict.rs:464-494`.

---

## 4. `controls` — Dynamic-$K$ & `MarketTz` Projected Long-Only Controls (`amd` Fill Bound)

`controls` (`crates/alfars-book/src/controls.rs` + internal Rust 2024 submodule `crates/alfars-book/src/controls/fill_bound.rs` with **0 `#[path]`** and **0 `mod.rs`**) deletes the 0-external-production-caller dense and compact control entry points (`solve_long_only_controls`, `solve_long_only_controls_with_pins`, `solve_compact_long_only_controls`, `LongOnlyControlInput`, `CompactLongOnlyControlInput`), deletes all 3 broken `#[cfg(test)] pub use` shims, generalizes projected controls to arbitrary style dimension $K \ge 1$ and explicit `styles.declaration().market_tz`, eliminates all 5 production `.expect()` calls (`controls_projected.rs:242,317,362,366,501`) and `unreachable!()` (`controls.rs:483`), and delegates Clarabel solving to core `qp::solve_linear_qp`.

### 4.1 Public Surface

```rust
#[derive(Debug, Clone)]
pub struct LongOnlyControls {
    pub max_position: f64,
    pub one_way_turnover_limit: f64,
    pub industry_active_bound: f64,
    pub style_active_bound: f64,
    pub risk_aversion: f64,
    pub position_tracking_penalty: f64,
    pub turnover_penalty: f64,
    pub solver: crate::qp::ClarabelSolverDeclaration,
}

pub struct ProjectedLongOnlyControlInput<'a> {
    pub termination_notices: Option<&'a dyn TerminationNoticeView>,
    pub projection: &'a dyn DailyStyleProjectionView,
    pub styles: &'a alfars_risk::DailyStyleReport,
    pub covariance_source: &'a dyn DailyReturnView,
    pub covariance: &'a alfars_risk::CompactCovarianceView,
    pub target_positions: &'a [f64],
    pub previous_weights: Option<&'a [f64]>,
    pub controls: &'a LongOnlyControls,
    pub max_task_allocation_bytes: usize,
}

#[derive(Debug)]
pub struct LongOnlyControlOutput {
    pub weights: Vec<f64>,
    pub objective: f64,
    pub one_way_turnover: Option<f64>,
    pub industry_active: Vec<(String, f64)>,
    pub style_active: Vec<(String, f64)>,
    pub max_constraint_violation: f64,
    pub numerical_zero_count: usize,
    pub numerical_zero_mass: f64,
    pub iterations: usize,
    pub allocation_bytes: usize,
}

/// Solve the projected long-only active-risk + tracking + L1-turnover linearly constrained
/// convex QP over the sealed E/B/H projection using compact factorized covariance and
/// pre-allocation `amd` QDLDL factorization fill bounds.
pub fn solve_projected_long_only_controls(
    input: &ProjectedLongOnlyControlInput<'_>,
) -> Result<LongOnlyControlOutput, FeasibilityError>;
```

### 4.2 Dynamic-$K$, `MarketTz`, Zero-`.expect()` & `amd` Fill-Bound Contracts

1. **Dynamic Style Dimension $K \ge 1$ (Deleting Hardcoded `k != 7`)**:
   - Replaces `controls_projected.rs:59` (`if n == 0 || k != 7 || ...`) with:
     ```rust
     let k = styles.style_names().len();
     if n == 0 || k == 0 || k > 128 || projection.eligible_rows().len() < 2 {
         return Err(FeasibilityError::Declaration {
             reason: "projected Opt requires a nonempty style owner (1 <= k <= 128) and eligible population".into(),
         });
     }
     ```
   - Every style row offset (`style_start = industry_start + 2 * g`, `absolute_start = style_start + 2 * k`), exposure target loop `0..k`, workspace reserve (`mul(n, add(mul(k, 32)?, 512)?)`), and `amd` fill-bound layout (`Plan::projected([n, t, k, g, p], ...)`) scales dynamically with $K$, matching `alfars-risk`'s configurable `StyleDescriptorKind` slate ([ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md)).
2. **Explicit `styles.declaration().market_tz` (Deleting Hardcoded `AsiaShanghai`)**:
   - Projects `let as_of_day = covariance.at().trading_date_in(styles.declaration().market_tz).map_err(|e| invalid(e.to_string()))?;` and verifies `projection.industries_view().as_of() == as_of_day` (and `styles.at() == covariance.at()`). Zero `MarketTz::AsiaShanghai` hardcoding anywhere in `controls`.
3. **Panic-Free Error Handling (Zero Production `.expect()` / `unreachable!()`)**:
   - Replaces all 5 `.expect()` calls (`controls_projected.rs:242,317,362,366,501`) with checked `.ok_or_else(|| FeasibilityError::Declaration { ... })?` propagation.
   - Removes `unreachable!()` (`controls.rs:483`) along with the deleted dense/compact `solve_controls` function.
4. **Pre-Allocation `amd` Factorization Fill Bound (`controls/fill_bound.rs`, `pub(super)`)**:
   - Requires 64-bit `usize` (`size_of::<usize>() == 8`).
   - Enforces `max_task_allocation_bytes` before constructing matrices (`Plan::projected`) and again after computing the exact upper-triangular KKT adjacency pattern and calling `amd::order(dim, &colptr, &rowval, &control)` with `control.dense *= 1.5` (`Plan::factorization`).
   - Passes `Some(SparseFactorCheck { expected_kkt_entries: bound.kkt_entries, max_factor_entries: bound.factor_entries })` into `crate::qp::solve_linear_qp`, guaranteeing Clarabel's actual QDLDL `nnzA` and `nnzL` never exceed the pre-admitted fill bound.
5. **Two-Pass Post-Solve Verification & Cleanup**:
   - Independently verifies raw Clarabel weights against every constraint (`sum == 1`, `0 <= w <= max_position`, exact bit-equality of fixed targets, industry/style active bands, one-way turnover limit) within `controls.solver.tolerance`.
   - Cleans numerical negative dust on variable weights via `crate::numerics::clean_numerical_zero_weights(&mut variable_weights, controls.solver.tolerance)?`, then re-runs the independent `report` pass and records `(numerical_zero_count, numerical_zero_mass)`.
6. **Concrete Production Callers**:
   - `LongOnlyControls`: `crates/alfars-lab/src/controlled_opt.rs:3,42`, `crates/alfars-lab/src/controlled_opt_full_period.rs:565`.
   - `ProjectedLongOnlyControlInput`, `LongOnlyControlOutput`, `solve_projected_long_only_controls`: `crates/alfars-lab/src/controlled_opt_full_period.rs:566-584,601,616` (invoked from `crates/alfars-lab/src/strat_lgbm_backtest.rs:1275`).

---

## 5. Stage 3 Python Surface, Real Criterion Benchmark & Offline Oracle Contract

### 5.1 Python Surface Cleanup (Mandatory Three-Place Synchronization)

All Python surface changes MUST stay synchronized across:
1. `crates/alfars-py/src/lib.rs` (plus `opt.rs`, `opt_spec.rs`, `ns/opt.rs`, `portfolio.rs`)
2. `py-alfars/alfars/__init__.py` (imports + `__all__`)
3. `py-alfars/alfars/__init__.pyi` (stubs + `__all__`)

#### 5.1.1 Delete Dead Unconstructable `OptPreparation`
- Delete `PyOptPreparation` (`crates/alfars-py/src/opt.rs:873-889`), remove `m.add_class::<PyOptPreparation>()` (`crates/alfars-py/src/lib.rs:79,174`), and remove `"OptPreparation"` from `py-alfars/alfars/__init__.py:104,188` and `py-alfars/alfars/__init__.pyi:2557-2561,5764`. (No Python method constructs or returns `OptPreparation`.)

#### 5.1.2 Expose Top-Level Stateless `alfars.solve_kkt(...)`

```python
def solve_kkt(
    alpha: object,
    h_prev: object,
    lb: object,
    ub: object,
    *,
    gamma: float = 10.0,
    turnover_l1: float = 0.45,
    group_ids: object | None = None,
    max_group_weight: float | None = None,
    max_turnover_1way: float | None = None,
    min_pos_weight: float = 0.0,
    target_sum: float = 1.0,
) -> NDArray[np.float64]: ...
```

- Pure stateless top-level PyO3 function (`crates/alfars-py/src/opt.rs`, registered via `m.add_function(wrap_pyfunction!(opt::solve_kkt, m)?)` in `crates/alfars-py/src/lib.rs`, re-exported in `py-alfars/alfars/__init__.py` and `py-alfars/alfars/__init__.pyi`).
- Calls `alfars_book::solve_kkt_section` directly without requiring an `AlfarsLab` instance, mapping `FeasibilityError` to `PyValueError`. `OptNS.solve_kkt` (`crates/alfars-py/src/ns/opt.rs:156`) delegates to the exact same shared helper after `checked_lab`.

#### 5.1.3 Constructor Validation (`validate()`) & `__repr__` Across All 5 Neutral Declarations + Remaining Book/Opt Classes

| PyO3 Class | File & Line | Stage 3 Validation (`__init__` -> `PyResult<Self>`) | Stage 3 `__repr__` Format |
|---|---|---|---|
| `ChinaStyleExposureDimension` | `crates/alfars-py/src/opt.rs:222` | Calls `inner.validate()` (rejects blank `name`, invalid `preprocess`) -> `PyValueError` | `ChinaStyleExposureDimension(name=..., release_id='...', preprocess=...)` |
| `ChinaStyleExposureSet` | `crates/alfars-py/src/opt.rs:264` | Calls `inner.validate()` (rejects duplicate `name` or `release_id`, validates each dim) -> `PyValueError` | `ChinaStyleExposureSet(n_dimensions=..., names=[...])` |
| `NeutralObjectiveDeclaration` | `crates/alfars-py/src/opt.rs:327` | Calls `inner.validate()` (rejects non-finite, `risk_aversion <= 0`, negative L2 terms) -> `PyValueError` | `NeutralObjectiveDeclaration(risk_aversion=..., turnover_l2=..., regularization_l2=...)` |
| `ClarabelSolverDeclaration` | `crates/alfars-py/src/opt.rs:360` | Calls `inner.validate()` (rejects `tolerance ∉ (0, 1e-4]`, `max_iterations ∉ [1, 1_000_000]`) -> `PyValueError` | `ClarabelSolverDeclaration(tolerance=..., max_iterations=...)` |
| `NeutralConstraintDeclaration` | `crates/alfars-py/src/opt.rs:388` | Calls `inner.validate()` (rejects `max_position ∉ (0, 1]` or non-finite) -> `PyValueError` | `NeutralConstraintDeclaration(max_position=..., industry_neutral=..., style_neutral=...)` |
| `OptimizeConfig` | `crates/alfars-py/src/opt.rs:422` | Already calls `inner.validate()` (`opt.rs:466`) | `OptimizeConfig(universe=..., return_dataset=..., n_styles=..., max_bytes=...)` |
| `OptComparison` | `crates/alfars-py/src/opt.rs:892` | Read-only result carrier | `OptComparison(status=..., weight_sum_residual=..., max_bound_residual=...)` |
| `OptRun` | `crates/alfars-py/src/opt.rs:931` | Read-only result carrier | `OptRun(id='...', n_assets=..., status=...)` |
| `Book` | `crates/alfars-py/src/portfolio.rs:15` | Read-only metadata handle | `Book(n_assets=..., fingerprint='...', weights_artifact='...')` |
| `OptNS` | `crates/alfars-py/src/ns/opt.rs:57` | Namespace handle | `OptNS()` |

#### 5.1.4 Three `.pyi` Accuracy Fixes, 4 Reasoned `#[allow]`s, `PyBookSpec::new` Deduplication & CI Wiring

1. **Three `.pyi` Fixes (`py-alfars/alfars/__init__.pyi`)**:
   - `OptNS.backtest` (`__init__.pyi:2041`): `-> StratResearchBacktest | dict[str, object]` → `-> StratResearchBacktest | BacktestResult` (matching `backtest_impl` returning `Bound<'py, PyBacktestResult>` at `crates/alfars-py/src/lab_backtest.rs:835`).
   - `benchmark_weights` (`__init__.pyi:2122` on `OptNS.optimize` and `__init__.pyi:2632` on `BookSpec.__init__`): remove unsupported `Mapping[str, float]` → `benchmark_weights: str | Factor | Sequence[float] | None = None` (matching `crates/alfars-py/src/opt_spec.rs:362-380`).
   - `BookSpec.from_dict` (`__init__.pyi:2731`): tighten `data: Mapping[str, object]` → `data: dict[str, object]` to match `data: &Bound<'_, PyDict>` (`crates/alfars-py/src/opt_spec.rs:1059`).
2. **Reasoned Lint Attributes (`4` bare `#[allow]` cleaned)**:
   - Replace bare `#[allow(clippy::too_many_arguments)]` with `#[allow(clippy::too_many_arguments, reason = "...")]` at `crates/alfars-py/src/opt_spec.rs:99` (`PyBookSpec::new`) and `crates/alfars-py/src/ns/opt.rs:155,255,606` (`solve_kkt`, `optimize`, `backtest`).
3. **Deduplicate 45-Line `PyBookSpec::new` Branch (`crates/alfars-py/src/ns/opt.rs:345-435`)**:
   - Collapse `None => PyBookSpec::new(...)` (`ns/opt.rs:346-390`) and `Some(s_obj) if s_obj.is_none() => PyBookSpec::new(...)` (`ns/opt.rs:391-435`) via `match eff_spec_arg.filter(|s| !s.is_none()) { None => ..., Some(s_obj) => ... }`.
4. **Offline CI Test Wiring**:
   - Add `py-alfars/tests/test_research_ergonomics.py` to `Makefile` (`test-py`) and `.github/workflows/ci.yml`.
   - Add `-p alfars-book` to `Makefile` (`test-rust` `--lib`) and `.github/workflows/ci.yml` once Stage 1b completes offline synthetic L0 `data_views` unit-test revival.

### 5.2 Real Criterion Solver Benchmark Contract (`crates/alfars/benches/opt_solve.rs`)

Replace the declaration-only no-op `signal_eval_and_declare` (`crates/alfars/benches/opt_solve.rs:126-138`) with a hermetic, 100%-offline Criterion benchmark (zero `parquet` file loading, zero legacy `Optimizer` imports) exercising the three core solvers on deterministic synthetic inputs:

| Benchmark Group / ID | Core Function Benchmarked | Deterministic Synthetic Problem Size |
|---|---|---|
| `opt_solve/kkt_section_100` & `kkt_section_500` | `alfars::book::solve_kkt_section` | $N \in \{100, 500\}$, box caps, L1 turnover penalty, 10-group caps, `min_pos_weight = 0.005` |
| `opt_solve/research_qp_diag_200` & `research_qp_dense_50` | `alfars::book::solve_research_qp` | Diagonal ($N = 200$) and dense factor+idiosyncratic PD covariance ($N = 50$) with L1 turnover epigraph + 3 style bounds |
| `opt_solve/risk_budget_20` & `risk_budget_100` | `alfars::book::solve_risk_budget` | Correlated PD covariance $N \in \{20, 100\}$ with asymmetric positive risk budgets |

Verification gate: `cargo check -p alfars --benches` remains green in `make check`.

### 5.3 Independent Offline Pure-NumPy Oracle (`py-alfars/tests/oracles/qp_optimizer_oracle.py`)

- **Strict Dependency Isolation**: Pure `numpy` + Python standard library **only** — **zero** `scipy`, **zero** `cvxpy`, **zero** `clarabel`, **zero** `alfars` runtime imports.
- **Required Reference Families & Alignment Tolerances (Gated in `py-alfars/tests/test_human_oracles.py` & CI)**:

| # | Independent Pure-NumPy Oracle Family | Rust / Python Target Under Test | Required Tolerance |
|---|---|---|---|
| **1** | **Analytical Equality-Constrained Markowitz KKT Linear System**: solves $\begin{bmatrix}\gamma\Sigma + \rho I & A^\top \\ A & 0\end{bmatrix}\begin{bmatrix}w \\ \lambda\end{bmatrix} = \begin{bmatrix}\alpha \\ b\end{bmatrix}$ via `np.linalg.solve` (for interior unconstrained-box optima with full-investment + linear style/group equalities) | `lab.opt.optimize(..., solver="qp")` (interior optimum) | `atol = 1e-8` |
| **2** | **Independent Pure-NumPy Dual-Bisection / Breakpoint KKT Solver**: closed-form proximal soft-thresholding around $h_{\text{prev}}$ + exact scalar bisection on $\nu$, plus optional turnover-cap outer bisection and dual group-cap verification | `alfars.solve_kkt(...)` & `lab.opt.optimize(..., solver="kkt")` | `atol = 1e-8` |
| **3** | **Independent Pure-NumPy Primal-Dual / ADMM / PGD Linearly Constrained Convex QP Oracle + Exact KKT Optimality Certificate**: computes independent solution AND certifies `(primal_res, box_res, eq_res, l1_subgrad_stationarity_res, comp_slackness)` on Rust's output across long-only, market-neutral, signed (`net_bounds`), active-risk (`w_b`), group/style-neutral, and L1-turnover QPs | `lab.opt.optimize(..., solver="qp")` | `atol = 1e-6` weights; `<= 1e-7` KKT certificate residuals |
| **4** | **Independent Pure-NumPy Spinu Log-Barrier Damped Newton ERC / Risk-Budgeting Oracle**: solves $\min_{y > 0} \frac{1}{2}y^\top \Sigma y - \sum_i b_i \ln y_i$ with `np.linalg.cholesky` + Armijo backtracking + hierarchical group budget resolution | `lab.opt.optimize(..., solver="erc" \| "risk_budget")` (including `equal_group` and `group_risk_budgets`) | `atol = 1e-7` weights & risk contributions |

---

## 6. Future Extensions (Do Not Implement Yet)

- **Second-Order Cone (`SecondOrderConeT`) Portfolio Constraints**: Adding ex-ante tracking-error or volatility caps ($\|\Sigma^{1/2}(w - w_b)\|_2 \le \sigma_{\max}$) via `SecondOrderConeT` is deferred until an optimization workflow requires hard volatility ceilings; until then, `qp` remains strictly linearly constrained convex QP (`ZeroConeT` + `NonnegativeConeT` only).
- **Direct Python `alfars.solve_qp` / `alfars.solve_risk_budget` Wrappers**: Exposing standalone top-level Python functions beyond `alfars.solve_kkt` is deferred until direct NumPy-only callers require them outside `lab.opt.optimize` / `BookSpec`.
- **Factor-Structured Covariance Input (`ResearchQpCovariance::Factor`)**: Adding $B F B^\top + \Delta$ low-rank auxiliary variables directly to `ResearchQpProblem` (similar to `controls`' compact $X_c w = z$ split) is deferred until `alfars-risk` ships a structural factor-covariance estimator with an optimization consumer.
