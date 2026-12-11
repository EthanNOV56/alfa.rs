# `alfars-book::{error, numerics, book, prep, heuristic}` Specification

> Layer: **L2 Pure-Compute Book Construction & Optimization Plane (`alfars-book` Foundation, Prep & Heuristic Allocation)** · Architecture: [alfars-book.md](../../../architecture/modules/l2/alfars-book.md) · Governing ADR: [ADR-013](../../../decisions/ADR-013-l2-pure-compute-book-optimization-plane-decomposition.md)

This specification defines the public and crate-internal contracts for the zero-internal-dependency error leaf (`error`), shared numerical projection and weight-cleanup primitives (`numerics`), metadata-only single-book records and L0a canonical hashing (`book`), single-section constraint/alpha/pinning/drift/hysteresis preparation absorbed from L3 `alfars-lab` (`prep`), and lightweight Clarabel-free heuristic single-book weight construction absorbed from `alfars-lab/src/t2_weights.rs` (`heuristic`).

## Compliance Baseline

- **Strict Acyclic Foundation DAG**: `error` has **0 internal dependencies**; `numerics`, `book`, and `heuristic` depend strictly on `error`; `prep` depends strictly on `{error, numerics}`. Zero `core → legacy` back-edges exist, and `book ⊥ heuristic ⊥ prep`.
- **Complete Zero-L1 & Minimal Dependency Profile**: None of these modules may import `alfars-data`, `alfars-persistence`, `alfars-expr`, `clarabel`, `amd`, `ndarray`, `chrono`, `sha2`, or `serde_json`. Hashing and canonical JSON serialization route strictly through L0a `alfars_core::codec::canonical_json::{Sha256Sink, canonical_json_to_vec}` and `alfars_core::ids::Sha256Hex`.
- **Single-Source Prep & Heuristic Ownership (Replace-Don't-Append)**: Stage 2 deletes the ~510 LOC verbatim copy-paste and buggy duplicate `safe_clamp` across `alfars-lab/src/{research_opt.rs, live_predict.rs}` plus the ~307 LOC heuristic allocator in `alfars-lab/src/t2_weights.rs`, replacing them in the same stage with `prep`, `numerics`, and `heuristic`.
- **Caller-First Public Surface**: Every `pub` struct, enum, function, or method cites concrete production callers (`crate/file:line`) targeted in ADR-013 Stages 1a–3. Internal-only helpers stay `pub(crate)`.
- **Safety & Hygiene**: `#![forbid(unsafe_code)]`, 7/7 `[strict_lint_ratchet]` (8th locked workspace crate), zero production `.unwrap()` / `.expect()` / `assert_eq!` / `unreachable!` / bare `#[allow]`, Rust 2024 module layout (`0` `mod.rs`, `0` `pub use *`, `0` `#[path]`).

---

## 1. `error` — Pruned Zero-Internal-Dependency Error Leaf

`error` (`crates/alfars-book/src/error.rs`) depends solely on `std::fmt` and `std::error::Error`. Replacing structured internal fields (`ConstraintSource`, `book::ConstraintViolation`) with primitive scalars/strings and deleting dead `SolveDegenerate` and `ModelError` permanently severs the baseline `{error, book, constraints}` cycle and removes `alfars_risk::RiskModelId` from `error`.

### 1.1 `FeasibilityError`

```rust
#[derive(Debug, Clone, PartialEq)]
pub enum FeasibilityError {
    /// Invalid solver, constraint, axis, or parameter declaration supplied by caller.
    Declaration { reason: String },
    /// Feasible set is empty, solver failed to converge, or post-solve checks exceeded tolerance.
    InfeasibleSet { reason: String },
    /// Requested logical allocation or dimension cap exceeded the caller-supplied budget.
    ResourceLimit {
        requested: usize,
        limit: usize,
        stage: String,
    },
    /// Mutually exclusive constraint declarations conflicted during legacy constraint assembly.
    ConstraintConflict { name: String, version: String },
    /// Post-solve legacy constraint residual exceeded tolerance.
    ConstraintViolation {
        name: String,
        amount: f64,
        threshold: f64,
    },
}

impl std::fmt::Display for FeasibilityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Declaration { reason } => write!(f, "declaration error: {reason}"),
            Self::InfeasibleSet { reason } => write!(f, "infeasible set: {reason}"),
            Self::ResourceLimit {
                requested,
                limit,
                stage,
            } => write!(
                f,
                "resource limit exceeded at {stage}: requested {requested} bytes > limit {limit} bytes"
            ),
            Self::ConstraintConflict { name, version } => {
                write!(f, "constraint conflict on {name} (version {version})")
            }
            Self::ConstraintViolation {
                name,
                amount,
                threshold,
            } => write!(
                f,
                "constraint violation on {name}: amount {amount} exceeds threshold {threshold}"
            ),
        }
    }
}

impl std::error::Error for FeasibilityError {}
```

#### Variant Caller Audit & Pruning Disposition

| Variant | Disposition | Concrete Production Callers | Notes |
|---|---|---|---|
| `Declaration { reason }` | **Retain** | `alfars-book/src/{book, heuristic, erc, prep, kkt, qp, controls, legacy/optimizer, legacy/neutral_qp}.rs`; propagated through `alfars-lab/src/{opt_run.rs:1764,1824,1888,1890, scheduler.rs:1131-1142, research_opt.rs:2190,2413,2533, live_predict.rs:514,711,863, controlled_opt_full_period.rs:584}` and `alfars-py/src/{opt.rs:468,476,499, ns/opt.rs:195}` | Maps to `PyValueError` at the Python boundary. |
| `InfeasibleSet { reason }` | **Retain** | `alfars-book/src/{book, erc, kkt, qp, controls, legacy/optimizer, legacy/neutral_qp}.rs`; matched by `alfars-lab/src/controlled_opt_tests.rs:625,632` and `alfars-book/tests/qp_erc_solver.rs:195` | Carries human-readable diagnostic reason. |
| `ResourceLimit { requested, limit, stage }` | **Retain** | `alfars-book/src/controls.rs` (`controls_projected.rs:43`, `controls_compact.rs:140`), `alfars-book/src/legacy/neutral_qp.rs` (`benchmark_neutral_qp.rs:282,405,639,648,688,714,739,1008,1026,1100`) | Enforces explicit `max_task_allocation_bytes` ceilings before large allocations. |
| `ConstraintConflict { name, version }` | **Retain (decoupled)** | `alfars-book/src/legacy/optimizer.rs` (`constraints.rs:154`) | Replaces `source: ConstraintSource` with `(name, version)` to sever `error -> constraints`. |
| `ConstraintViolation { name, amount, threshold }` | **Retain (decoupled)** | `alfars-book/src/legacy/optimizer.rs` (`solver.rs:632`) | Replaces `violation: book::ConstraintViolation` with `(name, amount, threshold)` to sever `error -> book`. |
| `SolveDegenerate { markers }` | **Delete (Stage 1a)** | **0 callers** (`crates/alfars-book/src/error.rs:17-19`) | Severs `error -> book::NumericalQualityMarkers`. |
| `ModelError { model, reason }` | **Delete (Stage 1a)** | **0 callers** (`crates/alfars-book/src/error.rs:23-26`) | Severs `error -> alfars_risk::RiskModelId`. |

---

## 2. `numerics` — Internal Shared Projection & Cleanup Primitives (`pub(crate)`)

`numerics` (`crates/alfars-book/src/numerics.rs`) moves the legacy optimizer declaration types (`SolverDecl`, `CovTreatment`, `Regularization`) to [`legacy::optimizer`](legacy.md#2-quarantined-module-1-alfars_booklegacyoptimizer) and retains exclusively `pub(crate)` numerical primitives consumed across `prep`, `kkt`, `qp`, `controls`, and `legacy::optimizer` (zero crate-root re-exports, zero `#[cfg(test)] pub use` shims).

```rust
/// Tolerance for tiny floating-point box-bound inversions (`lb[i] > ub[i]` by `<= 1e-12`).
/// Genuine inversions exceeding this tolerance return a structured `FeasibilityError::Declaration`.
pub(crate) const BOX_BOUND_TOL: f64 = 1e-12;

/// Panic-free floating-point clamp (replaces both `numerics::safe_clamp` and the buggy
/// duplicate in `alfars-lab/src/research_opt.rs:1636`).
///
/// - Finite `val` with `lo <= hi`: identical to `f64::clamp`.
/// - Inverted bounds (`lo >= hi`, both non-NaN): collapses cleanly to `lo`.
/// - One-sided infinite bounds (`lo = -inf` or `hi = +inf`): clamps only against the finite side.
/// - `NaN` handling: returns `lo` if non-NaN, else `hi` if non-NaN, else `val`.
#[inline]
pub(crate) fn safe_clamp(val: f64, lo: f64, hi: f64) -> f64;

/// Unified exact Euclidean projection onto `{x : lb[i] <= x[i] <= ub[i], sum_i x[i] == target_sum}`
/// via KKT water-filling bisection on `x_i(nu) = safe_clamp(w_i - nu, lb_i, ub_i)`.
///
/// Replaces both `research_qp::project_bounded_simplex` (`research_qp.rs:136-180`)
/// and `solver::project_box_hyperplane` (`solver.rs:43-146`).
pub(crate) fn project_box_simplex(w: &mut [f64], lb: &[f64], ub: &[f64], target_sum: f64);

/// Zero out tiny negative interior-point solver dust on long-only weights while rejecting
/// material negative weight mass exceeding `tolerance.min(1e-12)`.
///
/// Replaces `controls::numerical_zero` (`controls.rs:696-716`) and eliminates the broken
/// cross-crate `#[cfg(test)] pub use test_numerical_zero` shim (`lib.rs:19`, `controls.rs:750`).
pub(crate) fn clean_numerical_zero_weights(
    weights: &mut [f64],
    tolerance: f64,
) -> Result<(usize, f64), FeasibilityError>;
```

### 2.1 Unified `project_box_simplex` Behavioral Contract & Edge Cases

`project_box_simplex` supports both finite per-asset boxes (`qp`) and uniform/unbounded boxes (`legacy::optimizer`):

| Input Condition | Guaranteed Behavior |
|---|---|
| `w.is_empty()` or `lb.len() != w.len()` or `ub.len() != w.len()` | No-op on empty; callers guarantee equal slice lengths (defensive `min` length zip). |
| Any coordinate has `lb[i] >= ub[i]` (finite) | Treated as pinned `ub_eff = ub[i].max(lb[i])` via `safe_clamp`. |
| All `lb[i] == -inf` and all `ub[i] == +inf` with finite `target_sum` and finite `w` | Closed-form affine shift `w[i] -= (sum(w) - target_sum) / n`. |
| All `lb[i]` finite and `target_sum <= sum(lb)` | Sets `w[i] = canonical_zero(lb[i])` (`-0.0` normalized to `+0.0`). |
| All `ub[i]` finite and `target_sum >= sum(ub)` | Sets `w[i] = canonical_zero(ub[i])`. |
| Non-finite `target_sum` or any non-finite `w[i]` | Falls back to coordinate-wise `safe_clamp(w[i], lb[i], ub[i])`. |
| General feasible case (finite or mixed one-sided infinite bounds) | Brackets `nu` (with exponential bracket expansion when any `lb[i]` or `ub[i]` is infinite) and runs up to 100 bisection steps stopping at `|sum(x(nu)) - target_sum| <= 1e-14` or bracket convergence `<= 1e-15 * (1 + |lo| + |hi|)`. Canonicalizes `-0.0` to `+0.0`. |

### 2.2 `clean_numerical_zero_weights` Contract

- Counts `count = #{i : weights[i] < 0.0}` and `mass = sum_{weights[i] < 0.0} (-weights[i])`.
- Rejects `!mass.is_finite() || mass > tolerance.min(1e-12)` with `FeasibilityError::InfeasibleSet`.
- Sets every entry `< 0.0` (and `-0.0`) to `+0.0` and returns `Ok((count, mass))`.
- **Internal Callers**:
  - `BOX_BOUND_TOL`: `kkt.rs`, `qp.rs`, `prep.rs`.
  - `safe_clamp`: `kkt.rs`, `numerics.rs`, `prep.rs`, `legacy/optimizer.rs`.
  - `project_box_simplex`: `qp.rs` (`research_qp.rs:1018,1026`), `legacy/optimizer.rs` (`solver.rs:162`).
  - `clean_numerical_zero_weights`: `controls.rs` (`controls_projected.rs:442`).

---

## 3. `book` — Metadata-Only Single-Book Records & L0a Canonical Hashing

`book` (`crates/alfars-book/src/book.rs`) owns the metadata-only `Book` product handle, absorbs `ConstraintDeclId` from `alfars-risk/src/legacy/book_compat.rs` (closing `DEBT-081` for core `ConstraintSource`), co-locates `ConstraintSource`, `RelaxStep`, and `RelaxEvent` (breaking baseline `book -> constraints` and `book -> relax` cycles), removes hardcoded `MarketTz::AsiaShanghai`, and converges all hashing onto L0a `alfars-core`.

### 3.1 Public Types

```rust
pub use alfars_contracts::governance::decision_facts::RelaxCategory;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct BookId(pub u64);

/// Absorbed from `alfars_risk::legacy::book_compat::ConstraintDeclId` (closes DEBT-081).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ConstraintDeclId(pub u64);

impl ConstraintDeclId {
    pub const fn new(v: u64) -> Self {
        Self(v)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BookSource {
    Optimized,
    SignalDirect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolveStatus {
    Converged,
    MaxIterations,
    Infeasible,
    Degenerate,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ConstraintSource {
    pub name: String,
    pub declaration: ConstraintDeclId,
    pub version: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ConstraintViolation {
    pub constraint: ConstraintSource,
    pub amount: f64,
    pub threshold: f64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NumericalQualityMarkers {
    pub condition_number: Option<f64>,
    pub solve_status: SolveStatus,
    pub constraint_violations: Vec<ConstraintViolation>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelaxStep {
    pub category: RelaxCategory,
    pub upper_limit: f64,
    pub requires_approval: bool,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelaxEvent {
    pub at: Timestamp,
    pub level: usize,
    pub step: RelaxStep,
    pub reason: String,
    pub approval: Option<ApprovalId>,
}

/// Metadata-only book handle (carries axes, quality markers, provenance, and artifact reference —
/// never the numeric weight matrix).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Book { /* private fields preserving exact baseline serde schema */ }
```

### 3.2 `Book` Methods & Explicit `MarketTz` Contract

```rust
impl Book {
    /// Construct a verified single-date neutral Book bound to an immutable `WeightArtifactId`
    /// and exact `signal_fingerprint`, projecting `rebalance_at` to a civil `TradingDate`
    /// strictly via the caller-supplied `market_tz` (zero hardcoded `AsiaShanghai`).
    pub fn verified_metadata(
        rebalance_at: Timestamp,
        assets: Vec<InstrumentId>,
        markers: NumericalQualityMarkers,
        weight_artifact: &alfars_contracts::domain_ids::opt::WeightArtifactId,
        signal_fingerprint: &str,
        market_tz: alfars_core::time::MarketTz,
    ) -> Result<Self, FeasibilityError>;

    /// Recompute and validate the complete verified Book payload and SHA-256 fingerprint
    /// against the caller-supplied `market_tz`.
    pub fn validate_verified_metadata(
        &self,
        market_tz: alfars_core::time::MarketTz,
    ) -> Result<(), FeasibilityError>;

    /// General metadata-only Book constructor (used by `legacy::optimizer::Optimizer::optimize`).
    /// Uses L0a `canonical_json_to_vec` — eliminates `serde_json` and baseline `.expect()` at `book.rs:212`.
    pub fn metadata(
        rebalance_dates: Vec<TradingDate>,
        assets: Vec<InstrumentId>,
        quality_markers: Vec<NumericalQualityMarkers>,
        relax_events: Vec<RelaxEvent>,
        source: BookSource,
        weights_artifact: String,
        signal_version: &str,
    ) -> Result<Self, FeasibilityError>;

    pub fn rebalance_dates(&self) -> &[TradingDate];
    pub fn assets(&self) -> &[InstrumentId];
    pub fn quality_markers(&self) -> &[NumericalQualityMarkers];
    pub fn relax_events(&self) -> &[RelaxEvent];
    pub fn source(&self) -> BookSource;
    pub fn fingerprint(&self) -> &str;
    pub fn weights_artifact(&self) -> &str;
    pub fn neutral_rebalance_at(&self) -> Option<Timestamp>;
}
```

- **Removed Dead Method**: `Book::with_weights_artifact` (`crates/alfars-book/src/book.rs:228-231`) has **0 callers** workspace-wide and is deleted directly in Stage 1a.
- **L0a Canonical Hashing & Bit-Exact Fingerprint Preservation**:
  - `Book::verified_metadata` / `validate_verified_metadata`: serializes `("alfars.opt-book.v1", rebalance_at.micros(), asset_u64s, quality_markers, weight_artifact, signal_fingerprint)` via `alfars_core::codec::canonical_json::canonical_json_to_vec`, streams `b"alfars.opt-book\0"`, `(preimage.len() as u64).to_be_bytes()`, and `preimage` into `alfars_core::codec::canonical_json::Sha256Sink`, and encodes the digest via `alfars_core::ids::Sha256Hex::<()>::from_bytes(digest).into_inner()`. Bit-identical to baseline `book.rs:84-103` when `market_tz == MarketTz::AsiaShanghai`, with zero direct `sha2` or `serde_json` dependency.
  - `Book::metadata`: serializes `FingerprintMeta` via `canonical_json_to_vec` and converts to UTF-8 `String` via `String::from_utf8(...).map_err(...)`, eliminating baseline `serde_json::to_string(&meta).expect("book fingerprint")` (`book.rs:212`).
- **Preconditions & Failure Modes**:
  - `verified_metadata` rejects empty/whitespace `signal_fingerprint`, invalid `market_tz` / out-of-range `rebalance_at` date projection, or canonical JSON encoding error with `FeasibilityError::Declaration`.
  - `validate_verified_metadata` rejects missing `neutral_rebalance_at` or `neutral_signal_fingerprint`, `source != BookSource::Optimized`, non-empty `relax_events`, `rebalance_dates != [rebalance_at.trading_date_in(market_tz)?]`, or fingerprint mismatch with `FeasibilityError::Declaration`.
  - `metadata` rejects empty/whitespace `signal_version` (`FeasibilityError::Declaration`) and `quality_markers.len() != rebalance_dates.len()` (`FeasibilityError::InfeasibleSet`).

### 3.3 Concrete Production Callers (`book`)

| Symbol | Concrete Production Callers |
|---|---|
| `BookId` | `crates/alfars-diag/src/lib.rs:730` (`MeasurementInput::Book`) |
| `ConstraintDeclId` (`new`) | `book::ConstraintSource.declaration`, `legacy::optimizer::{ConstraintDecl.id, check_violations}`, `crates/alfars-lab/src/scheduler.rs:8444` (migrated from `alfars_risk::legacy::book_compat`) |
| `BookSource` | `crates/alfars-portfolio/src/align.rs:5,21,91`, `crates/alfars-lab/src/account_backtest.rs:537,545`, `crates/alfars-lab/src/scheduler.rs:1153` |
| `SolveStatus` | `crates/alfars-lab/src/opt_run.rs:10,1882`, `book::NumericalQualityMarkers.solve_status`, `legacy::optimizer::solve` |
| `ConstraintSource` | `book::ConstraintViolation.constraint`, `legacy::optimizer::{OptimizerConstraints.sources, assemble, check_violations}` |
| `ConstraintViolation` | `book::NumericalQualityMarkers.constraint_violations`, `legacy::optimizer::check_violations` |
| `NumericalQualityMarkers` | `crates/alfars-lab/src/opt_run.rs:9,1880`, `book::Book`, `legacy::optimizer::Optimizer::optimize` |
| `RelaxCategory` / `RelaxStep` / `RelaxEvent` | `book::Book.relax_events`, `crates/alfars-lab/src/account_backtest.rs:538,546`, `crates/alfars-lab/src/scheduler.rs:1095`, `legacy::optimizer::{RelaxLadder, Optimizer}` |
| `Book::verified_metadata` | `crates/alfars-lab/src/opt_run.rs:1872` (passes explicit `MarketTz::AsiaShanghai`; preserves `opt_run.rs:2795` source check) |
| `Book::validate_verified_metadata` | `crates/alfars-lab/src/opt_run.rs:1205,1889,2049,2340` (passes explicit `MarketTz::AsiaShanghai`) |
| `Book::metadata` | `crates/alfars-book/src/legacy/optimizer.rs` (`Optimizer::optimize`), `crates/alfars-portfolio/src/tests.rs:22` |
| `Book::{rebalance_dates, assets, relax_events, source, fingerprint, weights_artifact, neutral_rebalance_at}` | `crates/alfars-portfolio/src/align.rs:37,68-91`, `crates/alfars-lab/src/account_backtest.rs:534-559`, `crates/alfars-lab/src/opt_run.rs:389,444,582,1204,2040-2083,2335-2339`, `crates/alfars-lab/src/portfolio_run.rs:1501,1942,2103-2330`, `crates/alfars-lab/src/scheduler.rs:1150-1153`, `crates/alfars-py/src/portfolio.rs:36,43,50` |

---

## 4. `prep` — Single-Section Alpha, Constraint, Pinning, Drift & Hysteresis Preparation

Absorbed in **Stage 2 (`Replace-Don't-Append`)** from `crates/alfars-lab/src/research_opt.rs` and `crates/alfars-lab/src/live_predict.rs`, eliminating ~510 LOC of verbatim copy-paste, deleting the buggy `research_opt.rs:1636` `safe_clamp` duplicate, and converging all single-section optimization preparation into one audited, I/O-free module (`crates/alfars-book/src/prep.rs`).

### 4.1 Core Enums (`PortfolioMode`, `AlphaTransform`, `DisqualifiedPolicy`)

```rust
/// Single-book portfolio exposure mode (replaces `alfars_lab::research_opt::ResearchOptMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortfolioMode {
    #[default]
    LongOnly,
    MarketNeutral,
    Signed,
}

impl PortfolioMode {
    pub fn parse(s: &str) -> Result<Self, FeasibilityError>;
    pub const fn as_str(self) -> &'static str;
}

/// Cross-sectional alpha preprocessing transform before single-section optimization
/// (replaces `alfars_lab::research_opt::ResearchAlphaTransform`, reserved in ADR-011).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaTransform {
    #[default]
    None,
    Zscore,
    ZscoreClip,
    Rank,
}

impl AlphaTransform {
    pub fn parse(s: &str) -> Result<Self, FeasibilityError>;
    pub const fn as_str(self) -> &'static str;
}

/// Handling policy for currently held assets that become disqualified on a rebalance date
/// (replaces `alfars_lab::research_opt::DisqualifiedPolicy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisqualifiedPolicy {
    #[default]
    ForceExit,
    Hold,
}

impl DisqualifiedPolicy {
    pub fn parse(s: &str) -> Result<Self, FeasibilityError>;
    pub const fn as_str(self) -> &'static str;
}
```

### 4.2 Alpha Transformation & ADV-Capped Box Bounds

```rust
/// Transform raw cross-sectional alpha scores over eligible finite assets.
///
/// - Default fill for ineligible or non-finite entries: `-3.0` for `ZscoreClip`, `0.0` otherwise.
/// - `None`: preserves raw finite eligible values.
/// - `Zscore` / `ZscoreClip`: population mean & `ddof = 0` std (`sd = var.sqrt() + 1e-8`)
///   over eligible finite entries; `ZscoreClip` clamps each z-score to `[-3.0, 3.0]`.
/// - `Rank`: ascending `f64::total_cmp` with average ranks for exact ties, mapped to
///   centered percentile `avg_rank / (k - 1) - 0.5` in `[-0.5, +0.5]` (`0.0` when `k == 1`).
pub fn transform_alpha(
    raw_sig: &[f64],
    eligible: &[bool],
    transform: AlphaTransform,
) -> Vec<f64>;

/// Compute per-asset effective upper weight bounds incorporating optional per-asset
/// `max_w_row` overrides and ADV liquidity caps `(adv_cap_frac * adv_eff) / aum.max(1.0)`
/// (using fallback `adv_eff = 500.0` when ADV is non-finite or `<= 0.0`).
pub fn effective_max_weights(
    n: usize,
    default_max_weight: f64,
    max_w_row: Option<&[f64]>,
    adv_row: Option<&[f64]>,
    aum: Option<f64>,
    adv_cap_frac: f64,
) -> Vec<f64>;
```

### 4.3 Disqualified Pinning & Unified Active/Pinned Subproblem Partitioning

```rust
/// Per-asset previous weight, box bounds, and tradability flags for disqualified pinning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AssetBoxInputs {
    pub h_prev: f64,
    pub min_weight: f64,
    pub max_weight: f64,
    pub can_buy: bool,
    pub can_sell: bool,
}

/// Compute the pinned target weight for a disqualified already-held asset outside the
/// active solver subproblem (replaces `research_opt::pinned_disqualified_weight` using
/// panic-free `numerics::safe_clamp`).
pub fn pinned_disqualified_weight(
    mode: PortfolioMode,
    policy: DisqualifiedPolicy,
    asset: AssetBoxInputs,
) -> f64;

/// Inputs to single-section active/pinned subproblem partitioning and box-bound construction.
pub struct SectionPrepInput<'a> {
    pub mode: PortfolioMode,
    pub disqualified_policy: DisqualifiedPolicy,
    pub alpha_transform: AlphaTransform,
    pub signal_row: &'a [f64],
    pub eligible: &'a [bool],
    pub h_prev: &'a [f64],
    pub min_weights: &'a [f64],
    pub max_weights: &'a [f64],
    pub can_buy: Option<&'a [bool]>,
    pub can_sell: Option<&'a [bool]>,
    /// Optional per-asset finite trailing return counts; when `Some`, disqualified held
    /// assets with `obs_counts[i] < min_cov_obs` are pinned outside the covariance subproblem.
    pub obs_counts: Option<&'a [usize]>,
    pub min_cov_obs: usize,
    /// When `true` (ERC / RiskBudget), all disqualified held assets are pinned;
    /// when `false` (KKT / QP), disqualified held assets with sufficient covariance history
    /// enter `act_idx` with disqualified box bounds.
    pub eligible_only_active: bool,
}

/// Prepared active-set solver arrays and pinned-asset accounting totals.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedSection {
    pub act_idx: Vec<usize>,
    pub alpha_act: Vec<f64>,
    pub hp_act: Vec<f64>,
    pub lb_act: Vec<f64>,
    pub ub_act: Vec<f64>,
    pub pinned_weights: Vec<f64>,
    pub pinned_sum: f64,
    pub pinned_gross: f64,
    pub pinned_l1_delta: f64,
}

/// Partition assets into active vs. pinned subsets, transform alpha, and construct exact
/// per-asset active box bounds `[lb_act, ub_act]` respecting tradability and hysteresis rules.
pub fn prepare_section(input: &SectionPrepInput<'_>) -> Result<PreparedSection, FeasibilityError>;
```

#### `pinned_disqualified_weight` & Active Box-Bound Truth Table

| Mode | Eligible? | Policy | `can_sell` / `can_buy` / `vol_ub` Condition | Pinned Weight | Active Box `(lo, hi)` |
|---|---|---|---|---|---|
| `LongOnly` | No | `ForceExit` | `can_sell == true` | `0.0` | `(0.0, 0.0)` |
| `LongOnly` | No | `ForceExit` | `can_sell == false` | `h_prev` | `(h_prev, h_prev)` |
| `LongOnly` | No | `Hold` | `!can_sell` | `h_prev` | `(h_prev, h_prev)` |
| `LongOnly` | No | `Hold` | `can_sell && vol_ub <= 1e-12` | `0.0` | `(0.0, 0.0)` |
| `LongOnly` | No | `Hold` | `can_sell && vol_ub > 1e-12 && !can_buy` | `h_prev` | `(min_w.max(0).min(h_prev), h_prev)` |
| `LongOnly` | No | `Hold` | `can_sell && vol_ub > 1e-12 && can_buy` | `h_prev.min(vol_ub).max(0.0)` | `hi = h_prev.min(vol_ub).max(0.0)`, `lo = min_w.max(0.0).min(hi)` |
| `LongOnly` | Yes | Any | General | N/A (active) | `lo = if !can_sell { h_prev } else { min_w.max(0.0) }`, `hi = if !can_buy { h_prev } else { vol_ub.max(lo) }`, `(lo, hi.max(lo))` |
| `MarketNeutral` / `Signed` | No | `ForceExit` | Clamped by `!can_sell && hp > 0 => max(hp)`, `!can_buy && hp >= 0 => min(hp)` | `target` clamped by tradability | `(lo_c.min(hi_c), hi_c.max(lo_c))` around `(0.0, 0.0)` |
| `MarketNeutral` / `Signed` | No | `Hold` | `c = safe_clamp(hp, min_w, vol_ub)` | `c` clamped by tradability | `c >= 0`: `(0.0.max(min_w).min(c), c)`; `c < 0`: `(c, 0.0.min(vol_ub).max(c))`, then tradability clamp |
| `MarketNeutral` / `Signed` | Yes | Any | General | N/A (active) | `(min_w, vol_ub)` with tradability clamp, ensuring `lo <= hi` |

### 4.4 Turnover Feasibility Floor, Causal Drift, Off-Rebalance Hard Exits & Rebalance Hysteresis

```rust
/// Minimum mathematically achievable 1-way turnover required to satisfy the active box
/// bounds `[lb_act, ub_act]` and net exposure target (`target_sum_sub` or `net_bounds_sub`).
///
/// Formula: `0.5 * (sum_k |safe_clamp(hp_act[k], lb_act[k], ub_act[k]) - hp_act[k]| + net_shift)`.
pub fn min_feasible_turnover(
    hp_act: &[f64],
    lb_act: &[f64],
    ub_act: &[f64],
    target_sum_sub: Option<f64>,
    net_bounds_sub: Option<(f64, f64)>,
) -> f64;

/// Adjust `max_turnover_1way` for cold-start long-only deployment (`cur_invested <= 1e-9 && eff_target_sum > 1e-9` => `None`)
/// or unavoidable box-clamp/exposure shifts (`min_feasible_to > cap` => `Some(min_feasible_to + 1e-4)`).
pub fn adjust_turnover_cap_for_feasibility(
    mode: PortfolioMode,
    cur_invested: f64,
    eff_target_sum: f64,
    base_cap: Option<f64>,
    min_feasible_to: f64,
) -> Option<f64>;

/// Strictly causal single-session portfolio weight drift using prior-session realized returns.
///
/// For `PortfolioMode::LongOnly` with `Some(prev_returns)` of matching length:
/// `w_drift[i] = h_prev[i] * (1 + r_eff[i]) / (1 + sum_j h_prev[j] * r_eff[j])`
/// where non-finite returns default to `0.0` and denominator `<= 1e-6` or non-finite leaves `h_prev` unchanged.
/// For `MarketNeutral | Signed` or `None`, returns `h_prev.to_vec()`.
pub fn drift_weights_causal(
    h_prev: &[f64],
    prev_returns: Option<&[f64]>,
    mode: PortfolioMode,
) -> Vec<f64>;

/// Apply mandatory off-rebalance hard exits to carried weights:
/// zeros any position `|w[i]| > 1e-12` that is sellable (`can_sell[i] == true` or `None`)
/// whenever `max_weights[i] <= 1e-12` OR (`mask_row[i] == false && policy == DisqualifiedPolicy::ForceExit`).
/// Returns `(updated_weights, any_changed)`.
pub fn apply_off_rebalance_hard_exits(
    h_prev: &[f64],
    max_weights: &[f64],
    mask_row: Option<&[bool]>,
    policy: DisqualifiedPolicy,
    can_sell: Option<&[bool]>,
) -> (Vec<f64>, bool);

/// Inputs to drift-band / eligibility-change / max-hold-days rebalance hysteresis check.
pub struct RebalanceHysteresisInput<'a> {
    pub candidate_weights: &'a [f64],
    pub reference_weights: &'a [f64],
    pub has_rebalanced: bool,
    pub prev_eligible: &'a [bool],
    pub cur_eligible: &'a [bool],
    pub drift_band: Option<f64>,
    pub max_hold_days: Option<usize>,
    pub days_since_rebalance: usize,
}

/// Decide whether a cadence day triggers an actual rebalance:
/// returns `true` iff `!has_rebalanced || (prev_eligible != cur_eligible) || (max_abs_diff >= drift_band) || (days_since_rebalance >= max_hold_days)`.
pub fn should_rebalance_hysteresis(input: &RebalanceHysteresisInput<'_>) -> bool;
```

### 4.5 Concrete Production Callers (`prep`)

| Symbol | Concrete Production Callers Replaced in Stage 2 |
|---|---|
| `PortfolioMode` (`parse`, `as_str`) | `crates/alfars-lab/src/research_opt.rs:78,253,2010,2060,2271,2347,2367,2816,3093,3154`, `crates/alfars-lab/src/live_predict.rs:23,314,329,366,561,597,648,665`, `crates/alfars-lab/src/pipeline_runner.rs:67`, `crates/alfars-py/src/opt_spec.rs:149,701,961` |
| `AlphaTransform` (`parse`, `as_str`) | `crates/alfars-lab/src/research_opt.rs:108,255,353,2259`, `crates/alfars-lab/src/live_predict.rs:584`, `crates/alfars-py/src/opt_spec.rs:150,705,963` |
| `transform_alpha` | `crates/alfars-book/src/prep.rs` (`prepare_section`), `crates/alfars-lab/src/research_opt.rs:2259`, `crates/alfars-lab/src/live_predict.rs:584` |
| `DisqualifiedPolicy` (`parse`, `as_str`) | `crates/alfars-lab/src/research_opt.rs:224,330,401,2872`, `crates/alfars-lab/src/live_predict.rs:23,242`, `crates/alfars-lab/src/pipeline_runner.rs:67,2227,4716,4724,5104`, `crates/alfars-py/src/opt_spec.rs:154,902,1048` |
| `effective_max_weights` | `crates/alfars-lab/src/research_opt.rs:2018-2044,2851-2869`, `crates/alfars-lab/src/live_predict.rs:98-126,221` |
| `AssetBoxInputs` & `pinned_disqualified_weight` | `crates/alfars-book/src/prep.rs` (`prepare_section`), `crates/alfars-lab/src/research_opt.rs:2090,2234`, `crates/alfars-lab/src/live_predict.rs:365,560` |
| `SectionPrepInput`, `PreparedSection`, `prepare_section` | `crates/alfars-lab/src/research_opt.rs:2082-2102,2218-2330`, `crates/alfars-lab/src/live_predict.rs:351-377,538-641` |
| `min_feasible_turnover` & `adjust_turnover_cap_for_feasibility` | `crates/alfars-lab/src/research_opt.rs:2367-2394`, `crates/alfars-lab/src/live_predict.rs:665-692` |
| `drift_weights_causal` | `crates/alfars-lab/src/research_opt.rs:2997,3015` |
| `apply_off_rebalance_hard_exits` | `crates/alfars-lab/src/research_opt.rs:3002,3021,3067,3293,3365`, `crates/alfars-lab/src/live_predict.rs:232-247` |
| `RebalanceHysteresisInput` & `should_rebalance_hysteresis` | `crates/alfars-lab/src/research_opt.rs:3046-3060,3339-3351` |

---

## 5. `heuristic` — Lightweight Heuristic Single-Book Allocation

Absorbed in **Stage 2 (`Replace-Don't-Append`)** from `crates/alfars-lab/src/t2_weights.rs:501-515, 2242-2521, 3953-3964`, giving `alfars-book` authoritative ownership of rule-based Top-K (with `top_hold` hysteresis and fallback sleeve) and cross-sectional rank-centered `+1/-1` dollar-neutral weight construction with **zero Clarabel and zero risk-model overhead**.

### 5.1 Public Types & Functions

```rust
/// Configuration for lightweight deterministic heuristic single-book allocation.
#[derive(Debug, Clone, PartialEq)]
pub struct SignalAllocation {
    /// `Some(k)` => long-only equal-weight Top-K; `None` => cross-sectional rank-centered `+1/-1`.
    pub top_k: Option<usize>,
    /// Optional hysteresis retention buffer (`top_hold >= top_k`): retain previously held
    /// eligible non-fallback names ranked `<= top_hold` before filling remaining Top-K slots.
    pub top_hold: Option<usize>,
    /// Periodic rebalance cadence in active sessions (`>= 1`; `1` = every active session).
    pub rebalance_every: usize,
    /// Minimum leading zero-weight rows (always clamped to `>= 1` for 1-session execution lag).
    pub warmup: usize,
    /// Optional strict score floor (`value > floor`) for Top-K eligibility.
    pub min_score: Option<f64>,
    /// Optional defensive symbol receiving unfilled Top-K weight mass (`1.0 - sum_selected`).
    pub fallback: Option<String>,
}

/// Borrowed 2D `(n_dates × n_assets)` signal matrix view for heuristic weight construction.
///
/// Grouping axes into a view struct avoids redundant `(n_dates, n_assets)` integer arguments
/// and eliminates baseline `#[allow(clippy::too_many_arguments)]` (`t2_weights.rs:2256,2280`).
pub struct SignalMatrixView<'a> {
    pub dates: &'a [TradingDate],
    pub values: &'a [f64],
    pub valid_mask: &'a [bool],
    pub symbols: &'a [String],
}

/// Output of heuristic single-book weight construction.
#[derive(Debug, Clone, PartialEq)]
pub struct HeuristicWeights {
    /// Row-major `n_dates × n_assets` target weights (rows `0..warmup.max(1)` exact `0.0`).
    pub weights: Vec<f64>,
    /// Length-`n_dates` off-cadence / no-signal carry-forward skip mask.
    pub skip_rebalance: Vec<bool>,
}

/// Deterministic FNV-1a + splitmix64 hash over `(date_days, symbol)` used to break exact
/// cross-sectional ties without alphabetical ticker-prefix bias (CR-205).
pub fn tie_break_hash(date_days: u32, symbol: &str) -> u64;

/// Convert a 1-session-lagged cross-sectional signal matrix into canonical execution weights
/// and off-cadence skip flags, optionally filtering out unpriceable `(close, exec)` cells.
///
/// Replaces baseline `t2_weights::{signal_to_weights, signal_to_weights_with_prices,
/// signal_to_weights_with_prices_and_skip}` with one unified caller-backed entry point.
pub fn signal_to_weights(
    input: &SignalMatrixView<'_>,
    alloc: &SignalAllocation,
    price_filter: Option<(&[f64], &[f64])>,
) -> Result<HeuristicWeights, FeasibilityError>;
```

### 5.2 Behavioral Contract, Edge Cases & Consolidation Note

- **Consolidation of 3 Baseline Wrappers**: In baseline `crates/alfars-lab/src/t2_weights.rs`, `signal_to_weights_with_prices_and_skip` (`t2_weights.rs:2281`) is the sole production entry point (`run_signal_backtest` at `t2_weights.rs:3119`), whereas `signal_to_weights` (`t2_weights.rs:2242`) and `signal_to_weights_with_prices` (`t2_weights.rs:2257`) have **0 production callers** (only unit test `t2_weights.rs:6739`). Collapsing all three into `heuristic::signal_to_weights(&SignalMatrixView, &SignalAllocation, Option<(&[f64], &[f64])>) -> Result<HeuristicWeights, FeasibilityError>` satisfies Caller-First Spec discipline and removes 2 bare `#[allow(clippy::too_many_arguments)]`.
- **Preconditions (`FeasibilityError::Declaration`)**:
  - `n_dates = input.dates.len() >= 2`, `n_assets = input.symbols.len() >= 1`, `n_dates.checked_mul(n_assets) == Some(cells)`, `input.values.len() == cells`, `input.valid_mask.len() == cells`.
  - When `price_filter == Some((close, exec))`: `close.len() == cells && exec.len() == cells` (checked up front; never panics on slice indexing).
  - `alloc.rebalance_every >= 1`.
  - If `alloc.top_k == Some(0)` → error.
  - If `alloc.top_hold.is_some()`: requires `alloc.top_k == Some(k)` with `top_hold >= k`.
  - If `alloc.fallback == Some(code)`: `code.trim()` must exist in `input.symbols`.
  - Each active `dates[t]` must convert cleanly to civil `alfars_core::time::Date`.
- **Row-by-Row Semantics**:
  - Rows `0..alloc.warmup.max(1)` stay exact `0.0` with `skip_rebalance[t] = false`.
  - If no asset on row `t` satisfies `valid_mask && finite && price_ok`, carry forward `prev_target` (if any) with `skip_rebalance[t] = true` and increment `active_day`.
  - On non-rebalance days (`prev_target.is_some() && !active_day.is_multiple_of(alloc.rebalance_every)`), carry forward `prev_target` with `skip_rebalance[t] = true` and increment `active_day`.
  - **Top-K Mode (`alloc.top_k == Some(k)`)**:
    - Filters eligible priceable assets (`min_score` strictly `value > floor`; excludes `fallback` from competing when `min_score.is_some()`), canonicalizes `-0.0` to `+0.0`, sorts descending by value with tie-breaker `tie_break_hash(day_days, sym)` then `sym`.
    - When `top_hold` and `prev_target` are present: retains up to `k` previously held non-fallback names with 1-based rank `<= top_hold`, then fills remaining slots from highest-ranked eligible names.
    - Slot weight is `1.0 / k` when `fallback.is_some()`, else `1.0 / selected.len()`. Remaining weight `rem = 1.0 - sum(target)` (`rem > 1e-12`) allocates to `fallback`.
  - **Rank-Centered Dollar-Neutral Mode (`alloc.top_k == None`)**:
    - Requires `>= 2` eligible finite priceable assets with `max_v > min_v`; otherwise row remains exact `0.0` (AF-121 zero-dispersion flat day) and `prev_target` resets to zeros.
    - Sorts ascending with `tie_break_hash(day_days, sym)` tie-breaking, computes centered rank `r - (m - 1) / 2`, and normalizes positive ranks to `+1.0` sum and negative ranks to `-1.0` sum.

### 5.3 Concrete Production Callers (`heuristic`)

| Symbol | Concrete Production Callers Replaced in Stage 2 |
|---|---|
| `SignalAllocation` | `crates/alfars-lab/src/t2_weights.rs:501,3089`, `crates/alfars-lab/src/pipeline_runner.rs:79,7000`, `crates/alfars-py/src/lab_backtest.rs:447` |
| `SignalMatrixView`, `HeuristicWeights`, `signal_to_weights` | `crates/alfars-lab/src/t2_weights.rs:3119` (`run_signal_backtest`, invoked from `crates/alfars-lab/src/pipeline_runner.rs:7046` and `crates/alfars-py/src/lab_backtest.rs:447`) |
| `tie_break_hash` | `crates/alfars-book/src/heuristic.rs` (Top-K & rank-centered sorting), `crates/alfars-lab/src/t2_weights.rs:4116` (`build_quantile_assignment`) |

---

## 6. Future Extensions (Do Not Implement Yet)

- **Multi-Currency Book Metadata (`Book.base_currency`)**: Storing explicit reporting currency metadata on `Book` is deferred until cross-currency multi-sleeve portfolio accounting in `alfars-portfolio` consumes currency-tagged books.
- **L0 Cross-Sibling Lift of `project_box_simplex`**: Sharing box-simplex projection across L2 siblings (`alfars-strat` retains its 50-LOC `pub(crate)` helper) is explicitly deferred per ADR-013 so L0 crates remain minimal.
- **Score-Weighted / Inverse-Volatility Heuristic Allocators**: Adding non-equal-weight heuristic modes beyond Top-K and rank-centered `+1/-1` is deferred until a concrete research or Python surface caller requires them (dead baseline `signal_proportional_weights` and `volatility_inverse_weights` are deleted directly in Stage 1a).
