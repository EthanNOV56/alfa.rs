# `alfars-risk::{error, cov}` Specification

> Layer: **L2 Pure-Compute Risk Modeling Plane (`alfars-risk` Foundation & Covariance)** · Architecture: [alfars-risk.md](../../../architecture/modules/l2/alfars-risk.md) · Governing ADR: [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md)

This specification defines the public contracts for the zero-internal-dependency error leaf (`error`), the ex-ante covariance modeling domain (`cov::{dense, compact, masked}`), the unified read-only covariance dispatch view (`CovarianceRef<'a>`), risk-owned Ledoit-Wolf workspace sizing helpers, the L0a canonical hashing contract, and the Stage 1a zero-caller direct-deletion manifest.

## Compliance Baseline

- **Strict Acyclic Foundation DAG**: `error` has **0 internal dependencies**; `cov` → `{error, spectral}` only. Zero `core → legacy` back-edges exist, and `cov` is strictly orthogonal to both `attribution` and `styles` (`cov ⊥ attribution`, `cov ⊥ styles`).
- **Complete Zero-L1 Exit & 4-Dep Core**: Neither `error` nor `cov` may import `alfars-data`, `alfars-persistence`, `ndarray`, `chrono`, `sha2`, or `serde_json`. Market return matrices cross from L1/L3 strictly via L0b `alfars_contracts::market::data_views::DailyReturnView` or borrowed `&[f64]` slices.
- **Unified $O(TN)$ Ledoit-Wolf Numerics**: Dense (`ledoit_wolf_from_view`) and compact (`compact_ledoit_wolf_from_view`) Ledoit-Wolf estimators share the exact $O(TN)$ row-norm algebraic identity $\sum_t (\sum_i x_{ti}^2)^2$ for `beta_raw` (eliminating the baseline $O(TN^2)$ triple loop in `style_neutral_risk.rs:1081-1088`).
- **Caller-First Public Surface**: Every retained or newly introduced `pub` struct, enum, method, or free function cites concrete production callers (`crate/file:line`) targeted in ADR-012 Stages 1a–3. Zero-caller control-plane shells and dead helpers are deleted directly.
- **Safety & Hygiene**: `#![forbid(unsafe_code)]`, 7/7 `[strict_lint_ratchet]` (`unreachable_pub`, `unused_crate_dependencies`, `clippy::expect_used`, `clippy::print_stdout`, `clippy::print_stderr`, `clippy::unused_self`, `clippy::allow_attributes_without_reason`), zero production `.unwrap()` / `.expect()`, Rust 2024 module layout (`0` `mod.rs`, `0` `pub use *`, `0` `#[path]`).

---

## 1. `error` — Pruned Pure-Compute Error Leaf

`error` (`crates/alfars-risk/src/error.rs`) is a **0-internal-dependency leaf** depending solely on `std::fmt` and `std::error::Error`. Pruning `UnknownModel(RiskModelId)` and `NoCoverage { model, at }` permanently severs the baseline `error <-> model` cycle and removes `alfars_core::time::Timestamp` from `error`.

### 1.1 `RiskError`

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RiskError {
    /// Caller-supplied dimensions, axes, parameters, fingerprints, or budget caps are invalid.
    InvalidInput(String),
    /// A numerical kernel encountered non-finite intermediates, singular/non-PSD failure,
    /// or a broken postcondition during computation.
    ComputationFailed(String),
}

impl std::fmt::Display for RiskError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(detail) => write!(f, "invalid risk input: {detail}"),
            Self::ComputationFailed(detail) => write!(f, "risk computation failed: {detail}"),
        }
    }
}

impl std::error::Error for RiskError {}
```

#### Variant Caller Audit & Pruning Disposition

| Variant | Disposition | Concrete Production Callers | Notes |
|---|---|---|---|
| `InvalidInput(String)` | **Retain** | `alfars-risk/src/{cov, spectral, attribution, styles}`, `alfars-book/src/controls.rs:74,173`, `alfars-lab/src/{daily_styles.rs:6,48,80,145,200, opt_run.rs:1685,1751,1754, research_opt.rs:1782,1787,1801,1813, controlled_opt_full_period.rs:498,506,536,560, controlled_opt_stream.rs:56,101}` | Maps to `PyValueError` at the Python boundary (Stage 3 `estimate_covariance`, `DailyStyleDeclaration`, `LedoitWolfDeclaration`). |
| `ComputationFailed(String)` | **Retain** | `alfars-risk/src/{cov, spectral, attribution}` (non-finite covariance/variance/eigenvalues, non-positive Ledoit-Wolf `delta`, materially negative portfolio variance), propagated through the same `Result<_, RiskError>` consumers | Maps to `PyRuntimeError` at the Python boundary. |
| `UnregisteredModel` | **Delete (Stage 1a)** | **0 callers** (`crates/alfars-risk/src/error.rs:7`) | Dead registry variant. |
| `ApprovalRequired` | **Delete (Stage 1a)** | Only in deleted `RiskController::request_param_change` (`crates/alfars-risk/src/lib.rs:211,214,219`) | Deleted with `RiskController`. |
| `UnknownModel(RiskModelId)` | **Delete (Stage 1a)** | Only in deleted `RiskService::{covariance, exposure}` (`crates/alfars-risk/src/service.rs:44,57`) | Severs baseline `error <-> model` cycle. |
| `NoCoverage { model, at }` | **Delete (Stage 1a)** | **0 callers** (`crates/alfars-risk/src/error.rs:10-13`) | Severs baseline `error -> model` and `error -> Timestamp` edges. |
| `PriceUnavailable { reason }` | **Delete (Stage 1a)** | **0 callers** (`crates/alfars-risk/src/error.rs:14-16`) | Dead market-feed variant. |

---

## 2. `cov` Core Types, Views & Unified Dispatch

`cov` (`crates/alfars-risk/src/cov.rs`) defines core covariance identity, validated dense storage, sealed dense/compact covariance views, unified read-only dispatch (`CovarianceRef<'a>`), and workspace sizing helpers, delegating dense estimators to `cov::dense`, compact estimation to `cov::compact`, and masked-window estimation to `cov::masked`.

### 2.1 `RiskModelId`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct RiskModelId(pub u64);

impl RiskModelId {
    pub const fn new(v: u64) -> Self {
        Self(v)
    }
}
```

- **Why Core `cov` (Not `legacy::book_compat`)**: Core `CovarianceView` carries `pub model: RiskModelId`. Keeping `RiskModelId` in core `cov` guarantees zero `core → legacy` back-edges; `legacy::book_compat::{Exposure, RiskAssessment}` import `RiskModelId` one-way from `crate::cov`.
- **Concrete Production Callers**:
  - `crates/alfars-risk/src/cov.rs` (`CovarianceView.model`, `ledoit_wolf_from_view`)
  - `crates/alfars-risk/src/legacy/book_compat.rs` (`Exposure.model`, `RiskAssessment.model`)
  - `crates/alfars-book/src/{lib.rs:69,558, error.rs:6,24, risk_model.rs:3,8, constraints.rs:141}`
  - `crates/alfars-diag/src/lib.rs:41,75,650,1333` (`DiagEngine::risk_series`, `register_risk_series`, `risk_model_cmp`, `RiskModelCmpReport`)
  - `crates/alfars-lab/src/scheduler.rs:1103` (migrated from `alfars_risk::model::RiskModelId` to `alfars_risk::RiskModelId`)

### 2.2 Validated Row-Major `CovarianceMatrix` (Replacing `ndarray::Array2`)

```rust
/// Validated square `dim × dim` row-major covariance matrix (`data.len() == dim * dim`).
#[derive(Debug, Clone, PartialEq)]
pub struct CovarianceMatrix {
    dim: usize,
    data: Vec<f64>,
}

impl CovarianceMatrix {
    /// Construct a validated square `dim × dim` row-major covariance matrix.
    ///
    /// Rejects shape overflow, `data.len() != dim * dim`, or any non-finite entry.
    pub fn try_new(dim: usize, data: Vec<f64>) -> Result<Self, RiskError>;

    /// Matrix dimension `N` (matrix is `N × N`).
    pub const fn dim(&self) -> usize;

    /// Borrow the flat row-major `N × N` storage slice (`entry(i, j) == slice[i * dim + j]`).
    pub fn as_slice(&self) -> &[f64];

    /// Checked element lookup at `(i, j)`; returns `None` if `i >= dim` or `j >= dim`.
    pub fn get(&self, i: usize, j: usize) -> Option<f64>;
}
```

#### Behavioral Contract & Migration Invariants
- **No `ndarray` Dependency**: Deletes `CovarianceMatrix::new(ndarray::Array2<f64>)`, `CovarianceMatrix::matrix(&self) -> ndarray::Array2<f64>` (which carried a production `.expect("square covariance data")` at baseline `model.rs:35`), and panicking `at(i, j)` (`model.rs:37-39`), enabling complete removal of `ndarray` from `crates/alfars-risk/Cargo.toml`.
- **`try_new(dim, data)` Preconditions**:
  - `let expected = dim.checked_mul(dim).ok_or_else(|| RiskError::InvalidInput(...))?;`
  - `data.len() == expected`, else `Err(RiskError::InvalidInput(...))`.
  - All entries `v.is_finite()`, else `Err(RiskError::InvalidInput(...))`.
  - `dim == 0` with empty `data` is permitted by `try_new(0, vec![])` (for JSON round-trip callers like `alfars-lab/src/scheduler.rs:1109`); `CovarianceView::validate_owner()` enforces `n > 0`.
- **Concrete Production Callers**:
  - `try_new`: `crates/alfars-risk/src/cov/dense.rs` (`ledoit_wolf_from_view`), `crates/alfars-lab/src/scheduler.rs:1113` (replacing `CovarianceMatrix::new(Array2::from_shape_vec(...))`)
  - `dim`: `crates/alfars-risk/src/cov.rs` (`CovarianceView::validate_owner`), `crates/alfars-book/src/benchmark_neutral_qp.rs:1074`, `crates/alfars-book/src/solver.rs:519`
  - `as_slice`: `crates/alfars-risk/src/cov.rs` (`CovarianceView::computed_owner_fingerprint`, `validate_owner`, `CovarianceRef::quadratic`), `crates/alfars-book/src/solver.rs:519` (replacing `view.covariance.matrix()`), `crates/alfars-book/src/benchmark_neutral_qp.rs:1075-1080`
  - `get`: `crates/alfars-book/src/benchmark_neutral_qp.rs:1169,1390`, `crates/alfars-book/src/controls.rs:188,192,507,523` (replacing panicking `.at(i, j)`)

### 2.3 `LedoitWolfDeclaration`

```rust
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LedoitWolfDeclaration {
    pub lookback_sessions: usize,
    pub minimum_observations: usize,
}

impl LedoitWolfDeclaration {
    /// Validate that `minimum_observations >= 2` and `lookback_sessions >= minimum_observations`.
    pub fn validate(&self) -> Result<(), RiskError>;
}
```

- **Validation Truth Table**:
  - `minimum_observations < 2` → `Err(RiskError::InvalidInput(...))`
  - `lookback_sessions < minimum_observations` → `Err(RiskError::InvalidInput(...))`
  - Otherwise → `Ok(())`.
- **Concrete Production Callers**:
  - `crates/alfars-risk/src/cov/{dense.rs, compact.rs}` (`ledoit_wolf_from_view`, `compact_ledoit_wolf_from_view`, `CovarianceView::validate_owner`, `CompactCovarianceView::validate_owner`)
  - `crates/alfars-book/src/benchmark_neutral_qp.rs:128,206-212` (`OptRunRequest.covariance`, `OptRunRequest::validate`)
  - `crates/alfars-lab/src/{opt_run.rs:1570-1571,1684, scheduler.rs:1119, controlled_opt_full_period.rs:552, controlled_opt_stream.rs:49,93}`
  - `crates/alfars-py/src/opt.rs:130,136` (`PyLedoitWolfDeclaration::new` calls `validate()` in Stage 3, mapping `RiskError::InvalidInput` to `PyValueError`)

### 2.4 `CovarianceView`

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct CovarianceView {
    pub model: RiskModelId,
    pub at: Timestamp,
    pub covariance: CovarianceMatrix,
    pub version: String,
    pub asset_keys: Vec<u64>,
    pub declaration: LedoitWolfDeclaration,
    pub input_fingerprint: String,
    pub shrinkage: f64,
    pub producer_code_hash: String,
}

impl CovarianceView {
    /// Recompute the owner SHA-256 fingerprint and verify all structural and cryptographic invariants.
    pub fn validate_owner(&self) -> Result<(), RiskError>;
}
```

#### `validate_owner` Exact Contract
Returns `Err(RiskError::InvalidInput("covariance owner is incomplete or its fingerprint changed"))` if **any** condition fails:
1. `asset_keys.is_empty()` or `covariance.dim() != asset_keys.len()` or `covariance.as_slice().len() != n * n`
2. Any entry of `covariance.as_slice()` is non-finite
3. `declaration.validate()` fails (`minimum_observations < 2` or `lookback_sessions < minimum_observations`)
4. `input_fingerprint.is_empty()` or `producer_code_hash.is_empty()`
5. `!shrinkage.is_finite()` or `!(0.0..=1.0).contains(&shrinkage)`
6. `version != computed_owner_fingerprint()` (see §5 L0a Hashing Contract)
7. First 16 lowercase hex chars of `version` parsed as big-endian `u64` (`RiskModelId::new(...)`) differs from `self.model`.

- **Concrete Production Callers**:
  - `crates/alfars-book/src/{lib.rs:69,213, solver.rs:9,508, benchmark_neutral_qp.rs:16,1067, controls.rs:10,37}`
  - `crates/alfars-lab/src/{opt_run.rs:1393,1422,1451,1683,1819, scheduler.rs:1110, controlled_opt_stream.rs:26}`
  - `validate_owner`: `crates/alfars-risk/src/cov/dense.rs` (`ledoit_wolf_from_view`), `crates/alfars-risk/src/cov.rs` (`CovarianceRef::validate_owner` → `crates/alfars-book/src/controls.rs:172`)

### 2.5 `CompactCovarianceView`

```rust
/// Factorized Ledoit-Wolf covariance representation:
/// `Sigma = scale * X_c^T X_c + diagonal * I`, where `X_c` is the `(T × N)` row-major centered return matrix,
/// `scale = (1 - shrinkage) / T`, and `diagonal = shrinkage * target`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactCovarianceView { /* crate-private sealed fields */ }

impl CompactCovarianceView {
    pub fn at(&self) -> Timestamp;
    pub fn asset_keys(&self) -> &[u64];
    pub fn version(&self) -> &str;
    pub fn input_fingerprint(&self) -> &str;
    pub fn centered(&self) -> &[f64];
    pub fn rows(&self) -> usize;
    pub fn scale(&self) -> f64;
    pub fn diagonal(&self) -> f64;
    pub fn validate_owner(&self) -> Result<(), RiskError>;
    pub fn logical_owner_bytes(&self) -> Result<usize, RiskError>;
    pub fn quadratic(&self, values: &[f64]) -> Result<f64, RiskError>;
}
```

#### Behavioral Contract & Edge Conditions
- **`validate_owner`**: Rejects empty or non-strictly-increasing `asset_keys`, invalid `declaration`, `rows < minimum_observations`, `rows > lookback_sessions`, `asset_keys.len().checked_mul(rows) != Some(centered.len())`, non-finite `centered`/`shrinkage`/`target`/`scale()`/`diagonal()`, `shrinkage ∉ [0, 1]`, `target < 0`, empty `input_fingerprint`/`producer`, or `version != fingerprint()`.
- **`logical_owner_bytes`**: Checked sum `(centered.len() + asset_keys.len()) * 8 + size_of::<Self>() + input_fingerprint.len() + producer.len() + version.len()`; returns `Err(RiskError::InvalidInput)` on `usize` overflow.
- **`quadratic(values)`**: Computes exact $v^\top \Sigma v = \text{scale} \sum_{t=0}^{T-1} (x_t^\top v)^2 + \text{diagonal} \sum_{i=0}^{N-1} v_i^2$ in $O(TN)$ time without forming an $N \times N$ matrix. Rejects `values.len() != asset_keys.len()` or non-finite `values` with `RiskError::InvalidInput`, and non-finite result with `RiskError::ComputationFailed`.
- **Concrete Production Callers**:
  - `at`: `crates/alfars-book/src/controls_projected.rs:104`, `crates/alfars-risk/src/cov.rs` (`CovarianceRef::at` → `controls.rs:176`)
  - `asset_keys`: `crates/alfars-book/src/controls_compact.rs:68`, `crates/alfars-book/src/controls_projected.rs:108`, `crates/alfars-risk/src/cov.rs` (`CovarianceRef::asset_keys` → `controls.rs:154`)
  - `version`: `crates/alfars-lab/src/controlled_opt_full_period.rs:629`, `crates/alfars-lab/src/controlled_opt_stream.rs:81`
  - `input_fingerprint`: `crates/alfars-book/src/controls_projected.rs:106`, `crates/alfars-lab/src/controlled_opt_stream.rs:102`
  - `centered`: `crates/alfars-book/src/controls.rs:533,587`, `crates/alfars-book/src/controls_projected.rs:294,358`
  - `rows`: `crates/alfars-book/src/controls.rs:474`, `crates/alfars-book/src/controls_compact.rs:69`, `crates/alfars-book/src/controls_projected.rs:81,107,247`
  - `scale` & `diagonal`: `crates/alfars-book/src/controls.rs:495,497,525`, `crates/alfars-book/src/controls_projected.rs:277,279,287`
  - `validate_owner`: `crates/alfars-book/src/controls_projected.rs:126`, `crates/alfars-risk/src/cov.rs` (`CovarianceRef::validate_owner` → `controls.rs:172`)
  - `logical_owner_bytes`: `crates/alfars-book/src/controls_compact.rs:82`, `crates/alfars-book/src/controls_projected.rs:76`, `crates/alfars-lab/src/controlled_opt_stream.rs:87`
  - `quadratic`: `crates/alfars-book/src/controls_projected.rs:538`, `crates/alfars-risk/src/cov.rs` (`CovarianceRef::quadratic` → `controls.rs:870-889`)

### 2.6 Unified `CovarianceRef<'a>` (Replacing `alfars-book/src/controls.rs::ControlCovariance`)

```rust
/// Borrowed read-only handle over either a dense `CovarianceView` or a factorized `CompactCovarianceView`.
#[derive(Debug, Clone, Copy)]
pub enum CovarianceRef<'a> {
    Dense(&'a CovarianceView),
    Compact(&'a CompactCovarianceView),
}

impl<'a> CovarianceRef<'a> {
    pub fn asset_keys(&self) -> &[u64];
    pub fn at(&self) -> Timestamp;
    pub fn validate_owner(&self) -> Result<(), RiskError>;
    /// Evaluate exact portfolio variance `values^T Sigma values` in O(N^2) (Dense) or O(T*N) (Compact).
    pub fn quadratic(&self, values: &[f64]) -> Result<f64, RiskError>;
}
```

- **Replace-Don't-Append (Stage 2)**: Deletes private `enum ControlCovariance<'a>` (`crates/alfars-book/src/controls.rs:53-80`) and the duplicated dense quadratic nested loop (`controls.rs:870-889`), replacing both with `alfars_risk::CovarianceRef<'a>`.
- **`quadratic` Behavior**:
  - `CovarianceRef::Compact(c)` delegates directly to `c.quadratic(values)`.
  - `CovarianceRef::Dense(d)` validates `values.len() == d.covariance.dim()` and all `values` finite (else `RiskError::InvalidInput`), computes $\sum_{i=0}^{n-1} v_i \sum_{j=0}^{n-1} \Sigma_{ij} v_j$ directly over `d.covariance.as_slice()` (preserving `cov ⊥ attribution` DAG orthogonality), and rejects non-finite results with `RiskError::ComputationFailed`.
- **Concrete Production Callers**:
  - `crates/alfars-book/src/controls.rs:86,98,154,172,176,186,343,395,501,521,870-889` (`ControlInput.covariance`, `validate`, `solve_controls`, `weight_report`).

### 2.7 Risk-Owned Workspace Sizing Helpers

```rust
/// Conservative checked byte bound for dense Ledoit-Wolf numerical workspace
/// (`(n_sessions * n_assets + 3 * n_assets^2 + 2 * n_assets) * size_of::<f64>()`).
pub fn dense_lw_workspace_bytes(n_assets: usize, n_sessions: usize) -> Result<usize, RiskError>;

/// Conservative checked byte bound for compact Ledoit-Wolf numerical + owner struct workspace
/// (`(n_sessions * n_assets + 3 * n_assets) * size_of::<f64>() + size_of::<CompactCovarianceView>() + 512`).
pub fn compact_lw_workspace_bytes(n_assets: usize, n_sessions: usize) -> Result<usize, RiskError>;
```

- **Bit-Exact Fingerprint Preservation**:
  - `dense_lw_workspace_bytes(n, sessions)` reproduces the exact formula at `crates/alfars-book/src/benchmark_neutral_qp.rs:743-760` (`(sessions * n + 3 * n * n + 2 * n) * 8`), preserving `OptResourcePlan::risk_workspace_bytes` and `OptSolveEvidence::deterministic_fingerprint` (`benchmark_neutral_qp.rs:608`) bit-for-bit.
  - `compact_lw_workspace_bytes(n, sessions)` reproduces the exact formula at baseline `crates/alfars-risk/src/compact_covariance.rs:174-190` (`(sessions * n + 3 * n) * 8 + size_of::<CompactCovarianceView>() + 512`). `compact_ledoit_wolf_from_view` adds `input.logical_owner_bytes()` and `input.fingerprint().len()` to enforce `max_task_allocation_bytes`.
- **Overflow Contract**: Every multiplication and addition uses checked `usize` arithmetic, returning `Err(RiskError::InvalidInput("... overflow"))` on overflow (e.g., `n_assets == usize::MAX`).
- **Concrete Production Callers**:
  - `dense_lw_workspace_bytes`: `crates/alfars-book/src/benchmark_neutral_qp.rs:743-760` (`preflight_neutral_resource_plan`), `crates/alfars-lab/src/controlled_opt_stream.rs:197-210` (`covariance_workspace`)
  - `compact_lw_workspace_bytes`: `crates/alfars-risk/src/cov/compact.rs` (`compact_ledoit_wolf_from_view`), `crates/alfars-lab/src/controlled_opt_stream.rs:126-133` (`compact_covariance_workspace`)

---

## 3. Stateless Covariance Estimators (`cov::dense` & `cov::compact`)

All stateful `RiskService` covariance methods are dissolved in Stage 1a into pure stateless free functions.

### 3.1 Sealed-View Ledoit-Wolf Estimators (Unified $O(TN)$ Math)

```rust
/// Dense Ledoit-Wolf shrinkage covariance over a sealed L0b `DailyReturnView` (replaces `RiskService::ledoit_wolf_covariance`).
pub fn ledoit_wolf_from_view(
    declaration: &LedoitWolfDeclaration,
    input: &dyn DailyReturnView,
    as_of: Timestamp,
) -> Result<CovarianceView, RiskError>;

/// Factorized O(T*N) Ledoit-Wolf shrinkage covariance over a sealed L0b `DailyReturnView`
/// (replaces `RiskService::compact_ledoit_wolf_covariance`).
pub fn compact_ledoit_wolf_from_view(
    declaration: &LedoitWolfDeclaration,
    input: &dyn DailyReturnView,
    as_of: Timestamp,
    max_task_allocation_bytes: usize,
) -> Result<CompactCovarianceView, RiskError>;
```

#### Shared Preconditions & Unified $O(TN)$ Shrinkage Contract
1. **Input Validation** (fail-closed `RiskError::InvalidInput`):
   - `compact_ledoit_wolf_from_view` checks `compact_lw_workspace_bytes(n, t) + input.logical_owner_bytes() + input.fingerprint().len() <= max_task_allocation_bytes` **before** allocating any centered matrix.
   - `input.validate_owner()` must pass.
   - `declaration.validate()` must pass, and `declaration.lookback_sessions == input.lookback_sessions()`, `declaration.minimum_observations == input.minimum_observations()`.
   - `input.rebalance_at() == as_of`.
   - `n = input.asset_keys().len() >= 1`, `t = input.dates().len()` satisfies `minimum_observations <= t <= lookback_sessions`, `input.values().len() == n * t`, and all `input.values()` are finite.
2. **Exact Shared $O(TN)$ Shrinkage Math (Stage 2 Convergence)**:
   - Column-center returns: $X_c[t, i] = R[t, i] - \bar{r}_i$ where $\bar{r}_i = \frac{1}{T}\sum_{t=0}^{T-1} R[t, i]$.
   - Target scale: $\mu = \frac{1}{N} \operatorname{tr}(S) = \frac{1}{TN}\sum_{t,i} X_c[t, i]^2$.
   - Exact $O(TN)$ row-norm identity for $\beta_{\text{raw}}$:
     $$\beta_{\text{raw}} = \sum_{t=0}^{T-1} \left(\sum_{i=0}^{N-1} X_c[t, i]^2\right)^2$$
     (Algebraically identical to $\sum_{i,j,t} X_c[t,i]^2 X_c[t,j]^2$, reducing work from $O(TN^2)$ to $O(TN)$ and matching `compact_ledoit_wolf_from_view`.)
   - Squared Frobenius norm $\|S\|_F^2$ (`delta_raw`): computed from symmetric upper triangle in dense mode ($\sum_i S_{ii}^2 + 2\sum_{i<j} S_{ij}^2$) and via dual Gram matrix $\frac{1}{T^2}\|X_c X_c^\top\|_F^2$ in compact mode.
   - $\delta = (\delta_{\text{raw}} - 2\mu\operatorname{tr}(S) + N\mu^2)/N$, $\beta_{\text{cand}} = (\beta_{\text{raw}}/T - \delta_{\text{raw}}) / (TN)$, $\beta = \min(\max(\beta_{\text{cand}}, 0), \max(\delta, 0))$.
   - Degenerate branches: if $N = 1$ or $\beta = 0.0$ (including all-zero / constant return panels), `shrinkage = 0.0`; else if $\delta \le 0.0$ or non-finite, return `Err(RiskError::ComputationFailed(...))`; else `shrinkage = (beta / delta).clamp(0.0, 1.0)`.
   - Dense output: $\Sigma = (1 - \alpha) S + \alpha \mu I$, exact symmetric, checked via `CovarianceMatrix::try_new(n, covariance)?`, sealed with `CovarianceView::validate_owner()?`.
   - Compact output: stores `(centered, rows: t, shrinkage, target: mu)`, sealed with `CompactCovarianceView::validate_owner()?`.
   - **Dense/Compact Parity Guarantee**: For every valid `(declaration, input, as_of)`, expanding `CompactCovarianceView` via `scale * X_c^T X_c + diagonal * I` agrees with `ledoit_wolf_from_view` to `<= 1e-10` across all entries and shrinkage scalars.
3. **Concrete Production Callers**:
   - `ledoit_wolf_from_view`: `crates/alfars-lab/src/opt_run.rs:1683-1685` (update test source assertion at `opt_run.rs:2790` accordingly), `crates/alfars-lab/src/controlled_opt_stream.rs:47-56,247-256`, `crates/alfars-lab/src/controlled_opt.rs:110-119`, plus test callers in `crates/alfars-book/src/{controls.rs:956,1091,1190, controls_compact_tests.rs:35}`.
   - `compact_ledoit_wolf_from_view`: `crates/alfars-lab/src/controlled_opt_full_period.rs:550-560`, `crates/alfars-lab/src/controlled_opt_stream.rs:91-101`, `crates/alfars-lab/src/strat_opt_allocation_real.rs:358-368`, plus test callers in `crates/alfars-book/src/{controls_compact_tests.rs:38,260,392, controls_projected_tests.rs:90}`.

### 3.2 NaN-Safe Free Slice Estimators (`cov::dense`)

```rust
/// NaN-safe per-asset unbiased sample variance (`ddof = 1`) over finite column entries.
/// Never zero-fills missing observations; requires `count_i >= min_obs.max(2)` per asset.
pub fn diagonal_variance_masked(
    returns: &[f64],
    t_rows: usize,
    n_assets: usize,
    min_obs: usize,
) -> Result<Vec<f64>, RiskError>;

/// Pairwise-complete Ledoit-Wolf shrinkage covariance (`ddof = 1`) with symmetric PSD projection
/// via `spectral::project_psd_in_place` using floor `(1e-10 * mu).max(1e-12)`.
pub fn ledoit_wolf_pairwise_psd(
    returns: &[f64],
    t_rows: usize,
    n_assets: usize,
    min_obs: usize,
) -> Result<Vec<f64>, RiskError>;

/// Complete-case unbiased sample covariance (`ddof = 1`) over rows where all `n_assets` are finite,
/// strictly symmetrized (`cov[j*n + i] == cov[i*n + j]`).
pub fn sample_covariance_complete_case(
    returns: &[f64],
    t_rows: usize,
    n_assets: usize,
    min_obs: usize,
) -> Result<Vec<f64>, RiskError>;

/// Causal pairwise-complete EWMA covariance (`lambda = 2^(-1 / halflife)`) with variance-preserving
/// diagonal shrinkage `(1 - diag_shrink)` on off-diagonals and symmetric PSD projection via
/// `spectral::project_psd_in_place` using floor `(max_eig * 1e-12).max(1e-12)`.
pub fn ewma_covariance_pairwise_psd(
    obs_mat: &[f64],
    t: usize,
    n: usize,
    min_obs: usize,
    halflife: f64,
    diag_shrink: f64,
) -> Result<Vec<f64>, RiskError>;
```

#### Preconditions, Postconditions & Failure Modes
- **Common shape validation (`RiskError::InvalidInput`)**: `n_assets == 0`, `t_rows < eff_min` (where `eff_min = min_obs.max(2)` for the first three; `ewma_covariance_pairwise_psd` strictly requires `min_obs >= 2` and `t >= min_obs`), `t_rows * n_assets` overflow, or `returns.len() != t_rows * n_assets`.
- **`diagonal_variance_masked`**: Each column `j` must have `count_j >= min_obs.max(2)` finite observations; variance is `(ss / (count_j - 1)).max(0.0)`. Returns `Vec<f64>` of length `n_assets`.
- **`ledoit_wolf_pairwise_psd`**: Diagonal uses all finite entries in column `i` (`count_i >= min_obs.max(2)`, `ddof = 1`); off-diagonal `(i, j)` uses jointly finite dates (`ddof = 1`) when overlap `m_ij >= 2`, else `0.0`. Shrinks toward $\mu I$ ($\mu = \operatorname{tr}(S)/N$), then invokes `crate::spectral::project_psd_in_place(&mut covariance, n, (1e-10 * mu).max(1e-12), 0.0)?`. Postcondition: strictly symmetric, strictly positive definite, all entries finite.
- **`sample_covariance_complete_case`**: Filters to rows where all `n_assets` entries are finite (`m` complete rows); requires `m >= min_obs.max(2)`. Computes exact `ddof = 1` sample covariance matching `numpy.cov(X_complete, rowvar=False, ddof=1)` to `<= 1e-12`. Postcondition: exact bitwise symmetry, non-negative diagonal, all entries finite.
- **`ewma_covariance_pairwise_psd`**:
  - Rejects `!halflife.is_finite() || halflife <= 0.0`, `!diag_shrink.is_finite() || !(0.0..=1.0).contains(&diag_shrink)`, or `min_obs < 2` with `RiskError::InvalidInput`.
  - Chronological weights $w_s = \lambda^{t - 1 - s}$ ($\lambda = 2^{-1/\text{halflife}}$, $w_{t-1} = 1$).
  - Per-asset variance over finite column entries uses reliability-weighted unbiased denominator $w_1 - w_2 / w_1$, floored at `1e-12`.
  - Pairwise EWMA correlation over jointly finite rows (`overlap >= 2`, `s_ii > 1e-24 && s_jj > 1e-24`, clamped to `[-1, 1]`) recombined as `(1.0 - diag_shrink) * corr_ij * std_i * std_j` (preserving diagonal variances under arbitrary cross-asset variance ratios).
  - Invokes `crate::spectral::project_psd_in_place(&mut covariance, n, 1e-12, 1e-12)?`.
- **Concrete Production Callers**:
  - `crates/alfars-risk/src/cov/masked.rs` (`estimate_masked_covariance`, replacing direct calls at `crates/alfars-lab/src/research_opt.rs:28-29,1781,1786,1800,1805`)
  - `crates/alfars-py/src/opt.rs` (Stage 3 `estimate_covariance` Python helper)

---

## 4. `cov::masked` — Masked-Window Slicing & Unified Estimator Dispatch

Absorbed in **Stage 2 (`Replace-Don't-Append`)** from `crates/alfars-lab/src/research_opt.rs:1711-1817,1951-1964` (shared with `crates/alfars-lab/src/live_predict.rs:19-21,292,392,403,725`), eliminating risk estimation plumbing from L3 `alfars-lab`.

### 4.1 Types & Functions

```rust
/// Masked trailing-window covariance estimator configuration.
///
/// Carrying EWMA hyperparameters on the `Ewma` variant eliminates loose unused parameters
/// and keeps `estimate_masked_covariance` clean without `#[allow(clippy::too_many_arguments)]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MaskedCovarianceMethod {
    Diagonal,
    LedoitWolf,
    Sample,
    Ewma {
        halflife: f64,
        diag_shrink: f64,
    },
}

/// Outcome of NaN-preserving masked trailing-window covariance estimation.
#[derive(Debug, Clone, PartialEq)]
pub enum MaskedCovarianceEstimate {
    /// Insufficient trailing history or complete-case overlap; callers emit `"warmup_cov"`
    /// rather than silently degrading to an unhedged/identity risk model.
    Warmup(String),
    /// Per-asset variances of length `active_indices.len()`.
    Diagonal(Vec<f64>),
    /// Row-major dense symmetric `m × m` covariance matrix (`m = active_indices.len()`).
    Dense(Vec<f64>),
}

/// Count finite trailing return observations per asset across half-open rows `window` (`[start..end)`).
pub fn count_finite_returns_in_window(
    returns: &[f64],
    n_assets: usize,
    window: std::ops::Range<usize>,
) -> Vec<usize>;

/// Slice a NaN-preserving `(win_len × active_indices.len())` submatrix over `window`
/// and dispatch to the requested `cov::dense` estimator.
pub fn estimate_masked_covariance(
    method: MaskedCovarianceMethod,
    returns: &[f64],
    n_assets: usize,
    window: std::ops::Range<usize>,
    active_indices: &[usize],
    min_obs: usize,
) -> Result<MaskedCovarianceEstimate, RiskError>;

/// Expand a `MaskedCovarianceEstimate` (`Diagonal` or `Dense`) into a flat row-major `dim × dim` matrix.
///
/// Returns `Err(RiskError::InvalidInput)` on `Warmup(msg)` (preserving the warmup diagnostic)
/// or if payload length disagrees with `dim` / `dim * dim`.
pub fn expand_to_dense(
    estimate: MaskedCovarianceEstimate,
    dim: usize,
) -> Result<Vec<f64>, RiskError>;
```

### 4.2 Truth Table & Boundary Conditions

| Input / Window Condition | `count_finite_returns_in_window` | `estimate_masked_covariance` | `expand_to_dense` |
|---|---|---|---|
| `n_assets == 0` | `vec![]` | `Ok(Warmup(...))` if `active_indices.is_empty()`, else `Err(InvalidInput)` | `Err(InvalidInput)` on `Warmup` |
| `window.start >= window.end` or `win_len < min_obs.max(2)` | `vec![0; n_assets]` (for empty window) | `Ok(Warmup("only {win_len} prior return rows available (< min_obs={eff_min})"))` | `Err(InvalidInput(msg))` |
| `active_indices.is_empty()` | N/A | `Ok(Warmup(...))` | `Err(InvalidInput(msg))` |
| Any `idx in active_indices` has `idx >= n_assets` | N/A | `Err(InvalidInput("active asset index out of bounds"))` (fail-closed) | N/A |
| `window.end > returns.len() / n_assets` | Clamped to `max_rows = returns.len() / n_assets` | Clamped to `hi = window.end.min(max_rows)` | N/A |
| `MaskedCovarianceMethod::Sample` with `< min_obs.max(2)` complete finite rows | Counts finite per column | `Ok(Warmup("only {complete_rows} complete-case return dates ..."))` | `Err(InvalidInput(msg))` |
| `MaskedCovarianceMethod::Diagonal` | N/A | `Ok(Diagonal(vars))` (len `m`) | Zero matrix with `vars[k]` on `(k, k)` (len `m * m`) |
| `MaskedCovarianceMethod::{LedoitWolf, Sample, Ewma}` (valid) | N/A | `Ok(Dense(sigma))` (len `m * m`) | Validates `sigma.len() == dim * dim`, returns `Ok(sigma)` |
| Invalid `halflife` / `diag_shrink` or active asset `< min_obs.max(2)` finite obs | N/A | Propagates `Err(RiskError::InvalidInput)` | N/A |

### 4.3 Concrete Production Callers (`cov::masked`)

| Symbol | Concrete Production Callers Replaced in Stage 2 |
|---|---|
| `MaskedCovarianceMethod` | `crates/alfars-lab/src/research_opt.rs:1748,1776-1816,2221,2534`, `crates/alfars-lab/src/live_predict.rs:392,725`, `crates/alfars-py/src/opt.rs` (Stage 3 `estimate_covariance`) |
| `MaskedCovarianceEstimate` | `crates/alfars-lab/src/research_opt.rs:1712,2221,2545-2560`, `crates/alfars-lab/src/live_predict.rs:19,392,736-746` |
| `count_finite_returns_in_window` | `crates/alfars-lab/src/research_opt.rs:1719,2092`, `crates/alfars-lab/src/live_predict.rs:20,292` |
| `estimate_masked_covariance` | `crates/alfars-lab/src/research_opt.rs:1747,2221,2534`, `crates/alfars-lab/src/live_predict.rs:20,392,725` |
| `expand_to_dense` | `crates/alfars-lab/src/research_opt.rs:1952,2232`, `crates/alfars-lab/src/live_predict.rs:21,403`, `crates/alfars-py/src/opt.rs` (Stage 3 `estimate_covariance` for `"diagonal"`) |

---

## 5. L0a Canonical Hashing Contract

`alfars-risk` MUST NOT depend directly on `sha2` or `serde_json` (`crates/alfars-risk/Cargo.toml` drops both in Stage 1b). All SHA-256 digests and canonical JSON hash preimages across `cov` and `styles` route exclusively through L0a `alfars-core`:

- **Streaming SHA-256**: `alfars_core::codec::canonical_json::Sha256Sink` (`std::io::Write` + `finish(self) -> (u64, [u8; 32])`).
- **Hex Encoding (Zero `.expect()`)**: `alfars_core::ids::Sha256Hex::<()>::from_bytes(digest).into_inner()` — uses a panic-free nibble lookup table, eliminating baseline `write!(&mut output, "{byte:02x}").expect("write to String")` (`style_neutral_risk.rs:24`).
- **Derived `RiskModelId` (Zero `.expect()`)**: `RiskModelId::new(u64::from_be_bytes([digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7]]))` — bit-identical to parsing the first 16 lowercase hex chars of the 64-char SHA-256 hex digest as base-16 `u64`, eliminating baseline `.expect("SHA-256 hex prefix")` (`style_neutral_risk.rs:1143`).
- **Canonical JSON Serialization**: `alfars_core::codec::canonical_json::canonical_json_to_vec(&value)` replaces all 4 baseline `serde_json::to_vec` calls (`daily_styles.rs:146,437,893`, `pure_styles.rs:418`), preserving exact compact JSON bytes and identical SHA-256 digests for unchanged inputs.
- **Exact Domain Tags Preserved**:
  - Producer code hash: `b"alfars.risk-producer\0"` + `env!("CARGO_PKG_VERSION")` + `alfars_core::provenance::git_hash()`
  - Dense `CovarianceView`: `b"alfars.opt-covariance\0"`
  - Compact `CompactCovarianceView`: `b"alfars.compact-ledoit-wolf.v1\0"`
  - `StyleExposureInput` / `StyleExposureView`: `b"alfars.opt-style-input\0"` / `b"alfars.opt-style-view\0"`
  - `DailyStyleReport` / projected / basis / pure portfolios: `b"alfars.daily-styles.v2\0"`, `b"alfars.projected-daily-styles.v1\0"`, `b"alfars.projected-style-subset.v1\0"`, `b"alfars.daily-style-normalization-basis.v1\0"`, `b"alfars.pure-style-portfolios.v1\0"`

---

## 6. Stage 1a Zero-Caller Direct-Deletion Manifest

Every module, type, trait, function, and test file below has **verified zero external production callers** across the workspace and is **deleted directly** in ADR-012 Stage 1a (never quarantined into `legacy/`):

| Deleted Item | Baseline Location | Baseline LOC / Scope | Disposition Rationale |
|---|---|---|---|
| `breaker.rs` (`BreakerState`, `DisposalLadder`, `DisposalStep`, `BreakerSignal`, `CircuitBreakerEvent`, `RecoveryStep`, `RecoveryStatus`, `RecoveryRitual`, `MarginCallState`, `transition`) | `crates/alfars-risk/src/breaker.rs` | 135 LOC | **0 external callers**; L3 operational control-plane shell + crate-root `RiskDecision` hub cycle. |
| `capacity.rs` (`CapacityReportId`, `CapacityCheck`, `CapacityVerdict`, `check`) | `crates/alfars-risk/src/capacity.rs` | 44 LOC | **0 external callers**; stubbed control-plane gate. |
| `governance.rs` (`GovernanceRule`, `ParamChangeStatus`, `ParamChangeRequest`) | `crates/alfars-risk/src/governance.rs` | 33 LOC | **0 external callers**; L3 parameter-change governance shell. |
| `layered.rs` (`InterventionMode`, `InterventionPlan`, `InterventionRecord`, `InterventionTrigger` re-exports) | `crates/alfars-risk/src/layered.rs` | 5 LOC | **0 external callers** via `alfars-risk` (callers use `alfars_contracts::governance::risk_exec_facts` directly). |
| `pretrade.rs` (`PreTradeRule`, `PreTradeCheck`, `PreTradeVerdict`, `SelfCrossScope`, `SelfCrossMechanism`, `SelfCrossGuard`, `ComplianceWindow`, `run`) | `crates/alfars-risk/src/pretrade.rs` | 72 LOC | **0 external callers**; stubbed order-gate shell. |
| `stress.rs` (`EventRiskKind`, `RiskCalendarEvent`, `EventRiskCalendar`, `CreditEventKind`, `CreditSeverity`, `CreditEvent`, `CreditEventChannel`, `StressScenario`, `StressTestResult`, `ScenarioLibrary`, `run`) | `crates/alfars-risk/src/stress.rs` | 220 LOC | **0 external callers**; static scenario shell. |
| `RiskController`, `RiskState`, `InterventionOutcome`, `RiskDecision` root re-export | `crates/alfars-risk/src/lib.rs:68-225` | ~158 prod LOC (+395 test LOC) | **0 external callers**; stateful `Arc<Mutex<RiskState>>` shell with silent `PoisonError` recovery; breaks `{lib, breaker, constraints}` hub cycle. |
| Dead `constraints` evaluator & status DTOs (`evaluate`, `view_total`, `view_quantities`, `ConstraintStatus`, `ConstraintResult`, `ConstraintEvaluation`, `ConstraintViolation`) | `crates/alfars-risk/src/constraints.rs:57-173` | ~117 prod LOC | **0 external callers**; active downstream DTOs (`ConstraintDeclId`, `ConstraintKind`, `GroupDecl`, `ConstraintDecl`, `PortfolioBudget`) move to `legacy::book_compat`. |
| Dead `model` registry abstractions (`RiskModel`, `FixedRiskModel`, `RiskModelCapability`, `RiskModelDeclaration`) & `ndarray` `CovarianceMatrix::{new, matrix, at}` | `crates/alfars-risk/src/model.rs:23-39,63-204` | ~158 prod LOC | **0 external callers**; breaks `model -> report` cycle and removes `ndarray`. |
| `service::RiskService` (`RwLock<HashMap<RiskModelId, Box<dyn RiskModel>>>`, `new`, `register`, `covariance`, `exposure`) | `crates/alfars-risk/src/service.rs` | 66 prod LOC (+145 test LOC) | **0 external callers** for registry methods (`#[allow(dead_code)]`, `!Send + !Sync`, silent `PoisonError` recovery); its 9 stateless methods across 4 files become pure free functions. |
| `report::PredictedRealizedDiff` (and `RiskAssessment.predicted_vs_realized` field) | `crates/alfars-risk/src/report.rs:7-13,25` | 8 prod LOC | **0 external callers**; ex-post realized comparison violates Invariant I-08. |
| `ledoit_wolf_dense` & `diagonal_variance_dense` | `crates/alfars-risk/src/style_neutral_risk.rs:274-404` | 131 prod LOC | **0 external production callers** (superseded by `ledoit_wolf_from_view`, `ledoit_wolf_pairwise_psd`, and `diagonal_variance_masked`). |
| `StyleExposureView::input_fingerprint` | `crates/alfars-risk/src/style_neutral_risk.rs:259-261` | 3 prod LOC | **0 external callers** (internal field also removed if unread). |
| Dead `RiskError` variants (`UnregisteredModel`, `ApprovalRequired`, `UnknownModel`, `NoCoverage`, `PriceUnavailable`) | `crates/alfars-risk/src/error.rs:7-16` | 10 prod LOC | **0 external callers**; breaks `error <-> model` cycle. |
| `tests/decision_facts.rs` | `crates/alfars-risk/tests/decision_facts.rs` | 72 test LOC | Only tested deleted `RiskController` / `BreakerSignal`. |
| `tests/cov_estimators.rs` (Stage 1b) | `crates/alfars-risk/tests/cov_estimators.rs` | 387 test LOC | Duplicates inline unit tests in `cov::dense`; replaced by hermetic offline `--lib` suite + `tests/public_api_contract.rs`. |

---

## 7. Future Extensions (Do Not Implement Yet)

- **Multi-Factor Structural Covariance Models (Barra $B F B^\top + \Delta$)**: Adding a factor-covariance estimator combining `styles::DailyStyleReport` factor loadings with a factor covariance matrix $F$ and idiosyncratic diagonal $\Delta$ is deferred until an optimization caller in `alfars-book` or `alfars-lab` requires factor-structured QP risk terms.
- **Nonlinear Shrinkage (Ledoit-Wolf 2020 Analytical Nonlinear Shrinkage)**: Deferred until research benchmarks on $N > 1000$ asset panels demonstrate a concrete caller requiring eigenvalue-level nonlinear shrinkage beyond constant-correlation / identity linear shrinkage.
- **Owned `CovarianceMatrix` Serialization**: Adding `serde::{Serialize, Deserialize}` to `CovarianceMatrix` is deferred until an L3 persistence/bundle schema requires serializing `CovarianceMatrix` directly rather than via `CovarianceView` fingerprints.
