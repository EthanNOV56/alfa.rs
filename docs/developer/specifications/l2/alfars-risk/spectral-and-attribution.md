# `alfars-risk::{spectral, attribution}` Specification

> Layer: **L2 Pure-Compute Risk Modeling Plane (`alfars-risk` Spectral Conditioning & Ex-Ante Attribution)** · Architecture: [alfars-risk.md](../../../architecture/modules/l2/alfars-risk.md) · Governing ADR: [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md)

This specification defines the public contracts for two pure-compute L2 risk primitive modules absorbed vertically in **ADR-012 Stage 2 (`Replace-Don't-Append`)**:
1. **`spectral`** (`crates/alfars-risk/src/spectral.rs`): symmetric matrix PSD projection, spectral condition number, variance-preserving off-diagonal shrinkage, and eigenvalue effective rank / participation ratio.
2. **`attribution`** (`crates/alfars-risk/src/attribution.rs`): ex-ante portfolio variance, portfolio volatility, marginal risk contribution (MRC), and fractional portfolio risk contributions.

## Compliance Baseline

- **Strict Acyclic Peer Independence**:
  - `spectral` depends strictly on `crate::error::RiskError` and `nalgebra`.
  - `attribution` depends strictly on `crate::error::RiskError` (zero `nalgebra`, zero `cov`, zero `spectral`, zero `styles`).
  - `spectral ⊥ attribution ⊥ styles` and `attribution ⊥ cov`.
- **Replace-Don't-Append Absorption**: Every function in `spectral` and `attribution` replaces a concrete duplicated implementation in `alfars-risk`, `alfars-book`, or `alfars-lab` in Stage 2; original copies are deleted in the same stage, and absorbing `effective_rank_eigen` enables **complete removal of `nalgebra` from `crates/alfars-lab/Cargo.toml`**.
- **Invariant I-08 (Ex-Ante Purity)**: `attribution` computes ex-ante portfolio risk decomposition from a covariance matrix and weight vector only — never realized return attribution, VaR hit rates, or portfolio weight optimization.
- **Safety & Hygiene**: `#![forbid(unsafe_code)]`, 7/7 `[strict_lint_ratchet]`, zero panics / `.unwrap()` / `.expect()`, checked dimension arithmetic, explicit `RiskError` propagation.

---

## 1. `spectral` — Symmetric Matrix Conditioning & Effective Rank

All functions in `spectral` accept dense row-major square `dim × dim` slices (`matrix.len() == dim * dim`) and never require `ndarray`.

### 1.1 Public Signatures

```rust
/// Project a `dim × dim` row-major symmetric matrix onto the positive semidefinite cone
/// in place by clamping eigenvalues to `eff_floor = (max_eig * rel_floor).max(abs_floor)`.
///
/// Symmetrizes the matrix as `(A + A^T) / 2` prior to eigendecomposition. When `dim > 1`
/// and every eigenvalue already satisfies `lam >= eff_floor`, writes back the exact
/// symmetrized matrix without introducing eigenvector reconstruction roundoff.
pub fn project_psd_in_place(
    matrix: &mut [f64],
    dim: usize,
    abs_floor: f64,
    rel_floor: f64,
) -> Result<(), RiskError>;

/// Compute the spectral 2-norm condition number `max_i |lam_i| / min_i |lam_i|` of a
/// `dim × dim` row-major symmetric matrix.
///
/// Returns `Ok(None)` when `dim == 0`, the matrix is identically zero, or `min_i |lam_i| < 1e-300`.
pub fn condition_number(matrix: &[f64], dim: usize) -> Result<Option<f64>, RiskError>;

/// Apply variance-preserving off-diagonal shrinkage in place on a `dim × dim` row-major matrix:
/// diagonal entries are preserved identically; off-diagonal entries are multiplied by `1.0 - intensity`.
pub fn shrink_off_diagonal(
    matrix: &mut [f64],
    dim: usize,
    intensity: f64,
) -> Result<(), RiskError>;

/// Compute the eigenvalue participation ratio (effective rank / effective number of independent bets)
/// of a `dim × dim` row-major symmetric correlation or covariance matrix:
/// `N_eff = (sum_i max(lam_i, 0))^2 / sum_i max(lam_i, 0)^2`, clamped to `[1.0, dim]` for `dim >= 1`.
pub fn effective_rank_eigen(matrix: &[f64], dim: usize) -> Result<f64, RiskError>;
```

### 1.2 Exact Input Invariants, Mathematical Semantics & Edge Cases

#### Common Preconditions (All Four Functions)
- `let expected = dim.checked_mul(dim).ok_or_else(|| RiskError::InvalidInput(...))?;`
- `matrix.len() != expected` → `Err(RiskError::InvalidInput(...))`.
- Any entry `!v.is_finite()` in `matrix` → `Err(RiskError::InvalidInput(...))`.

#### Function-Specific Contracts

1. **`project_psd_in_place(matrix, dim, abs_floor, rel_floor)`**:
   - **Parameter validation**: `!abs_floor.is_finite() || abs_floor < 0.0` or `!rel_floor.is_finite() || rel_floor < 0.0` → `Err(RiskError::InvalidInput(...))`.
   - **`dim == 0`**: Returns `Ok(())` (no-op).
   - **`dim == 1`**: `let eff_floor = (matrix[0] * rel_floor).max(abs_floor); matrix[0] = matrix[0].max(eff_floor);` → `Ok(())`.
   - **`dim >= 2`**:
     - Symmetrizes `matrix` in place (`s = 0.5 * (a_ij + a_ji)`) so slightly asymmetric inputs are regularized deterministically.
     - Runs `nalgebra::DMatrix::from_row_slice(dim, dim, matrix).symmetric_eigen()`.
     - Validates all eigenvalues are finite (else `Err(RiskError::ComputationFailed(...))`).
     - Computes `min_eig = min_k lam_k`, `max_eig = max_k lam_k`, and `eff_floor = (max_eig * rel_floor).max(abs_floor)`.
     - If `min_eig < eff_floor`: reconstructs $A' = V \operatorname{diag}(\max(\lambda_k, \text{eff\_floor})) V^\top$ on the upper triangle and mirrors `matrix[j * dim + i] = matrix[i * dim + j]` for bitwise symmetry; rejects any non-finite reconstructed entry with `RiskError::ComputationFailed`.
     - If `min_eig >= eff_floor`: keeps the symmetrized `matrix` intact (zero unnecessary floating-point drift on already-PD matrices).
   - **Postconditions**: Exact bitwise symmetry `matrix[i * dim + j] == matrix[j * dim + i]`, all entries finite, and all eigenvalues $\ge \text{eff\_floor}$ (within symmetric eigensolver tolerance).
   - **Exact Caller Parameterization**:
     - `cov::dense::ledoit_wolf_pairwise_psd`: `project_psd_in_place(&mut cov, n, (1e-10 * mu).max(1e-12), 0.0)?`
     - `cov::dense::ewma_covariance_pairwise_psd`: `project_psd_in_place(&mut cov, n, 1e-12, 1e-12)?`
     - `alfars-book/src/solver.rs` (`CovTreatment::PseudoInverse { floor }`): `project_psd_in_place(&mut sigma_flat, n, floor, 0.0)?`

2. **`condition_number(matrix, dim)`**:
   - **`dim == 0`**: Returns `Ok(None)`.
   - **`dim == 1`**: If `matrix[0].abs() < 1e-300`, returns `Ok(None)`; otherwise `Ok(Some(1.0))`.
   - **`dim >= 2`**: Symmetrizes a scratch copy as `(A + A^T) / 2`, runs `SymmetricEigen`, checks all eigenvalues finite (else `Err(RiskError::ComputationFailed)`), computes `max_abs = max_k |lam_k|` and `min_abs = min_k |lam_k|`.
   - If `min_abs < 1e-300 || max_abs <= 0.0` → `Ok(None)` (singular or identically zero matrix; exact parity with baseline `alfars-book/src/solver.rs:53-54`).
   - Otherwise computes `ratio = max_abs / min_abs`; returns `Ok(ratio.is_finite().then_some(ratio))`.

3. **`shrink_off_diagonal(matrix, dim, intensity)`**:
   - **Parameter validation**: `!intensity.is_finite() || !(0.0..=1.0).contains(&intensity)` → `Err(RiskError::InvalidInput(...))`.
   - **`dim <= 1`**: No-op (diagonal unchanged), returns `Ok(())`.
   - **`dim >= 2`**: Preserves every diagonal entry `matrix[i * dim + i]` bitwise unchanged. For all `i != j`: sets `matrix[i * dim + j] = if intensity == 1.0 { 0.0 } else { matrix[i * dim + j] * (1.0 - intensity) }`.
   - **Postconditions**: Diagonal variance is 100% invariant; `intensity == 0.0` is a bitwise identity; `intensity == 1.0` zeroes all off-diagonals cleanly without negative zero; symmetry of the input is preserved.

4. **`effective_rank_eigen(matrix, dim)`**:
   - **`dim == 0`**: Returns `Ok(0.0)`.
   - **`dim == 1`**: Returns `Ok(1.0)` (exact parity with baseline `alfars-lab/src/trial_ledger.rs:893-894`).
   - **`dim >= 2`**:
     - Symmetrizes a scratch copy as `(A + A^T) / 2`, runs `SymmetricEigen`, validates all eigenvalues finite (else `Err(RiskError::ComputationFailed)`).
     - Clips negative eigenvalues to zero: $\lambda_k^+ = \max(\lambda_k, 0.0)$, accumulating `sum_l = Σ lam_k^+` and `sum_l2 = Σ (lam_k^+)^2`.
     - If `sum_l2 > 0.0 && sum_l.is_finite() && sum_l2.is_finite()`: returns `Ok(((sum_l * sum_l) / sum_l2).clamp(1.0, dim as f64))`.
     - Else (all eigenvalues $\le 0$, e.g. identically zero matrix): returns `Ok(1.0)` (exact parity with baseline `alfars-lab/src/trial_ledger.rs:907-909`).
   - **Analytical Anchors**:
     - Identity matrix $I_n$ → exact `n as f64`.
     - Rank-1 all-ones correlation matrix $\mathbf{1}\mathbf{1}^\top$ → exact `1.0`.
     - Block-diagonal $B$ uncorrelated blocks of equal size → exact `B as f64`.

### 1.3 Concrete Production Callers (`spectral`)

| Symbol | Replaced Source & Exact Production Callers | Convergence Outcome |
|---|---|---|
| `project_psd_in_place` | `crates/alfars-risk/src/style_neutral_risk.rs:640-675` (`ledoit_wolf_pairwise_psd`), `crates/alfars-risk/src/style_neutral_risk.rs:956-1000` (`ewma_covariance_pairwise_psd`), `crates/alfars-book/src/solver.rs:533-547` (`CovTreatment::PseudoInverse`) | Single audited PSD eigendecomposition kernel across L2 risk and optimization. |
| `condition_number` | `crates/alfars-book/src/solver.rs:35-58,550` (`solver::condition_number`, `solver::solve`) | Deletes duplicate `condition_number` in `alfars-book` and eliminates `Array2 → DMatrix` copy boilerplate. |
| `shrink_off_diagonal` | `crates/alfars-book/src/solver.rs:522-532` (`CovTreatment::Shrinkage`) | Centralizes variance-preserving off-diagonal shrinkage in `alfars-risk`. |
| `effective_rank_eigen` | `crates/alfars-lab/src/trial_ledger.rs:24,893-910` (`StrategyLedgerSummary` `n_eff_eigen`) | Removes the sole `nalgebra` import in `alfars-lab`, enabling complete removal of `nalgebra` from `crates/alfars-lab/Cargo.toml:36`. |

---

## 2. `attribution` — Ex-Ante Portfolio Risk Attribution

`attribution` (`crates/alfars-risk/src/attribution.rs`) provides pure, zero-`nalgebra`, ex-ante risk decomposition over a dense row-major `n × n` covariance matrix `cov` and length-`n` portfolio weight vector `weights`.

### 2.1 Public Signatures

```rust
/// Ex-ante portfolio variance `w^T Sigma w`.
pub fn portfolio_variance(cov: &[f64], weights: &[f64]) -> Result<f64, RiskError>;

/// Ex-ante portfolio volatility `sqrt(w^T Sigma w)`.
///
/// Clamps floating-point roundoff in `[-1e-12, 0.0)` to `0.0`; rejects materially negative
/// variance (`< -1e-12`) with `RiskError::ComputationFailed`.
pub fn portfolio_vol(cov: &[f64], weights: &[f64]) -> Result<f64, RiskError>;

/// Ex-ante marginal risk contribution vector: `MRC_i = (Sigma w)_i / sigma_p` for `i = 0..n`.
///
/// Returns `vec![0.0; n]` when portfolio volatility is zero (`var <= 0.0` or `vol < 1e-300`).
pub fn marginal_risk_contribution(cov: &[f64], weights: &[f64]) -> Result<Vec<f64>, RiskError>;

/// Ex-ante fractional (relative) portfolio risk contributions:
/// `RC_i = w_i * (Sigma w)_i / (w^T Sigma w)` for `i = 0..n` (summing to `1.0` whenever `w^T Sigma w > 0`).
///
/// Returns `vec![0.0; n]` when portfolio variance is zero (`var <= 1e-300`).
pub fn risk_contributions(cov: &[f64], weights: &[f64]) -> Result<Vec<f64>, RiskError>;
```

### 2.2 Exact Input Invariants, Edge Cases & Conservation Identities

#### Common Preconditions (All Four Functions)
- Let `n = weights.len()`.
- `let expected = n.checked_mul(n).ok_or_else(|| RiskError::InvalidInput(...))?;`
- `cov.len() != expected` → `Err(RiskError::InvalidInput(...))`.
- Any entry `!v.is_finite()` in `cov` or `weights` → `Err(RiskError::InvalidInput(...))`.

#### Edge-Case Truth Table

| Case | `portfolio_variance` | `portfolio_vol` | `marginal_risk_contribution` | `risk_contributions` |
|---|---|---|---|---|
| `n == 0` (`cov = &[]`, `weights = &[]`) | `Ok(0.0)` | `Ok(0.0)` | `Ok(vec![])` | `Ok(vec![])` |
| Zero weights (`weights == [0.0; n]`) or zero covariance (`cov == [0.0; n*n]`) | `Ok(0.0)` | `Ok(0.0)` | `Ok(vec![0.0; n])` (never `NaN`) | `Ok(vec![0.0; n])` (never `NaN`) |
| Tiny negative floating-point roundoff (`-1e-12 <= var < 0.0`) | `Ok(var)` (raw quadratic form) | `Ok(0.0)` | `Ok(vec![0.0; n])` | `Ok(vec![0.0; n])` |
| Materially negative variance (`var < -1e-12`, non-PSD `cov`) | `Ok(var)` (raw quadratic form) | `Err(ComputationFailed)` | `Err(ComputationFailed)` | `Err(ComputationFailed)` |
| Overflow to `±inf` or `NaN` in `Σw` or `w^T Σw` | `Err(ComputationFailed)` | `Err(ComputationFailed)` | `Err(ComputationFailed)` | `Err(ComputationFailed)` |
| Strictly positive variance (`var > 1e-300`) | `Ok(var)` | `Ok(var.sqrt())` | `Ok(mrc)` where `mrc[i] = (Σw)_i / vol` | `Ok(rc)` where `rc[i] = w_i (Σw)_i / var` |

#### Mathematical Conservation Identities (Positive-Variance Regime)
1. **Euler Volatility Decomposition**: $\sum_{i=0}^{n-1} w_i \cdot \text{MRC}_i = \sigma_p = \text{portfolio\_vol}(\Sigma, w)$.
2. **Fractional Risk Share Conservation**: $\sum_{i=0}^{n-1} \text{RC}_i = 1.0$.
3. **Component-to-Share Equivalence**: $w_i \cdot \text{MRC}_i = \sigma_p \cdot \text{RC}_i$ for every asset $i \in \{0, \dots, n-1\}$.
4. **Scale Invariance of Fractional Shares**: For any scalar $c > 0$, $\text{RC}(\Sigma, c \cdot w) = \text{RC}(\Sigma, w)$ and $\text{MRC}(\Sigma, c \cdot w) = \text{MRC}(\Sigma, w)$, while $\text{portfolio\_vol}(\Sigma, c \cdot w) = c \cdot \text{portfolio\_vol}(\Sigma, w)$.
5. **Symmetric vs. Asymmetric `cov` Note**: `attribution` evaluates the exact bilinear form $(\Sigma w)_i = \sum_j \Sigma_{ij} w_j$ and $w^\top \Sigma w = \sum_i w_i (\Sigma w)_i$ without mutating or copying `cov`; callers supplying a symmetric PSD covariance matrix satisfy $\nabla_w \sigma_p = \text{MRC}$.

### 2.3 Concrete Production Callers (`attribution`)

| Symbol | Replaced Inline Code & Exact Production Callers |
|---|---|
| `portfolio_variance` | `crates/alfars-book/src/erc.rs:62,230,426` (`solve_risk_budget`, `budget_error`), `crates/alfars-book/src/solver.rs:399` (`solve_risk_parity_ccd`), `crates/alfars-book/src/benchmark_neutral_qp.rs:1390` |
| `portfolio_vol` | `crates/alfars-book/src/erc.rs:432` (`solve_risk_budget`), `crates/alfars-book/src/solver.rs:443-448,589-597` (`solve_max_div`, `MaxSharpe` lambda grid) |
| `marginal_risk_contribution` | `crates/alfars-book/src/solver.rs:437-457` (`solve_max_div` gradient uses `(Σw)_i / σ_p`), `crates/alfars-book/src/erc.rs:424-441` |
| `risk_contributions` | `crates/alfars-book/src/erc.rs:61-72,433-441` (`budget_error` and final `RiskBudgetSolution.risk_contributions`), `crates/alfars-book/src/solver.rs:398-413` (`solve_risk_parity_ccd`) |

---

## 3. Future Extensions (Do Not Implement Yet)

- **Compact-Covariance Ex-Ante Attribution**: Evaluating `marginal_risk_contribution` and `risk_contributions` directly against `CompactCovarianceView` in $O(TN)$ without expanding $\Sigma$ is deferred until an L2/L3 caller requires per-asset risk decomposition on $N > 1000$ compact portfolios.
- **Factor / Group Risk Attribution Breakdown**: Decomposing ex-ante variance into systematic style, industry, and idiosyncratic shares ($w^\top B F B^\top w$ vs. $w^\top \Delta w$) is deferred until `alfars-risk` owns a multi-factor structural covariance model with a concrete caller.
- **Shannon Entropy Effective Rank**: Computing $\exp(-\sum p_k \ln p_k)$ alongside the Herfindahl participation ratio $(\sum \lambda_k^+)^2 / \sum (\lambda_k^+)^2$ is deferred until `alfars-lab` or `alfars-diag` adds a consumer requiring entropy-based effective rank.
