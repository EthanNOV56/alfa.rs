# `alfars-risk` Spectral Regularization, Conditioning & Ex-Ante Portfolio Risk Attribution

> Layer: **L2 Pure-Compute Risk Modeling Plane (`alfars-risk`, Depth 0 Allocation Root)** · Governing ADR: [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md) · Architecture: [alfars-risk.md](../../../architecture/modules/l2/alfars-risk.md)

This document specifies the symmetric matrix spectral conditioning kernels (`spectral`: `project_psd_in_place`, `condition_number`, `shrink_off_diagonal`, `effective_rank_eigen`) and the ex-ante portfolio risk decomposition kernels (`attribution`: `portfolio_variance`, `portfolio_vol`, `marginal_risk_contribution`, `risk_contributions`) consolidated into `alfars-risk` from `alfars-book`, `alfars-lab`, and internal covariance loops under ADR-012.

---

## 1. Symmetric Spectral Regularization & Conditioning (`spectral`)

All `spectral` functions operate on flat row-major $n \times n$ `f64` slices (`data[i * n + j]`), validate `n.checked_mul(n) == Some(data.len())` and finiteness of all entries (`RiskError::InvalidInput`), and depend exclusively on `nalgebra::SymmetricEigen` — consolidating every symmetric eigendecomposition across L2/L3 risk analytics into `alfars-risk` and allowing complete removal of `nalgebra` from `alfars-lab`.

### 1.1 Exact Symmetrization Pre-Pass
Before invoking `nalgebra::SymmetricEigen::new`, every spectral kernel forms the exact symmetric part:

$$S = \frac{1}{2}(A + A^T), \qquad S_{ij} = S_{ji} = \frac{1}{2}(A_{ij} + A_{ji}) \quad (0 \le i < j < n)$$

- **Why explicit symmetrization is required**: `nalgebra::DMatrix::from_row_slice(n, n, data)` transposes row-major input into column-major storage, and `SymmetricEigen::new` reads **only the lower triangle** of that matrix. Without explicit averaging, tiny floating-point asymmetries ($|A_{ij} - A_{ji}| \sim 10^{-16}$) cause `SymmetricEigen` to discard the upper triangle rather than matching `numpy.linalg.eigh(0.5 * (A + A.T))`. Explicitly computing $S = \frac{1}{2}(A + A^T)$ first eliminates triangle-bias drift and guarantees exact invariance under matrix transposition.

### 1.2 Eigenvalue-Floor PSD Projection (`project_psd_in_place`)
Unifies the two inline PSD loops previously duplicated inside `ledoit_wolf_pairwise_psd` and `ewma_covariance_pairwise_psd` as well as `CovTreatment::PseudoInverse { floor }` absorbed from `alfars-book/src/solver.rs`.

Signature: `project_psd_in_place(matrix: &mut [f64], dim: usize, abs_floor: f64, rel_floor: f64) -> Result<(), RiskError>`.

Given mutable row-major buffer `matrix: &mut [f64]`, dimension `dim: usize`, absolute floor `abs_floor >= 0.0`, and relative floor `rel_floor >= 0.0`:

1. **Input validation & trivial sizes**:
   - Reject `dim.checked_mul(dim) != Some(matrix.len())`, any non-finite entry in `matrix`, `!abs_floor.is_finite() || abs_floor < 0.0`, or `!rel_floor.is_finite() || rel_floor < 0.0` (`RiskError::InvalidInput`).
   - If `dim == 0`: no-op `Ok(())`.
   - If `dim == 1`: compute `eff_floor = (matrix[0] * rel_floor).max(abs_floor)` and clamp `matrix[0] = matrix[0].max(eff_floor)` in $O(1)$.
2. **Symmetrize in-place ($O(n^2)$)**: Replace every off-diagonal pair $(A_{ij}, A_{ji})$ with $S_{ij} = S_{ji} = \frac{1}{2}(A_{ij} + A_{ji})$.
3. **Single symmetric eigendecomposition & effective floor ($O(n^3)$)**: Compute $S = V \Lambda V^T$ once via `nalgebra::DMatrix::from_row_slice(dim, dim, matrix).symmetric_eigen()` (Householder tridiagonalization + implicit symmetric QR iteration), where $V \in \mathbb{R}^{n \times n}$ is orthogonal ($V^T V = I_n$) and $\Lambda = \operatorname{diag}(\lambda_0, \dots, \lambda_{n-1})$. Reject with `RiskError::ComputationFailed` if any $\lambda_k$ is non-finite. Compute $\lambda_{\min} = \min_k \lambda_k$, $\lambda_{\max} = \max_k \lambda_k$, and the effective eigenvalue floor:
   $$\epsilon = \max\!\big(\text{abs\_floor},\; \text{rel\_floor} \cdot \lambda_{\max}\big)$$
   Carrying both `abs_floor` and `rel_floor` in a single call guarantees that relative-floor callers such as `ewma_covariance_pairwise_psd` compute $\lambda_{\max}$ and project in **one** eigendecomposition rather than two.
4. **Already-PSD fast path**: If $\lambda_{\min} \ge \epsilon$, return `Ok(())` immediately without reconstructing $V \Lambda V^T$, avoiding $O(n^3)$ multiplication cost and preserving the symmetrized entries bit-for-bit.
5. **Clamped spectral reconstruction & bit-exact symmetry pass ($O(n^3)$)**:
   Clamp $\tilde{\lambda}_k = \max(\lambda_k, \epsilon)$ for $k \in 0..n$ and compute the upper triangle $0 \le i \le j < n$:
   $$\hat{S}_{ij} = \hat{S}_{ji} = \sum_{k=0}^{n-1} V_{ik} \, \tilde{\lambda}_k \, V_{jk}$$
   Writing the exact same accumulated scalar to both `matrix[i * dim + j]` and `matrix[j * dim + i]` guarantees bit-exact symmetry (`matrix[i * dim + j] == matrix[j * dim + i]`). Verify all reconstructed entries are finite (else `RiskError::ComputationFailed`).

**Caller Parameterizations**:
- `cov::dense::ledoit_wolf_pairwise_psd`: `project_psd_in_place(&mut covariance, n, (1e-10 * mu).max(1e-12), 0.0)`
- `cov::dense::ewma_covariance_pairwise_psd`: `project_psd_in_place(&mut covariance, n, 1e-12, 1e-12)`
- `alfars-book/src/solver.rs` (`CovTreatment::PseudoInverse { floor }`): `project_psd_in_place(&mut sigma_flat, n, floor, 0.0)`

**Frobenius Optimality (Higham 1988, Theorem 2.1)**:
For any $A \in \mathbb{R}^{n \times n}$ decomposed as $A = S + K$ with $S = \frac{1}{2}(A + A^T)$ symmetric and $K = \frac{1}{2}(A - A^T)$ skew-symmetric, $\langle M - S, K \rangle_F = 0$ for every symmetric $M = M^T$, so $\|M - A\|_F^2 = \|M - S\|_F^2 + \|K\|_F^2$. By orthogonal invariance of the Frobenius norm with $S = V \Lambda V^T$:

$$\|M - S\|_F^2 = \|V^T M V - \Lambda\|_F^2 = \sum_{k=0}^{n-1} \big((V^T M V)_{kk} - \lambda_k\big)^2 + \sum_{j \ne k} (V^T M V)_{jk}^2$$

Subject to $M = M^T$ and $M \succeq \epsilon I_n$ (equivalently $V^T M V \succeq \epsilon I_n$, hence $(V^T M V)_{kk} \ge \epsilon$), this objective is uniquely minimized by $V^T M V = \operatorname{diag}(\max(\lambda_k, \epsilon))$. Thus $\hat{S} = V \operatorname{diag}(\max(\lambda_k, \epsilon)) V^T$ is the **unique Frobenius-nearest symmetric matrix** with spectrum bounded below by $\epsilon$.

```mermaid
flowchart LR
    A["Input Matrix A (dim x dim)"] --> SYM["Symmetrize S = 0.5 * (A + A^T)"]
    SYM --> EIG["Single SymmetricEigen: S = V Lambda V^T; eff_floor = max(abs_floor, rel_floor * lambda_max)"]
    EIG --> CHK{"min(lambda_k) >= eff_floor ?"}
    CHK -- "Yes" --> FAST["Return Symmetrized S Unchanged"]
    CHK -- "No" --> REC["Clamp lambda_k = max(lambda_k, eff_floor); Reconstruct Upper Triangle V diag(tilde_lambda) V^T and Mirror"]
```

### 1.3 Spectral Condition Number (`condition_number`)
Absorbed from `alfars-book/src/solver.rs` to diagnose ill-conditioned covariance matrices prior to portfolio optimization (`alfars-book` flags `SolveStatus::Degenerate` when $\kappa > 10^{12}$).

Signature: `condition_number(matrix: &[f64], dim: usize) -> Result<Option<f64>, RiskError>`.

Given row-major `dim × dim` matrix $A$ (symmetrized into a scratch copy $S = \frac{1}{2}(A + A^T)$):

- **Symmetric 2-norm condition number**:
  $$\kappa_2(S) = \|S\|_2 \, \|S^{-1}\|_2 = \frac{\max_k |\lambda_k|}{\min_k |\lambda_k|} \ge 1$$
  On any strictly positive-definite (SPD) covariance matrix ($\lambda_{\max} \ge \dots \ge \lambda_{\min} > 0$), this reduces identically to $\kappa_2(S) = \lambda_{\max} / \lambda_{\min}$.
- **Degenerate / singular matrix handling**:
  - `dim == 0`: returns `Ok(None)`.
  - `dim == 1`: returns `Ok(None)` if `|matrix[0]| < 1e-300`, otherwise `Ok(Some(1.0))`.
  - `dim >= 2`: computes eigenvalues $\{\lambda_0, \dots, \lambda_{n-1}\}$ of $S$ (rejecting non-finite eigenvalues with `RiskError::ComputationFailed`), forms `max_abs = max_k |lam_k|` and `min_abs = min_k |lam_k|`, and returns `Ok(None)` if `min_abs < 1e-300 || max_abs <= 0.0` (exact parity with baseline `alfars-book/src/solver.rs`). Otherwise returns `Ok((max_abs / min_abs).is_finite().then_some(max_abs / min_abs))`.

### 1.4 Variance-Preserving Off-Diagonal Shrinkage (`shrink_off_diagonal`)
Absorbed from `alfars-book/src/solver.rs` (`CovTreatment::Shrinkage { intensity }`) and shared conceptually with `ewma_covariance_pairwise_psd`.

Given mutable row-major $n \times n$ matrix `mat: &mut [f64]`, dimension $n$, and shrinkage intensity $\alpha \in [0.0, 1.0]$:

1. Validate `n.checked_mul(n) == Some(mat.len())`, finiteness of `mat`, and `alpha.is_finite() && (0.0..=1.0).contains(&alpha)`.
2. For all $i \ne j$ ($0 \le i, j < n$), scale off-diagonals in-place while leaving every diagonal variance strictly untouched:
   $$S'_{ij} = \begin{cases} S_{ii} & \text{if } i = j \\ (1 - \alpha) S_{ij} & \text{if } i \ne j \end{cases}$$
3. **PSD preservation (convexity / Schur product theorem)**:
   Writing $S' = (1 - \alpha) S + \alpha \operatorname{diag}(S)$ as a convex combination of $S$ and its diagonal matrix $\operatorname{diag}(S)$: whenever $S \succeq 0$ (which implies $S_{ii} \ge 0$ for all $i$, so $\operatorname{diag}(S) \succeq 0$), $S' \succeq 0$ automatically for every $\alpha \in [0, 1]$, and $S' \succ 0$ strictly whenever $\alpha > 0$ and all $S_{ii} > 0$.
   - $\alpha = 0.0$ is a bit-exact identity; $\alpha = 1.0$ zeros all off-diagonals while preserving $\operatorname{diag}(S)$ exactly.
   - Pairwise correlations scale uniformly by $(1 - \alpha)$ with zero distortion of cross-asset volatility ratios (e.g., 2% bond vol vs. 20% equity vol).

### 1.5 Spectral Effective Rank / Participation Ratio (`effective_rank_eigen`)
Absorbed from `alfars-lab/src/trial_ledger.rs` (where it computes `n_eff_eigen` for Bailey & López de Prado cumulative Deflated Sharpe Ratio multiple-testing adjustments, and was the sole remaining caller pulling `nalgebra` into `alfars-lab`).

Given a row-major $k \times k$ symmetric correlation or covariance matrix `mat: &[f64]` of dimension $k$:

1. **Validation & small-dimension guards**:
   - Reject `k.checked_mul(k) != Some(mat.len())` or any non-finite entry (`RiskError::InvalidInput`).
   - If $k = 0$: return `0.0`.
   - If $k = 1$: return `1.0` if $S_{00} > 0.0$ (or `1.0` on valid $1 \times 1$ correlation matrix `[1.0]`; `0.0` if all-zero spectrum is explicitly queried — note for correlation matrices `mat[0] == 1.0 > 0.0`, yielding `1.0`).
2. **Positive-part spectrum & inverse participation ratio ($k \ge 2$)**:
   Symmetrize $S = \frac{1}{2}(A + A^T)$ and compute eigenvalues $\{\lambda_0, \dots, \lambda_{k-1}\}$ via `SymmetricEigen`. Truncate negative numerical noise to the positive part $\lambda_i^+ = \max(\lambda_i, 0.0)$, and accumulate:
   $$s_1 = \sum_{i=0}^{k-1} \lambda_i^+, \qquad s_2 = \sum_{i=0}^{k-1} \big(\lambda_i^+\big)^2$$
   $$N_{\text{eff}} = \begin{cases} \operatorname{clip}\!\left(\dfrac{s_1^2}{s_2},\ 1.0,\ k\right) & \text{if } s_2 > 0 \text{ and } s_1, s_2 \text{ are finite} \\ 1.0 & \text{otherwise (degenerate / zero spectrum fallback for } k \ge 1\text{)} \end{cases}$$
3. **Mathematical bounds & analytical closed forms**:
   By Cauchy-Schwarz over the $m \le k$ strictly positive eigenvalues, $s_2 \le s_1^2 \le m \cdot s_2 \le k \cdot s_2$, so $N_{\text{eff}} \in [1, k]$ unconditionally when $s_2 > 0$:
   - **Rank-1 / perfectly correlated** ($C = \mathbf{1}\mathbf{1}^T$, spectrum $\{k, 0, \dots, 0\}$): $N_{\text{eff}} = k^2 / k^2 = 1.0$.
   - **Uncorrelated / identity** ($C = I_k$, spectrum $\{1, \dots, 1\}$): $N_{\text{eff}} = k^2 / k = k$.
   - **Scale invariance**: $N_{\text{eff}}(c S) = N_{\text{eff}}(S)$ for any $c > 0$.
   - **Equicorrelated closed form**: For $C(\rho) = (1 - \rho) I_k + \rho \mathbf{1}\mathbf{1}^T$ with $\rho \in [0, 1]$, the eigenvalues are $\lambda_1 = 1 + (k - 1)\rho$ (multiplicity $1$) and $\lambda_{2..k} = 1 - \rho$ (multiplicity $k - 1$), giving the exact analytical formula:
     $$N_{\text{eff}}(\rho) = \frac{k^2}{\big(1 + (k - 1)\rho\big)^2 + (k - 1)(1 - \rho)^2} = \frac{k}{1 + (k - 1)\rho^2}$$

---

## 2. Ex-Ante Portfolio Risk Attribution (`attribution`)

Absorbed from `alfars-book/src/{erc.rs, solver.rs}` to provide a single authoritative Depth-0 ex-ante risk decomposition consistent with **Invariant I-08** (strict separation of ex-ante risk attribution in `alfars-risk` from ex-post return/VaR diagnostics in `alfars-diag` and weight optimization in `alfars-book`).

### 2.1 Exact Definitions & Euler Homogeneity Identities
Given a symmetric row-major $n \times n$ covariance matrix $\Sigma$ (`cov: &[f64]`, length $n^2$) and portfolio weight vector $w \in \mathbb{R}^n$ (`weights: &[f64]`, length $n$):

1. **Validation**: Reject `n.checked_mul(n) != Some(cov.len())`, `weights.len() != n`, or any non-finite entry in `cov` or `weights` (`RiskError::InvalidInput`). For $n = 0$: variance $= 0.0$, volatility $= 0.0$, MRC $= []$, CTR $= []$, fractional RC $= []$.
2. **Covariance-weight gradient vector $g = \Sigma w \in \mathbb{R}^n$**:
   $$g_i = (\Sigma w)_i = \sum_{j=0}^{n-1} \Sigma_{ij} w_j \qquad (i \in 0..n)$$
   - **Dense path (implemented in ADR-012)**: Single row-major matrix-vector multiply in $O(n^2)$ time and $O(n)$ space, keeping `attribution` strictly independent of `cov` and `nalgebra`.
   - **Note on future compact $O(Tn)$ extension**: For low-rank `CompactCovarianceView`, the exact gradient factors as $g = \text{scale} \cdot X^T (X w) + \text{diagonal} \cdot w$ in $O(Tn)$ time and $O(T + n)$ space; this extension is deferred until a concrete caller requires per-asset attribution on $n > 1000$ compact portfolios.
3. **Ex-ante portfolio variance (`portfolio_variance`) & volatility (`portfolio_vol`)**:
   $$\sigma_p^2 = w^T \Sigma w = \sum_{i=0}^{n-1} w_i g_i, \qquad \sigma_p = \sqrt{\sigma_p^2}$$
4. **Marginal Risk Contribution (`marginal_risk_contribution`)**:
   $$\mathrm{MRC}_i = \frac{\partial \sigma_p}{\partial w_i} = \frac{(\Sigma w)_i}{\sigma_p} = \frac{g_i}{\sigma_p} \qquad (i \in 0..n)$$
5. **Component Contribution to Risk ($\mathrm{CTR}_i$) & Fractional Risk Contribution ($r_i$, `risk_contributions`)**:
   $$\mathrm{CTR}_i = w_i \cdot \mathrm{MRC}_i = \frac{w_i (\Sigma w)_i}{\sigma_p}, \qquad r_i = \frac{\mathrm{CTR}_i}{\sigma_p} = \frac{w_i (\Sigma w)_i}{\sigma_p^2} = \frac{w_i g_i}{w^T g}$$
   - $\mathrm{CTR}_i$ carries volatility units (e.g., daily or annualized return standard deviation), whereas $r_i$ is dimensionless and equals the exact risk-budget share matched by `alfars-book::erc::solve_risk_budget` ($r_i = b_i$).
   - Note that computing $r_i = (w_i g_i) / \sigma_p^2$ directly avoids an intermediate square root and saves one floating-point rounding step relative to $(w_i (g_i / \sigma_p)) / \sigma_p$.
6. **Euler Homogeneity Identities**:
   Because $\sigma_p(\lambda w) = \lambda \sigma_p(w)$ for all $\lambda > 0$ is positively homogeneous of degree $1$, Euler's homogeneous function theorem guarantees for every portfolio with $\sigma_p > 0$ (both long-only and long-short):
   $$\sum_{i=0}^{n-1} \mathrm{CTR}_i = \sum_{i=0}^{n-1} w_i \frac{\partial \sigma_p}{\partial w_i} = \sigma_p, \qquad \sum_{i=0}^{n-1} r_i = \frac{\sum_{i=0}^{n-1} w_i (\Sigma w)_i}{w^T \Sigma w} = 1$$
   - **Signed / hedged portfolios**: For long-short or hedged books, individual positions can legitimately exhibit negative $\mathrm{MRC}_i$, $\mathrm{CTR}_i < 0$, and $r_i < 0$ (indicating a risk-reducing hedge that lowers $\sigma_p$), while $\sum_i \mathrm{CTR}_i = \sigma_p$ and $\sum_i r_i = 1$ remain exact.

### 2.2 Zero-Variance, Non-PSD & Degenerate-Weight Guards

| Condition | `portfolio_variance` | `portfolio_vol` | `marginal_risk_contribution` | `risk_contributions` ($r_i$) |
|---|---|---|---|---|
| Empty universe ($n = 0$) | `Ok(0.0)` | `Ok(0.0)` | `Ok(vec![])` | `Ok(vec![])` |
| Zero weights ($w = \mathbf{0}$) or zero variance ($\sigma_p^2 \le 10^{-300}$, e.g. $w \in \ker(\Sigma)$) | `Ok(var)` (`0.0`) | `Ok(0.0)` | `Ok(vec![0.0; n])` (no division by zero) | `Ok(vec![0.0; n])` (no `0/0` NaN) |
| Tiny negative floating-point roundoff ($-10^{-12} \le \sigma_p^2 < 0.0$) | `Ok(var)` (raw quadratic form) | `Ok(0.0)` | `Ok(vec![0.0; n])` | `Ok(vec![0.0; n])` |
| Materially negative variance ($\sigma_p^2 < -10^{-12}$, non-PSD $\Sigma$) | `Ok(var)` (raw quadratic form) | `Err(ComputationFailed)` | `Err(ComputationFailed)` | `Err(ComputationFailed)` |
| Non-finite input or overflowed dot product | `Err(InvalidInput / ComputationFailed)` | `Err(InvalidInput / ComputationFailed)` | `Err(InvalidInput / ComputationFailed)` | `Err(InvalidInput / ComputationFailed)` |

- **Zero-weight asset invariance**: Any asset $i$ with $w_i = 0.0$ produces exact $\mathrm{CTR}_i = 0.0$ and $r_i = 0.0$ (while its $\mathrm{MRC}_i = (\Sigma w)_i / \sigma_p$ remains well-defined and measures the marginal volatility impact of adding a small position in asset $i$).

---

## 3. Complexity, Numerical Stability & Oracle Tolerances

### 3.1 Time & Space Complexity

Let $n$ be matrix dimension / asset count and $T$ be compact return rows.

| Kernel | Time Complexity | Auxiliary Space |
|---|---|---|
| `project_psd_in_place` (fast path: $\lambda_{\min} \ge \epsilon$) | $O(n^3)$ (Householder + QR eigendecomp) | $O(n^2)$ |
| `project_psd_in_place` (clamped reconstruction) | $O(n^3)$ (eigendecomp + $n^3/2$ upper-tri multiply) | $O(n^2)$ |
| `condition_number` | $O(n^3)$ ($O(1)$ for $n \le 1$) | $O(n^2)$ |
| `shrink_off_diagonal` | $O(n^2)$ | $O(1)$ (in-place) |
| `effective_rank_eigen` | $O(k^3)$ ($O(1)$ for $k \le 1$) | $O(k^2)$ |
| `portfolio_variance` / `portfolio_vol` (dense) | $O(n^2)$ | $O(1)$ (or $O(n)$ with $g = \Sigma w$) |
| `marginal_risk_contribution` / `risk_contributions` (dense) | $O(n^2)$ | $O(n)$ |
| Ex-ante attribution via `CompactCovarianceView` *(future extension)* | $O(Tn)$ | $O(T + n)$ |

### 3.2 Numerical Stability Considerations
- **Symmetrization before eigendecomposition**: Prevents subtle sign flips or drift from upper/lower triangle mismatch in `nalgebra::SymmetricEigen`.
- **Single-pass upper-triangle mirroring**: Ensures reconstructed PSD matrices satisfy `mat[i * n + j] == mat[j * n + i]` at the bit level, preventing downstream Cholesky/Clarabel asymmetry rejections (such as `alfars-book/src/controls.rs`'s explicit `|Sigma[i, j] - Sigma[j, i]| <= solver.tolerance` check).
- **Scale-invariant denominator in `risk_contributions`**: Evaluating $r_i = (w_i g_i) / (w^T g)$ avoids squaring $\sigma_p$ back from $\sqrt{w^T g}$, preserving full 53-bit significand precision even when $\sigma_p^2 \sim 10^{-8}$ (daily bond volatility).
- **Conditioning limit**: Symmetric QR eigendecomposition computes eigenvalues to backward error $O(\epsilon_{\text{mach}} \|S\|_2)$. When $\kappa_2(S) \gtrsim 10^{12}$, relative accuracy of $\lambda_{\min}$ degrades by $\kappa_2(S) \cdot \epsilon_{\text{mach}}$; `project_psd_in_place` with relative floor $\epsilon \ge 10^{-12} \lambda_{\max}$ caps the post-projection condition number strictly at $\kappa_2(\hat{S}) \le 10^{12}$.

### 3.3 Pure-NumPy Oracle Verification Tolerances (`cov_and_neutralize_oracle.py`)
Verified offline in `py-alfars/tests/oracles/cov_and_neutralize_oracle.py` using pure NumPy + Python stdlib only (zero `scipy`, zero `sklearn`, zero `alfars` imports):

| Verification Target | Reference Implementation | Tolerance |
|---|---|---|
| `project_psd_in_place` | `w, V = np.linalg.eigh(0.5*(A + A.T))`, `eff = max(abs_floor, rel_floor * w[-1])`, `V @ np.diag(np.maximum(w, eff)) @ V.T` | `abs_tol = 1e-12`, bit-exact symmetry (`0.0`), $\min \lambda(\hat{S}) \ge \epsilon - 10^{-14}$, Frobenius optimality check |
| `condition_number` | `w = np.abs(np.linalg.eigvalsh(0.5*(A + A.T)))`, `w.max() / w.min()` (returning `None` if `w.min() < 1e-300` or `w.max() <= 0`) | `rel_tol = 1e-11` (up to $\kappa \le 10^{10}$); exact `None` on singular / zero fixtures |
| `shrink_off_diagonal` | `(1 - alpha) * S + alpha * np.diag(np.diag(S))` | `abs_tol = 1e-15`, exact diagonal invariance (`0.0`) |
| `effective_rank_eigen` | `lp = np.maximum(np.linalg.eigvalsh(0.5*(C + C.T)), 0.0)`, `np.clip(lp.sum()**2 / (lp**2).sum(), 1.0, k)` + analytical equicorrelated $k / (1 + (k - 1)\rho^2)$ | `abs_tol = 1e-12` (exact `1.0` on rank-1, exact `k` on $I_k$) |
| `portfolio_variance`, `portfolio_vol`, `marginal_risk_contribution`, `risk_contributions` | Direct NumPy `g = Sigma @ w`, `var = w @ g`, `vol = np.sqrt(var)`, `mrc = g / vol`, `ctr = w * mrc`, `rc = (w * g) / var` | `abs_tol = 1e-12`; Euler residuals $\|\sum \mathrm{CTR}_i - \sigma_p\| \le 10^{-12}$, $\|\sum r_i - 1\| \le 10^{-12}$; exact `0.0` vector on $w = \mathbf{0}$ |
