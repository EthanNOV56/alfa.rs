# `alfars-expr` Cross-Sectional Binning, Row Preprocessing, FWL Neutralization & Multivariate Regression Solvers

> Layer: **L2 Pure-Compute Expression Plane (`alfars-expr`)** · Governing ADR: [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md) · Architecture: [alfars-expr.md](../../../architecture/modules/l2/alfars-expr.md)

This document specifies the exact `u128` rational quantile binning engine (`cs_qcut` / `cs_qbucket`), the stateless cross-sectional row preprocessing and $O(N \cdot k^2)$ Frisch-Waugh-Lovell (FWL) weighted orthogonalization kernels absorbed into `kernels::cs`, and the dual multivariate regression architecture combining equilibrated column-scaled Householder QR (`numerics::qr`) with Bareiss fraction-free exact `BigInt` normal-equation solvers (`numerics::regression`).

---

## 1. Exact `u128` Rational Quantile Binning (`cs_qcut` & Unified `cs_qbucket`)

### 1.1 Exact Integer-Rational Average-Rank Formula
Given a cross-sectional slice of length $N$ containing `count` finite observations and target bin count $B = \text{bins} \ge 2$:

1. **Input validation**:
   - Reject `bins < 2` (`FactorError::ContractViolation`).
   - In the Rust `cs_qcut(&[Option<f64>], bins)` surface, reject any `Some(v)` where `!v.is_finite()` (`FactorError::Numerical`); `None` entries map to `None`. If `count == 0`, return all `None` (not an error).
2. **Sort & tie-group scan ($O(N \log N)$)**:
   - Collect `(value, original_idx)` for all present finite observations (canonicalizing `-0.0` → `0.0`) and sort stably ascending by value.
   - Partition into maximal equal-value tie runs $[\text{pos}, \text{end})$ (0-based, half-open).
   - The 1-based average rank of tie group $[\text{pos}, \text{end})$ is:
     $$\bar{r} = \frac{(\text{pos} + 1) + \text{end}}{2} = \frac{\text{pos} + \text{end} + 1}{2} \implies 2(\bar{r} - 1) = \text{pos} + \text{end} - 1$$
3. **Exact `u128` bin assignment (zero floating-point rounding drift)**:
   $$\text{label} = \min\!\left(\left\lfloor \frac{(\text{pos} + \text{end} - 1) \cdot B}{2 \cdot \text{count}} \right\rfloor,\ B - 1\right) \in \{0, 1, \dots, B - 1\}$$
   Computed strictly with `u128::checked_mul` and integer division `/ (2u128 * count as u128)`, then clamped to `0..=B - 1`.

### 1.2 Eliminating `f64` Boundary Drift via `cs_qbucket(x, k) = cs_qcut + 1`
Baseline `crates/alfars-expr/src/kernels.rs:5406` implemented `cs_qbucket_panel` separately using floating-point division `(((rank_avg - 1.0) * kf) / nf).floor().clamp(0.0, max_b) + 1.0`. Floating-point evaluation suffers two defects:
- **Exact-boundary under-flooring**: When $(\bar{r} - 1) \cdot B / \text{count}$ equals an exact integer $m$ (e.g., $N = 10, B = 5, \text{pos} = 2 \Rightarrow 2 \cdot 5 / 10 = 1$, or non-power-of-two denominators such as $N = 30, B = 10$), intermediate rounding in `f64` can yield $m - 2^{-53}$, which `.floor()` drops to $m - 1$—silently shifting assets into the wrong quantile bucket.
- **Precision loss above $2^{53}$**: Casting large `bins` to `f64` loses integer granularity.

Under ADR-010:
- `kernels::cs::cs_qcut` is the **single authoritative binning engine** (0-based `0..=bins - 1` for Rust callers).
- The sole 1-based DSL operator `cs_qbucket(x, k)` ($1..=k$) delegates directly to `cs_qcut + 1` on each contiguous row slice, deleting the approximate `f64` duplicate in `kernels.rs:5406`.
- Quarantined portfolio-weight carriers in `legacy::qcut` (`QcutLabels`, `FactorWeightMatrix`, `signed_top_bottom_*`) delegate binning exclusively to `kernels::cs::cs_qcut`, while the one-session causal lag primitive `lag_factor_panel_once` (carrying both `raw.values[t - 1]` and `raw.missing[t - 1]` to row `t >= 1` with zero same-day membership peek) stays in core `eval` (preserving `kernels`' zero-`alfars-data` invariant).

---

## 2. Stateless Cross-Sectional Row Preprocessing Kernels (`kernels::cs`)

ADR-010 eliminates dead `cs.rs` and converges **five** parallel cross-sectional row transform stacks (`alfars-lab/src/factor_postprocess.rs`, `alfars-strat/src/model/linear_wf.rs`, `alfars-strat/src/synthesis.rs`, `alfars-lab/src/strat_factor_benchmarks.rs`, plus duplicate `norm_ppf` copies) into stateless contiguous-row primitives in `kernels::cs`.

### 2.1 Cross-Sectional Winsorization (`MAD`, `Sigma`, `Quantile`)
All three winsorizers operate in-place on the active finite slice `vals: &mut [f64]` of length $m$:

- **Linear-interpolated empirical quantile (`sorted_quantile(sorted, q)`)**:
  - Given sorted non-empty finite slice of length $m$ and $q \in [0, 1]$:
    $$\text{pos} = q \cdot (m - 1), \quad \text{lo} = \lfloor \text{pos} \rfloor, \quad \text{hi} = \min(\text{lo} + 1, m - 1), \quad f = \text{pos} - \text{lo}$$
    $$\hat{Q}(q) = x_{(\text{lo})} + f \cdot (x_{(\text{hi})} - x_{(\text{lo})})$$
- **Scaled MAD (`WinsorizeSpec::Mad(k)`, $k > 0$)**:
  1. Sort a copy of `vals` via `f64::total_cmp` and compute $\tilde{m} = \hat{Q}(0.5)$.
  2. Compute $d_i = |x_i - \tilde{m}|$, sort `abs_dev`, and compute $\text{MAD} = \hat{Q}_d(0.5)$.
  3. Scale by normal-consistency constant `MAD_NORMAL_SCALE = 1.4826`: $\Delta = k \cdot 1.4826 \cdot \text{MAD}$.
  4. **Degenerate guard**: If $\text{MAD} == 0.0$ (over 50% tied values), leave `vals` completely unchanged; otherwise clamp each $x_i$ to $[\tilde{m} - \Delta, \tilde{m} + \Delta]$.
- **Standard Deviation (`WinsorizeSpec::Sigma(k)`, $k > 0$)**:
  - For $m > 1$, compute sample mean $\bar{x}$, sample standard deviation $s$ (`ddof = 1`), and row magnitude scale $S = \max_i |x_i|$.
  - **Degenerate guard**: Clamp to $[\bar{x} - k s, \bar{x} + k s]$ **only when** $S > 0$ and $s > 10^{-12} \cdot S$ (preventing constant or near-constant cross-sections from being distorted by floating-point rounding noise).
  - Note: The DSL operator `cs_winsor(x, n_sigma)` additionally computes bounds in affine-equivariant centered unit-scale coordinates (`normalized_centered` + exact `nanstd`) so unclamped values are preserved **bit-for-bit** even under extreme offsets ($10^{12} + \epsilon$) or subnormals.
- **Empirical Quantile (`WinsorizeSpec::Quantile(q_lo, q_hi)`, $0 \le q_{\text{lo}} < q_{\text{hi}} \le 1$)**:
  - Sort a copy of `vals`, compute $\text{lo} = \hat{Q}(q_{\text{lo}})$ and $\text{hi} = \hat{Q}(q_{\text{hi}})$, and clamp every $x_i$ to $[\text{lo}, \text{hi}]$.

### 2.2 $O(N \cdot k^2)$ Frisch-Waugh-Lovell (FWL) Weighted Group + Covariate Orthogonalization
Factor neutralization regresses a factor $y \in \mathbb{R}^m$ on $G$ mutually exclusive industry dummies $D \in \{0, 1\}^{m \times G}$ plus $k$ continuous style/size covariates $X \in \mathbb{R}^{m \times k}$ under diagonal weights $W = \operatorname{diag}(w_1, \dots, w_m)$ (`RegressWeightSpec::Ols` $\Rightarrow w_i = 1$, `RegressWeightSpec::SqrtMv` $\Rightarrow w_i = \sqrt{\text{mv}_i}$). Forming and inverting $([D, X]^T W [D, X])$ costs $O(m (G + k)^2 + (G + k)^3)$ (e.g., $G = 134$ for Shenwan L2). By the **Frisch-Waugh-Lovell theorem**, orthogonalizing against $D$ first and then against the $D$-residualized covariates $\tilde{X} = M_D X$ yields the **exact same residual** in $O(m \cdot k^2)$ time:

```mermaid
flowchart TB
    IN["Active Cross-Section Inputs (row t): active_idx, lagged_mv, lagged_ind, extra_covs, cfg"] --> F1["1. Eligibility and Singleton Filter: drop invalid mv/covs/industry and singleton groups (count < 2)"]
    F1 --> DOF{"Degrees of Freedom: m <= active_buckets + n_cont ?"}
    DOF -- "Yes (zero_dof = true)" --> Z["Record zero_dof = true (project_with_basis returns 0.0 vector)"]
    DOF -- "No" --> SA["2. FWL Step A — Weighted Within-Group Demeaning O(m * k): subtract group weighted mean per covariate"]
    SA --> SB["3. FWL Step B — 2-Pass Weighted MGS O(m * k^2): drop rank-deficient cols, store (q_k, norm2_k) in FwlRowBasis"]
    SB --> PR["4. Factor Projection — project_with_basis(basis, y) O(m * k): demean y by group then 2-pass project off span(Q)"]
```

Key algorithmic and numerical stability details:
- **Nonlinear size covariate (`SizeSpec::CircMvNl`)**: Appends both $x_1 = \ln(\text{mv})$ and weighted standardized cubic $x_2 = z^3$ where $z = (x_1 - \mu_w) / \sigma_w$ using `sum_w_total.max(1e-18)` (emitting $x_2 = 0.0$ when $\sigma_w \le 10^{-12}$ so constant-cap cross-sections stay well-behaved).
- **Zero-weight & singleton stability**:
  - When industry neutralization is enabled, singleton buckets (`grp_counts[g] < 2`) have zero residual degrees of freedom and are explicitly dropped to `MissingReason::Missing` before basis construction.
  - Zero-weight groups guard division via `inv_w = if sw > 0.0 { 1.0 / sw } else { 0.0 }`.
- **Two-pass re-orthogonalized Weighted Modified Gram-Schmidt ("twice is enough")**:
  - Standard single-pass MGS loses orthogonality proportional to $\kappa(X) \cdot \epsilon_{\text{mach}}$ when style covariates are nearly collinear (e.g., `log_mv` and `log_mv^3` or correlated Barra exposures).
  - Running **two full passes** over previously accepted basis vectors `(q_k, qk_norm2)` guarantees weighted orthogonality $|\langle q_j, q_k \rangle_W| / (\|q_j\|_W \|q_k\|_W) < 10^{-14}$ and residual orthogonality $< 10^{-12}$ against all industry dummies and covariates.
  - **Rank-deficiency drop guard**: A covariate column is skipped prior to orthogonalization if `!(orig_norm2.is_finite() && orig_norm2 > 1e-18)`, and dropped after the 2 MGS passes if `!(norm2.is_finite() && norm2 > 1e-18 * orig_norm2.max(1.0))`—gracefully handling collinear or constant covariates without failing the cross-section.
- **Cross-factor `FwlRowBasis` caching**:
  - `FwlRowBasis { dropped_assets, kept_positions, reg_assets, reg_g, reg_w, n_b, sum_w, zero_dof, ortho }` depends **strictly** on `(active_idx, lagged_mv, lagged_ind, n_industries, extra_covs, cfg)` and **never** on factor values $y$.
  - When post-processing $F$ factors on the same date $t$, caching `FwlRowBasis` by `active_idx` in a per-date `HashMap<Vec<usize>, FwlRowBasis>` amortizes the $O(m \cdot k^2)$ basis build once across all factors sharing a mask, reducing per-factor neutralization to $O(m \cdot k)$ with bit-exact parity and zero cross-factor leakage.

### 2.3 Standardization (`ZScore`, `Rank`, `RankGauss`) & Imputation
After optional winsorization and FWL projection, `kernels::cs` provides unified standardization and missing-value imputation primitives:

| Transform | Formula over $m$ Active Finite Values | Degenerate / Scale Guard | Consolidated Callers |
|---|---|---|---|
| **Z-Score (`ddof = 1`)** | $z_i = \frac{x_i - \bar{x}}{s}$, $s = \sqrt{\frac{1}{m-1}\sum (x_i - \bar{x})^2}$ | $\epsilon = 10^{-12} \cdot y_{\text{scale}}$ (or `1e-15` in legacy synthesis/bench callers); if `zero_dof \|\| m <= 1 \|\| s <= eps` → `0.0` (preserving `NaN` on missing cells) | `factor_postprocess`, `linear_wf`, `synthesis`, `strat_factor_benchmarks` |
| **Average Rank** | Canonicalize `-0.0 -> 0.0`, sort via `total_cmp`; for tie group $[i, j)$, 0-based average rank $\bar{r}_0 = \frac{i + j - 1}{2}$. Variants: $[-1, 1]$ via $2\frac{\bar{r}_0}{m-1} - 1$ (`StandardizeSpec::Rank`), $[-0.5, 0.5]$ via $\frac{\bar{r}_0}{m-1} - 0.5$ (`linear_wf::CsRank`), $[0, 1]$ via $\frac{\bar{r}_0}{m-1}$ (`cs_rank`, `synthesis::assign_percentiles`) | `m == 1` → midpoint (`0.0` for centered, `0.5` for `[0, 1]`, or `NaN` in `synthesis::assign_percentiles` where $m < 2$) | `factor_postprocess`, `linear_wf`, `synthesis`, `kernels::cs` |
| **Blom / Van der Waerden `RankGauss`** | $p_i = \frac{\bar{r}_0 + 0.5}{m} = \frac{i + j}{2m} \in (0, 1)$, then $z_i = \Phi^{-1}(p_i)$ | Delegates exclusively to L0 **`alfars_finmath::norm_inv_scalar(p)`** (Acklam rational approximation + single tail-accurate Halley refinement using `(1 - p) - norm_cdf(-x)` for $p > 0.5$, accuracy $< 10^{-14}$), deleting both duplicate `norm_ppf` copies (`kernels.rs:1875`, `factor_postprocess.rs:500`) | `factor_postprocess`, `linear_wf`, `kernels::cs::cs_rank_gauss` |
| **CS Missing Imputation (`ImputePolicy`)** | Applied after universe masking (`mask[i] == false` → `NaN`) and CS transform: `Zero` fills active non-finite cells with `0.0`; `Median` sorts finite transformed values and fills with `finite[mid]` (odd) or `0.5 * (finite[mid - 1] + finite[mid])` (even; `0.0` if empty); `Drop` leaves active non-finite as `NaN` | Inactive (`mask[i] == false`) entries **always** remain `NaN` | `linear_wf::transform_and_impute_cs_row` |

---

## 3. Multivariate & Cross-Sectional Linear Solvers (`numerics::{qr, regression}`)

`alfars-expr` isolates two complementary linear regression engines behind `numerics::qr` and `numerics::regression` so floating-point high-degree/large-$N$ problems run fast with optimal conditioning while exact-contract operators guarantee single-rounded bit-exactness.

### 3.1 Equilibrated Column-Scaled Householder QR (`numerics::qr` / `ols_qr.rs`)
Solves $\min_{\beta \in \mathbb{R}^p} \|A \beta - b\|_2$ for column-major $A \in \mathbb{R}^{n \times p}$ ($n \ge p \ge 1$) with **strict full-rank enforcement** (never ridge, never epsilon repair, never silent pseudo-inverse):

1. **Column equilibration ($O(n p)$)**:
   - For each column $j \in 0..p$, compute $\|a_j\|_2^2$. If `!norm2.is_finite() || norm2 <= 1e-60`, fail closed (`None`).
   - Scale $D_{jj} = \|a_j\|_2$ and form unit-norm columns $\tilde{a}_j = a_j / D_{jj}$, minimizing artificial column-scale ill-conditioning (e.g., mixing returns $\sim 10^{-2}$ with market-cap $\sim 10^{11}$).
2. **In-place Householder triangularization ($O(n p^2)$)**:
   - For $j = 0 \dots p - 1$:
     - Compute sub-column norm $\nu = \|\tilde{a}_{j:n, j}\|_2$; if `!norm2.is_finite() || norm2 == 0.0`, return `None`.
     - Choose sign-avoiding reflector diagonal $\alpha = -\operatorname{sgn}(\tilde{a}_{jj}) \cdot \nu$ ($\operatorname{sgn}(0) = +1$) so $v_0 = \tilde{a}_{jj} - \alpha$ suffers zero subtractive cancellation.
     - Store $R_{jj} = \alpha$. With $v = [v_0, \tilde{a}_{j+1:n, j}]^T$ and $\tau = 2 / \|v\|_2^2$:
       - Apply $(I - \tau v v^T)$ to every remaining column $k \in (j+1)..p$, recording $R_{jk} = \tilde{a}_{jk}$ after reflection.
       - Apply $(I - \tau v v^T)$ to the right-hand side $b_{j:n}$.
3. **Strict full-rank guard**:
   - Let $d_{\max} = \max_{0 \le j < p} |R_{jj}|$. Reject (`None`) if $d_{\max} \le 0$, non-finite, or if **any** column satisfies:
     $$|R_{jj}| \le 10^{-10} \cdot d_{\max} \cdot \sqrt{n}$$
4. **Back-substitution & unscaling ($O(p^2)$)**:
   - Solve upper-triangular $R \beta_s = b_{0:p}$ in reverse order $j = p - 1 \dots 0$, verify finiteness, and recover $\beta_j = \beta_{s,j} / D_{jj}$.

#### Operators Built on `qr_solve_full_rank`
- **Rolling multivariate OLS / WLS (`ts_multi_{ols,wls}_{beta,resid,rsquare}`)**:
  - Causal window $[t - w + 1, t]$ over jointly finite rows with strictly positive finite weights ($w_j > 0$); requires $m \ge \max(\text{min\_samples}, p + 1)$ (`Resid` additionally requires current row $t$ to be eligible).
  - Applies row-wise $\sqrt{w_j}$ scaling to $y$, intercept column (`1`), and predictors $X$ before calling `qr_solve_full_rank`.
  - Weighted $R^2$ guards constant responses with scale-aware floor $\text{sst\_floor} = \max\!\big(10^{-30},\ (\sum w_j) \cdot (10^{-12} \cdot \overline{|y|}_w)^2\big)$ and clamps $1 - \text{SSE}/\text{SST}$ to $[0, 1]$.
- **Rescaled rolling polynomial OLS (`ts_poly_{coef,resid,rsquare,ols}`, `degree <= 12`)**:
  - Direct Vandermonde matrices $[1, s, s^2, \dots, s^d]$ over $s \in [0, w-1]$ have condition number growing exponentially as $O(w^d)$ and become numerically singular for $w \ge 60, d \ge 6$.
  - Rescales local index $s \in 0..m_{\text{win}}$ onto $u = a s - 1 \in [-1, 1]$ where $a = \frac{2}{m_{\text{win}} - 1}$, solves $\gamma$ in the well-conditioned $[1, u, \dots, u^d]$ basis via `qr_solve_full_rank`, evaluates current-bar fit at $u = 1$ simply as $\hat{y}_t = \sum_{m=0}^d \gamma_m$, and maps back to canonical $[1, s, \dots, s^d]$ coefficients via the exact binomial transform:
    $$c_k = a^k \sum_{m=k}^{d} \gamma_m \binom{m}{k} (-1)^{m-k}$$
- **Cross-sectional `cs_regbetas_row` & `cs_ind_cap_neu_row`**:
  - `cs_regbetas_row`: fits `[1?, x_1, ..., x_k]` with default `min_obs = 30`, `min_n = max(min_obs, p + 1)`, and broadcasts $\beta_{\text{coef\_idx}}$ across the date row.
  - `cs_ind_cap_neu_row`: extracts sorted unique finite industry categories via `total_cmp`, constructs reference-dropped one-hot dummies ($p = 2 + (G - 1)$ columns: `[1, size, ind_1, ..., ind_{G-1}]` with optional `size = ln(cap)`), solves via `qr_solve_full_rank`, and emits finite residuals (normalizing `-0.0` → `0.0`).
- **Centered 2-pass MGS contrast (`cs_regresi_f64` vs. `cs_neutralize_f64`)**:
  - Both demean $y$ and $X$ first (FWL intercept elimination) and run 2-pass MGS ($O(m \cdot k^2)$).
  - `cs_regresi_f64` is **strict full-rank**: any column with `orig_norm2 <= 1e-24` or post-MGS `norm2 <= 1e-18 * orig_norm2` fails the entire cross-section to `NaN` (matching OLS contract).
  - `cs_neutralize_f64` is **collinearity-tolerant**: skips zero-variance / collinear columns (`norm2 <= 1e-18 * max(orig_norm2, 1.0)`) and emits `0.0` when $m \le \text{rank} + 1$ (matching neutralization semantics).

### 3.2 Bareiss Fraction-Free Exact `BigInt` Normal-Equation Solver (`numerics::regression`)
Used by exact-contract operators (`ts_regresi`, `ts_regresi2`, `ts_regresi3`, `ts_regbeta2`, `ts_regbeta3`, `cs_regresi*`, `cs_regbeta3_{1,2,3}`) to guarantee **bit-exact** outputs over finite dyadic `f64` inputs with **single IEEE-754 ties-to-even rounding** and zero intermediate floating-point drift:

1. **Exact dyadic design encoding (`encode_design`)**:
   - Predictor values $x_{ij}$ and responses $y_i$ are encoded as exact integers $X_{ij} = x_{ij} \cdot 2^{1074}$ and $Y_i = y_i \cdot 2^{1074}$ via `finite_binary_integer`.
   - When `with_intercept = true`, column `0` is encoded as `BigInt::one()` (unscaled `1`). Consequently, in the normal equations $(A^T W A) \hat{\theta} = A^T W Y$:
     - Predictor slopes $\hat{\beta}_j = \text{numerators}[j] / \text{denominator}$ ($j \ge 1$, or all $j$ when through-origin) have exact binary exponent **`0`** ($2^{1074}$ cancels between $X_{ij}$ and $Y_i$), so `ExactFit::coefficient(j)` rounds via `rounded_f64_from_big_ratio(..., 0)`.
     - The intercept numerator carries scale $2^{1074}$, so `ExactFit::residual_numerator` computes $\text{den} \cdot Y_i - \sum_j \text{num}_j \cdot \text{design}_{ij}$ uniformly at scale $2^{-1074}$, and `ExactFit::residual` rounds once via `rounded_f64_from_big_ratio(..., -1074)`.
   - Objective WLS weights $w_i > 0$ are encoded literally as `finite_binary_integer(w_i)` (never $\sqrt{w_i}$, which would leave the rational domain); $w_i$'s factor $2^{1074}$ cancels identically between $A^T W A$ and $A^T W Y$.

2. **Bareiss fraction-free elimination on PSD Gram matrices (`solve_equations`)**:
   - The normal-equation Gram matrix $G = A^T W A \in \mathbb{Z}^{p \times p}$ is symmetric positive semidefinite.
   - **Zero pivoting theorem**: $G$ is nonsingular **if and only if** $G \succ 0$, which implies every leading principal minor $p_k = \det(G_{0..=k, 0..=k}) > 0$. Therefore **no row pivoting is ever required**; encountering a zero pivot $A^{(k)}_{k,k} = 0$ at any stage $k \in 0..p$ is an exact necessary and sufficient certificate of rank deficiency → immediately returns `None` (`NaN`), never a ridge repair.
   - Augmented matrix $M^{(0)} = [G \mid A^T W Y] \in \mathbb{Z}^{p \times (p+1)}$ eliminates in $p - 1$ stages with $p_{-1} = 1$:
     $$M^{(k+1)}_{i,j} = \frac{M^{(k)}_{i,j} \cdot M^{(k)}_{k,k} - M^{(k)}_{i,k} \cdot M^{(k)}_{k,j}}{p_{k-1}}, \qquad p_k = M^{(k)}_{k,k} \quad (i > k,\ j > k)$$
   - By Sylvester's determinant identity, every division by $p_{k-1}$ is **mathematically exact** (`remainder == 0`), keeping intermediate integer bit-length bounded by $O(p \cdot B)$ rather than $O(2^p \cdot B)$!
   - **Common-denominator exact back-substitution**: Traverses $r = p - 1 \dots 0$, maintaining a single common `denominator` (normalized positive) and exact integer `numerators[0..p]` without ever dividing or rounding until `ExactFit::coefficient` or `ExactFit::residual` emits the final `f64`.

3. **Incremental sliding Gram updates & grouped cross-sectional dispatch**:
   - **Rolling (`RollingEquations::update`)**: Maintains $(G, A^T Y, \text{count})$ incrementally across window $[t - w + 1, t]$ by adding the rank-1 outer product of entering eligible row $t$ and subtracting expiring eligible row $t - w$ in $O(p^2)$ `BigInt` ops (never rescanning $w$ rows), then invokes `solve_equations` in $O(p^3)$ `BigInt` ops when `count >= k + 1` (`ts_regresi` also requires row $t$ eligible).
   - **Cross-sectional (`regression_cs`)**:
     - `cs_residual` (`cs_regresi*`): filters jointly finite rows (plus $w_i > 0$ and non-NaN group key), partitions via deterministic `partition_by_key_rows` (exact `f64` equality with `-0.0 == +0.0`, stable member ordering, groups ordered by least member index), requires `cell.len() >= k + 2`, solves with intercept via `solve_rows`, and writes each member's single-rounded residual.
     - `cs_through_origin_coefficient` (`cs_regbeta3_{1,2,3}`): solves through-origin (`with_intercept = false`, `min = max(3, k)`) per group and broadcasts the exact coefficient to **every** finite-key member of the group (including members whose own $y_i$ or $x_i$ is `NaN`).

---

## 4. Complexity & Solver Selection Matrix

Let $N$ be cross-sectional breadth, $m \le N$ active observations, $G$ industry groups, $k$ continuous covariates, $p$ total design columns, $T$ dates, $w$ rolling window width, and $B_{\text{int}}$ average `BigInt` word count.

| Algorithm / Solver | Precision & Rank Policy | Time Complexity | Auxiliary Space |
|---|---|---|---|
| `cs_qcut` / `cs_qbucket` (`u128` rational) | Exact integer-rational average rank; 0 float drift | $O(N \log N)$ per date | $O(N)$ |
| `winsorize_in_place` (`Mad` / `Quantile`) | Linear-interpolated quantile; `MAD == 0` no-op | $O(m \log m)$ per date | $O(m)$ |
| `winsorize_in_place` (`Sigma`) / `ZScore` | `ddof = 1`; relative scale guard $10^{-12} S$ | $O(m)$ per date | $O(1)$ |
| `Rank` / `RankGauss` (`alfars_finmath::norm_inv_scalar`) | Average ties; $\Phi^{-1}$ accurate to $< 10^{-14}$ | $O(m \log m)$ per date | $O(m)$ |
| `build_fwl_row_basis` + `project_with_basis` | Exact FWL + 2-pass weighted MGS ($< 10^{-12}$ ortho); collinearity-tolerant drop | Build: $O(m \cdot k^2)$; Project: $O(m \cdot k)$ (independent of $G$!) | $O(m \cdot k + G)$ |
| `qr_solve_full_rank` (Equilibrated Householder QR) | `f64`; strict full-rank $|R_{jj}| > 10^{-10} d_{\max}\sqrt{n}$ | $O(n \cdot p^2)$ per fit | $O(n \cdot p + p^2)$ |
| `ts_multi_ols` / `ts_poly_ols` | Equilibrated QR (`u in [-1, 1]` rescaling + binomial map for poly) | $O(T \cdot w \cdot p^2)$ per series | $O(w \cdot p + p^2)$ |
| `cs_ind_cap_neu_row` | Equilibrated QR on `[1, size, ind_dummies]`, strict full-rank | $O(m \cdot (G + 1)^2)$ per date | $O(m \cdot G)$ |
| `RollingEquations` + Bareiss `solve_equations` | **Bit-exact** single-rounded dyadic `BigInt`; zero-pivot exact singularity | $O\big(T \cdot (p^2 + p^3) \cdot M(p \cdot B_{\text{int}})\big)$ | $O(p^2 \cdot p \cdot B_{\text{int}})$ |
| `regression_cs::{cs_residual, cs_through_origin_coefficient}` | **Bit-exact** single-rounded dyadic `BigInt`; optional objective WLS & exact groups | $O\big((m \cdot p^2 + G_{\text{act}} \cdot p^3) \cdot M(p \cdot B_{\text{int}})\big)$ per date | $O(p^2 \cdot p \cdot B_{\text{int}} + m)$ |
