# `alfars-risk` Covariance Estimation, $O(TN)$ Ledoit-Wolf Shrinkage & Masked-Window Slicing

> Layer: **L2 Pure-Compute Risk Modeling Plane (`alfars-risk`, Depth 0 Allocation Root)** · Governing ADR: [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md) · Architecture: [alfars-risk.md](../../../architecture/modules/l2/alfars-risk.md)

This document specifies the ex-ante covariance estimation algorithms owned by `alfars-risk::cov` (`dense`, `compact`, `masked`): unified dense and low-rank compact $O(TN)$ Ledoit-Wolf shrinkage toward scaled identity $\mu I$, overflow-safe workspace byte accounting, NaN-preserving pairwise Ledoit-Wolf and EWMA covariance estimators with spectral PSD floors, complete-case sample covariance and masked diagonal variance (`ddof = 1`), and masked-window slicing with finite-observation gating absorbed from `alfars-lab`.

---

## 1. Unified Dense & Compact $O(TN)$ Ledoit-Wolf Shrinkage (`cov::{dense, compact}`)

Both dense `CovarianceView` and low-rank `CompactCovarianceView` implement the analytical Ledoit & Wolf (2004) linear shrinkage estimator toward the scaled identity target $\mu I_N$, matching `sklearn.covariance.LedoitWolf(assume_centered=False)` identically on finite complete return matrices.

### 1.1 Input Contract & Sample Centering
Given a complete finite return matrix $R \in \mathbb{R}^{T \times N}$ stored row-major (`returns[t * N + i]` for date $t \in 0..T$ and asset $i \in 0..N$):

1. **Preconditions**:
   - $N \ge 1$, `minimum_observations >= 2`, `lookback_sessions >= minimum_observations`, and `minimum_observations <= T <= lookback_sessions`.
   - `T.checked_mul(N) == Some(returns.len())` and every entry $R_{t, i}$ is finite (fail-closed `RiskError::InvalidInput` on any NaN, infinity, or shape overflow).
2. **Column centering ($O(TN)$)**:
   $$\bar{r}_i = \frac{1}{T} \sum_{t=0}^{T-1} R_{t, i}, \qquad X_{t, i} = R_{t, i} - \bar{r}_i \qquad (t \in 0..T,\; i \in 0..N)$$
   Let $x_t \in \mathbb{R}^N$ denote row $t$ of the centered matrix $X \in \mathbb{R}^{T \times N}$.
3. **MLE empirical covariance (`ddof = 0`) & scaled-identity target**:
   $$S = \frac{1}{T} X^T X, \qquad e_i = S_{ii} = \frac{1}{T} \sum_{t=0}^{T-1} X_{t, i}^2, \qquad e_{\text{sum}} = \operatorname{tr}(S) = \sum_{i=0}^{N-1} e_i, \qquad \mu = \frac{\operatorname{tr}(S)}{N} = \frac{e_{\text{sum}}}{N}$$

### 1.2 Exact $O(TN)$ Algebraic Reduction for $\beta_{\text{raw}}$ (Eliminating the Legacy $O(TN^2)$ Triple Loop)
Ledoit & Wolf (2004) define the Frobenius distance $\delta$ between $S$ and $\mu I_N$, and the asymptotic variance proxy $\bar{\beta}^2$ of sample covariance entries:

$$\delta = \frac{1}{N} \|S - \mu I_N\|_F^2, \qquad \bar{\beta}^2 = \frac{1}{N T^2} \sum_{t=0}^{T-1} \left\|x_t x_t^T - S\right\|_F^2$$

**Exact expansion of $\delta$**:
Let $\delta_{\text{raw}} = \|S\|_F^2 = \sum_{i=0}^{N-1} \sum_{j=0}^{N-1} S_{ij}^2 = \operatorname{tr}(S^2)$. Then:

$$\delta = \frac{1}{N} \left(\delta_{\text{raw}} - 2 \mu e_{\text{sum}} + N \mu^2\right)$$

**Exact collapse of $\beta_{\text{raw}}$ from $O(TN^2)$ to $O(TN)$**:
Expanding the squared Frobenius norm using $\langle x_t x_t^T, S \rangle_F = x_t^T S x_t$ and $\frac{1}{T}\sum_{t=0}^{T-1} x_t^T S x_t = \operatorname{tr}\!\left(S \cdot \frac{1}{T}\sum_{t=0}^{T-1} x_t x_t^T\right) = \operatorname{tr}(S^2) = \delta_{\text{raw}}$:

$$\begin{aligned}
\sum_{t=0}^{T-1} \left\|x_t x_t^T - S\right\|_F^2
&= \sum_{t=0}^{T-1} \left(\left\|x_t x_t^T\right\|_F^2 - 2 x_t^T S x_t + \|S\|_F^2\right) \\
&= \sum_{t=0}^{T-1} \left\|x_t x_t^T\right\|_F^2 - T \|S\|_F^2
\end{aligned}$$

Now factor the outer-product squared Frobenius norm across indices $(i, j)$:

$$\beta_{\text{raw}} = \sum_{i=0}^{N-1} \sum_{j=0}^{N-1} \sum_{t=0}^{T-1} X_{t, i}^2 X_{t, j}^2 = \sum_{t=0}^{T-1} \left(\sum_{i=0}^{N-1} X_{t, i}^2\right)\!\left(\sum_{j=0}^{N-1} X_{t, j}^2\right) = \sum_{t=0}^{T-1} \left(\|x_t\|_2^2\right)^2$$

Substituting back yields the exact scalar identity:

$$\beta_{\text{cand}} = \frac{\beta_{\text{raw}} / T - \delta_{\text{raw}}}{N \cdot T}$$

- **Compute elimination**: The pre-ADR-012 dense estimator evaluated $\sum_{i=0}^{N-1} \sum_{j=0}^{N-1} \sum_{t=0}^{T-1} X_{t,i}^2 X_{t,j}^2$ in $T N^2$ inner iterations. Replacing it with $\sum_{t=0}^{T-1} (\|x_t\|_2^2)^2$ fuses $\beta_{\text{raw}}$ directly into the $O(TN)$ centering pass — a **$5{,}000\times$ operation reduction** at $N = 5{,}000$ — and ensures dense and compact Ledoit-Wolf share the exact same $\beta_{\text{raw}}$ arithmetic.
- **Shrinkage intensity & degenerate clamping**:
  1. Reject with `RiskError::ComputationFailed` if any of $\{e_{\text{sum}}, \mu, \beta_{\text{raw}}, \delta_{\text{raw}}, \delta, \beta_{\text{cand}}\}$ is non-finite.
  2. Guard tiny negative IEEE-754 cancellation residuals (e.g., $\delta \approx -10^{-32}$ when $S = \mu I_N$, or $\beta_{\text{cand}} \approx -10^{-32}$ on constant rows) by clamping $\delta \leftarrow \max(\delta, 0.0)$ and $\beta \leftarrow \min(\max(\beta_{\text{cand}}, 0.0), \delta)$.
  3. Compute the shrinkage intensity $\hat{\alpha} \in [0, 1]$:
     $$\hat{\alpha} = \begin{cases} 0.0 & \text{if } N = 1 \text{ or } \beta = 0.0 \text{ or } \delta \le 0.0 \\ \operatorname{clip}(\beta / \delta,\ 0.0,\ 1.0) & \text{otherwise} \end{cases}$$
  4. Shrunk covariance matrix:
     $$\hat{\Sigma} = (1 - \hat{\alpha}) S + \hat{\alpha} \mu I_N = \frac{1 - \hat{\alpha}}{T} X^T X + \hat{\alpha} \mu I_N$$
  - Because $S = \frac{1}{T} X^T X \succeq 0$, $\mu \ge 0$, and $\hat{\alpha} \in [0, 1]$, $\hat{\Sigma}$ is guaranteed symmetric positive semidefinite without spectral projection (and strictly positive definite whenever $\hat{\alpha} > 0$ and $\mu > 0$).
  - Exact degenerate branches: $N = 1 \implies \hat{\alpha} = 0.0$, $\hat{\Sigma}_{00} = S_{00}$; all-zero returns $\implies \mu = \delta = \beta = \hat{\alpha} = 0.0$ and $\hat{\Sigma} = 0_{N \times N}$.

### 1.3 Compact $O(T^2 N)$ Gram Identity & $O(TN)$ Quadratic Form (`CompactCovarianceView`)
When $T \ll N$ (typical daily equity estimation: $T = 60$ sessions, $N = 4{,}000\text{--}5{,}000$ stocks), forming the dense $N \times N$ matrix $S$ requires $O(T N^2)$ FLOPs and $8 N^2 \approx 200\text{ MB}$ of memory. `CompactCovarianceView` avoids materializing $S$ entirely by exploiting the cyclic invariance of the matrix trace:

$$\delta_{\text{raw}} = \|S\|_F^2 = \operatorname{tr}\!\left(\left(\frac{1}{T} X^T X\right)^2\right) = \operatorname{tr}\!\left(\left(\frac{1}{T} X X^T\right)^2\right) = \sum_{r=0}^{T-1} \sum_{s=0}^{T-1} \left(\frac{x_r^T x_s}{T}\right)^2$$

- **Exact equivalence**: $\operatorname{tr}((X^T X)^2) = \operatorname{tr}((X X^T)^2)$ holds algebraically for all $X \in \mathbb{R}^{T \times N}$. Because $\beta_{\text{raw}}$, $e_{\text{sum}}$, and $\mu$ depend only on row norms and column sums of squares ($O(TN)$), computing $\delta_{\text{raw}}$ via the $T \times T$ temporal Gram inner products $x_r^T x_s / T$ reduces total Ledoit-Wolf runtime from $O(T N^2)$ to **$O(T^2 N)$** ($83\times$ fewer FLOPs at $T = 60, N = 5{,}000$) and reduces retained memory from $O(N^2)$ to **$O(TN)$** ($83\times$ smaller).
- **Retained low-rank representation**: Stores centered returns $X \in \mathbb{R}^{T \times N}$, `rows = T`, `shrinkage =` $\hat{\alpha}$, and `target =` $\mu$, exposing derived scalars:
  $$\text{scale} = \frac{1 - \hat{\alpha}}{T}, \qquad \text{diagonal} = \hat{\alpha} \mu$$
- **$O(TN)$ quadratic form (`CompactCovarianceView::quadratic(w)`)**:
  $$w^T \hat{\Sigma} w = \text{scale} \cdot \|X w\|_2^2 + \text{diagonal} \cdot \|w\|_2^2 = \frac{1 - \hat{\alpha}}{T} \sum_{t=0}^{T-1} \left(\sum_{i=0}^{N-1} X_{t, i} w_i\right)^2 + \hat{\alpha} \mu \sum_{i=0}^{N-1} w_i^2$$
  Evaluates portfolio variance in $O(TN)$ time and $O(1)$ auxiliary memory, matching dense $w^T \hat{\Sigma} w$ up to floating-point summation reassociation ($\le 10^{-10}$ absolute error; typically $< 10^{-14}$ relative error).
- **Conic QP lift compatibility**: Downstream in `alfars-book`, introducing auxiliary projection variables $z = X w \in \mathbb{R}^T$ rewrites the quadratic objective term as $\text{scale} \cdot \|z\|_2^2 + \text{diagonal} \cdot \|w\|_2^2$, converting a dense $N \times N$ objective Hessian $P$ into a purely diagonal $P$ with $N + T$ nonzeros and reducing KKT fill from $O(N^2)$ to $O(TN)$.
- **Unified read-only view (`CovarianceRef<'a>`)**: Exposes `Dense(&'a CovarianceView)` and `Compact(&'a CompactCovarianceView)` behind a uniform read-only interface (`asset_keys()`, `at()`, `validate_owner()`, `quadratic(w)`), eliminating duplicated dispatch enums in `alfars-book`.

```mermaid
flowchart LR
    R["Complete Returns R (T x N)"] --> C["Center X and Row Norms O(TN): mu, beta_raw"]
    C --> D["Dense Path: S = X^T X / T, O(TN^2)"]
    C --> G["Compact Path: Gram (X X^T / T)^2, O(T^2 N)"]
    D --> LW["Shared LW Scalar Math: delta, beta, alpha_hat"]
    G --> LW
    LW --> DV["CovarianceView: Row-Major Dense Vec (N x N)"]
    LW --> CV["CompactCovarianceView: X (T x N) + scale + diagonal"]
    DV --> REF["CovarianceRef Read-Only Dispatch"]
    CV --> REF
```

### 1.4 Overflow-Safe Workspace Memory Bound Formulas
Risk workspace sizing is centralized in `alfars-risk::cov` using checked `usize::checked_mul` and `usize::checked_add` exclusively (fail-closed `RiskError::InvalidInput` on arithmetic overflow, never wrapping). Let $N = \text{n\_assets}$, $T = \text{n\_sessions}$, and $B_{f64} = \operatorname{sizeof}(\text{f64}) = 8$:

1. **Dense Ledoit-Wolf construction workspace (`dense_lw_workspace_bytes(N, T)`)**:
   Accounts simultaneously for coexisting centered returns, empirical matrix $S$, shrunk covariance $\hat{\Sigma}$, construction copies, axis metadata, and fingerprint/validation scratch (generalizing the fixed-$T=60$ estimator absorbed from `alfars-lab/src/controlled_opt_stream.rs` and `alfars-book/src/benchmark_neutral_qp.rs`):
   $$W_{\text{dense}}(N, T) = 64 N^2 + N \cdot (64 T + 4{,}096) + 1{,}048{,}576 \quad \text{bytes}$$
   - Asymptotic memory: $\Theta(N^2 + TN)$. At $N = 5{,}000, T = 60$, $W_{\text{dense}} \approx 1.64\text{ GiB}$ (conservative upper bound including validation/serialization headroom).
   - Tight lower-bound matrix cell count used in QP preflight plans: $(3 N^2 + T N + 2 N) \cdot B_{f64}$ bytes (empirical, shrunk, and copy buffers plus centered matrix and means/diagonal vectors).
2. **Compact Ledoit-Wolf construction workspace (`compact_lw_workspace_bytes(N, T)`)**:
   Accounts for centered returns, column scratch, axis metadata, and provenance hashing (borrowed return input charged separately):
   $$W_{\text{compact}}(N, T) = N \cdot (16 T + 4{,}096) + 1{,}048{,}576 \quad \text{bytes}$$
   - Exact per-call preflight inside `compact_ledoit_wolf_covariance`:
     $$W_{\text{req}} = \text{input.logical\_owner\_bytes()} + 8(T N + 3 N) + \operatorname{sizeof}(\text{CompactCovarianceView}) + 512 + |\text{input\_fingerprint}|$$
   - Retained logical owner size (`CompactCovarianceView::logical_owner_bytes()`):
     $$W_{\text{owner}} = 8(T N + N) + \operatorname{sizeof}(\text{CompactCovarianceView}) + |\text{input\_fingerprint}| + |\text{producer}| + |\text{version}|$$
   - Asymptotic memory: $\Theta(TN)$. At $N = 5{,}000, T = 60$, $W_{\text{compact}} \approx 26.3\text{ MiB}$ ($> 60\times$ smaller than dense) and $W_{\text{owner}} \approx 2.44\text{ MiB}$.

---

## 2. Pairwise Masked Ledoit-Wolf + Spectral PSD Projection (`ledoit_wolf_pairwise_psd`)

In real equity universes with staggered IPO listings and trading halts, requiring complete rows across all $N$ assets discards most of the window, while filling missing returns with `0.0` artificially collapses newly listed asset variances toward zero. `ledoit_wolf_pairwise_psd` computes a NaN-preserving pairwise-complete Ledoit-Wolf estimate followed by symmetric spectral PSD projection.

### 2.1 Algorithm & Exact Formulas
Given row-major `returns: &[f64]` of shape $(T, N)$ and `min_obs`:

1. **Preconditions**: `eff_min = min_obs.max(2)`, $N \ge 1$, $T \ge \text{eff\_min}$, `T.checked_mul(N) == Some(returns.len())`. Transpose into $N$ contiguous column vectors `cols[i]` of length $T$ for sequential cache-friendly pair scans.
2. **Diagonal variances (`ddof = 1`) & diagonal shrinkage variance terms**:
   For each asset $i \in 0..N$, let $\mathcal{I}_i = \{t \in 0..T : R_{t, i} \text{ is finite}\}$ and $m_i = |\mathcal{I}_i|$. Require $m_i \ge \text{eff\_min}$ (else `RiskError::InvalidInput`).
   $$\bar{r}_i = \frac{1}{m_i} \sum_{t \in \mathcal{I}_i} R_{t, i}, \qquad z_{t, i} = (R_{t, i} - \bar{r}_i)^2, \qquad \mathrm{SS}_i = \sum_{t \in \mathcal{I}_i} z_{t, i}$$
   $$S_{ii} = \max\!\left(\frac{\mathrm{SS}_i}{m_i - 1},\ 0.0\right), \qquad s_{ii}^{\text{mle}} = \frac{\mathrm{SS}_i}{m_i}$$
   $$\beta_{\text{sum}} \mathrel{+}= \frac{1}{m_i^2} \sum_{t \in \mathcal{I}_i} \big(z_{t, i} - s_{ii}^{\text{mle}}\big)^2$$
3. **Off-diagonal pairwise covariances (`ddof = 1`) & off-diagonal variance terms**:
   For each upper-triangular pair $0 \le i < j < N$, let $\mathcal{I}_{ij} = \{t \in 0..T : R_{t, i} \text{ and } R_{t, j} \text{ are finite}\}$ and $m_{ij} = |\mathcal{I}_{ij}|$.
   - If $m_{ij} < 2$: leave $S_{ij} = S_{ji} = 0.0$ and contribute $0$ to $\beta_{\text{sum}}$.
   - Otherwise compute **pair-local means** strictly over the overlap set $\mathcal{I}_{ij}$:
     $$\mu_i^{(ij)} = \frac{1}{m_{ij}} \sum_{t \in \mathcal{I}_{ij}} R_{t, i}, \qquad \mu_j^{(ij)} = \frac{1}{m_{ij}} \sum_{t \in \mathcal{I}_{ij}} R_{t, j}$$
     $$z_{t, ij} = (R_{t, i} - \mu_i^{(ij)})(R_{t, j} - \mu_j^{(ij)}), \qquad C_{ij} = \sum_{t \in \mathcal{I}_{ij}} z_{t, ij}$$
     $$S_{ij} = S_{ji} = \frac{C_{ij}}{m_{ij} - 1}, \qquad s_{ij}^{\text{mle}} = \frac{C_{ij}}{m_{ij}}$$
     $$\beta_{\text{sum}} \mathrel{+}= \frac{2}{m_{ij}^2} \sum_{t \in \mathcal{I}_{ij}} \big(z_{t, ij} - s_{ij}^{\text{mle}}\big)^2$$
4. **Shrinkage toward scaled identity $\mu I_N$**:
   $$\mu = \frac{1}{N} \sum_{i=0}^{N-1} S_{ii}, \qquad \delta = \max\!\left(\frac{1}{N} \left[\sum_{i=0}^{N-1} (S_{ii} - \mu)^2 + 2 \sum_{0 \le i < j < N} S_{ij}^2\right],\ 0.0\right)$$
   $$\beta = \min\!\left(\max\!\left(\frac{\beta_{\text{sum}}}{N},\ 0.0\right),\ \delta\right), \qquad \hat{\alpha} = \begin{cases} 0.0 & \text{if } N = 1 \text{ or } \beta = 0.0 \text{ or } \delta \le 0.0 \\ \operatorname{clip}(\beta / \delta,\ 0.0,\ 1.0) & \text{otherwise} \end{cases}$$
   $$\tilde{\Sigma}_{ij} = (1 - \hat{\alpha}) S_{ij} + \hat{\alpha} \mu \delta_{ij}$$
5. **Spectral PSD floor (delegating to `spectral::project_psd_in_place`)**:
   Pairwise overlap sets $\mathcal{I}_{ij}$ can differ across pairs and yield an indefinite matrix $\tilde{\Sigma}$ (for instance, a 3-asset staggered pattern with correlations $(+1, +1, -1)$ on disjoint blocks has raw eigenvalue $-1$). Enforce strict positive definiteness with floor:
   $$\epsilon_{\text{lw}} = \max(10^{-10} \cdot \mu,\ 10^{-12})$$
   via a single call to `spectral::project_psd_in_place(&mut covariance, n, (1e-10 * mu).max(1e-12), 0.0)` (handling $N = 1$ in $O(1)$ and reconstructing for $N \ge 2$ only when $\lambda_{\min} < \epsilon_{\text{lw}}$; see [spectral-and-risk-attribution.md](./spectral-and-risk-attribution.md#12-eigenvalue-floor-psd-projection-project_psd_in_place)).
   - Reject with `RiskError::ComputationFailed` if any output entry is non-finite.

> **Dense-data parity note**: When no entries are missing ($m_i = m_{ij} = T$), `ledoit_wolf_pairwise_psd` uses `ddof = 1` empirical variances/covariances whereas complete-data dense/compact Ledoit-Wolf uses `ddof = 0`; the resulting matrices agree up to the exact $T / (T - 1)$ Bessel factor ($O(1/T)$ difference in $\hat{\alpha}$).

---

## 3. Causal EWMA Pairwise PSD with Variance-Preserving Diagonal Shrinkage (`ewma_covariance_pairwise_psd`)

In multi-asset portfolios spanning vastly different volatility regimes (e.g., government bond ETFs at ~2% annualized vol alongside equity ETFs at ~20% annualized vol — a $100\times$ variance ratio), shrinking toward a scalar identity $\mu I_N$ severely inflates low-volatility asset variances. `ewma_covariance_pairwise_psd` combines exponential recency weighting with **variance-preserving off-diagonal shrinkage** toward $\operatorname{diag}(\hat{\sigma}_1^2, \dots, \hat{\sigma}_N^2)$.

### 3.1 Algorithm & Exact Formulas
Given row-major `obs_mat: &[f64]` of shape $(T, N)$, `min_obs`, `halflife` $h$, and `diag_shrink` $\gamma$:

1. **Preconditions**:
   - $N \ge 1$, `min_obs >= 2`, $T \ge \text{min\_obs}$.
   - Finite $h > 0.0$, finite $\gamma \in [0.0, 1.0]$.
   - `T.checked_mul(N) == Some(obs_mat.len())` and `N.checked_mul(N)` does not overflow.
2. **Exponential decay & chronological age weights**:
   $$\lambda = 2^{-1/h} \in (0, 1), \qquad w_s = \lambda^{(T - 1) - s} \qquad (s = 0, \dots, T - 1)$$
   The most recent session $s = T - 1$ carries unit weight $w_{T-1} = 1.0$; an observation $h$ sessions older carries weight $0.5$.
3. **Per-asset reliability-weighted unbiased EWMA variance**:
   For each asset $i \in 0..N$ over all finite observations $\mathcal{I}_i = \{s \in 0..T : R_{s, i} \text{ is finite}\}$ (requiring $|\mathcal{I}_i| \ge \text{min\_obs}$):
   $$W_{1, i} = \sum_{s \in \mathcal{I}_i} w_s, \qquad W_{2, i} = \sum_{s \in \mathcal{I}_i} w_s^2, \qquad \bar{r}_i = \frac{1}{W_{1, i}} \sum_{s \in \mathcal{I}_i} w_s R_{s, i}$$
   $$\text{denom}_i = W_{1, i} - \frac{W_{2, i}}{W_{1, i}}, \qquad \hat{\sigma}_i^2 = \max\!\left(\frac{\sum_{s \in \mathcal{I}_i} w_s (R_{s, i} - \bar{r}_i)^2}{\text{denom}_i},\ 10^{-12}\right), \qquad \hat{\sigma}_i = \sqrt{\hat{\sigma}_i^2}$$
   - Reject with `RiskError::ComputationFailed` if $W_{1, i} \le 0$, $\text{denom}_i \le 0$, or any intermediate scalar is non-finite.
   - Matches `pandas.Series.ewm(halflife=h, adjust=True).var(bias=False)` identically on both complete and NaN-gapped series.
   - **Staggered-listing invariance**: Because each asset's diagonal variance uses only $\mathcal{I}_i$, adding a newly listed asset with pre-listing `NaN`s leaves every mature asset's variance $\hat{\sigma}_i^2$ bit-for-bit unchanged.
4. **Pairwise EWMA correlation & volatility recombination**:
   Initialize diagonal $\tilde{\Sigma}_{ii} = \hat{\sigma}_i^2$ and off-diagonals to $0.0$. When $1 - \gamma > 0$, for each pair $0 \le i < j < N$ over jointly finite rows $\mathcal{I}_{ij}$:
   - If $|\mathcal{I}_{ij}| < 2$ or $W_{1, ij} = \sum_{s \in \mathcal{I}_{ij}} w_s \le 0$, leave $\tilde{\Sigma}_{ij} = \tilde{\Sigma}_{ji} = 0.0$.
   - Otherwise form pair-weighted means $\mu_i^{(ij)} = W_{1, ij}^{-1} \sum_{s \in \mathcal{I}_{ij}} w_s R_{s, i}$, $\mu_j^{(ij)} = W_{1, ij}^{-1} \sum_{s \in \mathcal{I}_{ij}} w_s R_{s, j}$ and weighted centered moments:
     $$S_{ii}^{(ij)} = \sum_{s \in \mathcal{I}_{ij}} w_s (R_{s, i} - \mu_i^{(ij)})^2, \qquad S_{jj}^{(ij)} = \sum_{s \in \mathcal{I}_{ij}} w_s (R_{s, j} - \mu_j^{(ij)})^2, \qquad S_{ij}^{(ij)} = \sum_{s \in \mathcal{I}_{ij}} w_s (R_{s, i} - \mu_i^{(ij)})(R_{s, j} - \mu_j^{(ij)})$$
   - Correlation with zero-variance guard (`1e-24` threshold):
     $$\hat{\rho}_{ij} = \begin{cases} \operatorname{clip}\!\left(\dfrac{S_{ij}^{(ij)}}{\sqrt{S_{ii}^{(ij)} S_{jj}^{(ij)}}},\ -1.0,\ 1.0\right) & \text{if } S_{ii}^{(ij)} > 10^{-24} \text{ and } S_{jj}^{(ij)} > 10^{-24} \\ 0.0 & \text{otherwise} \end{cases}$$
   - Recombine with full-history EWMA standard deviations and apply variance-preserving off-diagonal shrinkage (`diag_shrink` $= \gamma$):
     $$\tilde{\Sigma}_{ij} = \tilde{\Sigma}_{ji} = (1 - \gamma) \cdot \hat{\rho}_{ij} \cdot \hat{\sigma}_i \hat{\sigma}_j$$
   - When data are complete ($\mathcal{I}_i = \mathcal{I}_j = \mathcal{I}_{ij} = 0..T$) and $\gamma = 0$ (with variances above $10^{-12}$), the normalization factors cancel identically: $\hat{\rho}_{ij} \hat{\sigma}_i \hat{\sigma}_j = S_{ij} / \text{denom}$, matching `pandas.DataFrame.ewm(halflife=h, adjust=True).cov(bias=False)` to $< 10^{-12}$.
   - When $\gamma = 1.0$, the off-diagonal pair loop is skipped completely in $O(TN)$ time, producing exact diagonal $\operatorname{diag}(\hat{\sigma}_1^2, \dots, \hat{\sigma}_N^2)$.
5. **Relative-plus-absolute spectral PSD floor**:
   Invoke `spectral::project_psd_in_place(&mut covariance, n, 1e-12, 1e-12)`, which computes the effective eigenvalue floor in a single symmetric eigendecomposition:
   $$\epsilon_{\text{ewma}} = \max(10^{-12},\; 10^{-12} \cdot \lambda_{\max})$$
   (clamping $\hat{\Sigma}_{00} \leftarrow \max(\tilde{\Sigma}_{00}, \epsilon_{\text{ewma}})$ in $O(1)$ for $N = 1$, and reconstructing for $N \ge 2$ only when $\lambda_{\min} < \epsilon_{\text{ewma}}$).
   - Because $\epsilon_{\text{ewma}}$ scales with $10^{-12} \lambda_{\max}$ rather than $\mu$, a bond asset with $100\times$ smaller variance ($\sim 1.6 \times 10^{-6}$) sits six orders of magnitude above $\epsilon_{\text{ewma}}$ ($\sim 1.6 \times 10^{-16} \to 10^{-12}$) and suffers zero PSD-floor distortion when the raw matrix is already PSD.

---

## 4. Complete-Case Sample Covariance & Masked Diagonal Variance (`ddof = 1`)

### 4.1 Complete-Case Unbiased Sample Covariance (`sample_covariance_complete_case`)
1. **Preconditions**: `eff_min = min_obs.max(2)`, $N \ge 1$, $T \ge \text{eff\_min}$, `returns.len() == T * N`.
2. **Row filtering**: Retain only complete rows $\mathcal{R} = \{t \in 0..T : \forall i \in 0..N,\; R_{t, i} \text{ is finite}\}$, $m = |\mathcal{R}|$. Reject with `RiskError::InvalidInput` if $m < \text{eff\_min}$.
3. **Two-pass symmetric accumulation (`ddof = 1`)**:
   $$\bar{r}_i = \frac{1}{m} \sum_{t \in \mathcal{R}} R_{t, i}, \qquad S_{ij} = S_{ji} = \frac{1}{m - 1} \sum_{t \in \mathcal{R}} (R_{t, i} - \bar{r}_i)(R_{t, j} - \bar{r}_j) \quad (0 \le i \le j < N)$$
   with diagonal non-negativity guard $S_{ii} \leftarrow \max(S_{ii}, 0.0)$ and bit-exact mirroring $S_{ji} = S_{ij}$. Matches `numpy.cov(X_complete, rowvar=False, ddof=1)` to machine precision ($\le 10^{-12}$).

### 4.2 Masked Unbiased Diagonal Variance (`diagonal_variance_masked`)
1. **Preconditions**: `eff_min = min_obs.max(2)`, $N \ge 1$, $T \ge \text{eff\_min}$, `returns.len() == T * N`.
2. **Two-pass NaN-safe per-column variance (`ddof = 1`)**:
   For each asset $j \in 0..N$, accumulate finite count $m_j$ and sum over $\mathcal{I}_j = \{t : R_{t, j} \text{ finite}\}$, reject if $m_j < \text{eff\_min}$, compute $\bar{r}_j = m_j^{-1}\sum_{t \in \mathcal{I}_j} R_{t, j}$, and:
   $$\hat{\sigma}_j^2 = \max\!\left(\frac{1}{m_j - 1} \sum_{t \in \mathcal{I}_j} (R_{t, j} - \bar{r}_j)^2,\ 0.0\right)$$
   Never fills missing cells with zero; satisfies $\hat{\sigma}_{j, \text{masked}}^2 = \frac{T}{T - 1} \hat{\sigma}_{j, \text{mle}}^2$ on complete columns.

---

## 5. Masked-Window Slicing & Finite-Observation Gating (`cov::masked`)

Absorbed from `alfars-lab/src/research_opt.rs` (shared by both batch research optimization and single-date live prediction in `live_predict.rs`), `cov::masked` provides the single authoritative window-slicing and estimator-dispatch kernel over full-panel return buffers.

### 5.1 Finite-Observation Counting (`count_finite_returns_in_window`)
Given a row-major full-panel return slice `returns: &[f64]` with stride `n_assets` and half-open causal row range `window: Range<usize>` (`[window.start, window.end)`, strictly ending at `window.end <= t` for decision date $t$):

1. Clamp `hi = window.end.min(returns.len() / n_assets)`. If `n_assets == 0` or `window.start >= hi`, return `vec![0; n_assets]`.
2. Scan rows sequentially `s in window.start..hi` (maximizing L1 cache prefetching along row-major stride) and increment `counts[i]` whenever `returns[s * n_assets + i].is_finite()`.
3. Callers intersect candidate eligibility masks with `counts[i] >= min_obs.max(2)` before forming the sorted active asset index slice `active_indices: &[usize]` of length $m$.

### 5.2 NaN-Preserving Submatrix Extraction & Unified Dispatch (`estimate_masked_covariance`)
Signature: `estimate_masked_covariance(method: MaskedCovarianceMethod, returns: &[f64], n_assets: usize, window: Range<usize>, active_indices: &[usize], min_obs: usize) -> Result<MaskedCovarianceEstimate, RiskError>`.

1. **Window, bounds & warmup gate**:
   - Reject any out-of-bounds asset index (`idx >= n_assets`) fail-closed with `RiskError::InvalidInput`.
   - Compute `eff_min = min_obs.max(2)`, `hi = window.end.min(returns.len() / n_assets)`, `win_len = hi.saturating_sub(window.start)`.
   - If `active_indices.is_empty()` or `win_len < eff_min`: return `Ok(MaskedCovarianceEstimate::Warmup(...))` (non-fatal warmup signal allowing callers to hold prior weights during initial history buildup).
2. **NaN-preserving submatrix extraction ($O(\text{win\_len} \cdot m)$)**:
   Allocate contiguous row-major `obs_mat` of capacity `win_len * m`. For each $s \in [\text{window.start}, \text{hi})$ and each asset index $i \in \text{active\_indices}$, push `r` if `r.is_finite()` else `f64::NAN` (canonicalizing `±Inf` to `NaN`).
3. **Estimator dispatch**:

| `MaskedCovarianceMethod` | Pre-Check / Estimator Invoked | Return Variant (`MaskedCovarianceEstimate`) |
|---|---|---|
| `Diagonal` | `diagonal_variance_masked(&obs_mat, win_len, m, eff_min)` | `MaskedCovarianceEstimate::Diagonal(Vec<f64>)` |
| `LedoitWolf` | `ledoit_wolf_pairwise_psd(&obs_mat, win_len, m, eff_min)` | `MaskedCovarianceEstimate::Dense(Vec<f64>)` |
| `Sample` | Counts complete rows over `active_indices`; if `< eff_min` returns `Warmup`, else `sample_covariance_complete_case` | `MaskedCovarianceEstimate::Dense(Vec<f64>)` or `MaskedCovarianceEstimate::Warmup(String)` |
| `Ewma { halflife, diag_shrink }` | `ewma_covariance_pairwise_psd(&obs_mat, win_len, m, eff_min, halflife, diag_shrink)` | `MaskedCovarianceEstimate::Dense(Vec<f64>)` |

4. **Dense expansion helper (`expand_to_dense(estimate, dim)`)**: Materializes `MaskedCovarianceEstimate::Diagonal(vars)` into a `dim × dim` row-major diagonal matrix for dense-input solvers (e.g., ERC / Risk Budgeting), validates and passes `MaskedCovarianceEstimate::Dense(sigma)` through with zero copy, and maps `MaskedCovarianceEstimate::Warmup(msg)` to `Err(RiskError::InvalidInput(msg))`.

---

## 6. Numerical Edge Cases, Complexity & Oracle Tolerances

### 6.1 Edge-Case Contract

| Edge Case | Dense / Compact LW | Pairwise LW PSD | EWMA Pairwise PSD | Complete-Case Sample / Diag Masked |
|---|---|---|---|---|
| $N = 1$ | $\hat{\alpha} = 0$, $\hat{\Sigma}_{00} = S_{00}$ (`ddof=0`) | $\hat{\alpha} = 0$, $\hat{\Sigma}_{00} = \max(S_{00}, \epsilon_{\text{lw}})$ | $\hat{\Sigma}_{00} = \max(\hat{\sigma}_0^2, 10^{-12})$ | $1 \times 1$ / length-1 unbiased variance (`ddof=1`) |
| All-zero / constant returns | $\mu = \delta = \beta = \hat{\alpha} = 0$, $\hat{\Sigma} = 0$ | $\hat{\Sigma} = 10^{-12} I_N$ (floored) | $\hat{\Sigma} = 10^{-12} I_N$ (floored) | $0_{N \times N}$ / `vec![0.0; N]` |
| Pair overlap $m_{ij} < 2$ | Rejected (complete input required) | $S_{ij} = 0.0$ (no variance term added) | $\tilde{\Sigma}_{ij} = 0.0$ | Row dropped (sample) / N/A (diag) |
| Non-PSD pairwise overlap | Always PSD by construction | Projected via $\epsilon_{\text{lw}} = \max(10^{-10}\mu, 10^{-12})$ | Projected via $\epsilon_{\text{ewma}} = \max(10^{-12}\lambda_{\max}, 10^{-12})$ | Always PSD on complete rows |
| Any asset obs $< \text{eff\_min}$ | Rejected (`InvalidInput`) | Rejected (`InvalidInput`) | Rejected (`InvalidInput`) | Rejected (`InvalidInput`; `MaskedCovarianceEstimate::Warmup` via `cov::masked`) |
| Non-finite input / overflow | Rejected (`InvalidInput`) | Ignored as missing (`obs_mat`); shape overflow rejected | Ignored as missing; shape/param invalid rejected | Ignored as missing (row dropped for sample); shape overflow rejected |

### 6.2 Time & Space Complexity

Let $T$ be observation sessions, $N$ assets, $W = \text{window.end} - \text{window.start}$ masked window length, and $m = |\text{active\_indices}| \le N$.

| Kernel | Time Complexity | Auxiliary Space |
|---|---|---|
| Dense $O(TN)$ Ledoit-Wolf (`cov::dense`) | $O(T N^2)$ (Gram $X^T X$; $\beta_{\text{raw}}$ in $O(TN)$) | $O(N^2 + TN)$ |
| Compact $O(T^2 N)$ Ledoit-Wolf (`cov::compact`) | $O(T^2 N)$ | $O(TN)$ |
| `CompactCovarianceView::quadratic(w)` | $O(TN)$ | $O(1)$ |
| `ledoit_wolf_pairwise_psd` | $O(T N^2 + N^3)$ ($N^3$ only for eigendecomp) | $O(TN + N^2)$ |
| `ewma_covariance_pairwise_psd` ($\gamma < 1$) | $O(T N^2 + N^3)$ ($\gamma = 1$: $O(TN)$) | $O(TN + N^2)$ |
| `sample_covariance_complete_case` | $O(m_{\text{complete}} \cdot N^2)$ | $O(N^2 + T)$ |
| `diagonal_variance_masked` | $O(TN)$ | $O(N)$ |
| `count_finite_returns_in_window` | $O(W \cdot N)$ | $O(N)$ |
| `estimate_masked_covariance` (slice + dispatch) | $O(W \cdot m)$ + estimator cost | $O(W \cdot m)$ + estimator space |
| `expand_to_dense` (`Diagonal` → dense) | $O(m^2)$ (`Dense`: $O(1)$ move) | $O(m^2)$ (`Dense`: $O(1)$) |

### 6.3 Pure-NumPy Oracle Verification Tolerances (`cov_and_neutralize_oracle.py`)
Cross-checked offline in `py-alfars/tests/oracles/cov_and_neutralize_oracle.py` using pure NumPy + Python stdlib only (zero `scipy`, zero `sklearn`, zero `alfars` imports; see [verification-and-oracles.md](../../../architecture/verification-and-oracles.md)):

| Verification Target | Reference Implementation | Tolerance |
|---|---|---|
| Dense & compact Ledoit-Wolf $\hat{\Sigma}$, $\hat{\alpha}$, $w^T \hat{\Sigma} w$ | Explicit NumPy textbook LW ($\sum_t \|x_t x_t^T - S\|_F^2$ without row-norm shortcut) | `abs_tol = 1e-12`, `rel_tol = 1e-12` (dense vs. compact parity $\le 10^{-12}$) |
| Pairwise masked Ledoit-Wolf PSD | Pairwise NumPy loops (`ddof=1`) + `np.linalg.eigh` floor $\max(10^{-10}\mu, 10^{-12})$ | `abs_tol = 1e-12` + exact symmetry (`0.0`) + $\lambda_{\min} \ge \epsilon_{\text{lw}} - 10^{-14}$ |
| EWMA pairwise PSD | Explicit chronological weights $2^{-(T-1-s)/h}$, reliability denom $W_1 - W_2 / W_1$, correlation recombination + `np.linalg.eigh` floor | `abs_tol = 1e-12` (complete-data parity, $100\times$ vol-ratio diagonal preservation, staggered invariance $< 10^{-14}$) |
| Complete-case sample cov & masked diagonal variance | `np.cov(X_complete, rowvar=False, ddof=1)` & per-column `np.var(..., ddof=1)` | `abs_tol = 1e-12` |
| `cov::masked` window slicing & warmup gating | Direct NumPy slice `returns[window.start:window.end, active_indices]` finite counts & complete-row counts | Exact count match (`0` delta) + `abs_tol = 1e-12` on covariance entries |
