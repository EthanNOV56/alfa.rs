# Risk Modeling & Book Construction (`alfars-risk`, `alfars-book`)

Allocation flows unidirectionally through ex-ante risk modeling, single-sleeve book construction, multi-sleeve reconciliation, and execution. Both `alfars-risk` and `alfars-book` (along with `alfars-portfolio`) are pure, stateless, value-returning L2 engines with zero `alfars-audit` or L1 (`alfars-data`/`alfars-persistence`) dependencies — they consume signals and read-only market views via L0b `alfars-contracts` (`alpha::signal`, `market::{data_views, prices}`) alongside L0a `alfars-core` (`time::{Timestamp, TradingDate, MarketTz}`, canonical hashing), and emit structured values for L3 `alfars-lab`/`alfars-audit` persistence:

`alfars-risk` → `alfars-book` → `alfars-portfolio` → `alfars-executor`

> **Ex-Ante Purity (Invariant I-08)**: `alfars-risk` produces strictly **ex-ante** risk estimates, spectral conditioning, ex-ante portfolio risk attribution, and cross-sectional style exposures/pure portfolios. Ex-post performance analytics and VaR/coverage backtesting belong strictly to `alfars-diag`, and portfolio weight optimization belongs strictly to `alfars-book`.

## Ex-Ante Risk Modeling, Spectral Conditioning & Style Factors (`alfars-risk`)

- **Covariance Estimation (`cov::{dense, compact, masked}`)**:
  - **Ledoit-Wolf shrinkage toward scaled identity $\mu I$**: Exact $O(TN)$ row-norm shrinkage ($\mu = \operatorname{tr}(S)/N$, `ddof = 0` MLE) available in both dense (`CovarianceView`, `ledoit_wolf_from_view`) and low-rank centered-return compact (`CompactCovarianceView`, `compact_ledoit_wolf_from_view`) forms unified through `CovarianceRef<'a>`, plus pairwise-complete masked Ledoit-Wolf with symmetric PSD flooring (`ledoit_wolf_pairwise_psd`) and exact workspace sizing (`dense_lw_workspace_bytes`, `compact_lw_workspace_bytes`).
  - **Causal Pairwise-Complete EWMA (`ewma_covariance_pairwise_psd`)**: Exponentially weighted moving covariance (`halflife > 0`) with reliability-weighted unbiased per-asset variance, variance-preserving diagonal shrinkage (`diag_shrink` in `[0, 1]` keeps per-asset variances unchanged while shrinking off-diagonals), and symmetric PSD flooring.
  - **Complete-Case Sample & Masked Diagonal Estimators**: `sample_covariance_complete_case` (unbiased `ddof = 1` over jointly finite rows) and `diagonal_variance_masked` (NaN-safe per-asset `ddof = 1` variance, never zero-filling unlisted/missing dates).
  - **Unified Masked Window Dispatch (`cov::masked`) & Python Surface**: `count_finite_returns_in_window`, `estimate_masked_covariance`, and `expand_to_dense` provide NaN-preserving trailing-window slicing across `MaskedCovarianceMethod::{Diagonal, LedoitWolf, Sample, Ewma}`. In Python, `alfars.estimate_covariance(returns, method="ledoit_wolf" | "ewma" | "sample" | "diagonal", min_obs=2, halflife=20.0, diag_shrink=0.0)` exposes direct read-only estimation over 2D `(T, N)` NumPy arrays.
- **Symmetric Spectral Conditioning & Effective Rank (`spectral`)**:
  - `project_psd_in_place(matrix, dim, abs_floor, rel_floor)` projects symmetric matrices onto the positive semidefinite cone via eigenvalue flooring ($\max(\text{abs\_floor}, \text{rel\_floor}\cdot\lambda_{\max})$) with a zero-reconstruction fast path when already well-conditioned.
  - `condition_number`, variance-preserving `shrink_off_diagonal`, and eigenvalue participation ratio `effective_rank_eigen` ($N_{\text{eff}} = (\sum \lambda_i^+)^2 / \sum (\lambda_i^+)^2$) serve both `alfars-book` conditioning and `alfars-lab` trial-ledger diagnostics.
- **Ex-Ante Portfolio Risk Attribution (`attribution`)**:
  - `portfolio_variance` ($w^\top \Sigma w$), `portfolio_vol` ($\sigma_p = \sqrt{w^\top \Sigma w}$ with roundoff guard), `marginal_risk_contribution` ($\mathrm{MRC} = \Sigma w / \sigma_p$), and fractional `risk_contributions` ($\mathrm{RC}_i = w_i (\Sigma w)_i / (w^\top \Sigma w)$, satisfying Euler conservation $\sum w_i \mathrm{MRC}_i = \sigma_p$ and $\sum \mathrm{RC}_i = 1$).
- **Configurable Cross-Sectional Style Engine & Pure-Style Portfolios (`styles::{preprocess, descriptors, pure_portfolios}`)**:
  - **Unified Preprocessing (`styles::preprocess`)**: Discrete `lower`/`higher` order-statistic quantile winsorization (`floor(q*(m-1))`, `ceil((1-q)*(m-1))`) paired with `ddof = 1` cross-sectional z-score standardization (`ExposurePreprocessDeclaration`, `StyleExposureInput`, `StyleExposureView`, `style_exposures`).
  - **Configurable Descriptors & Market Timezone (`styles::descriptors`)**: `DailyStyleDeclaration` accepts any valid non-empty ordered subset of `StyleDescriptorKind` (`Size`, `NonlinearSize` [requires `Size`], `Beta`, `Momentum`, `ResidualVolatility`, `Liquidity`, `BookToPrice`) and any L0a `MarketTz` (`Asia/Shanghai`, `UTC`, or fixed offset `±HH:MM`), shipping the 7-factor A-share Barra slate as the explicit default preset `StyleModelPreset::AsiaBarra7` (`DailyStyleDeclaration::asia_barra7()`, `#[serde(default)]` backwards compatible).
  - **Dynamic $K$-Factor WLS-SVD Pure Portfolios (`styles::pure_portfolios`)**: `PureStylePortfolioReport` solves minimum-variance, industry-neutral, unit-exposure diagnostic portfolios dynamically for $K = \text{style\_names().len()}$ descriptors using thin SVD — applying overflow-safe Barra root-cap WLS weights when `Size` is present and uniform OLS weights ($q_r = 1/n_s$) on non-`Size` factor slates.

## Single-Sleeve Book Construction & Conic Optimization (`alfars-book`)

`alfars-book` (exposed as `alfars::book` in Rust and configured via `BookSpec` in Python) builds single-sleeve `Book` allocations via rules, constraint projection, Equal Risk Contribution (ERC) / Risk Budget parity, exact KKT dual bisection, or native **Clarabel** conic QP/SOCP optimization (`benchmark_neutral_qp.rs`, `research_qp.rs`; pure Rust, Apache-2.0):

$$\min_{w, t} \; -\alpha^\top w + \frac{\lambda}{2} w^\top \Sigma w + \frac{\gamma_2}{2} \|w\|_2^2 + \gamma_1 \sum_i t_i$$

subject to:
- Long-only (`0 <= w_i <= max_weight`, $\sum w_i \le 1$) or dollar-neutral (`sum(w) = 0`, gross exposure bound)
- Linear turnover epigraph: $-t_i \le w_i - w_i^{\text{prev}} \le t_i$, $t_i \ge 0$
- Optional factor/sector exposure tolerances, liquidity/ADV participation caps, and hard 1-way turnover caps
- **Rebalance Hysteresis & Dust Filtering**: Suppresses microscopic non-economic rebalances and zero/negative-alpha dust allocations.

## Exact KKT Dual Solver & Relax Ladder (`kkt.rs`, `relax.rs`)

- **Exact KKT Dual-Bisection Solver (`kkt.rs`)**: Zero-allocation safeguarded piecewise-linear Newton/bisection solver for diagonal/L2-regularized capped-simplex L1-turnover problems (`solve_kkt_section`), supporting warm-starting, group caps, and glidepath relaxation. Cross-checked directly against the Clarabel conic QP solver (`research_qp.rs`) on shared convex programs.
- **Structured Relax Ladder (`relax.rs`)**: When hard constraints are temporarily infeasible (e.g., severe suspension lockups combined with tight turnover caps), an explicit **relax ladder** loosens declared soft bounds in deterministic priority order and returns structured `DecisionFact` relaxation steps for L3 `alfars-audit` persistence.
