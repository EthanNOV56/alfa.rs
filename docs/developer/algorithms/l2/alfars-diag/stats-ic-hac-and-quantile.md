# `alfars-diag` Core Statistics, Streaming Rank IC & HAC, Quantile/MR Bootstrap, Backtest KPIs & Verification

> Layer: **L2 Pure-Compute Ex-Post Diagnostics Plane (`alfars-diag`, Depth 4 Read-Only Sink)** · Governing ADR: [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md) · Architecture: [alfars-diag.md](../../../architecture/modules/l2/alfars-diag.md)

This document specifies the exact mathematical formulations, data structures, edge-case guards, and complexity bounds for five of the eight core modules in `alfars-diag`'s zero-L1, zero-sibling-L2, `#![forbid(unsafe_code)]` DAG: (1) core non-parametric and distributional statistics (`stats`); (2) streaming multi-horizon Rank IC, dual-convention Newey-West/Bartlett HAC inference, and rank autocorrelation (`ic`); (3) compact 1-byte quantile bucket assignment with deterministic FNV-1a/SplitMix64 tie-breaking, Politis-Romano circular stationary bootstrap for the Patton-Timmermann Monotonic Relationship (MR) test, decile geometry, and role classification (`quantile`); (4) backtest KPI summarization, drawdown, and excess-return metrics (`performance`); and (5) pure-slice neutrality and strategy-benchmark verification (`verify`). Companion normal tail/quantile delegation to L0 `alfars-finmath`, multiple testing (BH/BY-FDR, DSR, CSCV-PBO, statistical power), PM tearsheet and causal volatility regimes, and the independent pure-NumPy/stdlib reference oracle contract live in [multiple-testing-tearsheet-and-oracle.md](multiple-testing-tearsheet-and-oracle.md).

---

## 1. Core Non-Parametric & Distributional Statistics (`stats`)

Module `stats` is a pure leaf (`0` internal dependencies, `0` L1/sibling-L2 dependencies) that consolidates all duplicated ranking, correlation, regression, moment, and quantile primitives across the workspace.

### 1.1 Scale-Invariant, `-0.0`-Normalized 1-Based Average Ranks (`average_ranks`)

Given a slice $x = (x_0, \dots, x_{n-1}) \in \mathbb{R}^n$:

1. **Signed-zero canonicalization**: Map every element $x_i$ to $\tilde{x}_i = +0.0$ if $x_i == 0.0$ (capturing both `+0.0` and `-0.0`), else $x_i$, paired with its original index `(i, x̃_i)`.
2. **Total ordering**: Sort pairs ascending by `x̃_i.total_cmp(&x̃_j)`.
3. **Exact-tie midrank assignment**: Scan maximal contiguous equal runs $[a, b]$ where `sorted[b + 1].1.total_cmp(&sorted[a].1) == Ordering::Equal`. Every element $k \in [a, b]$ receives the **1-based** average rank:
   $$r_{\text{idx}(k)} = \frac{a + b}{2} + 1 = \frac{(a + 1) + (b + 1)}{2}$$
4. **Invariants & resolved baseline defect**:
   - **Immune to tiny-scale quantization**: Comparing sorted values directly (rather than bucketing on an absolute $\epsilon$ tolerance) preserves exact tie semantics for small-magnitude signals such as Amihud illiquidity ($|r| / \text{amount} \sim 10^{-11}$).
   - **Fixes baseline `strat.rs` `-0.0` split bug**: The pre-ADR-016 duplicate in `strat.rs` grouped ties via raw `v.to_bits() == u.to_bits()` without normalizing `-0.0`. Because `(-0.0_f64).to_bits() = 0x8000_0000_0000_0000` $\ne$ `0x0000_0000_0000_0000 = (+0.0_f64).to_bits()`, `-0.0` and `+0.0` were falsely separated into distinct rank classes (and assigned 0-based ranks). Canonicalizing `-0.0 -> +0.0` before sorting guarantees exact `-0.0 == +0.0` tie invariance across all cross-sectional callers (`ic`, `quantile`, `verify`, `legacy/*`, and L3 factor-correlation callers).
5. **Complexity**: $O(n \log n)$ time, $O(n)$ auxiliary space.

### 1.2 Centered Pearson Correlation (`pearson_corr`, `pearson_corr_opt`) & Spearman Rank IC (`rank_ic`)

- **`pearson_corr(x, y) -> Option<f64>`**:
  Let $n = \min(|x|, |y|)$. Return `None` if $n < 2$. Compute two-pass centered sums ($O(n)$ time, $O(1)$ space):
  $$\bar{x} = \frac{1}{n}\sum_{i=0}^{n-1} x_i, \quad \bar{y} = \frac{1}{n}\sum_{i=0}^{n-1} y_i, \quad S_{xy} = \sum_{i=0}^{n-1}(x_i - \bar{x})(y_i - \bar{y}), \quad S_{xx} = \sum_{i=0}^{n-1}(x_i - \bar{x})^2, \quad S_{yy} = \sum_{i=0}^{n-1}(y_i - \bar{y})^2$$
  To prevent both false rejection of tiny-scale signals (e.g. $x_i \sim 10^{-10}$, where raw $\sqrt{S_{xx} S_{yy}} < 10^{-12}$) and false correlation on floating-point roundoff around large constants (e.g. $x_i = 10^{10} + O(10^{-6})$), apply the scale-relative dispersion guard used by `factor_corr` and `trial_ledger`:
  $$M_x = \max_i |x_i|, \quad M_y = \max_i |y_i|, \quad \sigma_x = \sqrt{\frac{S_{xx}}{n}}, \quad \sigma_y = \sqrt{\frac{S_{yy}}{n}}$$
  Return `None` if $M_x$, $M_y$, $\sigma_x$, or $\sigma_y$ is non-finite, $M_x = 0$, $M_y = 0$, $\sigma_x \le 10^{-12} M_x$, $\sigma_y \le 10^{-12} M_y$, or $D = \sqrt{S_{xx}} \cdot \sqrt{S_{yy}}$ is non-finite or $\le 0$. Otherwise return:
  $$\hat{\rho} = \operatorname{clamp}\!\left(\frac{S_{xy}}{\sqrt{S_{xx}} \cdot \sqrt{S_{yy}}},\; -1.0,\; 1.0\right)$$
  (On rank vectors with $n \ge 2$ and at least two distinct ranks, $M_r \le n$ and $\sigma_r \ge 0.5$, so the scale-relative floor agrees identically with the baseline $10^{-12}$ denominator check while remaining strictly invariant under positive rescaling $x \mapsto c\,x$.)

- **`pearson_corr_opt(x: &[Option<f64>], y: &[Option<f64>]) -> Option<f64>`**:
  Zero-allocation two-pass paired finite Pearson correlation directly over `Option<f64>` slices (eliminating intermediate paired `Vec` allocations for `strat_factor_benchmarks.rs` and `alfars-mine/src/panel.rs`): pass 1 accumulates `(count, sum_x, sum_y, max_abs_x, max_abs_y)` over pairs `(Some(a), Some(b))` with `a.is_finite() && b.is_finite()`; pass 2 accumulates `(S_xy, S_xx, S_yy)` under the identical scale-relative dispersion guard and `[-1.0, 1.0]` clamp ($O(n)$ time, $O(1)$ space).

- **`rank_ic(factor, fwd) -> Option<f64>`**:
  1. Collect pairwise-complete finite pairs $\{(f_i, r_i) : f_i, r_i \text{ finite}\}$ over `factor.iter().zip(fwd.iter())`.
  2. If fewer than $2$ finite pairs remain, return `None`.
  3. Compute $u = \operatorname{average\_ranks}(f)$ and $v = \operatorname{average\_ranks}(r)$, and return `pearson_corr(&u, &v)`.
  - **Complexity**: $O(N \log N)$ time, $O(N)$ auxiliary space.

### 1.3 Index-Grid OLS Slope (`ols_slope`)

Given $y = (y_0, \dots, y_{n-1})$ with $n \ge 2$ (else `None`), regress $y_i$ on the uniform index grid $x_i = i \in \{0, 1, \dots, n - 1\}$:
$$\bar{x} = \frac{n - 1}{2}, \qquad \bar{y} = \frac{1}{n}\sum_{i=0}^{n-1} y_i, \qquad \hat{\beta} = \frac{\sum_{i=0}^{n-1} (i - \bar{x})(y_i - \bar{y})}{\sum_{i=0}^{n-1} (i - \bar{x})^2}$$
(Note $\sum_{i=0}^{n-1} (i - \bar{x})^2 = \frac{n(n^2 - 1)}{12} > 0$ for all $n \ge 2$; guard `den < 1e-12 => None` and reject non-finite output.) Complexity: $O(n)$ time, $O(1)$ space.

### 1.4 Return Central Moments (`return_moments`)

Verified across all four pre-existing workspace implementations (`multiple_testing.rs::deflated_sharpe_ratio`, `tearsheet_metrics.rs::compute_pm_tearsheet`, `pipeline_runner.rs` / `lab_backtest.rs::compute_return_moments`, and `declarative_warehouse_diag.rs::compute_distribution_summary`), **`alfars` standardizes on population (method-of-moments / plug-in) central moments** (matching Bailey & López de Prado 2014 DSR and `bias=True` Fisher-Pearson definitions, **not** unbiased $G_1 / G_2$ small-sample adjustments):

Given finite observations $x_1, \dots, x_n$ ($n \ge 3$):
$$\bar{x} = \frac{1}{n}\sum_{t=1}^{n} x_t, \qquad m_k = \frac{1}{n}\sum_{t=1}^{n} (x_t - \bar{x})^k \quad (k \in \{2, 3, 4\})$$
$$\text{skew} = g_3 = \frac{m_3}{m_2^{3/2}}, \qquad \text{excess\_kurtosis} = \kappa_{\text{ex}} = \frac{m_4}{m_2^2} - 3$$

- **Degeneracy & minimum-observation rules**:
  - Core `return_moments` filters finite inputs, computes $m_2, m_3, m_4$ in a single centered pass ($O(n)$ time, $O(1)$ space), and returns `None` when $n < 3$, $m_2$ is non-finite, or $m_2 \le 10^{-30}$ (zero-variance / constant series), or when either moment is non-finite.
  - Caller-specific minimum-$n$ policies sit cleanly at the call site: DSR (`multiple_testing`) and PM tearsheet (`tearsheet_metrics`) use $n \ge 3$ (returning `NaN` on `None`), `declarative_warehouse_diag` enforces $n \ge 3$ for skewness and $n \ge 4$ for excess kurtosis, and trial-ledger summary recorders (`pipeline_runner`, `lab_backtest`) map `n < 4` or degenerate variance to `(0.0, 0.0)`.

### 1.5 R-7 Linear Interpolation Quantile (`linear_quantile_sorted`)

Given an already-sorted slice of finite values $x_{(0)} \le x_{(1)} \le \dots \le x_{(n-1)}$ and probability $q \in \mathbb{R}$, implements Hyndman & Fan (1996) **Type 7 (R-7)** linear interpolation (matching `numpy.quantile(..., method="linear")`):

- Empty slice ($n = 0$) $\implies$ `None` (mapped to `f64::NAN` in tearsheet callers).
- Singleton ($n = 1$) $\implies$ `Some(x[0])` if finite, else `None`.
- For $n \ge 2$:
  $$q_c = \operatorname{clamp}(q,\; 0.0,\; 1.0), \qquad p = q_c \cdot (n - 1), \qquad \ell = \lfloor p \rfloor, \qquad u = \min(\ell + 1,\; n - 1), \qquad f = p - \ell$$
  $$Q(q) = x_{(\ell)} + f \cdot \big(x_{(u)} - x_{(\ell)}\big)$$
  Writing $x_{(\ell)} + f (x_{(u)} - x_{(\ell)})$ guarantees exact endpoint identity $Q(q) = x_{(\ell)}$ whenever $x_{(\ell)} = x_{(u)}$ (zero floating-point drift on constant ties).
- **Complexity**: $O(1)$ time and $O(1)$ space on a pre-sorted slice ($O(n \log n)$ including sort).

---

## 2. Streaming Rank IC, Dual-Convention Newey-West HAC & Rank Autocorrelation (`ic`)

Module `ic` (`ic -> {error, stats, multiple_testing}`) owns all cross-sectional IC time-series aggregation, serial-correlation-robust HAC inference, and factor rank persistence.

```mermaid
flowchart LR
    P["Row-Major Signal + Price Slices (D x N)"] --> S["Streaming O(N) Scratch Buffers (f_buf, r_buf)"]
    S --> RIC["stats::rank_ic per Session (min_ic_obs = 20 if N>=20 else 2)"]
    RIC --> SETTLE["Attribute by Return Settlement Date (by_year, IS < oos_start, OOS >= oos_start)"]
    SETTLE --> HAC_DOF["compute_t_stats: lag = min(h-1, n-1), n/(n-1) DoF"]
    HAC_DOF --> PVAL["multiple_testing::two_sided_normal_p"]
    RIC --> STRICT["hac_inference(values, lag): Unadjusted + ScaleAware64Epsilon Fail-Closed Guard"]
```

### 2.1 Streaming Multi-Horizon Cross-Sectional Rank IC (`summarize_rank_ic_streaming`)

Rather than materializing an $O(D \cdot N)$ forward-return matrix (saving ~256 MiB on full-market multi-year panels), `summarize_rank_ic_streaming` scans sessions $t \in [\text{start\_t}, D)$ using two reused $O(N)$ scratch vectors (`f_buf`, `r_buf`).

1. **Horizon & execution-price return alignment ($h = \max(\text{horizon}, 1)$)**:
   - **Forward VWAP / Open (`forward_step = true`)**: requires $t + h < D$; computes $r_{t, i}^{(h)} = P_{t+h, i} / P_{t, i} - 1$; **settlement date** = `dates[t + h]`.
   - **Close (`forward_step = false`)**: requires $t \ge 1$ and $t + h - 1 < D$; computes $r_{t, i}^{(h)} = P_{t+h-1, i} / P_{t-1, i} - 1$; **settlement date** = `dates[t + h - 1]`.
2. **Cross-sectional filtering**: For each asset $i \in [0, N)$, admit pair $(v_{t, i}, r_{t, i}^{(h)})$ iff `valid_mask[t*N + i]` is true, $v_{t, i}$ is finite, both endpoints $P_0, P_1$ are finite and strictly positive, and $r_{t, i}^{(h)}$ is finite. Score the session iff `f_buf.len() >= min_ic_obs`, where:
   $$\text{min\_ic\_obs} = \begin{cases} 20 & \text{if } N \ge 20 \\ 2 & \text{otherwise} \end{cases}$$
3. **PIT settlement-date attribution**: Every scored $\text{IC}_t$ is assigned to calendar year `by_year` and to IS (`settle_date < oos_start`) vs. OOS (`settle_date >= oos_start`) strictly by its **return settlement date**, ensuring an overlapping multi-day return initiated before `oos_start` that settles on or after `oos_start` never leaks into `is_summary`.
4. **Summary aggregation (`summarize_ic_slice` & `RankIcSummary`)**:
   Over $n$ scored sessions ($P = 252.0$ trading days/year):
   $$\overline{\text{IC}} = \frac{1}{n}\sum_{t=1}^{n}\text{IC}_t, \qquad s_{\text{IC}} = \sqrt{\frac{1}{n-1}\sum_{t=1}^{n}(\text{IC}_t - \overline{\text{IC}})^2} \;\; (0 \text{ if } n \le 1)$$
   $$\text{ICIR}_{\text{ann}} = \begin{cases} \dfrac{\overline{\text{IC}}}{s_{\text{IC}}}\sqrt{\dfrac{252}{h}} & \text{if } s_{\text{IC}} > 10^{-12} \\ 0.0 & \text{otherwise} \end{cases}, \qquad \text{win\_rate} = \frac{1}{n}\sum_{t=1}^{n}\mathbf{1}\{\text{IC}_t > 0\}$$
   - `t_stat` and `t_stat_hac` come from `compute_t_stats(&ics, mean_ic, std_ic, h)` (Section 2.2 Convention B).
   - `p_value = two_sided_normal_p(t_stat_hac)` when $n > 1$ and `t_stat_hac.is_finite()`, else `1.0`.
   - `by_year` entries apply display rounding matching existing report schemas (`mean_rank_ic` to $10^{-5}$, `ann_icir` to $10^{-3}$, `win_rate` to $10^{-4}$), while full-sample, `is_summary`, and `oos_summary` preserve full IEEE-754 `f64` precision.
   - When `return_series = true`, emits aligned `dates`, `daily_ic`, and prefix cumulative sum `cum_ic[k] = sum_{j<=k} daily_ic[j]`.
5. **Complexity**: $O(T \cdot N \log N)$ time, $O(N + T)$ auxiliary space.

### 2.2 Newey-West / Bartlett HAC Long-Run Variance: Dual Conventions

Given a finite time series $x_0, \dots, x_{n-1}$ ($n \ge 2$) with mean $\bar{x} = \frac{1}{n}\sum_{t=0}^{n-1} x_t$ and centered residuals $u_t = x_t - \bar{x}$, define the sample autocovariances (denominator $n$) and Bartlett triangular kernel weights $w_\ell = 1 - \frac{\ell}{L + 1}$ for truncation lag $L \in [0, n - 1]$:
$$\hat{\gamma}_\ell = \frac{1}{n}\sum_{t=\ell}^{n-1} u_t u_{t-\ell}, \qquad \hat{\omega}^2(L) = \hat{\gamma}_0 + 2 \sum_{\ell=1}^{L} \left(1 - \frac{\ell}{L + 1}\right)\hat{\gamma}_\ell$$

`alfars-diag::ic` intentionally maintains **two explicitly named HAC estimators** serving two distinct statistical contracts; keeping both documented and non-conflated eliminates silent drift between formal hypothesis evidence and multi-horizon factor screening:

| Property | Convention A: Strict Evidence HAC (`ic::hac_inference`) | Convention B: Multi-Horizon Screening HAC (`ic::compute_t_stats`) |
|---|---|---|
| **Return contract** | `Result<HacInferenceResult, HacFailureReason>` (mapped to `InferenceEvidence` / `EvidenceNotEvaluatedReason` in `legacy::factor_evidence`) | `(t_stat, t_stat_hac): (f64, f64)` |
| **Primary callers** | `legacy::factor_evidence` (`strict_factor_test`), warehouse holdout projections | `ic::summarize_rank_ic_streaming`, quantile screening, `alfars.evaluate_rank_ic` |
| **Lag selection** | Caller-declared `lag: usize` (fails closed with `HacFailureReason::InsufficientObservations` if `lag >= n` or `n < 2` or any non-finite) | $L = \min(\text{horizon.saturating\_sub}(1),\; n - 1)$; when $L = 0$, returns $(t_{\text{IID}}, t_{\text{IID}})$ |
| **Small-sample DoF adjustment** | **None (asymptotic, `adjust = FALSE`)**: $\widehat{\text{SE}} = \sqrt{\hat{\omega}^2 / n}$ — matches CRAN `sandwich::NeweyWest(lm(x ~ 1), lag=L, prewhite=FALSE, adjust=FALSE)` | **Small-sample $\frac{n}{n-1}$ factor**: $\hat{\omega}_{\text{dof}}^2 = \max\!\big(\hat{\omega}^2 \cdot \frac{n}{n-1},\; 0\big)$, $\widehat{\text{SE}}_{\text{dof}} = \sqrt{\hat{\omega}_{\text{dof}}^2 / n}$ — guarantees exact continuity with `ddof=1` $t_{\text{IID}}$ at $h = 1$ ($L = 0$) |
| **Non-positive LRV handling** | **Fail-closed `ScaleAware64Epsilon` guard**: compute $S = |\hat{\gamma}_0| + 2\sum_{\ell=1}^L |w_\ell \hat{\gamma}_\ell|$ and $\tau = 64(L + 1)\epsilon_{\text{mach}} S$. If $\hat{\omega}^2 < -\tau \implies$ `Err(HacFailureReason::MaterialNegativeLongRunVariance)`; if $-\tau \le \hat{\omega}^2 < 0$, snap to $0.0$; then $\widehat{\text{SE}} = 0 \implies$ `Err(HacFailureReason::ZeroStandardError)`. Never silently returns $t = 0$. | Non-negative clamp $\max(\cdot, 0.0)$; returns `t_stat_hac = 0.0` if $\widehat{\text{SE}}_{\text{dof}} \le 10^{-12}$ (and `p_value = 1.0` downstream when $n \le 1$) |
| **Two-sided p-value** | $p = \operatorname{two\_sided\_normal\_p}(z) = 2\,\Phi(-|z|)$ via L0 `alfars_finmath::norm_cdf` (eliminating baseline `statrs` `2 * (1 - cdf(|z|))` and upper-tail cancellation) | $p = \operatorname{two\_sided\_normal\_p}(t_{\text{HAC}})$ |

- **Complexity**: Both estimators execute in $O(n \cdot L)$ time and $O(n)$ (or $O(1)$ without centering vector) space.

### 2.3 Lag-$k$ Cross-Sectional Rank Autocorrelation (`summarize_rank_autocorr`)

Measures cross-sectional signal persistence (turnover proxy) at both the strategy's rebalance lag $k = \max(\text{rebalance\_every}, 1)$ and lag $1$ (reusing the lag-$k$ pass directly when $k = 1$):

- For each session $t \in [\text{start\_t} + k,\; D)$, collect all assets $i$ where both `valid_mask[(t-k)*N + i]` and `valid_mask[t*N + i]` are true and both $v_{t-k, i}, v_{t, i}$ are finite into reused $O(N)$ buffers (`prev_buf`, `curr_buf`).
- Skip sessions with $< 2$ valid pairs; otherwise evaluate $\rho_t^{(k)} = \operatorname{rank\_ic}(v_{t-k}, v_t)$ and accumulate full-sample, IS (`dates[t] < oos_start`), and OOS (`dates[t] >= oos_start`) means (`0.0` when scored count is `0`).
- **Complexity**: $O(T \cdot N \log N)$ time, $O(N)$ auxiliary space.

---

## 3. Quantile Bucket Assignment, MR Stationary Bootstrap & Decile Geometry (`quantile`)

Module `quantile` (`quantile -> {error, stats}`) owns cross-sectional quantile portfolio bucketing, decile curve geometry, Patton-Timmermann monotonicity testing, decile role taxonomy, and long-only active-excess summaries — with zero dependency on `alfars-book`, `alfars-expr`, or L3 `alfars-mine`.

### 3.1 Compact 1-Byte Bucket Assignment & Deterministic FNV-1a/SplitMix64 Tie-Breaking (`build_quantile_assignment`)

1. **Input validation & `auto_warmup`**:
   - Enforces `groups in 2..=255` (fits in 1-byte tag `1..=groups`, reserving `0` for unassigned/warmup/invalid), `rebalance_every >= 1`, checked `cells = n_dates * n_assets`, `n_dates >= 2`, `n_assets >= 1`, and `min_start_t = warmup.max(1) < n_dates`.
   - When `auto_warmup == true`, advances `start_t` to the earliest session $t \ge \min\_start\_t$ with at least `groups` valid, finite, priceable (`close > 0 && exec > 0` when `price_filter` is supplied) instruments; fails closed if none exists.
2. **Memory layout (`QuantileAssignment`)**:
   Stores `group_of: Vec<u8>` (`cells` bytes), `group_inv_size: Vec<f64>` (`n_dates * groups`), and `skip_rebalance: Vec<bool>` (`n_dates`). This representation is ~90× smaller than holding `groups + 1` dense `f64` weight matrices simultaneously; callers materialize individual deciles (`materialize_group`), `Q_G - Q_1` (`materialize_ls`), or `Q_1 - Q_G` (`materialize_ls_reverse`) on demand.
3. **Cadence carry-forward & `QuantileMinObsPolicy`**:
   - Off-cadence sessions (`prev_rebal_t.is_some() && active_day % rebalance_every != 0`): copy the previous rebalance row's `group_of` and `group_inv_size` in place and set `skip_rebalance[t] = true`.
   - Under-populated rebalance sessions (`m < groups`):
     - `QuantileMinObsPolicy::Raise`: fail closed with `DiagError` reporting the trade date, valid count `m`, and `groups`.
     - `QuantileMinObsPolicy::SkipDay`: if already invested (`prev_rebal_t = Some(prev_t)`), carry forward `prev_t`'s bucket assignment and mark `skip_rebalance[t] = true` (preventing spurious forced liquidation); if not yet invested, leave row `0` and continue (still failing closed after the loop if zero valid rebalance sessions occurred).
4. **Signed-zero normalization & local 11-line FNV-1a + SplitMix64 `tie_break_hash`**:
   - Canonicalize each finite candidate score `-0.0 -> +0.0` before sorting.
   - Break exact ties using a local 11-line deterministic hash over `(date_days: u32, symbol: &str)` that is **bit-exact** with `alfars-book::heuristic::tie_break_hash` without introducing any dependency on `alfars-book`:
     1. $h_0 = \text{0xcbf2\_9ce4\_8422\_2325} \oplus \text{u64::from}(\text{date\_days})$ (FNV-1a 64-bit offset basis);
     2. For each UTF-8 byte $b$ of `symbol`: $h \leftarrow (h \oplus b) \cdot \text{0x0000\_0100\_0000\_01b3} \pmod{2^{64}}$;
     3. SplitMix64 avalanche finalizer:
        $$h \leftarrow (h \oplus (h \gg 30)) \cdot \text{0xbf58\_476d\_1ce4\_e5b9} \pmod{2^{64}}$$
        $$h \leftarrow (h \oplus (h \gg 27)) \cdot \text{0x94d0\_49bb\_1331\_11eb} \pmod{2^{64}}$$
        $$\operatorname{tie\_break\_hash} = h \oplus (h \gg 31)$$
   - Sort ascending by `(canon_score.total_cmp, tie_break_hash(day_days, symbol), symbol)` so Q1 holds the lowest scores and $Q_G$ holds the highest, eliminating alphabetical ticker-prefix bias (`000001.SZ` vs. `600000.SH`) on discrete or binary factors.
5. **Deterministic `array_split` sizing & coverage tracking (`QuantileCoverage`)**:
   - Let $q = \lfloor m / G \rfloor$ and $r = m \bmod G$. Group $g \in \{0, \dots, G - 1\}$ receives contiguous slice length $s_g = q + \mathbf{1}\{g < r\}$, byte tag $(g + 1)$, and equal weight `group_inv_size[t * G + g] = 1.0 / (s_g as f64)`.
   - Track `valid_counts` across all active sessions $t \in [\text{start\_t}, D)$, sort ascending, and emit `QuantileCoverage { active_days, valid_min, valid_median, valid_max }` (with exact midpoint average on even `active_days`).
6. **Complexity**: $O(T_{\text{rebal}} \cdot N \log N + T \cdot N)$ time, $O(T \cdot N)$ bytes (`u8`) + $O(T \cdot G)$ `f64`s.

### 3.2 Patton-Timmermann (2010) MR Test via Politis-Romano (1994) Stationary Bootstrap (`compute_mr_stationary_bootstrap`)

Tests the null hypothesis of a flat or non-monotonic decile return curve ($H_0: \exists j,\; \Delta_j \le 0$) against strict monotonicity ($H_1: \forall j,\; \Delta_j > 0$) across $G \ge 2$ causally oriented daily gross decile return slices $r_{0, t}, \dots, r_{G-1, t}$ ($t = 0, \dots, T - 1$):

1. **Validation & step spreads**:
   - Require finite `block_len > 0.0`, $G \ge 2$, equal slice lengths $T$, and all adjacent step spreads $d_{t, j} = r_{j+1, t} - r_{j, t}$ ($K = G - 1$) finite; return `Ok((None, None))` when `reps == 0 || T < 2`.
   - Observed mean step spreads and MR test statistic:
     $$\bar{d}_j = \frac{1}{T}\sum_{t=0}^{T-1} d_{t, j}, \qquad J_{\text{obs}} = \min_{0 \le j < K} \bar{d}_j$$
2. **Local 6-line `xorshift64*` PRNG (bit-exact with `alfars_mine::gp::xorshift64`, zero L2→L3 dependency)**:
   - Seed state via single SplitMix64 hash of `seed ^ slice_tag` (with domain tags `MR_SLICE_TAG_FULL = 0x243f_6a88_85a3_08d3`, `MR_SLICE_TAG_IS = 0x1319_8a2e_0370_7344`, `MR_SLICE_TAG_OOS = 0xa409_3822_299f_31d0`; if zero, substitute `0x9e37_79b9_7f4a_7c15`).
   - Step function (`xorshift64*`, exact 6-line local implementation):
     $$x \leftarrow x \oplus (x \gg 12); \quad x \leftarrow x \oplus (x \ll 25); \quad x \leftarrow x \oplus (x \gg 27); \quad \text{state} \leftarrow x; \quad \text{out} = x \cdot \text{0x2545\_f491\_4f6c\_dd1d} \pmod{2^{64}}$$
   - Uniform real draw $u \in [0, 1)$: $u = (\text{out} \gg 11) \cdot 2^{-53}$.
3. **Circular stationary bootstrap resampling (geometric block length)**:
   - Block restart probability $q = \min(1 / \text{block\_len},\; 1.0)$ (mean block length $1 / q = \max(\text{block\_len}, 1)$).
   - For each replicate $b \in \{0, \dots, B - 1\}$:
     - Draw initial time index $i_0 = \text{next}() \bmod T$.
     - For $s = 1, \dots, T - 1$: draw $u = (\text{next}() \gg 11) \cdot 2^{-53}$; if $u < q$, draw a fresh uniform index $i_s = \text{next}() \bmod T$; else wrap circularly $i_s = (i_{s-1} + 1) \bmod T$.
     - Form the **null-centered** bootstrap step-spread mean:
       $$\tilde{d}_j^{(b)} = \frac{1}{T}\sum_{s=0}^{T-1} d_{i_s, j} - \bar{d}_j$$
4. **Unstudentized & studentized MR p-values**:
   - **Unstudentized (`mr_pvalue`)**:
     $$J^{*(b)} = \min_{0 \le j < K} \tilde{d}_j^{(b)}, \qquad p_{\text{MR}} = \frac{1}{B}\sum_{b=0}^{B-1} \mathbf{1}\!\left\{J^{*(b)} > J_{\text{obs}}\right\}$$
   - **Studentized (`mr_studentized_pvalue`)** (computed when $B \ge 2$):
     Let $\hat{\sigma}_j = \sqrt{\frac{1}{B-1}\sum_{b=0}^{B-1} \big(\tilde{d}_j^{(b)} - \bar{\tilde{d}}_j\big)^2}$ be the `ddof=1` bootstrap standard error of step spread $j$. If any $\hat{\sigma}_j$ is non-finite or $\le 10^{-15}$, return `None`; otherwise:
     $$J_{\text{obs}}^{(S)} = \min_{0 \le j < K} \frac{\bar{d}_j}{\hat{\sigma}_j}, \qquad J^{*(b, S)} = \min_{0 \le j < K} \frac{\tilde{d}_j^{(b)}}{\hat{\sigma}_j}, \qquad p_{\text{MR}}^{(S)} = \frac{1}{B}\sum_{b=0}^{B-1} \mathbf{1}\!\left\{J^{*(b, S)} > J_{\text{obs}}^{(S)}\right\}$$
5. **Complexity**: $O(B \cdot T \cdot G)$ time, $O((T + B) \cdot G)$ auxiliary space.

### 3.3 Decile Geometry, 7-Variant Role Classification & Active Excess (`compute_decile_geometry`, `classify_decile_role`, `summarize_active_excess`)

1. **Decile Geometry (`compute_decile_geometry`)**:
   Given finite annualized gross decile returns $g_0, \dots, g_{G-1}$ ($G \ge 2$) over index grid $x = (1, 2, \dots, G)$:
   - `spearman_mono`: $\operatorname{pearson\_corr}(\operatorname{average\_ranks}(x),\; \operatorname{average\_ranks}(g))$ (`0.0` if degenerate variance).
   - `linearity_r2`: **signed $R^2$**, $\operatorname{sign}(r_{\text{lin}}) \cdot r_{\text{lin}}^2$ where $r_{\text{lin}} = \operatorname{pearson\_corr}(x, g)$ (`0.0` if degenerate).
   - `step_pos_rate`: $\frac{1}{G-1}\sum_{k=0}^{G-2} \mathbf{1}\{g_{k+1} > g_k\}$.
   - `ew_decile_mean_gross_ann`: $\bar{g} = \frac{1}{G}\sum_{k=0}^{G-1} g_k$.
   - `spread_gross_ann` $= g_{G-1} - g_0$; `top_step_gross_ann` $= g_{G-1} - g_{G-2}$.
   - When `spread_gross_ann > 1e-9`:
     $$\text{long\_share} = \frac{g_{G-1} - \bar{g}}{\text{spread\_gross\_ann}}, \qquad \text{top\_gap} = \frac{\text{top\_step\_gross\_ann}}{\text{spread\_gross\_ann} / (G - 1)}$$
     else `(None, None)`. Optionally chains `compute_mr_stationary_bootstrap` when `mr_inputs` is `Some(...)`.

2. **7-Variant Mutually Exclusive Role Taxonomy (`classify_decile_role`, `RoleThresholds`, `DecileRole`)**:
   Validated thresholds require finite values with `min_daily_icir >= 0.0`, `min_mono in (-1.0, 1.0]`, and `0.0 <= max_short_share < min_long_share <= 1.0` (defaults: `0.15`, `0.70`, `0.48`, `0.35`). Evaluated strictly in priority order on causally oriented `daily_icir` and `geom`:

   | Priority | Condition | Assigned `DecileRole` |
   |---|---|---|
   | 1 | `!daily_icir.is_finite() \|\| daily_icir < 0.0 \|\| geom.spread_gross_ann <= 1e-9` | `Inverted` |
   | 2 | `daily_icir < thresholds.min_daily_icir` | `Weak` |
   | 3 | `geom.top_gap.unwrap_or(-1.0) < 0.0` | `HeadCollapse` |
   | 4 | `geom.spearman_mono < thresholds.min_mono` | `Nonlinear` |
   | 5 | `geom.long_share.unwrap_or(0.0) <= thresholds.max_short_share` | `ShortScreen` |
   | 6 | `geom.long_share.unwrap_or(0.0) >= thresholds.min_long_share` | `LongAlpha` |
   | 7 | Otherwise | `Balanced` |

3. **Active Excess & Long-Only Summary (`summarize_active_excess`, `build_long_only_excess`, `QuantileSliceSummary`, `LongOnlyExcessSummary`)**:
   Over daily active returns $e_t = r_{\text{top}, t} - r_{\text{ew}, t}$ for $t = 0, \dots, n - 1$ ($n = \min(|r_{\text{top}}|, |r_{\text{ew}}|)$, zeros when $n = 0$, $P = \texttt{TRADING\_DAYS\_PER\_YEAR} = 252.0$):
   $$\text{ann} = \bar{e} \cdot P, \qquad \text{TE} = \sqrt{\frac{1}{n-1}\sum_{t=0}^{n-1}(e_t - \bar{e})^2}\sqrt{P} \;\; (0 \text{ if } n \le 1), \qquad \text{IR} = \begin{cases} \text{ann} / \text{TE} & \text{TE} > 10^{-12} \\ 0.0 & \text{otherwise} \end{cases}$$
   Additive cumulative active drawdown: $C_t = \sum_{s=0}^t e_s$, $P_t = \max(0, \max_{s \le t} C_s)$, $\text{MDD}_{\text{active}} = \min_t (C_t - P_t) \le 0$. `build_long_only_excess` takes per-leg `QuantileSliceSummary` snapshots (top/bottom net & gross + equal-weight gross) alongside daily return slices and composes them into `LongOnlyExcessSummary` with annualized return spreads (`top - ew`).

---

## 4. Backtest KPI Summarization (`performance`) & Pure-Slice Verification (`verify`)

### 4.1 Unified Backtest KPIs, Drawdown & Excess-Return Metrics (`performance`)

Module `performance` (`performance -> {error, stats}`) owns the canonical annualization constant `TRADING_DAYS_PER_YEAR: f64 = 252.0` and replaces three copy-pasted KPI loops in `alfars-lab/src/t2_weights.rs`, `alfars-lab/src/reports.rs::compute_drawdown`, and `alfars-executor::legacy::research::compute_report`. Because legacy `BacktestReport` (`compute_backtest_report`) and active T2/quantile summaries (`summarize_backtest_series`) have two deliberate sign/variance calibers, both are preserved explicitly:

| Metric | `summarize_backtest_series` (T2 / Quantile / Slice KPIs) | `compute_backtest_report` (Legacy `BacktestReport` Caliber) |
|---|---|---|
| **Active window & start NAV** | Active slice `[warmup.min(D)..]` of length $n$; `start_nav = nav[active_start - 1]` if `active_start > 0` else `booksize` | Full slice of length $n$; `nav` has length $n + 1$ with initial capital at `nav[0]` |
| **Annualized return (compound)** | $\text{tr} = \frac{\text{end\_nav}}{\text{start\_nav}} - 1$; $(1 + \text{tr})^{252/n} - 1$ if $\text{tr} > -1$, else $-1.0$ | $(\text{nav}[n] / \text{nav}[0])^{\text{ppy} / n} - 1$ (non-positive ratio propagates `NaN`, never clamped) |
| **Annualized return (additive)** | $\bar{r} \cdot 252$ (`total_return` $= \sum r_t$) | $\bar{r} \cdot \text{ppy}$ |
| **Volatility / Sharpe variance** | **Sample `ddof = 1`**: $\sigma_{\text{ann}} = s_r \sqrt{252}$ ($0$ if $n \le 1$); $\text{SR} = \frac{\bar{r} \cdot 252}{\sigma_{\text{ann}}}$ ($0$ if $\sigma_{\text{ann}} \le 10^{-12}$) | **Population `ddof = 0`**: $\sigma_{\text{pop}} = \sqrt{\frac{1}{n}\sum(r_t - \bar{r})^2}$; $\text{SR} = \frac{\bar{r}}{\sigma_{\text{pop}}}\sqrt{\text{ppy}}$ ($0$ if $\sigma_{\text{pop}} < 10^{-12}$) |
| **Max drawdown sign** | **Signed $\le 0$**: compound $\min_t(\text{nav}_t / \text{peak}_t - 1)$, additive $\min_t((\text{nav}_t - \text{peak}_t) / \text{booksize})$ | **Unsigned magnitude $\ge 0$**: $\max_t ((\text{peak}_t - \text{nav}_t) / \text{peak}_t)$ |
| **Calmar** | $\text{ann\_return} / |\text{MDD}|$ ($0$ if $|\text{MDD}| \le 10^{-12}$) | $\text{ann\_return} / \text{MDD}$ ($0$ if $\text{MDD} \le 10^{-12}$) |
| **Turnover** | $\bar{\tau} = \frac{1}{n}\sum \tau_t$, $\tau_{\text{ann}} = 252\,\bar{\tau}$ | Single-sided average daily weight turnover $\frac{1}{2n}\big(\sum_i |w_{0, i}| + \sum_{t=1}^{n-1}\sum_i |w_{t, i} - w_{t-1, i}|\big)$ |

- **Underwater drawdown curve (`compute_drawdown`)**: Single-pass $O(n)$ scan tracking `peak = peak.max(v)` (initialized to $-\infty$) and emitting `if peak > 0.0 { v / peak - 1.0 } else { 0.0 }`.
- **Excess-return metrics (`summarize_excess_returns` $\to$ `Option<ExcessReturnSummary>`)**: Given aligned active returns $e_t = r_t - b_t$ ($n \ge 2$, else `None`) and `periods_per_year = P` (default `TRADING_DAYS_PER_YEAR = 252.0`), computes `ExcessReturnSummary` containing annualized arithmetic excess return $\bar{e} \cdot P$, `ddof=1` tracking error $\text{TE} = s_e \sqrt{P}$, and Information Ratio $\text{IR} = (\bar{e} \cdot P) / \text{TE}$ (`0.0` if $\text{TE} \le 10^{-12}$).
- *(Note: full-sample target downside Sortino ratio relative to risk-free rate $r_f$ lives in `tearsheet_metrics::compute_pm_tearsheet`, documented in [multiple-testing-tearsheet-and-oracle.md](multiple-testing-tearsheet-and-oracle.md#34-4-layer-pm-tearsheet-compute_pm_tearsheet).)*

### 4.2 Pure-Slice Neutrality & Benchmark Verification (`verify`)

Module `verify` (`verify -> {error, stats}`) decouples optimization and strategy-benchmark diagnostics from `alfars-book`, `alfars-strat`, and direct `sha2`:

1. **Optimization Neutrality Verification (`verify_opt_neutrality`, `OptNeutralityInput`)**:
   - Consumes pure borrowed slices (`weights: &[f64]`, `benchmark_weights: &[f64]`, `industries: &[&str]`, row-major $N \times K$ `style_exposures: &[f64]`, `n_styles: usize`, `status: &str`, fingerprints, `tolerance: f64`, `max_position: Option<f64>`).
   - Validates $N > 0$, all finite weights, exact shape lengths, finite `tolerance > 0`, and `upper = max_position.unwrap_or(1.0)` finite in $(0, 1]$.
   - Computes four exact constraint residuals in $O(N K + N \log G_{\text{ind}})$ time:
     $$r_{\text{sum}} = \left|\sum_{i=0}^{N-1} w_i - 1\right|, \qquad r_{\text{bnd}} = \max_{0 \le i < N} \max(-w_i,\; w_i - u,\; 0)$$
     $$r_{\text{ind}} = \max_{g \in \text{Industries}} \left|\sum_{i \in g} (w_i - b_i)\right|, \qquad r_{\text{style}} = \max_{0 \le s < K} \left|\sum_{i=0}^{N-1} (w_i - b_i)\,X_{i, s}\right|$$
   - Fails closed if `status != "solved"` or any residual is non-finite or strictly exceeds `tolerance`. Emits L0b `OptCmpReport` sealed with its deterministic SHA-256 fingerprint (`b"alfars.opt-comparison\0"` + length-prefixed strings + big-endian IEEE-754 `f64::to_bits()`).

2. **Strategy Benchmark Comparison (`compare_strat_benchmarks`, `StratBenchmarkInput`)**:
   - Evaluates `subject`, `equal_weight`, `ic_weighted`, and `inverse_volatility` signal matrices against a shared common label matrix using binary-searched `TradingDate` alignment, pairwise finite non-missing filtering, `minimum_pairs_per_date` gating, and core `stats::rank_ic` (fixing baseline `strat.rs`'s `-0.0` tie-splitting defect).
   - Seals `signal_fingerprint`, `StratBenchmarkScore::deterministic_fingerprint`, and `StratBenchmarkComparison::deterministic_fingerprint` using **L0a `alfars_core::codec::canonical_json::Sha256Sink`** (`domain || (bytes.len() as u64).to_be_bytes() || json_bytes` for domain tags `b"alfars.strat-signal\0"`, `b"alfars.strat-benchmark-score\0"`, and `b"alfars.strat-benchmark-comparison\0"`), eliminating direct `sha2` from `alfars-diag`.
   - **Complexity**: $O(T \cdot N \log N)$ across the four benchmark tracks, $O(N + T)$ auxiliary space.

---

## 5. Complexity Summary (`stats`, `ic`, `quantile`, `performance`, `verify`)

Let $T$ be the number of trading sessions, $N$ the asset universe size, $L$ the HAC truncation lag, $G$ the quantile bucket count, $B$ the MR bootstrap replicate count, and $K$ the style factor count.

| Kernel | Time Complexity | Auxiliary Space |
|---|---|---|
| `stats::{average_ranks, rank_ic}` | $O(N \log N)$ | $O(N)$ |
| `stats::{pearson_corr, pearson_corr_opt, ols_slope, return_moments}` | $O(N)$ | $O(1)$ |
| `stats::linear_quantile_sorted` | $O(1)$ on sorted slice | $O(1)$ |
| `ic::{hac_inference, compute_t_stats}` | $O(T \cdot L)$ | $O(T)$ |
| `ic::{summarize_rank_ic_streaming, summarize_rank_autocorr}` | $O(T \cdot N \log N)$ | $O(N + T)$ |
| `quantile::build_quantile_assignment` | $O(T_{\text{rebal}} \cdot N \log N + T \cdot N)$ | $O(T \cdot N)$ bytes (`u8`) + $O(T \cdot G)$ `f64` |
| `quantile::compute_mr_stationary_bootstrap` | $O(B \cdot T \cdot G)$ | $O((T + B) \cdot G)$ |
| `quantile::{compute_decile_geometry, classify_decile_role}` | $O(G \log G)$ (+ MR if enabled) | $O(G)$ |
| `quantile::summarize_active_excess`, `performance::{summarize_backtest_series, compute_drawdown, compute_backtest_report, summarize_excess_returns}` | $O(T)$ | $O(1)$ ($O(T)$ for drawdown curve) |
| `verify::verify_opt_neutrality` | $O(N \cdot K + N \log G_{\text{ind}})$ | $O(N)$ |
| `verify::compare_strat_benchmarks` | $O(T \cdot N \log N)$ | $O(N + T)$ |
