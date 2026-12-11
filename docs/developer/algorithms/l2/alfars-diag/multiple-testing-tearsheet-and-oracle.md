# `alfars-diag` Multiple Testing, PM Tearsheet & Causal Volatility Regimes, and Pure-NumPy Oracle Contract

> Layer: **L2 Pure-Compute Ex-Post Diagnostics Plane (`alfars-diag`, Depth 4 Read-Only Sink)** · Governing ADR: [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md) · Architecture: [alfars-diag.md](../../../architecture/modules/l2/alfars-diag.md)

This document specifies (1) standard-normal tail and quantile delegation to L0 `alfars-finmath` (eliminating `statrs` workspace-wide and retiring 79 LOC of duplicate Acklam approximation code); (2) multiple-testing inference kernels (`multiple_testing`: NaN-safe Benjamini-Hochberg & Benjamini-Yekutieli FDR, Bailey & López de Prado Deflated Sharpe Ratio, Bailey et al. CSCV Probability of Backtest Overfitting, and two-sided normal statistical power); (3) calendar-aggregated periodic tables, Year × Month YTD matrices, strictly backward-looking rolling metrics, the 4-layer PM tearsheet, and strictly causal expanding-quantile volatility regimes (`tearsheet_metrics`); and (4) the independent offline pure-NumPy/stdlib reference oracle contract (`py-alfars/tests/oracles/diag_stats_oracle.py`). Companion core statistics, streaming Rank IC, dual-convention Newey-West HAC, quantile/MR bootstrap, backtest KPIs, and pure-slice verification live in [stats-ic-hac-and-quantile.md](stats-ic-hac-and-quantile.md).

---

## 1. Normal Tail & Quantile Delegation to L0 `alfars-finmath` (`multiple_testing`)

Under ADR-016, `statrs = "0.17"` is removed across all 21 workspace crates (replacing its only two production call sites in `alfars-diag` and `alfars-warehouse`) and every duplicate Acklam normal-quantile implementation (`79` LOC in `multiple_testing.rs` and `acklam_norm_inv` in `alfars-lab/src/ml_bundle.rs`) converges onto L0 `alfars_finmath::{norm_cdf, norm_inv_scalar}` (sole owner of `libm`).

### 1.1 Cancellation-Free Normal Tail P-Values (`two_sided_normal_p`, `one_sided_normal_p`, `normal_p_value`)

L0 `alfars_finmath::norm_cdf(x)` computes $\Phi(x) = \frac{1}{2}\operatorname{erfc}(-x / \sqrt{2})$ directly via `libm::erfc`, preserving full IEEE-754 mantissa precision deep into the left tail ($x \ll 0$) where $1 - \Phi(|x|)$ would suffer catastrophic cancellation:

- **`two_sided_normal_p(z: f64) -> f64`**:
  $$p_{\text{2-sided}}(z) = \begin{cases} \text{NaN} & \text{if } z \text{ is non-finite} \\ 2\,\Phi(-|z|) = \operatorname{erfc}\!\left(\dfrac{|z|}{\sqrt{2}}\right) & \text{otherwise} \end{cases}$$
  Guarantees exact bit-for-bit even symmetry `two_sided_normal_p(z).to_bits() == two_sided_normal_p(-z).to_bits()` and exact tail decay without premature underflow to `0.0` around $|z| \approx 8.3$.

- **`one_sided_normal_p(z: f64) -> f64`** (upper-tail $P(Z \ge z)$ for pre-registered positive direction):
  $$p_{\text{greater}}(z) = \begin{cases} \text{NaN} & \text{if } z \text{ is non-finite} \\ \Phi(-z) & \text{otherwise} \end{cases}$$
  Using $\Phi(-z)$ directly matches `0.5 * two_sided_normal_p(z)` identically for $z \ge 0$ and avoids subtracting a tiny tail from `1.0` for positive $z$, while remaining within $1$ ULP of `1.0 - 0.5 * two_sided_normal_p(z)` for $z < 0$.

- **`normal_p_value(z: f64, alternative: &str) -> f64`**:
  Unified directional dispatcher replacing `alfars-lab/src/reports.rs::normal_p_value`: maps `"greater"` $\mapsto$ `one_sided_normal_p(z)` and `"two-sided"` $\mapsto$ `two_sided_normal_p(z)` (propagating `NaN` on non-finite `z`).

### 1.2 Extended-Domain Inverse Standard Normal CDF (`inv_norm_cdf`)

Because L0 `alfars_finmath::norm_inv_scalar(p)` intentionally returns `f64::NAN` on the closed boundary $\{0.0, 1.0\}$, `multiple_testing::inv_norm_cdf(p)` wraps it with exact extended-real boundary guards:

| Input Domain | Return Value |
|---|---|
| `!p.is_finite() \|\| !(0.0..=1.0).contains(&p)` | `f64::NAN` |
| `p == 0.0` | `f64::NEG_INFINITY` |
| `p == 1.0` | `f64::INFINITY` |
| `p == 0.5` | `0.0` (exact positive zero) |
| `p in (0.0, 1.0) \ {0.5}` | `alfars_finmath::norm_inv_scalar(p)` |

Inside L0 `alfars_finmath::norm_inv_scalar(p)`:
1. Evaluates Peter Acklam's three-region rational minimax approximation (`P_LOW = 0.02425`, `P_HIGH = 1 - P_LOW`, initial relative error $< 1.15 \times 10^{-9}$).
2. Applies one **tail-accurate Halley refinement step** avoiding upper-tail cancellation:
   $$e = \begin{cases} \Phi(x) - p & p \le 0.5 \\ (1 - p) - \Phi(-x) & p > 0.5 \end{cases}, \qquad u = \frac{e}{\phi(x)}, \qquad x \leftarrow x - \frac{u}{1 + \tfrac{1}{2} x u}$$
   (guarded by `pdf > 0.0 && err.is_finite() && denom.abs() > 1e-12`).
3. **Verified accuracy**: Achieves $< 10^{-14}$ absolute `erfc` roundtrip error and $< 10^{-13}$ relative tail error across $[10^{-15},\; 1 - 10^{-15}]$, with odd symmetry $|\Phi^{-1}(p) + \Phi^{-1}(1 - p)| < 10^{-14}$. Complexity: $O(1)$.

---

## 2. Multiple-Testing Governance Primitives (`multiple_testing`)

Module `multiple_testing` (`multiple_testing -> stats` + L0 `alfars-finmath`) consolidates all four workspace FDR implementations, both Deflated Sharpe Ratio implementations, CSCV-PBO, and normal statistical power.

### 2.1 NaN-Safe Benjamini-Hochberg (`bh_fdr_nan_safe`) & Benjamini-Yekutieli (`by_fdr_nan_safe`) Step-Up FDR

Given raw p-values $p_0, \dots, p_{M-1}$:

1. **Finite-family extraction**: Collect valid pairs $V = \{(i, p_i) : p_i \text{ finite}\}$ of size $m = |V|$. All non-finite positions (`NaN`, `±∞`) remain `f64::NAN` in the output vector (when $m = 0$, return all-`NaN`).
   - *Governance-caller note*: Cumulative ledger and warehouse policies (`TrialLedger`, `DeclarativeWarehouse`) deliberately map missing or failed-probe p-values to `1.0` **before** calling `bh_fdr_nan_safe` / `by_fdr_nan_safe` so rejected/unmeasurable trials never shrink the cumulative testing family $M_{\text{cum}}$. Separating conservative `NaN -> 1.0` policy mapping at the L3 governance layer from pure NaN-preserving FDR math keeps `alfars-diag` general and side-effect-free.
2. **Deterministic sort**: Sort $V$ ascending by `(p.total_cmp, orig_idx)` to produce ordered pairs $((i_1, p_{(1)}), \dots, (i_m, p_{(m)}))$.
3. **Dependence penalty multiplier**:
   $$c(m) = \begin{cases} 1.0 & \text{BH (independent or PRDS hypotheses)} \\ H_m = \displaystyle\sum_{k=1}^{m} \frac{1}{k} & \text{BY (arbitrary cross-hypothesis dependence)} \end{cases}$$
4. **Backward cumulative-minimum step-up sweep** ($k = m, m - 1, \dots, 1$):
   $$q_{(k)}^{\text{raw}} = p_{(k)} \cdot \frac{m \cdot c(m)}{k}, \qquad r_k = \min\!\big(r_{k+1},\; q_{(k)}^{\text{raw}}\big) \quad (r_{m+1} = +\infty)$$
   $$q_{i_k} = \operatorname{clamp}(r_k,\; 0.0,\; 1.0)$$
5. **Invariants**:
   - Exact monotonicity: $p_a \le p_b \implies q_a \le q_b$ for all finite pairs;
   - Exact domination: $p_i \le q_i^{\text{BH}} \le q_i^{\text{BY}} \le 1.0$ for all $p_i \in [0, 1]$;
   - Exact length and non-finite index preservation.
6. **Complexity**: $O(M \log M)$ time, $O(M)$ auxiliary space.

### 2.2 Bailey & López de Prado (2014) Deflated Sharpe Ratio (`deflated_sharpe_from_moments`, `deflated_sharpe_ratio`)

Two layered entrypoints share one exact mathematical core so both raw return streams (`deflated_sharpe_ratio`) and persisted `TrialLedger` moment records (`deflated_sharpe_from_moments`) produce bit-identical DSR values:

1. **Excess-return preprocessing (`deflated_sharpe_ratio`)**:
   - Risk-free broadcast/alignment: `rf_per_period` empty $\Rightarrow r_{f, t} = 0$; length `1` $\Rightarrow$ broadcast `rf[0]` (returning all-`NaN` if non-finite); length $\ge 2 \Rightarrow$ pairwise over $0..\min(|r|, |r_f|)$.
   - Retain finite excess returns $x_t = r_t - r_{f, t}$ ($T = |x|$). Require $T \ge 3$, finite `periods_per_year` $P > 0$, finite `sr_trials_std_ann` $\ge 0$ (defaults to `1.0` annualized when `None`), and sample (`ddof=1`) standard deviation $s_x > 10^{-15}$.
   - Compute per-period Sharpe $\widehat{\text{SR}} = \bar{x} / s_x$, annualized Sharpe $\widehat{\text{SR}}_{\text{ann}} = \widehat{\text{SR}} \sqrt{P}$, and **population** central moments (`stats::return_moments`) $g_3$ (skewness) and $\kappa_{\text{ex}} = \kappa - 3$ (excess kurtosis).
2. **Expected maximum null Sharpe threshold (`deflated_sharpe_from_moments`)**:
   Let $N_{\text{eff}} = \max(N_{\text{trials}}, 1)$, $\gamma \approx 0.5772156649015329$ (`EULER_GAMMA`), $e = \exp(1)$, and per-period cross-trial Sharpe dispersion $\sigma_{\text{SR}} = \sigma_{\text{SR, ann}} / \sqrt{P}$:
   $$\text{SR}^* = \begin{cases} 0 & \text{if } N_{\text{eff}} \le 1 \\ \sigma_{\text{SR}}\left[(1 - \gamma)\,\Phi^{-1}\!\left(1 - \dfrac{1}{N_{\text{eff}}}\right) + \gamma\,\Phi^{-1}\!\left(1 - \dfrac{1}{N_{\text{eff}} \cdot e}\right)\right] & \text{if } N_{\text{eff}} > 1 \end{cases}, \qquad \text{SR}_{\text{ann}}^* = \text{SR}^* \sqrt{P}$$
3. **Non-normal Sharpe variance adjustment & Probabilistic Sharpe Ratio (PSR) tail**:
   With total kurtosis $\kappa = \kappa_{\text{ex}} + 3$:
   $$V_{\text{SR}} = \max\!\left(1 - g_3\,\widehat{\text{SR}} + \frac{\kappa - 1}{4}\,\widehat{\text{SR}}^2,\; 10^{-12}\right)$$
   $$z_{\text{DSR}} = \frac{(\widehat{\text{SR}} - \text{SR}^*)\sqrt{T - 1}}{\sqrt{V_{\text{SR}}}}, \qquad \text{DSR} = \operatorname{clamp}\!\big(\Phi(z_{\text{DSR}}),\; 0.0,\; 1.0\big)$$
   Negative skewness ($g_3 < 0$) and heavy tails ($\kappa > 3$) strictly enlarge $V_{\text{SR}}$ whenever $\widehat{\text{SR}} > 0$, lowering DSR relative to a positively skewed series with identical mean and variance.
4. **Complexity**: $O(T)$ time and $O(T)$ space for `deflated_sharpe_ratio`; $O(1)$ time and space for `deflated_sharpe_from_moments`.

### 2.3 Bailey et al. (2017) CSCV Probability of Backtest Overfitting (`probability_of_backtest_overfitting`)

Given an $N \times T$ matrix of aligned periodic strategy returns ($N \ge 2$ strategies), an even block count $S \ge 2$ with $T \ge 2 S$, `max_combos >= 1`, `seed: u64`, `rf_per_period`, and finite `periods_per_year` $P > 0$ (invalid shapes return `NaN` fields):

```mermaid
flowchart LR
    M["Returns Matrix (N x T) + rf"] --> TRIM["Tail-Align to S Equal Blocks: offset = T - S * floor(T/S)"]
    TRIM --> PRE["Precompute O(N*T) Block Sufficient Stats (sum_x, sum_x2, count) + Totals"]
    PRE --> SPLITS["Balanced C(S, S/2) Splits: Exhaustive if <= max_combos else SplitMix64 Sample"]
    SPLITS --> EVAL["Per Split: IS = sum(S/2 blocks), OOS = tot - IS in O(N*S)"]
    EVAL --> RANK["IS-Best n* -> OOS 1-Based Midrank r* -> Logit lambda = ln(w_bar / (1 - w_bar))"]
    RANK --> AGG["PBO = P(lambda <= 0), logit_mean, logit_median"]
```

1. **Equal-length tail block partitioning**: Set `block_len = T / S` and `offset = T - block_len * S`, dropping the oldest $T \bmod S$ observations so all $S$ contiguous blocks cover `[offset + b * block_len .. offset + (b + 1) * block_len)` with identical length.
2. **Block sufficient-statistics precomputation ($O(N \cdot T)$)**:
   For every strategy $n \in [0, N)$ and block $b \in [0, S)$, sum finite excess returns $x_{n, t} = r_{n, t} - r_{f, t}$ into `(sum_x, sum_x2, count)` and store full-matrix row totals `(tot_s1, tot_s2, tot_cnt)`.
3. **Balanced split generation**:
   - Compute $\binom{S}{S/2}$ via overflow-safe GCD-reduced `u128` (`binom_saturating`).
   - If $\binom{S}{S/2} \le \text{max\_combos}$: deterministically enumerate **all** $\binom{S}{S/2}$ $(S/2)$-subsets in lexicographic order.
   - Otherwise: sample `max_combos` distinct sorted $(S/2)$-subsets via partial Fisher-Yates backed by deterministic `SplitMix64(seed)` with `HashSet` deduplication.
4. **Per-split $O(N \cdot S)$ Sharpe evaluation & OOS logit**:
   For each in-sample subset $J$ ($|J| = S / 2$):
   - Sum block triples over $b \in J$ to obtain IS sufficient stats $(s_1^{\text{IS}}, s_2^{\text{IS}}, c^{\text{IS}})$, and subtract from row totals in $O(1)$ to obtain exact complement OOS stats $(s_1^{\text{OOS}}, s_2^{\text{OOS}}, c^{\text{OOS}})$.
   - Compute `ddof=1` annualized Sharpe from sufficient stats (`0.0` if $c < 2$ or $s \le 10^{-15}$):
     $$\bar{x} = \frac{s_1}{c}, \qquad \widehat{\text{SR}} = \frac{\bar{x}}{\sqrt{\max\!\left(\dfrac{s_2 - s_1 \bar{x}}{c - 1},\; 0.0\right)}}\sqrt{P}$$
   - Select IS winner $n^* = \arg\max_n \widehat{\text{SR}}_{\text{IS}}(n)$ with deterministic lowest-index tie-break (strict `>`).
   - Compute the **1-based OOS midrank** of $y^* = \widehat{\text{SR}}_{\text{OOS}}(n^*)$ across $\{\widehat{\text{SR}}_{\text{OOS}}(n)\}_{n=0}^{N-1}$:
     $$r^* = \#\{n : y_n < y^*\} + \frac{\#\{n : y_n = y^*\} + 1}{2}$$
   - Map to open-interval relative rank and logit:
     $$\bar{w} = \operatorname{clamp}\!\left(\frac{r^*}{N + 1},\; 10^{-12},\; 1 - 10^{-12}\right), \qquad \lambda_c = \ln\!\left(\frac{\bar{w}}{1 - \bar{w}}\right)$$
5. **Aggregation**: Over $C$ evaluated splits,
   $$\text{PBO} = \frac{1}{C}\sum_{c=1}^{C}\mathbf{1}\{\lambda_c \le 0\}, \qquad \bar{\lambda} = \frac{1}{C}\sum_{c=1}^{C}\lambda_c, \qquad \text{logit\_median} = \operatorname{median}(\lambda_1, \dots, \lambda_C)$$
   (exact arithmetic midpoint on even $C$).
6. **Complexity**: $O(N \cdot T + C \cdot N \cdot S)$ time (a $\approx \text{block\_len}\times$ speedup over naive $O(C \cdot N \cdot T)$ re-slicing), $O(N \cdot S + C)$ auxiliary space.

### 2.4 Two-Sided Normal Statistical Power (`statistical_power`)

Absorbed from `alfars-lab/src/declarative_warehouse.rs` and aligned with `alfars-warehouse/src/diag.rs`'s Minimum Detectable Effect (MDE):

Given effect size $\delta$ (e.g., $\overline{\text{IC}}$), standard error $\text{SE} > 0$ (e.g., $s_{\text{IC}} / \sqrt{n}$), and two-sided significance level $\alpha \in (0, 1)$:
$$z_{\text{crit}} = \Phi^{-1}\!\left(1 - \frac{\alpha}{2}\right), \qquad \operatorname{statistical\_power}(\delta, \text{SE}, \alpha) = \Phi\!\left(\frac{|\delta|}{\text{SE}} - z_{\text{crit}}\right)$$

- Returns `None` / `NaN` when any argument is non-finite, $\text{SE} \le 0$, or $\alpha \notin (0, 1)$.
- Exact algebraic inverse with `alfars-warehouse`'s MDE gate at desired power $1 - \beta$: $\text{MDE} = \big[\Phi^{-1}(1 - \alpha_{\text{fam}}/2) + \Phi^{-1}(1 - \beta)\big] \cdot \text{SE}$.
- **Complexity**: $O(1)$ time and space.

---

## 3. PM Tearsheet & Strictly Causal Volatility Regimes (`tearsheet_metrics`)

Module `tearsheet_metrics` (`tearsheet_metrics -> stats`, `chrono`) computes multi-granularity calendar tables, rolling diagnostics, underwater episode anatomy, tail risk, benchmark decomposition, and strictly causal volatility regimes with zero `.expect()` calls (fixing baseline line `1223`'s `clean.last().expect("non-empty")` to panic-free `.copied().unwrap_or(f64::NAN)`).

### 3.1 Geometric Periodic Aggregation (`compute_periodic_table`)

Groups aligned `(dates[i], returns[i])` ($n = \min(|\text{dates}|, |\text{returns}|)$) into a `BTreeMap<String, Vec<usize>>` keyed strictly by `PeriodicFreq`:
- `PeriodicFreq::Monthly` $\to$ `"YYYY-MM"`
- `PeriodicFreq::Weekly` $\to$ ISO-8601 week `"YYYY-Www"` via `d.iso_week()`
- `PeriodicFreq::Yearly` $\to$ `"YYYY"`
*(Quarterly `"Q"` is intentionally not a `PeriodicFreq` variant — aligned across Rust and Python `.pyi` stubs under ADR-016.)*

For each chronological group $p$ (filtering finite returns $r_t$):
- Compounded return: $R_p = \prod_{t \in p} (1 + r_t) - 1$ (`NaN` if empty or non-finite);
- Annualized vol (`ddof=1`): $s_p \sqrt{P}$ (`NaN` if $< 2$ finite sessions or invalid $P$);
- Intra-period signed max drawdown: $\min_{t \in p}(E_t / \text{peak}_t - 1) \le 0$ starting from $E_0 = 1.0$;
- Mean `turnover_1way` and `cash_ratio` over finite values in $p$;
- Optional benchmark: $B_p = \prod_{t \in p}(1 + b_t) - 1$, `active_ret` $= R_p - B_p$, `beat_bm` $= \text{Some}(\text{active\_ret} > 0.0)$.
- **Complexity**: $O(T \log G_p)$ time, $O(T)$ space.

### 3.2 Year × Month Return Matrix with YTD (`compute_monthly_matrix`)

Partitions finite daily returns into `[Vec<f64>; 12]` per calendar year (`BTreeMap<i32, _>`):
- Month cell $M_{y, m} = \prod_{t \in (y, m)} (1 + r_t) - 1$ (`f64::NAN` if no finite observations in month $m$);
- Year-to-date return compounds populated months multiplicatively:
  $$\text{YTD}_y = \prod_{m:\; \text{populated}} (1 + M_{y, m}) - 1 = \prod_{t \in y} (1 + r_t) - 1$$
- **Complexity**: $O(T \log Y)$ time, $O(T)$ space.

### 3.3 Strictly Backward-Looking Rolling Metrics (`compute_rolling_metrics`)

For each session $t \in [0, T)$ and window length $W$:
- **Warm-up & invalid config**: If $W = 0$, $P \le 0$ (or non-finite), or $t + 1 < W$, emit `NaN` for all seven numeric columns (`ret`, `vol_ann`, `sharpe`, `mdd`, `active_ret`, `ir`, `beta`).
- **Causal window $[t + 1 - W ..= t]$** (depends strictly on indices $\le t$, guaranteeing bit-exact truncation invariance under any future mutation at $s > t$):
  - `ret`: geometric compound return over finite $r_i$;
  - `vol_ann`: `ddof=1` sample std $\times \sqrt{P}$ ($\ge 2$ finite obs);
  - `sharpe`: $\frac{\overline{r - r_f}}{s_{r - r_f}} \sqrt{P}$ (`ddof=1`, `NaN` if $s \le 10^{-15}$ or $< 2$ obs);
  - `mdd`: intra-window signed max drawdown $\le 0$;
  - With benchmark (pairwise finite `(r_i, b_i)`):
    - `active_ret` $= \prod(1 + r_i) - \prod(1 + b_i)$;
    - `ir` $= \frac{\overline{r - b}}{s_{r - b}}\sqrt{P}$ (`ddof=1`, `NaN` if $s \le 10^{-15}$);
    - `beta`: excess-return OLS slope $\hat{\beta} = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (y_i - \bar{y})^2}$ where $x_i = r_i - r_{f, i}$, $y_i = b_i - r_{f, i}$ (`NaN` if $s_y \le 10^{-15}$ or $< 2$ pairs).
- **Complexity**: $O(T \cdot W)$ time, $O(W + T)$ space.

### 3.4 4-Layer PM Tearsheet (`compute_pm_tearsheet`)

Composes all four institutional PM diagnostic layers in one pass:

1. **Layer 1 — Temporal Stability & Underwater Anatomy**:
   - Monthly & weekly win rates ($\text{frac}\{R_p > 0\}$), active win rates ($\text{frac}\{R_p - B_p > 0\}$), `monthly_active_median` (R-7 quantile $0.50$), `worst_month`, and `max_losing_months_streak` (longest consecutive run of finite months with $R_m < 0$).
   - Rolling Sharpe R-7 quantiles (`p10`, `p25`, `p50`) and `rolling_active_pos_pct`.
   - **Drawdown episode state machine (`analyze_underwater`, $O(T)$)**:
     Updates $E_t = E_{t-1}(1 + r_t)$ over finite returns. A session recovers or sets a new peak whenever $E_t \ge \text{peak} \cdot (1 - 10^{-12})$ (guarding against IEEE-754 roundoff keeping a recovered series underwater). Below peak, records $\text{dd}_t = E_t / \text{peak} - 1 < 0$, increments `cur_uw`, and tracks the deepest trough date and depth of the active episode. Emits closed episodes with `recovery_date = Some(date)` and any unrecovered tail episode with `recovery_date = None`, sorts by `(depth asc, duration_days desc, peak_date asc)`, and retains the top 3 (`top_drawdowns`). Aggregates over all $N$ finite sessions (including $\text{dd}_t = 0$ on peak days):
     $$\text{avg\_drawdown} = \frac{1}{N}\sum_{t=1}^{N}\text{dd}_t, \qquad \text{ulcer\_index} = \sqrt{\frac{1}{N}\sum_{t=1}^{N}\text{dd}_t^2}$$

2. **Layer 2 — Daily Tail & Concentration Diagnostics**:
   - **Ex-Best-$N$ days (`ex_best_n_cagr`, `ex_best_n_sharpe`)**: Sort finite return indices descending by `(r.total_cmp desc, idx asc)`, **zero out** (do not delete, preserving horizon $T$) the top $\min(\text{ex\_best\_days}, T)$ returns, and recompute geometric CAGR and `ddof=1` excess Sharpe.
   - **Sortino ratio** (full-sample target downside deviation relative to $r_f$, denominator $T$, not downside count):
     $$\text{DD}_{\text{down}} = \sqrt{\frac{1}{T}\sum_{t=1}^{T} \min(r_t - r_{f, t},\; 0.0)^2}, \qquad \text{Sortino} = \frac{\overline{r - r_f}}{\text{DD}_{\text{down}}}\sqrt{P} \;\; (\text{NaN if } \text{DD}_{\text{down}} \le 10^{-15})$$
   - **Population moments (`skew`, `excess_kurtosis`)**: Delegated to `stats::return_moments` ($n \ge 3$, $m_2 > 10^{-30}$).
   - **Empirical tail metrics** (via R-7 `stats::linear_quantile_sorted` on sorted finite returns $Q_{0.01}, Q_{0.05}, Q_{0.95}$):
     - $\text{CVaR}_{95} = \operatorname{mean}\{r_t : r_t \le Q_{0.05}\}$, $\text{CVaR}_{99} = \operatorname{mean}\{r_t : r_t \le Q_{0.01}\}$;
     - `worst_1d` $= \min_t r_t$; `worst_5d` $= \min_t \big(\prod_{k=0}^{4}(1 + r_{t+k}) - 1\big)$ over all contiguous 5-session finite windows (`NaN` if $T < 5$);
     - `tail_ratio` $= Q_{0.95} / |Q_{0.05}|$ (`NaN` if $|Q_{0.05}| \le 10^{-15}$);
     - `gain_to_pain` $= \frac{\sum_t r_t}{\sum_{r_t < 0} |r_t|}$ (`NaN` if denominator $\le 10^{-15}$).

3. **Layer 3 — Benchmark & Strictly Causal Volatility Regime Decomposition**:
   - Pairwise-finite aligned `corr` (`ddof=1` std guard $> 10^{-15}$, clamped to $[-1, 1]$), excess-return `beta`, `jensen_alpha_ann` $= (\overline{r - r_f} - \hat{\beta}\,\overline{b - r_f}) \cdot P$, `active_cagr` $= \text{CAGR}_r - \text{CAGR}_b$, `tracking_error_ann` $= s_{r - b}\sqrt{P}$, `information_ratio` $= (\overline{r - b}\cdot P) / \text{TE}_{\text{ann}}$.
   - **Up/down capture ratios** (both monthly from `PeriodicFreq::Monthly` and daily):
     $$\text{Capture}_{\text{up}} = \frac{\prod_{b_t > 0}(1 + r_t) - 1}{\prod_{b_t > 0}(1 + b_t) - 1}, \qquad \text{Capture}_{\text{down}} = \frac{\prod_{b_t < 0}(1 + r_t) - 1}{\prod_{b_t < 0}(1 + b_t) - 1}$$
     (`NaN` if bucket empty or denominator magnitude $\le 10^{-15}$).
   - **Strictly Causal Expanding-Quantile Volatility Regimes (`classify_vol_regimes_causal`, `RV_WINDOW = 20`)**:
     For each session $t \in [0, T)$:
     1. Require $t + 1 \ge 20$, finite $b_t$, and $\ge 2$ finite values in trailing slice $b[t - 19 ..= t]$ (else `None`).
     2. Compute trailing realized volatility $\text{rv}_{20}[t] = \operatorname{sample\_std}(b[t - 19 ..= t])$ (`ddof=1`).
     3. Insert $\text{rv}_{20}[t]$ into a maintained sorted expanding vector `seen_rv_sorted` via `partition_point(|&x| x < rv)`.
     4. Evaluate R-7 expanding terciles $q_{33} = Q(\text{seen\_rv\_sorted}, 1/3)$ and $q_{67} = Q(\text{seen\_rv\_sorted}, 2/3)$:
        $$\text{Regime}(t) = \begin{cases} \text{Low} & \text{if } \text{rv}_{20}[t] \le q_{33} \\ \text{Mid} & \text{if } q_{33} < \text{rv}_{20}[t] \le q_{67} \\ \text{High} & \text{if } \text{rv}_{20}[t] > q_{67} \end{cases}$$
     - **Truncation-invariance invariant**: Because both $\text{rv}_{20}[t]$ and `seen_rv_sorted` depend exclusively on indices $\le t$, truncating or mutating future benchmark returns at $s > t$ (including injecting a $15\times$ future volatility shock) leaves every historical label `labels[0..=t]` **bit-identical**.
     - **Annualized regime active return (`VolRegimeActiveRet`)**: For each regime bucket with count $n_R > 0$, reports $\frac{1}{n_R}\sum_{t \in R}(r_t - b_t) \cdot P$ (`NaN` when $n_R = 0$).
     - **Complexity**: $O(T \cdot W + T^2)$ worst case due to sorted `Vec::insert` (microseconds for $T \lesssim 10^4$ daily sessions), $O(T)$ space.

4. **Layer 4 — Portfolio & Execution Microstructure**:
   - Cash distribution: `cash_mean`, `cash_median` (R-7 $0.50$), `cash_p90` (R-7 $0.90$), `cash_max` (last element of sorted finite slice via panic-free `.last().copied().unwrap_or(f64::NAN)`), and `cash_pct_gt_20pct` $= \text{frac}\{c_t > 0.20\}$.
   - Holdings: `holdings_mean`, `holdings_min`, `holdings_max`.
   - Turnover efficiency: let $\tau_{\text{ann}} = \operatorname{mean}(\text{turnover\_1way}) \cdot P$; when finite and $> 10^{-12}$, `ret_per_turnover_bps` $= (\text{CAGR}_r / \tau_{\text{ann}}) \cdot 10^4$ and `active_ret_per_turnover_bps` $= (\text{active\_cagr} / \tau_{\text{ann}}) \cdot 10^4$.

---

## 4. Independent Pure-NumPy/Stdlib Reference Oracle Contract (`diag_stats_oracle.py`)

Under ADR-016 Stage 3, `py-alfars/tests/oracles/diag_stats_oracle.py` closes the independent offline verification gate for `alfars-diag` across `py-alfars/tests/test_human_oracles.py`, `py-alfars/tests/test_diag_core.py`, and CI (see [verification-and-oracles.md](../../../architecture/verification-and-oracles.md)). It permanently retires the baseline external `Rscript` (`sandwich`/`lmtest`) subprocess test.

### 4.1 Hard Independence & Zero-Optional-Dependency Rules

- **Permitted imports strictly**: `numpy` and Python standard library (`math`, `itertools`, `datetime`, `dataclasses`, `typing`) only.
- **Strictly forbidden**: `scipy`, `statsmodels`, `sklearn`, `pandas`, `vectorbt`, `cvxpy`, `clarabel`, `lightgbm`, and any `alfars` runtime import — enforced hermetically in CI under the `sys.meta_path` optional-dependency import blocker.
- **Algorithmic independence**: Every oracle family uses an independent reference formulation rather than copying Rust's internal optimizations (e.g., bracketed bisection/Newton inversion of `math.erfc` instead of Acklam rational coefficients for $\Phi^{-1}$; direct `itertools.combinations` + sub-matrix slicing instead of Rust's block sufficient-statistics subtraction for CSCV-PBO; vectorized NumPy covariance/autocovariance sums instead of streaming scalar loops).

### 4.2 Six Reference Oracle Families

```mermaid
flowchart LR
    F1["1. oracle_rank_ic_and_hac (Tie-Invariant Rank IC, Dual HAC & Autocorr)"] --> G["test_human_oracles.py & test_diag_core.py (CI Gate)"]
    F2["2. oracle_fdr_bh_by (NaN-Safe BH & BY Step-Up FDR, Directional p & Power)"] --> G
    F3["3. oracle_deflated_sharpe_ratio (math.erfc CDF/Inv, Moments, SR* & DSR)"] --> G
    F4["4. oracle_cscv_pbo (Exact itertools.combinations Splits, PBO, Logit & Degradation Slope)"] --> G
    F5["5. oracle_pm_tearsheet (Periodic M/W/Y, Matrix, Rolling, Drawdowns, CVaR-95, Causal Regimes & KPIs)"] --> G
    F6["6. oracle_quantile_and_mr_bootstrap (FNV-1a/SplitMix64 Buckets, Decile Geometry & xorshift64* MR)"] --> G
```

1. **`oracle_rank_ic_and_hac`**:
   - Independently implements `-0.0`-canonicalized 1-based average ranks, scale-invariant Pearson correlation, pairwise-finite Spearman Rank IC, streaming multi-horizon Rank IC (forward VWAP & close settlement-date attribution), lag-$k$ / lag-1 rank autocorrelation, and **both** Newey-West Bartlett HAC formulas: strict unadjusted `hac_inference` (including `ScaleAware64Epsilon` material-negative LRV & zero-SE rejection) and multi-horizon `n / (n - 1)` `compute_t_stats` (`t_stat`, `t_stat_hac`, `p_value`).
   - Explicitly probes `-0.0` vs. `+0.0` tie invariance (verifying the baseline `strat.rs` bug cannot recur).

2. **`oracle_fdr_bh_by`**:
   - Independently implements NaN-safe Benjamini-Hochberg (`bh_fdr_nan_safe`) and Benjamini-Yekutieli (`by_fdr_nan_safe` with harmonic sum $H_m = \sum_{k=1}^m 1/k$) step-up backward cumulative minimum clamped to $[0, 1]$, plus `two_sided_normal_p` (`math.erfc(abs(z) / math.sqrt(2.0))`), `one_sided_normal_p`, and `statistical_power`.

3. **`oracle_deflated_sharpe_ratio`**:
   - Independently implements $\Phi(z) = 0.5 \cdot \operatorname{erfc}(-z / \sqrt{2})$ via stdlib `math.erfc` and $\Phi^{-1}(p)$ via bracketed bisection/Newton inversion of `math.erfc` (algorithmically independent of Acklam's polynomials), population central moments (`skew`, `excess_kurtosis`), `sr_ann`, Euler-Mascheroni `sr_star` (`sr_benchmark_ann`), and non-normal `dsr` across both raw returns and stored-moment inputs (including mirrored skewness sign-flip and risk-free broadcast vs. pairwise parity).

4. **`oracle_cscv_pbo`**:
   - Uses stdlib `itertools.combinations(range(S), S // 2)` and direct NumPy sub-matrix concatenation/slicing (independent of Rust's $O(N \cdot S)$ block sufficient-statistics complement subtraction) to compute exact `pbo`, `logit_mean`, `logit_median`, `n_combos`, and the diagnostic OLS performance-degradation slope $\hat{\beta}_{\text{deg}} = \operatorname{Cov}(\text{SR}_{\text{IS}}^*, \text{SR}_{\text{OOS}}^*) / \operatorname{Var}(\text{SR}_{\text{IS}}^*)$ across balanced splits, verifying genuine-alpha (`pbo == 0.0`) vs. pure-overfit (`pbo -> 1.0`) regimes.

5. **`oracle_pm_tearsheet`**:
   - Uses `datetime.date` (`isocalendar()` for ISO weeks) and pure NumPy to cross-check `compute_periodic_table` (`Monthly`/`Weekly`/`Yearly`), `compute_monthly_matrix` (YTD identity), `compute_rolling_metrics` (strict backward causality), `analyze_underwater` (top-3 drawdown episodes, `max_underwater_days`, `avg_drawdown`, `ulcer_index`), `ex_best_n_cagr`/`sharpe`, `sortino`, R-7 `cvar_95`/`cvar_99`/`tail_ratio`, `worst_1d`/`worst_5d`, `gain_to_pain`, `up/down_capture`, strictly causal `classify_vol_regimes_causal` (`RV_WINDOW = 20`, verified bit-identical under a $15\times$ future vol shock), Layer 4 microstructure KPIs, plus `performance` (`summarize_backtest_series`, `compute_drawdown`, `compute_backtest_report`, `summarize_excess_returns`) and `verify` (`verify_opt_neutrality`, `compare_strat_benchmarks`).

6. **`oracle_quantile_and_mr_bootstrap`**:
   - Independently implements `-0.0`-canonicalized quantile bucketing with 64-bit masked FNV-1a + SplitMix64 `tie_break_hash`, `array_split` sizing, `QuantileMinObsPolicy::{Raise, SkipDay}`, `QuantileCoverage`, `compute_decile_geometry` (`spearman_mono`, signed `linearity_r2`, `step_pos_rate`, `long_share`, `top_gap`), 7-variant `classify_decile_role`, `summarize_active_excess`, and deterministic Politis-Romano / Patton-Timmermann MR stationary bootstrap (64-bit masked SplitMix64 seed + `xorshift64*` draw sequence verifying exact replicate determinism alongside raw and studentized MR p-values).

### 4.3 Exact Verification Matrix & Acceptance Tolerances

| # | Oracle Family | Target Rust / Python Entry Points | Required Test Scenarios | Acceptance Tolerances |
|---|---|---|---|---|
| **1** | **`oracle_rank_ic_and_hac`** | `stats::{average_ranks, pearson_corr, pearson_corr_opt, rank_ic, ols_slope}`, `ic::{hac_inference, HacInferenceResult, HacFailureReason, compute_t_stats, summarize_ic_slice, summarize_rank_ic_streaming, summarize_rank_autocorr}`, `alfars.evaluate_rank_ic` | Exact ties + `-0.0` vs. `+0.0` invariance; tiny-scale ($10^{-11}$) signals; multi-horizon VWAP/close settlement-date IS/OOS split; lag-$k$ & lag-1 autocorr; strict `hac_inference` (evaluated, material negative LRV, zero SE) vs. `n/(n-1)` `compute_t_stats` | **`atol = 1e-12`**; **exact** `HacFailureReason` / `NotEvaluated` reasons, `scored_days`, and `-0.0` tie equality |
| **2** | **`oracle_fdr_bh_by`** | `multiple_testing::{bh_fdr_nan_safe, by_fdr_nan_safe, two_sided_normal_p, one_sided_normal_p, normal_p_value, statistical_power}`, `alfars.evaluate_multiple_testing` | Mixed finite/`NaN`/`±∞` p-values; all-`NaN` family; tied p-values; monotonicity & $p \le q^{\text{BH}} \le q^{\text{BY}} \le 1$; directional `"two-sided"` vs. `"greater"`; extreme tail $|z| \ge 8$; power & MDE inverse | **`atol = 1e-12`**; **exact** `NaN` index preservation & ordering |
| **3** | **`oracle_deflated_sharpe_ratio`** | `multiple_testing::{inv_norm_cdf, deflated_sharpe_ratio, deflated_sharpe_from_moments}`, `stats::return_moments`, `alfars.evaluate_multiple_testing` | `inv_norm_cdf` across $[10^{-15}, 1 - 10^{-15}]$ + `{0.0, 0.5, 1.0, NaN}`; trial penalty monotonicity ($N = 1, 10, 100$); mirrored skewness sign-flip; `rf` broadcast vs. pairwise; raw vs. stored-moments parity; short/flat series `NaN` | **`atol = 1e-11`** (`inv_norm_cdf` `erfc` roundtrip **`< 1e-14`** abs / **`< 1e-13`** rel tail) |
| **4** | **`oracle_cscv_pbo`** | `multiple_testing::probability_of_backtest_overfitting`, `alfars.evaluate_multiple_testing` | Exhaustive $\binom{S}{S/2}$ splits ($S \in \{4, 6, 8\}$) & deterministic sampled splits; non-divisible $T$ tail alignment; genuine alpha (`pbo == 0.0`) vs. overfit (`pbo -> 1.0`); tied OOS midranks; `rf` alignment; `degradation_slope` cross-check | **`atol = 1e-12`** on `pbo`, `logit_mean`, `logit_median`, `degradation_slope`; **exact** `n_combos` |
| **5** | **`oracle_pm_tearsheet`** | `tearsheet_metrics::{compute_periodic_table, compute_monthly_matrix, compute_rolling_metrics, compute_pm_tearsheet, classify_vol_regimes_causal}`, `performance::{summarize_backtest_series, compute_drawdown, compute_backtest_report, summarize_excess_returns}`, `verify::{verify_opt_neutrality, compare_strat_benchmarks}` | Monthly/ISO-Weekly/Yearly compounding; YTD matrix identity; backward-only rolling truncation invariance; closed & unrecovered drawdown episodes + Ulcer Index; ex-best-$N$ zeroing; Sortino; CVaR-95/99; $15\times$ future vol-shock causal regime invariance; compound vs. additive KPIs; neutrality residuals | **`atol = 1e-11`** (`1e-12` on pure KPIs/residuals); **exact** `VolRegime`, `DrawdownEpisode` dates/durations, `beat_bm`, and streak counts |
| **6** | **`oracle_quantile_and_mr_bootstrap`** | `quantile::{build_quantile_assignment, compute_decile_geometry, classify_decile_role, summarize_active_excess, build_long_only_excess, compute_mr_stationary_bootstrap}` | Discrete/binary factor `-0.0` & FNV-1a/SplitMix64 tie-break; `array_split` remainders; `Raise` vs. `SkipDay` carry-forward; `auto_warmup`; all 7 `DecileRole` branches; raw & studentized MR bootstrap determinism across `seed`/`slice_tag` | **Exact** `group_of`, `QuantileCoverage`, `DecileRole`, and PRNG replicate indices; numeric metrics & MR p-values **`atol = 1e-12`** |

---

## 5. Complexity Summary (`multiple_testing` & `tearsheet_metrics`)

Let $M$ be the hypothesis family size, $T$ the number of trading sessions, $N$ the number of CSCV strategies, $S$ the CSCV subperiod count, $C \le \binom{S}{S/2}$ the evaluated split count, $W$ the rolling window length, and $G_p$ the number of calendar periods.

| Kernel | Time Complexity | Auxiliary Space |
|---|---|---|
| `multiple_testing::{two_sided_normal_p, one_sided_normal_p, normal_p_value, inv_norm_cdf, deflated_sharpe_from_moments, statistical_power}` | $O(1)$ | $O(1)$ |
| `multiple_testing::{bh_fdr_nan_safe, by_fdr_nan_safe}` | $O(M \log M)$ | $O(M)$ |
| `multiple_testing::deflated_sharpe_ratio` | $O(T)$ | $O(T)$ |
| `multiple_testing::probability_of_backtest_overfitting` | $O(N \cdot T + C \cdot N \cdot S)$ | $O(N \cdot S + C)$ |
| `tearsheet_metrics::{compute_periodic_table, compute_monthly_matrix}` | $O(T \log G_p)$ | $O(T)$ |
| `tearsheet_metrics::compute_rolling_metrics` | $O(T \cdot W)$ | $O(W + T)$ |
| `tearsheet_metrics::classify_vol_regimes_causal` | $O(T \cdot W + T^2)$ | $O(T)$ |
| `tearsheet_metrics::compute_pm_tearsheet` | $O(T \cdot W + T \log T + T^2)$ | $O(T)$ |
