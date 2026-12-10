# `alfars-strat` Purged Walk-Forward Scheduling, Feature Packing, Prefix Gram Differencing & Linear Solvers

> Layer: **L2 Pure-Compute Alpha Modeling Plane (`alfars-strat`)** · Governing ADR: [ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md) · Architecture: [alfars-strat.md](../../../architecture/modules/l2/alfars-strat.md)

This document specifies the purged walk-forward and live-refit date schedulers (`schedule`), the parallel row-major feature packing and purged forward-return target kernels (`preprocess`), the $O(p^2)$-query prefix Gram accumulation and purged date-level TimeSeriesSplit CV engine (`linear`), and the regularized linear solvers, bounded-simplex water-filling projection, and single-row live inference parity guarantees absorbed and unified under ADR-011.

---

## 1. Purged Walk-Forward & Live-Refit Date Scheduling (`schedule`)

All walk-forward linear, online-expert, and GBDT workflows share a single authoritative date-index scheduler operating strictly on a sorted trading-date axis `dates: &[TradingDate]` of length $T$.

### 1.1 Calendar Window Snapping (`resolve_walkforward_windows`)
Given calendar bounds `fit_window: DateRange`, `inference_window: DateRange`, and optional `cutoff_date: Option<Date>`:

1. **Pre-conditions**: Reject empty `dates` or overlapping/inverted calendar bounds (`fit_window.end() >= inference_window.start()`).
2. **Axis snapping ($O(T)$)**:
   - `fit_start = dates.iter().position(|&d| d >= fit_window.start())`
   - `fit_end = dates.iter().rposition(|&d| d <= fit_window.end())`
   - `inf_start = dates.iter().position(|&d| d >= inference_window.start())`
   - `inf_end = dates.iter().rposition(|&d| d <= inference_window.end())`
   - Fails closed if either resolved interval is empty (`start > end`) or if `fit_end >= inf_start`.
3. **Research cutoff guard**: When `cutoff_date = Some(cut)`, fails closed with a lookahead error if `dates[inf_end] > TradingDate::from(cut)`.

### 1.2 Expanding vs. Rolling Walk-Forward Schedule (`build_walkforward_schedule`)
Given resolved indices `(fit_start, inf_start, inf_end)`, `cadence_days >= 1`, `fit_mode: FitMode`, `rolling_window_days: Option<usize>` (required positive when `FitMode::Rolling`), and `effective_purge: usize`:

For successive cadence anchors $s_k = \text{inf\_start} + k \cdot \text{cadence\_days}$ ($k = 0, 1, \dots$) while $s_k \le \text{inf\_end}$:

$$e_k = \min(s_k + \text{cadence\_days} - 1,\ \text{inf\_end})$$
$$\text{train\_end}_k = s_k - 1 - \text{effective\_purge}$$
$$\text{train\_start}_k = \begin{cases} \text{fit\_start} & \text{if } \text{FitMode::Expanding} \\ \max\big(\text{fit\_start},\ (\text{train\_end}_k + 1) \ominus W_{\text{roll}}\big) & \text{if } \text{FitMode::Rolling} \end{cases}$$

where $\ominus$ denotes saturating subtraction (`saturating_sub`) and $W_{\text{roll}} = \text{rolling\_window\_days}$.

- **Strict causal purge boundary**: `checked_sub(1 + effective_purge)` and the check `train_end >= fit_start` guarantee the exact index invariant:
  $$\text{train\_end}_k + \text{effective\_purge} < s_k$$
  Because features at panel row $t$ are 1-session lagged (`lag_sessions == 1`, built from data through close of $t - 1$) and a forward-return label of horizon $h$ at training row $u$ settles at close of $u + h$, choosing $\text{effective\_purge} \ge h$ enforces $u + h \le \text{train\_end}_k + h \le s_k - 1$: every training label in $[\text{train\_start}_k, \text{train\_end}_k]$ is completely settled **before** inference begins at row $s_k$.
- **Rolling warm-up clamping**: Clamping to `fit_start` ensures early rolling windows never peek before `fit_start` and always span at most $W_{\text{roll}}$ trading sessions ($\text{train\_end}_k - \text{train\_start}_k + 1 \le W_{\text{roll}}$).
- **Legacy CR-082 date-range scheduler (`walk_forward_windows`)**: Chunks the selected inference rows by `cadence`, requires `chunk[0] > 0`, and emits expanding tuples `(DateRange(fit.start(), dates[start - 1]), DateRange(dates[start], dates[end]), chunk.len())` — equivalent to `FitMode::Expanding` with `effective_purge = 0` in `DateRange` coordinates.

### 1.3 Single-Step Live-Refit Scheduling (`resolve_live_refit_train_window`)
Close-of-day live inference at bar `as_of_idx` targets next-session open execution `t_exec = as_of_idx + 1`. The universal causal ceiling is:

$$\text{train\_end}_{\max} = t_{\text{exec}} - (1 + \text{effective\_purge}) = \text{as\_of\_idx} - \text{effective\_purge}$$

When `fit_window = Some(fw)` snaps onto `[fit_start, fit_end]` with anchor $\text{anchor} = \text{fit\_end} + 1$ (otherwise `fit_start = 0` and all modes use $\text{train\_end}_{\max}$):

| `LiveRefitMode` | Active Refit Anchor $s_{\text{act}}$ | Resolved `train_end` | Parity Property |
|---|---|---|---|
| **`AnchoredCadence`** *(default)* | $\text{anchor} + \lfloor (t_{\text{exec}} - \text{anchor}) / c \rfloor \cdot c$ if $t_{\text{exec}} \ge \text{anchor}$, else $t_{\text{exec}}$ | $\min(s_{\text{act}} - 1 - \text{effective\_purge},\ \text{train\_end}_{\max})$ | Bit-exact training window parity with `build_walkforward_schedule` whenever $\text{inf\_start} = \text{fit\_end} + 1$ |
| **`FixedFitWindow`** | $\text{anchor}$ ($k = 0$, frozen) | $\min(\text{anchor} - 1 - \text{effective\_purge},\ \text{train\_end}_{\max})$ | Zero periodic refits; freezes model to initial fit window |
| **`LatestExpanding`** | $t_{\text{exec}}$ | $\text{train\_end}_{\max}$ | Refits on every live call up to the latest causally settled session |

```mermaid
flowchart LR
    A["Trading Dates Axis 0..T"] --> B["fit_start .. train_end"]
    B --> C["Purge Gap (effective_purge sessions)"]
    C --> D["Active Inference Window s_k .. e_k"]
    D -. "Live as_of_idx -> t_exec = as_of_idx + 1" .-> E["train_end <= as_of_idx - effective_purge"]
```

After resolving `train_end`, the scheduler rejects `train_end < fit_start` and computes `train_start` via the exact same `Expanding` vs. `Rolling` formula above. Both `resolve_walkforward_windows`, `build_walkforward_schedule`, and `resolve_live_refit_train_window` run in **$O(T)$ time** and emit at most $\lceil T / c \rceil$ windows ($O(1)$ per live-refit query once `(fit_start, fit_end)` are known).

---

## 2. Parallel Feature Matrix Packing & Purged Target Construction (`preprocess`)

### 2.1 Row-Major Feature Layout & Missing-Reason Precedence (`prepare_feature_matrix`)
Given $p$ aligned factors over $T$ dates and $N$ instruments (`cells = T * N`), `prepare_feature_matrix` constructs a contiguous row-major feature buffer `x` of length `cells * p` indexed as `x[cell * p + f]` (`cell = d * N + a`) paired with a per-cell eligibility vector `cell_missing: Vec<Option<MissingReason>>`.

1. **Deterministic missing-reason precedence** (computed once per `cell in 0..cells` before packing):
   - **Priority 1 — PIT dynamic mask**: If `mask_active == Some(m)` and `!m[cell]` $\implies$ `Some(MissingReason::NotInUniverse)`.
   - **Priority 2 — Tradability halt**: Else if any factor reports `Some(MissingReason::NotTradable)` $\implies$ `Some(MissingReason::NotTradable)`.
   - **Priority 3 — Universe membership**: Else if any factor reports `Some(MissingReason::NotInUniverse)` $\implies$ `Some(MissingReason::NotInUniverse)`.
   - **Priority 4 — All-missing observation**: Else if no factor has a finite value (`!any(v.is_finite())`) $\implies$ `Some(MissingReason::Missing)`.
   - **Eligible**: Otherwise `None`.

2. **Per-date Rayon parallelism honoring caller thread budgets**:
   - Slices `x` into disjoint per-date mutable blocks via `x.par_chunks_mut(N * p).enumerate()`. Because each date row $d \in 0..T$ owns a disjoint slice `x_day` and reads immutable factor planes + `cell_missing`, packing requires zero synchronization and automatically inherits any caller-owned `rayon::ThreadPool::install(...)` budget without spawning nested thread pools inside L2.
   - Each worker thread allocates a single $O(N)$ scratch slice `col_buf = vec![f64::NAN; N]` reused across all $p$ features on date $d$.

3. **Exact per-feature cross-sectional transform & imputation order**:
   For each feature $f \in 0..p$ on date $d$:
   - **Sanitize**: Copy finite values where `cell_missing[cell].is_none() && f_miss[cell].is_none()`; write `f64::NAN` everywhere else so inactive/masked assets never enter cross-sectional statistics.
   - **Transform**: Call `transform_cs_row_in_place(&mut col_buf, transform)`, which delegates directly to L2 `alfars_expr::kernels::cs::standardize_row_in_place` (Section 2.3 of [cs-fwl-and-qr-solvers.md](../alfars-expr/cs-fwl-and-qr-solvers.md)):

     | `FeatureTransformKind` | Delegated `CsStandardizeMode` | Range / Semantics |
     |---|---|---|
     | `None` | *(early return no-op)* | Raw finite values preserved |
     | `CsRank` | `Rank { lo: -0.5, hi: 0.5, singleton_zero: true }` | Centered average percentile rank in $[-0.5, +0.5]$ (median $= 0.0$) |
     | `CsZScore` | `ZScore { relative_floor: Some(1e-12), singleton_zero: true }` | Sample `ddof = 1` Z-score; constant / singleton row $\to 0.0$ |
     | `CsRankGauss` | `RankGauss { singleton_zero: true }` | Van der Waerden / Blom $\Phi^{-1}((\bar{r}_0 + 0.5) / m)$ via `alfars_finmath::norm_inv_scalar` |

   - **Impute (`Option<ImputePolicy>`)**: Applied strictly to *active* (`cell_missing[cell].is_none()`) non-finite entries — masked/inactive cells **always** remain `f64::NAN`:
     - `Some(ImputePolicy::Zero)`: fill active non-finite cells with `0.0`.
     - `Some(ImputePolicy::Median)`: collect finite transformed values from `col_buf`, sort with `f64::total_cmp`, and fill with `alfars_expr::kernels::cs::sorted_quantile(&finite, 0.5)` (`0.0` if empty) — eliminating the legacy hand-rolled median duplicate and guaranteeing bit-exact parity with `transform_and_impute_cs_row`.
     - `Some(ImputePolicy::Drop)`: leave active non-finite values as `NaN` during the parallel pass; after the pass, mark any eligible cell with `(0..p).any(|f| !x[cell * p + f].is_finite())` as `Some(MissingReason::Missing)`.
     - `None` *(used by LightGBM)*: leave individual feature `NaN`s intact so LightGBM's native missing-value split routing handles partial feature availability while preserving `cell_missing`.
   - **Transpose scatter**: Write `x_day[a * p + f] = col_buf[a]` so every downstream training/scoring row `x[cell * p .. (cell + 1) * p]` is contiguous in memory.

- **Complexity**: $O(T \cdot p \cdot N \log N)$ when `CsRank`, `CsRankGauss`, or `ImputePolicy::Median` is enabled; $O(T \cdot p \cdot N)$ for `None` / `CsZScore` with `Zero` / `Drop` imputation; $O(T \cdot N \cdot p)$ output memory plus $O(N)$ working memory per worker thread.

### 2.2 Purged Forward-Return Target Construction (`compute_fwd_ret_plane`)
`alfars-expr` enforces a strict causal firewall on feature evaluation (`reject_label_only_ops`), while `parse_checked_label_expression` extracts non-causal `LabelFwdNode { placeholder, kind, inner, horizon }` terms and derives `required_purge_sessions = max(node.settlement_offset())` (see [dag-cse-and-warmup.md](../alfars-expr/dag-cse-and-warmup.md)).

`alfars-strat::preprocess::compute_fwd_ret_plane` materializes each extracted forward-return placeholder over an unlagged `price_plane: &[f64]` of shape $(T, N)$ (`ret_plane` initialized to `f64::NAN`), requiring strictly positive finite prices ($p_0 > 0$, $p_1 > 0$):

| `LabelFwdOpKind` | Formula | Valid Date Indices $t$ | Trailing / Leading `NaN`s | `settlement_offset` |
|---|---|---|---|---|
| **`Forward`** (`fwd_ret(price, h)`) | $\dfrac{\text{price}[t + h, a]}{\text{price}[t, a]} - 1$ | $t \in [0,\ T - h)$ (when $T > h$) | Last $h$ dates $[T - h, T)$ | $h$ |
| **`CloseToClose`** (`fwd_ret_c2c(price, h)`) | $\dfrac{\text{price}[t, a]}{\text{price}[t - h, a]} - 1$ | $t \in [h,\ T)$ (when $T > h$) | First $h$ dates $[0, h)$ | $0$ |

Any non-`fwd_ret` covariates referenced in a declarative label expression (e.g., industry or market-cap controls in `cs_neutralize(fwd_ret(vwap, 5), log(circ_mv))`) are strictly lagged by 1 session (`t - 1`) before outer cross-sectional evaluation inside the active `Participation` mask, and any explicit user `purge_gap < required_purge_sessions` is rejected fail-closed as lookahead.

---

## 3. $O(p^2)$-Query Prefix Gram Differencing & Purged Date-Level TSCV (`linear`)

### 3.1 Exact Sufficient Statistics (`GramStats`) & Prefix Table (`PrefixGrams`)
Naive walk-forward linear fitting with $W$ windows, $F_{\text{cv}}$ CV folds, and $A$ regularization candidates re-scans up to $O(W \cdot F_{\text{cv}} \cdot A \cdot T \cdot N \cdot p)$ raw cells. Because OLS, Ridge, Lasso, ElasticNet, and validation MSE depend solely on first- and second-order sufficient statistics over a date range $S$, `alfars-strat::linear` decouples observation scanning from solving via prefix-summed `GramStats`:

```text
GramStats {
    p:   usize,     // feature count
    n:   usize,     // valid observation count |S|
    sx:  Vec<f64>,  // [p]     sum_i x_i
    sy:  f64,       //         sum_i y_i
    syy: f64,       //         sum_i y_i^2
    xtx: Vec<f64>,  // [p * p] sum_i x_i x_i^T  (row-major symmetric)
    xty: Vec<f64>,  // [p]     sum_i x_i y_i
}
```

1. **Per-date parallel accumulation ($O(T \cdot N \cdot p^2)$ once)**:
   - Each date $d \in 0..T$ independently accumulates `GramStats::zeros(p)` across assets $a \in 0..N$ whose `cell_missing[cell].is_none()`, finite label `y`, and all-finite packed row `x_all[cell * p .. (cell + 1) * p]` qualify.
   - `add_row(x, y)` updates only the upper triangle `j in i..p` of `xtx` ($p(p + 1)/2$ fused accumulations per row).
2. **Prefix-sum construction (`PrefixGrams::build`, $O(T \cdot p^2)$ time & space)**:
   - Stores `prefix: Vec<GramStats>` of length $T + 1$ with `prefix[0] = GramStats::zeros(p)`.
   - For each day $d = 0 \dots T - 1$, calls `day.symmetrize()` (`xtx[j * p + i] = xtx[i * p + j]`), adds into running accumulator `acc`, and stores `prefix[d + 1] = acc.clone()`.
3. **$O(p^2)$ inclusive range query (`PrefixGrams::range(start, end_incl)`)**:
   - Returns `GramStats::diff(&prefix[end_incl + 1], &prefix[start])` via elementwise subtraction ($n_{\text{end}} \ominus n_{\text{start}}$, $s_x$, $s_y$, $s_{yy}$, $X^T X$, $X^T y$) in **$O(p^2)$** time — completely independent of $N$ and window span!
4. **$O(p^2)$ validation MSE (`GramStats::mse(w, intercept)`)**:
   - Evaluates out-of-fold MSE directly from the validation fold's `GramStats` without touching raw samples:
     $$\text{SSE}(w, b) = s_{yy} + n b^2 - 2 b s_y + w^T (X^T X) w + 2 b (w^T s_x) - 2 (w^T X^T y)$$
     $$\text{MSE}(w, b) = \begin{cases} +\infty & n = 0 \\ \max(\text{SSE}(w, b) / n,\ 0.0) & n > 0 \end{cases}$$
   - Skips zero weights (`w[i] == 0.0`) in the outer loop, reducing sparse Lasso MSE evaluation to $O(p \cdot \text{nnz})$.

### 3.2 Centered Moments & Numerical Conditioning Caveats
When `fit_intercept == true`, `centered_unnormalized()` eliminates the intercept analytically in $O(p^2)$:

$$\mu_x = \frac{s_x}{n}, \qquad \mu_y = \frac{s_y}{n}, \qquad c_i = (X^T y)_i - s_{x, i} \mu_y, \qquad G_{ij} = (X^T X)_{ij} - s_{x, i} \mu_{x, j}$$

with diagonal clamping $G_{ii} \leftarrow \max(G_{ii}, 0.0)$ so tiny negative floating-point rounding residuals never break Cholesky positivity or coordinate-descent denominators.

**Catastrophic cancellation bounds**:
- Two subtractions can lose precision when raw features are poorly scaled:
  1. **Prefix differencing**: subtracting `prefix[end + 1] - prefix[start]` loses roughly $\log_{10}\!\big(\|X_{0..e}\|_F^2 / \|X_{s..e}\|_F^2\big)$ decimal digits if early-history feature variances are orders of magnitude larger than the queried rolling window.
  2. **One-pass centering**: $X^T X - n \mu_x \mu_x^T$ loses roughly $2 \log_{10}(|\mu_x| / \sigma_x)$ digits when a raw feature carries a large constant offset relative to its dispersion (and `mse()` similarly loses digits if $\text{SSE} \ll s_{yy}$).
- **Mitigation in practice**: Standard alpha pipelines apply cross-sectional `CsRank` ($[-0.5, 0.5]$), `CsZScore` (mean $0$, std $1$), or `CsRankGauss` (mean $0$, std $\approx 1$) before packing, keeping $|\mu_x| \approx 0$ and per-date Frobenius norms uniform across time so prefix differencing and centering remain accurate to near full `f64` precision. Clamping $G_{ii} \ge 0$ and $\text{MSE} \ge 0$ guards degenerate zero-variance edge cases. Callers using `FeatureTransformKind::None` with uncentered large-offset features (e.g., raw prices $\sim 10^4$) should prefer cross-sectional standardization.

### 3.3 Purged Date-Level TimeSeriesSplit CV (`purged_date_tscv_splits`, `pub(crate)`)
Inside each training window $[\text{train\_start}, \text{train\_end\_incl}]$ of length $m = \text{train\_end\_incl} - \text{train\_start} + 1$, `purged_date_tscv_splits` constructs up to `cv_folds` ($\ge 2$) expanding date-grouped folds with validation block width $\text{test\_size} = \lfloor m / (\text{cv\_folds} + 1) \rfloor$ (returning empty if $m = 0$, $\text{cv\_folds} < 2$, or $\text{test\_size} = 0$):

For $k = 0, \dots, \text{cv\_folds} - 1$:
$$\text{va\_start}_k = \text{train\_start} + \big(m - (\text{cv\_folds} - k) \cdot \text{test\_size}\big), \qquad \text{va\_end}_k = \text{va\_start}_k + \text{test\_size} - 1$$
$$\text{tr\_end}_k = \text{va\_start}_k - (1 + \text{purge\_gap})$$

A fold `(train_start, tr_end_k, va_start_k, va_end_k)` is emitted **if and only if** `va_start_k >= 1 + purge_gap`, `tr_end_k >= train_start`, and `tr_end_k + purge_gap < va_start_k`.

- **Zero cross-sectional leakage**: Splits strictly on date boundaries so all instruments on a date stay together in either train or validation.
- **Zero label-horizon overlap**: Enforces the exact same purge gap inside inner CV folds as in the outer walk-forward schedule.
- **Empty-fold fallback**: Folds are filtered to `(tr.n > 0 && va.n > 0)`; if no valid fold survives (e.g., short training window with large `purge_gap`), CV deterministically selects the midpoint grid value `grid[grid.len() / 2]`.

---

## 4. Regularized Linear Solvers, Bounded-Simplex Projection & Live Parity (`linear`)

### 4.1 Model Dispatch & Label-Free Fast Path (`fit_linear_window`)
Before touching Gram solvers, `fit_linear_window` validates `cfg.validate()?` and `cfg.validate_for_features(p)?`. If `cfg.model == LinearModelKind::EqualWeight` (`is_label_free()`) or `cfg.fixed_weights.is_some()`, it bypasses Gram fitting completely (permitting zero-label `PrefixGrams`), initializes `weights = fixed_weights` or `[1/p; p]`, applies `apply_weight_postprocessing`, forces `intercept = 0.0`, and reports `alpha = 0.0`.

Otherwise, `full = prefix.range(train_start, train_end_incl)` must satisfy `full.n > 0`, and dispatch follows:

| `LinearModelKind` | Default $\alpha$ / Grid | Grid Order | Solver Backend |
|---|---|---|---|
| `Ols` | $\alpha = 0$ | — | `solve_ridge_gram(..., 0.0)` (SVD or positive CD) |
| `Ridge` | $\alpha = 1.0$ | — | `solve_ridge_gram(..., alpha)` |
| `RidgeCv` | 20 log-spaced on $[10^{-2},\ 10^{4}]$ | Ascending (`total_cmp`) | `solve_ridge_gram` per fold & $\alpha$, refit on `full` |
| `Lasso` | $\alpha = 0.01$, $\text{l1\_ratio} = 1.0$ | — | `solve_cd_gram(..., alpha, 0.0)` |
| `ElasticNet` | $\alpha = 0.01$, `cfg.l1_ratio` (default `0.5`) | — | `solve_cd_gram(..., alpha * l1_ratio, alpha * (1 - l1_ratio))` |
| `LassoCv` / `ElasticNetCv` | 20 log-spaced from $\alpha_{\max}$ down to $10^{-3} \alpha_{\max}$ | **Descending** (warm-started) | `solve_cd_gram` along warm-started path per fold, refit on `full` from `w = 0` |

where $\alpha_{\max} = \max\!\big(\frac{1}{n} \max_j |c_j| / \max(\text{l1\_ratio},\ 10^{-6}),\ 10^{-6}\big)$ is the smallest $\alpha$ at which all Lasso/ElasticNet coefficients vanish at optimality.

### 4.2 Closed-Form Ridge / OLS Solver (`solve_ridge_gram`, `pub(crate)`)
Minimizes the unnormalized-$\alpha$ objective matching `sklearn.linear_model.Ridge`:

$$\min_{w \in \mathbb{R}^p,\ b \in \mathbb{R}} \|y - X w - b \mathbf{1}\|_2^2 + \alpha \|w\|_2^2$$

1. **Non-negativity branch (`positive == true`)**: Delegates directly to `solve_cd_gram(gram, 0.0, alpha / n, fit_intercept, true, &mut vec![0.0; p], 1e-8, 5000)`. Dividing $\alpha$ by $n$ matches the $1/(2n)$-normalized CD objective identically:
   $$\frac{1}{2n}\|y - Xw - b\mathbf{1}\|_2^2 + \frac{1}{2}\left(\frac{\alpha}{n}\right)\|w\|_2^2 = \frac{1}{2n}\big(\|y - Xw - b\mathbf{1}\|_2^2 + \alpha \|w\|_2^2\big)$$
2. **Unconstrained branch (`positive == false`)**:
   - Forms $(G, c, \mu_x, \mu_y)$ via `centered_unnormalized()` if `fit_intercept`, else raw $(X^T X, X^T y, \mathbf{0}, 0)$.
   - Adds Tikhonov ridge shift $G_{ii} \leftarrow G_{ii} + \alpha$ for all $i \in 0..p$.
   - **Conditioning & factorization fallback**:
     - When $\alpha > 0$: attempts `nalgebra::DMatrix::cholesky()` ($O(p^3 / 3)$). If $G + \alpha I$ is numerically non-SPD, falls back cleanly to `a.svd(true, true).solve(&b, 1e-12)` ($O(p^3)$ truncated SVD pseudoinverse with relative singular-value threshold `1e-12`).
     - When $\alpha = 0$ (`Ols`): solves directly via `a.svd(true, true).solve(&b, 1e-12)` so collinear feature sets never fail or explode.
   - Maps any non-finite entry to `0.0` and recovers intercept $b = \mu_y - \mu_x^T w$ when `fit_intercept` (else `0.0`).

### 4.3 Active-Set Gram Coordinate Descent (`solve_cd_gram`, `pub(crate)`)
Minimizes the $1/(2n)$-normalized objective matching `sklearn.linear_model.Lasso` and `ElasticNet`:

$$\min_{w \in \mathbb{R}^p,\ b \in \mathbb{R}} \frac{1}{2n}\|y - X w - b \mathbf{1}\|_2^2 + \lambda_1 \|w\|_1 + \frac{1}{2} \lambda_2 \|w\|_2^2$$

with $\lambda_1 = \alpha \cdot \text{l1\_ratio}$ and $\lambda_2 = \alpha \cdot (1 - \text{l1\_ratio})$.

1. **Normalized Gram & residual-correlation invariant**:
   - Forms $G = \frac{1}{n} X_c^T X_c$ and $c = \frac{1}{n} X_c^T y_c$ (or uncentered when `!fit_intercept`).
   - Initializes residual correlation vector $r = c - G w \in \mathbb{R}^p$ using only nonzero entries of the warm-start `w` ($O(p \cdot \text{nnz}_0)$).
2. **Cyclic coordinate update**:
   - For coordinate $j$, compute $\text{denom}_j = G_{jj} + \lambda_2$.
   - **Degenerate guard**: If $\text{denom}_j \le 10^{-18}$, clamp $w_j \leftarrow 0$ (restoring $r \leftarrow r + w_j^{\text{old}} G_{:, j}$ if $w_j^{\text{old}} \ne 0$) and continue.
   - Otherwise form partial correlation $z_j = r_j + G_{jj} w_j^{\text{old}}$ and apply soft-thresholding:
     $$S(z_j, \lambda_1; \text{positive}) = \begin{cases} \max(z_j - \lambda_1,\ 0) & \text{if } \text{positive} \\ \operatorname{sgn}(z_j) \cdot \max(|z_j| - \lambda_1,\ 0) & \text{otherwise} \end{cases}, \qquad w_j^{\text{new}} = \frac{S(z_j, \lambda_1; \text{positive})}{\text{denom}_j}$$
   - When $\Delta_j = w_j^{\text{new}} - w_j^{\text{old}} \ne 0$, update $w_j \leftarrow w_j^{\text{new}}$ and maintain $r \leftarrow r - \Delta_j G_{:, j}$ in $O(p)$ time.
3. **Active-set acceleration & exact KKT check**:
   - Convergence threshold per sweep: $\max_j |\Delta_j| \le \text{tol} \cdot \max(\max_j |w_j^{\text{new}}|,\ 1.0)$ (defaults: `tol = 1e-7`, `max_iter = 2000`).
   - After the first non-converged full sweep, marks `active[j] = (w[j] != 0.0)` and restricts subsequent sweeps to `active` coordinates (`active_only = true`, reducing sweep cost from $O(p^2)$ to $O(p \cdot \text{nnz})$).
   - Once an active-only sweep converges, verifies KKT stationarity across **all** inactive coordinates $j$ with $\text{denom}_j > 10^{-18}$:
     $$\left|\frac{S(r_j, \lambda_1; \text{positive})}{\text{denom}_j}\right| \le \text{tol} \cdot \max(\|w\|_\infty,\ 1.0)$$
     If any inactive coordinate violates KKT, it is re-activated and full sweeps resume; otherwise the solver exits at global optimality and recovers $b = \mu_y - \mu_x^T w$ (when `fit_intercept`).

### 4.4 Euclidean Bounded-Simplex Water-Filling Projection (`project_bounded_simplex`, `pub(crate)`) & Post-Processing
When `l1_normalize == true` is combined with per-feature bounds (`min_feature_weight` / `max_feature_weight`), post-processing solves the exact Euclidean projection onto the box-constrained simplex:

$$v^* = \arg\min_{v \in \mathbb{R}^p} \frac{1}{2}\|v - w\|_2^2 \quad \text{s.t.} \quad \text{lo} \le v_j \le \text{hi},\ \sum_{j=1}^p v_j = 1$$

By KKT stationarity, there exists a unique Lagrange multiplier $\tau^* \in \mathbb{R}$ such that:

$$v_j(\tau) = \operatorname{clip}(w_j - \tau,\ \text{lo}_{\text{eff}},\ \text{hi}_{\text{eff}}), \qquad S(\tau) = \sum_{j=1}^p v_j(\tau) = 1$$

where $\text{hi}_{\text{eff}} = \max\!\big(\min(\text{hi},\ 1 - (p - 1)\text{lo}),\ \text{lo}\big)$.

- **Feasibility validation (`LinearWfConfig::validate` & `validate_for_features`)**:
  - Enforces $\text{min\_w} \le \text{max\_w} + 10^{-12}$ (and $\max(\text{min\_w}, 0) \le \text{max\_w} + 10^{-12}$ when `positive`).
  - Under `l1_normalize == true`, additionally enforces $\text{min\_w} \ge 0$, $\text{max\_w} > 0$, $\text{eff\_min\_w} \le 1 + 10^{-12}$, $p \cdot \text{eff\_min\_w} \le 1 + 10^{-12}$, and $p \cdot \text{max\_w} \ge 1 - 10^{-12}$.
- **Implementation algorithm ($O(p)$ time, zero sorting)**:
  1. Boundary saturation fast paths: if $p \cdot \text{lo}_{\text{eff}} \ge 1 - 10^{-12}$ return `vec![lo_eff; p]`; if $p \cdot \text{hi}_{\text{eff}} \le 1 + 10^{-12}$ return `vec![hi_eff; p]`.
  2. Scan $w_{\min} = \min_j w_j$ and $w_{\max} = \max_j w_j$ in $O(p)$, bracketing the continuous monotonically non-increasing function $S(\tau)$ on:
     $$\tau_{\text{lo}} = w_{\min} - \text{hi}_{\text{eff}} - 1, \qquad \tau_{\text{hi}} = w_{\max} - \text{lo}_{\text{eff}} + 1$$
     so $S(\tau_{\text{lo}}) = p \cdot \text{hi}_{\text{eff}} > 1$ and $S(\tau_{\text{hi}}) = p \cdot \text{lo}_{\text{eff}} < 1$.
  3. Run up to **60 bisection iterations** (halving bracket width by $2^{-60} < 10^{-18}$), terminating early when $|S(\tau) - 1| \le 10^{-13}$. Each iteration costs $O(p)$, yielding **$O(p)$ total time** and **$O(p)$ auxiliary space** with zero breakpoint sorting (compared to $O(p \log p)$ exact breakpoint-sort water-filling) while satisfying KKT stationarity to $\le 10^{-12}$.
- **Four `apply_weight_postprocessing` branches**:
  1. `l1_normalize && has_bounds` with `positive || min_feature_weight >= 0`: divide $(w, b)$ by $\|w\|_1$ when $\|w\|_1 > 10^{-12}$ (else uniform $1/p$), then project onto $[\text{lo}, \text{hi}]$.
  2. `l1_normalize && has_bounds` with signed weights (`!positive && min_w is None`): record signs $s_j = \text{if } w_j < 0 \{-1\} \text{ else } \{+1\}$, normalize $|w_j| / \|w\|_1$ (scaling $b \leftarrow b / \|w\|_1$), project magnitudes onto $[0, \text{hi}]$, and restore $w_j \leftarrow s_j \cdot v_j^*$.
  3. `l1_normalize && !has_bounds`: divide $w$ and $b$ by $\|w\|_1$ when $\|w\|_1 > 10^{-12}$.
  4. `!l1_normalize && has_bounds`: elementwise clamp $w_j \in [\text{lo}, \text{hi}]$ (with $\text{lo} = \max(\text{min\_w}, 0)$ when `positive`).

### 4.5 Single-Row Live Parity (`score_linear_live_row`, `post_zscore_plane`) & Oracle Tolerances
- **`score_linear_live_row`**: Transforms each unlagged close-of-day feature vector via `transform_and_impute_cs_row(f, mask, transform, impute)` (identical masking $\to$ `standardize_row_in_place` $\to$ `sorted_quantile`/zero imputation sequence as `prepare_feature_matrix`), evaluates $\hat{s}_i = b + \sum_{f=0}^{p-1} \tilde{x}_{i, f} w_f$ for active assets (leaving `f64::NAN` if any transformed feature or accumulator is non-finite), and optionally applies `transform_cs_row_in_place(&mut out, CsZScore)`.
- **`post_zscore_plane`**: Applies `transform_cs_row_in_place(row, CsZScore)` to each contiguous date slice of length $N$ in the batch OOS score plane, guaranteeing $< 10^{-12}$ (bit-exact under identical coefficients) parity between batch walk-forward and `predict_live` single-row inference.
- **Independent pure-Python reference oracle (`py-alfars/tests/oracles/walk_forward_oracle.py`, ADR-011 Stage 3)**: Cross-checks purged expanding/rolling schedules, closed-form OLS/Ridge/RidgeCV (`abs_tol = 1e-11`), Lasso/ElasticNet CD (`abs_tol = 1e-6`, matching `tol = 1e-7` CD stopping), bounded-simplex KKT conditions (`abs_tol = 1e-12`), and exact NaN/missing-mask identity with zero `alfars` imports (see [verification-and-oracles.md](../../../architecture/verification-and-oracles.md)).

---

## 5. Complexity Summary

Let $T$ be trading dates, $N$ instruments, $p$ features, $W = \lceil T_{\text{inf}} / c \rceil$ walk-forward windows, $F_{\text{cv}}$ CV folds, $A$ regularization grid size, and $I_{\text{cd}} \le \text{max\_iter}$ coordinate-descent sweeps.

| Component | Time Complexity | Auxiliary Space |
|---|---|---|
| `resolve_walkforward_windows` / `build_walkforward_schedule` / `resolve_live_refit_train_window` | $O(T)$ | $O(W)$ |
| `prepare_feature_matrix` (`CsRank` / `CsRankGauss` / `Median`) | $O(T \cdot p \cdot N \log N)$ (parallel over $T$) | $O(T \cdot N \cdot p)$ output $+ O(N)$ / thread |
| `prepare_feature_matrix` (`None` / `CsZScore`, `Zero` / `Drop`) | $O(T \cdot p \cdot N)$ (parallel over $T$) | $O(T \cdot N \cdot p)$ output $+ O(N)$ / thread |
| `compute_fwd_ret_plane` (`Forward` / `CloseToClose`) | $O(T \cdot N)$ | $O(T \cdot N)$ |
| Per-date `GramStats` + `PrefixGrams::build` | $O(T \cdot N \cdot p^2)$ | $O(T \cdot p^2)$ |
| `PrefixGrams::range` / `GramStats::mse` | $O(p^2)$ (sparse MSE: $O(p \cdot \text{nnz})$) | $O(p^2)$ / $O(1)$ |
| `solve_ridge_gram` (Cholesky / SVD fallback) | $O(p^3)$ per solve | $O(p^2)$ |
| `solve_cd_gram` (active-set warm-started CD) | $O(I_{\text{cd}} \cdot p \cdot \text{nnz})$ per solve | $O(p^2)$ |
| `project_bounded_simplex` (60-iter bisection) | $O(p)$ ($\le 60$ linear scans) | $O(p)$ |
| `fit_linear_window` (`RidgeCv` / `LassoCv` / `ElasticNetCv`) | $O(F_{\text{cv}} \cdot A \cdot p^3)$ / $O(F_{\text{cv}} \cdot A \cdot I_{\text{cd}} \cdot p \cdot \text{nnz})$ | $O(F_{\text{cv}} \cdot p^2)$ |
| `score_linear_live_row` | $O(p \cdot N \log N)$ (or $O(p \cdot N)$) | $O(p \cdot N)$ |
