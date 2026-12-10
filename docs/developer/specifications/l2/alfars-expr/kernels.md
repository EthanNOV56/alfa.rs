# `alfars-expr::kernels` Specification

> Layer: **L2 Pure-Compute Expression Plane (`alfars-expr` Kernels)** · Architecture: [alfars-expr.md](../../../architecture/modules/l2/alfars-expr.md) · Governing ADR: [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md)

This specification defines the strict visibility split, public caller-backed API (`kernels::cs`), and crate-internal (`pub(crate)`) operator kernel families (`ts`, `cs`, `group`, `ewm`, `microstructure`, `peer_graph`, `tail_econ`, `calendar`, `pricing`) inside `alfars-expr`.

## Compliance Baseline

- **DAG & Isolation Invariants**: `kernels` depends strictly on `{error, numerics, ast}`, L0a `alfars-core` (`TradingDate`, `stable_category_hash_i64`), and L0 `alfars-finmath` (`norm_inv_scalar`, `norm_cdf`, scalar pricing solvers). **`kernels ⊥ {operator, checked, parser}`** and **zero `alfars-data` imports**.
- **Strict Public vs. Internal Split**:
  - **Public (`pub`)**: Restricted exclusively to caller-backed stateless cross-sectional row kernels and exact `u128` quantile binning in `kernels::cs` (Section 1).
  - **Crate-Internal (`pub(crate)`)**: All operator kernel implementations across `kernels::{ts, group, ewm, microstructure, peer_graph, tail_econ, calendar, pricing}` and internal DSL CS/elementwise helpers default to `pub(crate)`, eliminating `106/107` baseline zero-caller `pub` exports from `kernels.rs`.
- **Single-Truth Engines (Replace-Don't-Append)**:
  - Collapses all **23 duplicated row-major vs. column-slice pairs** across baseline `kernels.rs` and `fast_rolling.rs`.
  - Deletes dead stub `cs.rs` (`CsCtx`/`CsPipeline`), duplicate `kernels::norm_ppf` (and `alfars-lab/src/factor_postprocess.rs:500` `norm_ppf`) in favor of L0 `alfars_finmath::norm_inv_scalar`, and approximate `f64` `cs_qbucket_panel` (`kernels.rs:5406`) in favor of exact `u128` `cs_qcut + 1`.
- **Values Only ([ADR-006](../../../decisions/ADR-006-orthogonal-primitives-and-vertical-workflows.md))**: `kernels` produces numeric values and quantile bin indices — never target portfolio weights.

---

## 1. Public Caller-Backed API (`kernels::cs`)

Every `pub` symbol in `kernels::cs` is backed by concrete production callers targeted in ADR-010 Stages 1–2.

### 1.1 Stateless Cross-Sectional Row Post-Processing Kernels

Absorbs the pure numerical row transforms from `alfars-lab/src/factor_postprocess.rs:485-1037` and unifies the **4 parallel CS row transform stacks** across `alfars-strat/src/model/linear_wf.rs:1089-1247`, `alfars-strat/src/synthesis.rs:119-202`, and `alfars-lab/src/strat_factor_benchmarks.rs:27-60`.

```rust
/// Normal-consistency scale factor for Median Absolute Deviation: 1 / Phi^{-1}(0.75).
pub const MAD_NORMAL_SCALE: f64 = 1.4826;

/// Linear-interpolated empirical quantile on a non-empty sorted finite slice.
/// Clamps `q` to `[0.0, 1.0]`; returns `f64::NAN` on an empty slice.
pub fn sorted_quantile(sorted: &[f64], q: f64) -> f64;

/// Cross-sectional winsorization mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CsWinsorizeMode {
    /// Clamp to `[median - k * 1.4826 * MAD, median + k * 1.4826 * MAD]` (no-op if MAD == 0).
    Mad(f64),
    /// Clamp to `[mean - k * std(ddof=1), mean + k * std(ddof=1)]` (no-op if `m <= 1` or `std <= 1e-12 * max(|x|)`).
    Sigma(f64),
    /// Clamp to empirical quantiles `[q_lo, q_hi]` via `sorted_quantile`.
    Quantile(f64, f64),
}

/// Winsorize a slice of finite active values in place (caller filters inactive/missing cells).
pub fn winsorize_row_in_place(vals: &mut [f64], mode: CsWinsorizeMode);

/// Cross-sectional standardization mode covering all workspace row-transform callers
/// with bit-exact parity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CsStandardizeMode {
    /// Sample Z-score `(x - mean) / std(ddof=1)`.
    /// - `relative_floor = Some(tol)` uses `eps = tol * scale` (where `scale = max(|x|)` or pre-residual `y_scale`).
    /// - `relative_floor = None` uses absolute floor `std < 1e-15`.
    /// - `singleton_zero = true`: `m == 1` or degenerate `std <= eps` maps finite cells to `0.0`.
    /// - `singleton_zero = false`: `m < 2` maps finite cells to `f64::NAN`, while `m >= 2 && std <= eps` maps finite cells to `0.0`.
    ZScore {
        relative_floor: Option<f64>,
        singleton_zero: bool,
    },
    /// Average-tie rank mapped linearly onto `[lo, hi]`:
    /// `lo + (hi - lo) * (avg_rank_0based / (m - 1))`.
    /// - `[-1.0, +1.0]` (`factor_postprocess`), `[-0.5, +0.5]` (`linear_wf`), `[0.0, 1.0]` (`synthesis`).
    /// - When `m == 1`: emits `0.0` if `singleton_zero`, else `f64::NAN`.
    Rank {
        lo: f64,
        hi: f64,
        singleton_zero: bool,
    },
    /// Van der Waerden / Blom Rank-Gauss: `alfars_finmath::norm_inv_scalar(p.clamp(1e-15, 1.0 - 1e-15))`
    /// where `p = (avg_rank_0based + 0.5) / m`. When `m == 1`: emits `0.0` if `singleton_zero`, else `f64::NAN`.
    RankGauss {
        singleton_zero: bool,
    },
}

/// Apply cross-sectional standardization in place to a full row slice (non-finite cells
/// remain `NaN` and never participate in moments or ranks).
/// `scale_override`: optional pre-projection `y_scale` used by `factor_postprocess` for
/// post-FWL `ZScore` floor `1e-12 * y_scale`.
pub fn standardize_row_in_place(
    row: &mut [f64],
    mode: CsStandardizeMode,
    scale_override: Option<f64>,
);

/// Precomputed per-date Frisch-Waugh-Lovell (FWL) weighted group + continuous-covariate
/// orthonormal projection basis. Depends strictly on `(active_idx, groups, weights, covariates)`
/// — never on factor values — so multiple factors sharing an identical active mask reuse the
/// exact $O(N \cdot k^2)$ two-pass weighted Modified Gram-Schmidt basis with zero cross-factor
/// contamination.
pub struct FwlRowBasis { /* opaque precomputed group sums & 2-pass MGS basis */ }

impl FwlRowBasis {
    /// Build a reusable FWL basis over `active_idx`:
    /// - `group_ids`: optional per-asset bucket ID (`Some(g)` with `g < n_buckets`, `None` drops asset);
    ///   when `drop_singleton_groups == true`, groups with `< 2` members are dropped into `dropped_assets`.
    /// - `weights`: optional per-asset positive weights (non-finite or `<= 0.0` drops asset; `None` = OLS `1.0`).
    /// - `covariates`: continuous regressor columns aligned to full asset axis (any non-finite drops asset).
    pub fn build(
        active_idx: &[usize],
        group_ids: Option<&[Option<usize>]>,
        n_buckets: usize,
        drop_singleton_groups: bool,
        weights: Option<&[f64]>,
        covariates: &[&[f64]],
    ) -> Self;

    /// Asset indices dropped due to missing group, singleton group, invalid weight, or non-finite covariate.
    pub fn dropped_assets(&self) -> &[usize];

    /// Surviving asset indices in regression order.
    pub fn reg_assets(&self) -> &[usize];

    /// True iff surviving rows `m <= active_buckets + covariates.len()` (zero degrees of freedom).
    pub fn zero_dof(&self) -> bool;

    /// Project active factor values `vals` (aligned 1:1 with `active_idx` passed to `build`)
    /// onto the orthogonal complement of group indicators and continuous covariates.
    /// Returns `(residuals, pre_projection_y_scale)`. When `zero_dof() == true`, returns
    /// `(vec![0.0; reg_assets.len()], y_scale)`.
    pub fn project(&self, vals: &[f64]) -> (Vec<f64>, f64);
}
```

#### Caller Verification Matrix (Zero Speculative Exports)

| `kernels::cs` Symbol | Concrete Production Callers Replaced / Served |
|---|---|
| `MAD_NORMAL_SCALE`, `sorted_quantile` | `alfars-lab/src/factor_postprocess.rs:40,485-495,866,869,898,899`, `alfars-strat/src/model/linear_wf.rs:1216-1225` |
| `CsWinsorizeMode`, `winsorize_row_in_place` | `alfars-lab/src/factor_postprocess.rs:861-905,1090` |
| `FwlRowBasis::{build, dropped_assets, reg_assets, zero_dof, project}` | `alfars-lab/src/factor_postprocess.rs:604-859,907-951,1096-1125` (L3 retains Shenwan `SW2014`/`SW2021` industry loading, `circ_mv`/`total_mv` lag-1 lookup, and `.afac` caching) |
| `CsStandardizeMode`, `standardize_row_in_place` | 1. `alfars-lab/src/factor_postprocess.rs:953-1025` (`ZScore { relative_floor: Some(1e-12), singleton_zero: true }`, `Rank { lo: -1.0, hi: 1.0, singleton_zero: true }`, `RankGauss { singleton_zero: true }`)<br>2. `alfars-strat/src/model/linear_wf.rs:1089-1247` (`ZScore { relative_floor: Some(1e-12), singleton_zero: true }`, `Rank { lo: -0.5, hi: 0.5, singleton_zero: true }`, `RankGauss { singleton_zero: true }`)<br>3. `alfars-strat/src/synthesis.rs:119-202` (`Rank { lo: 0.0, hi: 1.0, singleton_zero: false }`, `ZScore { relative_floor: None, singleton_zero: false }`)<br>4. `alfars-lab/src/strat_factor_benchmarks.rs:27-60` (`ZScore { relative_floor: None, singleton_zero: false }`) |

> **Normal Inverse CDF Single Owner**: Both duplicate `norm_ppf` copies (`crates/alfars-expr/src/kernels.rs:1875` and `crates/alfars-lab/src/factor_postprocess.rs:500`) are deleted. `RankGauss` and `elementwise_norm_inv` delegate exclusively to L0 `alfars_finmath::norm_inv_scalar`.

### 1.2 Exact `u128` 0-Based Quantile Binning (`cs_qcut`)

```rust
/// Exact cross-sectional 0-based quantile binning (`0..=bins - 1`).
/// Present finite values receive 1-based average tie ranks `r`; bin label is
/// `min(floor((r - 1) * bins / count), bins - 1)` computed in exact `u128`
/// rational arithmetic: `((pos + end - 1) * bins) / (2 * count)`.
/// `None` inputs map to `None`.
pub fn cs_qcut(x: &[Option<f64>], bins: usize) -> Result<Vec<Option<u64>>, FactorError>;
```

- **Concrete Production Callers**:
  - `alfars-lab/src/strat_lgbm_backtest.rs:216` (`qcut2weight`)
  - `alfars-expr/src/legacy/qcut.rs` (`factor_qcut_labels_from_panel` — zero-duplication delegation)
  - `alfars-expr/src/eval.rs:3116` (backing unified 1-based DSL `cs_qbucket(x, k) = cs_qcut + 1`) and `alfars-expr/src/microstructure.rs:19` (target `kernels/microstructure.rs`, `crowd_contrast_row` discretization)
  - Dev-test callers: `alfars-book/src/{controls.rs:1231, controls_projected_tests.rs:114}`
- **Truth Table**:

| Input Condition | Result |
|---|---|
| `bins < 2` | `Err(FactorError::ContractViolation)` |
| Any `Some(v)` where `!v.is_finite()` (`NaN`, `+Inf`, `-Inf`) | `Err(FactorError::Numerical)` |
| All entries `None` (or empty slice) | `Ok(vec![None; x.len()])` |
| Ties including `-0.0` and `+0.0` | Shared average tie rank over half-open group `[pos, end)` |
| `bins > 2^53` | Exact via `u128` checked multiplication (zero `f64` rounding loss); `u128` overflow returns `Err(ResourceLimit)` |

### 1.3 Cross-Reference: `lag_factor_panel_once`

`lag_factor_panel_once(&alfars_data::PanelWire) -> Result<alfars_data::PanelWire, FactorError>` consumes L1 `alfars_data::PanelWire`. To uphold `kernels`'s **zero-`alfars-data`** invariant, its single canonical home is **`eval`** (re-exported at crate root `pub use eval::lag_factor_panel_once;`). See [eval.md](eval.md#23-causal-single-session-panel-lag-lag_factor_panel_once) for its full behavioral contract and verified callers (`alfars-mine/src/panel.rs:309,397`, `alfars-lab/src/factor_onboarding_diagnostics.rs:1258`).

---

## 2. Crate-Internal (`pub(crate)`) Operator Kernel Families

All modules below are `pub(crate)` and invoked exclusively by `eval` (and sibling `kernels` modules where noted).

### 2.1 `kernels::ts` — Unified Rolling & Time-Series Kernels (23 Duplicate Pairs Collapsed)

Replaces the baseline split between `kernels.rs` (column-slice) and `fast_rolling.rs` (row-major `ArrayView2`), eliminating all **23 duplicated operator pairs** while preserving bit-exact accuracy and 106-bit Double-Double performance:

| Unified Kernel Family | Collapsed Baseline Duplicates (`kernels.rs` ↔ `fast_rolling.rs`) | Numerical Engine Backing |
|---|---|---|
| `ts_mean`, `ts_sum` | `ts_mean`/`ts_sum` ↔ `certified_rolling_total` / `panel_ts_total` | `numerics::dd` + `numerics::exact` (35-limb) fallback |
| `ts_std`, `ts_var`, `ts_zscore` | `ts_std` ↔ `certified_rolling_std` / `panel_ts_std` | `numerics::dd` + `numerics::exact` (`ExactDyadicMoments`) fallback |
| `ts_cov`, `ts_corr` | `ts_cov`/`ts_corr` ↔ `certified_rolling_bivariate` / `panel_ts_bivariate` | `numerics::dd` + `numerics::exact` (`ExactDyadicBivariateMoments`) fallback |
| `ts_slope`, `ts_rsquare`, `ts_resi` | `ts_regression` ↔ `panel_ts_regression` (`TsRegKind::{Slope, Rsquare, Resi}`) | `numerics::dd` + `numerics::exact` fallback |
| `ts_max`, `ts_min` | `ts_max`/`ts_min` ↔ `panel_ts_min_max` | Monotonic deque (exact numeric order, `NaN` skipped) |
| `ts_quantile`, `ts_median` | `ts_quantile`/`nanmedian` ↔ `panel_ts_quantile` | `numerics::exact::{stable_numeric_sort, interpolate_finite}` |
| `ts_skew`, `ts_kurt` | `ts_skew`/`ts_kurt` ↔ `panel_ts_skew_kurt` | Centered rolling higher moments with `min_samples` guard |
| `ts_delay`, `ts_delta`, `ts_count`, `returns` | `ts_delay`/`ts_delta`/`ts_count`/`returns` ↔ `panel_ts_{delay,delta,count}` / `panel_returns` | Direct row-major / contiguous slice scan |
| `ts_decay_linear` (`ts_wma`) | `ts_decay_linear` ↔ `panel_ts_decay_linear` | `numerics::exact::exact_finite_weighted_mean` / certified DD |
| `apply_min_samples_{unary, bivariate}` | Retained once in `kernels::ts` | Post-masking windows with `< min_samples` valid entries to `NaN` |
| Additional rolling/stateful TS ops | `ts_product`, `ts_mad`, `ts_rank`, `ts_argmax`/`ts_argmin`, `ts_rankcorr`, `ts_ols_{slope,intercept}`, `ts_regbeta`, `ts_regresi`, `ts_mass_selection`, `sma`, `ema`, `ffill`, `cumsum`, `ts_streak`, `ts_cond_*`, `ts_topk_mean`, `ts_cumprod`/`cummax`/`cummin`, `ts_expanding_{mean,std}` | `numerics::{exact, dd, qr, regression}` |

### 2.2 `kernels::cs` (Internal DSL Helpers) & Quantile Bucket Unification

- **Collapsed CS Panel Duplicates (`7` pairs)**: `cs_rank`, `cs_rank_pct`, `cs_rank_min_percentile`, `cs_count`, `cs_rank_desc`, `cs_rank_band`, `cs_top_k` each have a single row-major implementation (eliminating the baseline `kernels.rs` vs `fast_rolling.rs` panel duplicates).
- **Unified 1-Based DSL `cs_qbucket(x, k)`**:
  - Deletes the approximate `f64` implementation at `kernels.rs:5406` (`cs_qbucket_panel`).
  - Delegates every cross-section row directly to `cs_qcut(row, k)` and maps `Some(b) -> (b + 1) as f64`, `None -> f64::NAN`, yielding 1-based buckets `1.0..=(k as f64)` with exact `u128` tie/boundary semantics.
- **Additional Internal DSL CS & Elementwise Helpers**: `cs_scale`, `cs_zscore`, `cs_winsor`, `cs_winsorize_{q, mad}`, `cs_demean`, `cs_neutralize`, `cs_cap_neu`, `cs_aggregate`, `cs_std`, `cs_wmean`, `cs_rank_gauss` (via `alfars_finmath::norm_inv_scalar`), `cs_paired_ols`, `cs_regresi_f64`, `cs_neighbor_agg_weights`, `vec_reduce`, `vec_index`, and elementwise arithmetic/comparison/predicate kernels (`elementwise_{binary, unary, fma, clip, signed_power, cmp_safe}`).

### 2.3 `kernels::group` — Grouped Cross-Sectional Statistics (`pub(crate)`)

- Exact `f64` key equality (`-0.0 == +0.0`); `NaN` (and non-finite keys in `partition_by_finite_key`) join no group and emit `NaN`.
- Deterministic group ordering by least member index; member lists sorted ascending.
- Functions: `partition_by_key_rows`, `partition_by_key`, `partition_by_finite_key`, `group_{mean, sum, std, count, rank, demean, zscore, pct, median}`.
- **Zero-Panic Contract**: Baseline `assert_eq!` / `assert!` guards (`group_stats.rs:325-326,377-378,444-445`) return `Result<Vec<f64>, FactorError>` (or all-`NaN` on empty/mismatched length) rather than panicking.

### 2.4 `kernels::ewm` — Exponentially Weighted Moving & Bivariate WLS (`pub(crate)`)

- `ts_ema_dynamic(x, alpha, clamp, min_samples)`: Causal variable-alpha EMA (`state_t = a_t * x_t + (1 - a_t) * state_{t-1}`), initialized at first jointly valid `(x_t, alpha_t)`; invalid rows emit `NaN` while carrying last finite state.
- `ts_ewm_var_or_std(x, halflife, min_samples, bias, take_sqrt)` & `ts_ewm_cov(y, x, halflife, min_samples, bias)`: Matches pandas/Polars `ewm(half_life=hl, adjust=False, ignore_nulls=True)`; non-positive/non-finite `halflife` emits all-`NaN`.
- `ts_ewm_wls(y, x, halflife, min_samples, output: EwmWlsOutput::{Beta, Alpha, Resid})`: Enforces scale-relative variance floor `var_floor = max(1e-30, (1e-12 * mean_abs_x)^2)` to prevent degenerate division.

### 2.5 `kernels::microstructure` — Crowding, Volume-Clock VPIN & EKOP PIN (`pub(crate)`)

- `crowd_contrast_row(expr, bucket, n_buckets)`: Demeans `expr` within exact `bucket` groups (`n_buckets = None`) or within equal-frequency buckets (`n_buckets = Some(k)`, `k >= 2`) discretized by delegating directly to exact `u128` `cs_qcut` (eliminating the duplicate `f64` discretization loop at `microstructure.rs:27-62`).
- `volume_clock_vpin_series(price, volume, n_buckets, window_buckets, min_buckets, bucket_size)`: Strictly causal Bulk Volume Classification (`p_buy = alfars_finmath::norm_cdf(dp / sigma)` when `sigma > 1e-12`, else `0.5`), `O(1)`-spike-safe volume clock, and causal prefix calibration over first `n_buckets.clamp(2, 10)` positive-volume bars when `bucket_size` is unspecified. Output bounded in `[0.0, 1.0]` or `NaN`.
- `ekop_pin_mle_series(buy_cnt, sell_cnt, window, min_samples, max_iter, symmetric_eps)`: Strictly causal rolling 3-state Poisson mixture EM in log-sum-exp space with scale-invariant normalization `scale = (max_val / 200.0).max(1.0)` (zero RNG, zero overflow). Output bounded in `(0.0, 1.0)` or `NaN`.

### 2.6 `kernels::peer_graph` — Peer Averages & Causal Correlation Graphs (`pub(crate)`)

- `cs_peer_wmean_row(val, grp, w, exclude_self)`: Within-group weighted mean over finite active members (`w > 0.0`). When `exclude_self == true` and removing self leaves `rem_w <= 1e-12 * sum_w`, performs exact peer recomputation to avoid catastrophic cancellation.
- `panel_corr_graph(ret, w, min_samples, kind: CorrGraphKind::{MeanAbsCorr, TopKMean { k }, TopKCsad { k }}, active_mask)`: Strictly causal rolling pairwise Pearson correlation over `[t - w + 1, t]` with scale-relative variance floors `max(1e-30, n * (1e-12 * mean_abs)^2)`, parallelized across dates with optional dense `active_mask`.

### 2.7 `kernels::tail_econ` — ARMA Innovation Residuals & EVT/Drawdown Risk (`pub(crate)`)

- `ts_arma_resi(x, w, p, q, min_samples)`: Deterministic causal rolling AR(`p`) (`q == 0`, QR via `numerics::qr::qr_solve_full_rank`) or two-stage Hannan-Rissanen ARMA(`p, q`) (`q >= 1`) with exact Schur-Cohn unit-circle stability/invertibility check (`|kappa| < 1 - 1e-6`) and variance floor `max(1e-30, n * (1e-12 * mean_abs)^2)`.
- `ts_hill`, `ts_gpd_gamma`, `ts_es`, `ts_mdd`, `ts_mdd_dur`: Strictly causal rolling Extreme Value Theory tail index, Expected Shortfall, and Maximum Drawdown / Duration estimators over `[t - w + 1, t]`. Zero RNG; zero `±Inf` outputs.

### 2.8 `kernels::calendar` — Strictly Causal Completed-Period Resampling (`pub(crate)`)

- `CalendarFreq { W1, M1, Q1 }` and `CalendarAgg { Last, First, Sum, Mean, Std, Max, Min, Prod }`.
- `decode_calendar_freq(hash: i64)` / `decode_calendar_agg(hash: i64)`: Compares against L0a `alfars_core::ids::stable_category_hash_i64` (zero `alfars-data` imports).
- `calendar_period_keys(dates: &[TradingDate], freq: CalendarFreq) -> Result<Vec<(i32, u32)>, FactorError>`: Maps Gregorian/ISO period keys `(iso_year, iso_week)` for `1W`, `(year, month)` for `1M`, `(year, quarter)` for `1Q`.
- `resample_calendar_series(x, period_keys, agg, lag_periods)`: Finalizes a period summary **only** when `P(t)` advances to a new period and emits `completed[completed.len() - 1 - lag_periods]` (or `NaN` during warmup). Never peeks at the incomplete current period or future dates (`audit_truncation(..., tol = 0.0)` invariant).

### 2.9 `kernels::pricing` — Thin L0 `alfars-finmath` Vectorized Wrappers (`pub(crate)`)

Vectorizes L0 `alfars-finmath` scalar solvers elementwise over `ArrayView2<f64>` with zero duplicated pricing equations:

| Wrapper Function (`pub(crate)`) | Delegated L0 `alfars-finmath` Scalar Solver |
|---|---|
| `elementwise_bs_implied_vol` | `alfars_finmath::bs_implied_vol_scalar` |
| `elementwise_bs_metric` (`bs_call`, `bs_put`, `bs_delta`, `bs_gamma`, `bs_vega`, `bs_theta`) | `alfars_finmath::bs_{call,put,delta,gamma,vega,theta}_scalar` |
| `elementwise_black76_iv` | `alfars_finmath::black76_iv_scalar` |
| `elementwise_bachelier_iv` | `alfars_finmath::bachelier_iv_scalar` |
| `elementwise_bond_ytm` / `elementwise_bond_ytm_with_inclusive` | `alfars_finmath::bond_ytm_scalar_with_inclusive` |
| `elementwise_cashflow_irr` | `alfars_finmath::cashflow_irr_scalar` |
| `elementwise_tf_binomial_cb` | `alfars_finmath::tf_binomial_cb_scalar` |
| `elementwise_merton_dd` | `alfars_finmath::merton_dd_scalar` |
| `elementwise_t_cdf` | `alfars_finmath::student_t_cdf_scalar` |
| `elementwise_norm_inv` | `alfars_finmath::norm_inv_scalar` |
| `elementwise_unary` (`norm_cdf`, `normal_cdf`, `norm_pdf`) | `alfars_finmath::{norm_cdf, norm_pdf}` |
