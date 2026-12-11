# `alfars-diag::{error, stats, multiple_testing, tearsheet_metrics, verify}` & Stage 3 Surface Specification

> Layer: **L2 Pure-Compute Ex-Post Diagnostics Plane (`alfars-diag` Foundation, Non-Parametric Stats, Multiple Testing, Tearsheet Metrics, Pure Verification, Python Surface Repairs & Independent Oracle)** · Architecture: [alfars-diag.md](../../../architecture/modules/l2/alfars-diag.md) · Governing ADR: [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md)

This specification defines the public and crate-internal contracts for five core modules of `alfars-diag` — the zero-internal-dependency error leaf (`error`), unified non-parametric and distributional statistics (`stats`), multiple-testing and statistical inference (`multiple_testing`), multi-granularity PM tearsheet analytics (`tearsheet_metrics`), and pure-slice neutrality and strategy-benchmark verification (`verify`) — together with Stage 3 Python surface expansions (`alfars.evaluate_multiple_testing`), all audited Python/stub bug fixes, and the independent pure-NumPy/stdlib reference oracle contract (`py-alfars/tests/oracles/diag_stats_oracle.py`).

Companion specifications:
- [performance-ic-and-quantile.md](performance-ic-and-quantile.md) — `performance`, `ic`, `quantile`, Stage 3 `alfars.evaluate_rank_ic`, and user-guide scope.
- [legacy.md](legacy.md) — Stage 1 direct-deletion manifest, historic `alfars-risk::legacy` 100% retirement, 6-of-8 allowlist exit, workspace-wide `statrs` removal, `legacy::{factor_evidence, screen}`, and 11th 7/7 `[strict_lint_ratchet]` lockdown.

## Compliance Baseline

- **Strict Acyclic Core DAG (`0` Cycles)**: `error` and `stats` are pure leaves (`0` internal module dependencies); `multiple_testing` depends strictly on `stats` (+ L0 `alfars-finmath`); `tearsheet_metrics` depends strictly on `stats` (+ `chrono`); `verify` depends strictly on `{error, stats}` (+ L0a `alfars-core`, L0b `alfars-contracts`). Strictly `error ⊥ stats`, `multiple_testing ⊥ tearsheet_metrics ⊥ verify`, and `0` `core → legacy` back-edges.
- **Zero L1 / Zero Sibling L2 / Zero `statrs` / Zero `sha2` / Zero Disk I/O in Core**: None of these five modules may import `alfars-data`, `alfars-executor`, `alfars-expr`, `alfars-strat`, `alfars-risk`, `alfars-book`, `statrs`, `sha2`, `parquet`, or `std::fs`. Normal CDF/ICDF delegates exclusively to L0 `alfars-finmath` (`norm_cdf`, `norm_inv_scalar`), and SHA-256 canonical hashing delegates exclusively to L0a `alfars_core::codec::canonical_json::Sha256Sink` / `Sha256Hex`.
- **Caller-First Public Surface**: Every `pub` struct, enum, function, and method below cites concrete production callers (`crate/file:line`) targeted in ADR-016 Stages 1–3. Zero-caller symbols are deleted directly in Stage 1 ([legacy.md](legacy.md#2-stage-1-zero-caller-direct-deletion-manifest)).
- **Safety, Lint Ratchet & Rust 2024 Layout**: `#![forbid(unsafe_code)]`, locked as the **11th / 21** crate in `tools/policy.toml [strict_lint_ratchet]` (7/7 lints — completing 100% of L0 + L1 + L2), zero production `.unwrap()` / `.expect()` / `todo!()` / bare `#[allow]` / `unreachable_pub`, and `0` `mod.rs` / `0` `pub use *` / `0` `#[path]`.

---

## 1. `error` — Native Zero-Internal-Dependency Error Leaf

`error` (`crates/alfars-diag/src/error.rs`) owns `DiagError` with zero internal module dependencies (depends strictly on `std::fmt`, `std::error::Error`, and L0a `alfars_core::codec::wire::WireError`).

### 1.1 `DiagError`

```rust
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiagError {
    /// Generic malformed input, failed integrity/fingerprint check, or violated domain invariant.
    InvalidInput,
    /// Structured validation error carrying a diagnostic message for parameter/shape rejection.
    InvalidParameter(String),
    /// Allocation budget or integer-sizing limit exceeded.
    ResourceLimit,
    /// Internal diagnostics invariant failure.
    Internal,
}

impl fmt::Display for DiagError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput => write!(f, "invalid diagnostics input"),
            Self::InvalidParameter(msg) => f.write_str(msg),
            Self::ResourceLimit => write!(f, "diagnostics resource limit exceeded"),
            Self::Internal => write!(f, "internal diagnostics error"),
        }
    }
}

impl std::error::Error for DiagError {}

impl From<alfars_core::codec::wire::WireError> for DiagError {
    fn from(error: alfars_core::codec::wire::WireError) -> Self {
        match error {
            alfars_core::codec::wire::WireError::InvalidInput
            | alfars_core::codec::wire::WireError::NonCanonical => Self::InvalidInput,
            alfars_core::codec::wire::WireError::SizeLimit => Self::ResourceLimit,
            alfars_core::codec::wire::WireError::Internal => Self::Internal,
        }
    }
}
```

### 1.2 Pruned Dead Variants & Caller Audit

Baseline `DiagError` (`crates/alfars-diag/src/lib.rs:814–821`) contained three dead variants with zero external callers across all 21 crates:
- `CutoffViolation` — `0` callers anywhere in the workspace (deleted in Stage 1).
- `UnknownSubject` — used solely by dead `HypothesisLedger::verdict` at `lib.rs:1388` (deleted in Stage 1).
- `OosReuse` — used solely by dead `HypothesisLedger::record_oos_use` at `lib.rs:1377` (deleted in Stage 1).

| Variant | Core / Legacy Producers | Concrete External Callers | Python Mapping (`alfars-py`) |
|---|---|---|---|
| `InvalidInput` | `verify::compare_strat_benchmarks`, `legacy::factor_evidence` | `crates/alfars-warehouse/src/{diag.rs:491+, diag_streamed.rs:192+}`, `crates/alfars-lab/src/{records.rs:1191,2899,3340, factor_warehouse_streamed.rs:1129,1151,1167, strat_run.rs:837,1141}` | `PyValueError` |
| `InvalidParameter(String)` | `verify::verify_opt_neutrality`, `quantile::{RoleThresholds::validate, build_quantile_assignment, compute_mr_stationary_bootstrap, compute_decile_geometry}` | `crates/alfars-lab/src/{opt_run.rs:1872, t2_weights.rs:4385,4718,5113,5379}`, `crates/alfars-py/src/diag.rs` | `PyValueError` |
| `ResourceLimit` | `verify::compare_strat_benchmarks`, `legacy::factor_evidence::diag_vec` | `crates/alfars-warehouse/src/{diag.rs:85,418,441, diag_streamed.rs:99,106,140,603}`, `crates/alfars-lab/src/{scheduler.rs:6316, factor_warehouse.rs:8093, factor_warehouse_streamed.rs:1133,1166}` | `PyMemoryError` |
| `Internal` | `From<WireError::Internal>` | `crates/alfars-warehouse/src/diag.rs:2188`, `crates/alfars-lab/src/{scheduler.rs:6314, factor_warehouse.rs:8091}` | `PyRuntimeError` |

---

## 2. `stats` — Pure-Leaf Non-Parametric & Distributional Statistics

`stats` (`crates/alfars-diag/src/stats.rs`) is a **zero-internal-dependency pure leaf** (`std` only) that consolidates all duplicated ranking, correlation, OLS trend, central moment, and linear quantile kernels across `alfars-diag`, `alfars-lab`, `alfars-mine`, and `alfars-py`.

### 2.1 Public Functions

```rust
/// 1-based exact average ranks normalizing IEEE signed zero (`-0.0` -> `+0.0`).
///
/// Sorts finite observations via `f64::total_cmp` after canonicalizing `-0.0` to `+0.0`
/// so signed zeros tie identically. Values at sorted positions `i..=j` receive rank
/// `(i + j) as f64 / 2.0 + 1.0`. Scale-invariant (immune to small-magnitude quantization
/// such as `1e-14` Amihud ratios).
#[must_use]
pub fn average_ranks(values: &[f64]) -> Vec<f64>;

/// Scale-invariant, pairwise-finite Pearson correlation over `x[..n]` and `y[..n]`
/// (`n = x.len().min(y.len())`).
///
/// Drops any pair where either `x[i]` or `y[i]` is non-finite. Returns `None` if fewer
/// than `2` finite pairs remain, if either side has zero max-magnitude scale, or if either
/// side's population standard deviation fails the scale-relative dispersion guard
/// `sd <= 1e-12 * max(|v|)`. Computes `cov / (sxx.sqrt() * syy.sqrt())` (overflow-safe)
/// and clamps finite outputs to `[-1.0, 1.0]`.
#[must_use]
pub fn pearson_corr(x: &[f64], y: &[f64]) -> Option<f64>;

/// Zero-allocation pairwise-finite Pearson correlation over optional slices
/// `(&[Option<f64>], &[Option<f64>])`.
///
/// Shares the exact two-pass scale-invariant dispersion guard and overflow-safe
/// `sxx.sqrt() * syy.sqrt()` normalization of [`pearson_corr`] without materializing
/// intermediate `Vec<f64>` buffers.
#[must_use]
pub fn pearson_corr_opt(x: &[Option<f64>], y: &[Option<f64>]) -> Option<f64>;

/// Cross-sectional Spearman rank correlation (Rank IC) with pairwise-complete finite
/// filtering and exact 1-based average-rank tie handling via [`average_ranks`] and
/// [`pearson_corr`].
///
/// Returns `None` when fewer than `2` finite pairs remain or either ranked vector is
/// constant.
#[must_use]
pub fn rank_ic(factor: &[f64], fwd: &[f64]) -> Option<f64>;

/// Ordinary least squares slope of `values` regressed on index positions `0..values.len()`.
///
/// Returns `None` when `values.len() < 2`, any entry is non-finite, or the index
/// variance denominator is `< 1e-12`.
#[must_use]
pub fn ols_slope(values: &[f64]) -> Option<f64>;

/// Population central-moment skewness and excess kurtosis `(skew, excess_kurtosis)`
/// over finite entries of `values`.
///
/// Filters non-finite entries; returns `(f64::NAN, f64::NAN)` when fewer than `3`
/// finite observations remain or population variance `m2 <= 1e-30`. Otherwise computes
/// `skew = m3 / m2.powf(1.5)` and `excess_kurtosis = m4 / (m2 * m2) - 3.0`, returning
/// `f64::NAN` for any component that overflows non-finite.
#[must_use]
pub fn return_moments(values: &[f64]) -> (f64, f64);

/// Linear-interpolation quantile on an ascending sorted slice of finite values
/// (matching NumPy/Pandas `method="linear"`).
///
/// Returns `f64::NAN` for empty slices, non-finite `q`, or non-finite interpolated
/// endpoints. Clamps `q` to `[0.0, 1.0]`; for `n == 1` returns `sorted[0]` (if finite).
/// Uses monotonic interpolation `v_lo + frac * (v_hi - v_lo)`.
#[must_use]
pub fn linear_quantile_sorted(sorted: &[f64], q: f64) -> f64;
```

### 2.2 Caller-First Audit & Replaced Duplicates (`Replace-Don't-Append`)

| `pub` Symbol | Concrete Production Callers (`crate/file:line`) | Replaced Duplicate Sites (Deleted in Stages 1–2) |
|---|---|---|
| `average_ranks` | `crates/alfars-diag/src/{stats.rs (rank_ic), verify.rs, quantile.rs, legacy/factor_evidence.rs:1452}`, `crates/alfars-lab/src/factor_corr.rs:431` | `crates/alfars-diag/src/strat.rs:25` (fixes `-0.0` tie bug via `if v == 0.0 { 0.0 } else { v }` normalization), `crates/alfars-lab/src/factor_corr.rs:123` |
| `pearson_corr` | `crates/alfars-diag/src/{stats.rs (rank_ic), tearsheet_metrics.rs:1089, verify.rs, quantile.rs, legacy/factor_evidence.rs:1559}`, `crates/alfars-lab/src/{factor_corr.rs:432, trial_ledger.rs:477}` | `crates/alfars-diag/src/{strat.rs:47, tearsheet_metrics.rs:580}`, `crates/alfars-lab/src/{t2_weights.rs:2882 (pearson_safe), factor_corr.rs:84, trial_ledger.rs:493–525}` |
| `pearson_corr_opt` | `crates/alfars-lab/src/strat_factor_benchmarks.rs:58`, `crates/alfars-mine/src/panel.rs:415` | `crates/alfars-lab/src/strat_factor_benchmarks.rs:58–86`, `crates/alfars-mine/src/panel.rs:415–444` |
| `rank_ic` | `crates/alfars-diag/src/{ic.rs, legacy/factor_evidence.rs:1320,1464, legacy/screen.rs}`, `crates/alfars-mine/src/panel.rs:357`, `crates/alfars-lab/src/{factor_corr.rs:431, declarative_warehouse_diag.rs:428}`, `crates/alfars-py/src/diag.rs` (Stage 3 `evaluate_rank_ic`) | `crates/alfars-lab/src/factor_corr.rs:157` (retaining `factor_corr.rs`'s pre-rank `has_nondegenerate_dispersion` guard at L68 for diagonal & Spearman noise floor) |
| `ols_slope` | `crates/alfars-diag/src/{legacy/factor_evidence.rs:1560, legacy/screen.rs}` | Replaces root `lib.rs:2160` |
| `return_moments` | `crates/alfars-diag/src/{multiple_testing.rs, tearsheet_metrics.rs:972}`, `crates/alfars-lab/src/{pipeline_runner.rs:6164, declarative_warehouse_diag.rs:534}`, `crates/alfars-py/src/lab_backtest.rs:1589` | `crates/alfars-diag/src/{multiple_testing.rs:229–256, tearsheet_metrics.rs:972–995}`, `crates/alfars-lab/src/{pipeline_runner.rs:512–541, declarative_warehouse_diag.rs:534–566}`, `crates/alfars-py/src/lab_backtest.rs:207–236` |
| `linear_quantile_sorted` | `crates/alfars-diag/src/tearsheet_metrics.rs:638,639,888–890,1000–1002,1221–1222`, `crates/alfars-lab/src/declarative_warehouse_diag.rs:568–572` | `crates/alfars-diag/src/tearsheet_metrics.rs:249–262`, `crates/alfars-lab/src/declarative_warehouse_diag.rs:444–463` |

### 2.3 Domain Edge-Case Contracts

- **`-0.0` Tie Normalization**: `average_ranks(&[-1.0, -0.0, 0.0, 1.0])` MUST return `[1.0, 2.5, 2.5, 4.0]`. This closes the signed-zero splitting defect in baseline `crates/alfars-diag/src/strat.rs:36`.
- **Small-Scale Invariance**: For any positive scale $\alpha \in [10^{-100}, 10^{100}]$, `average_ranks(α * x) == average_ranks(x)` bitwise and `pearson_corr(α * x, β * y)` agrees with `pearson_corr(x, y)` within `1e-14`.
- **Caller Parity for `return_moments`**:
  - `multiple_testing::deflated_sharpe_ratio` and `tearsheet_metrics::compute_pm_tearsheet` consume `(skew, excess_kurtosis)` directly (`n >= 3`, `m2 > 1e-30`, else `NaN`).
  - `pipeline_runner.rs:6164` and `alfars-py/src/lab_backtest.rs:1589` enforce their historical `n >= 4` and `var > 1e-24` fallback to `(0.0, 0.0)` at the call site without duplicating the central-moment loop.
  - `declarative_warehouse_diag.rs:534` maps finite outputs to `Option<f64>` with `n >= 3` (skew) and `n >= 4` (kurtosis) guards and `sd > 1e-12` check.
- **Zero-Allocation Guarantee**: `pearson_corr`, `pearson_corr_opt`, `ols_slope`, and `linear_quantile_sorted` perform **zero heap allocations**.

---

## 3. `multiple_testing` — Multiple-Testing & Statistical Inference

`multiple_testing` (`crates/alfars-diag/src/multiple_testing.rs`) depends strictly on `crate::stats`, L0 `alfars_finmath::{norm_cdf, norm_inv_scalar}`, and `serde`. It eliminates the `79`-LOC hand-rolled `inv_norm_cdf` duplicate, eliminates workspace-wide `statrs` normal CDF/ICDF usage, and unifies all four BH/BY-FDR copies, directional normal p-values, DSR, PBO, and statistical power.

### 3.1 Public Types & Functions

```rust
use serde::{Deserialize, Serialize};

/// Two-sided standard normal p-value: `2 * Phi(-|t_stat|) = erfc(|t_stat| / sqrt(2))`.
///
/// Delegates to L0 `alfars_finmath::norm_cdf`. Returns `f64::NAN` if `t_stat` is non-finite.
#[must_use]
pub fn two_sided_normal_p(t_stat: f64) -> f64;

/// Upper-tail one-sided standard normal p-value for `H1: mu > 0`: `Phi(-t_stat)`.
///
/// Uses the direct tail complement `norm_cdf(-t_stat)` to avoid cancellation near `1.0`
/// for large positive `t_stat`. Returns `f64::NAN` if `t_stat` is non-finite.
#[must_use]
pub fn one_sided_normal_p(t_stat: f64) -> f64;

/// Directional standard normal p-value dispatching on `alternative`:
/// - `"two-sided"` => [`two_sided_normal_p`]`(t_stat)`
/// - `"greater"`   => [`one_sided_normal_p`]`(t_stat)`
/// - `"less"`      => [`one_sided_normal_p`]`(-t_stat)` (`Phi(t_stat)`)
/// - any other string or non-finite `t_stat` => `f64::NAN` (fail-closed).
#[must_use]
pub fn normal_p_value(t_stat: f64, alternative: &str) -> f64;

/// High-precision inverse standard normal CDF `Phi^{-1}(p)`.
///
/// Exact boundary contract:
/// - non-finite or `p < 0.0` or `p > 1.0` => `f64::NAN`
/// - `p == 0.0` => `f64::NEG_INFINITY`
/// - `p == 1.0` => `f64::INFINITY`
/// - `p == 0.5` => `0.0`
/// - `p in (0.0, 1.0)` => delegates directly to L0 `alfars_finmath::norm_inv_scalar(p)`
///   (`< 1e-14` absolute error across `(1e-15, 1 - 1e-15)`).
#[must_use]
pub fn inv_norm_cdf(p: f64) -> f64;

/// NaN-safe Benjamini-Hochberg (1995) step-up FDR adjusted q-values.
///
/// Non-finite (`NaN`/`±Inf`) entries are excluded from family size `m` and remain `f64::NAN`
/// at their original indices. Valid entries are sorted ascending by `f64::total_cmp` (ties
/// broken by original index), scaled by `m / rank`, adjusted via backward cumulative
/// minimum, and clamped to `[0.0, 1.0]`.
#[must_use]
pub fn bh_fdr_nan_safe(pvalues: &[f64]) -> Vec<f64>;

/// NaN-safe Benjamini-Yekutieli (2001) step-up FDR adjusted q-values valid under arbitrary
/// dependence across hypotheses.
///
/// Identical to [`bh_fdr_nan_safe`] except each rank-scaled p-value is multiplied by the
/// harmonic factor `c(m) = sum_{k=1..=m} (1 / k)`: `q_raw = p_(k) * (m * c(m)) / k`,
/// followed by backward cumulative minimum and clamping to `[0.0, 1.0]`.
#[must_use]
pub fn by_fdr_nan_safe(pvalues: &[f64]) -> Vec<f64>;

/// Output of Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DsrResult {
    pub dsr: f64,
    pub sr_ann: f64,
    pub sr_benchmark_ann: f64,
    pub skew: f64,
    pub excess_kurtosis: f64,
    pub n_obs: usize,
    pub n_trials: usize,
}

/// Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio computed directly from precomputed
/// summary moments `(sr_ann, skew, excess_kurtosis, n_obs)` without raw return series.
///
/// Returns an all-`NaN` [`DsrResult`] (preserving `n_obs` and `n_trials.max(1)`) when
/// `n_obs < 3`, any moment or `sr_ann` is non-finite, `periods_per_year` is non-finite or
/// `<= 0.0`, or `sr_trials_std_ann` is `Some(s)` with `!s.is_finite() || s < 0.0`.
#[must_use]
pub fn deflated_sharpe_from_moments(
    sr_ann: f64,
    skew: f64,
    excess_kurtosis: f64,
    n_obs: usize,
    n_trials: usize,
    periods_per_year: f64,
    sr_trials_std_ann: Option<f64>,
) -> DsrResult;

/// Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio computed from a periodic return
/// stream, optional risk-free rate slice (`[]` = `0.0`, len `1` = broadcast, else aligned),
/// and trial count. Delegates moments to `stats::return_moments` and final scoring to
/// [`deflated_sharpe_from_moments`].
#[must_use]
pub fn deflated_sharpe_ratio(
    returns: &[f64],
    n_trials: usize,
    rf_per_period: &[f64],
    periods_per_year: f64,
    sr_trials_std_ann: Option<f64>,
) -> DsrResult;

/// Output of Bailey et al. (2015) CSCV Probability of Backtest Overfitting (PBO).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PboResult {
    pub pbo: f64,
    pub logit_median: f64,
    pub logit_mean: f64,
    pub n_combos: usize,
    pub n_subperiods: usize,
    pub n_strategies: usize,
}

/// Bailey et al. (2015) Combinatorially Symmetric Cross-Validation (CSCV) Probability of
/// Backtest Overfitting over an `N x T` aligned periodic return matrix.
///
/// Requires `N >= 2`, `n_subperiods >= 2` and even, `T >= 2 * n_subperiods`,
/// `max_combos >= 1`, and finite positive `periods_per_year`; invalid inputs return an
/// all-`NaN` [`PboResult`] with `n_combos == 0`.
#[must_use]
pub fn probability_of_backtest_overfitting(
    returns_matrix: &[Vec<f64>],
    n_subperiods: usize,
    max_combos: usize,
    seed: u64,
    rf_per_period: &[f64],
    periods_per_year: f64,
) -> PboResult;

/// Two-sided normal-approximation statistical power at significance level `alpha`:
/// `Phi(|effect| / standard_error - Phi^{-1}(1 - alpha / 2))`.
///
/// Returns `f64::NAN` if `effect` is non-finite, `standard_error` is non-finite or `<= 0.0`,
/// or `alpha` is non-finite or not in `(0.0, 1.0)`.
#[must_use]
pub fn statistical_power(effect: f64, standard_error: f64, alpha: f64) -> f64;
```

### 3.2 Caller-First Audit & Replaced Duplicates

| `pub` Symbol | Concrete Production Callers (`crate/file:line`) | Replaced Duplicate Sites (Deleted in Stages 1–2) |
|---|---|---|
| `two_sided_normal_p` | `crates/alfars-diag/src/{ic.rs, multiple_testing.rs}`, `crates/alfars-diag/tests/multiple_testing_and_tearsheet.rs:3`, `crates/alfars-py/src/diag.rs` (Stage 3 `evaluate_multiple_testing`) | `crates/alfars-diag/src/factor_evidence.rs:1236–1237` (eliminating `statrs::Normal::cdf` + `.expect()`) |
| `one_sided_normal_p` | `crates/alfars-diag/src/multiple_testing.rs` (`normal_p_value`), `crates/alfars-py/src/diag.rs` (Stage 3 `evaluate_multiple_testing`) | `crates/alfars-lab/src/reports.rs:426–431` |
| `normal_p_value` | `crates/alfars-lab/src/reports.rs:519`, `crates/alfars-py/src/diag.rs` (Stage 3 `evaluate_multiple_testing`) | `crates/alfars-lab/src/reports.rs:421–435` |
| `inv_norm_cdf` | `crates/alfars-diag/src/multiple_testing.rs` (`deflated_sharpe_from_moments`, `statistical_power`), `crates/alfars-warehouse/src/diag.rs:7132` (replacing `statrs`), `crates/alfars-diag/tests/multiple_testing_and_tearsheet.rs:2` | `crates/alfars-diag/src/multiple_testing.rs:77–141` (`79`-LOC Acklam/Halley duplicate → L0 `alfars_finmath::norm_inv_scalar`), `crates/alfars-warehouse/src/diag.rs:7129–7132` (`statrs::Normal::inverse_cdf`) |
| `bh_fdr_nan_safe` | `crates/alfars-lab/src/{reports.rs:523, trial_ledger.rs:716, declarative_warehouse.rs:2041,3087}`, `crates/alfars-warehouse/src/diag.rs:7128`, `crates/alfars-py/src/diag.rs` (Stage 3 `evaluate_multiple_testing`) | `crates/alfars-lab/src/{trial_ledger.rs:431, declarative_warehouse.rs:3976}`, `crates/alfars-warehouse/src/diag.rs:7245`, dead `crates/alfars-diag/src/lib.rs:2202` |
| `by_fdr_nan_safe` | `crates/alfars-lab/src/{trial_ledger.rs:716, declarative_warehouse.rs:2041,3087}`, `crates/alfars-warehouse/src/diag.rs:7128`, `crates/alfars-py/src/diag.rs` (Stage 3 `evaluate_multiple_testing`) | `crates/alfars-lab/src/{trial_ledger.rs:431–474, declarative_warehouse.rs:3976–4035}`, `crates/alfars-warehouse/src/diag.rs:7245–7279` |
| `DsrResult`, `deflated_sharpe_from_moments` | `crates/alfars-lab/src/trial_ledger.rs:924`, `crates/alfars-diag/src/multiple_testing.rs` (`deflated_sharpe_ratio`) | `crates/alfars-lab/src/trial_ledger.rs:530–563` (`compute_strategy_dsr`) |
| `deflated_sharpe_ratio` | `crates/alfars-lab/src/reports.rs:878`, `crates/alfars-py/src/diag.rs` (Stage 3 `evaluate_multiple_testing`), `crates/alfars-diag/tests/multiple_testing_and_tearsheet.rs:2` | Internal moment loop delegated to `stats::return_moments` + `deflated_sharpe_from_moments` |
| `PboResult`, `probability_of_backtest_overfitting` | `crates/alfars-lab/src/reports.rs:747,777`, `crates/alfars-py/src/diag.rs` (Stage 3 `evaluate_multiple_testing`), `crates/alfars-diag/tests/multiple_testing_and_tearsheet.rs:3` | Preserved canonical CSCV owner |
| `statistical_power` | `crates/alfars-lab/src/declarative_warehouse.rs:2071,2732`, `crates/alfars-py/src/diag.rs` (Stage 3 `evaluate_multiple_testing`) | `crates/alfars-lab/src/declarative_warehouse.rs:3839–3863` (`estimate_power_status`) |

### 3.3 Caller Parity Invariants for Absorbed FDR Sites

- **`alfars-warehouse/src/diag.rs:7245` (`adjusted_q_values`)**: Pre-validates non-empty, sorted ascending, all finite in `[0.0, 1.0]`, then delegates directly to `bh_fdr_nan_safe` (`BenjaminiHochberg`) or `by_fdr_nan_safe` (`BenjaminiYekutieli`) — bit-exact output.
- **`alfars-lab/src/declarative_warehouse.rs:3976` (`compute_fdr_map`)**: Retains deduplicated hypothesis-key union mapping non-finite p-values conservatively to `1.0` (so `m` includes unmeasured hypotheses), then delegates the sorted finite vector to `bh_fdr_nan_safe` / `by_fdr_nan_safe` — bit-exact output.
- **`alfars-lab/src/trial_ledger.rs:431` (`compute_fdr_adjustments`)**: Maps finite entries to `p.clamp(0.0, 1.0)` and non-finite entries to conservative `1.0` so family size `m == records.len()`, invokes `bh_fdr_nan_safe` and `by_fdr_nan_safe`, and masks original non-finite slots back to `f64::NAN` — bit-exact output.

---

## 4. `tearsheet_metrics` — Multi-Granularity PM Tearsheet & Causal Regime Analytics

`tearsheet_metrics` (`crates/alfars-diag/src/tearsheet_metrics.rs`) depends strictly on `crate::stats`, `chrono`, and `serde`.

### 4.1 Public Types & Functions

```rust
use chrono::NaiveDate;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct BacktestSeriesInput<'a> {
    pub dates: &'a [NaiveDate],
    pub returns: &'a [f64],
    pub turnover_1way: Option<&'a [f64]>,
    pub cash_ratio: Option<&'a [f64]>,
    pub n_holdings: Option<&'a [f64]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PeriodicFreq {
    Monthly,
    Weekly,
    Yearly,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeriodicRow {
    pub period: String,
    pub n_days: usize,
    pub ret: f64,
    pub vol_ann: f64,
    pub mdd: f64,
    pub to_1way_mean: f64,
    pub cash_mean: f64,
    pub bm_ret: f64,
    pub active_ret: f64,
    pub beat_bm: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MonthlyMatrixRow {
    pub year: i32,
    pub months: [f64; 12],
    pub ytd: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RollingMetricsRow {
    pub date: String,
    pub ret: f64,
    pub vol_ann: f64,
    pub sharpe: f64,
    pub mdd: f64,
    pub active_ret: f64,
    pub ir: f64,
    pub beta: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawdownEpisode {
    pub peak_date: String,
    pub trough_date: String,
    pub recovery_date: Option<String>,
    pub depth: f64,
    pub duration_days: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VolRegimeActiveRet {
    pub low: f64,
    pub mid: f64,
    pub high: f64,
    pub n_low: usize,
    pub n_mid: usize,
    pub n_high: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PmTearsheet {
    // Layer 1 — Temporal Stability & Underwater Anatomy
    pub monthly_win_rate: f64,
    pub monthly_active_win_rate: f64,
    pub monthly_active_median: f64,
    pub worst_month: f64,
    pub max_losing_months_streak: usize,
    pub weekly_win_rate: f64,
    pub weekly_active_win_rate: f64,
    pub rolling_sharpe_p10: f64,
    pub rolling_sharpe_p25: f64,
    pub rolling_sharpe_median: f64,
    pub rolling_active_pos_pct: f64,
    pub max_underwater_days: usize,
    pub avg_drawdown: f64,
    pub ulcer_index: f64,
    pub top_drawdowns: Vec<DrawdownEpisode>,
    // Layer 2 — Daily Tail & Concentration Diagnostics
    pub ex_best_n_cagr: f64,
    pub ex_best_n_sharpe: f64,
    pub sortino: f64,
    pub skew: f64,
    pub excess_kurtosis: f64,
    pub cvar_95: f64,
    pub cvar_99: f64,
    pub worst_1d: f64,
    pub worst_5d: f64,
    pub tail_ratio: f64,
    pub gain_to_pain: f64,
    // Layer 3 — Benchmark & Causal Regime Decomposition
    pub corr: f64,
    pub beta: f64,
    pub jensen_alpha_ann: f64,
    pub active_cagr: f64,
    pub tracking_error_ann: f64,
    pub information_ratio: f64,
    pub up_capture_monthly: f64,
    pub down_capture_monthly: f64,
    pub up_capture_daily: f64,
    pub down_capture_daily: f64,
    pub vol_regime_active_ret: VolRegimeActiveRet,
    // Layer 4 — Portfolio & Execution Microstructure
    pub cash_mean: f64,
    pub cash_median: f64,
    pub cash_p90: f64,
    pub cash_max: f64,
    pub cash_pct_gt_20pct: f64,
    pub holdings_mean: f64,
    pub holdings_min: f64,
    pub holdings_max: f64,
    pub ret_per_turnover_bps: f64,
    pub active_ret_per_turnover_bps: f64,
}

/// Causal benchmark volatility tercile label (retained `pub` in `tearsheet_metrics` for
/// `compute_pm_tearsheet` and `tests/multiple_testing_and_tearsheet.rs:6,431–432`; not
/// re-exported at crate root).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VolRegime {
    Low,
    Mid,
    High,
}

#[must_use]
pub fn classify_vol_regimes_causal(bm: &[f64]) -> Vec<Option<VolRegime>>;

#[must_use]
pub fn compute_periodic_table(
    input: &BacktestSeriesInput<'_>,
    freq: PeriodicFreq,
    benchmark: Option<&[f64]>,
    periods_per_year: f64,
) -> Vec<PeriodicRow>;

#[must_use]
pub fn compute_monthly_matrix(input: &BacktestSeriesInput<'_>) -> Vec<MonthlyMatrixRow>;

#[must_use]
pub fn compute_rolling_metrics(
    input: &BacktestSeriesInput<'_>,
    window: usize,
    benchmark: Option<&[f64]>,
    rf: &[f64],
    periods_per_year: f64,
) -> Vec<RollingMetricsRow>;

#[must_use]
pub fn compute_pm_tearsheet(
    input: &BacktestSeriesInput<'_>,
    benchmark: Option<&[f64]>,
    rf: &[f64],
    ex_best_days: usize,
    rolling_window: usize,
    periods_per_year: f64,
) -> PmTearsheet;
```

### 4.2 Stage 1 Cleanups & Caller Audit

- **Zero `.expect()`**: Eliminate baseline `tearsheet_metrics.rs:1223` (`*clean.last().expect("non-empty")`) via `clean.last().copied().unwrap_or(f64::NAN)`.
- **Zero Duplicate Math**: Delegate `quantile_sorted` (`L249`) to `stats::linear_quantile_sorted`, moment computation (`L972–995`) to `stats::return_moments`, and `compute_corr` (`L580–604`) to `stats::pearson_corr(&r_al, &b_al).unwrap_or(f64::NAN)`.
- **Caller Audit**:
  - `compute_periodic_table`, `PeriodicFreq`, `PeriodicRow`: `crates/alfars-py/src/reports.rs:2244–2269`, `tearsheet_metrics.rs:820–821`, `tests/multiple_testing_and_tearsheet.rs:310`.
  - `compute_monthly_matrix`, `MonthlyMatrixRow`: `crates/alfars-py/src/reports.rs:2348–2366`, `tests/multiple_testing_and_tearsheet.rs:328`.
  - `compute_rolling_metrics`, `RollingMetricsRow`: `crates/alfars-py/src/reports.rs:2404–2452`, `tearsheet_metrics.rs:822`, `tests/multiple_testing_and_tearsheet.rs:335`.
  - `compute_pm_tearsheet`, `PmTearsheet`, `DrawdownEpisode`, `VolRegimeActiveRet`, `BacktestSeriesInput`: `crates/alfars-py/src/reports.rs:2483–2498`, `crates/alfars-lab/src/reports.rs:927–950`, `tests/multiple_testing_and_tearsheet.rs:364`.
  - `VolRegime`, `classify_vol_regimes_causal`: `tearsheet_metrics.rs:1124`, `tests/multiple_testing_and_tearsheet.rs:6,431–432` (kept `pub` inside `tearsheet_metrics`, excluded from crate-root re-exports).
- **Strict Causal Invariance**: `compute_rolling_metrics` (window `[t - window + 1..=t]`) and `classify_vol_regimes_causal` (trailing 20-session realized vol + expanding 1/3 and 2/3 quantiles over `rv20[..=t]`) guarantee bit-exact prefix invariance under arbitrary future truncation.

---

## 5. `verify` — Pure-Slice Neutrality & Strategy Benchmark Verification

`verify` (`crates/alfars-diag/src/verify.rs`) replaces baseline `DiagEngine::opt_cmp` (`src/lib.rs:480–564`) and `DiagEngine::strat_benchmark_compare` (`src/strat.rs:1–303`) with pure borrowed-slice inputs — eliminating `alfars-book`, `alfars-strat`, and `sha2` from `alfars-diag` completely (exiting both `alfars_book::legacy::neutral_qp` and `alfars_strat::legacy::factor_warehouse`).

Depends strictly on `crate::{error, stats}`, L0a `alfars_core::{codec::canonical_json::Sha256Sink, ids::{InstrumentId, Sha256Hex}, time::{DateRange, TradingDate}}`, L0b `alfars_contracts::{alpha::signal::SignalValues, domain_ids::{diag::OptCmpReport, expr::FactorResearchScopeId}}`, `serde`, and `serde_json`.

### 5.1 Optimization Neutrality Verification (Zero `alfars-book`)

```rust
pub use alfars_contracts::domain_ids::diag::OptCmpReport;

/// Borrowed pure-slice inputs for independent ex-post portfolio constraint verification.
///
/// Replaces `alfars_book::legacy::neutral_qp::{OptSolveEvidence, NeutralityInputs}` so
/// `alfars-diag` carries zero `alfars-book` dependency.
#[derive(Debug, Clone, Copy)]
pub struct OptNeutralityInput<'a> {
    /// Solved portfolio weights (length `n_assets >= 1`, all finite).
    pub weights: &'a [f64],
    /// Benchmark unit weights aligned to `weights` (length `n_assets`, all finite).
    pub benchmark_weights: &'a [f64],
    /// Industry labels aligned to `weights` (length `n_assets`).
    pub industries: &'a [String],
    /// Row-major `n_assets * n_styles` style exposure matrix (all finite).
    pub style_values: &'a [f64],
    /// Number of style exposure columns (`k >= 0`).
    pub n_styles: usize,
    /// Solver termination status string (must equal `"solved"`).
    pub solve_status: &'a str,
    /// Canonical SHA-256 hex digest of the solve evidence artifact.
    pub solve_evidence_fingerprint: &'a str,
    /// Canonical SHA-256 hex digest of the weight artifact.
    pub weight_artifact_fingerprint: &'a str,
    /// Positive finite residual tolerance.
    pub tolerance: f64,
    /// Optional per-asset upper weight cap in `(0.0, 1.0]` (defaults to `1.0`).
    pub max_position: Option<f64>,
}

/// Independently verify portfolio weight sum, long-only/box bounds, industry neutrality,
/// and style neutrality residuals against `input.tolerance` and seal an [`OptCmpReport`].
///
/// Replaces `DiagEngine::opt_cmp` (`crates/alfars-diag/src/lib.rs:480–564`).
pub fn verify_opt_neutrality(input: &OptNeutralityInput<'_>) -> Result<OptCmpReport, DiagError>;
```

**Verification Rules & Residuals**:
1. Shape & finiteness checks (else `Err(DiagError::InvalidParameter(...))`):
   - `n = input.weights.len() > 0`;
   - `input.benchmark_weights.len() == n`, `input.industries.len() == n`, `input.style_values.len() == n.checked_mul(input.n_styles)`;
   - all entries of `weights`, `benchmark_weights`, and `style_values` are finite;
   - `input.tolerance.is_finite() && input.tolerance > 0.0`;
   - `upper = input.max_position.unwrap_or(1.0)` satisfies `upper.is_finite() && upper > 0.0 && upper <= 1.0`.
2. Residuals:
   - `weight_sum_residual = (sum(weights) - 1.0).abs()`;
   - `max_bound_residual = max_i max(0.0, max(-weights[i], weights[i] - upper))`;
   - `max_industry_residual = max_g |sum_{i in g} (weights[i] - benchmark_weights[i])|` (grouped deterministically via `BTreeMap<&str, Vec<usize>>`);
   - `max_style_residual = max_{s in 0..k} |sum_{i in 0..n} (weights[i] - benchmark_weights[i]) * style_values[i * k + s]|` (`0.0` when `k == 0`).
3. Gate: if `input.solve_status != "solved"` or any of the four residuals is non-finite or `> input.tolerance`, returns `Err(DiagError::InvalidParameter("Opt comparison independently rejects status or constraint residuals".into()))`.
4. Sealing: builds `OptCmpReport`, sets `deterministic_fingerprint = report.computed_fingerprint()`, and returns `Ok(report)`.
5. **Concrete Callers**: `crates/alfars-lab/src/opt_run.rs:1865` (production; validates `resolved.styles.asset_keys().len() == weight.weights.len()` at L3 boundary and passes borrowed slices), `crates/alfars-lab/src/opt_run.rs:2823` (test), `crates/alfars-py/src/opt.rs:1043` (`PyOptComparison` holds `alfars_diag::OptCmpReport`).

### 5.2 Strategy Benchmark Comparison (Zero `alfars-strat`, Zero `sha2`)

```rust
use alfars_contracts::alpha::signal::SignalValues;
use alfars_contracts::domain_ids::expr::FactorResearchScopeId;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{DateRange, TradingDate};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratBenchmarkScore {
    pub method: String,
    pub signal_fingerprint: String,
    pub dated_rank_ic: Vec<(TradingDate, Option<f64>)>,
    pub measured_dates: u64,
    pub mean_rank_ic: Option<f64>,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratBenchmarkComparison {
    pub format_version: u16,
    pub preparation_id: String,
    pub research_scope_id: FactorResearchScopeId,
    pub inference_window: DateRange,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub common_label_fingerprint: String,
    pub subject: StratBenchmarkScore,
    pub equal_weight: StratBenchmarkScore,
    pub ic_weighted: StratBenchmarkScore,
    pub inverse_volatility: StratBenchmarkScore,
    pub seed: Option<u64>,
    pub package_version: Option<String>,
    pub deterministic_fingerprint: String,
}

impl StratBenchmarkComparison {
    /// Recompute and verify `format_version == 1` and `deterministic_fingerprint`.
    pub fn validate(&self) -> Result<(), DiagError>;
}

/// Borrowed pure-slice inputs for CR-082 strategy benchmark Rank IC comparison.
///
/// Replaces `StratBenchmarkComparisonInput<'a>` (`alfars_strat::legacy::factor_warehouse::*`)
/// so `alfars-diag` carries zero `alfars-strat` dependency. L3 callers (`strat_run.rs`)
/// validate owner integrity of `StratInputSnapshot`, `StratCommonLabel`, and
/// `StratBenchmarkDecl` before constructing this view.
#[derive(Debug, Clone, Copy)]
pub struct StratBenchmarkInput<'a> {
    pub preparation_id: &'a str,
    pub research_scope_id: &'a FactorResearchScopeId,
    pub inference_window: DateRange,
    pub preparation_common_label_fingerprint: &'a str,
    pub common_label_fingerprint: &'a str,
    pub label_dates: &'a [TradingDate],
    pub label_instruments: &'a [InstrumentId],
    /// Row-major `label_dates.len() * label_instruments.len()` forward return labels.
    pub label_values: &'a [Option<f64>],
    pub subject: &'a SignalValues,
    pub equal_weight: &'a SignalValues,
    pub ic_weighted: &'a SignalValues,
    pub inverse_volatility: &'a SignalValues,
    pub minimum_pairs_per_date: usize,
    pub model_build: Option<(u64, &'a str)>,
}

/// Evaluate dated cross-sectional Rank IC of `subject` and three built-in benchmarks
/// (`equal_weight`, `ic_weighted`, `inverse_volatility`) against a common label panel
/// and seal a cryptographically fingerprinted [`StratBenchmarkComparison`].
///
/// Replaces `DiagEngine::strat_benchmark_compare` (`crates/alfars-diag/src/strat.rs:217–303`).
pub fn compare_strat_benchmarks(
    input: &StratBenchmarkInput<'_>,
) -> Result<StratBenchmarkComparison, DiagError>;
```

**Verification, Hashing & Numerical Guarantees**:
1. **Owner-Join & Shape Validation**: Rejects with `DiagError::InvalidInput` if `input.preparation_common_label_fingerprint != input.common_label_fingerprint`, `input.minimum_pairs_per_date < 2`, `input.label_dates.windows(2).any(|w| w[0] >= w[1])`, `input.label_values.len() != input.label_dates.len().checked_mul(input.label_instruments.len())`, or any of the four `SignalValues` has mismatched `instruments` or dates absent from `label_dates`.
2. **L0a `Sha256Sink` Domain Hashing (Zero `sha2`)**: Preserves exact domain tags (`b"alfars.strat-signal\0"`, `b"alfars.strat-benchmark-score\0"`, `b"alfars.strat-benchmark-comparison\0"`) and big-endian `u64` length-prefixed `serde_json::to_vec` framing using `alfars_core::codec::canonical_json::Sha256Sink` + `Sha256Hex`, yielding **bit-exact** SHA-256 hex digests to baseline `strat.rs:16–23`.
3. **Signed-Zero Fix**: Delegates per-date ranking and correlation to core `stats::average_ranks` and `stats::pearson_corr`, fixing baseline `strat.rs:36`'s `-0.0` vs `+0.0` split bug while remaining invariant to the 0-based vs 1-based rank offset.
4. **Concrete Callers**: `crates/alfars-lab/src/strat_run.rs:827,1131` (calls `.validate()` on `StratInputSnapshot`, `StratCommonLabel`, and `StratBenchmarkDecl` at the L3 boundary, then calls `alfars_diag::compare_strat_benchmarks(&StratBenchmarkInput { ... })`), `crates/alfars-lab/src/strat_run.rs:1115,1119` (`StratBenchmarkComparison::validate`), `crates/alfars-py/src/strat.rs:331` (`PyStratBenchmarkComparison`).

---

## 6. Stage 3 Python Surface (`alfars.evaluate_multiple_testing`) & Audited Surface Repairs

All Python additions and repairs maintain strict **3-place synchronization** across `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py` (imports + `__all__`), and `py-alfars/alfars/__init__.pyi`, verified by `test_three_place_sync` and `test_stub_member_and_signature_sync`.

### 6.1 New Standalone Pure-Compute Entrypoint: `alfars.evaluate_multiple_testing`

Defined in `crates/alfars-py/src/diag.rs` and exported as `alfars.evaluate_multiple_testing`:

```python
def evaluate_multiple_testing(
    *,
    pvalues: Sequence[float] | Any | None = None,
    t_stats: Sequence[float] | Any | None = None,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    returns: Sequence[float] | Any | None = None,
    n_trials: int = 1,
    sr_trials_std_ann: float | None = None,
    returns_matrix: Any | None = None,
    n_subperiods: int = 16,
    max_combos: int = 2000,
    seed: int = 42,
    rf: float | Sequence[float] | None = None,
    periods_per_year: float = 252.0,
    effect: float | None = None,
    standard_error: float | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
```

**Input Validation & Return Schema**:
- Raises `ValueError` if none of `(pvalues, t_stats, returns, returns_matrix, (effect, standard_error))` is provided, or if both `pvalues` and `t_stats` are provided, or if only one of `effect` / `standard_error` is provided.
- Raises `ValueError` if `alternative not in {"two-sided", "greater", "less"}`, `not isfinite(periods_per_year) or periods_per_year <= 0.0`, `n_trials < 1`, `sr_trials_std_ann` is provided and (`not isfinite` or `< 0.0`), or `not isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0`.
- When `rf` is scalar float: validates finite and converts to `[rf / periods_per_year]`. When `rf` is a 1D sequence: validates all finite.
- Populated keys in returned `dict`:
  - From `t_stats` (1D float64): `pvalues` (`np.ndarray[float64]` via `normal_p_value`), `bh_q` (`np.ndarray[float64]` via `bh_fdr_nan_safe`), `by_q` (`np.ndarray[float64]` via `by_fdr_nan_safe`).
  - From `pvalues` (1D float64): `pvalues`, `bh_q`, `by_q`.
  - From `returns` (1D float64): `dsr` (`dict` serialized from `DsrResult`: `dsr`, `sr_ann`, `sr_benchmark_ann`, `skew`, `excess_kurtosis`, `n_obs`, `n_trials`).
  - From `returns_matrix` (2D `(N, T)` float64): validates `N >= 2`, `n_subperiods >= 2` and even, `T >= 2 * n_subperiods`, `max_combos >= 1`, returning `pbo` (`dict` serialized from `PboResult`: `pbo`, `logit_median`, `logit_mean`, `n_combos`, `n_subperiods`, `n_strategies`).
  - From `(effect, standard_error)`: validates finite `effect` and finite `standard_error > 0.0`, returning `power: float` (via `statistical_power`).

### 6.2 Audited Python Surface & `.pyi` Bug Fixes (Mandatory in Stage 3)

| # | Defect Location | Baseline Defect | Stage 3 Fix Contract |
|---|---|---|---|
| **1** | `py-alfars/alfars/__init__.pyi:4020` | `BacktestResult.periodic_table` stub advertises `freq: Literal["Y", "Q", "M"] = "M"`, whereas Rust (`crates/alfars-py/src/reports.rs:2243–2252`) accepts `"M"`, `"W"`, `"Y"` and raises `ValueError` on `"Q"`. | Update `.pyi` stub to `freq: Literal["Y", "W", "M"] = "M"`. |
| **2** | `crates/alfars-py/src/reports.rs:2502–2524` | `extract_rf_per_period` iterates `obj.try_iter()?` when passed a Python `Mapping[object, float]` (explicitly typed in `.pyi` L4036, 4044, 4079, 4089, 4099, 4108), iterating dictionary **keys** (raising `TypeError` on date strings or misreading `int` YYYYMMDD keys as daily risk-free rates!). | Accept `dates: &[String]` in `extract_rf_per_period`; detect `PyDict`/Python `Mapping` (has `items` + `get`), normalize each date key via `normalize_naive_date(..., "rf")?.format("%Y-%m-%d")`, validate finite `f64` values, and date-align onto `dates` (missing dates -> `f64::NAN`). Validate `periods_per_year.is_finite() && periods_per_year > 0.0` before scalar division (removing silent `.max(1.0)`). |
| **3** | `crates/alfars-py/src/{reports.rs:2235,2378,2469,2965, diag.rs:32}` | Missing input validation: `periodic_table` / `rolling_metrics` / `tearsheet` accept `periods_per_year <= 0` or `NaN`; `tearsheet` accepts `rolling_window < 2`; `BacktestComparison.pbo` accepts `n_subperiods < 2`, odd `n_subperiods`, `max_combos == 0`, or invalid `periods_per_year` silently returning `NaN`; `DiagConfig.__init__` raises `OverflowError` on negative `inference_lag` and permits unbounded lags. | Validate and raise `PyValueError`: `periods_per_year.is_finite() && periods_per_year > 0.0` across `periodic_table`, `rolling_metrics`, `tearsheet`, `pbo`; `rolling_window >= 2` in `tearsheet`; `n_subperiods >= 2 && n_subperiods % 2 == 0` and `max_combos >= 1` in `BacktestComparison.pbo`; `0 <= inference_lag <= 2520` (`i64` extraction) in `DiagConfig.__init__`. |
| **4** | `py-alfars/alfars/__init__.pyi:1495–1505,1568–1579` | Misplaced `FactorTestReport` docstrings: `ic_series`'s docstring sits after `cumulative_rank_ic_series: ...` (wrong property + detached from method body), and `ic_positive_ratio` / `screen` docstrings sit after `...`. | Place each docstring directly as the property body (replacing `...`), restoring `ic_series`'s docstring to `ic_series` and adding a dedicated docstring on `cumulative_rank_ic_series`. |
| **5** | `crates/alfars-py/src/{diag.rs, strat.rs, reports.rs, trial_ledger.rs}` | Missing `__repr__` across `DiagConfig`, `FactorTestReport`, `LegProjectionView`, `LayerExcessView`, `ScreenSectionView`, `StratBenchmarkComparison`, `QuantileReport`, `QuantileReportCollection`, `BacktestComparison`, `FactorLedgerReport`, and `StrategyLedgerReport`. | Implement concise, deterministic `__repr__` formatting key identifying fields/counts on all 11 classes/views. |
| **6** | `crates/alfars-py/src/{reports.rs, trial_ledger.rs}` | `9` bare `#[allow(clippy::too_many_arguments)]` in `reports.rs` (`L1015,1368,1439,1998,2942,2964,3002,3016,3030`) and `2` in `trial_ledger.rs` (`L200,380`) lack `reason = "..."`. | Add explicit `reason = "..."` justifications to all 11 attributes (matching `executor.rs` / `portfolio.rs` style). |

---

## 7. Independent Reference Oracle & Offline CI Verification (`diag_stats_oracle.py`)

Stage 3 delivers an independent, zero-optional-dependency pure-NumPy/stdlib reference oracle at `py-alfars/tests/oracles/diag_stats_oracle.py` and offline tests at `py-alfars/tests/test_diag_core.py` plus oracle suites in `py-alfars/tests/test_human_oracles.py`.

### 7.1 Hermetic Constraints

- **Zero Optional Dependencies**: `diag_stats_oracle.py` may import strictly Python stdlib (`math`, `datetime`, `statistics`, `itertools`, `hashlib`) and `numpy`. Importing `scipy`, `statsmodels`, `pandas`, `polars`, or `alfars` inside the oracle module is forbidden and mechanically verified under the `sys.meta_path` optional-dep import blocker in CI.
- **Explicit Synthetic Labeling**: Every numerical fixture in `test_diag_core.py` and `test_human_oracles.py` is explicitly marked as synthetic mathematical test data (never presented as live market evidence).

### 7.2 Six Verification Families & Parity Tolerances

| Family | Capabilities Cross-Checked Against Independent Pure-NumPy Oracle | Tolerance Contract |
|---|---|---|
| **1. Ranks, Pearson & Rank IC** | `average_ranks` (`-0.0` ties + `1e-14` scale invariance), `pearson_corr`, `rank_ic` | `<= 1e-12` (`average_ranks` exact `0.0` on tie fixtures) |
| **2. Newey-West HAC & Multi-Horizon IC** | Asymptotic `hac_inference` (Bartlett weights, `ScaleAware64Epsilon` negative-LRV guard, two-sided p-value), DOF-adjusted `compute_t_stats`, `summarize_rank_ic_streaming`, `summarize_rank_autocorr` | `<= 1e-12` (including independent reproduction of the pinned 14-point `REAL_RANK_IC` vector retiring `Rscript`) |
| **3. Multiple Testing & Power** | `two_sided_normal_p`, `one_sided_normal_p`, `normal_p_value`, `inv_norm_cdf` (`math.erfc` round-trip), `bh_fdr_nan_safe`, `by_fdr_nan_safe`, `deflated_sharpe_ratio`, `deflated_sharpe_from_moments`, `probability_of_backtest_overfitting`, `statistical_power` | `<= 1e-12` (`<= 1e-13` tail round-trip for `inv_norm_cdf`; exact combo counts & bit-deterministic PBO) |
| **4. Return Moments, Drawdown, KPIs & Tearsheet** | `return_moments`, `linear_quantile_sorted`, `compute_drawdown`, `summarize_backtest_series` (compound & additive), `compute_backtest_report`, `summarize_excess_returns`, `compute_periodic_table`, `compute_monthly_matrix`, `compute_rolling_metrics`, `compute_pm_tearsheet` + causal truncation invariance | `<= 1e-12` (bit-exact prefix invariance on rolling & vol-regime truncation checks) |
| **5. Quantile Bucketing, Decile Geometry & MR Bootstrap** | `build_quantile_assignment` (FNV-1a/SplitMix64 tie-break + `SkipDay`/`Raise`), `compute_decile_geometry`, `classify_decile_role`, `summarize_active_excess`, `build_long_only_excess`, `compute_mr_stationary_bootstrap` (exact `xorshift64*` parity + seed determinism) | `<= 1e-12` (bit-exact tie-break bucket assignments and seeded MR bootstrap p-values) |
| **6. Pure Verification (`verify`)** | `verify_opt_neutrality` (weight-sum, box, industry, style residuals & rejection gates) and `compare_strat_benchmarks` (per-date Rank IC + deterministic SHA-256 fingerprints) | `<= 1e-12` on residuals/ICs; exact SHA-256 digest match |
