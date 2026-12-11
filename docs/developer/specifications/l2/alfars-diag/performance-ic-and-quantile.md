# `alfars-diag::{performance, ic, quantile}` & Stage 3 Rank IC Surface Specification

> Layer: **L2 Pure-Compute Ex-Post Diagnostics Plane (`alfars-diag` Performance KPIs, Information Coefficient/HAC, Quantile/Decile/MR Bootstrap Diagnostics, Python `evaluate_rank_ic` & User Guide Scope)** · Architecture: [alfars-diag.md](../../../architecture/modules/l2/alfars-diag.md) · Governing ADR: [ADR-016](../../../decisions/ADR-016-l2-pure-compute-ex-post-diagnostics-plane-decomposition.md)

This specification defines the public contracts for the three ex-post research-evaluation modules absorbed vertically into `alfars-diag` in ADR-016 Stages 1–2 — backtest performance KPIs and drawdown (`performance`), streaming Rank IC, Newey-West HAC, and rank autocorrelation (`ic`), and quantile bucket assignment, decile geometry, Patton-Timmermann MR stationary bootstrap, role classification, and active excess (`quantile`) — together with the Stage 3 standalone Python entrypoint `alfars.evaluate_rank_ic` and user-guide scope (`docs/user-guide/diagnostics-and-tearsheet.md`).

Companion specifications:
- [core-stats-multiple-testing-and-tearsheet.md](core-stats-multiple-testing-and-tearsheet.md) — `error`, `stats`, `multiple_testing`, `tearsheet_metrics`, `verify`, `alfars.evaluate_multiple_testing`, Python surface repairs, and `diag_stats_oracle.py`.
- [legacy.md](legacy.md) — Stage 1 direct-deletion manifest, historic `alfars-risk::legacy` 100% retirement, 6-of-8 allowlist exit, workspace-wide `statrs` removal, `legacy::{factor_evidence, screen}`, and 11th 7/7 `[strict_lint_ratchet]` lockdown.

## Compliance Baseline

- **Strict Acyclic Core DAG & Peer Orthogonality (`0` Cycles)**:
  - `performance` depends strictly on `{error, stats}` (+ L0a `alfars-core`, L0b `alfars-contracts`, `serde`).
  - `ic` depends strictly on `{error, stats, multiple_testing}` (+ L0a `alfars-core`, `chrono`, `serde`).
  - `quantile` depends strictly on `{error, stats}` (+ L0a `alfars-core`, `chrono`, `serde`).
  - Strictly `performance ⊥ ic ⊥ quantile`, `{performance, ic, quantile} ⊥ tearsheet_metrics ⊥ verify`, and `0` `core → legacy` back-edges.
- **Zero L1 / Zero Sibling L2 / Zero L3 Leakage / Zero `statrs` / Zero Disk I/O**:
  - None of these three modules may import `alfars-data`, `alfars-executor`, `alfars-book`, `alfars-expr`, `alfars-mine`, `statrs`, or `std::fs`.
  - `quantile` replaces `alfars_book::tie_break_hash` with a self-contained 11-line FNV-1a/SplitMix64 hash and replaces `alfars_mine::gp::xorshift64` with a self-contained 6-line `xorshift64*` PRNG — eliminating both sibling-L2 coupling and illegal L2→L3 leakage while preserving bit-exact determinism.
- **Vertical Absorption (`Replace-Don't-Append`)**: Stage 2 absorbs **`~1,570` prod LOC** across these three modules (`~385` in `performance`, `~410` in `ic`, `~775` in `quantile`) directly out of `crates/alfars-lab/src/{t2_weights.rs, reports.rs}` and `crates/alfars-executor/src/legacy/research.rs`, deleting every original duplicate in place.
- **Zero-Debt Safety & Lint Ratchet**: `#![forbid(unsafe_code)]`, 7/7 `[strict_lint_ratchet]` (`11/21` crates — 100% L0 + L1 + L2), `0` production `.unwrap()` / `.expect()` / `todo!()` / bare `#[allow]` / `unreachable_pub`.

---

## 1. `performance` — Ex-Post Backtest KPIs, Drawdown & Excess Returns

`performance` (`crates/alfars-diag/src/performance.rs`) is the workspace's single authoritative owner of ex-post backtest KPI summarization, underwater drawdown curves, CR-068 8-metric `BacktestReport` projection computation, and benchmark excess-return KPIs.

### 1.1 Public Types & Constants

```rust
use std::collections::BTreeMap;

use alfars_contracts::trading::exec::BacktestReport;
use alfars_core::time::TradingDate;
use serde::{Deserialize, Serialize};

/// Canonical annualization basis (trading sessions per calendar year).
pub const TRADING_DAYS_PER_YEAR: f64 = 252.0;

/// Canonical ex-post backtest KPI summary (moved from `crates/alfars-lab/src/t2_weights.rs:257`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BacktestSummary {
    pub active_days: usize,
    pub total_return: f64,
    pub ann_return: f64,
    pub ann_vol: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
    pub calmar: f64,
    pub avg_daily_turnover: f64,
    pub ann_turnover: f64,
    pub holding_share: BTreeMap<String, f64>,
}

/// Annualized active/excess return, tracking error, information ratio, and cumulative
/// drawdown over a finite active-return series (`r_strategy - r_benchmark`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExcessReturnSummary {
    pub active_days: usize,
    pub excess_ann_return: f64,
    pub tracking_error: f64,
    pub info_ratio: f64,
    pub max_drawdown: f64,
}
```

### 1.2 Public Functions

```rust
/// Summarize a backtest return/NAV/turnover trajectory into canonical KPIs over the active
/// window `[warmup_days.min(n)..n]`.
///
/// Replaces all three copy-pasted KPI loops in `crates/alfars-lab/src/t2_weights.rs`:
/// `summarize_backtest_series` (`L1732`), `summarize_period_slice` (`L3653`), and
/// `summarize_compact_group` (`L3750`).
///
/// Conventions:
/// - `compound == true`: geometric total return `end_nav / start_nav - 1.0`, CAGR
///   `(1 + total)^(252 / n) - 1.0` (`-1.0` if `total <= -1.0`), multiplicative drawdown
///   `level / peak - 1.0`.
/// - `compound == false` (fixed-booksize additive): arithmetic sum `sum(r)`, linear
///   annualization `mean(r) * 252.0`, additive drawdown `(level - peak) / booksize`.
/// - `ann_vol`: sample std (`n - 1`) scaled by `sqrt(252.0)` (`0.0` if `n <= 1`).
/// - `sharpe`: `mean(r) * 252.0 / ann_vol` if `ann_vol > 1e-12`, else `0.0`.
/// - `calmar`: `ann_return / max_drawdown.abs()` if `max_drawdown.abs() > 1e-12`, else `0.0`.
/// - Returns all-zero summary with empty `holding_share` when `active_days == 0`.
#[must_use]
pub fn summarize_backtest_series(
    booksize: f64,
    warmup_days: usize,
    returns: &[f64],
    nav: &[f64],
    turnover: &[f64],
    compound: bool,
) -> BacktestSummary;

/// Compute underwater drawdown series `nav[t] / running_peak[t] - 1.0` (`<= 0.0`) from a
/// NAV curve (`0.0` whenever `running_peak <= 0.0`).
///
/// Replaces `crates/alfars-lab/src/reports.rs:241`.
#[must_use]
pub fn compute_drawdown(nav: &[f64]) -> Vec<f64>;

/// Compute the 8-metric L0b [`BacktestReport`] from a NAV curve (`nav.len() == returns.len() + 1`),
/// periodic return slice, weight schedule, annualization basis `periods_per_year`,
/// annualization convention (`arithmetic_annualize`), and trading dates.
///
/// Absorbs the ex-post KPI formula from `crates/alfars-executor/src/legacy/research.rs:581`
/// for `alfars_diag::legacy::screen::leg_projection`, allowing `alfars-diag` to exit the
/// `alfars_executor::legacy::research` quarantine allowlist completely.
///
/// Conventions (preserving CR-058 / CR-068 parity):
/// - `returns.is_empty()` => zero-initialized report with empty `dates` and `periods_per_year`.
/// - `annualized_return`: `mean(r) * ppy` if `arithmetic_annualize`, else
///   `(nav[n] / nav[0]).powf(ppy / n) - 1.0` (returns `f64::NAN` without panicking if
///   `nav.len() <= n` or `nav[0] == 0.0`).
/// - `sharpe_ratio`: population std (`1 / n`), `mean / sd * sqrt(ppy)` if `sd >= 1e-12`, else `0.0`.
/// - `max_drawdown`: non-negative peak-to-trough magnitude `max((peak - v) / peak)` in `[0, 1]`
///   (matching L0b `BacktestReport` sign convention).
/// - `turnover` & `weight_turnover`: single-sided average daily turnover `sum(|dw|) / (2 * n)`.
/// - `win_rate`: fraction of `r > 0.0`; `calmar_ratio`: `annualized / max_drawdown` if `max_drawdown > 1e-12`, else `0.0`.
#[must_use]
pub fn compute_backtest_report(
    nav: &[f64],
    returns: &[f64],
    weights: &[Vec<f64>],
    periods_per_year: f64,
    arithmetic_annualize: bool,
    dates: &[TradingDate],
) -> BacktestReport;

/// Compute annualized excess return, sample-std tracking error (`n - 1`), information ratio,
/// and cumulative additive active drawdown over a finite active-return slice `excess_returns`.
///
/// Returns `None` if fewer than `2` finite observations exist or `periods_per_year` is
/// non-finite or `<= 0.0`.
#[must_use]
pub fn summarize_excess_returns(
    excess_returns: &[f64],
    periods_per_year: f64,
) -> Option<ExcessReturnSummary>;
```

> **Layering Note on `alfars-executor::legacy::research::compute_report`**: Because Depth-3 `alfars-executor` cannot depend upward on Depth-4 `alfars-diag` (which depends on `alfars-executor::legacy::serial_matrix` inside `legacy::factor_evidence`), `alfars_executor::legacy::research::compute_report` is demoted from `pub` to `pub(super)` for `alfars-executor`'s own legacy callers (`legacy/research.rs:916,940,1990`, `legacy/portfolio_t4.rs:1415`) while `alfars-diag` owns `performance::compute_backtest_report` and exits the `"alfars_executor::legacy::research"` allowlist (`2 → 1` crate).

### 1.3 Caller-First Audit & Replaced Duplicates

| `pub` Symbol | Concrete Production Callers (`crate/file:line`) | Replaced Duplicate Sites |
|---|---|---|
| `TRADING_DAYS_PER_YEAR` | `crates/alfars-diag/src/{performance.rs, ic.rs, quantile.rs}`, `crates/alfars-lab/src/{t2_weights.rs, reports.rs:882,906,907,940}` | Local `TRADING_DAYS_PER_YEAR` constants in `t2_weights.rs` & `reports.rs` |
| `BacktestSummary`, `summarize_backtest_series` | `crates/alfars-lab/src/{t2_weights.rs:278,1850,3653,3750, reports.rs:263,343, pipeline_runner.rs:4743}` | `crates/alfars-lab/src/t2_weights.rs:257–268, 1732–1839, 3653–3747` (`summarize_period_slice` delegates & projects 9 scalar fields), `3750–3907` (`summarize_compact_group` delegates) |
| `compute_drawdown` | `crates/alfars-py/src/reports.rs:1681,1954,2134`, `crates/alfars-lab/src/reports.rs:241` (re-export / delegate) | `crates/alfars-lab/src/reports.rs:241–251` |
| `compute_backtest_report` | `crates/alfars-diag/src/legacy/screen.rs` (`leg_projection`, replacing `src/lib.rs:2010`) | Removes `alfars_executor::legacy::research::compute_report` call from `alfars-diag` |
| `ExcessReturnSummary`, `summarize_excess_returns` | `crates/alfars-lab/src/reports.rs:901–912` (`build_backtest_comparison_table_ext`) | `crates/alfars-lab/src/reports.rs:901–912` inline excess/TE/IR loop |

---

## 2. `ic` — Information Coefficient, Newey-West HAC & Rank Autocorrelation

`ic` (`crates/alfars-diag/src/ic.rs`) depends strictly on `crate::{error, stats, multiple_testing}`, L0a `alfars_core::time::{Date, TradingDate}`, `chrono`, and `serde`. It absorbs all streaming Rank IC, multi-horizon HAC, and rank autocorrelation logic from `crates/alfars-lab/src/t2_weights.rs:2706–2752, 3909–4281` and owns the core Newey-West/Bartlett HAC kernel moved out of `factor_evidence.rs:1181–1250` (with zero `statrs`).

### 2.1 Public Types

```rust
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Failure reason when centered asymptotic Newey-West/Bartlett HAC cannot be evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HacFailureReason {
    /// Fewer than `2` observations, `lag >= values.len()`, or non-finite input present.
    InsufficientObservations,
    /// Non-finite variance/tolerance internal failure.
    InvalidInput,
    /// Long-run variance fell below `-64 * (lag + 1) * f64::EPSILON * scale`.
    MaterialNegativeLongRunVariance,
    /// Computed standard error equals `0.0` (constant series).
    ZeroStandardError,
}

/// Core output of centered asymptotic Newey-West/Bartlett HAC inference.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HacInferenceResult {
    pub effect: f64,
    pub standard_error: f64,
    pub statistic: f64,
    pub observation_count: usize,
    pub raw_two_sided_p_value: f64,
}

/// Calendar-year or IS/OOS sub-slice Rank IC summary (moved from `t2_weights.rs:2706`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct YearlyRankIc {
    pub days: usize,
    pub mean_rank_ic: f64,
    pub ann_icir: f64,
    pub win_rate: f64,
}

/// Multi-horizon streaming cross-sectional Rank IC summary (moved from `t2_weights.rs:2714`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankIcSummary {
    pub horizon: usize,
    pub scored_days: usize,
    pub mean_rank_ic: f64,
    pub std_rank_ic: f64,
    pub ann_icir: f64,
    pub t_stat: f64,
    pub t_stat_hac: f64,
    pub p_value: f64,
    pub positive_ic_rate: f64,
    pub by_year: BTreeMap<String, YearlyRankIc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_summary: Option<YearlyRankIc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oos_summary: Option<YearlyRankIc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dates: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub daily_ic: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cum_ic: Option<Vec<f64>>,
}

/// Cross-sectional factor rank autocorrelation summary at primary `lag` and `lag = 1`
/// (moved from `t2_weights.rs:2738`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankAutocorrSummary {
    pub lag: usize,
    pub mean: f64,
    pub lag_1_mean: f64,
    pub scored_days: usize,
    pub lag_1_scored_days: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oos_mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_lag_1_mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oos_lag_1_mean: Option<f64>,
}
```

### 2.2 Public Functions

```rust
use alfars_core::time::{Date, TradingDate};

/// Centered asymptotic Newey-West/Bartlett HAC inference over already-measured
/// observations (`newey-west-centered.v1`, matching `sandwich::NeweyWest(..., prewhite=FALSE,
/// adjust=FALSE)`).
///
/// Uses `1 / n` autocovariance normalization, Bartlett kernel `w_k = 1 - k / (lag + 1)`,
/// scale-aware roundoff guard `tol = 64 * (lag + 1) * f64::EPSILON * scale` (clamping
/// `[-tol, 0)` to `0.0` and failing closed on `< -tol`), and
/// `multiple_testing::two_sided_normal_p(statistic)` (zero `statrs`).
pub fn hac_inference(values: &[f64], lag: usize) -> Result<HacInferenceResult, HacFailureReason>;

/// Compute IID sample-std t-statistic and small-sample DOF-adjusted (`n / (n - 1)`)
/// Newey-West/Bartlett HAC t-statistic `(t_stat, t_stat_hac)` with
/// `max_lag = horizon.saturating_sub(1).min(n - 1)`.
///
/// Replaces `crates/alfars-lab/src/t2_weights.rs:3909`. When `horizon <= 1` (`max_lag == 0`),
/// `t_stat_hac == t_stat` identically. When `n < 2` or SE `<= 1e-12`, returns `0.0`.
///
/// Visibility note (Caller-First 0-caller rule): retained private `fn` inside `ic.rs`
/// (invoked by `summarize_rank_ic_streaming` and tested internally) because all external
/// callers consume `summarize_rank_ic_streaming` or `hac_inference`.
#[must_use]
fn compute_t_stats(ics: &[f64], mean_ic: f64, std_ic: f64, horizon: usize) -> (f64, f64);

/// Summarize an IC slice (`days`, `mean_rank_ic`, `ann_icir = mean / std * sqrt(252 / horizon)`,
/// `win_rate`). Replaces `crates/alfars-lab/src/t2_weights.rs:3945`.
#[must_use]
pub fn summarize_ic_slice(vals: &[f64], horizon: usize) -> YearlyRankIc;

/// Streaming `O(N)`-buffer cross-sectional Rank IC evaluator supporting arbitrary holding
/// horizons (`horizon >= 1`), forward-VWAP (`forward_step = true`: `p[t+h]/p[t] - 1`,
/// settled at `dates[t+h]`) and close (`forward_step = false`: `p[t+h-1]/p[t-1] - 1`,
/// settled at `dates[t+h-1]`) conventions, settlement-date-aligned IS/OOS splits, calendar
/// year breakdown, IID & Bartlett HAC t-statistics, and optional daily/cumulative IC series.
///
/// Replaces `crates/alfars-lab/src/t2_weights.rs:3986–4154`.
/// Bounds-safe: returns empty `RankIcSummary` (`scored_days == 0`) instead of panicking if
/// `dates.len() < n_dates`, `values.len() < n_dates * n_assets`, `valid_mask.len() < n_dates * n_assets`,
/// or `prices.len() < n_dates * n_assets`.
#[allow(
    clippy::too_many_arguments,
    reason = "Mirrors canonical streaming panel Rank IC evaluation contract across 9 production call sites"
)]
#[must_use]
pub fn summarize_rank_ic_streaming(
    dates: &[TradingDate],
    values: &[f64],
    valid_mask: &[bool],
    prices: &[f64],
    forward_step: bool,
    horizon: usize,
    n_dates: usize,
    n_assets: usize,
    start_t: usize,
    oos_start: Option<Date>,
    return_series: bool,
) -> RankIcSummary;

/// Compute mean cross-sectional Spearman rank autocorrelation between `t - lag` and `t`
/// over active valid pairs (`>= 2` pairs per day), returning `(mean, scored_days, is_mean, oos_mean)`.
///
/// Replaces `crates/alfars-lab/src/t2_weights.rs:4156–4234`. Bounds-safe on undersized slices.
///
/// Visibility note (Caller-First 0-caller rule): retained private `fn` inside `ic.rs`
/// (invoked by `summarize_rank_autocorr` and tested internally).
#[must_use]
fn summarize_rank_autocorr_lag(
    dates: &[TradingDate],
    values: &[f64],
    valid_mask: &[bool],
    shape: (usize, usize),
    start_t: usize,
    lag: usize,
    oos_start: Option<Date>,
) -> (f64, usize, Option<f64>, Option<f64>);

/// Compute primary-lag (`rebalance_every.max(1)`) and 1-day (`lag = 1`) rank autocorrelation
/// summary (reusing primary results without redundant recomputation when `lag == 1`).
///
/// Replaces `crates/alfars-lab/src/t2_weights.rs:4237–4281`.
#[allow(
    clippy::too_many_arguments,
    reason = "Mirrors canonical rank autocorrelation summary contract from quantile backtests"
)]
#[must_use]
pub fn summarize_rank_autocorr(
    dates: &[TradingDate],
    values: &[f64],
    valid_mask: &[bool],
    n_dates: usize,
    n_assets: usize,
    start_t: usize,
    rebalance_every: usize,
    oos_start: Option<Date>,
) -> RankAutocorrSummary;
```

### 2.3 Two HAC Conventions — Explicit Non-Conflation Contract

Both HAC routines intentionally coexist with clear mathematical semantics:
1. **`ic::hac_inference(values, lag)`**: Asymptotic `1 / n` long-run variance without finite-sample DOF scaling, with `ScaleAware64Epsilon` negative-LRV fail-closed guard (`Err(HacFailureReason::MaterialNegativeLongRunVariance)`). Governs strict factor evidence (`legacy::factor_evidence::hac_inference`, `alfars-warehouse/src/diag.rs`) and `alfars.evaluate_rank_ic`'s `hac_se` / `hac_z` / `hac_p_value`.
2. **`ic::compute_t_stats(ics, mean_ic, std_ic, horizon)`**: Small-sample `n / (n - 1)` DOF-scaled Bartlett LRV clamped at `0.0` with `max_lag = horizon.saturating_sub(1).min(n - 1)`, guaranteeing `t_stat_hac == t_stat` at `horizon == 1`. Governs quantile backtest `RankIcSummary.{t_stat, t_stat_hac, p_value}` and `alfars.evaluate_rank_ic`'s `t_stat` / `t_stat_hac` / `p_value`.

### 2.4 Caller-First Audit

| `pub` Symbol | Concrete Production Callers (`crate/file:line`) |
|---|---|
| `HacFailureReason`, `HacInferenceResult`, `hac_inference` | `crates/alfars-diag/src/legacy/factor_evidence.rs` (`hac_inference` evidence wrapper → `crates/alfars-warehouse/src/diag.rs:6503,6521,7738` & `strict_factor_test`), `crates/alfars-py/src/diag.rs` (Stage 3 `evaluate_rank_ic`) |
| `YearlyRankIc`, `RankIcSummary`, `summarize_ic_slice`, `summarize_rank_ic_streaming` | `crates/alfars-lab/src/t2_weights.rs:2757–2759,2861–2863,4456,4469,4482,4584,4597,4610,5196,5209,5222`, `crates/alfars-lab/src/tearsheet.rs`, `crates/alfars-py/src/diag.rs` (Stage 3 `evaluate_rank_ic`) |
| `RankAutocorrSummary`, `summarize_rank_autocorr` | `crates/alfars-lab/src/t2_weights.rs:2864,4623,5248`, `crates/alfars-py/src/diag.rs` (Stage 3 `evaluate_rank_ic`) |

---

## 3. `quantile` — Quantile Bucketing, Decile Geometry, MR Stationary Bootstrap & Active Excess

`quantile` (`crates/alfars-diag/src/quantile.rs`) depends strictly on `crate::{error, stats}`, L0a `alfars_core::time::{Date, TradingDate}`, `chrono`, and `serde`. It absorbs Clusters 2 and 3 (`~775` prod LOC) directly from `crates/alfars-lab/src/t2_weights.rs` with zero `alfars-book`, zero `alfars-expr`, zero `alfars-mine`, and zero `performance` dependencies.

### 3.1 Self-Contained Private Deterministic Primitives

Defined privately inside `crates/alfars-diag/src/quantile.rs` (not exported; bit-identical to replaced upstream copies):
- `fn tie_break_hash(date_days: u32, symbol: &str) -> u64`: 11-line FNV-1a (`0xcbf2_9ce4_8422_2325` XOR `date_days`, prime `0x0000_0100_0000_01b3`) + SplitMix64 finalizer — bit-identical to `alfars-book/src/heuristic.rs:49–60` (eliminates `alfars-book` dependency).
- `fn splitmix64(x: u64) -> u64`: 6-line SplitMix64 state mixer (exact match to `t2_weights.rs:2875–2880`).
- `fn xorshift64(state: &mut u64) -> u64`: 6-line `xorshift64*` (`>> 12`, `<< 25`, `>> 27`, `* 0x2545F4914F6CDD1D`) — bit-identical to `alfars-mine/src/gp.rs:73–80` (severs illegal L2→L3 `alfars-mine` dependency).

### 3.2 Public Constants & Types

```rust
use serde::{Deserialize, Serialize};

/// Deterministic domain-separation tags for full/IS/OOS MR stationary bootstrap slices.
pub const MR_SLICE_TAG_FULL: u64 = 0x243f_6a88_85a3_08d3;
pub const MR_SLICE_TAG_IS: u64 = 0x1319_8a2e_0370_7344;
pub const MR_SLICE_TAG_OOS: u64 = 0xa409_3822_299f_31d0;

/// Policy when a quantile rebalance day has fewer than `groups` valid instruments (`AF-097`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantileMinObsPolicy {
    #[default]
    Raise,
    SkipDay,
}

/// Cross-sectional valid-breadth coverage across active quantile backtest sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantileCoverage {
    pub active_days: usize,
    pub valid_min: usize,
    pub valid_median: f64,
    pub valid_max: usize,
}

/// Compact 1-byte-per-cell quantile bucket assignment (`0` = unassigned, `1..=groups` = bucket)
/// plus per-day inverse bucket sizes `1.0 / sz` and carry-forward skip mask.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantileAssignment {
    pub n_dates: usize,
    pub n_assets: usize,
    pub groups: usize,
    pub start_t: usize,
    pub group_of: Vec<u8>,
    pub group_inv_size: Vec<f64>,
    pub skip_rebalance: Vec<bool>,
}

impl QuantileAssignment {
    /// Heap allocation bytes retained by `group_of` and `group_inv_size`.
    #[must_use]
    pub fn bytes(&self) -> u64;
    /// Materialize dense `n_dates * n_assets` equal-weight matrix for 0-based quantile `g`.
    #[must_use]
    pub fn materialize_group(&self, g: usize) -> Vec<f64>;
    /// Materialize dense `Q{groups} - Q1` (`+1 / -1`) long-short weight matrix.
    #[must_use]
    pub fn materialize_ls(&self) -> Vec<f64>;
    /// Materialize dense `Q1 - Q{groups}` (`+1 / -1`) reverse long-short weight matrix.
    #[must_use]
    pub fn materialize_ls_reverse(&self) -> Vec<f64>;
}

/// Threshold parameters for 7-variant decile role classification (`CR-206 D-1`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RoleThresholds {
    pub min_daily_icir: f64,
    pub min_mono: f64,
    pub min_long_share: f64,
    pub max_short_share: f64,
}

impl Default for RoleThresholds {
    fn default() -> Self {
        Self {
            min_daily_icir: 0.15,
            min_mono: 0.70,
            min_long_share: 0.48,
            max_short_share: 0.35,
        }
    }
}

impl RoleThresholds {
    /// Validate finiteness and domain bounds (`min_daily_icir >= 0`, `min_mono in (-1, 1]`,
    /// `0 <= max_short_share < min_long_share <= 1`), returning `DiagError::InvalidParameter`.
    pub fn validate(&self) -> Result<(), DiagError>;
}

/// 7-variant mutually-exclusive decile role taxonomy (`CR-206 D-1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecileRole {
    Inverted,
    Weak,
    HeadCollapse,
    Nonlinear,
    ShortScreen,
    Balanced,
    LongAlpha,
}

/// Cross-decile monotonicity, linearity, spread concentration, and MR bootstrap summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecileGeometrySummary {
    pub groups: usize,
    pub spearman_mono: f64,
    pub linearity_r2: f64,
    pub step_pos_rate: f64,
    pub spread_gross_ann: f64,
    pub top_step_gross_ann: f64,
    pub ew_decile_mean_gross_ann: f64,
    pub long_share: Option<f64>,
    pub top_gap: Option<f64>,
    pub mr_pvalue: Option<f64>,
    pub mr_studentized_pvalue: Option<f64>,
}

/// Full / IS / OOS decile geometry block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecileGeometryBlock {
    pub full: DecileGeometrySummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_summary: Option<DecileGeometrySummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oos_summary: Option<DecileGeometrySummary>,
}

/// Scalar performance summary for one quantile period slice (moved from `t2_weights.rs:2787`
/// so `build_long_only_excess` remains strictly orthogonal to `performance`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantileSliceSummary {
    pub active_days: usize,
    pub total_return: f64,
    pub ann_return: f64,
    pub ann_vol: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
    pub calmar: f64,
    pub avg_daily_turnover: f64,
    pub ann_turnover: f64,
}

/// Long-only top-decile excess performance versus the equal-weight universe benchmark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LongOnlyExcessSummary {
    pub top_leg: String,
    pub active_days: usize,
    pub top_net_ann: f64,
    pub top_gross_ann: f64,
    pub top_net_sharpe: f64,
    pub top_gross_sharpe: f64,
    pub top_avg_daily_turnover: f64,
    pub bot_net_ann: f64,
    pub bot_gross_ann: f64,
    pub ew_gross_ann: f64,
    pub excess_gross_ann: f64,
    pub excess_net_ann: f64,
    pub active_gross_ann: f64,
    pub active_gross_te: f64,
    pub active_gross_ir: f64,
    pub active_gross_max_drawdown: f64,
    pub active_net_ann: f64,
    pub active_net_te: f64,
    pub active_net_ir: f64,
    pub active_net_max_drawdown: f64,
}

/// Borrowed input bundle for optional Patton-Timmermann MR stationary bootstrap inside
/// [`compute_decile_geometry`].
#[derive(Debug, Clone, Copy)]
pub struct MrBootstrapInput<'a> {
    pub daily: &'a [&'a [f64]],
    pub reps: usize,
    pub block_len: f64,
    pub seed: u64,
    pub slice_tag: u64,
}
```

### 3.3 Public Functions

```rust
use alfars_core::time::TradingDate;

use crate::error::DiagError;

/// Partition a cross-sectional signal matrix `(n_dates x n_assets)` into `groups` (`2..=255`)
/// equal-weight quantile buckets (`Q1` = lowest score .. `Q{groups}` = highest) with
/// canonical `-0.0 -> +0.0` normalization, deterministic FNV-1a/SplitMix64 `(date, symbol)`
/// tie-breaking, `rebalance_every` carry-forward, `auto_warmup`, optional `(close, exec)`
/// priceability filtering, and [`QuantileMinObsPolicy`].
///
/// Replaces `crates/alfars-lab/src/t2_weights.rs:3330–3533`.
#[allow(
    clippy::too_many_arguments,
    reason = "Canonical quantile bucket assignment contract preserving t2_weights caller parameters"
)]
pub fn build_quantile_assignment(
    dates: &[TradingDate],
    values: &[f64],
    valid_mask: &[bool],
    symbols: &[String],
    n_dates: usize,
    n_assets: usize,
    groups: usize,
    rebalance_every: usize,
    warmup: usize,
    auto_warmup: bool,
    price_filter: Option<(&[f64], &[f64])>,
    factor_name: Option<&str>,
    min_obs_policy: QuantileMinObsPolicy,
) -> Result<(QuantileAssignment, QuantileCoverage), DiagError>;

/// Patton & Timmermann (2010) Monotonicity Relationship (MR) test via Politis & Romano
/// (1994) circular stationary bootstrap over oriented daily gross decile return slices
/// `oriented_daily[0..G][0..T]`.
///
/// Returns `(Some(mr_pvalue), mr_studentized_pvalue)` (or `(None, None)` if `reps == 0` or
/// `T < 2`). Rejects non-finite/non-positive `block_len`, `G < 2`, mismatched slice lengths,
/// or non-finite spreads with `DiagError::InvalidParameter`.
///
/// Replaces `crates/alfars-lab/src/t2_weights.rs:2911–3059` (severing `alfars_mine::gp::xorshift64`).
pub fn compute_mr_stationary_bootstrap(
    oriented_daily: &[&[f64]],
    reps: usize,
    block_len: f64,
    seed: u64,
    slice_tag: u64,
) -> Result<(Option<f64>, Option<f64>), DiagError>;

/// Compute cross-decile Spearman monotonicity, signed linearity `R^2`, positive-step rate,
/// top/bottom spread, `long_share`, `top_gap`, and optional MR bootstrap p-values.
///
/// Uses core `stats::{average_ranks, pearson_corr}` (zero duplicate `pearson_safe`).
/// Replaces `crates/alfars-lab/src/t2_weights.rs:3069–3126`.
pub fn compute_decile_geometry(
    gross_ann: &[f64],
    mr_inputs: Option<MrBootstrapInput<'_>>,
) -> Result<DecileGeometrySummary, DiagError>;

/// Classify a causally oriented factor into the 7-variant [`DecileRole`] taxonomy in strict
/// precedence order: `Inverted` → `Weak` → `HeadCollapse` → `Nonlinear` → `ShortScreen` →
/// `LongAlpha` → `Balanced`.
///
/// Replaces `crates/alfars-lab/src/t2_weights.rs:3130–3155`.
#[must_use]
pub fn classify_decile_role(
    daily_icir: f64,
    geom: &DecileGeometrySummary,
    thresholds: &RoleThresholds,
) -> DecileRole;

/// Compute `(active_ann, active_te, active_ir, active_max_drawdown)` on `top_ret[i] - ew_ret[i]`
/// using `252.0` annualization, sample-std TE (`n - 1`), and cumulative additive active
/// drawdown (`(0.0, 0.0, 0.0, 0.0)` when empty).
///
/// Replaces `crates/alfars-lab/src/t2_weights.rs:3157–3194`.
///
/// Visibility note (Caller-First 0-caller rule): retained private `fn` inside `quantile.rs`
/// (invoked by `build_long_only_excess` and tested internally).
#[must_use]
fn summarize_active_excess(top_ret: &[f64], ew_ret: &[f64]) -> (f64, f64, f64, f64);

/// Assemble a [`LongOnlyExcessSummary`] from top/bottom/equal-weight slice summaries and
/// daily return series via [`summarize_active_excess`].
///
/// Replaces `crates/alfars-lab/src/t2_weights.rs:3197–3234`.
#[allow(
    clippy::too_many_arguments,
    reason = "Direct assembly of top/bottom/EW slice summaries and daily return series"
)]
#[must_use]
pub fn build_long_only_excess(
    top_leg: String,
    top_net_slice: &QuantileSliceSummary,
    top_gross_slice: &QuantileSliceSummary,
    bot_net_slice: &QuantileSliceSummary,
    bot_gross_slice: &QuantileSliceSummary,
    ew_gross_slice: &QuantileSliceSummary,
    top_net_daily: &[f64],
    top_gross_daily: &[f64],
    ew_gross_daily: &[f64],
) -> LongOnlyExcessSummary;
```

### 3.4 Caller-First Audit

| `pub` Symbol | Concrete Production Callers (`crate/file:line`) |
|---|---|
| `MR_SLICE_TAG_FULL`, `MR_SLICE_TAG_IS`, `MR_SLICE_TAG_OOS` | `crates/alfars-lab/src/t2_weights.rs:5119,5147,5157,5385,5395` |
| `QuantileMinObsPolicy`, `QuantileCoverage`, `QuantileAssignment`, `build_quantile_assignment` | `crates/alfars-lab/src/t2_weights.rs:2682,2846,3587–3612,4718–4983`, `crates/alfars-py/src/lab_quantiles.rs` |
| `RoleThresholds`, `DecileRole`, `classify_decile_role` | `crates/alfars-lab/src/t2_weights.rs:2677,2773–2775,4385,5402,5407`, `crates/alfars-py/src/lab_quantiles.rs` |
| `DecileGeometrySummary`, `DecileGeometryBlock`, `MrBootstrapInput`, `compute_mr_stationary_bootstrap`, `compute_decile_geometry` | `crates/alfars-lab/src/t2_weights.rs:2782–2783,2852,5113,5141,5151,5379,5389` |
| `QuantileSliceSummary`, `LongOnlyExcessSummary`, `build_long_only_excess` | `crates/alfars-lab/src/t2_weights.rs:2776–2781,2812,2814,3653,5413,5424` |

---

## 4. Stage 3 Python Surface (`alfars.evaluate_rank_ic`) & User Guide Scope

### 4.1 New Standalone Pure-Compute Entrypoint: `alfars.evaluate_rank_ic`

Defined in `crates/alfars-py/src/diag.rs`, registered in `crates/alfars-py/src/lib.rs`, re-exported in `py-alfars/alfars/__init__.py` (imports + `__all__`), and typed in `py-alfars/alfars/__init__.pyi`:

```python
def evaluate_rank_ic(
    factor: Any,
    forward_returns: Any,
    *,
    lag: int = 0,
    horizon: int = 1,
    oos_start: str | Any | None = None,
    dates: Sequence[Any] | None = None,
) -> dict[str, Any]: ...
```

**Input Validation & Return Schema**:
- `factor` and `forward_returns`: matching 2D `(T, N)` or 1D `(N,)` float64 NumPy arrays or nested sequences (`T >= 1`, `N >= 2`); non-finite cells are excluded pairwise per row, and signed zeros (`-0.0` / `+0.0`) tie identically.
- Raises `ValueError` if dimensionalities or shapes mismatch, `T < 1` or `N < 2`, `lag < 0`, `horizon < 1`, `dates` length mismatches `T`, or `oos_start` is provided without `dates`.
- Computes per-row cross-sectional Spearman Rank IC via `stats::rank_ic`, slice summary (`mean_ic`, `ann_icir`, `pos_rate`) via `ic::summarize_ic_slice`, asymptotic centered Bartlett HAC (`t_stat_hac`, `hac_se`, `hac_p_value`, `hac_failure`) via `ic::hac_inference(..., lag)`, and lag-1 rank autocorrelation (`rank_autocorr_lag1` when `T >= 2`, else `NaN`) via `ic::summarize_rank_autocorr`.
- Returns a `dict[str, Any]`:
  - `daily_ic: np.ndarray[float64]` (`shape (T,)`, `NaN` on unscored days)
  - `mean_ic: float`
  - `std_ic: float` (sample std `ddof=1`, `NaN` if `scored_days < 2`)
  - `icir: float` (`mean_ic / std_ic`, `0.0` if `std_ic <= 1e-12`, `NaN` if `scored_days < 2`)
  - `ann_icir: float` (`mean_ic / std_ic * sqrt(252 / horizon)`)
  - `t_stat: float` (IID sample-std t-stat)
  - `t_stat_hac: float` (asymptotic Newey-West/Bartlett z-stat, `NaN` on failure)
  - `hac_se: float` (asymptotic Newey-West/Bartlett SE, `NaN` on failure)
  - `hac_p_value: float` (asymptotic two-sided normal p-value, `NaN` on failure)
  - `hac_failure: str | None` (`None` on success, else `HacFailureReason` variant name)
  - `scored_days: int`
  - `pos_rate: float`
  - `rank_autocorr_lag1: float`
  - Present when `oos_start` is provided: `is_summary` & `oos_summary` (`dict` with `days`, `mean_rank_ic`, `ann_icir`, `win_rate`).

### 4.2 Dedicated User Guide Scope (`docs/user-guide/diagnostics-and-tearsheet.md`)

Stage 3 authors `docs/user-guide/diagnostics-and-tearsheet.md` as the public user-facing guide for ex-post factor and strategy diagnostics, covering:
1. **Cross-Sectional Rank IC, Multi-Horizon Decay & Newey-West HAC**: using `alfars.evaluate_rank_ic`, interpreting IID vs. DOF-adjusted vs. asymptotic Bartlett HAC t-statistics, settlement-date OOS alignment, and rank autocorrelation.
2. **Multiple-Testing Governance**: using `alfars.evaluate_multiple_testing`, directional normal p-values (`"two-sided"` / `"greater"` / `"less"`), NaN-safe BH vs. BY-FDR q-values, Bailey-Lopez de Prado Deflated Sharpe Ratio (DSR), Bailey et al. CSCV Probability of Backtest Overfitting (PBO), and statistical power.
3. **Quantile & Decile Diagnostics**: quantile bucket assignment (`SkipDay` vs. `Raise`, deterministic tie-breaking), decile geometry (`spearman_mono`, `linearity_r2`, `long_share`, `top_gap`), Patton-Timmermann MR stationary bootstrap, and the 7-variant `DecileRole` taxonomy.
4. **Institutional PM Tearsheet & Causal Volatility Regimes**: `BacktestResult.{periodic_table, monthly_matrix, rolling_metrics, tearsheet}` and `BacktestComparison.{summary_table, pbo}`, risk-free rate mapping alignment, and strictly causal expanding-quantile volatility regimes (zero full-sample lookahead).
5. **Independent Numerical Verification**: cross-checking against the offline pure-NumPy `diag_stats_oracle.py` suite.
