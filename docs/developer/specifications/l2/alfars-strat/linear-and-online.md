# `alfars-strat::{linear, online}` & Stage 3 Surface Specification

> Layer: **L2 Pure-Compute Alpha Modeling Plane (`alfars-strat` Linear & Online Experts)** · Architecture: [alfars-strat.md](../../../architecture/modules/l2/alfars-strat.md) · Governing ADR: [ADR-011](../../../decisions/ADR-011-l2-pure-compute-alpha-modeling-plane-decomposition.md)

This specification defines the public contracts for the pure walk-forward penalized linear modeling module (`linear`), the strictly causal online expert aggregation module (`online`), the Stage 3 pre-release Python surface unification (`alfars-py` / `py-alfars`), and the independent pure-Python mathematical oracle (`walk_forward_oracle.py`).

## Compliance Baseline

- **Strict Acyclic Module Edges**: `linear` → `{error, preprocess}`; `online` → `{error, preprocess}` (`linear ⊥ online`).
- **Zero Physical I/O & Zero L1 Coupling**: Neither `linear` nor `online` may import `alfars-data`, `alfars-persistence`, `lightgbm3`, `ndarray`, or `crate::legacy::*`.
- **Internal Solver Encapsulation**: Low-level numerical sub-routines with zero external callers (`purged_date_tscv_splits`, `solve_ridge_gram`, `solve_cd_gram`, `project_bounded_simplex`) are demoted to `pub(crate)`.
- **Strict PIT & Truncation Invariance**: Every online expert weight update obeys the strict causal inequality `s + purge_gap <= t`, and every linear walk-forward fit obeys `train_end + effective_purge < inf_start`, guaranteeing `lab.audit_truncation(..., tol=0.0)` invariance.
- **Safety & Hygiene**: `#![forbid(unsafe_code)]`, zero production `.unwrap()` / `.expect()` / `assert!` / `unreachable!` (removing baseline `linear_wf.rs:921`'s `unreachable!`).

---

## 1. `linear` — Walk-Forward Penalized Linear Models & Prefix-Gram Engine

`linear` absorbs the walk-forward penalized regression engine (`model/linear_wf.rs`), the parallel per-date `GramStats` accumulation loop (`alfars-lab/src/strat_linear_research.rs:449-473,754-776`), and live-bar linear scoring (`alfars-lab/src/live_predict.rs:147-194`).

### 1.1 Public Types & Configuration

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LinearModelKind {
    Ols,
    Ridge,
    RidgeCv,
    Lasso,
    #[default]
    LassoCv,
    ElasticNet,
    ElasticNetCv,
    EqualWeight,
}

impl LinearModelKind {
    pub fn parse(raw: &str) -> Result<Self, StratError>;
    pub const fn as_str(self) -> &'static str;
    pub const fn is_label_free(self) -> bool;
}

#[derive(Debug, Clone, PartialEq)]
pub struct LinearWfConfig {
    pub model: LinearModelKind,
    pub alpha: Option<f64>,
    pub alphas: Option<Vec<f64>>,
    pub l1_ratio: f64,
    pub cv_folds: usize,
    pub positive: bool,
    pub fit_intercept: bool,
    pub l1_normalize: bool,
    pub feature_transform: FeatureTransformKind,
    pub impute: ImputePolicy,
    pub post_zscore: bool,
    pub purge_gap: usize,
    pub weights: Option<Vec<f64>>,
    pub min_feature_weight: Option<f64>,
    pub max_feature_weight: Option<f64>,
}

impl Default for LinearWfConfig { ... }
impl LinearWfConfig {
    pub fn validate(&self) -> Result<(), StratError>;
}
```

#### `LinearModelKind::parse` Tokens (case-insensitive, trimmed)
- `"ols"` → `Ols`
- `"ridge"` → `Ridge`
- `"ridge_cv"` → `RidgeCv`
- `"lasso"` → `Lasso`
- `"lasso_cv"` → `LassoCv`
- `"elastic_net"` | `"elasticnet"` → `ElasticNet`
- `"elastic_net_cv"` | `"elasticnet_cv"` → `ElasticNetCv`
- `"equal_weight"` | `"fixed_weights"` | `"ew"` → `EqualWeight` (`is_label_free() == true`)

#### `LinearWfConfig::validate` Rules (Returns `StratError::InvalidRequest`)
- `alpha`: if `Some(a)`, must be finite and `>= 0.0` (strictly `> 0.0` for `Lasso`/`ElasticNet` unless `0.0` falls back cleanly; non-finite or `< 0.0` rejected).
- `alphas`: if `Some(grid)`, must be non-empty with every entry finite and `>= 0.0`.
- `l1_ratio`: finite and in `[0.0, 1.0]`.
- `cv_folds`: `>= 2` when `model` is a `*_Cv` variant.
- `weights`: if `Some(w)`, every entry must be finite; only permitted on `LinearModelKind::EqualWeight` (otherwise rejected).
- `min_feature_weight` / `max_feature_weight`: must be finite; if both `Some(lo)` and `Some(hi)`, must satisfy `lo <= hi`. When either bound is set alongside `positive: true`, the effective lower bound is `lo.max(0.0)`.

### 1.2 Sufficient-Statistics Gram Structures & Window Fit Result

```rust
/// Per-date or aggregated sufficient statistics `(XᵀX, Xᵀy, Σx, Σy, Σy², n)` for O(1) window queries.
#[derive(Debug, Clone, PartialEq)]
pub struct GramStats {
    pub n_features: usize,
    pub n_obs: usize,
    pub xtx: Vec<f64>,   // length n_features * n_features (symmetric row-major)
    pub xty: Vec<f64>,   // length n_features
    pub sum_x: Vec<f64>, // length n_features
    pub sum_y: f64,
    pub sum_yy: f64,
}

impl GramStats {
    pub fn zero(n_features: usize) -> Self;
    pub fn add_row(&mut self, x: &[f64], y: f64);
    pub fn merge(&mut self, other: &Self);
    pub fn sub(&self, other: &Self) -> Self;
}

/// Prefix-sum table over daily `GramStats` supporting O(p²) range extraction for any `[start, end]`.
#[derive(Debug, Clone)]
pub struct PrefixGrams { /* opaque prefix table */ }

impl PrefixGrams {
    pub fn from_daily_grams(daily: &[GramStats]) -> Result<Self, StratError>;
    pub fn window_gram(&self, start: usize, end_inclusive: usize) -> Result<GramStats, StratError>;
    pub fn n_dates(&self) -> usize;
    pub fn n_features(&self) -> usize;
}

#[derive(Debug, Clone, PartialEq)]
pub struct LinearWindowFit {
    pub weights: Vec<f64>,
    pub intercept: f64,
    pub chosen_alpha: f64,
    pub n_train_obs: usize,
    pub used_fallback: bool,
    pub cv_loss: Option<f64>,
}
```

### 1.3 Public Functions (`linear`)

```rust
/// Fit one walk-forward linear window `[train_start, train_end]` using precomputed `PrefixGrams`.
pub fn fit_linear_window(
    prefix: &PrefixGrams,
    train_start: usize,
    train_end: usize,
    config: &LinearWfConfig,
) -> Result<LinearWindowFit, StratError>;

/// Build daily `GramStats` over `[0..n_dates]` in parallel via `rayon` (honoring caller `ThreadPool::install`).
///
/// Accumulates only cells `(t, a)` where `missing[cell].is_none()`, `label_plane[cell].is_finite()`,
/// and every feature `x[k]` in `feature_matrix` is finite.
pub fn accumulate_per_date_grams(
    feature_matrix: &[f64],
    missing: &[Option<MissingReason>],
    label_plane: &[f64],
    n_dates: usize,
    n_assets: usize,
    n_features: usize,
) -> Result<Vec<GramStats>, StratError>;

/// Score a single unlagged bar-`as_of` cross-section using fitted `(weights, intercept)`.
///
/// Applies `transform_and_impute_cs_row` per feature, evaluates `intercept + Σ w_k x_k`,
/// and optionally applies cross-sectional z-score (`ddof = 1`, `eps = 1e-12`) when `post_zscore` is true.
#[allow(clippy::too_many_arguments)]
pub fn score_linear_live_row(
    raw_features: &[&[f64]],
    mask: Option<&[bool]>,
    weights: &[f64],
    intercept: f64,
    transform: FeatureTransformKind,
    impute: ImputePolicy,
    post_zscore: bool,
) -> Result<Vec<f64>, StratError>;

/// Standardize each row of an `(n_dates × n_assets)` prediction plane in-place (`ddof = 1`, `eps = 1e-12`).
pub fn post_zscore_plane(
    values: &mut [f64],
    missing: &[Option<MissingReason>],
    n_dates: usize,
    n_assets: usize,
);
```

### 1.4 Internal Solvers Demoted to `pub(crate)` (Stage 2b)

Verified via workspace audit to have **0 external production callers** (used strictly inside `linear.rs` and unit tests):

| Demoted Symbol | Baseline Location | Internal Caller in `linear` |
|---|---|---|
| `pub(crate) fn purged_date_tscv_splits(...)` | `model/linear_wf.rs:285` | `fit_linear_window` (`RidgeCv`, `LassoCv`, `ElasticNetCv`) |
| `pub(crate) fn solve_ridge_gram(...)` | `model/linear_wf.rs:487` | `fit_linear_window` (`Ols`, `Ridge`, `RidgeCv`) |
| `pub(crate) fn solve_cd_gram(...)` | `model/linear_wf.rs:607` | `fit_linear_window` (`Lasso`, `LassoCv`, `ElasticNet`, `ElasticNetCv`, `positive` Ridge) |
| `pub(crate) fn project_bounded_simplex(...)` | `model/linear_wf.rs:766` | `fit_linear_window` (`min_feature_weight` / `max_feature_weight` simplex projection) |

> **Panic-Safety Refactor**: The baseline `unreachable!("handled above as label-free")` arm inside `fit_linear_window` (`linear_wf.rs:921`) MUST be eliminated by handling `LinearModelKind::EqualWeight` explicitly inside the exhaustive `match config.model` dispatch.

### 1.5 Numerical Edge-Case Truth Table (`fit_linear_window`)

| Edge Case | Deterministic Behavior | `used_fallback` |
|---|---|---|
| `EqualWeight` with `weights: None` | Uniform weights `1.0 / p` for each feature; `intercept = 0.0`, `chosen_alpha = 0.0`, `n_train_obs = 0`, `cv_loss = None` (no label access). | `false` |
| `EqualWeight` with `weights: Some(w)` | Validates `w.len() == p`, applies optional `l1_normalize` (if `Σ|w_k| > 1e-12`), `intercept = 0.0`. | `false` |
| Zero valid training observations (`n_obs == 0`) or all-`NaN` window | Returns zero weight vector `vec![0.0; p]`, `intercept = 0.0`, `n_train_obs = 0` (no panic, no NaN weights). | `true` |
| Constant target (`Var(y) <= 1e-18` after centering) | Weights converge to `0.0` (or bounded projection if simplex active); `intercept = mean(y)` when `fit_intercept == true` else `0.0`. | `false` |
| Collinear / rank-deficient `XᵀX` in `Ols` / `Ridge` (`alpha == 0`) | Cholesky factorization fails cleanly → automatic pseudoinverse SVD fallback (`faer` thin SVD truncating singular values `< 1e-12 * s_max`); returns `StratError::FitInput` only if SVD itself fails. | `true` |
| `positive: true` with `Ols`/`Ridge`/`RidgeCv` | Routes through non-negative coordinate descent (`solve_cd_gram` with `l1 = 0`, `positive = true`) so every weight satisfies `w_k >= 0.0`. | `false` |
| `min_feature_weight` / `max_feature_weight` set (`bounded_simplex`) | Projects weight vector onto `{ w : Σ w_k = 1, lo <= w_k <= hi }` via `project_bounded_simplex` (`lo * p <= 1 <= hi * p` validated; infeasible bounds return `StratError::InvalidRequest`). | `false` |
| `l1_normalize: true` | When `Σ |w_k| > 1e-12`, rescales `w_k ← w_k / Σ |w_k|`; when `Σ |w_k| <= 1e-12`, leaves weights at `0.0` (never divides by zero). | unchanged |
| `fit_intercept: true` | Centers `XᵀX` and `Xᵀy` via `XᵀX - n · μ_x μ_xᵀ` and `Xᵀy - n · μ_x μ_y` before solving, then recovers `intercept = μ_y - μ_xᵀ w`. | unchanged |
| Purged TSCV yields `< 2` valid folds (`train_end - train_start` too short for `purge_gap`) | Falls back to default/median grid `alpha` fitted on the full window `[train_start, train_end]`, setting `cv_loss = None` and `used_fallback = true`. | `true` |

### 1.6 Concrete Production Callers (`linear`)

| Symbol | Concrete Production Callers |
|---|---|
| `LinearModelKind` (`parse`, `as_str`, `is_label_free`) | `alfars-lab/src/strat_linear_research.rs:148,370,636,680`, `alfars-lab/src/pipeline_runner.rs:2462,2508`, `alfars-py/src/ns/strat.rs:802,989` |
| `LinearWfConfig` | `alfars-lab/src/strat_linear_research.rs:169,365,672`, `alfars-lab/src/pipeline_runner.rs:2515` |
| `GramStats` & `PrefixGrams` | `alfars-lab/src/strat_linear_research.rs:475,778` |
| `LinearWindowFit` & `fit_linear_window` | `alfars-lab/src/strat_linear_research.rs:489,779` |
| `accumulate_per_date_grams` | `alfars-lab/src/strat_linear_research.rs:449,754` |
| `score_linear_live_row` | `alfars-lab/src/strat_linear_research.rs:682,781`, `alfars-lab/src/pipeline_runner.rs:2501` |
| `post_zscore_plane` | `alfars-lab/src/strat_linear_research.rs:574`, `alfars-lab/src/strat_lgbm_research.rs:1156` |

---

## 2. `online` — Strictly Causal Online Expert Aggregation

`online` implements online regret-minimizing expert combination (`FixedShare`, `DiscountedMwu`) and absorbs enum parsing, summary statistics (`OnlineExpertSummary`), expert plane assembly (`build_expert_planes`), and live-bar online scoring (`score_online_expert_live_row`) from `alfars-lab/src/{strat_online_research.rs, live_predict.rs}`.

### 2.1 Public Types & Configuration

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnlineExpertMethod {
    #[default]
    FixedShare,
    DiscountedMwu,
}

impl OnlineExpertMethod {
    pub fn parse(raw: &str) -> Result<Self, StratError>;
    pub const fn as_str(self) -> &'static str;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnlineLossKind {
    #[default]
    RankIc,
}

impl OnlineLossKind {
    pub fn parse(raw: &str) -> Result<Self, StratError>;
    pub const fn as_str(self) -> &'static str;
}

#[derive(Debug, Clone, PartialEq)]
pub struct OnlineExpertConfig {
    pub method: OnlineExpertMethod,
    pub eta: f64,
    pub alpha_share: f64,
    pub discount: f64,
    pub loss: OnlineLossKind,
    pub purge_gap: usize,
    pub min_obs: usize,
    pub post_zscore: bool,
}

impl Default for OnlineExpertConfig { ... }
impl OnlineExpertConfig {
    pub fn validate(&self) -> Result<(), StratError>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct OnlineExpertOutput {
    pub scores: Vec<f64>,   // n_dates * n_assets (row-major)
    pub weights: Vec<f64>,  // n_dates * n_experts (row-major)
    pub n_eff: Vec<f64>,    // n_dates (`1 / Σ_k w_{t,k}^2`)
    pub n_updates: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OnlineExpertSummary {
    pub final_weights: Vec<f64>,
    pub mean_n_eff: f64,
    pub min_n_eff: f64,
    pub weight_turnover: f64,
}

impl OnlineExpertOutput {
    /// Summarize weights, effective expert count, and average 1-way weight turnover across `[score_start, score_end]`.
    pub fn summarize(
        &self,
        n_experts: usize,
        score_start: usize,
        score_end: usize,
    ) -> Result<OnlineExpertSummary, StratError>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct LiveOnlineExpertOutcome {
    pub scores: Vec<f64>,
    pub weights: Vec<f64>,
    pub n_eff: f64,
    pub n_updates: usize,
}
```

#### Canonical Parsing & Validation Rules (`StratError::InvalidRequest`)
- `OnlineExpertMethod::parse` (case-insensitive, trimmed): `"fixed_share"` | `"fixedshare"` → `FixedShare`; `"discounted_mwu"` | `"dmwu"` | `"mwu"` → `DiscountedMwu`.
- `OnlineLossKind::parse` (case-insensitive, trimmed): `"rank_ic"` | `"spearman"` → `RankIc`.
- `OnlineExpertConfig::validate`:
  - `eta`: finite and `> 0.0`.
  - `alpha_share`: finite and in `[0.0, 1.0]`.
  - `discount`: finite and in `(0.0, 1.0]`.
  - `purge_gap`: `>= 1` (zero purge gap is unconditionally rejected to prevent same-day look-ahead).
  - `min_obs`: `>= 2` (minimum finite `(expert, label)` pairs required to compute cross-sectional Spearman rank IC).

### 2.2 Public Functions (`online`)

```rust
/// Assemble cross-sectionally transformed dense expert planes and combined active mask
/// from zero-copy `FactorPanelView` inputs over the leading `run_dates` sessions.
pub fn build_expert_planes(
    panels: &[FactorPanelView<'_>],
    resolved_mask: Option<&[bool]>,
    run_dates: usize,
    transform: FeatureTransformKind,
) -> Result<(Vec<Vec<f64>>, Vec<bool>, Vec<Option<MissingReason>>), StratError>;

/// Run strictly causal online expert aggregation over `[start_idx, n_dates)`.
pub fn run_online_expert(
    experts: &[&[f64]],
    labels: &[f64],
    mask: Option<&[bool]>,
    n_dates: usize,
    n_assets: usize,
    start_idx: usize,
    config: &OnlineExpertConfig,
) -> Result<OnlineExpertOutput, StratError>;

/// Compute strictly causal PIT expert weights `(weights, n_eff, n_updates)` active for execution session `as_of_idx`.
#[allow(clippy::too_many_arguments)]
pub fn live_weights_as_of(
    experts: &[&[f64]],
    labels: &[f64],
    mask: Option<&[bool]>,
    n_dates: usize,
    n_assets: usize,
    start_idx: usize,
    as_of_idx: usize,
    config: &OnlineExpertConfig,
) -> Result<(Vec<f64>, f64, usize), StratError>;

/// Score a single cross-section using causal expert weights `weights` (renormalizing over finite experts per asset).
pub fn predict_online_live_row(
    expert_rows: &[&[f64]],
    weights: &[f64],
    mask: Option<&[bool]>,
    post_zscore: bool,
) -> Result<Vec<f64>, StratError>;

/// Unified live-bar online expert inference: computes causal weights for execution session `t_exec_idx`,
/// transforms `raw_live_expert_rows` with `live_transform` (Drop imputation), and scores the cross-section.
#[allow(clippy::too_many_arguments)]
pub fn score_online_expert_live_row(
    hist_experts: &[&[f64]],
    hist_labels: &[f64],
    hist_mask: Option<&[bool]>,
    n_hist_dates: usize,
    n_assets: usize,
    start_idx: usize,
    t_exec_idx: usize,
    raw_live_expert_rows: &[&[f64]],
    live_mask: Option<&[bool]>,
    live_transform: FeatureTransformKind,
    config: &OnlineExpertConfig,
) -> Result<LiveOnlineExpertOutcome, StratError>;
```

> **Replace-Don't-Append Call-Site Alignment**: In the baseline codebase, `alfars-lab/src/live_predict.rs:198-338` defined a zero-caller `score_online_expert_live_row` that duplicated `alfars-lab/src/strat_online_research.rs:775-808` (which is called by `pipeline_runner.rs:2699`). During ADR-011 Stage 2c, `live_predict.rs:198-338` is deleted and `strat_online_research.rs:775-808` delegates directly to `alfars_strat::online::score_online_expert_live_row` (passing pre-transformed `hist_experts` from `build_expert_planes` and `t_exec_idx = as_of_idx + 1`), eliminating double transformation of historical planes and uniting the live/pseudo-prod execution path.

### 2.3 Strict Causal Inequality & Truncation-Audit Invariance

1. **Strict Causal Update Rule**:
   - At any decision date `t ∈ [start_idx, n_dates)`, expert weights `w_t` may incorporate feedback ONLY from past signal dates `s` satisfying:
     ```text
     start_idx <= s   AND   s + purge_gap <= t
     ```
   - When evaluating a forward label with horizon `H` (`evaluated_label.required_purge_sessions = H`), L3 `alfars-lab` enforces `purge_gap >= H + 1 >= 1` (rejecting smaller user overrides with `LabError::Lookahead`). Thus every realized feedback pair `(expert[s], label[s])` used to update `w_t` has strictly settled before bar `t` begins.
2. **Online Weight Update Equations**:
   - Initialization: `w_0 = (1/K, ..., 1/K)` on the `K`-simplex.
   - Realized loss at matured date `s`: for each expert `k`, `ic_{s,k} = SpearmanRankIC(expert_k[s], label[s])` over active cells where both are finite (if count `< min_obs` or either vector has zero variance, expert `k` receives neutral `ic_{s,k} = 0.0`, i.e., `loss_{s,k} = 0.5`). Bounded loss `ℓ_{s,k} = (1 - ic_{s,k}) / 2 ∈ [0, 1]`. If **no** expert meets `min_obs` on date `s`, the date is skipped (`n_updates` is not incremented and weights are unchanged).
   - `FixedShare`:
     - Multiplicative update: `v_k = w_k · exp(-η · ℓ_{s,k})`, normalized `ṽ_k = v_k / Σ_j v_j` (log-sum-exp stabilized).
     - Mixing step: `w'_k = (1 - α_share) · ṽ_k + (α_share / K)`.
   - `DiscountedMwu`:
     - Cumulative discounted loss: `L_k ← discount · L_k + ℓ_{s,k}`.
     - Softmax weight: `w'_k = exp(-η · L_k) / Σ_j exp(-η · L_j)` (max-shifted for numerical stability).
3. **Batch vs. Live Bit-Parity & Truncation Invariance**:
   - For every date `t` and execution session `t_exec = as_of_idx + 1`:
     - `live_weights_as_of(..., t)` produces **bit-for-bit identical** `(w_t, n_eff_t)` to `run_online_expert(...)` row `t`.
     - `predict_online_live_row(expert_rows_at_t, w_t, mask_t, post_zscore)` produces **bit-for-bit identical** scores to `run_online_expert(...)` row `t`.
   - Truncating any input series at date `T` leaves all outputs for dates `t <= T` **bit-for-bit invariant** (`lab.audit_truncation(..., tol=0.0)`).

### 2.4 Concrete Production Callers (`online`)

| Symbol | Concrete Production Callers |
|---|---|
| `OnlineExpertMethod` (`parse`, `as_str`) | `alfars-lab/src/strat_online_research.rs:620`, `alfars-lab/src/pipeline_runner.rs:535,2651,6600`, `alfars-py/src/ns/strat.rs:1111` |
| `OnlineLossKind` (`parse`, `as_str`) | `alfars-lab/src/strat_online_research.rs:624`, `alfars-lab/src/pipeline_runner.rs:536,2652,6601`, `alfars-py/src/ns/strat.rs:1112` |
| `OnlineExpertConfig` | `alfars-lab/src/strat_online_research.rs:100,470,751` |
| `OnlineExpertOutput` & `summarize` / `OnlineExpertSummary` | `alfars-lab/src/strat_online_research.rs:491,563-618` |
| `build_expert_planes` | `alfars-lab/src/strat_online_research.rs:473,756` |
| `run_online_expert` | `alfars-lab/src/strat_online_research.rs:491` |
| `live_weights_as_of` & `predict_online_live_row` | `alfars-strat/src/online.rs` (`score_online_expert_live_row`), `alfars-strat/tests/online_expert_tests.rs:208,225` |
| `LiveOnlineExpertOutcome` & `score_online_expert_live_row` | `alfars-lab/src/strat_online_research.rs:775-808` (called by `alfars-lab/src/pipeline_runner.rs:2699`) |

---

## 3. Stage 3 — Pre-Release Python Surface Unification & Independent Oracle

### 3.1 Three-Place Python Surface Unification Contract

Every Python-exposed symbol change MUST stay synchronized across all three places (`crates/alfars-py/src/`, `py-alfars/alfars/__init__.py`, `py-alfars/alfars/__init__.pyi`):

| Surface Item | Baseline Defect | Target Contract (Stage 3) | Files Updated |
|---|---|---|---|
| `OnlineExpertResult.dates` & `.date_strs` | `dates` returns `list[str]` (ISO strings) while `StratPreview`, `StratLinearResearch`, and `StratLgbmResearch` return `list[int]` (epoch days) + `.date_strs -> list[str]`. | Change `OnlineExpertResult.dates` to `Vec<u64>` (`TradingDate::days()`) and add `#[getter] fn date_strs(&self) -> Vec<String>` (`fmt_trading_day`). | `crates/alfars-py/src/ns/strat.rs:223`, `py-alfars/alfars/__init__.pyi:4195` |
| `LinearSpec.fingerprint` | Missing getter on `LinearSpec`, whereas `LgbmSpec.fingerprint` (`pipeline.rs:954`) and `OnlineExpertSpec.fingerprint` (`pipeline.rs:1226`) expose deterministic 16-char canonical SHA-256 prefixes. | Add `pub fn fingerprint(&self) -> String` on `alfars_lab::pipeline::LinearSpec` (`canonical_sha256_prefix16(&self.to_json_value())`), expose `#[getter] fn fingerprint(&self) -> String` on `PyLinearSpec`, and annotate in `.pyi`. | `crates/alfars-lab/src/pipeline.rs:182`, `crates/alfars-py/src/pipeline.rs:590`, `py-alfars/alfars/__init__.pyi:4094` |
| `StratPreview.to_factor` | Accepts unused `include_fitted: bool = False` keyword argument (`let _ = include_fitted;`) creating misleading parity with fitted walk-forward results. | Remove `include_fitted` parameter from `PyStratPreview::to_factor(name=None)` (matching `OnlineExpertResult.to_factor(name=None)`). | `crates/alfars-py/src/strat.rs:1369-1371`, `py-alfars/alfars/__init__.pyi:2377` |
| `OnlineExpertResult` signal extraction | `ns/opt.rs:470,791,802` already accepts `PyOnlineExpertResult`, but `conversions.rs::extract_signal_matrix` (`:1288-1406`), `conversions.rs::extract_strat_factor_records` (`:916-954`), and `lab_backtest.rs` (`:1090-1098`) reject it with `TypeError`. | Add `PyOnlineExpertResult` extraction arms to `extract_signal_matrix`, `extract_strat_factor_records`, and `lab_backtest.rs` (using `online.inner.to_factor_record(...)` / direct plane extraction) so `OnlineExpertResult` works seamlessly everywhere `StratLinearResearch` / `StratLgbmResearch` / `StratPreview` do. | `crates/alfars-py/src/conversions.rs:916,1288`, `crates/alfars-py/src/lab_backtest.rs:1090` |
| `.pyi` type-union parity | `Pipeline.models` (`__init__.pyi:4269`) omits `OnlineExpertSpec`; `OptNS.{backtest, optimize}` (`__init__.pyi:1956,2031`) and `StratNS.{research_lgbm, research_online, research_linear, preview}` (`__init__.pyi:1837-1938`) omit `OnlineExpertResult`. | Add `| OnlineExpertSpec` to `Pipeline.models` return annotation; add `| OnlineExpertResult` to `OptNS.backtest`, `OptNS.optimize`, and `StratNS.{research_lgbm, research_online, research_linear, preview}` unions. | `py-alfars/alfars/__init__.pyi:1837-2038,4269` |

### 3.2 Independent Pure-Python Mathematical Oracle (`walk_forward_oracle.py`)

Location: `py-alfars/tests/oracles/walk_forward_oracle.py` (paired with pytest gate in `py-alfars/tests/test_human_oracles.py` or `test_walk_forward_oracle.py`).

- **Strict Oracle Independence**: Pure NumPy/SciPy implementation with **zero imports from `alfars`**. All fixtures are explicitly labeled synthetic deterministic datasets (`np.random.default_rng(...)`) — never presented as live market evidence.
- **Verification Tracks & Mandatory Tolerances**:

| Verification Track | Independent Reference Implementation | Required Tolerance & Mask Parity |
|---|---|---|
| 1. Walk-Forward Schedule & Purge Gap | Pure-Python index arithmetic for `Expanding`/`Rolling` and `AnchoredCadence`/`FixedFitWindow`/`LatestExpanding`, verifying `train_end + effective_purge < inf_start` and `t_exec = as_of + 1`. | **Exact integer equality** (`tol = 0`) on every window boundary. |
| 2. Walk-Forward Linear Models (`Ols`, `Ridge`, `Lasso`, `ElasticNet`, `positive`, `bounded_simplex`, `post_zscore`) | Independent NumPy normal equations / `scipy.linalg.lstsq` / pure coordinate descent & Duchi simplex projection over explicit `(train_start..=train_end)` slices (no prefix-Gram shortcut, independently auditing prefix-Gram cancellation). | Exact `np.isfinite` NaN-mask agreement; `max_abs_err <= 1e-10` (`Ols`/`Ridge` weights & scores), `max_abs_err <= 1e-6` (`Lasso`/`ElasticNet`/simplex weights & scores). |
| 3. Online Experts (`FixedShare`, `DiscountedMwu`, `RankIc`) | Pure NumPy/SciPy `scipy.stats.spearmanr` causal loop enforcing `s + purge_gap <= t`, log-sum-exp update, and `1 / Σ w_k²` effective count. | Exact `np.isfinite` NaN-mask & `n_updates` equality; `max_abs_err <= 1e-12` on daily `weights`, `n_eff`, and `values`; **exact `tol = 0.0`** under `lab.audit_truncation(...)`. |
| 4. Preprocessing & Preview Blending (`cs_rank`, `cs_zscore`, `cs_rank_gauss`, `Renormalize`/`Zero`/`Drop`) | Independent `scipy.stats.rankdata(method="average")` + `scipy.stats.norm.ppf` + weighted blend over masked synthetic panels with injected `NaN`s, ties, and singletons. | Exact `np.isfinite` NaN-mask agreement; `max_abs_err <= 1e-12` across all 4 transforms and all 3 missing policies. |

---

## 4. Future Extensions (Do Not Implement Yet)

- **Additional Online Loss Functions** (e.g., `SignedReturn`, `HuberIC`, `TurnoverPenalizedIC`): Deferred until a concrete research workflow demands non-`RankIc` online losses.
- **Per-Window Sample Weighting (Exponential Decay)**: Time-decay weighting inside `GramStats` is deferred because `PrefixGrams` relies on additive O(1) prefix subtraction (`prefix[end+1] - prefix[start]`), which requires a separate exponentially discounted recurrence if needed later.
