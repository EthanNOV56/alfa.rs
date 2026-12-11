# `alfars-risk::styles` & Stage 3 Surface Specification

> Layer: **L2 Pure-Compute Risk Modeling Plane (`alfars-risk::styles` + L4 Python Surface & Offline Oracle)** · Architecture: [alfars-risk.md](../../../architecture/modules/l2/alfars-risk.md) · Governing ADR: [ADR-012](../../../decisions/ADR-012-l2-pure-compute-risk-modeling-plane-decomposition.md)

This specification defines the public contracts for the cross-sectional style-factor modeling domain (`styles::{preprocess, descriptors, pure_portfolios}`), the generalized descriptor- and timezone-configurable style engine with its built-in **`AsiaBarra7`** preset, the dynamic $K$-factor WLS-SVD pure-style portfolio solver, the resolution of the broken `pinning_reference` cross-crate test seam, and the ADR-012 Stage 3 Python surface and independent pure-NumPy oracle contracts.

## Compliance Baseline

- **Strict Acyclic Peer Isolation**: `styles` (`crates/alfars-risk/src/styles.rs` + `styles/{preprocess, descriptors, pure_portfolios}.rs`) depends strictly on `crate::error::RiskError`, L0a `alfars-core` (`Timestamp`, `TradingDate`, `MarketTz`, `Sha256Sink`, `canonical_json_to_vec`, `Sha256Hex`, `provenance`), L0b `alfars-contracts` (`DailyStyleInputView`, `DailyStyleObservationsView`, `DailyStyleProjectionView`, `IndustryMembershipView`, `MissingReason`), `nalgebra`, and `serde`. `styles ⊥ cov`, `styles ⊥ spectral`, `styles ⊥ attribution`, and zero `core → legacy` back-edges.
- **Complete Zero-L1 Exit**: Zero `alfars-data` production or dev dependencies; all 18 private-lake `--lib` tests are replaced with deterministic offline synthetic L0 `data_views` test doubles.
- **Single-Source Cross-Sectional Preprocessing**: `styles::preprocess` owns the single authoritative winsorize + `ddof = 1` z-score primitive consumed by both `style_exposures` and `styles::descriptors` (eliminating the duplicate winsorize/z-score loop in baseline `daily_styles.rs:781-838`).
- **Multi-Market Generality with Backwards-Compatible `AsiaBarra7` Preset**: Zero hardcoded `const K: usize = 7`, zero hardcoded `NAMES: [&str; 7]`, and zero hardcoded `MarketTz::AsiaShanghai` inside `styles` core; existing serialized declarations deserialize identically to `AsiaBarra7` via `#[serde(default)]`.
- **Safety & Hygiene**: `#![forbid(unsafe_code)]`, 7/7 `[strict_lint_ratchet]`, zero production `.unwrap()` / `.expect()` (eliminating baseline `pure_styles.rs:392`), zero `#[cfg(test)]` cross-crate re-exports, Rust 2024 module layout (`0` `mod.rs`, `0` `pub use *`, `0` `#[path]`).

---

## 1. `styles::preprocess` — Unified CS Winsorization & Standardization

`styles::preprocess` (`crates/alfars-risk/src/styles/preprocess.rs`) owns the shared cross-sectional winsorize + `ddof = 1` standardization kernel, the declarative preprocessing config, and the sealed `StyleExposureInput` / `StyleExposureView` carriers.

### 1.1 Internal Shared CS Kernel (`pub(crate)`)

To eliminate duplication between `style_exposures` (`style_neutral_risk.rs:1188-1234`) and `daily_styles_impl` (`daily_styles.rs:781-838`) without introducing 0-caller public symbols, `styles::preprocess` exposes the shared transformation primitive at `pub(crate)` visibility:

```rust
/// Exact serializable per-column winsorization & z-score parameters
/// (preserves exact field order of baseline `StyleTransform` for bit-exact fingerprints).
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct CrossSectionTransform {
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub mean: f64,
    pub std: f64,
}

/// Compute order-statistic winsorization bounds `(ordered[floor(q*(m-1))], ordered[ceil((1-q)*(m-1))])`
/// over finite values using `f64::total_cmp`. Returns `None` if `values` is empty.
pub(crate) fn winsorize_bounds(values: &[f64], quantile: f64) -> Option<(f64, f64)>;

/// Compute sample mean and `ddof = 1` sample standard deviation over finite values.
/// Returns `None` if `values.len() < 2`, either moment is non-finite, or `std <= 0.0`.
pub(crate) fn mean_std_ddof1(values: &[f64]) -> Option<(f64, f64)>;

/// Fit optional quantile winsorization bounds and `ddof = 1` z-score parameters on a population slice
/// (used by `styles::descriptors` when normalizing full axes against an `eligible_rows` population).
pub(crate) fn fit_winsorize_and_standardize(
    population_values: &[f64],
    winsorize_quantile: Option<f64>,
) -> Option<CrossSectionTransform>;

/// Apply optional quantile winsorization and optional `ddof = 1` standardization in place
/// over an active slice (used by `styles::preprocess::style_exposures`).
pub(crate) fn winsorize_and_standardize_in_place(
    values: &mut [f64],
    winsorize_quantile: Option<f64>,
    standardize: bool,
) -> Result<(), RiskError>;
```

- **Exact Order-Statistic Quantile Semantics**: For sorted finite slice `ordered` of length $m \ge 1$ (`ordered.sort_by(f64::total_cmp)`), `last = m - 1`, `lo = ordered[(q * last as f64).floor() as usize]`, `hi = ordered[((1.0 - q) * last as f64).ceil() as usize]`; every value is clamped to `[lo, hi]` prior to `ddof = 1` mean/std estimation.

### 1.2 Public Types & Stateless `style_exposures`

```rust
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExposurePreprocessDeclaration {
    pub winsorize_quantile: Option<f64>,
    pub standardize: bool,
}

impl ExposurePreprocessDeclaration {
    /// Reject non-finite `winsorize_quantile` or values outside the strictly open interval `(0.0, 0.5)`.
    pub fn validate(&self) -> Result<(), RiskError>;
}

/// Sealed raw style exposure input bound to exact upstream factor release fingerprints.
#[derive(Debug, Clone, PartialEq)]
pub struct StyleExposureInput { /* private fields */ }

impl StyleExposureInput {
    pub fn from_owner_values(
        at: TradingDate,
        asset_keys: Vec<u64>,
        names: Vec<String>,
        row_major_values: Vec<f64>,
        participation: Vec<bool>,
        source_fingerprints: Vec<String>,
        preprocessing: Vec<ExposurePreprocessDeclaration>,
    ) -> Result<Self, RiskError>;
}

/// Sealed preprocessed `(n_assets × n_styles)` style exposure view.
/// Note: baseline dead getter `input_fingerprint()` is deleted (0 external callers).
#[derive(Debug, Clone, PartialEq)]
pub struct StyleExposureView { /* private fields */ }

impl StyleExposureView {
    pub fn at(&self) -> TradingDate;
    pub fn asset_keys(&self) -> &[u64];
    pub fn names(&self) -> &[String];
    pub fn values(&self) -> &[f64];
    pub fn preprocessing(&self) -> &[ExposurePreprocessDeclaration];
    pub fn source_fingerprints(&self) -> &[String];
    pub fn fingerprint(&self) -> &str;
}

/// Preprocess a sealed `StyleExposureInput` at `at` (projected to civil date via `market_tz`),
/// replacing `RiskService::style_exposures`.
pub fn style_exposures(
    input: StyleExposureInput,
    at: Timestamp,
    market_tz: MarketTz,
) -> Result<StyleExposureView, RiskError>;
```

#### Behavioral Contract & Failure Modes
- **`StyleExposureInput::from_owner_values`**:
  - Rejects `asset_keys.len() * names.len()` overflow, empty `asset_keys` or `names`, mismatched `row_major_values`/`participation`/`source_fingerprints`/`preprocessing` lengths.
  - Requires strictly increasing `asset_keys`, non-empty duplicate-free `names`, 64-char ASCII hex `source_fingerprints`, every `participation` entry `true`, every active cell finite, and every `preprocessing[k].validate()` passing.
  - Computes L0a `Sha256Sink` digest with domain `b"alfars.opt-style-input\0"` (see [cov-and-masked.md §5](cov-and-masked.md#5-l0a-canonical-hashing-contract)).
- **`style_exposures(input, at, market_tz)`**:
  - Projects `requested_day = at.trading_date_in(market_tz)?` (eliminating hardcoded `MarketTz::AsiaShanghai` from `styles::preprocess`); rejects `input.at != requested_day` with `RiskError::InvalidInput`.
  - Applies `winsorize_and_standardize_in_place` to each column `0..k`. When `standardize == true`, rejects `< 2` active cells or zero/non-finite standard deviation with `RiskError::InvalidInput`.
  - Computes output fingerprint with L0a `Sha256Sink` over domain `b"alfars.opt-style-view\0"`, `input.fingerprint`, and `output` `f64::to_bits().to_be_bytes()`.
- **Concrete Production Callers (`styles::preprocess`)**:
  - `ExposurePreprocessDeclaration` (`validate`): `crates/alfars-book/src/benchmark_neutral_qp.rs:16,87,163-171`, `crates/alfars-lab/src/opt_run.rs:1748`, `crates/alfars-py/src/opt.rs:22,30-42`, `crates/alfars-risk/src/styles/descriptors.rs` (`exposures_for_rows`)
  - `StyleExposureInput::from_owner_values`: `crates/alfars-lab/src/opt_run.rs:20,1732`, `crates/alfars-risk/src/styles/descriptors.rs` (`exposures_for_rows`)
  - `StyleExposureView` getters:
    - `at`: `crates/alfars-book/src/controls.rs:179`
    - `asset_keys`: `crates/alfars-book/src/controls.rs:154,157,159`, `crates/alfars-book/src/benchmark_neutral_qp.rs:1083`, `crates/alfars-lab/src/controlled_opt_stream.rs:518`
    - `names`: `crates/alfars-book/src/controls.rs:140,163,274,288,453,799,828`, `crates/alfars-book/src/controls_compact.rs:70,106`, `crates/alfars-book/src/benchmark_neutral_qp.rs:1109,1126,1150`
    - `values`: `crates/alfars-book/src/controls.rs:163,164,554,596,597,837`, `crates/alfars-book/src/controls_compact.rs:94`, `crates/alfars-book/src/benchmark_neutral_qp.rs:1091`
    - `preprocessing`: `crates/alfars-book/src/controls.rs:1383` (test)
    - `source_fingerprints`: `crates/alfars-book/src/controls.rs:290`, `crates/alfars-book/src/controls_compact.rs:108`
    - `fingerprint`: `crates/alfars-book/src/benchmark_neutral_qp.rs:1434`, `crates/alfars-lab/src/opt_run.rs:1423,1452`
  - `style_exposures`: `crates/alfars-lab/src/opt_run.rs:1753` (passes `MarketTz::AsiaShanghai`; keeps `"style_exposures"` name checked by `opt_run.rs:2791`), `crates/alfars-risk/src/styles/descriptors.rs` (`exposures_for_rows`, passing `self.declaration.market_tz`)

---

## 2. `styles::descriptors` — Generalized Configurable Style Engine & `AsiaBarra7` Preset

`styles::descriptors` (`crates/alfars-risk/src/styles/descriptors.rs`) decouples daily cross-sectional style-factor computation from any hardcoded factor count (`K = 7`) or market timezone (`AsiaShanghai`), packaging the existing 7-factor A-share Barra specification as an explicit built-in preset (`StyleModelPreset::AsiaBarra7`).

### 2.1 `StyleDescriptorKind` & `StyleModelPreset`

```rust
/// Supported cross-sectional daily risk style descriptors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StyleDescriptorKind {
    Size,
    NonlinearSize,
    Beta,
    Momentum,
    ResidualVolatility,
    Liquidity,
    BookToPrice,
}

impl StyleDescriptorKind {
    /// Canonical lowercase snake_case name (`"size"`, `"nonlinear_size"`, `"beta"`,
    /// `"momentum"`, `"residual_volatility"`, `"liquidity"`, `"book_to_price"`).
    pub const fn as_str(self) -> &'static str;

    /// Case-insensitive trimmed parse of canonical descriptor names.
    pub fn parse(raw: &str) -> Result<Self, RiskError>;
}

/// Built-in market-specific style-model presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StyleModelPreset {
    /// Standard 7-factor A-share Barra slate:
    /// `[Size, NonlinearSize, Beta, Momentum, ResidualVolatility, Liquidity, BookToPrice]`
    /// anchored to `MarketTz::AsiaShanghai`.
    AsiaBarra7,
}

impl StyleModelPreset {
    pub const fn descriptors(self) -> &'static [StyleDescriptorKind];
    pub const fn market_tz(self) -> MarketTz;
    pub fn declaration(self) -> DailyStyleDeclaration;
}
```

#### Descriptor Channel Dependencies & Mathematical Semantics

`daily_styles_impl` loads **only** the `DailyStyleObservationsView` channels actually required by `declaration.descriptors`:

| `StyleDescriptorKind` | `as_str()` | Required Channel(s) | Required History Sessions | Raw Formula / Missing Precedence |
|---|---|---|---|---|
| `Size` | `"size"` | `total_mv` | `1` | $\ln(\text{total\_mv}_{h-1, i})$; missing → `SourceMissing`; $\le 0$ or non-finite → `UndefinedArithmetic`. |
| `NonlinearSize` | `"nonlinear_size"` | `total_mv` (via `Size`) | `1` | Requires `Size` in `declaration.descriptors` and $\ge 3$ population assets with valid `Size`. Standardizes population `Size` ($z$), regresses $z^3$ on $z$ with $\sqrt{\text{total\_mv}}$ WLS weights, outputs residual $z^3 - \hat{\mu}_y - \hat{\beta}(z - \hat{\mu}_x)$. |
| `Beta` | `"beta"` | `close` (effective + raw) & `index_close` | `beta_lookback_sessions + 1` | OLS slope of daily simple stock returns on daily simple index returns over trailing `beta_lookback_sessions` intervals; requires `observed_pairs >= beta_minimum_observations` (`>= 3`). |
| `Momentum` | `"momentum"` | `close` (& `index_close` if `estimate_ipo_momentum`) | `momentum_lookback_sessions + 1` | $\ln(C_{h-1-\text{skip}} / C_{h-1-\text{lookback}})$; supports optional causal IPO index-fill when `estimate_ipo_momentum && verified_suspensions`. |
| `ResidualVolatility` | `"residual_volatility"` | `close` (effective + raw) & `index_close` | `beta_lookback_sessions + 1` | OLS residual standard error $\sqrt{\frac{1}{m-2}\sum (r_s - \bar{r}_s - \hat{\beta}(r_m - \bar{r}_m))^2}$ from the `Beta` regression. |
| `Liquidity` | `"liquidity"` | `turnover_rate` | `liquidity_sessions` | $\ln(\frac{1}{L}\sum_{t=h-L}^{h-1} \text{turnover\_rate}_{t, i})$; supports optional `clip_suspended_zero_liquidity` clamping to the lower winsorized exposure when whole-day suspended for all $L$ sessions. |
| `BookToPrice` | `"book_to_price"` | `pb` | `1` | $1 / \text{pb}_{h-1, i}$; missing → `SourceMissing`; $0$ or non-finite → `UndefinedArithmetic`. |

### 2.2 `DailyStyleDeclaration` (Configurable + Backwards-Compatible Serde)

```rust
fn default_descriptors() -> Vec<StyleDescriptorKind> {
    StyleModelPreset::AsiaBarra7.descriptors().to_vec()
}

const fn default_market_tz() -> MarketTz {
    StyleModelPreset::AsiaBarra7.market_tz()
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DailyStyleDeclaration {
    pub beta_lookback_sessions: usize,
    pub beta_minimum_observations: usize,
    pub momentum_lookback_sessions: usize,
    pub momentum_skip_sessions: usize,
    pub liquidity_sessions: usize,
    pub winsorize_quantile: Option<f64>,
    #[serde(default)]
    pub verified_suspensions: bool,
    #[serde(default)]
    pub suspension_warmup_sessions: usize,
    #[serde(default)]
    pub estimate_ipo_momentum: bool,
    #[serde(default)]
    pub clip_suspended_zero_liquidity: bool,
    #[serde(default = "default_descriptors")]
    pub descriptors: Vec<StyleDescriptorKind>,
    #[serde(default = "default_market_tz")]
    pub market_tz: MarketTz,
}

impl DailyStyleDeclaration {
    /// Explicit built-in 7-factor A-share Barra preset (delegates directly to `StyleModelPreset::AsiaBarra7.declaration()`).
    pub fn asia_barra7() -> Self {
        StyleModelPreset::AsiaBarra7.declaration()
    }

    /// Validate all descriptor, timezone, lookback, suspension, and winsorization invariants.
    pub fn validate(&self) -> Result<(), RiskError>;

    /// Validate the declaration and return the minimum required panel history sessions
    /// across the configured `descriptors` plus `suspension_warmup_sessions`.
    pub fn history_sessions(&self) -> Result<usize, RiskError>;
}

impl Default for DailyStyleDeclaration {
    fn default() -> Self {
        Self::asia_barra7()
    }
}
```

#### Exact Validation Rules (`DailyStyleDeclaration::validate`)
Returns `Err(RiskError::InvalidInput("daily styles: ..."))` if **any** rule is violated:
1. **`descriptors` non-empty**: `self.descriptors.is_empty()` → error.
2. **`descriptors` duplicate-free**: any repeated `StyleDescriptorKind` in `self.descriptors` → error.
3. **Structural prerequisite (`NonlinearSize => Size`)**: `self.descriptors.contains(&StyleDescriptorKind::NonlinearSize) && !self.descriptors.contains(&StyleDescriptorKind::Size)` → error. (`Size` may appear at any index in `self.descriptors` because raw single-asset descriptors are populated before the cross-sectional `NonlinearSize` orthogonalization pass.)
4. **Valid `market_tz`**: `self.market_tz.offset_seconds().is_err()` (i.e., `FixedOffsetMinutes(m)` outside `(-1440, 1440)`) → error.
5. **Lookback, suspension, and winsorization bounds**:
   - `beta_minimum_observations < 3` or `beta_lookback_sessions < beta_minimum_observations` or `beta_lookback_sessions > 1250`
   - `momentum_lookback_sessions <= momentum_skip_sessions` or `momentum_lookback_sessions > 1250`
   - `!(1..=1250).contains(&liquidity_sessions)`
   - `suspension_warmup_sessions > 252` or `(suspension_warmup_sessions > 0 && !verified_suspensions)`
   - `estimate_ipo_momentum && !verified_suspensions`
   - `clip_suspended_zero_liquidity && (!verified_suspensions || winsorize_quantile.is_none())`
   - `winsorize_quantile.is_some_and(|q| !q.is_finite() || !(0.0..0.5).contains(&q))`

#### `history_sessions` Semantics
Computes the maximum required window across `self.descriptors` (`Beta | ResidualVolatility => beta_lookback_sessions + 1`, `Momentum => momentum_lookback_sessions + 1`, `Liquidity => liquidity_sessions`, `Size | NonlinearSize | BookToPrice => 1`), then adds `self.suspension_warmup_sessions`. For `AsiaBarra7`, this equals `(beta_lookback_sessions + 1).max(momentum_lookback_sessions + 1).max(liquidity_sessions) + suspension_warmup_sessions` (`253` with defaults), matching baseline bit-for-bit.

#### Serde Backwards Compatibility
Because `descriptors` and `market_tz` carry `#[serde(default = ...)]`, any historical JSON payload serialized without those two fields deserializes cleanly to `AsiaBarra7` defaults while retaining `#[serde(deny_unknown_fields)]` protection against typos.

### 2.3 `DailyStyleMissingReason`, `DailyStyleReport` & Stateless Functions

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum DailyStyleMissingReason {
    SourceMissing,
    InsufficientHistory,
    UndefinedArithmetic,
    ConstantCrossSection,
}

#[derive(Debug)]
pub struct DailyStyleReport { /* private fields, dynamic K = style_names.len() */ }

impl DailyStyleReport {
    pub fn normalization_basis_fingerprint(&self) -> Result<String, RiskError>;
    pub fn normalization_asset_keys(&self) -> &[u64];
    pub fn covariance_rows(&self, input: &dyn DailyStyleProjectionView) -> Result<Vec<usize>, RiskError>;
    pub fn at(&self) -> Timestamp;
    pub fn observation_end(&self) -> TradingDate;
    pub fn asset_keys(&self) -> &[u64];
    pub fn symbols(&self) -> &[String];
    pub fn style_names(&self) -> &[String];
    pub fn raw_values(&self) -> &[Option<f64>];
    pub fn values(&self) -> &[Option<f64>];
    pub fn missing_reasons(&self) -> &[Option<DailyStyleMissingReason>];
    pub fn observation_counts(&self) -> &[usize];
    pub fn suspension_derived_counts(&self) -> &[usize];
    pub fn market_estimated_return_counts(&self) -> &[usize];
    pub fn liquidity_clipped(&self) -> &[bool];
    pub fn declaration(&self) -> &DailyStyleDeclaration;
    pub fn input_fingerprint(&self) -> &str;
    pub fn fingerprint(&self) -> &str;
    pub fn estimated_allocation_bytes(&self) -> usize;
    pub fn complete_exposures(&self) -> Result<StyleExposureView, RiskError>;

    // Visibility tightening (0 external callers):
    pub(crate) fn exposures_for_rows(&self, rows: &[usize]) -> Result<StyleExposureView, RiskError>;
    pub(crate) fn project_rows(&self, rows: &[usize]) -> Result<Self, RiskError>;
}

/// Stateless daily style computation from a `DailyStyleInputView` (replaces `RiskService::daily_styles`).
pub fn daily_styles(
    input: &dyn DailyStyleInputView,
    declaration: &DailyStyleDeclaration,
    max_task_allocation_bytes: usize,
) -> Result<DailyStyleReport, RiskError>;

/// Stateless daily style computation from a `DailyStyleObservationsView`
/// (replaces `RiskService::daily_styles_from_observations`).
pub fn daily_styles_from_observations(
    input: &dyn DailyStyleObservationsView,
    declaration: &DailyStyleDeclaration,
    max_task_allocation_bytes: usize,
) -> Result<DailyStyleReport, RiskError>;

/// Stateless projected daily styles normalized on `input.eligible_rows()`
/// (replaces `RiskService::projected_daily_styles`).
pub fn projected_daily_styles(
    input: &dyn DailyStyleProjectionView,
    declaration: &DailyStyleDeclaration,
    max_task_allocation_bytes: usize,
) -> Result<DailyStyleReport, RiskError>;
```

#### Dynamic-$K$ & Timezone Invariants
- Every `(n_assets × K)` flat vector (`raw_values`, `values`, `missing_reasons`, `observation_counts`, `suspension_derived_counts`, `market_estimated_return_counts`) has length `n * k` where `k = declaration.descriptors.len() == report.style_names().len()`; `style_names` reflects `declaration.descriptors` in exact declared order (`descriptor.as_str()`).
- `covariance_rows`, `project_rows`, and `exposures_for_rows` index `i * k + col` dynamically over `0..k` instead of hardcoded `7`.
- `exposures_for_rows` (demoted to `pub(crate)`) projects `self.at.trading_date_in(self.declaration.market_tz)` and calls `styles::preprocess::style_exposures(input, self.at, self.declaration.market_tz)`.
- `liquidity_clipped` applies only when `StyleDescriptorKind::Liquidity` is present in `declaration.descriptors` (using its dynamic column index rather than hardcoded column `5`).
- Allocation scratch formula scales with `k` (`n * (k * (128 + size_of::<usize>() + 5) + 1154) + ...`), identical to baseline when `k == 7`.
- Panel row-count minimum is `2` whenever any multi-day return descriptor (`Beta`, `ResidualVolatility`, `Momentum`) is active, and `1` for strictly single-date descriptor subsets (`Size`, `NonlinearSize`, `BookToPrice`, or `Liquidity` with `liquidity_sessions == 1`).

#### Concrete Production Callers (`styles::descriptors`)

| Symbol | Concrete Production Callers |
|---|---|
| `StyleDescriptorKind` (`as_str`, `parse`) | `DailyStyleDeclaration.descriptors`, `StyleModelPreset::descriptors`, `styles::descriptors`, `styles::pure_portfolios`, `crates/alfars-py/src/opt.rs` (Stage 3 `PyDailyStyleDeclaration`) |
| `StyleModelPreset` (`AsiaBarra7`, `descriptors`, `market_tz`, `declaration`) | `DailyStyleDeclaration::asia_barra7` (delegates to `StyleModelPreset::AsiaBarra7.declaration()`), `default_descriptors` / `default_market_tz` serde defaults, `DailyStyleDeclaration::default`, `crates/alfars-py/src/opt.rs:356` (`PyDailyStyleDeclaration::new`) |
| `DailyStyleDeclaration` (`asia_barra7`, `validate`, `history_sessions`) | `crates/alfars-lab/src/{daily_styles.rs:14,47,90,121,177, controlled_opt_full_period.rs:433,970, controlled_opt.rs:69,303, controlled_opt_stream.rs:216,276,285,294}`, `crates/alfars-py/src/opt.rs:332,356,369` |
| `DailyStyleMissingReason` | `crates/alfars-risk/src/styles/{descriptors, pure_portfolios}.rs`, `crates/alfars-py/src/opt.rs:479`, `crates/alfars-lab/src/{controlled_opt_full_period.rs:619, controlled_opt_stream.rs:517}` |
| `DailyStyleReport` (19 `pub` methods) | `crates/alfars-book/src/controls_projected.rs:7,12,57-58,66,90,99,103-105,113,249,317,366,467,492,501`, `crates/alfars-lab/src/{daily_styles.rs:16,92, controlled_opt_full_period.rs:8,501,503,535,612-628,651,679-694, controlled_opt_stream.rs:488-539}`, `crates/alfars-py/src/opt.rs:419,424-536` |
| `daily_styles` | `crates/alfars-lab/src/daily_styles.rs:113`, `crates/alfars-risk/src/styles/pure_portfolios.rs` |
| `daily_styles_from_observations` | `crates/alfars-lab/src/daily_styles.rs:79`, `crates/alfars-risk/src/styles/descriptors.rs` (`daily_styles`) |
| `projected_daily_styles` | `crates/alfars-lab/src/{controlled_opt_full_period.rs:497,1186, strat_opt_history_diagnostic_real.rs:89, strat_opt_allocation_real.rs:291}` |

---

## 3. `styles::pure_portfolios` — Dynamic $K$-Factor WLS-SVD Pure Portfolios

`styles::pure_portfolios` (`crates/alfars-risk/src/styles/pure_portfolios.rs`) computes minimum-variance, industry-neutral, unit-exposure pure-style diagnostic portfolios dynamically for $K = \text{styles.style\_names().len()}$ style descriptors.

### 3.1 Public Types & Stateless Functions

```rust
#[derive(Debug)]
pub struct PureStylePortfolioReport { /* private fields, dynamic K = styles.style_names().len() */ }

impl PureStylePortfolioReport {
    pub fn supported_rows(&self) -> &[usize];
    pub fn supported_exposures(&self) -> Result<StyleExposureView, RiskError>;
    pub fn industry_fingerprint(&self) -> &str;
    pub fn styles(&self) -> &DailyStyleReport;
    pub fn styles_owner(&self) -> Arc<DailyStyleReport>;
    pub fn industries(&self) -> &[String];
    pub fn industry_names(&self) -> &[String];
    pub fn regression_weights(&self) -> &[f64];
    /// Flat row-major `(n_assets × K)` portfolio weights.
    pub fn weights(&self) -> &[f64];
    /// Flat row-major `(K × K)` achieved style exposures (must equal `I_K` within `1e-9`).
    pub fn style_exposures(&self) -> &[f64];
    /// Flat row-major `(n_industries × K)` achieved industry exposures (must equal `0` within `1e-9`).
    pub fn industry_exposures(&self) -> &[f64];
    /// Length-`K` net weight sums (must equal `0` within `1e-9`).
    pub fn net_weights(&self) -> &[f64];
    /// Length-`K` gross weight sums `sum_i |w_{i,k}|`.
    pub fn gross_weights(&self) -> &[f64];
    pub fn singular_values(&self) -> &[f64];
    pub fn max_exposure_error(&self) -> f64;
    pub fn fingerprint(&self) -> &str;
    pub fn estimated_allocation_bytes(&self) -> usize;
}

/// Strict pure-style portfolios requiring complete finite styles for all assets
/// (replaces `RiskService::pure_style_portfolios`).
pub fn pure_style_portfolios(
    input: &dyn DailyStyleInputView,
    declaration: &DailyStyleDeclaration,
    max_task_allocation_bytes: usize,
) -> Result<PureStylePortfolioReport, RiskError>;

/// Pure-style portfolios allowing benchmark-pinned exclusion of `SourceMissing | InsufficientHistory` rows
/// (replaces `RiskService::pure_style_portfolios_with_pins`).
pub fn pure_style_portfolios_with_pins(
    input: &dyn DailyStyleInputView,
    declaration: &DailyStyleDeclaration,
    max_task_allocation_bytes: usize,
) -> Result<PureStylePortfolioReport, RiskError>;

/// Projected pure-style portfolios computed on the complete eligible intersection of a precomputed `DailyStyleReport`
/// (replaces `RiskService::projected_pure_style_portfolios`).
pub fn projected_pure_style_portfolios(
    input: &dyn DailyStyleProjectionView,
    styles: Arc<DailyStyleReport>,
    cap: usize,
) -> Result<PureStylePortfolioReport, RiskError>;
```

### 3.2 Dynamic-$K$, Timezone & Regression-Weight Contract

1. **Dynamic $K$ Everywhere**: Replaces baseline `const K: usize = 7;` (`pure_styles.rs:16`) with `let k = styles.style_names().len();` (`k >= 1`) across `supported_rows`, basis construction ($p = J + K$, requiring $n_{\text{sup}} \ge p$), thin SVD solve ($W = Q^{1/2} U \Sigma^{-1} V_{[:, J..J+K]}^\top$ of shape $n_{\text{sup}} \times K$), achieved exposure verification ($X^\top W = [0_{J \times K}; I_K]$ and $\mathbf{1}^\top W = 0$ within `EXPOSURE_TOLERANCE = 1e-9`), and workspace budget checks.
2. **Configurable `market_tz`**: Projects `let day = styles.at().trading_date_in(styles.declaration().market_tz)?;` and checks `membership.as_of() == day` (eliminating hardcoded `MarketTz::AsiaShanghai` at baseline `pure_styles.rs:311`).
3. **Dynamic WLS Regression Weights $q$**:
   - If `StyleDescriptorKind::Size` is present in `styles.declaration().descriptors` at index `size_col`, computes Barra root-cap weights $q_r \propto \exp\left(0.5 \cdot (\text{raw\_values}[i_r \cdot K + \text{size\_col}] - \max_s \text{raw\_size}_s)\right)$, normalized to $\sum_r q_r = 1.0$ (bit-exact with baseline `AsiaBarra7` where `size_col == 0`).
   - If `StyleDescriptorKind::Size` is absent from `styles.declaration().descriptors`, uses uniform OLS regression weights $q_r = 1.0 / n_{\text{sup}}$ ($\sum_r q_r = 1.0$, $q_r > 0$), enabling pure-style portfolios on arbitrary non-size factor slates.
4. **Zero `.expect()` & L0a Hashing**:
   - Replaces baseline `names.binary_search(name).expect("represented industry belongs to full axis")` (`pure_styles.rs:392`) with `.map_err(|_| RiskError::InvalidInput("pure style portfolios: represented industry absent from full axis".into()))?`.
   - Hashing uses L0a `Sha256Sink` + `canonical_json_to_vec` + `Sha256Hex::<()>::from_bytes(digest).into_inner()` (domain `b"alfars.pure-style-portfolios.v1\0"`).

### 3.3 Resolution of Broken `#[cfg(test)] pub use pinning_reference` Seam (Stage 1a)

- **Baseline Defect**: `crates/alfars-risk/src/lib.rs:22-23` exports `#[cfg(test)] pub use pure_styles::pinning_reference;`, which is called from `crates/alfars-book/src/controls.rs:1025` and `crates/alfars-book/src/controls_compact_tests.rs:168`. Because Cargo does not compile dependency crates with `cfg(test)` during downstream tests, `cargo test -p alfars-book --lib` fails to compile.
- **Resolution Contract**:
  1. Delete `pinning_reference` (`crates/alfars-risk/src/pure_styles.rs:678-709`) and `#[cfg(test)] pub use pure_styles::pinning_reference;` (`crates/alfars-risk/src/lib.rs:22-23`) from `alfars-risk` completely.
  2. Move the test-only helper (`fn pinning_reference(request: &serde_json::Value, name: &str)`) into `crates/alfars-book/src/controls.rs`'s `#[cfg(test)] mod tests` module and update `controls.rs:1025` and `controls_compact_tests.rs:168` to call it directly.
  3. **Exit Verification**: `cargo test -p alfars-book --lib --no-run` compiles cleanly with zero errors.

### 3.4 Concrete Production Callers (`styles::pure_portfolios`)

| Symbol | Concrete Production Callers |
|---|---|
| `PureStylePortfolioReport` (all 17 getters) | `crates/alfars-book/src/controls.rs:10,329,336,358,373,410-419`, `crates/alfars-lab/src/{daily_styles.rs:123, controlled_opt_full_period.rs:505-533, controlled_opt_stream.rs:10,488-540, controlled_opt.rs:18,35, strat_opt_allocation_real.rs:323-331}`, `crates/alfars-py/src/opt.rs:543,549-615` |
| `pure_style_portfolios` | `crates/alfars-lab/src/daily_styles.rs:130`, `crates/alfars-lab/src/controlled_opt.rs:121`, `crates/alfars-lab/src/controlled_opt_stream.rs:261` |
| `pure_style_portfolios_with_pins` | `crates/alfars-lab/src/controlled_opt_stream.rs:313`, plus test callers `crates/alfars-book/src/{controls.rs:948,1071, controls_compact_tests.rs:16,255}` |
| `projected_pure_style_portfolios` | `crates/alfars-lab/src/controlled_opt_full_period.rs:505`, `crates/alfars-lab/src/strat_opt_allocation_real.rs:323` |

---

## 4. Stage 3 Python Surface & Independent Offline Oracle Contract

All Python surface changes MUST maintain **three-place synchronization** across:
1. `crates/alfars-py/src/lib.rs` (and `crates/alfars-py/src/opt.rs`)
2. `py-alfars/alfars/__init__.py` (imports + `__all__`)
3. `py-alfars/alfars/__init__.pyi` (type stubs + `__all__`)

### 4.1 Lean Read-Only Python Covariance Helper (`alfars.estimate_covariance`)

```python
def estimate_covariance(
    returns: object,
    *,
    method: Literal["ledoit_wolf", "diagonal", "sample", "ewma"] = "ledoit_wolf",
    min_obs: int = 2,
    halflife: float = 60.0,
    diag_shrink: float = 0.10,
) -> NDArray[np.float64]: ...
```

- **Inputs**: `returns` is a 2D float64 array-like of shape `(T, N)` (NaN-preserving; 1D/3D or non-numeric raises `TypeError`/`ValueError`).
- **Dispatch** (delegating strictly to `alfars_risk::cov::{dense, masked}`):
  - `"ledoit_wolf"` → `alfars_risk::cov::dense::ledoit_wolf_pairwise_psd(&flat, t, n, min_obs)` → `(N, N)` `NDArray[np.float64]`.
  - `"diagonal"` → `alfars_risk::cov::dense::diagonal_variance_masked(&flat, t, n, min_obs)` expanded to `(N, N)` diagonal matrix via `alfars_risk::cov::masked::expand_to_dense(MaskedCovarianceEstimate::Diagonal(vars), n)`.
  - `"sample"` → `alfars_risk::cov::dense::sample_covariance_complete_case(&flat, t, n, min_obs)` → `(N, N)`.
  - `"ewma"` → `alfars_risk::cov::dense::ewma_covariance_pairwise_psd(&flat, t, n, min_obs, halflife, diag_shrink)` → `(N, N)`.
  - Unknown `method` (including `"none"`) → `ValueError`.
- **Error Mapping**: `RiskError::InvalidInput` → `PyValueError`; `RiskError::ComputationFailed` → `PyRuntimeError`.
- **Three-Place Registration**:
  - `crates/alfars-py/src/lib.rs`: `m.add_function(wrap_pyfunction!(opt::estimate_covariance, m)?)?;`
  - `py-alfars/alfars/__init__.py`: import `estimate_covariance` from `._core` and add `"estimate_covariance"` to `__all__`.
  - `py-alfars/alfars/__init__.pyi`: add stub definition and `"estimate_covariance"` to `__all__`.

### 4.2 Configurable `DailyStyleDeclaration`, Dynamic-$K$ Report Shapes, Validation & `__repr__`

1. **`DailyStyleDeclaration` (`crates/alfars-py/src/opt.rs:329-413`, `py-alfars/alfars/__init__.pyi:2174-2209`)**:
   - Extend keyword-only `__init__` with optional parameters:
     - `descriptors: Sequence[str] | None = None` (`None` → `StyleModelPreset::AsiaBarra7`; `Some(list)` parses each string via `StyleDescriptorKind::parse`).
     - `market_tz: str | None = None` (`None` → `MarketTz::AsiaShanghai`; accepts `"asia_shanghai"` / `"Asia/Shanghai"`, `"utc"` / `"UTC"`, or fixed UTC offset `"±HH:MM"` / `"UTC±HH:MM"` validated via `MarketTz::FixedOffsetMinutes(m).offset_seconds()`).
   - Add read-only properties:
     - `@property def descriptors(self) -> list[str]` (canonical snake_case names)
     - `@property def market_tz(self) -> str` (`"asia_shanghai"`, `"utc"`, or `"±HH:MM"`, round-tripping cleanly into `__init__`).
   - Calls `inner.history_sessions()` (which invokes `inner.validate()`), mapping `RiskError::InvalidInput` to `PyValueError`.
2. **Dynamic-$K$ Reshaping on `PyDailyStyleReport` & `PyPureStylePortfolioReport` (`crates/alfars-py/src/opt.rs:445-591`)**:
   - Replace every hardcoded `7` (`Array2::from_shape_vec((n, 7), ...)` and `.as_chunks::<7>()`) with `let k = self.inner.style_names().len();` (and `self.inner.styles().style_names().len()` on `PyPureStylePortfolioReport`), producing exact `(n, k)`, `(k, k)`, and `(n_industries, k)` NumPy arrays.
3. **`LedoitWolfDeclaration` Constructor Validation (`crates/alfars-py/src/opt.rs:136`)**:
   - Change `PyLedoitWolfDeclaration::new` return type from `Self` to `PyResult<Self>`, calling `inner.validate().map_err(|e| PyValueError::new_err(e.to_string()))?` so invalid declarations (`minimum_observations < 2` or `lookback_sessions < minimum_observations`) fail immediately at Python construction time.
4. **Informative `__repr__` on All 5 Risk PyO3 Classes (`crates/alfars-py/src/opt.rs`)**:
   - `ExposurePreprocessDeclaration`: `ExposurePreprocessDeclaration(winsorize_quantile=..., standardize=...)`
   - `LedoitWolfDeclaration`: `LedoitWolfDeclaration(lookback_sessions=..., minimum_observations=...)`
   - `DailyStyleDeclaration`: `DailyStyleDeclaration(descriptors=[...], market_tz='...', beta_lookback_sessions=..., ...)`
   - `DailyStyleReport`: `DailyStyleReport(n_assets=..., n_styles=..., observation_end='...', fingerprint='...')`
   - `PureStylePortfolioReport`: `PureStylePortfolioReport(n_assets=..., n_styles=..., n_industries=..., max_exposure_error=..., fingerprint='...')`
5. **Two `.pyi` Union Fixes (`py-alfars/alfars/__init__.pyi`)**:
   - `OptimizeConfig.__init__` (`__init__.pyi:2536`): `rebalance_at: date | datetime | int` → `rebalance_at: date | datetime | int | str` (matching `conversions::ts_from_py` at `crates/alfars-py/src/conversions.rs:421`).
   - `OptNS.optimize` (`__init__.pyi:2119`) and `BookSpec.__init__` (`__init__.pyi:2623`): `styles: Sequence[str | Factor] | str | None = None` → `styles: Mapping[str, str | Factor] | Sequence[str | Factor] | str | None = None` (matching `crates/alfars-py/src/opt_spec.rs:309-323`).
6. **Reasoned Lint Attributes (`crates/alfars-py/src/opt.rs:259,339`)**:
   - Replace bare `#[allow(clippy::too_many_arguments)]` on `PyOptimizeConfig::new` and `PyDailyStyleDeclaration::new` with reasoned `#[allow(clippy::too_many_arguments, reason = "...")]`.
7. **Repair `py-alfars/tests/test_pure_style_portfolios.py`**:
   - Eliminate the broken `from test_opt_daily_styles import style_lab` import (`test_pure_style_portfolios.py:7`, which raises `ModuleNotFoundError` during collection).
   - Provide hermetic offline tests covering `DailyStyleDeclaration` (preset defaults, custom `descriptors` subset, `NonlinearSize => Size` rejection, custom `market_tz`), `LedoitWolfDeclaration` validation, `ExposurePreprocessDeclaration` validation, `__repr__` across risk classes, and `estimate_covariance`, while cleanly gating any optional local-lake real-data test behind explicit environment-variable checks.

### 4.3 Independent Pure-NumPy Reference Oracle (`py-alfars/tests/oracles/cov_and_neutralize_oracle.py`)

- **Strict Dependency Isolation**: Pure `numpy` + Python stdlib **only** — zero `scipy`, zero `sklearn`, zero `alfars` runtime imports.
- **Required Independent Reference Functions & Alignment Tolerances (Gated in `py-alfars/tests/test_human_oracles.py` & CI)**:

| Oracle Capability | Rust / Python Verification Target | Max Tolerance |
|---|---|---|
| Dense & compact $O(TN)$ Ledoit-Wolf shrinkage | `cov::{dense, compact}` (`ledoit_wolf_from_view`, `compact_ledoit_wolf_from_view`) | `atol = 1e-10` |
| Pairwise-complete Ledoit-Wolf + PSD floor | `estimate_covariance(..., method="ledoit_wolf")` | `atol = 1e-10` |
| Causal pairwise-complete EWMA + diag shrink + PSD floor | `estimate_covariance(..., method="ewma")` | `atol = 1e-10` |
| Masked diagonal variance (`ddof=1`) & complete-case sample cov (`ddof=1`) | `estimate_covariance(..., method="diagonal" | "sample")` | `atol = 1e-12` |
| Spectral PSD projection, condition number & effective rank | `spectral::{project_psd_in_place, condition_number, effective_rank_eigen}` | `atol = 1e-12` |
| Ex-ante portfolio variance, vol, MRC & risk contributions | `attribution::{portfolio_variance, portfolio_vol, marginal_risk_contribution, risk_contributions}` | `atol = 1e-12` |
| Dynamic $K$-factor WLS-SVD pure-style portfolio neutralization | `styles::pure_portfolios` (verified for $K \in \{2, 4, 7\}$ including custom subsets with & without `Size`) | `atol = 1e-10` |

---

## 5. Future Extensions (Do Not Implement Yet)

- **Additional Built-In Regional Style Presets (e.g., `UsEquity6`, `GlobalDeveloped`)**: Adding regional preset variants to `StyleModelPreset` is deferred until an L3/Python workflow requires non-A-share preset defaults beyond custom `descriptors` + `market_tz`.
- **Additional Fundamental / Market Descriptors (e.g., `EarningsYield`, `Leverage`, `Growth`, `DividendYield`)**: Extending `StyleDescriptorKind` is deferred until L0b `DailyStyleObservationsView` exposes standardized fundamental channels with a concrete consumer.
- **Direct Python Wrappers for `spectral` / `attribution` Helpers**: Exposing standalone `alfars.effective_rank` or `alfars.risk_contributions` Python functions is deferred until user-facing Python workflows require them beyond `estimate_covariance` and `lab.opt.optimize` / `lab.ledger`.
