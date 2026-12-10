# `alfars-expr::numerics` Specification

> Layer: **L2 Pure-Compute Expression Plane (`alfars-expr` Internal Numerical Precision Core)** · Architecture: [alfars-expr.md](../../../architecture/modules/l2/alfars-expr.md) · Governing ADR: [ADR-010](../../../decisions/ADR-010-l2-pure-compute-expression-plane-decomposition.md)

This specification defines the internal numerical precision contracts, error-bound certification rules, automatic fallback invariants, edge-case truth tables, and zero-panic guarantees for `alfars_expr::numerics::{exact, dd, qr, regression}`.

## Compliance Baseline

- **Strictly Crate-Internal Visibility (`pub(crate)`)**: The `numerics` module and all four submodules (`exact`, `dd`, `qr`, `regression`) are **`pub(crate)`** — **zero** symbols from `numerics` are exported at the crate root or made `pub` across crate boundaries (eliminating all `27/27` baseline zero-caller `pub` exports from `fast_rolling.rs`).
- **Leaf DAG Invariant**: `numerics` depends strictly on `{error}` (and pure math crates `num-bigint`, `num-integer`, `num-traits`); **`numerics ⊥ ast`**; zero `operator`/`checked`/`parser`/`eval`/`alfars-data` imports.
- **Bit-Exact Determinism**: Every certified fast-path result MUST produce the exact same IEEE-754 round-to-nearest-even `f64` bit pattern as its exact `BigInt` / superaccumulator reference (zero platform-dependent FMA ambiguity outside certified enclosures).
- **Zero-Panic & Unsafe-Free**: `#![forbid(unsafe_code)]`; zero production `.unwrap()`, `.expect()`, `assert!`, or `assert_eq!`. All baseline panics (`exact.rs:283` `.expect(...)`, `regression_exact.rs:246-263` `assert!`, `regression_cs.rs:31-46,92` `assert!`) are eliminated in favor of safe total ordering, `Result<..., FactorError>`, or deterministic `f64::NAN`.

---

## 1. `numerics::exact` — 35-Limb Superaccumulator & Exact Dyadic `BigInt` Arithmetic (`pub(crate)`)

Unifies the 35-limb superaccumulator (baseline `kernels.rs:15-287`) and exact dyadic `BigInt` moments/rounding primitives (baseline `exact.rs:1-285`) into a single internal leaf module.

### 1.1 Fixed-Width 35-Limb Exact Superaccumulator

- **Constant**: `pub(crate) const EXACT_SUM_LIMBS: usize = 35;` (`35 × 64 = 2,240` bits).
- **Dynamic Range**: Covers the entire finite IEEE-754 binary64 exponent span from `2^-1074` (minimum positive subnormal) through `2^+1023` (maximum finite normal, bit `2097`), leaving `142` guard bits for accumulation of up to `2^142` extreme finite values without limb overflow.
- **Exact Operations (`pub(crate)`)**:
  - `exact_finite_sum(values: &[f64]) -> f64`: Separately accumulates positive and negative shifted 53-bit significands into `[u64; 35]` limb arrays, subtracts the smaller from the larger, and rounds **once** via IEEE-754 ties-to-even (`rounded_f64_from_exact_magnitude`). Exact zero cancellation produces `+0.0`.
  - `exact_finite_mean(values: &[f64]) -> f64`: Divides exact `[u64; 35]` magnitude by `u128` count (`values.len()`) via exact bit-by-bit long division (`divide_limbs_by_u128`) and rounds **once**, ties-to-even, incorporating the exact remainder (`rounded_f64_from_exact_ratio`). Empty slice returns `f64::NAN` (never panics).
  - `exact_finite_weighted_mean(values: &[(f64, u64)]) -> f64`: Exact `u128` weighted significand accumulation with checked `total_weight` addition (returns `f64::NAN` on `total_weight == 0` or `u128` overflow) and single ties-to-even rounding.

### 1.2 Arbitrary-Precision Dyadic (`2^-1074`) Moments & Single-Rounding Converters

Every finite binary64 value `x` is encoded losslessly as an exact integer multiple of `2^-1074`:

- `pub(crate) fn finite_binary_integer(value: f64) -> Option<BigInt>`: Returns `None` for non-finite inputs (`NaN`/`±Inf`) instead of panicking; for finite values encodes `sign * (significand << shift)` where subnormals use `(fraction, 0)` and normals use `((1 << 52) | fraction, exponent_bits - 1)`.
- `pub(crate) struct ExactDyadicMoments { count: usize, sum: BigInt, sum_squares: BigInt }`:
  - Supports incremental sliding-window `push(&BigInt)` and `remove(&BigInt)` (saturating/guarded against `count == 0`).
  - `centered_numerator(&self) -> BigUint`: Exact non-negative `n * sum(x^2) - sum(x)^2` (scaled by `2^-2148`).
- `pub(crate) struct ExactDyadicBivariateMoments { x: ExactDyadicMoments, y: ExactDyadicMoments, sum_products: BigInt }`:
  - `cross_numerator(&self) -> BigInt`: Exact `n * sum(x * y) - sum(x) * sum(y)` shared by exact covariance, Pearson correlation, and time-index OLS.
- **Single Ties-to-Even Rounding Helpers**:
  - `rounded_f64_from_big_ratio(numerator: &BigInt, denominator: &BigUint, binary_exponent: i64) -> f64`: Rounds `(numerator / denominator) * 2^binary_exponent` once to nearest binary64 (ties-to-even), handling normals, subnormals (`exponent < -1022`), zero (`+0.0`), and overflow (`±Inf`, which `eval` hygiene rejects if emitted at output). Zero denominator returns `f64::NAN`.
  - `rounded_f64_from_big_sqrt_ratio(numerator: &BigUint, denominator: &BigUint, binary_exponent: i64, negative: bool) -> f64`: Exact integer square-root midpoint comparison (`4 * scaled_num` vs `scaled_den * (2*root + 1)^2`) for single ties-to-even rounding of `±sqrt((numerator / denominator) * 2^binary_exponent)`. Zero denominator returns `f64::NAN`.
  - `interpolate_finite(lower: f64, upper: f64, fraction: f64) -> f64`: Overflow-safe midpoint interpolation (rescales by `max(|lower|, |upper|)` if `upper - lower` overflows).
  - `stable_numeric_sort(values: &mut [f64])`: Replaces baseline `exact.rs:283` `.expect("stable numeric sort receives no NaN")` with panic-free numeric comparator treating `-0.0 == +0.0` (preserving input order across ties) and placing any unexpected `NaN` deterministically last via `total_cmp` fallback.

---

## 2. `numerics::dd` — Certified 106-Bit Double-Double Engine with `BigInt` Fallback (`pub(crate)`)

Houses the 106-bit Double-Double (`Dd { hi: f64, lo: f64 }`) arithmetic engine extracted from `fast_rolling.rs`.

### 2.1 Representation & Certification Enclosure

- **Error & Range Constants**:
  - `DD_UNIT: f64 = 1e-29` (conservative upper bound strictly exceeding `2^-104 ≈ 4.93e-32`).
  - `SAFE_MIN: f64 = 1e-140`, `SAFE_MAX: f64 = 1e140` (guarantees intermediate squares and products stay far from subnormal underflow and binary64 overflow).
- **Error-Free Transformations**: Knuth `two_sum`, Dekker `quick_two_sum`, and FMA-exact `two_prod` (`a.mul_add(b, -p)`), yielding `add`, `sub`, `mul`, `div`, `sqrt` accurate to ~106 bits.
- **Certification Rule (`certify_f64(dd: Dd, err: f64) -> Option<f64>`)**:
  1. Reject immediately (`None`) if `!dd.hi.is_finite()`, `!dd.lo.is_finite()`, `!err.is_finite()`, `|dd.hi| < SAFE_MIN`, or `|dd.hi| > SAFE_MAX`.
  2. Compute conservative margin `margin = err.mul_add(2.0, |dd.hi| * DD_UNIT)` and local `ulp = f64::from_bits(|dd.hi|.to_bits() + 1) - |dd.hi|`.
  3. Reject (`None`) if `!margin.is_finite()` or `margin >= 0.25 * ulp`.
  4. Evaluate enclosure endpoints `lo_f64 = dd.hi + (dd.lo - margin)` and `hi_f64 = dd.hi + (dd.lo + margin)`.
  5. Return `Some(lo_f64)` **if and only if** `lo_f64.is_finite() && lo_f64.to_bits() == hi_f64.to_bits()`.

### 2.2 Mandatory Automatic Exact Fallback Contract

Every DD fast path obeys the **Bit-Exact Certification Invariant**:

- Whenever `certify_f64` returns `None` — due to proximity to a half-ULP rounding tie, `> 40`-bit catastrophic cancellation in running sums/variances, exact zero or subnormal magnitude (`|x| < SAFE_MIN`), or extreme magnitude (`|x| > SAFE_MAX`) — the caller MUST recompute **that single window/operand** via `numerics::exact` (`BigInt` / 35-limb superaccumulator).
- **Certified Primitives (`pub(crate)`)**:
  - Rolling accumulators: `certified_rolling_total` (`sum`/`mean`), `certified_rolling_std` (`ddof = 1`), `certified_rolling_bivariate` (`cov`/`corr`), plus certified rolling linear-decay and time-index OLS helpers.
  - Elementary functions:
    - `certified_small_exp_dd(x: f64) -> Option<f64>`: On `|x| <= 1/16`, evaluates a 16-term Horner Taylor polynomial (`INV_FACT_DD[0..16]`) and certifies with `err = 1e-28` (`x == 0.0` returns `Some(1.0)`). Falls back to exact `BigInt` series only on `~2^-45` rounding ties.
    - `certified_near_one_log_dd(x: f64) -> Option<f64>`: On `x ∈ [0.5, 2.0]`, reduces around the nearest `c = (16 + k) / 32` (`49`-entry 106-bit `NEAR_ONE_LN_TABLE`) so `|t| = |(x - c)/(x + c)| <= 1/64`, evaluates 9 Horner odd-reciprocal terms (`ODD_RECIP_DD[0..9]`, series tail `< 1e-35`), and certifies (`x == 1.0` returns `Some(0.0)`).

---

## 3. `numerics::qr` & `numerics::regression` — Linear Algebra & Exact OLS (`pub(crate)`)

### 3.1 `numerics::qr` — Equilibrated Householder QR Least Squares

Houses the pure-`f64` equilibrated Householder QR solvers extracted from `ols_qr.rs`:

- **Core Solver**: `pub(crate) fn qr_solve_full_rank(cols: &[Vec<f64>], rhs: &[f64]) -> Option<Vec<f64>>`:
  - **Preconditions**: `p = cols.len() >= 1`, `n = rhs.len() >= p`, every column has length `n`.
  - **Column L2 Equilibration**: Scales each column by `1 / ||col_j||_2`. Rejects (`None`) if any column has `!norm2.is_finite() || norm2 <= 1e-60`.
  - **Strict Full-Rank Guard (Zero Ridge Repair)**: After Householder reflection into upper-triangular `R`, computes `max_diag = max_j |R[j, j]|` and `rank_tol = 1e-10 * max_diag * sqrt(n)`. Returns `None` if `max_diag <= 0.0`, non-finite, or any `|R[j, j]| <= rank_tol`. Never injects ridge penalties or pseudo-inverses.
  - **Back-Substitution & Rescaling**: Solves `R * beta_scaled = Q^T * rhs` and rescales `beta[j] = beta_scaled[j] / scale[j]`; returns `None` if any coefficient is non-finite.
- **Rolling & Cross-Sectional QR Wrappers (`pub(crate)`)**:
  - `ts_multi_ols(y, xs, weights, w, min_samples, add_intercept, output: MultiOlsOutput)`: Strictly causal over `[t - w + 1, t]`; `min_n = min_samples.max(p + 1)`. Weights must be finite and strictly positive (`wj > 0.0`, applied via `sqrt(wj)` to design rows & RHS). `Resid` requires current row `t` to be eligible. `Rsquare` enforces scale-relative SST floor `sst_floor = max(1e-30, sum_w * (1e-12 * mean_abs_y)^2)` and clamps to `[0.0, 1.0]`.
  - `ts_poly_ols(y, w, degree, min_samples, output: PolyOlsOutput)`: Rescales local window index `s ∈ 0..win_len` onto `u = 2*s/(win_len - 1) - 1 ∈ [-1, 1]`, solves via `qr_solve_full_rank`, and maps coefficients back to `[1, s, ..., s^d]` via the exact binomial transform `c_k = a^k * sum_{m=k..d} gamma_m * C(m, k) * (-1)^(m - k)`. Requires `w >= 2` and `m >= min_samples.max(degree + 2)`.
  - `cs_regbetas_row(y, xs, coef_idx, min_obs, add_intercept)`: Daily cross-sectional multivariate OLS broadcasting `beta[coef_idx]` across the row (`min_n = min_obs.max(p + 1)`).
  - `cs_ind_cap_neu_row(y, cap, ind, log_cap, min_obs)`: Daily cross-sectional OLS residualization on `[1, size, ind_dummies]` with reference-dropped one-hot dummies (`p = 2 + (n_cats - 1)`), `-0.0 → +0.0` category key normalization, `cap <= 0.0` excluded when `log_cap == true`, and zero residuals normalized to `+0.0`.

### 3.2 `numerics::regression` — Bareiss Fraction-Free Exact `BigInt` OLS

Unifies `regression_exact.rs` (rolling exact OLS) and `regression_cs.rs` (cross-sectional exact OLS):

- **Exact Normal-Equation Solver**:
  - Encodes design rows (optional intercept `1` + predictors via `finite_binary_integer`) and literal positive objective weights (no implicit `sqrt`) into exact `BigInt` Gram matrix `X^T W X` and RHS `X^T W y`.
  - Solves via fraction-free Bareiss elimination (`solve_equations`). Because exact Gram matrices are positive semidefinite, any zero pivot (intermediate or final) certifies exact rank deficiency → returns `None` (`f64::NAN`), never a ridge or epsilon repair.
  - Back-substitutes into `ExactFit { with_intercept, denominator: BigInt (> 0), numerators: Vec<BigInt> }`; rounding occurs **strictly once** at output extraction (`coefficient(index)` via `binary_exponent = 0`, `residual(y, xs, row)` via `binary_exponent = -1074`).
- **Rolling & Cross-Sectional Entrypoints (`pub(crate)`)**:
  - `ts_regresi(y, xs, w) -> Result<Vec<f64>, FactorError>` and `ts_regbeta_last(y, xs, w) -> Result<Vec<f64>, FactorError>`: Incremental `RollingEquations` over positional window `[t - w + 1, t]`. Minimum eligible rows `k + 1` (where `k = xs.len()`, with intercept). `ts_regresi` requires current row `t` eligible; `ts_regbeta_last` emits coefficient even when row `t` is `NaN` provided `count >= k + 1`.
  - `cs_residual(y, xs, weights, group) -> Result<Vec<f64>, FactorError>`: With-intercept residual per date (or per exact-key group); minimum cell size `k + 2` jointly finite rows (plus finite `w > 0.0` and non-NaN `group` key). Singular cell → all members `NaN`.
  - `cs_through_origin_coefficient(y, xs, group, coefficient) -> Result<Vec<f64>, FactorError>`: Through-origin fit (`with_intercept = false`) requiring `cell.len() >= max(3, k)`; broadcasts fitted group coefficient to **every** member of the group (including members whose own `y`/`x` is `NaN`).
- **Zero-Panic Precondition Validation (Replacing Baseline `assert!`)**:
  - Invalid window (`w == 0`), empty predictors (`xs.is_empty()`), mismatched slice lengths, out-of-range `coefficient >= xs.len()`, or `±Inf` inputs return `Err(FactorError::ContractViolation / Numerical)` instead of panicking (replacing `regression_exact.rs:246-263` and `regression_cs.rs:31-46,92`).

---

## 4. Numerical Edge-Case & Zero-Panic Truth Table

| Input / Boundary Condition | `numerics::exact` | `numerics::dd` | `numerics::qr` | `numerics::regression` (Bareiss) |
|---|---|---|---|---|
| **`NaN` in input** | Filtered by caller before `finite_binary_integer`; `finite_binary_integer(NaN) → None` | Skipped in rolling window counts (window remains positional `[t-w+1, t]`) | Row excluded from `eligible`; `Resid` at `NaN` row `t` emits `NaN` | Row excluded from `eligible`; `ts_regresi`/`cs_residual` emit `NaN` at excluded row; `ts_regbeta_last`/`cs_through_origin_coefficient` emit group/window coeff if `count >= min` |
| **`+Inf` / `-Inf` in input** | Rejected before encoding (`None` / `Err(Numerical)`) | Rejected by `certify_f64`; engine `entry_hygiene` blocks `±Inf` before kernels | Excluded from `eligible` (returns `NaN`); never produces `±Inf` | Returns `Err(FactorError::Numerical)` (no `assert!` panic) |
| **`-0.0` vs `+0.0`** | Exact sum cancellation emits `+0.0`; `stable_numeric_sort` treats `-0.0 == +0.0` preserving input order | Exact zero sum (`cum_abs == 0.0`) emits `+0.0` | Group keys normalize `-0.0 → +0.0`; zero residuals normalize to `+0.0` | Encoded identically as `BigInt::zero()` (`-0.0 == +0.0`) |
| **Empty window / slice (`n == 0` or `count == 0`)** | `exact_finite_mean(&[]) → NaN`; `exact_finite_sum(&[]) → 0.0` | Emits `NaN` and resets running accumulators to `0.0` | Returns `None` (`qr_solve_full_rank`) / all-`NaN` output | Returns `None` / all-`NaN` output |
| **Insufficient samples (`count < min_n`)** | Moments with `count < 2` (`std`/`cov`/`corr`) → `NaN` | Emits `NaN` (never divides by `0` or `count - 1 == 0`) | Emits `NaN` (`min_n = min_samples.max(p + 1)`) | Emits `NaN` (`k + 1` rolling; `k + 2` CS resid; `max(3, k)` CS through-origin) |
| **Constant / zero-variance series** | `centered_numerator() == 0` → `std = 0.0`, `corr = NaN` | Falls back to `exact` (`centered.hi <= SAFE_MIN`) → bit-exact `0.0` / `NaN` | `sst <= sst_floor` → `Rsquare = NaN`; constant predictor with intercept → rank-deficient → `None` → `NaN` | Zero Bareiss pivot → `None` → `NaN` (zero ridge repair) |
| **Singular / collinear design matrix** | N/A | N/A | `|R[j, j]| <= 1e-10 * max_diag * sqrt(n)` → `None` → `NaN` | Exact zero Bareiss pivot → `None` → `NaN` |
| **Subnormal inputs (`|x| < 2^-1022`)** | Exact (`2^-1074` grid represents every subnormal losslessly) | `|dd.hi| < SAFE_MIN` → automatic fallback to `numerics::exact` | Equilibration rejects `norm2 <= 1e-60` → `None` → `NaN` | Exact (`2^-1074` grid represents every subnormal losslessly) |
| **Intermediate overflow (`> 1e140` or `> f64::MAX`)** | Exact in 35 limbs / `BigInt`; final rounding overflow produces `±Inf` caught by `eval::operator_output_hygiene` → `Err(Numerical)` | `|dd.hi| > SAFE_MAX` → automatic fallback to `numerics::exact` | `!norm2.is_finite()` / `!val.is_finite()` → `None` → `NaN` | Exact in `BigInt`; final ratio overflow caught by `eval::operator_output_hygiene` → `Err(Numerical)` |
| **Misaligned slices / invalid params (`w == 0`, `coef_idx >= p`)** | Returns `NaN` / `Err` (zero panic) | Clamps or returns empty/all-`NaN` (zero panic) | Returns all-`NaN` (zero panic) | Returns `Err(FactorError::ContractViolation)` (zero `assert!` panic) |
