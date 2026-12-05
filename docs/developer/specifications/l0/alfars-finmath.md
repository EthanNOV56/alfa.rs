# `alfars-finmath` Specification

> Crate: **`alfars-finmath` (Standalone Pure-Rust Library)** · Architecture: [alfars-finmath.md](../../architecture/modules/l0/alfars-finmath.md) · Governing ADR: [ADR-007](../../decisions/ADR-007-l0-core-contracts-decomposition.md)

This specification defines the public scalar solver signatures, universal numerical boundary contract, and pruning decisions for `alfars-finmath`. Financial/mathematical model derivations and independent Python oracle tolerances live in [finmath-models.md](../../reference/finmath-models.md).

### Lint & Dependency Compliance Baseline
- `#![forbid(unsafe_code)]`, `no_build_rs = true`, strict L0 `deny` lint baseline ([l0/README.md](../../architecture/modules/l0/README.md)) with zero `#[allow(...)]` in production code.
- Sole external dependency: `libm` (exclusively owned workspace-wide via `tools/policy.toml`). Zero workspace crate dependencies.
- All functions are `#[must_use]`, pure, stateless, point-in-time deterministic, and guarantee **zero `±Inf` outputs and zero panics** (invalid, non-finite, arbitrage-violating, or non-convergent inputs return `f64::NAN`).

---

## 1. Probability Distributions (`dist.rs`)

```rust
#[must_use]
pub fn norm_cdf(x: f64) -> f64;

#[must_use]
pub fn norm_pdf(x: f64) -> f64;

#[must_use]
pub fn norm_inv_scalar(p: f64) -> f64;

#[must_use]
pub fn student_t_cdf_scalar(x: f64, df: f64) -> f64;
```

### Domain Contracts
- `norm_inv_scalar(p)`: defined strictly on `0.0 < p < 1.0`; returns `f64::NAN` for `p <= 0.0`, `p >= 1.0`, or non-finite `p`.
- `student_t_cdf_scalar(x, df)`: requires finite `x` and finite `df > 0.0`; otherwise `f64::NAN`.

---

## 2. Option Pricing, Greeks & Implied Volatility (`option.rs`)

```rust
pub const DEFAULT_BS_IV_MIN_VOL: f64 = 1e-4;
pub const DEFAULT_BS_IV_MAX_VOL: f64 = 5.0;

#[must_use]
pub fn bs_call_price_and_vega(
    spot: f64,
    strike: f64,
    rf: f64,
    tau: f64,
    sigma: f64,
) -> (f64, f64);

#[must_use]
pub fn bs_call_scalar(spot: f64, strike: f64, tau: f64, vol: f64, rf: f64, q: f64) -> f64;

#[must_use]
pub fn bs_put_scalar(spot: f64, strike: f64, tau: f64, vol: f64, rf: f64, q: f64) -> f64;

#[must_use]
pub fn bs_delta_scalar(spot: f64, strike: f64, tau: f64, vol: f64, rf: f64, q: f64) -> f64;

#[must_use]
pub fn bs_option_delta_scalar(
    spot: f64,
    strike: f64,
    tau: f64,
    vol: f64,
    rf: f64,
    q: f64,
    is_call: bool,
) -> f64;

#[must_use]
pub fn bs_gamma_scalar(spot: f64, strike: f64, tau: f64, vol: f64, rf: f64, q: f64) -> f64;

#[must_use]
pub fn bs_vega_scalar(spot: f64, strike: f64, tau: f64, vol: f64, rf: f64, q: f64) -> f64;

#[must_use]
pub fn bs_theta_scalar(spot: f64, strike: f64, tau: f64, vol: f64, rf: f64, q: f64) -> f64;

#[must_use]
pub fn bs_implied_vol_scalar(
    option_price: f64,
    spot: f64,
    strike: f64,
    rf: f64,
    tau: f64,
    min_vol: f64,
    max_vol: f64,
) -> f64;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BsOptionIvParams {
    pub option_price: f64,
    pub spot: f64,
    pub strike: f64,
    pub rf: f64,
    pub q: f64,
    pub tau: f64,
    pub is_call: bool,
    pub min_vol: f64,
    pub max_vol: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Black76IvParams {
    pub option_price: f64,
    pub forward: f64,
    pub strike: f64,
    pub tau: f64,
    pub rf: f64,
    pub is_call: bool,
    pub min_vol: f64,
    pub max_vol: f64,
}

#[must_use]
pub fn bs_implied_vol_option_scalar(p: BsOptionIvParams) -> f64;

#[must_use]
pub fn black76_iv_scalar(p: Black76IvParams) -> f64;

#[must_use]
pub fn bachelier_iv_scalar(
    option_price: f64,
    forward: f64,
    strike: f64,
    tau: f64,
    rf: f64,
    is_call: bool,
) -> f64;
```

### Domain Contracts
- Black-Scholes / Black-76 require strictly positive `spot`/`forward`, `strike`, `tau`, `vol` (`0 < min_vol < max_vol`), and option prices strictly within no-arbitrage bounds `[price(min_vol), price(max_vol)]`; violations return `f64::NAN`.
- `bachelier_iv_scalar` permits zero or negative `forward` and `strike`; requires `tau > 0.0`, finite `rf`, and arbitrage-valid `option_price`.

---

## 3. Fixed Income & Cashflows (`fixed_income.rs`)

```rust
pub const DEFAULT_CASHFLOW_IRR_LOW: f64 = -0.95;
pub const DEFAULT_CASHFLOW_IRR_HIGH: f64 = 5.0;

#[must_use]
pub fn bond_ytm_scalar_with_inclusive(
    price: f64,
    remain_years: f64,
    redemption: f64,
    avg_coupon: f64,
    continuous: bool,
    redemption_inclusive: bool,
) -> f64;

#[must_use]
pub fn cashflow_irr_scalar(
    dirty_price: f64,
    cashflows: &[f64],
    times_years: &[f64],
    low: f64,
    high: f64,
) -> f64;
```

### Domain Contracts
- `cashflow_irr_scalar` requires `cashflows.len() == times_years.len()`, non-empty slices, finite positive `dirty_price`, `low > -1.0`, and `low < high`; otherwise `f64::NAN`.

---

## 4. Convertible Bonds (`convertible.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TfBinomialCbParams {
    pub spot: f64,
    pub conv_price: f64,
    pub face: f64,
    pub redemp: f64,
    pub tau: f64,
    pub rf: f64,
    pub vol: f64,
    pub credit_spread: f64,
    pub n_steps: usize,
    pub call_trigger_cv: f64,
    pub call_start_time: f64,
    pub call_price: f64,
    pub put_start_time: f64,
    pub put_price: f64,
    pub coupon: f64,
    pub final_coupon_included: bool,
}

#[must_use]
pub fn tf_binomial_cb_scalar(p: TfBinomialCbParams) -> f64;
```

### Domain Contracts
- Evaluates Tsiveriotis-Fernandes split-discounting convertible bond value; requires finite inputs, `spot > 0.0`, `conv_price > 0.0`, `face > 0.0`, `tau > 0.0`, `vol > 0.0`, and `n_steps >= 1`; otherwise returns `f64::NAN`.

---

## 5. Structural Credit (`credit.rs`)

```rust
#[must_use]
pub fn merton_dd_scalar(
    equity: f64,
    debt: f64,
    equity_vol: f64,
    rf: f64,
    horizon: f64,
) -> f64;
```

### Domain Contracts
- Requires finite strictly positive `equity`, `debt`, `equity_vol`, `horizon`, and finite `rf`; non-convergent or invalid inputs return `f64::NAN`.

---

## 6. Surface Pruning & Direct-Cut Migration Summary

### Deleted (Zero External Callers)
- `bond_ytm_scalar` (superseded by `bond_ytm_scalar_with_inclusive`)
- `bs_put_delta_scalar` (superseded by `bs_option_delta_scalar(..., is_call: false)`)

### Direct-Cut Completion (Zero `#[deprecated]` Shims)
- `alfars_core::finmath` has been removed completely; all consumers (`alfars-data`, `alfars-expr`, `alfars-diag`, and `alfars-lab`) depend directly on `alfars-finmath`.
- `alfars-diag` also consumes `alfars_finmath::norm_cdf` for multiple-testing diagnostics, consolidating `libm` exclusively inside `alfars-finmath`.
