//! Pure-Rust scalar financial mathematics solvers shared identically across
//! Stage-1 DataSpec derived DSL (`alfars-data`), Stage-2 Expr DSL (`alfars-expr`),
//! ex-post multiple-testing diagnostics (`alfars-diag`), and research orchestration (`alfars-lab`).
//!
//! Pure-Rust scalar solver root with zero internal workspace dependencies,
//! delegating core special functions to `so-special`.
//!
//! All functions guarantee:
//! - strictly point-in-time, deterministic `f64` evaluation;
//! - zero `±Inf` outputs and zero panics (invalid, arbitrage-violating, or non-convergent inputs
//!   return `f64::NAN`).

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        missing_debug_implementations,
        clippy::derive_partial_eq_without_eq,
        clippy::trivially_copy_pass_by_ref,
        clippy::must_use_candidate,
        clippy::missing_const_for_fn,
    )
)]

pub mod convertible;
pub mod credit;
pub mod dist;
pub mod fixed_income;
pub mod option;

#[cfg(test)]
mod tests;

pub use convertible::{TfBinomialCbParams, tf_binomial_cb_scalar};
pub use credit::merton_dd_scalar;
pub use dist::{norm_cdf, norm_inv_scalar, norm_pdf, student_t_cdf_scalar};
pub use fixed_income::{
    DEFAULT_CASHFLOW_IRR_HIGH, DEFAULT_CASHFLOW_IRR_LOW, bond_ytm_scalar_with_inclusive,
    cashflow_irr_scalar,
};
pub use option::{
    Black76IvParams, BsOptionIvParams, DEFAULT_BS_IV_MAX_VOL, DEFAULT_BS_IV_MIN_VOL,
    bachelier_iv_scalar, black76_iv_scalar, bs_call_price_and_vega, bs_call_scalar,
    bs_delta_scalar, bs_gamma_scalar, bs_implied_vol_option_scalar, bs_implied_vol_scalar,
    bs_option_delta_scalar, bs_put_scalar, bs_theta_scalar, bs_vega_scalar,
};
