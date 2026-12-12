//! Compounding NAV-sized long-only account execution kernel (AF-024).
//!
//! Provides exact two-phase sell-then-buy settlement with strict non-negative
//! cash conservation, geometric compounding NAV, optional integer-lot execution,
//! optional square-root market-impact slippage, and closed-loop drifted-weight
//! optimizer replay.

mod continuous;
mod lot;
pub(crate) mod t2_slice;
mod types;

pub use alfars_portfolio::LotRoundingPolicy;
pub use continuous::{
    settle_continuous_rebalance, settle_continuous_rebalance_with_fees,
    settle_signed_continuous_rebalance,
};
pub use lot::{
    run_nav_account_closed_loop, run_nav_account_weights, settle_lot_rebalance_step,
    settle_lot_rebalance_step_with_fees, settle_signed_lot_rebalance_step,
};
pub use t2_slice::{
    FixedBooksizeAdditive, NoExecutionReason, SerialMatrixGrossNetOutput, SerialMatrixOutput,
    SignedFactorKernelOutput, T2SizingMode, WeightRowState,
    serial_matrix_signed_factor_writeoff_with_schedule_and_skip,
    serial_matrix_signed_general_writeoff, serial_matrix_t2_slice, serial_matrix_t2_slice_gross,
};
pub use types::{
    ContinuousSettlement, LotSettlement, NavAccountConfig, NavAccountOutput, RebalanceSchedule,
    resolve_limit_rule_for_schedule,
};
