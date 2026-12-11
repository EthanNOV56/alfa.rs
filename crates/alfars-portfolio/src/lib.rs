//! L2 pure-compute multi-book portfolio construction & rebalance planning plane
//! (`alfars-portfolio`, ADR-014).
//!
//! Strictly acyclic Rust 2024 core DAG (`error` & `semantics` pure leaves;
//! `target` -> `{error, semantics}`; `blend`, `valuation`, `deadzone`, `rounding` -> `error`;
//! `planning` -> `{error, semantics, target, rounding, valuation, deadzone}`;
//! plus one-way policy-quarantined `legacy::t4 -> {blend, target, error}`),
//! `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet (`9/21` locked crates),
//! minimal 3-prod / 0-dev Cargo dependency profile (zero `alfars-book`, zero L1 deps),
//! and zero crate-root legacy re-exports.

#![forbid(unsafe_code)]
#![deny(unreachable_pub, unused_crate_dependencies)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod blend;
pub mod deadzone;
pub mod error;
pub mod legacy;
pub mod planning;
pub mod rounding;
pub mod semantics;
pub mod target;
pub mod valuation;

pub use blend::{
    BlendedPortfolioTarget, LONG_ONLY_ZERO_TOL, SleeveAllocation, SleeveBlendConfig,
    SleeveBookSlice, blend_sleeves, project_long_only_weights,
};
pub use deadzone::{DeadzoneSummary, FULL_EXIT_WEIGHT_EPS, apply_weight_deadzone_into};
pub use error::PortfolioError;
pub use planning::{
    IntegerParentIntent, IntegerTargetPlan, OrderIntentInput, ParentTargetDelta,
    PlannedOrderIntent, PortfolioRebalanceConfig, PortfolioRebalanceOutput,
    plan_integer_parent_intents, plan_order_intent, plan_portfolio_rebalance,
    plan_rebalance_from_snapshot, weights_to_target_positions,
};
pub use rounding::{
    LotRoundingPolicy, floor_integer_lots, floor_quantity, max_lots_for_cap, round_order_qty,
    round_target_shares, round_to_board_lot,
};
pub use semantics::{PositionSemantics, PriceTiming, SemanticsKind};
pub use target::{
    CashEvent, ExecutionStep, OrderSide, RebalancePlan, SettlementTiming, TargetPosition,
};
pub use valuation::{ValuationSummary, mark_to_market_into, strict_marked_nav};

#[cfg(test)]
mod tests;
