//! L2 pure-compute multi-book portfolio construction & rebalance planning plane
//! (`alfars-portfolio`, ADR-014).
//!
//! Strictly acyclic Rust 2024 core DAG (`error` & `semantics` pure leaves;
//! `target` -> `{error, semantics}`; `blend` -> `error`; `planning` -> `{error, target}`;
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
pub mod error;
pub mod legacy;
pub mod planning;
pub mod semantics;
pub mod target;

pub use blend::{
    BlendedPortfolioTarget, LONG_ONLY_ZERO_TOL, SleeveAllocation, SleeveBlendConfig,
    SleeveBookSlice, blend_sleeves, project_long_only_weights,
};
pub use error::PortfolioError;
pub use planning::{ParentTargetDelta, plan_rebalance_from_snapshot};
pub use semantics::{PositionSemantics, PriceTiming, SemanticsKind};
pub use target::{
    CashEvent, ExecutionStep, OrderSide, RebalancePlan, SettlementTiming, TargetPosition,
};

#[cfg(test)]
mod tests;
