//! L2 pure-compute single-book portfolio construction & optimization plane (`alfars-book`, ADR-013).
//!
//! Covers both lightweight Clarabel-free heuristic allocation (`heuristic`) and constrained
//! linearly constrained convex QP (`ZeroConeT` + `NonnegativeConeT` only; zero SOCP cones),
//! exact dual-bisection/active-set KKT projection, Spinu Newton / Roncalli CCD risk budgeting
//! with hierarchical group budget resolution, single-section constraint/alpha/pinning/drift/
//! hysteresis preparation (`prep`), and projected long-only controls (`clarabel` and `amd`
//! isolated exclusively here). Strictly acyclic Rust 2024 layout (`error` <- `{numerics, book,
//! heuristic, erc}`; `{error, numerics}` <- `{prep, kkt}`; `{error, numerics, kkt}` <- `qp` <-
//! `controls`; plus one-way policy-quarantined `legacy::{optimizer, neutral_qp}`),
//! `#![forbid(unsafe_code)]`, zero L1 dependencies, and zero crate-root legacy re-exports.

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
    )
)]

pub mod book;
pub mod controls;
pub mod erc;
pub mod error;
pub mod heuristic;
pub mod kkt;
pub mod legacy;
mod numerics;
pub mod prep;
pub mod qp;

pub use book::{
    Book, BookId, BookSource, ConstraintDeclId, ConstraintSource, ConstraintViolation,
    NumericalQualityMarkers, RelaxCategory, RelaxEvent, RelaxStep, SolveStatus,
};
pub use controls::{
    LongOnlyControlOutput, LongOnlyControls, ProjectedLongOnlyControlInput,
    solve_projected_long_only_controls,
};
pub use erc::{
    GroupRiskBudgetSpec, RiskBudgetSolution, group_labels_row_from_ids, resolve_group_risk_budgets,
    solve_risk_budget,
};
pub use error::FeasibilityError;
pub use heuristic::{
    HeuristicWeights, SignalAllocation, SignalMatrixView, signal_to_weights, tie_break_hash,
};
pub use kkt::{KktSolveParams, solve_kkt_section, solve_l1_capped_simplex};
pub use prep::{
    AlphaTransform, AssetBoxInputs, DisqualifiedPolicy, PortfolioMode, PreparedSection,
    RebalanceHysteresisInput, SectionPrepInput, adjust_turnover_cap_for_feasibility,
    apply_off_rebalance_hard_exits, drift_weights_causal, effective_max_weights,
    min_feasible_turnover, pinned_disqualified_weight, prepare_section,
    should_rebalance_hysteresis, transform_alpha,
};
pub use qp::{
    ClarabelSolverDeclaration, ResearchQpCovariance, ResearchQpMode, ResearchQpProblem,
    ResearchQpSolution, solve_research_qp,
};

#[cfg(test)]
mod tests;
