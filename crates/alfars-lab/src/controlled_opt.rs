//! CR-150: sealed-score controlled T2 replay, Strat A-30.
use super::*;
use alfars_book::{ClarabelSolverDeclaration, LongOnlyControls};
use alfars_core::time::{ResearchCtx, Timestamp, VisibilityCtx};
use alfars_executor::legacy::serial_matrix::{
    ControlledChunkBudget, ControlledChunkInput, ControlledMatrixSession,
};
use alfars_risk::{DailyStyleDeclaration, LedoitWolfDeclaration};

#[path = "controlled_opt_full_period.rs"]
pub(super) mod full_period;

fn controls() -> LongOnlyControls {
    LongOnlyControls {
        max_position: 0.05,
        one_way_turnover_limit: 0.10,
        industry_active_bound: 0.02,
        style_active_bound: 0.10,
        risk_aversion: 1.0,
        position_tracking_penalty: 0.1,
        turnover_penalty: 0.0,
        solver: ClarabelSolverDeclaration {
            tolerance: 1e-8,
            max_iterations: 500,
        },
    }
}
