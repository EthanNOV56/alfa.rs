//! Decoupled research portfolio optimization (`BookSpec`, `OptResult`) and
//! closed-loop drifted-weight account backtesting (`AF-021..025`).

pub(crate) mod cov_dispatch;
mod runner;
mod solve;
mod spec;

pub(crate) use runner::{is_rebalance_day, resolve_rebalance_anchor_from_dates};
pub use runner::{run_closed_loop_opt_backtest, run_research_opt};
pub(crate) use solve::remap_canonical_1d;
pub use spec::{
    ClosedLoopBacktestResult, LaggedPlaneInput, OptDiagnostics, OptSummary, OptTradeRow,
    ResearchCovModel, ResearchOptExtras, ResearchOptResult, ResearchOptSolver, ResearchOptSpec,
    ResearchSignalInput, RiskBudgetsSpec, normalize_rebalance_anchor, parse_rebalance_anchor_date,
};
