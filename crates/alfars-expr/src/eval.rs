//! Evaluation engine (L2-P2; cr-l2-007 A-09/A-15).
//!
//! Daily batch evaluation consumes one data `Panel`; scalar columns are
//! resolved through that panel's canonical field read surface.

mod batch_cse;
mod engine;
mod factor_value;
mod ops_cs;
mod ops_panel;
mod ops_ts;
mod partition;
mod types;

pub use factor_value::{FactorValue, lag_factor_panel_once, operator_output_hygiene};
pub use partition::ScalarPartition;
pub use types::{
    CheckedInputRequirement, EvalEngine, ExprInput, Participation, PreparedEvalRequest,
    scalar_cache_slots,
};
