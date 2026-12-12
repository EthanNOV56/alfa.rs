//! Registry-bound expression construction (CR-100 / expr I-49..I-51).

mod check;
mod normalize;
mod types;

pub(crate) use normalize::{ParameterLiteral, evaluate_parameter_literal, is_ts_rsquare_bivariate};
pub use types::{
    CheckedExpr, ExprStructuralStats, OperatorConstructionClosureEntry, WarmupRequirements,
};
pub(crate) use types::{NodeSupport, compute_node_supports};
