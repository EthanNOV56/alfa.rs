//! Parallel multi-factor matrix evaluation, dynamic PIT universe masks, and
//! raw expression parity evaluation (`ADR-020`).

mod chunked;
mod eval;
mod raw;
mod types;
mod universe;

pub use chunked::{ChunkedFactorEvalOptions, ChunkedFactorEvalOutcome};
pub use eval::run_factor_matrix;
pub(crate) use raw::eval_lagged_expr_aligned;
pub use raw::{
    eval_raw_factor_matrix, eval_raw_factor_matrix_many, plan_field_chunks,
    universe_members_dynamic,
};
#[cfg(test)]
pub(crate) use types::direction_of;
pub use types::{
    FactorMatrixCandidate, FactorMatrixFailure, FactorMatrixOutcome, FactorMatrixPanelMeta,
    FactorMatrixRequest, FactorMatrixResource, FactorMatrixTimings, FactorMatrixValue,
    FactorMatrixValueMeta, RawFactorMatrixManyOutput, RawFactorMatrixOutput, UniverseStatsOutput,
    reject_label_only_ops,
};
pub use universe::{compute_universe_stats, eval_universe_mask_matrix, eval_universe_masks_matrix};
