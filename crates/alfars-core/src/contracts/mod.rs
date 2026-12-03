//! Shared cross-layer contract DTOs so all workspace crates remain strictly acyclic.

pub mod audit_ids;
pub mod diag_ids;
pub mod distributed_ids;
pub mod exec;
pub mod exec_decls;
pub mod expr_ids;
pub mod matrix;
pub mod opt_ids;
pub mod portfolio_t4;
pub mod risk_exec_facts;
pub mod signal;
pub mod strat_risk_ids;

pub use matrix::{AlignedMatrix, MatrixError, MatrixRole, MissingReason, TimeAxis};
pub use signal::{
    InfoSet, MappingShape, SignConvention, Signal, SignalArtifactRef, SignalCtx, SignalError,
    SignalHealth, SignalMapping, SignalValues,
};
