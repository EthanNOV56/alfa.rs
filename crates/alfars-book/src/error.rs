//! Feasibility error surface (ADR-013, zero-internal-dependency leaf).

use std::fmt;

/// Error taxonomy for single-book construction and optimization.
#[derive(Debug, Clone, PartialEq)]
pub enum FeasibilityError {
    /// Invalid solver, constraint, axis, or parameter declaration supplied by caller.
    Declaration { reason: String },
    /// Feasible set is empty, solver failed to converge, or post-solve checks exceeded tolerance.
    InfeasibleSet { reason: String },
    /// Requested logical allocation or dimension cap exceeded the caller-supplied budget.
    ResourceLimit {
        requested: usize,
        limit: usize,
        stage: String,
    },
    /// Mutually exclusive constraint declarations conflicted during legacy constraint assembly.
    ConstraintConflict { name: String, version: String },
    /// Post-solve legacy constraint residual exceeded tolerance.
    ConstraintViolation {
        name: String,
        amount: f64,
        threshold: f64,
    },
}

impl fmt::Display for FeasibilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Declaration { reason } => write!(f, "declaration error: {reason}"),
            Self::InfeasibleSet { reason } => write!(f, "infeasible set: {reason}"),
            Self::ResourceLimit {
                requested,
                limit,
                stage,
            } => write!(
                f,
                "resource limit exceeded at {stage}: requested {requested} bytes > limit {limit} bytes"
            ),
            Self::ConstraintConflict { name, version } => {
                write!(f, "constraint conflict on {name} (version {version})")
            }
            Self::ConstraintViolation {
                name,
                amount,
                threshold,
            } => write!(
                f,
                "constraint violation on {name}: amount {amount} exceeds threshold {threshold}"
            ),
        }
    }
}

impl std::error::Error for FeasibilityError {}
