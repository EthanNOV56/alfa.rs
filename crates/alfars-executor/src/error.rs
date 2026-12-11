//! Native zero-dependency execution error leaf (ADR-015 Stage 1a).

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecError {
    /// Target weight, quantity, or plan structure violates execution invariants.
    InvalidTarget,
    /// Referenced order identifier is not present in the active order set.
    UnknownOrder,
    /// Referenced account identifier is not registered.
    UnknownAccount,
    /// Execution timestamp violates research cutoff or visibility boundary.
    CutoffViolation,
    /// Conflicting replay detected under an existing idempotency key.
    IdempotencyConflict,
    /// Simulated or external venue rejection.
    Venue,
    /// Available cash plus settlement proceeds cannot fund a buy fill.
    InsufficientFunds,
    /// Available position quantity cannot cover a sell fill.
    InsufficientPosition,
    /// Allocation cap, cell budget, or numeric sizing limit exceeded.
    ResourceLimit(String),
    /// Unsupported wire, schema, or serialization format encountered.
    UnsupportedFormat(String),
    /// Provenance, owner identity, or continuation axis mismatch.
    OwnerMismatch(String),
    /// Negative, non-finite, or otherwise invalid cost/fee parameter.
    InvalidCost(String),
    /// General validation or internal execution invariant failure.
    Internal(String),
}

impl fmt::Display for ExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTarget => write!(f, "invalid target"),
            Self::UnknownOrder => write!(f, "unknown order"),
            Self::UnknownAccount => write!(f, "unknown account"),
            Self::CutoffViolation => write!(f, "cutoff violation"),
            Self::IdempotencyConflict => write!(f, "idempotency conflict"),
            Self::Venue => write!(f, "venue error"),
            Self::InsufficientFunds => write!(f, "insufficient funds"),
            Self::InsufficientPosition => write!(f, "insufficient position"),
            Self::ResourceLimit(msg) => write!(f, "executor resource limit: {msg}"),
            Self::UnsupportedFormat(msg) => write!(f, "unsupported executor format: {msg}"),
            Self::OwnerMismatch(msg) => write!(f, "executor owner mismatch: {msg}"),
            Self::InvalidCost(msg) => write!(f, "invalid execution cost: {msg}"),
            Self::Internal(msg) => write!(f, "internal executor error: {msg}"),
        }
    }
}

impl std::error::Error for ExecError {}
