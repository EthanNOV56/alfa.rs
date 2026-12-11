//! Pure-compute risk error leaf (zero internal crate dependencies; ADR-012).

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RiskError {
    /// Caller-supplied dimensions, axes, parameters, fingerprints, or budget caps are invalid.
    InvalidInput(String),
    /// A numerical kernel encountered non-finite intermediates, singular/non-PSD failure,
    /// or a broken postcondition during computation.
    ComputationFailed(String),
}

impl fmt::Display for RiskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(detail) => write!(f, "invalid risk input: {detail}"),
            Self::ComputationFailed(detail) => write!(f, "risk computation failed: {detail}"),
        }
    }
}

impl std::error::Error for RiskError {}
