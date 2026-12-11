//! Native pure-compute error taxonomy for `alfars-portfolio` (pure leaf, 0 internal deps).

use std::fmt;

use alfars_core::ids::InstrumentId;

/// Domain error returned by pure-compute `alfars-portfolio` core primitives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PortfolioError {
    /// Invalid dimension, non-finite or out-of-range scalar, empty input,
    /// unsorted/duplicate axis, unnormalized weights, or invalid snapshot/config.
    InvalidInput { detail: String },
    /// Duplicate instrument encountered within a target position set or sleeve axis.
    DuplicateInstrument { instrument: InstrumentId },
    /// Sleeve rebalance schedules or axes are misaligned (e.g., mismatched first
    /// rebalance instant, non-strictly-increasing timestamps, or no active book).
    ScheduleMismatch { detail: String },
    /// Missing, non-positive, or non-finite price required for valuation or sizing.
    PriceUnavailable { reason: String },
    /// Planned buy notional exceeds available spendable cash plus sell proceeds.
    BudgetMismatch { detail: String },
    /// Requested allocation, date count, asset count, or cell count exceeded
    /// caller-supplied limits or reservation failed.
    ResourceLimit { detail: String },
    /// Internal structural invariant violation.
    Internal { reason: String },
}

impl fmt::Display for PortfolioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { detail } => write!(f, "invalid portfolio input: {detail}"),
            Self::DuplicateInstrument { instrument } => {
                write!(
                    f,
                    "duplicate instrument in portfolio input: {}",
                    instrument.as_u64()
                )
            }
            Self::ScheduleMismatch { detail } => write!(f, "portfolio schedule mismatch: {detail}"),
            Self::PriceUnavailable { reason } => write!(f, "price unavailable: {reason}"),
            Self::BudgetMismatch { detail } => write!(f, "portfolio budget mismatch: {detail}"),
            Self::ResourceLimit { detail } => {
                write!(f, "portfolio resource limit exceeded: {detail}")
            }
            Self::Internal { reason } => write!(f, "internal portfolio error: {reason}"),
        }
    }
}

impl std::error::Error for PortfolioError {}
