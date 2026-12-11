//! Native zero-internal-dependency error leaf for `alfars-diag` (ADR-016).

use std::fmt;

/// Error taxonomy for ex-post statistical diagnostics and verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiagError {
    /// Generic malformed input, failed integrity/fingerprint check, or violated domain invariant.
    InvalidInput,
    /// Structured validation error carrying a diagnostic message for parameter/shape rejection.
    InvalidParameter(String),
    /// Allocation budget or integer-sizing limit exceeded.
    ResourceLimit,
    /// Internal diagnostics invariant failure.
    Internal,
}

impl fmt::Display for DiagError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput => write!(f, "invalid diagnostics input"),
            Self::InvalidParameter(msg) => f.write_str(msg),
            Self::ResourceLimit => write!(f, "diagnostics resource limit exceeded"),
            Self::Internal => write!(f, "internal diagnostics error"),
        }
    }
}

impl std::error::Error for DiagError {}

impl From<alfars_core::codec::wire::WireError> for DiagError {
    fn from(error: alfars_core::codec::wire::WireError) -> Self {
        match error {
            alfars_core::codec::wire::WireError::InvalidInput
            | alfars_core::codec::wire::WireError::NonCanonical => Self::InvalidInput,
            alfars_core::codec::wire::WireError::SizeLimit => Self::ResourceLimit,
            alfars_core::codec::wire::WireError::Internal => Self::Internal,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::codec::wire::WireError;

    #[test]
    fn display_and_wire_error_conversion_cover_all_variants() {
        assert_eq!(
            DiagError::InvalidInput.to_string(),
            "invalid diagnostics input"
        );
        assert_eq!(
            DiagError::InvalidParameter("bad tolerance".into()).to_string(),
            "bad tolerance"
        );
        assert_eq!(
            DiagError::ResourceLimit.to_string(),
            "diagnostics resource limit exceeded"
        );
        assert_eq!(
            DiagError::Internal.to_string(),
            "internal diagnostics error"
        );

        assert_eq!(
            DiagError::from(WireError::InvalidInput),
            DiagError::InvalidInput
        );
        assert_eq!(
            DiagError::from(WireError::NonCanonical),
            DiagError::InvalidInput
        );
        assert_eq!(
            DiagError::from(WireError::SizeLimit),
            DiagError::ResourceLimit
        );
        assert_eq!(DiagError::from(WireError::Internal), DiagError::Internal);
    }
}
