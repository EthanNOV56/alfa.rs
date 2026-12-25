//! Error taxonomy for pure-compute L2a causal ML/DL primitives in `alfars-learn`.

use std::fmt;

/// Structured error type returned by `alfars-learn` training, scheduling, and inference APIs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LearnError {
    /// Caller supplied invalid hyperparameters, dimensions, or non-finite inputs.
    InvalidInput { detail: String },
    /// Underlying model estimation, serialization, or inference failed.
    Model { detail: String },
    /// Requested optional capability (e.g., `nn`) was not compiled into this build.
    FeatureDisabled {
        feature: &'static str,
        hint: &'static str,
    },
    /// Bounded memory, row, or artifact size limit exceeded.
    ResourceLimit { requested: u64, limit: u64 },
    /// Unexpected internal invariant failure.
    Internal { detail: String },
}

impl LearnError {
    /// Constructs a `LearnError::FeatureDisabled` with an actionable rebuild hint.
    #[must_use]
    pub const fn feature_disabled(feature: &'static str, hint: &'static str) -> Self {
        Self::FeatureDisabled { feature, hint }
    }

    pub(crate) fn invalid(detail: impl Into<String>) -> Self {
        Self::InvalidInput {
            detail: detail.into(),
        }
    }
}

impl fmt::Display for LearnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { detail } => write!(f, "invalid learn input: {detail}"),
            Self::Model { detail } => write!(f, "learn model error: {detail}"),
            Self::FeatureDisabled { feature, hint } => {
                write!(f, "optional feature `{feature}` is disabled: {hint}")
            }
            Self::ResourceLimit { requested, limit } => {
                write!(f, "learn resource limit exceeded: {requested} > {limit}")
            }
            Self::Internal { detail } => write!(f, "internal learn error: {detail}"),
        }
    }
}

impl std::error::Error for LearnError {}
