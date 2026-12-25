//! Pure alpha-modeling error taxonomy and pipeline stage identifiers.

use std::fmt;

use alfars_learn::LearnError;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StratStage {
    OwnerReplay,
    InputMaterialization,
    BuiltinFit,
    NativeTraining,
    ModelPersistence,
    SignalAssembly,
    OwnerEncoding,
    DiagComparison,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StratError {
    FitInput {
        detail: String,
    },
    Model {
        detail: String,
    },
    InvalidRequest {
        detail: String,
    },
    FeatureDisabled {
        feature: &'static str,
        hint: &'static str,
    },
    OwnerMismatch {
        detail: String,
    },
    ArtifactMismatch {
        detail: String,
    },
    LegacyStratRecord,
    UnsupportedFormat {
        found: u16,
    },
    ResourceLimit {
        requested: u64,
        limit: u64,
        stage: StratStage,
    },
    Internal {
        detail: String,
    },
}

impl fmt::Display for StratError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FeatureDisabled { feature, hint } => {
                write!(f, "optional feature `{feature}` is disabled: {hint}")
            }
            _ => write!(f, "{self:?}"),
        }
    }
}

impl std::error::Error for StratError {}

impl From<alfars_contracts::alpha::signal::SignalError> for StratError {
    fn from(error: alfars_contracts::alpha::signal::SignalError) -> Self {
        Self::Internal {
            detail: error.to_string(),
        }
    }
}

impl From<LearnError> for StratError {
    fn from(error: LearnError) -> Self {
        match error {
            LearnError::InvalidInput { detail } => Self::InvalidRequest { detail },
            LearnError::Model { detail } => Self::Model { detail },
            LearnError::FeatureDisabled { feature, hint } => {
                Self::FeatureDisabled { feature, hint }
            }
            LearnError::ResourceLimit { requested, limit } => Self::ResourceLimit {
                requested,
                limit,
                stage: StratStage::NativeTraining,
            },
            LearnError::Internal { detail } => Self::Internal { detail },
        }
    }
}
