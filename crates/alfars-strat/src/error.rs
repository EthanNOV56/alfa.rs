use crate::stream::L3Degradation;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum StratError {
    ContractViolation {
        detail: String,
    },
    FitInput {
        detail: String,
    },
    WeightConflict {
        detail: String,
    },
    DegradedFit {
        degradation: L3Degradation,
    },
    Model {
        detail: String,
    },
    UnknownModel(crate::model::ModelId),
    InvalidRequest {
        detail: String,
    },
    OwnerMismatch {
        detail: String,
    },
    ModelRegistrationConflict {
        id: crate::model::ModelId,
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
        stage: crate::StratStage,
    },
    Internal {
        detail: String,
    },
}

impl fmt::Display for StratError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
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
