//! Pure alpha-modeling error taxonomy and pipeline stage identifiers (zero internal deps).

use std::fmt;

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
