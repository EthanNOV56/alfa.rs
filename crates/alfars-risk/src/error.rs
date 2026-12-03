//! Risk error type (risk-surface §1.1).

#[derive(Debug, Clone, PartialEq)]
pub enum RiskError {
    InvalidInput(String),
    ComputationFailed(String),
    UnregisteredModel,
    ApprovalRequired,
    UnknownModel(crate::model::RiskModelId),
    NoCoverage {
        model: crate::model::RiskModelId,
        at: alfars_core::temporal::Timestamp,
    },
    PriceUnavailable {
        reason: String,
    },
}

impl std::fmt::Display for RiskError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for RiskError {}
