//! Risk assessment report (risk-surface §1.1; algo risk-model A-02).

use alfars_core::temporal::Timestamp;

use super::model::RiskModelId;

#[derive(Debug, Clone, PartialEq)]
pub struct PredictedRealizedDiff {
    pub predicted: f64,
    pub realized: f64,
    pub diff: f64,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RiskAssessment {
    pub at: Timestamp,
    pub model: RiskModelId,
    pub total_risk: f64,
    pub systematic_risk: f64,
    pub specific_risk: f64,
    pub exposures: Vec<super::model::Exposure>,
    pub factor_contributions: Vec<(String, f64)>,
    pub r_squared: f64,
    pub predicted_vs_realized: Option<PredictedRealizedDiff>,
}
