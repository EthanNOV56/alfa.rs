//! Temporary policy-quarantined downstream reporting DTOs (ADR-012 / ADR-013).
//!
//! `DEBT-081` constraint DTOs (`ConstraintDeclId`, `ConstraintKind`, `GroupDecl`,
//! `ConstraintDecl`, `PortfolioBudget`) were retired into `alfars-book` in ADR-013.
//! Retained strictly for `alfars-diag` (`MeasurementInput::Risk`) until the future
//! `alfars-diag` ADR relocates or retires them.

use alfars_core::time::Timestamp;

use crate::cov::RiskModelId;

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Exposure {
    pub model: RiskModelId,
    pub dimension: String,
    pub value: f64,
    pub at: Timestamp,
}

/// Ex-ante risk assessment carrier retained solely for `alfars-diag::MeasurementInput::Risk`.
#[derive(Debug, Clone, PartialEq)]
pub struct RiskAssessment {
    pub at: Timestamp,
    pub model: RiskModelId,
    pub total_risk: f64,
    pub systematic_risk: f64,
    pub specific_risk: f64,
    pub exposures: Vec<Exposure>,
    pub factor_contributions: Vec<(String, f64)>,
    pub r_squared: f64,
}
