//! Temporary policy-quarantined downstream constraint and reporting DTOs (ADR-012).
//!
//! Retained strictly for active allowlisted callers in `alfars-book` (`DEBT-081`),
//! `alfars-diag` (`MeasurementInput::Risk`), and `alfars-lab` until downstream ADRs
//! absorb or retire them.

use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;

use crate::cov::RiskModelId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ConstraintDeclId(pub u64);

impl ConstraintDeclId {
    pub const fn new(v: u64) -> Self {
        Self(v)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintKind {
    MaxPosition,
    MinPosition,
    MaxLeverage,
    MaxTurnover,
    CashFloor,
    MarginFloor,
    FactorExposure,
    Group,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GroupDecl {
    pub members: Vec<InstrumentId>,
    pub min_weight: Option<f64>,
    pub max_weight: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConstraintDecl {
    pub id: ConstraintDeclId,
    pub name: String,
    pub kind: ConstraintKind,
    pub target: f64,
    pub tolerance: Option<f64>,
    pub version: String,
    pub source: String,
    pub group: Option<GroupDecl>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortfolioBudget {
    pub total: f64,
    pub allocations: Vec<(String, f64)>,
    pub leverage_limit: Option<f64>,
    pub turnover_limit: Option<f64>,
    pub version: String,
}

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
