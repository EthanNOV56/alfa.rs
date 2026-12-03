//! Relaxation ladder surface (L3-P3, cr-l3-008 A-06).

use alfars_audit::ApprovalId;
use alfars_core::temporal::Timestamp;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelaxLadder {
    pub steps: Vec<RelaxStep>,
    pub max_levels: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelaxStep {
    pub category: RelaxCategory,
    pub upper_limit: f64,
    pub requires_approval: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelaxCategory {
    PositionCap,
    GroupCap,
    FactorExposure,
    Turnover,
    Leverage,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelaxEvent {
    pub at: Timestamp,
    pub level: usize,
    pub step: RelaxStep,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub reason: String,
    pub approval: Option<ApprovalId>,
}

pub use alfars_core::contracts::strat_risk_ids::RelaxEventId;
