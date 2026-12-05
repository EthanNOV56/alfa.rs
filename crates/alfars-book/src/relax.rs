//! Relaxation ladder surface (L3-P3, cr-l3-008 A-06).

use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_core::time::Timestamp;
use serde::{Deserialize, Serialize};

pub use alfars_contracts::governance::decision_facts::RelaxCategory;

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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelaxEvent {
    pub at: Timestamp,
    pub level: usize,
    pub step: RelaxStep,
    pub reason: String,
    pub approval: Option<ApprovalId>,
}

pub use alfars_contracts::domain_ids::strat_risk::RelaxEventId;
