//! Parameter governance (risk-surface §1.7; algo stress-governance A-03/A-04).

use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_contracts::domain_ids::strat_risk::RelaxEventId;

#[derive(Debug, Clone, PartialEq)]
pub struct GovernanceRule {
    pub param: String,
    pub owner: String,
    pub approval_required: bool,
    pub version: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamChangeStatus {
    Draft,
    PendingApproval,
    Approved,
    Rejected,
    Applied,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParamChangeRequest {
    pub param: String,
    pub old_value: String,
    pub new_value: String,
    pub requester: String,
    pub reason: String,
    pub relax_event: Option<RelaxEventId>,
    pub approval: Option<ApprovalId>,
    pub status: ParamChangeStatus,
}
