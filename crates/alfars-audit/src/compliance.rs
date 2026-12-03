//! Compliance register and disclosure binding (audit-surface §1.5).

use alfars_core::ids::DatasetHandle;
use alfars_core::temporal::Timestamp;

use super::ApprovalId;

#[derive(Debug, Clone, PartialEq)]
pub struct DataAuthorization {
    pub dataset: DatasetHandle,
    pub purpose: String,
    pub scope: String,
    pub valid_from: Timestamp,
    pub valid_to: Option<Timestamp>,
    pub forwarding_allowed: bool,
    pub approval: ApprovalId,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ComplianceRegister {
    pub entries: Vec<DataAuthorization>,
    pub version: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObligationStatus {
    Pending,
    Due,
    Filed,
    Waived,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RegulatoryObligation {
    pub obligation_id: String,
    pub trigger: String,
    pub deadline: Timestamp,
    pub status: ObligationStatus,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DisclosureBinding {
    pub report_name: String,
    pub derived_from: Vec<String>,
    pub caliber: String,
    pub manual_override_forbidden: bool,
}
