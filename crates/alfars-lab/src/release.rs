//! Release/rollback rituals and deployment records (lab-surface §1.3;
//! algo lab-orchestration A-06).

use alfars_contracts::domain_ids::audit::{ApprovalId, ArchiveId};
use alfars_core::time::{DateRange, Timestamp};

/// Release plan. B4 finalizes `version`/`config_version` as required inputs:
/// design 14 F44/G19 bind the release version with the config version before
/// the deploy ritual may run.
#[derive(Debug, Clone, PartialEq)]
pub struct ReleasePlan {
    pub release_id: String,
    pub version: String,
    pub config_version: String,
    pub target: String,
    pub shadow: bool,
    pub takeover_steps: Vec<ReleaseStep>,
    pub window: DateRange,
    pub rollback: RollbackPlan,
    pub approval: Option<ApprovalId>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReleaseStep {
    pub name: String,
    pub kind: ReleaseStepKind,
    pub status: StepStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReleaseStepKind {
    Canary,
    Shadow,
    Warmup,
    Cutover,
    Rollback,
    OwnershipTransfer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepStatus {
    Pending,
    Running,
    Succeeded,
    Failed,
    Skipped,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RollbackPlan {
    pub trigger: String,
    pub steps: Vec<String>,
    pub compatibility: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DeploymentRecord {
    pub release_id: String,
    pub version: String,
    pub config_version: String,
    pub env_diff: Option<String>,
    pub at: Timestamp,
    pub audit_id: ArchiveId,
}
