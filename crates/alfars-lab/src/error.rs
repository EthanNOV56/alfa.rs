//! Lab-scoped errors (lab-surface §1.1; B4 finalizes payloads).

use std::fmt;

use alfars_contracts::domain_ids::distributed::{DistributedIdError, DistributedResearchErrorCode};

#[derive(Debug, Clone, PartialEq)]
pub enum LabError {
    /// A gate verdict of `Block` rejected the submission/request.
    GateBlocked { reason: String },
    /// Referenced task graph does not exist.
    TaskNotFound,
    /// Rerun/cancel conflicts with the current task lifecycle.
    IdempotencyConflict { task_id: String },
    /// A task node failed because its workstation entry is not wired.
    DependencyFailed { task: String, reason: String },
    /// Recovery from a checkpoint is required before the operation.
    RecoveryRequired { reason: String },
    /// cr-061: universe organ failure (vocabulary/coverage/ingredient) —
    /// user-facing configuration/data error.
    Universe { detail: String },
    /// cr-061: query point beyond the epoch cutoff (fail-closed lookahead,
    /// no silent clamp).
    Lookahead { detail: String },
    /// A declared task/stage allocation cap was exceeded or the allocator
    /// refused a checked reservation. No partial artifact is published.
    ResourceLimit { detail: String },
    /// An external provider may already have processed a paid request, but
    /// no completed source owner was committed. Retrying would risk a second
    /// charge, so the graph execution stops without another request.
    AmbiguousExternalRequest { request_id: String },
    /// Owner-complete Strat request/training/artifact failure.
    Strat(alfars_strat::StratError),
    /// Durable Portfolio/T4 request, source, owner, or execution failure.
    Portfolio(alfars_portfolio::legacy::t4::T4PortfolioError),
    /// Durable Linux/CPU ResearchBundle request, transport, or reopen failure.
    ResearchBundle(super::ResearchBundleError),
    /// Distributed research coordination failure with a stable wire code.
    DistributedResearch {
        code: DistributedResearchErrorCode,
        detail: String,
    },
    /// A persisted owner has an unknown, legacy, or mismatched closed codec.
    UnsupportedFormat { found: String },
    /// Internal contract/programming violation.
    Internal(String),
}

impl fmt::Display for LabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LabError {}

impl From<DistributedIdError> for LabError {
    fn from(error: DistributedIdError) -> Self {
        Self::DistributedResearch {
            code: error.code,
            detail: error.detail,
        }
    }
}

impl From<alfars_warehouse::declarative::DeclarativeWarehouseError> for LabError {
    fn from(error: alfars_warehouse::declarative::DeclarativeWarehouseError) -> Self {
        match error {
            alfars_warehouse::declarative::DeclarativeWarehouseError::Lookahead(detail) => {
                Self::Lookahead { detail }
            }
            other => Self::Internal(other.to_string()),
        }
    }
}
