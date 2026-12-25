//! Lab-scoped errors (ADR-020 Stratum-0 pure leaf: zero crate-internal or legacy imports).

use std::fmt;

use alfars_contracts::domain_ids::distributed::{DistributedIdError, DistributedResearchErrorCode};

/// Stable domain category for legacy T4 portfolio errors, decoupling `error.rs`
/// from the quarantined T4 portfolio error type while preserving exact
/// Python exception classification in `crates/alfars-py/src/conversions.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LabPortfolioErrorKind {
    InvalidRequest,
    UnsupportedFormat,
    MissingOwner,
    UnsupportedCapability,
    ResourceLimit,
    OwnerConflict,
    Internal,
}

/// Durable Linux/CPU ResearchBundle request, transport, and reopen error domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResearchBundleError {
    InvalidRequest {
        detail: String,
    },
    UnsupportedFormat {
        found: String,
    },
    PlatformIncompatible {
        found: String,
    },
    Integrity {
        detail: String,
    },
    Conflict {
        detail: String,
    },
    SourceNotFound,
    MissingOwner {
        id: String,
    },
    ResourceLimit {
        stage: String,
        requested: u64,
        limit: u64,
    },
    Io {
        detail: String,
    },
    RecoveryRequired {
        detail: String,
    },
}

impl fmt::Display for ResearchBundleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for ResearchBundleError {}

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
    Portfolio {
        kind: LabPortfolioErrorKind,
        detail: String,
    },
    /// Durable Linux/CPU ResearchBundle request, transport, or reopen failure.
    ResearchBundle(ResearchBundleError),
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

impl From<alfars_learn::LearnError> for LabError {
    fn from(error: alfars_learn::LearnError) -> Self {
        Self::Strat(error.into())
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
