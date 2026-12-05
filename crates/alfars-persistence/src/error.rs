//! Persistence error type (persistence-surface §1.1).

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum PersistenceError {
    KeyInvalid,
    InvalidWarehouseConfig(String),
    StorageUnavailable,
    WarehouseNotConfigured,
    AtomicWriteFailed,
    FingerprintMismatch,
    Integrity(String),
    Collision(String),
    LimitExceeded(String),
    WriterBusy,
    Conflict(String),
    UnsupportedFilesystem(String),
    ConcurrentNamespaceUpdate,
    NotFound,
    Internal(String),
    InvalidResearchConfig(String),
    ResearchStoreBusy,
    ResearchUnsupportedFilesystem(String),
    ResearchUnsupportedFormat(String),
    ResearchIntegrity(String),
    ResearchConflict(String),
    ResearchLimitExceeded {
        stage: String,
        requested: u64,
        limit: u64,
    },
    ResearchIo(String),
    ResearchRecoveryRequired(String),
    ResearchWriteIndeterminate(String),
    AuthorityBusy,
    AuthorityBindingMismatch(String),
    ReadOnlyViolation(String),
    TransferIntegrity(String),
    TransferLimit {
        stage: String,
        requested: u64,
        limit: u64,
    },
}

impl fmt::Display for PersistenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PersistenceError::KeyInvalid => write!(f, "invalid content key"),
            PersistenceError::InvalidWarehouseConfig(reason) => {
                write!(f, "invalid factor warehouse configuration: {reason}")
            }
            PersistenceError::StorageUnavailable => write!(f, "storage unavailable"),
            PersistenceError::WarehouseNotConfigured => {
                write!(f, "factor warehouse is not configured")
            }
            PersistenceError::AtomicWriteFailed => write!(f, "atomic write failed"),
            PersistenceError::FingerprintMismatch => write!(f, "fingerprint mismatch"),
            PersistenceError::Integrity(reason) => {
                write!(f, "factor warehouse integrity error: {reason}")
            }
            PersistenceError::Collision(reason) => {
                write!(f, "factor warehouse identity collision: {reason}")
            }
            PersistenceError::LimitExceeded(reason) => {
                write!(f, "factor warehouse limit exceeded: {reason}")
            }
            PersistenceError::WriterBusy => write!(f, "factor warehouse writer is busy"),
            PersistenceError::Conflict(reason) => {
                write!(f, "factor warehouse publication conflict: {reason}")
            }
            PersistenceError::UnsupportedFilesystem(reason) => {
                write!(f, "unsupported factor warehouse filesystem: {reason}")
            }
            PersistenceError::ConcurrentNamespaceUpdate => {
                write!(f, "factor warehouse namespace head changed concurrently")
            }
            PersistenceError::NotFound => write!(f, "entry not found"),
            PersistenceError::Internal(msg) => write!(f, "internal persistence error: {msg}"),
            PersistenceError::InvalidResearchConfig(reason) => {
                write!(f, "invalid research-local configuration: {reason}")
            }
            PersistenceError::ResearchStoreBusy => write!(f, "research-local store is busy"),
            PersistenceError::ResearchUnsupportedFilesystem(reason) => {
                write!(f, "unsupported research-local filesystem: {reason}")
            }
            PersistenceError::ResearchUnsupportedFormat(reason) => {
                write!(f, "unsupported research-local format: {reason}")
            }
            PersistenceError::ResearchIntegrity(reason) => {
                write!(f, "research-local integrity error: {reason}")
            }
            PersistenceError::ResearchConflict(reason) => {
                write!(f, "research-local conflict: {reason}")
            }
            PersistenceError::ResearchLimitExceeded {
                stage,
                requested,
                limit,
            } => write!(
                f,
                "research-local limit exceeded at {stage}: requested {requested}, limit {limit}"
            ),
            PersistenceError::ResearchIo(reason) => {
                write!(f, "research-local I/O error: {reason}")
            }
            PersistenceError::ResearchRecoveryRequired(reason) => {
                write!(f, "research-local recovery required: {reason}")
            }
            PersistenceError::ResearchWriteIndeterminate(reason) => {
                write!(f, "research-local write indeterminate: {reason}")
            }
            PersistenceError::AuthorityBusy => {
                write!(f, "distributed research authority is busy")
            }
            PersistenceError::AuthorityBindingMismatch(reason) => {
                write!(
                    f,
                    "distributed research authority binding mismatch: {reason}"
                )
            }
            PersistenceError::ReadOnlyViolation(reason) => {
                write!(f, "factor warehouse read-only violation: {reason}")
            }
            PersistenceError::TransferIntegrity(reason) => {
                write!(f, "research transfer integrity error: {reason}")
            }
            PersistenceError::TransferLimit {
                stage,
                requested,
                limit,
            } => write!(
                f,
                "research transfer limit exceeded at {stage}: requested {requested}, limit {limit}"
            ),
        }
    }
}

impl std::error::Error for PersistenceError {}

impl From<alfars_contracts::domain_ids::warehouse::WarehouseIdError> for PersistenceError {
    fn from(error: alfars_contracts::domain_ids::warehouse::WarehouseIdError) -> Self {
        match error {
            alfars_contracts::domain_ids::warehouse::WarehouseIdError::Integrity(reason) => {
                Self::Integrity(reason)
            }
            alfars_contracts::domain_ids::warehouse::WarehouseIdError::LimitExceeded(reason) => {
                Self::LimitExceeded(reason)
            }
        }
    }
}
