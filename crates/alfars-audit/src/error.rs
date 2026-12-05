//! Audit error type (audit-surface §1.1).

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum AuditError {
    UnsignedEvent,
    StorageUnavailable,
    QueryDegraded,
    ValidationFailed,
    Internal(String),
}

impl fmt::Display for AuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AuditError::UnsignedEvent => write!(f, "unsigned event rejected"),
            AuditError::StorageUnavailable => write!(f, "audit storage unavailable"),
            AuditError::QueryDegraded => write!(f, "audit query degraded"),
            AuditError::ValidationFailed => write!(f, "audit validation failed"),
            AuditError::Internal(msg) => write!(f, "internal audit error: {msg}"),
        }
    }
}

impl std::error::Error for AuditError {}

impl From<alfars_contracts::domain_ids::audit::AuditIdError> for AuditError {
    fn from(_: alfars_contracts::domain_ids::audit::AuditIdError) -> Self {
        AuditError::ValidationFailed
    }
}
