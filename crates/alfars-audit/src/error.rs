//! Native error domain for L3 `alfars-audit` (ADR-017).

use std::fmt;

use alfars_contracts::domain_ids::audit::AuditIdError;

/// Native error domain for L3 `alfars-audit`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuditError {
    /// Append attempted while `SignerHandle` is disabled (fail-closed).
    UnsignedEvent,
    /// Domain invariant, payload schema, digest, transition, or reconciliation check failed.
    ValidationFailed,
    /// Underlying durable storage (`AuditWalLog` / L1 `WalStore`) is unavailable, busy,
    /// read-only, corrupt, or failed an I/O durability operation.
    StorageUnavailable(String),
    /// Internal invariant failure (e.g. poisoned mutex, counter overflow, allocation/codec fault).
    Internal(String),
}

impl fmt::Display for AuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsignedEvent => write!(f, "unsigned event rejected"),
            Self::ValidationFailed => write!(f, "audit validation failed"),
            Self::StorageUnavailable(msg) => write!(f, "audit storage unavailable: {msg}"),
            Self::Internal(msg) => write!(f, "internal audit error: {msg}"),
        }
    }
}

impl std::error::Error for AuditError {}

impl From<AuditIdError> for AuditError {
    fn from(_: AuditIdError) -> Self {
        Self::ValidationFailed
    }
}
