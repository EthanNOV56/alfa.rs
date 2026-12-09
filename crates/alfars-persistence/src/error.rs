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
    /// Invalid physical persistence configuration (root path, limits, or codec settings).
    InvalidConfig(String),
    /// Physical OS filesystem or I/O syscall failure.
    Io(String),
    /// Non-blocking lock contention (`EWOULDBLOCK`/`EAGAIN`) or timeout.
    Busy(String),
    /// Target path already exists during non-replacing publication.
    AlreadyExists(String),
    /// Unsupported binary header magic, wire version, or reserved flags.
    UnsupportedFormat(String),
    /// Byte-level compression failure.
    CompressionFailed(String),
    /// Byte-level decompression failure (corrupted or truncated stream/block).
    DecompressionFailed(String),
    /// Declared or emitted uncompressed byte count exceeded the caller's safety ceiling.
    DecompressionLimitExceeded {
        requested: u64,
        limit: u64,
    },
    /// Physical WAL framing, hash-chain, or sequence integrity violation.
    WalCorruption {
        offset: u64,
        seq: Option<u64>,
        detail: String,
    },
    /// Durable handle requires recovery/reopen before further operations.
    RecoveryRequired(String),
    /// Durability barrier failed after rename, leaving outcome indeterminate until reopen.
    WriteIndeterminate(String),
}

impl fmt::Display for PersistenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PersistenceError::KeyInvalid => write!(f, "invalid content key"),
            PersistenceError::InvalidWarehouseConfig(reason) => {
                write!(f, "invalid storage configuration: {reason}")
            }
            PersistenceError::StorageUnavailable => write!(f, "storage unavailable"),
            PersistenceError::WarehouseNotConfigured => {
                write!(f, "storage backend is not configured")
            }
            PersistenceError::AtomicWriteFailed => write!(f, "atomic write failed"),
            PersistenceError::FingerprintMismatch => write!(f, "fingerprint mismatch"),
            PersistenceError::Integrity(reason) => {
                write!(f, "persistence storage integrity error: {reason}")
            }
            PersistenceError::Collision(reason) => {
                write!(f, "persistence identity collision: {reason}")
            }
            PersistenceError::LimitExceeded(reason) => {
                write!(f, "persistence storage limit exceeded: {reason}")
            }
            PersistenceError::WriterBusy => write!(f, "persistence writer lock is busy"),
            PersistenceError::Conflict(reason) => {
                write!(f, "persistence publication conflict: {reason}")
            }
            PersistenceError::UnsupportedFilesystem(reason) => {
                write!(f, "unsupported persistence filesystem: {reason}")
            }
            PersistenceError::ConcurrentNamespaceUpdate => {
                write!(f, "persistence namespace head changed concurrently")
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
                write!(f, "persistence read-only violation: {reason}")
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
            PersistenceError::InvalidConfig(reason) => {
                write!(f, "invalid persistence configuration: {reason}")
            }
            PersistenceError::Io(reason) => {
                write!(f, "persistence I/O error: {reason}")
            }
            PersistenceError::Busy(reason) => {
                write!(f, "persistence resource is busy: {reason}")
            }
            PersistenceError::AlreadyExists(reason) => {
                write!(f, "persistence target already exists: {reason}")
            }
            PersistenceError::UnsupportedFormat(reason) => {
                write!(f, "unsupported persistence format: {reason}")
            }
            PersistenceError::CompressionFailed(reason) => {
                write!(f, "persistence compression failed: {reason}")
            }
            PersistenceError::DecompressionFailed(reason) => {
                write!(f, "persistence decompression failed: {reason}")
            }
            PersistenceError::DecompressionLimitExceeded { requested, limit } => write!(
                f,
                "persistence decompression limit exceeded: requested {requested} bytes, limit {limit}"
            ),
            PersistenceError::WalCorruption {
                offset,
                seq,
                detail,
            } => match seq {
                Some(seq) => write!(f, "WAL corruption at offset {offset} (seq {seq}): {detail}"),
                None => write!(f, "WAL corruption at offset {offset}: {detail}"),
            },
            PersistenceError::RecoveryRequired(reason) => {
                write!(f, "persistence recovery required: {reason}")
            }
            PersistenceError::WriteIndeterminate(reason) => {
                write!(f, "persistence write outcome indeterminate: {reason}")
            }
        }
    }
}

impl std::error::Error for PersistenceError {}
