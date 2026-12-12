//! Error constructors, persistence error mapping, and L0a `Sha256Sink`
//! cryptographic digest helpers (Depth-0 pure leaf, ADR-021).

use std::io::Write;

use serde::Serialize;

use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::{Sha256Hex, is_valid_sha256_hex};
use alfars_lab::LabError;
use alfars_persistence::PersistenceError;

pub(crate) const FORMAT_VERSION: u16 = 1;

pub(crate) fn distributed_error(
    code: DistributedResearchErrorCode,
    detail: impl Into<String>,
) -> LabError {
    LabError::DistributedResearch {
        code,
        detail: detail.into(),
    }
}

pub(crate) fn distributed_persistence_error(error: PersistenceError) -> LabError {
    let detail = error.to_string();
    let code = match error {
        PersistenceError::InvalidResearchConfig(_)
        | PersistenceError::InvalidWarehouseConfig(_)
        | PersistenceError::InvalidConfig(_)
        | PersistenceError::KeyInvalid
        | PersistenceError::ReadOnlyViolation(_) => DistributedResearchErrorCode::InvalidRequest,
        PersistenceError::ResearchUnsupportedFormat(_) | PersistenceError::UnsupportedFormat(_) => {
            DistributedResearchErrorCode::UnsupportedVersion
        }
        PersistenceError::ResearchUnsupportedFilesystem(_)
        | PersistenceError::UnsupportedFilesystem(_) => {
            DistributedResearchErrorCode::UnsupportedCapability
        }
        PersistenceError::NotFound => DistributedResearchErrorCode::NotFound,
        PersistenceError::ResearchLimitExceeded { .. }
        | PersistenceError::DecompressionLimitExceeded { .. }
        | PersistenceError::LimitExceeded(_) => DistributedResearchErrorCode::ResourceLimit,
        PersistenceError::AuthorityBusy
        | PersistenceError::ResearchStoreBusy
        | PersistenceError::WriterBusy
        | PersistenceError::Busy(_) => DistributedResearchErrorCode::AuthorityBusy,
        PersistenceError::AuthorityBindingMismatch(_) => {
            DistributedResearchErrorCode::AuthorityBindingMismatch
        }
        PersistenceError::ResearchConflict(_)
        | PersistenceError::Conflict(_)
        | PersistenceError::Collision(_)
        | PersistenceError::AlreadyExists(_)
        | PersistenceError::ConcurrentNamespaceUpdate => DistributedResearchErrorCode::Conflict,
        PersistenceError::ResearchIntegrity(_)
        | PersistenceError::Integrity(_)
        | PersistenceError::FingerprintMismatch
        | PersistenceError::CompressionFailed(_)
        | PersistenceError::DecompressionFailed(_)
        | PersistenceError::WalCorruption { .. }
        | PersistenceError::ResearchRecoveryRequired(_)
        | PersistenceError::RecoveryRequired(_)
        | PersistenceError::ResearchWriteIndeterminate(_)
        | PersistenceError::WriteIndeterminate(_) => DistributedResearchErrorCode::Integrity,
        PersistenceError::ResearchIo(_) | PersistenceError::Io(_) => {
            DistributedResearchErrorCode::CoordinatorUnavailable
        }
        PersistenceError::Internal(_) => DistributedResearchErrorCode::Internal,
    };
    distributed_error(code, detail)
}

pub(crate) fn valid_sha256(value: &str) -> bool {
    is_valid_sha256_hex(value)
}

pub(crate) fn sha256_bytes(bytes: &[u8]) -> Result<[u8; 32], LabError> {
    let mut sink = Sha256Sink::new();
    sink.write_all(bytes).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::Internal,
            format!("SHA-256 digest write failed: {error}"),
        )
    })?;
    Ok(sink.finish().1)
}

pub(crate) fn sha256_hex_bytes(bytes: &[u8]) -> Result<String, LabError> {
    Ok(Sha256Hex::<()>::from_bytes(sha256_bytes(bytes)?).into_inner())
}

pub(crate) fn hash_canonical_bytes<T: Serialize>(
    domain: &[u8],
    value: &T,
) -> Result<[u8; 32], LabError> {
    let bytes = serde_json::to_vec(value).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::Internal,
            format!("distributed owner encoding failed: {error}"),
        )
    })?;
    let mut sink = Sha256Sink::new();
    sink.write_all(domain)
        .and_then(|()| sink.write_all(&(bytes.len() as u64).to_be_bytes()))
        .and_then(|()| sink.write_all(&bytes))
        .map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::Internal,
                format!("distributed canonical digest write failed: {error}"),
            )
        })?;
    Ok(sink.finish().1)
}

pub(crate) fn hash_canonical<T: Serialize>(domain: &[u8], value: &T) -> Result<String, LabError> {
    Ok(Sha256Hex::<()>::from_bytes(hash_canonical_bytes(domain, value)?).into_inner())
}

pub(crate) fn identity_digest(domain: &[u8], fields: &[&[u8]]) -> Result<String, LabError> {
    let mut sink = Sha256Sink::new();
    sink.write_all(domain)
        .and_then(|()| sink.write_all(&(fields.len() as u64).to_be_bytes()))
        .map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::Internal,
                format!("distributed identity digest header failed: {error}"),
            )
        })?;
    for field in fields {
        sink.write_all(&(field.len() as u64).to_be_bytes())
            .and_then(|()| sink.write_all(field))
            .map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::Internal,
                    format!("distributed identity digest field failed: {error}"),
                )
            })?;
    }
    Ok(Sha256Hex::<()>::from_bytes(sink.finish().1).into_inner())
}
