//! `audit`-signed content-addressed `ArtifactClosure` promotion pipeline
//! bridging physically isolated Research (`ResearchRw`) and Production
//! (`ProductionRo`) `FactorWarehouseStore` deployments (ADR-006 Wave 3b).

use std::path::Path;

use alfars_audit::{AuditEngine, AuditError, AuditWalConfig, SignerHandle};
use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_contracts::governance::artifact_closure::{
    ArtifactClosure, ArtifactClosureId, ClosureError, PromotionBinding, PromotionReceipt,
    WarehouseMode,
};
use alfars_core::ids::StorageHandle;
use alfars_core::time::Clock;
#[cfg(not(target_os = "linux"))]
use alfars_persistence::PersistenceStore;
use alfars_persistence::wal::WalOpenMode;
use alfars_persistence::{Checkpoint, CheckpointStore, PersistenceError};
#[cfg(target_os = "linux")]
use alfars_persistence::{
    PersistenceLimits, ResearchLocalPersistenceConfig, ResearchLocalPersistenceStore,
};
use serde::{Deserialize, Serialize};

use crate::store::FactorWarehouseStore;

/// L1 control-plane checkpoint key prefix for promoted immutable closures.
const PROMOTED_CLOSURE_KEY_PREFIX: &str = "artifact-closure/v1/";

/// Canonical L1 checkpoint key for an immutable promoted [`ArtifactClosure`].
pub fn closure_persistence_key(closure_id: &ArtifactClosureId) -> String {
    format!("{PROMOTED_CLOSURE_KEY_PREFIX}{closure_id}")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PromotedClosureBundle {
    closure: ArtifactClosure,
    receipt: PromotionReceipt,
}

fn validate_actor(actor: &str) -> Result<(), ClosureError> {
    if actor.is_empty() || actor.trim() != actor || actor.contains('\0') {
        return Err(ClosureError::InvalidField(
            "promotion actor must be nonempty canonical UTF-8".to_string(),
        ));
    }
    Ok(())
}

fn map_persistence_error(err: PersistenceError) -> ClosureError {
    match err {
        PersistenceError::Conflict(msg)
        | PersistenceError::ResearchConflict(msg)
        | PersistenceError::Collision(msg) => ClosureError::PersistenceConflict(msg),
        PersistenceError::ReadOnlyViolation(msg) => ClosureError::ReadOnlyViolation(msg),
        other => ClosureError::PersistenceError(other.to_string()),
    }
}

/// Promote a sealed [`ArtifactClosure`] out of a `ResearchRw` warehouse.
///
/// 1. Enforces `source.mode() == WarehouseMode::ResearchRw`.
/// 2. Verifies `closure.verify_integrity()?`.
/// 3. Signs and appends an `AuditEventKind::ArtifactPromotion` event via `audit`
///    (failing closed with [`ClosureError::UnsignedPromotion`] when disabled).
/// 4. Persists the canonical `(closure, receipt)` bundle to L1 `CheckpointStore`
///    via `insert_if_absent_exact` (idempotent on exact replay of an already
///    audited promotion, fail-closed on conflicting bytes at the same key).
pub fn promote_closure(
    source: &FactorWarehouseStore,
    closure: &ArtifactClosure,
    target_namespace: &str,
    actor: &str,
    approval: Option<ApprovalId>,
    audit: &mut AuditEngine,
    persistence: &CheckpointStore,
) -> Result<PromotionReceipt, ClosureError> {
    if source.mode() != WarehouseMode::ResearchRw {
        return Err(ClosureError::ReadOnlyViolation(
            "promote_closure requires a ResearchRw source warehouse".to_string(),
        ));
    }
    closure.verify_integrity()?;
    validate_actor(actor)?;
    let binding = PromotionBinding {
        closure_id: closure.id.clone(),
        kind: closure.kind,
        payload_sha256: closure.payload_sha256.clone(),
        source_namespace: closure.source_namespace.clone(),
        target_namespace: target_namespace.to_string(),
        approval,
    };
    binding.validate()?;

    let persistence_key = closure_persistence_key(&closure.id);
    let checkpoint = Checkpoint::new(&persistence_key);

    match persistence.load(&checkpoint) {
        Ok(existing_bytes) => {
            let existing: PromotedClosureBundle =
                serde_json::from_slice(&existing_bytes).map_err(|err| {
                    ClosureError::PersistenceConflict(format!(
                        "existing entry at {persistence_key} is not a valid promotion bundle: {err}"
                    ))
                })?;
            existing.closure.verify_integrity()?;
            existing.receipt.verify(&existing.closure)?;
            if existing.closure != *closure
                || existing.receipt.binding() != binding
                || existing.receipt.actor != actor
                || existing.receipt.persistence_key != persistence_key
            {
                return Err(ClosureError::PersistenceConflict(format!(
                    "conflicting artifact closure already persisted at {persistence_key}"
                )));
            }
            audit.verify_artifact_promotion(&existing.receipt, &existing.closure)?;
            persistence
                .insert_if_absent_exact(&checkpoint, &existing_bytes)
                .map_err(map_persistence_error)?;
            Ok(existing.receipt)
        }
        Err(PersistenceError::NotFound) => {
            let signed =
                audit
                    .record_artifact_promotion(actor, &binding)
                    .map_err(|err| match err {
                        AuditError::UnsignedEvent => {
                            ClosureError::UnsignedPromotion("audit signer is disabled".to_string())
                        }
                        other => ClosureError::AuditError(other.to_string()),
                    })?;
            let receipt = PromotionReceipt::derive(
                &binding,
                actor,
                signed.event_id.0,
                signed.signature.0,
                signed.at.0,
                persistence_key,
            )?;
            let bundle = PromotedClosureBundle {
                closure: closure.clone(),
                receipt: receipt.clone(),
            };
            let bundle_bytes = serde_json::to_vec(&bundle).map_err(|err| {
                ClosureError::SerializationError(format!("promotion bundle encode failed: {err}"))
            })?;
            persistence
                .insert_if_absent_exact(&checkpoint, &bundle_bytes)
                .map_err(map_persistence_error)?;
            Ok(receipt)
        }
        Err(other) => Err(map_persistence_error(other)),
    }
}

/// Admit a promoted [`ArtifactClosure`] into a physically isolated `ProductionRo`
/// warehouse with zero writes to `target`.
///
/// 1. Enforces `target.mode() == WarehouseMode::ProductionRo`.
/// 2. Loads the bounded immutable bundle from L1 `CheckpointStore::load_bounded`.
/// 3. Verifies closure integrity, receipt digest, and exact receipt equality.
/// 4. Cross-checks the L3 `AuditEngine` signed event id, signature, actor,
///    timestamp, and promotion binding.
/// 5. Returns the verified immutable [`ArtifactClosure`].
pub fn admit_promoted_closure(
    target: &FactorWarehouseStore,
    receipt: &PromotionReceipt,
    audit: &AuditEngine,
    persistence: &CheckpointStore,
    max_bytes: usize,
) -> Result<ArtifactClosure, ClosureError> {
    if target.mode() != WarehouseMode::ProductionRo {
        return Err(ClosureError::ModeMismatch(
            "admit_promoted_closure requires a ProductionRo target warehouse".to_string(),
        ));
    }
    let expected_key = closure_persistence_key(&receipt.closure_id);
    if receipt.persistence_key != expected_key {
        return Err(ClosureError::InvalidField(format!(
            "receipt persistence_key `{}` does not match canonical `{expected_key}`",
            receipt.persistence_key
        )));
    }
    let checkpoint = Checkpoint::new(&receipt.persistence_key);
    let bytes = persistence
        .load_bounded(&checkpoint, max_bytes)
        .map_err(map_persistence_error)?;
    let bundle: PromotedClosureBundle = serde_json::from_slice(&bytes).map_err(|err| {
        ClosureError::IntegrityMismatch(format!("persisted promotion bundle decode failed: {err}"))
    })?;
    bundle.closure.verify_integrity()?;
    bundle.receipt.verify(&bundle.closure)?;
    receipt.verify(&bundle.closure)?;
    if bundle.receipt != *receipt {
        return Err(ClosureError::IntegrityMismatch(
            "presented promotion receipt does not match persisted receipt".to_string(),
        ));
    }
    audit.verify_artifact_promotion(receipt, &bundle.closure)?;
    Ok(bundle.closure)
}

/// Opens a durable, bounded promotion [`CheckpointStore`] rooted at `checkpoint_root`.
///
/// On Linux, rejects symlinks and non-directory roots fail-closed, enforces private
/// `0o700` permissions on newly created or empty roots using no-follow descriptor
/// inspection, and opens a bounded [`ResearchLocalPersistenceStore`]. On non-Linux
/// targets, returns an in-memory checkpoint store using the same promotion schema.
#[cfg(target_os = "linux")]
pub fn open_durable_checkpoint_store(
    checkpoint_root: &Path,
    max_admit_bytes: usize,
) -> Result<CheckpointStore, PersistenceError> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};

    use alfars_persistence::fs::unix::{for_each_dir_entry_fd, is_symlink_loop, open_dir_nofollow};

    match std::fs::symlink_metadata(checkpoint_root) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(PersistenceError::InvalidConfig(format!(
                    "checkpoint_root must not be a symlink: {}",
                    checkpoint_root.display()
                )));
            }
            if !meta.is_dir() {
                return Err(PersistenceError::InvalidConfig(format!(
                    "checkpoint_root is not a directory: {}",
                    checkpoint_root.display()
                )));
            }
            let dir_fd = open_dir_nofollow(checkpoint_root).map_err(|err| {
                if is_symlink_loop(&err) {
                    PersistenceError::InvalidConfig(format!(
                        "checkpoint_root must not traverse symlinks: {}",
                        checkpoint_root.display()
                    ))
                } else {
                    PersistenceError::Io(format!("failed to open checkpoint_root: {err}"))
                }
            })?;
            let mut has_entries = false;
            for_each_dir_entry_fd(
                &dir_fd,
                |err| PersistenceError::Io(format!("failed to inspect checkpoint_root: {err}")),
                |_name| {
                    has_entries = true;
                    Ok(())
                },
            )?;
            if !has_entries && (meta.permissions().mode() & 0o7777) != 0o700 {
                std::fs::set_permissions(checkpoint_root, std::fs::Permissions::from_mode(0o700))
                    .map_err(|err| {
                    PersistenceError::Io(format!(
                        "failed to enforce 0700 mode on fresh checkpoint_root: {err}"
                    ))
                })?;
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if let Some(parent) = checkpoint_root.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| {
                    PersistenceError::Io(format!("failed to create checkpoint_root parent: {e}"))
                })?;
            }
            let mut builder = std::fs::DirBuilder::new();
            builder.mode(0o700);
            builder.create(checkpoint_root).map_err(|e| {
                PersistenceError::Io(format!("failed to create checkpoint_root: {e}"))
            })?;
            std::fs::set_permissions(checkpoint_root, std::fs::Permissions::from_mode(0o700))
                .map_err(|e| {
                    PersistenceError::Io(format!("failed to set checkpoint_root mode 0700: {e}"))
                })?;
        }
        Err(err) => {
            return Err(PersistenceError::Io(format!(
                "failed to stat checkpoint_root: {err}"
            )));
        }
    }

    let record_cap = u64::try_from(max_admit_bytes)
        .unwrap_or(u64::MAX)
        .max(16 * 1024 * 1024);
    let state_cap = record_cap.saturating_mul(4).max(64 * 1024 * 1024);
    let task_cap = max_admit_bytes.saturating_mul(4).max(64 * 1024 * 1024);
    let cfg = ResearchLocalPersistenceConfig {
        root: checkpoint_root.to_path_buf(),
        limits: PersistenceLimits {
            max_key_bytes: 512,
            max_record_bytes: record_cap,
            max_records: 4096,
            max_state_bytes: state_cap,
            max_stale_tmp_entries: 64,
            max_task_allocation_bytes: task_cap,
        },
    };
    let local =
        ResearchLocalPersistenceStore::open(&cfg, "alfars.warehouse.promotion.v1".to_string())?;
    Ok(CheckpointStore::from_research_local(&local))
}

/// Opens a promotion [`CheckpointStore`] (in-memory fallback on non-Linux targets).
#[cfg(not(target_os = "linux"))]
pub fn open_durable_checkpoint_store(
    _checkpoint_root: &Path,
    _max_admit_bytes: usize,
) -> Result<CheckpointStore, PersistenceError> {
    let mem = PersistenceStore::new(
        StorageHandle(1),
        "alfars.warehouse.promotion.v1".to_string(),
    );
    Ok(CheckpointStore::new(&mem))
}

/// Opens a promotion [`AuditEngine`] backed by a strict read-write WAL at `wal_path`
/// (creating missing parent directories safely) or an in-memory engine when `wal_path` is `None`.
pub fn open_promotion_audit_engine(
    clock: &dyn Clock,
    signer: SignerHandle,
    wal_path: Option<&Path>,
) -> Result<AuditEngine, AuditError> {
    match wal_path {
        Some(path) => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|err| {
                    AuditError::StorageUnavailable(format!(
                        "failed creating audit_wal_path parent: {err}"
                    ))
                })?;
            }
            let wal_cfg =
                AuditWalConfig::for_path(path.to_path_buf(), WalOpenMode::ReadWriteStrict);
            let (engine, _report) = AuditEngine::with_wal(clock, signer, wal_cfg)?;
            Ok(engine)
        }
        None => Ok(AuditEngine::new(clock, signer, StorageHandle(1))),
    }
}

#[cfg(test)]
mod tests {
    use alfars_core::time::{FrozenClock, Timestamp};

    use super::*;

    #[test]
    fn open_promotion_audit_engine_handles_memory_and_nested_wal() {
        let clock = FrozenClock::new(Timestamp(1_000));
        let mem = open_promotion_audit_engine(&clock, SignerHandle::new(), None).unwrap();
        assert!(mem.verify_wal_chain().unwrap().is_none());

        let tmp = tempfile::tempdir().unwrap();
        let wal_path = tmp.path().join("nested").join("promo.wal");
        let durable =
            open_promotion_audit_engine(&clock, SignerHandle::new(), Some(&wal_path)).unwrap();
        assert!(durable.verify_wal_chain().unwrap().is_some());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn open_durable_checkpoint_store_creates_0700_and_rejects_symlink() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let tmp = tempfile::tempdir().unwrap();
        let ckpt_root = tmp.path().join("checkpoints");
        let store = open_durable_checkpoint_store(&ckpt_root, 1024).unwrap();
        let mode = std::fs::symlink_metadata(&ckpt_root)
            .unwrap()
            .permissions()
            .mode()
            & 0o7777;
        assert_eq!(mode, 0o700);
        store.save(&Checkpoint::new("k"), b"v").unwrap();
        assert_eq!(store.load(&Checkpoint::new("k")).unwrap(), b"v");

        let link = tmp.path().join("ckpt_link");
        symlink(&ckpt_root, &link).unwrap();
        assert!(matches!(
            open_durable_checkpoint_store(&link, 1024),
            Err(PersistenceError::InvalidConfig(_))
        ));
    }
}
