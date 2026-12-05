//! `audit`-signed content-addressed `ArtifactClosure` promotion pipeline
//! bridging physically isolated Research (`ResearchRw`) and Production
//! (`ProductionRo`) `FactorWarehouseStore` deployments (ADR-006 Wave 3b).

use alfars_audit::{
    AuditEngine, AuditError, AuditEventKind, AuditPayload, AuditQuery, EventId, SignatureId,
};
use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_contracts::governance::artifact_closure::{
    ArtifactClosure, ArtifactClosureId, ClosureError, PromotionBinding, PromotionReceipt,
    WarehouseMode,
};
use alfars_persistence::{Checkpoint, CheckpointStore, PersistenceError};
use serde::{Deserialize, Serialize};

use crate::storage::FactorWarehouseStore;

/// L1 control-plane checkpoint key prefix for promoted immutable closures.
pub const PROMOTED_CLOSURE_KEY_PREFIX: &str = "artifact-closure/v1/";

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

fn verify_audit_binding(
    audit: &AuditEngine,
    receipt: &PromotionReceipt,
    closure: &ArtifactClosure,
) -> Result<(), ClosureError> {
    let query = AuditQuery {
        period: None,
        kinds: vec![AuditEventKind::ArtifactPromotion],
        actor: Some(receipt.actor.clone()),
        subject: Some(closure.id.as_str().to_string()),
        consumer: None,
        archive_id: None,
        limit: None,
    };
    let result = audit.query(&query);
    let expected_event_id = EventId(receipt.audit_event_id);
    let expected_signature = SignatureId(receipt.audit_signature_id);
    let event = result
        .events
        .iter()
        .find(|ev| ev.event_id == expected_event_id)
        .ok_or_else(|| {
            ClosureError::AuditBindingMismatch(format!(
                "signed audit event {} for closure {} not found",
                receipt.audit_event_id, closure.id
            ))
        })?;
    if event.signature != expected_signature {
        return Err(ClosureError::AuditBindingMismatch(format!(
            "audit signature mismatch for event {}: expected {}, found {}",
            receipt.audit_event_id, expected_signature.0, event.signature.0
        )));
    }
    if event.at.0 != receipt.audit_timestamp || event.actor != receipt.actor {
        return Err(ClosureError::AuditBindingMismatch(
            "audit event actor or timestamp does not match promotion receipt".to_string(),
        ));
    }
    let AuditPayload::ArtifactPromotion(binding) = &event.payload else {
        return Err(ClosureError::AuditBindingMismatch(
            "audit event payload is not ArtifactPromotion".to_string(),
        ));
    };
    if binding.closure_id != closure.id
        || binding.kind != closure.kind
        || binding.payload_sha256 != closure.payload_sha256
        || binding.source_namespace != closure.source_namespace
        || binding.target_namespace != receipt.target_namespace
        || binding.approval != receipt.approval
    {
        return Err(ClosureError::AuditBindingMismatch(
            "audit promotion binding does not match closure and receipt".to_string(),
        ));
    }
    Ok(())
}

/// Promote a sealed [`ArtifactClosure`] out of a `ResearchRw` warehouse.
///
/// 1. Enforces `source.mode() == WarehouseMode::ResearchRw`.
/// 2. Verifies `closure.verify_integrity()?`.
/// 3. Signs and appends an [`AuditEventKind::ArtifactPromotion`] event via `audit`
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
            verify_audit_binding(audit, &existing.receipt, &existing.closure)?;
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
    verify_audit_binding(audit, receipt, &bundle.closure)?;
    Ok(bundle.closure)
}
