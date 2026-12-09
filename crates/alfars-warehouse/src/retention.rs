//! L3 Blob Retention Policy (**Mark**) bridged to L1 `alfars-persistence::blob`
//! Physical Sweep (**Mechanism**) (ADR-009 Stage 3b).
//!
//! Strict Policy vs. Mechanism separation:
//! - **L3 (`alfars-warehouse::retention`) — Mark / Policy**: Computes the exact
//!   reachable SHA-256 digest set from promoted production [`ArtifactClosure`]s,
//!   [`PromotionReceipt`]s, named research baseline pins ([`ResearchBlobPin`]),
//!   and explicit digest pins, validating every closure and digest fail-closed
//!   before authorizing any reclamation.
//! - **L1 (`alfars_persistence::blob::BlobStore::sweep_unreferenced`) — Sweep / Mechanism**:
//!   Executes descriptor-anchored, two-phase no-follow physical reclamation over
//!   `<root>/blobs/sha256/` without embedding any retention policy in L1 and
//!   without disturbing in-flight `<root>/staging/` objects.

use std::collections::{BTreeSet, HashSet};

use alfars_contracts::governance::artifact_closure::{
    ArtifactClosure, PromotionReceipt, WarehouseMode,
};
use alfars_core::ids::is_valid_sha256_hex;
use alfars_persistence::PersistenceError;
use alfars_persistence::blob::{BlobStore, BlobSweepReport};

use crate::storage::FactorWarehouseStore;

/// Named research-side pin retaining a content-addressed SHA-256 blob across sweeps.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResearchBlobPin {
    /// Human-readable non-empty canonical pin label (e.g. `"baseline-ridge-v1"`).
    pub label: String,
    /// Lowercase 64-character SHA-256 hex digest of the pinned blob.
    pub sha256: String,
}

impl ResearchBlobPin {
    /// Constructs and validates a [`ResearchBlobPin`] fail-closed.
    pub fn new(
        label: impl Into<String>,
        sha256: impl Into<String>,
    ) -> Result<Self, PersistenceError> {
        let label = label.into();
        let sha256 = sha256.into();
        validate_pin_label(&label)?;
        validate_sha256_digest(&sha256, "research pin sha256")?;
        Ok(Self { label, sha256 })
    }
}

/// Combined L3 Mark + L1 Sweep reclamation outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarehouseBlobSweepOutcome {
    /// Total distinct reachable SHA-256 digests computed by L3 policy.
    pub reachable_count: usize,
    /// Physical reclamation telemetry returned by L1 [`BlobStore::sweep_unreferenced`].
    pub report: BlobSweepReport,
}

/// Declarative L3 blob retention policy computing reachable CAS digests from
/// promoted production closures, promotion receipts, research pins, and explicit
/// digests before delegating physical deletion to L1 [`BlobStore::sweep_unreferenced`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BlobRetentionPolicy {
    production_closures: Vec<ArtifactClosure>,
    promotion_receipts: Vec<PromotionReceipt>,
    research_pins: Vec<ResearchBlobPin>,
    explicit_digests: BTreeSet<String>,
}

impl BlobRetentionPolicy {
    /// Creates an empty retention policy.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Retains a promoted production [`ArtifactClosure`] (retaining its verified
    /// `payload_sha256` and closure identity digest).
    #[must_use]
    pub fn with_production_closure(mut self, closure: ArtifactClosure) -> Self {
        self.production_closures.push(closure);
        self
    }

    /// Retains all digests referenced by a [`PromotionReceipt`].
    #[must_use]
    pub fn with_promotion_receipt(mut self, receipt: PromotionReceipt) -> Self {
        self.promotion_receipts.push(receipt);
        self
    }

    /// Retains a named research baseline pin.
    #[must_use]
    pub fn with_research_pin(mut self, pin: ResearchBlobPin) -> Self {
        self.research_pins.push(pin);
        self
    }

    /// Retains an explicit 64-char lowercase SHA-256 hex digest.
    #[must_use]
    pub fn with_explicit_digest(mut self, sha256: impl Into<String>) -> Self {
        self.explicit_digests.insert(sha256.into());
        self
    }

    /// Executes the L3 **Mark** phase: validates every retained closure, receipt,
    /// research pin, and explicit digest fail-closed and returns the complete
    /// reachable SHA-256 digest set.
    pub fn compute_reachable_digests(&self) -> Result<HashSet<String>, PersistenceError> {
        let mut reachable = HashSet::new();

        for closure in &self.production_closures {
            closure.verify_integrity().map_err(|err| {
                PersistenceError::Integrity(format!(
                    "retention policy rejected invalid production closure {}: {err}",
                    closure.id
                ))
            })?;
            reachable.insert(closure.payload_sha256.clone());
            reachable.insert(closure.id.as_str().to_owned());
        }

        for receipt in &self.promotion_receipts {
            receipt.binding().validate().map_err(|err| {
                PersistenceError::Integrity(format!(
                    "retention policy rejected invalid promotion receipt {}: {err}",
                    receipt.closure_id
                ))
            })?;
            reachable.insert(receipt.payload_sha256.clone());
            reachable.insert(receipt.closure_id.as_str().to_owned());
        }

        for pin in &self.research_pins {
            validate_pin_label(&pin.label)?;
            validate_sha256_digest(&pin.sha256, "research pin sha256")?;
            reachable.insert(pin.sha256.clone());
        }

        for digest in &self.explicit_digests {
            validate_sha256_digest(digest, "explicit retained digest")?;
            reachable.insert(digest.clone());
        }

        Ok(reachable)
    }

    /// Computes reachable digests via [`Self::compute_reachable_digests`] and
    /// delegates physical reclamation to L1 [`BlobStore::sweep_unreferenced`].
    pub fn sweep_blob_store(
        &self,
        store: &BlobStore,
    ) -> Result<WarehouseBlobSweepOutcome, PersistenceError> {
        let reachable = self.compute_reachable_digests()?;
        let reachable_count = reachable.len();
        let report = store.sweep_unreferenced(&reachable)?;
        Ok(WarehouseBlobSweepOutcome {
            reachable_count,
            report,
        })
    }

    /// Mode-guarded sweep entrypoint enforcing that physical blob reclamation
    /// runs strictly against a [`WarehouseMode::ResearchRw`] warehouse deployment
    /// (failing closed with [`PersistenceError::ReadOnlyViolation`] on
    /// [`WarehouseMode::ProductionRo`]).
    pub fn sweep_for_warehouse(
        &self,
        warehouse: &FactorWarehouseStore,
        store: &BlobStore,
    ) -> Result<WarehouseBlobSweepOutcome, PersistenceError> {
        if warehouse.mode() != WarehouseMode::ResearchRw {
            return Err(PersistenceError::ReadOnlyViolation(
                "blob retention sweep requires a ResearchRw warehouse deployment".into(),
            ));
        }
        self.sweep_blob_store(store)
    }
}

fn validate_pin_label(label: &str) -> Result<(), PersistenceError> {
    if label.is_empty() || label.trim() != label || label.contains('\0') {
        return Err(PersistenceError::InvalidConfig(
            "research blob pin label must be non-empty canonical UTF-8".into(),
        ));
    }
    Ok(())
}

fn validate_sha256_digest(digest: &str, field: &str) -> Result<(), PersistenceError> {
    if !is_valid_sha256_hex(digest) {
        return Err(PersistenceError::Integrity(format!(
            "{field} must be 64 lowercase hexadecimal characters (got {digest:?})"
        )));
    }
    Ok(())
}
