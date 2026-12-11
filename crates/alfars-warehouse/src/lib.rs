//! Durable Factor Warehouse vertical slice (L3):
//!
//! Consolidates the storage engine (`storage`), Phase Two family/cohort/OOS/
//! similarity statistics (`diag`), blob retention sweep (`retention`), and
//! `audit`-signed `ArtifactClosure` promotion (`promotion`) behind a single
//! cohesive L3 crate with zero direct `datafusion`/`tokio` dependencies and
//! physical Research (`ResearchRw`) / Production (`ProductionRo`) isolation.
//!
//! Factor and hypothesis-family lifecycle decision ledgers & deterministic replay
//! are owned by L3 Depth-0 `alfars-audit::factor_decision` (ADR-017).

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::panic))]

pub mod diag;
pub mod promotion;
pub mod retention;
pub mod storage;

pub use alfars_contracts::governance::artifact_closure::{
    ARTIFACT_CLOSURE_FORMAT_VERSION, ArtifactClosure, ArtifactClosureId, ArtifactClosureIdInputs,
    ArtifactClosureInput, ArtifactKind, ClosureError, PromotionBinding, PromotionReceipt,
    WarehouseMode,
};
pub use diag::*;
pub use promotion::{
    PROMOTED_CLOSURE_KEY_PREFIX, admit_promoted_closure, closure_persistence_key, promote_closure,
};
pub use retention::{BlobRetentionPolicy, ResearchBlobPin, WarehouseBlobSweepOutcome};
pub use storage::*;
