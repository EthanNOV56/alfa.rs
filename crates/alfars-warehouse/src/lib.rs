//! Durable Factor Warehouse vertical slice (L3):
//!
//! Consolidates the storage engine (`storage`), Phase Two family/cohort/OOS/
//! similarity statistics (`diag`), append-only factor/family decision replay
//! (`audit`), and `audit`-signed `ArtifactClosure` promotion (`promotion`)
//! behind a single cohesive L3 crate with zero direct `datafusion`/`tokio`
//! dependencies and physical Research (`ResearchRw`) / Production
//! (`ProductionRo`) isolation.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::panic))]

pub mod audit;
pub mod diag;
pub mod promotion;
pub mod retention;
pub mod storage;

pub use alfars_contracts::governance::artifact_closure::{
    ARTIFACT_CLOSURE_FORMAT_VERSION, ArtifactClosure, ArtifactClosureId, ArtifactClosureIdInputs,
    ArtifactClosureInput, ArtifactKind, ClosureError, PromotionBinding, PromotionReceipt,
    WarehouseMode,
};
pub use audit::{
    DecisionEventId, FactorCurrentState, FactorDecisionEvent, FactorDecisionInput,
    FactorDecisionKind, FamilyDecisionEvent, FamilyDecisionInput, FamilyDecisionKind,
    replay_factor_decisions, replay_family_decisions,
};
pub use diag::*;
pub use promotion::{
    PROMOTED_CLOSURE_KEY_PREFIX, admit_promoted_closure, closure_persistence_key, promote_closure,
};
pub use retention::{BlobRetentionPolicy, ResearchBlobPin, WarehouseBlobSweepOutcome};
pub use storage::*;
