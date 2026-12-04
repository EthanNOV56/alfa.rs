//! Durable Factor Warehouse vertical slice (L3):
//!
//! Consolidates the storage engine (`storage`), Phase Two family/cohort/OOS/
//! similarity statistics (`diag`), and append-only factor/family decision
//! replay (`audit`) behind a single cohesive L3 crate while keeping L1
//! `alfars-persistence` and L2 `alfars-diag` free of warehouse/DataFusion bloat.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::panic))]

pub mod audit;
pub mod diag;
pub mod storage;

pub use audit::{
    DecisionEventId, FactorCurrentState, FactorDecisionEvent, FactorDecisionInput,
    FactorDecisionKind, FamilyDecisionEvent, FamilyDecisionInput, FamilyDecisionKind,
    replay_factor_decisions, replay_family_decisions,
};
pub use diag::*;
pub use storage::*;
