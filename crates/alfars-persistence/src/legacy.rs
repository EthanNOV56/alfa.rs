//! Policy-quarantined legacy persistence adapters (ADR-009 Stage 1).
//!
//! Modules under `legacy/` are allowlisted per crate in `tools/policy.toml`,
//! may depend strictly on core `alfars-persistence` modules (zero core → legacy
//! back-edges), and may never define inherent `impl` blocks on core types.

pub mod lab_compat;
pub mod research_transfer;
#[cfg(any(windows, test))]
pub mod worker_protocol;
