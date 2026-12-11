//! Temporary policy-quarantined legacy modules (ADR-013).
//!
//! Access is restricted via `tools/policy.toml [architecture.legacy_quarantine]`.
//! Core `alfars-book` modules must never depend on `crate::legacy::*`, and crate root
//! `lib.rs` must never re-export symbols from this subtree.

pub mod neutral_qp;
pub mod optimizer;
