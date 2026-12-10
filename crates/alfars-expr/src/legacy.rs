//! Policy-quarantined misplaced L3 governance and portfolio-weight carriers (ADR-010).
//!
//! Strictly one-way isolation enforced by `tools/policy.toml`:
//! - Zero `core -> legacy` imports.
//! - Zero crate-root `pub use` re-exports in `crates/alfars-expr/src/lib.rs`.
//! - Zero inherent `impl <CoreType>` blocks inside `crates/alfars-expr/src/legacy/`.

mod contract_decls;

pub mod factor_warehouse;
pub mod qcut;
pub mod registry;
