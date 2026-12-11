//! Policy-quarantined legacy CN-LOB T4 compatibility modules (`ADR-014`).
//!
//! Strictly one-way (`legacy::t4 -> core`), with zero `core -> legacy` back-edges,
//! zero crate-root re-exports, and zero inherent `impl` blocks for core nominal types.

pub mod t4;
