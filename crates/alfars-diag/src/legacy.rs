//! Policy-quarantined legacy diagnostic harnesses (ADR-016).
//!
//! Confines all remaining `alfars-data` and `alfars-executor::legacy::serial_matrix`
//! dependencies outside the pure-compute core DAG. Zero crate-root re-exports and
//! zero `core -> legacy` back-edges are enforced mechanically by `tools/check_policy.py`.

pub mod factor_evidence;
pub mod screen;
