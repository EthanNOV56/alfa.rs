//! Policy-quarantined legacy execution harnesses bound to L1 `alfars-data`
//! and `alfars-portfolio::legacy::t4` (ADR-015 Stage 1a).
//!
//! External consumers are strictly bounded in `tools/policy.toml` under
//! `[architecture.legacy_quarantine]`. Core modules in `alfars-executor` must
//! never import from this tree.

pub mod account_matrix;
pub mod lob_experiment;
pub mod matching;
pub mod portfolio_t4;
pub mod research;
pub mod serial_matrix;
