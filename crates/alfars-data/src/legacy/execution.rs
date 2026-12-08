//! Policy-quarantined L2 execution, portfolio pricing, and LOB replay modules
//! (ADR-008 Stage 1c).
//!
//! Allowed external consumers are strictly bounded in `tools/policy.toml`
//! under `[architecture.legacy_quarantine]."alfars_data::legacy::execution"`.

pub mod account_market;
pub mod execution_rules;
/// CR-187: bounded real-corpus reader for the opt-in LOB assumption experiment.
pub mod lob_experiment;
pub mod lob_replay;
pub mod portfolio_pricing;

#[cfg(any(test, feature = "test-support"))]
pub use account_market::real_account_test_owners;
pub use account_market::*;
