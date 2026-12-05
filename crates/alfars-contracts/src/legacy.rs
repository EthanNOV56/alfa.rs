//! Quarantined legacy DTO surface pending L1 `alfars-data` cleanup (ADR-007).
//!
//! **NO NEW CONSUMERS**: enforced mechanically by `tools/check_policy.py`
//! (`[architecture.legacy_quarantine]` in `tools/policy.toml`).
//!
//! Exit condition: delete this entire module once L1 `alfars-data` migrates
//! its misplaced L2 replay/pricing modules (`lob_replay.rs`, `portfolio_pricing.rs`,
//! `execution_rules.rs`, `account_market.rs` portfolio error paths) into L2
//! `alfars-portfolio` / `alfars-executor`.

pub mod exec_decls;
pub mod portfolio_t4_dto;
