//! Policy-quarantined legacy orchestration & W2/W3 research surfaces (`ADR-020` Stage 1a-ii).
//!
//! Strictly one-way (`legacy -> core`, zero `core -> legacy` back-edges), zero
//! crate-root re-exports, zero inherent `impl` blocks for core nominal types
//! (enforced by `tools/policy.toml` `[architecture.legacy_quarantine]` and
//! `[architecture.legacy_forbid_inherent_impls]`).

pub mod execution_legacy;
pub mod factor_warehouse;
pub mod local_mine_legacy;
pub mod opt_portfolio_legacy;
pub mod research_bundle_legacy;
pub mod strat_legacy;
pub mod task_graph;
