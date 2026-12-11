//! Policy-quarantined downstream compatibility DTOs (ADR-012; temporary, deletion-bound).
//!
//! Strictly one-way `legacy -> core` (`crate::cov::RiskModelId` + L0 only).
//! Zero crate-root re-exports and zero inherent `impl` blocks on core types.

pub mod book_compat;
