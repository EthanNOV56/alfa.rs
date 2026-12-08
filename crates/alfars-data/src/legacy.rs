//! Policy-quarantined legacy L2/L3/A-share-specific modules (ADR-008).
//!
//! External callers are mechanically allowlisted in `tools/policy.toml` via
//! `tools/check_policy.py`. No new external callers or features may be added
//! here; modules exit this quarantine as downstream consumers migrate to their
//! authoritative L2/L3/L4 crates.

pub mod execution;
pub mod research;
