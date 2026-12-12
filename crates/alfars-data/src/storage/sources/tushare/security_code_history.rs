//! CR-179: bounded issuer evidence and an immutable, source-scoped interpretation.
//!
//! Thin facade over pure leaf [`types`] and evidence loader [`loader`].

mod loader;
pub(crate) mod types;

pub(crate) use loader::hash_context;
pub use loader::{
    ACQUISITION_MAX_BYTES, SecurityCodeHistory, inclusive_research_cutoff,
    load_security_code_history, validate_context_axis, validate_context_symbols,
};
pub use types::{
    SECOND_AUTHORITY_OBSERVED, SECOND_MANIFEST_SHA256, SNAPSHOT_DECODE_BYTES,
    SNAPSHOT_OWNER_MAX_BYTES, SecurityCodeHistoryIssuerSnapshot, SecurityCodeHistoryPairSnapshot,
    SecurityCodeHistorySnapshot, deserialize_present_snapshot, snapshot_bytes,
};
