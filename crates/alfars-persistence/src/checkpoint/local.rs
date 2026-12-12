//! Checked durable research-local persistence (CR-091; ADR-009 `ALFARS-CKPT-V2`).
//!
//! This is deliberately a distinct handle from [`super::PersistenceStore`].
//! The in-memory store remains process-local and infallible to construct; this
//! handle owns a lifetime filesystem lock and routes every observation and
//! mutation through a checked error channel using the lean `ALFARS-CKPT-V2`
//! snapshot wire format storing strictly `(schema, checkpoints)`.

mod codec;
mod store;

pub use codec::PersistenceLimits;
pub use store::{ResearchLocalPersistenceConfig, ResearchLocalPersistenceStore};
