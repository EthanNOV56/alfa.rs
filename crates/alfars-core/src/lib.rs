//! L0 foundation crate for `alfa.rs`.
//!
//! Holds zero-heavy-dependency primitives, temporal/calendar types, bounded
//! JSON/canonical-JSON/binary-wire codecs, OS filesystem helpers, runtime build
//! provenance, and shared cross-layer identity/contract DTOs so all higher
//! crates form a strictly acyclic DAG.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::panic))]

pub mod codec;
pub mod contracts;
pub mod finmath;
pub mod fs_util;
pub mod ids;
pub mod provenance;
pub mod time;
