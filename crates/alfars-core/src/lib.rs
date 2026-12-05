//! L0a foundation crate for `alfa.rs`.
//!
//! Holds zero-heavy-dependency primitives, temporal/calendar types, bounded
//! JSON/canonical-JSON/binary-wire codecs, scalar/digest IDs, runtime build
//! provenance, and transitional OS filesystem helpers. Pure financial domain
//! contracts live in L0b `alfars-contracts`.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::panic))]

pub mod codec;
pub mod fs_util;
pub mod ids;
pub mod provenance;
pub mod time;
