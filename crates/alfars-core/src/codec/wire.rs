//! Closed, deterministic canonical binary wire codec.
//!
//! Encodes a typed value tree with fixed tags (`0..=8`), big-endian lengths and
//! numeric payloads, strictly byte-sorted object keys, and exact round-trip
//! re-encode verification on decode.

mod decode;
mod encode;
mod error;

pub use decode::{decode_canonical_wire, decode_canonical_wire_bounded};
pub use encode::{canonical_wire, canonical_wire_bounded, canonical_wire_len};
pub use error::WireError;

pub(crate) const MAX_WIRE_DEPTH: usize = 128;

pub(crate) const TAG_NULL: u8 = 0;
pub(crate) const TAG_FALSE: u8 = 1;
pub(crate) const TAG_TRUE: u8 = 2;
pub(crate) const TAG_I64: u8 = 3;
pub(crate) const TAG_U64: u8 = 4;
pub(crate) const TAG_F64: u8 = 5;
pub(crate) const TAG_STRING: u8 = 6;
pub(crate) const TAG_ARRAY: u8 = 7;
pub(crate) const TAG_OBJECT: u8 = 8;
