//! Shared L0 scalar identity primitives, generic SHA-256 hex digest IDs,
//! and pure frequency/field-key parsing helpers.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        missing_debug_implementations,
        clippy::derive_partial_eq_without_eq,
        clippy::trivially_copy_pass_by_ref,
        clippy::must_use_candidate,
        clippy::missing_const_for_fn,
    )
)]

pub mod digest;
pub mod field_key;
pub mod scalar;

#[cfg(test)]
mod tests;

pub use digest::{DigestIdError, Sha256Hex, is_valid_sha256_hex, validate_sha256_hex};
pub use field_key::{parse_freq, split_field};
pub use scalar::{
    DataVersion, DatasetHandle, InstrumentId, SchemaVersion, SourceId, StorageHandle,
};
