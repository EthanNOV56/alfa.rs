//! Shared L0 scalar identity primitives, generic SHA-256 hex digest IDs,
//! and pure frequency/field-key parsing helpers.

pub mod digest;
pub mod field_key;
pub mod scalar;

#[cfg(test)]
mod tests;

pub use digest::{DigestIdError, Sha256Hex, is_valid_sha256_hex, validate_sha256_hex};
pub use field_key::{FieldName, parse_freq, split_field, stable_category_hash_i64};
pub use scalar::{
    DataVersion, DatasetHandle, InstrumentId, SchemaVersion, SourceId, StorageHandle,
};
