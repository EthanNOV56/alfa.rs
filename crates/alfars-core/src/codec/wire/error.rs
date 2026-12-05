//! Pure technical error type for the canonical binary wire codec.

use std::fmt;

/// Technical errors produced by canonical binary wire encoding and decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireError {
    /// Malformed wire bytes, unsupported types (e.g. non-finite `f64`, non-string map keys),
    /// depth exceeded, or schema mismatch during deserialization.
    InvalidInput,
    /// Input bytes decoded syntactically, but were not in canonical byte form
    /// (unsorted/duplicate keys or re-encode mismatch).
    NonCanonical,
    /// Payload size exceeded `max_bytes`, length overflowed, or allocation reservation failed.
    SizeLimit,
    /// Internal invariant failure (such as length pre-pass diverging from encode pass).
    Internal,
}

impl fmt::Display for WireError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput => formatter.write_str("invalid canonical wire input"),
            Self::NonCanonical => formatter.write_str("wire bytes are not in canonical form"),
            Self::SizeLimit => formatter.write_str("canonical wire size limit exceeded"),
            Self::Internal => formatter.write_str("internal canonical wire codec error"),
        }
    }
}

impl std::error::Error for WireError {}
