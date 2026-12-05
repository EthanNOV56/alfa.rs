//! Generic 64-character lowercase SHA-256 hexadecimal digest identity primitive.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

const SHA256_HEX_LEN: usize = 64;

/// Validation error returned when parsing a canonical 64-char lowercase SHA-256 hex digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DigestIdError {
    InvalidLength { expected: usize, actual: usize },
    InvalidHexByte { index: usize },
}

impl fmt::Display for DigestIdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength { expected, actual } => write!(
                f,
                "invalid SHA-256 hex digest length: expected {expected} bytes, got {actual}"
            ),
            Self::InvalidHexByte { index } => write!(
                f,
                "invalid lowercase hexadecimal byte at index {index} in SHA-256 digest"
            ),
        }
    }
}

impl std::error::Error for DigestIdError {}

/// Validate that `value` is exactly 64 ASCII bytes of strictly lowercase hexadecimal (`0-9`, `a-f`).
pub const fn validate_sha256_hex(value: &str) -> Result<(), DigestIdError> {
    let bytes = value.as_bytes();
    if bytes.len() != SHA256_HEX_LEN {
        return Err(DigestIdError::InvalidLength {
            expected: SHA256_HEX_LEN,
            actual: bytes.len(),
        });
    }
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if !matches!(byte, b'0'..=b'9' | b'a'..=b'f') {
            return Err(DigestIdError::InvalidHexByte { index });
        }
        index += 1;
    }
    Ok(())
}

/// Returns `true` iff `value` is a canonical 64-character lowercase SHA-256 hex digest.
#[must_use]
pub const fn is_valid_sha256_hex(value: &str) -> bool {
    validate_sha256_hex(value).is_ok()
}

/// Phantom-tagged 64-char lowercase hexadecimal SHA-256 digest identity.
///
/// Uses `PhantomData<fn() -> Tag>` and manual trait implementations so `Tag`
/// requires zero trait bounds.
pub struct Sha256Hex<Tag> {
    hex: String,
    _tag: PhantomData<fn() -> Tag>,
}

impl<Tag> Sha256Hex<Tag> {
    /// Parse and validate a canonical 64-char lowercase SHA-256 hex string.
    pub fn parse(value: impl Into<String>) -> Result<Self, DigestIdError> {
        let hex = value.into();
        validate_sha256_hex(&hex)?;
        Ok(Self {
            hex,
            _tag: PhantomData,
        })
    }

    /// Encode a raw 32-byte SHA-256 digest into canonical lowercase hexadecimal.
    #[must_use]
    pub fn from_bytes(digest: [u8; 32]) -> Self {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut hex = String::with_capacity(SHA256_HEX_LEN);
        for byte in digest {
            hex.push(char::from(HEX[usize::from(byte >> 4)]));
            hex.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
        Self {
            hex,
            _tag: PhantomData,
        }
    }

    /// Borrow the underlying canonical lowercase hex string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.hex
    }

    /// Allocated heap byte capacity of the underlying hex buffer.
    #[must_use]
    pub const fn heap_capacity(&self) -> usize {
        self.hex.capacity()
    }

    /// Consume the wrapper and return the owned canonical lowercase hex string.
    #[must_use]
    pub fn into_inner(self) -> String {
        self.hex
    }
}

impl<Tag> fmt::Debug for Sha256Hex<Tag> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Sha256Hex").field(&self.hex).finish()
    }
}

impl<Tag> Clone for Sha256Hex<Tag> {
    fn clone(&self) -> Self {
        Self {
            hex: self.hex.clone(),
            _tag: PhantomData,
        }
    }
}

impl<Tag> PartialEq for Sha256Hex<Tag> {
    fn eq(&self, other: &Self) -> bool {
        self.hex == other.hex
    }
}

impl<Tag> Eq for Sha256Hex<Tag> {}

impl<Tag> PartialOrd for Sha256Hex<Tag> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<Tag> Ord for Sha256Hex<Tag> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.hex.cmp(&other.hex)
    }
}

impl<Tag> Hash for Sha256Hex<Tag> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hex.hash(state);
    }
}

impl<Tag> AsRef<str> for Sha256Hex<Tag> {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl<Tag> fmt::Display for Sha256Hex<Tag> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.hex)
    }
}

impl<Tag> FromStr for Sha256Hex<Tag> {
    type Err = DigestIdError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl<Tag> TryFrom<String> for Sha256Hex<Tag> {
    type Error = DigestIdError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(value)
    }
}

impl<Tag> Serialize for Sha256Hex<Tag> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.hex)
    }
}

impl<'de, Tag> Deserialize<'de> for Sha256Hex<Tag> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::parse(value).map_err(serde::de::Error::custom)
    }
}
