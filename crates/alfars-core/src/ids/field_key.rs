//! Pure frequency, field-key, and deterministic category hashing primitives.

use serde::{Deserialize, Serialize};

use crate::time::Frequency;

/// Canonical `[freq_prefix:]field` column identifier shared across L0/L1/L2.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FieldName(pub String);

impl FieldName {
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Heap bytes retained by the owned field-name string (header counted by
    /// the containing cell). Used only by resource accounting.
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        u64::try_from(self.0.capacity()).unwrap_or(u64::MAX)
    }

    /// True iff the field name either has no `:` prefix or carries a valid
    /// canonical frequency prefix recognized by [`parse_freq`].
    #[must_use]
    pub fn has_valid_prefix(&self) -> bool {
        match self.0.split_once(':') {
            Some((prefix, _)) => parse_freq(prefix).is_some(),
            None => true,
        }
    }
}

/// Pure, stateless deterministic 64-bit FNV-1a hash of a UTF-8 category label,
/// masked to 52 positive bits (`1..=2^52 - 1`) so it round-trips losslessly
/// through IEEE-754 `f64` and `v.round() as i64`, never collides with the `-1`
/// missing group sentinel, and is 100% invariant under physical future truncation.
#[must_use]
pub const fn stable_category_hash_i64(label: &str) -> i64 {
    let bytes = label.as_bytes();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    let masked = h & ((1u64 << 52) - 1);
    if masked == 0 {
        1
    } else {
        i64::from_le_bytes(masked.to_le_bytes())
    }
}

/// Parse a canonical frequency prefix such as `1m`, `1h`, `8h`, `1d`, `1w`, `1mn`, `1q` (ASCII case-insensitive).
#[must_use]
pub const fn parse_freq(s: &str) -> Option<Frequency> {
    if s.eq_ignore_ascii_case("1m") {
        Some(Frequency::M1)
    } else if s.eq_ignore_ascii_case("5m") {
        Some(Frequency::M5)
    } else if s.eq_ignore_ascii_case("15m") {
        Some(Frequency::M15)
    } else if s.eq_ignore_ascii_case("30m") {
        Some(Frequency::M30)
    } else if s.eq_ignore_ascii_case("1h") {
        Some(Frequency::H1)
    } else if s.eq_ignore_ascii_case("8h") {
        Some(Frequency::H8)
    } else if s.eq_ignore_ascii_case("1d") {
        Some(Frequency::D1)
    } else if s.eq_ignore_ascii_case("1w") {
        Some(Frequency::W1)
    } else if s.eq_ignore_ascii_case("1mn") {
        Some(Frequency::MN1)
    } else if s.eq_ignore_ascii_case("1q") {
        Some(Frequency::Q1)
    } else {
        None
    }
}

/// Split `1d:close` into `(Some(Frequency::D1), "close")`; `None` prefix when absent.
#[must_use]
pub fn split_field(s: &str) -> (Option<Frequency>, &str) {
    if let Some(colon) = s.find(':')
        && let Some(f) = parse_freq(&s[..colon])
    {
        return (Some(f), &s[colon + 1..]);
    }
    (None, s)
}
