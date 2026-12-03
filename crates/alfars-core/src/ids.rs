//! Shared L0 identity types and pure parsing helpers.

use crate::temporal::{Frequency, Timestamp};

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct InstrumentId(pub u64);

impl InstrumentId {
    pub fn new(v: u64) -> Self {
        Self(v)
    }

    pub fn as_u64(&self) -> u64 {
        self.0
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct SourceId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IssuerId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VarietyId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct DatasetHandle(pub u64);

impl DatasetHandle {
    pub fn new(v: u64) -> Self {
        Self(v)
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SchemaVersion {
    pub major: u32,
    pub minor: u32,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DataVersion {
    pub dataset: DatasetHandle,
    pub schema: SchemaVersion,
    #[serde(deserialize_with = "crate::resource::deserialize_string")]
    pub fingerprint: String,
    pub created_at: Timestamp,
    pub supersedes: Option<Box<DataVersion>>,
}

impl DataVersion {
    pub fn new(dataset: DatasetHandle, fingerprint: &str, created_at: Timestamp) -> Self {
        Self {
            dataset,
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: fingerprint.to_string(),
            created_at,
            supersedes: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StorageHandle(pub u64);

impl StorageHandle {
    pub fn new(v: u64) -> Self {
        Self(v)
    }
}

/// Parse a canonical frequency prefix such as `1m`, `1h`, `8h`, `1d`, `1w`, `1mn`, `1q` (ASCII case-insensitive).
pub fn parse_freq(s: &str) -> Option<Frequency> {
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
pub fn split_field(s: &str) -> (Option<Frequency>, &str) {
    if let Some(colon) = s.find(':')
        && let Some(f) = parse_freq(&s[..colon])
    {
        return (Some(f), &s[colon + 1..]);
    }
    (None, s)
}

#[cfg(test)]
mod tests {
    use super::{parse_freq, split_field};
    use crate::temporal::Frequency;

    #[test]
    fn parse_freq_handles_all_canonical_frequencies_case_insensitively() {
        let cases = [
            ("1m", Frequency::M1),
            ("1M", Frequency::M1),
            ("5m", Frequency::M5),
            ("5M", Frequency::M5),
            ("15m", Frequency::M15),
            ("15M", Frequency::M15),
            ("30m", Frequency::M30),
            ("30M", Frequency::M30),
            ("1h", Frequency::H1),
            ("1H", Frequency::H1),
            ("8h", Frequency::H8),
            ("8H", Frequency::H8),
            ("1d", Frequency::D1),
            ("1D", Frequency::D1),
            ("1w", Frequency::W1),
            ("1W", Frequency::W1),
            ("1mn", Frequency::MN1),
            ("1MN", Frequency::MN1),
            ("1Mn", Frequency::MN1),
            ("1mN", Frequency::MN1),
            ("1q", Frequency::Q1),
            ("1Q", Frequency::Q1),
        ];

        for (raw, expected) in cases {
            assert_eq!(parse_freq(raw), Some(expected), "failed for {raw:?}");
        }
    }

    #[test]
    fn parse_freq_rejects_unknown_inputs() {
        for raw in ["", "2d", "1y", "1s", "d1", "1d ", " 1d", "1month"] {
            assert_eq!(parse_freq(raw), None, "expected None for {raw:?}");
        }
    }

    #[test]
    fn split_field_parses_case_insensitive_prefix_and_preserves_field_case() {
        assert_eq!(split_field("1D:Close"), (Some(Frequency::D1), "Close"));
        assert_eq!(split_field("1d:close"), (Some(Frequency::D1), "close"));
        assert_eq!(split_field("5M:close"), (Some(Frequency::M5), "close"));
        assert_eq!(
            split_field("1Q:total_assets"),
            (Some(Frequency::Q1), "total_assets")
        );
        assert_eq!(split_field("1MN:cpi"), (Some(Frequency::MN1), "cpi"));
        assert_eq!(
            split_field("1Mn:CPI_Index"),
            (Some(Frequency::MN1), "CPI_Index")
        );
        assert_eq!(split_field("15M:VWAP"), (Some(Frequency::M15), "VWAP"));
        assert_eq!(split_field("30M:High"), (Some(Frequency::M30), "High"));
        assert_eq!(split_field("1H:Volume"), (Some(Frequency::H1), "Volume"));
        assert_eq!(split_field("8h:close"), (Some(Frequency::H8), "close"));
        assert_eq!(split_field("8H:Funding"), (Some(Frequency::H8), "Funding"));
        assert_eq!(split_field("1W:Ret"), (Some(Frequency::W1), "Ret"));
        assert_eq!(split_field("1M:Tick"), (Some(Frequency::M1), "Tick"));
    }

    #[test]
    fn split_field_unknown_prefix_returns_none_and_original() {
        assert_eq!(split_field("2d:close"), (None, "2d:close"));
        assert_eq!(split_field("1y:close"), (None, "1y:close"));
        assert_eq!(split_field(":close"), (None, ":close"));
        assert_eq!(split_field("1D :Close"), (None, "1D :Close"));
    }

    #[test]
    fn split_field_without_prefix_returns_none_and_original() {
        assert_eq!(split_field("close"), (None, "close"));
        assert_eq!(split_field("Close"), (None, "Close"));
        assert_eq!(split_field(""), (None, ""));
    }
}
