//! Crate-internal domain-separated SHA-256 helpers over L0a `Sha256Sink` and
//! pure Gregorian civil-calendar ISO formatting (zero `sha2` / `chrono` deps).

use std::io::Write;

use serde::Serialize;

use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::{Sha256Hex, is_valid_sha256_hex};
use alfars_core::time::{Date, DateRange};

/// Maximum Gregorian year representable by `chrono::NaiveDate::MAX` (`+262142-12-31`).
const MAX_ISO_CIVIL_YEAR: i64 = 262_142;

fn write_length_prefixed(sink: &mut Sha256Sink, payload: &[u8]) -> Result<(), &'static str> {
    let len = u64::try_from(payload.len()).map_err(|_| "hash payload length exceeds u64")?;
    sink.write_all(&len.to_be_bytes())
        .map_err(|_| "hash length write failed")?;
    sink.write_all(payload)
        .map_err(|_| "hash payload write failed")
}

/// Domain-separated SHA-256 over a single length-prefixed byte payload:
/// `SHA256(domain || be_u64(payload.len()) || payload)` -> 64-char lowercase hex.
pub(crate) fn sha256_domain_bytes(domain: &[u8], payload: &[u8]) -> Result<String, &'static str> {
    let mut sink = Sha256Sink::new();
    sink.write_all(domain)
        .map_err(|_| "hash domain write failed")?;
    write_length_prefixed(&mut sink, payload)?;
    let (_, digest) = sink.finish();
    Ok(Sha256Hex::<()>::from_bytes(digest).into_inner())
}

/// Domain-separated SHA-256 over two length-prefixed byte payloads:
/// `SHA256(domain || be_u64(first.len()) || first || be_u64(second.len()) || second)`.
pub(crate) fn sha256_domain_pair(
    domain: &[u8],
    first: &[u8],
    second: &[u8],
) -> Result<String, &'static str> {
    let mut sink = Sha256Sink::new();
    sink.write_all(domain)
        .map_err(|_| "hash domain write failed")?;
    write_length_prefixed(&mut sink, first)?;
    write_length_prefixed(&mut sink, second)?;
    let (_, digest) = sink.finish();
    Ok(Sha256Hex::<()>::from_bytes(digest).into_inner())
}

/// Domain-separated SHA-256 over a slice of length-prefixed byte segments plus an
/// optional big-endian trailing `u64` (used by `local_external_request_id`).
pub(crate) fn sha256_domain_slices(
    domain: &[u8],
    parts: &[&[u8]],
    trailing_u64: Option<u64>,
) -> Result<String, &'static str> {
    let mut sink = Sha256Sink::new();
    sink.write_all(domain)
        .map_err(|_| "hash domain write failed")?;
    for part in parts {
        write_length_prefixed(&mut sink, part)?;
    }
    if let Some(trailing) = trailing_u64 {
        sink.write_all(&trailing.to_be_bytes())
            .map_err(|_| "hash trailing write failed")?;
    }
    let (_, digest) = sink.finish();
    Ok(Sha256Hex::<()>::from_bytes(digest).into_inner())
}

/// Domain-separated SHA-256 over compact `serde_json::to_vec(value)`:
/// `SHA256(domain || be_u64(json.len()) || json)`.
pub(crate) fn sha256_domain_json<T: Serialize>(
    domain: &[u8],
    value: &T,
) -> Result<String, &'static str> {
    let bytes = serde_json::to_vec(value).map_err(|_| "canonical JSON serialization failed")?;
    sha256_domain_bytes(domain, &bytes)
}

/// Canonical 64-character lowercase SHA-256 hex check delegating to L0a `is_valid_sha256_hex`.
#[must_use]
pub(crate) const fn is_valid_digest(value: &str) -> bool {
    is_valid_sha256_hex(value)
}

/// Formats `Date` (days since 1970-01-01) as `YYYY-MM-DD` using pure integer Gregorian
/// civil-calendar arithmetic (Howard Hinnant's `civil_from_days`), falling back to
/// `"day-<days>"` beyond `NaiveDate::MAX` (`year > 262_142`) for exact parity with
/// pre-ADR-019 prompt payloads while requiring zero `chrono` dependency.
#[must_use]
pub(crate) fn format_date_iso(date: Date) -> String {
    let days = i64::from(date.days());
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    if year > MAX_ISO_CIVIL_YEAR {
        format!("day-{}", date.days())
    } else if year > 9_999 {
        format!("+{year}-{month:02}-{day:02}")
    } else {
        format!("{year:04}-{month:02}-{day:02}")
    }
}

/// Formats a closed civil `DateRange` as `(start_iso, end_iso)`.
#[must_use]
pub(crate) fn format_date_range_iso(range: DateRange) -> (String, String) {
    (format_date_iso(range.start()), format_date_iso(range.end()))
}

#[cfg(test)]
pub(crate) fn sha256_raw(bytes: &[u8]) -> String {
    let mut sink = Sha256Sink::new();
    let _ = sink.write_all(bytes);
    let (_, digest) = sink.finish();
    Sha256Hex::<()>::from_bytes(digest).into_inner()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_date_iso_formatting_matches_gregorian_and_overflow_fallback() {
        assert_eq!(format_date_iso(Date::from_days(0)), "1970-01-01");
        assert_eq!(
            format_date_iso(Date::from_civil(2024, 2, 29).unwrap()),
            "2024-02-29"
        );
        assert_eq!(
            format_date_iso(Date::from_civil(2024, 6, 12).unwrap()),
            "2024-06-12"
        );
        assert_eq!(
            format_date_iso(Date::from_civil(2000, 1, 1).unwrap()),
            "2000-01-01"
        );
        assert_eq!(
            format_date_iso(Date::from_days(u32::MAX)),
            format!("day-{}", u32::MAX)
        );
    }

    #[test]
    fn domain_sha256_and_digest_validation_exact() {
        let digest = sha256_domain_bytes(b"alfars.test\0", b"payload").unwrap();
        assert!(is_valid_digest(&digest));
        assert!(!is_valid_digest(&digest.to_uppercase()));
        assert!(!is_valid_digest("short"));

        // Verify SHA-256("") == e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855.
        assert_eq!(
            sha256_raw(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}
