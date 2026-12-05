//! Pure frequency and field-key parsing helpers.

use crate::time::Frequency;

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
