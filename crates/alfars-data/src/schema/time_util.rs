//! Canonical checked civil/epoch-day date conversion & zero-alloc ASCII date
//! parsers shared across L1 domains (`storage` and `panel`), delegating epoch
//! arithmetic to L0a [`alfars_core::time::Date`] (ADR-008 Stage 3).

use std::cmp::Ordering;

use alfars_core::time::Date;
use chrono::{Datelike, NaiveDate, TimeDelta};

/// Convert a `chrono::NaiveDate` to Arrow `Date32` epoch days (`1970-01-01 = 0`),
/// delegating post-1970 dates directly to L0a [`alfars_core::time::Date`].
#[inline]
pub fn naive_date_to_epoch_days(d: NaiveDate) -> i32 {
    if let Ok(core_date) = Date::try_from(d)
        && let Ok(days) = i32::try_from(core_date.days())
    {
        return days;
    }
    // Pre-1970 Arrow Date32 fallback anchored to `Date::from_days(0)` (`1970-01-01`).
    if let Ok(epoch) = NaiveDate::try_from(Date::from_days(0))
        && let Ok(days) = i32::try_from(d.signed_duration_since(epoch).num_days())
    {
        return days;
    }
    i32::MIN
}

/// Convert Arrow `Date32` epoch days (`1970-01-01 = 0`) back to `chrono::NaiveDate`,
/// delegating non-negative days directly to L0a [`alfars_core::time::Date`].
#[inline]
pub fn epoch_days_to_naive_date(days: i32) -> Option<NaiveDate> {
    if let Ok(u) = u32::try_from(days) {
        return NaiveDate::try_from(Date::from_days(u)).ok();
    }
    let epoch = NaiveDate::try_from(Date::from_days(0)).ok()?;
    epoch.checked_add_signed(TimeDelta::days(i64::from(days)))
}

/// Format Arrow `Date32` epoch days as ISO `"YYYY-MM-DD"`.
#[inline]
pub fn epoch_days_to_iso(days: i32) -> Option<String> {
    epoch_days_to_naive_date(days).map(|d| d.format("%Y-%m-%d").to_string())
}

/// Convert Arrow `Date32` epoch days directly to integer `YYYYMMDD` (or `-1` if out of range).
#[inline]
pub fn epoch_day_to_ymd_i64(day: i32) -> i64 {
    epoch_days_to_naive_date(day)
        .map(naive_date_to_ymd_i64)
        .unwrap_or(-1)
}

/// Format `NaiveDate` as compact `"YYYYMMDD"`.
#[inline]
pub fn naive_date_to_ymd_str(d: NaiveDate) -> String {
    format!("{:04}{:02}{:02}", d.year(), d.month(), d.day())
}

/// Convert `NaiveDate` to integer `YYYYMMDD`.
#[inline]
pub fn naive_date_to_ymd_i64(d: NaiveDate) -> i64 {
    i64::from(d.year()) * 10_000 + i64::from(d.month()) * 100 + i64::from(d.day())
}

/// Parse an integer `YYYYMMDD` into `NaiveDate`.
#[inline]
pub fn parse_date_i64(v: i64) -> Option<NaiveDate> {
    if !(10_000_101..=99_991_231).contains(&v) {
        return None;
    }
    let y = (v / 10_000) as i32;
    let m = ((v / 100) % 100) as u32;
    let d = (v % 100) as u32;
    NaiveDate::from_ymd_opt(y, m, d)
}

/// Parse a `YYYYMMDD` or `YYYY-MM-DD` (prefix) ASCII string into integer `YYYYMMDD`
/// with zero heap allocation.
#[inline]
pub fn parse_date_str_to_ymd(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() >= 8 && b[0..8].iter().all(u8::is_ascii_digit) {
        let mut v: i64 = 0;
        for &ch in &b[0..8] {
            v = v * 10 + i64::from(ch - b'0');
        }
        return Some(v);
    }
    if b.len() >= 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit)
    {
        let y = i64::from(b[0] - b'0') * 1000
            + i64::from(b[1] - b'0') * 100
            + i64::from(b[2] - b'0') * 10
            + i64::from(b[3] - b'0');
        let m = i64::from(b[5] - b'0') * 10 + i64::from(b[6] - b'0');
        let d = i64::from(b[8] - b'0') * 10 + i64::from(b[9] - b'0');
        return Some(y * 10_000 + m * 100 + d);
    }
    None
}

/// Zero-allocation comparison of a date string (`"YYYY-MM-DD"`, `"YYYYMMDD"`, or general
/// hyphenated string) against a compact `"YYYYMMDD"` bound after stripping ASCII `'-'`.
///
/// Semantically identical to `s.replace('-', "").as_str() <= ymd_str` because ASCII `'-'`
/// (`0x2D`) never appears inside multi-byte UTF-8 codepoints and UTF-8 preserves byte order.
#[inline]
pub fn str_date_le_ymd(s: &str, ymd_str: &str) -> bool {
    let b = s.as_bytes();
    if !b.contains(&b'-') {
        return s <= ymd_str;
    }
    b.iter()
        .copied()
        .filter(|&ch| ch != b'-')
        .cmp(ymd_str.bytes())
        != Ordering::Greater
}

/// Flexible date string parser matching `_parse_any_date_to_pl_date`:
/// supports canonical `"YYYYMMDD"`, `"YYYY-MM-DD"`, whitespace-trimmed strings,
/// and strings with trailing time components (first 8 digits after stripping `'-'`).
#[inline]
pub fn parse_date_str(s: &str) -> Option<NaiveDate> {
    let b = s.as_bytes();
    // Fast path: exact 8-byte ASCII YYYYMMDD
    if b.len() == 8 && b.iter().all(u8::is_ascii_digit) {
        let y = i32::from(b[0] - b'0') * 1000
            + i32::from(b[1] - b'0') * 100
            + i32::from(b[2] - b'0') * 10
            + i32::from(b[3] - b'0');
        let m = u32::from(b[4] - b'0') * 10 + u32::from(b[5] - b'0');
        let d = u32::from(b[6] - b'0') * 10 + u32::from(b[7] - b'0');
        return NaiveDate::from_ymd_opt(y, m, d);
    }
    // Fast path: exact 10-byte YYYY-MM-DD
    if b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit)
    {
        let y = i32::from(b[0] - b'0') * 1000
            + i32::from(b[1] - b'0') * 100
            + i32::from(b[2] - b'0') * 10
            + i32::from(b[3] - b'0');
        let m = u32::from(b[5] - b'0') * 10 + u32::from(b[6] - b'0');
        let d = u32::from(b[8] - b'0') * 10 + u32::from(b[9] - b'0');
        return NaiveDate::from_ymd_opt(y, m, d);
    }
    // General fallback: trim whitespace, strip '-', take first 8 digits
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut digits = [0u8; 8];
    let mut n = 0usize;
    for &ch in trimmed.as_bytes() {
        if ch == b'-' {
            continue;
        }
        if !ch.is_ascii_digit() {
            return None;
        }
        digits[n] = ch - b'0';
        n += 1;
        if n == 8 {
            break;
        }
    }
    if n < 8 {
        return None;
    }
    let y = i32::from(digits[0]) * 1000
        + i32::from(digits[1]) * 100
        + i32::from(digits[2]) * 10
        + i32::from(digits[3]);
    let m = u32::from(digits[4]) * 10 + u32::from(digits[5]);
    let d = u32::from(digits[6]) * 10 + u32::from(digits[7]);
    NaiveDate::from_ymd_opt(y, m, d)
}

/// Strict date literal parser for Stage-1 DSL date comparisons (AF-036):
/// accepts `"YYYYMMDD"` or `"YYYY-MM-DD"` (trimmed) without allowing trailing garbage.
pub fn parse_date_literal_str(s: &str) -> Option<NaiveDate> {
    let t = s.trim();
    if t.len() == 8 && t.bytes().all(|b| b.is_ascii_digit()) {
        return parse_date_str(t);
    }
    if t.len() == 10 && t.as_bytes()[4] == b'-' && t.as_bytes()[7] == b'-' {
        return parse_date_str(t);
    }
    None
}
