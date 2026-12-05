//! Unified recoverable error domain for `alfars-core::time`.

use std::fmt;

use super::calendar::{CalendarKind, CalendarVersion};
use super::frequency::Frequency;
use super::primitive::{Timestamp, TradingDate};

/// Recoverable error for temporal primitives, timezones, frequency guardrails,
/// visibility contexts, and trading calendars.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemporalError {
    /// Query instant lies outside the upper visibility bound of `VisibilityCtx`.
    QueryPointBeyondCtx { at: Timestamp },
    /// `PseudoProdCtx::advance` attempted to move the watermark backward.
    WatermarkRegression {
        water: Timestamp,
        attempted: Timestamp,
    },
    /// Disallowed `(from, to, rule)` frequency resampling combination.
    FrequencyGuardrail { from: Frequency, to: Frequency },
    /// `MarketTz::FixedOffsetMinutes` outside strict `(-1440, 1440)` bounds.
    InvalidTimezoneOffset { offset_minutes: i32 },
    /// Timestamp cannot be represented in the target civil date or chrono range.
    TimestampOutOfRange { at: Timestamp },
    /// Day count exceeds `Date(u32)` or `NaiveDate` representable range.
    DateOutOfRange { days: u64 },
    /// Civil `NaiveDate` precedes Unix epoch `1970-01-01`.
    DateBeforeEpoch,
    /// `CalendarSet::insert` received a different market than already bound.
    CalendarMarketMismatch { expected: String, actual: String },
    /// `CalendarSet::insert` received a duplicate `Forecast` for `(kind, market)`.
    DuplicateForecastCalendar { kind: CalendarKind, market: String },
    /// `CalendarSet::insert` attempted to insert `Forecast` after `Official`.
    CalendarVersionRegression { kind: CalendarKind, market: String },
    /// `CalendarSemantics::new` called on a `CalendarSet` without a `Trading` slot.
    MissingTradingCalendar,
    /// `CalendarSemantics::trading_date_of` called when no trading days exist.
    EmptyTradingCalendar,
    /// `CalendarSemantics::trading_date_of` called for a timestamp preceding the
    /// calendar's first trading day (fail-closed; no silent look-ahead fallback).
    TimestampBeforeCalendar {
        at: Timestamp,
        first_day: TradingDate,
    },
    /// `CalendarSemantics` handle has been superseded by a newer `CalendarSet` generation.
    StaleCalendar {
        have: CalendarVersion,
        current: CalendarVersion,
    },
}

impl fmt::Display for TemporalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QueryPointBeyondCtx { at } => write!(
                f,
                "query timestamp {} us exceeds visibility context upper bound",
                at.micros()
            ),
            Self::WatermarkRegression { water, attempted } => write!(
                f,
                "pseudo-prod watermark regression: attempted {} us < current {} us",
                attempted.micros(),
                water.micros()
            ),
            Self::FrequencyGuardrail { from, to } => write!(
                f,
                "disallowed frequency resampling from {} to {}",
                from.as_str(),
                to.as_str()
            ),
            Self::InvalidTimezoneOffset { offset_minutes } => write!(
                f,
                "invalid market timezone offset {offset_minutes} minutes (must satisfy -1440 < offset < 1440)"
            ),
            Self::TimestampOutOfRange { at } => write!(
                f,
                "timestamp {} us is outside representable civil date range",
                at.micros()
            ),
            Self::DateOutOfRange { days } => {
                write!(f, "day count {days} exceeds representable civil date range")
            }
            Self::DateBeforeEpoch => {
                write!(f, "civil date precedes Unix epoch 1970-01-01")
            }
            Self::CalendarMarketMismatch { expected, actual } => write!(
                f,
                "calendar market mismatch: expected '{expected}', got '{actual}'"
            ),
            Self::DuplicateForecastCalendar { kind, market } => write!(
                f,
                "duplicate forecast calendar for ({}, '{market}')",
                kind.as_str()
            ),
            Self::CalendarVersionRegression { kind, market } => write!(
                f,
                "forecast calendar cannot supersede official calendar for ({}, '{market}')",
                kind.as_str()
            ),
            Self::MissingTradingCalendar => {
                write!(
                    f,
                    "calendar set is missing a required Trading calendar slot"
                )
            }
            Self::EmptyTradingCalendar => {
                write!(f, "trading calendar contains zero trading days")
            }
            Self::TimestampBeforeCalendar { at, first_day } => write!(
                f,
                "timestamp {} us precedes first trading day {}",
                at.micros(),
                first_day.days()
            ),
            Self::StaleCalendar { have, current } => write!(
                f,
                "stale calendar semantics: snapshot version is {}, current version is {}",
                have.as_str(),
                current.as_str()
            ),
        }
    }
}

impl std::error::Error for TemporalError {}
