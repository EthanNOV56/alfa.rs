//! Timezone-agnostic temporal primitives and ranges.

use chrono::{Datelike, NaiveDate, TimeZone, Utc};
use serde::{Deserialize, Serialize};

use super::error::TemporalError;

pub(crate) const MICROS_PER_DAY: u64 = 86_400_000_000;
const EPOCH_CE_DAYS: i32 = 719_163; // days from CE for 1970-01-01

/// Civil date represented as days since `1970-01-01`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Date(pub u32);

impl Date {
    #[must_use]
    pub const fn from_days(days: u32) -> Self {
        Self(days)
    }

    #[must_use]
    pub const fn days(self) -> u32 {
        self.0
    }

    /// Construct a civil `Date` from Gregorian `(year, month, day)`.
    ///
    /// Returns `None` for invalid calendar dates and any date prior to `1970-01-01`.
    #[must_use]
    pub fn from_civil(year: i32, month: u8, day: u8) -> Option<Self> {
        let nd = NaiveDate::from_ymd_opt(year, u32::from(month), u32::from(day))?;
        let delta = nd.num_days_from_ce().checked_sub(EPOCH_CE_DAYS)?;
        u32::try_from(delta).ok().map(Self)
    }

    /// Checked signed day offset arithmetic.
    #[must_use]
    pub const fn add_days(self, n: i64) -> Option<Self> {
        let Some(sum) = (self.0 as i64).checked_add(n) else {
            return None;
        };
        if sum < 0 || sum > u32::MAX as i64 {
            return None;
        }
        let bytes = sum.to_le_bytes();
        Some(Self(u32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ])))
    }
}

/// Trading date represented as days since `1970-01-01`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TradingDate(pub u64);

impl TradingDate {
    #[must_use]
    pub const fn from_days(days: u64) -> Self {
        Self(days)
    }

    #[must_use]
    pub const fn days(self) -> u64 {
        self.0
    }
}

impl From<Date> for TradingDate {
    fn from(date: Date) -> Self {
        Self(u64::from(date.0))
    }
}

impl TryFrom<TradingDate> for Date {
    type Error = TemporalError;

    fn try_from(trading_date: TradingDate) -> Result<Self, Self::Error> {
        u32::try_from(trading_date.0)
            .map(Self)
            .map_err(|_| TemporalError::DateOutOfRange {
                days: trading_date.0,
            })
    }
}

impl TryFrom<Date> for NaiveDate {
    type Error = TemporalError;

    fn try_from(date: Date) -> Result<Self, Self::Error> {
        let days = u64::from(date.0);
        let offset = i32::try_from(date.0).map_err(|_| TemporalError::DateOutOfRange { days })?;
        let ce_days = EPOCH_CE_DAYS
            .checked_add(offset)
            .ok_or(TemporalError::DateOutOfRange { days })?;
        Self::from_num_days_from_ce_opt(ce_days).ok_or(TemporalError::DateOutOfRange { days })
    }
}

impl TryFrom<NaiveDate> for Date {
    type Error = TemporalError;

    fn try_from(date: NaiveDate) -> Result<Self, Self::Error> {
        let delta = date
            .num_days_from_ce()
            .checked_sub(EPOCH_CE_DAYS)
            .ok_or(TemporalError::DateBeforeEpoch)?;
        u32::try_from(delta)
            .map(Self)
            .map_err(|_| TemporalError::DateBeforeEpoch)
    }
}

/// UTC instant represented as microseconds since `1970-01-01T00:00:00Z`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Timestamp(pub u64);

impl Timestamp {
    #[must_use]
    pub const fn from_micros(us: u64) -> Self {
        Self(us)
    }

    #[must_use]
    pub const fn micros(self) -> u64 {
        self.0
    }

    /// Construct a UTC `Timestamp` from civil calendar components.
    ///
    /// Returns `None` for invalid date/time fields or instants prior to `1970-01-01T00:00:00Z`.
    #[must_use]
    pub fn from_civil_utc(
        year: i32,
        month: u8,
        day: u8,
        hour: u8,
        minute: u8,
        second: u8,
        micro: u32,
    ) -> Option<Self> {
        let date = NaiveDate::from_ymd_opt(year, u32::from(month), u32::from(day))?;
        let naive =
            date.and_hms_micro_opt(u32::from(hour), u32::from(minute), u32::from(second), micro)?;
        let micros = Utc.from_utc_datetime(&naive).timestamp_micros();
        u64::try_from(micros).ok().map(Self)
    }

    #[must_use]
    pub const fn checked_add(self, dur: Duration) -> Option<Self> {
        match self.0.checked_add(dur.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[must_use]
    pub const fn duration_since(self, earlier: Self) -> Duration {
        Duration(self.0.saturating_sub(earlier.0))
    }

    pub(crate) const fn utc_day_u64(self) -> u64 {
        self.0 / MICROS_PER_DAY
    }
}

/// Non-negative elapsed duration in microseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Duration(pub u64);

impl Duration {
    #[must_use]
    pub const fn from_micros(us: u64) -> Self {
        Self(us)
    }

    #[must_use]
    pub const fn micros(self) -> u64 {
        self.0
    }
}

/// Half-open trading session window `[open, close)` with `open < close`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionWindow {
    open: Timestamp,
    close: Timestamp,
}

impl SessionWindow {
    #[must_use]
    pub const fn new(open: Timestamp, close: Timestamp) -> Option<Self> {
        if open.micros() < close.micros() {
            Some(Self { open, close })
        } else {
            None
        }
    }

    #[must_use]
    pub const fn open(self) -> Timestamp {
        self.open
    }

    #[must_use]
    pub const fn close(self) -> Timestamp {
        self.close
    }
}

/// Closed civil date range `[start, end]` with `start <= end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DateRange {
    start: Date,
    end: Date,
}

impl DateRange {
    #[must_use]
    pub const fn new(start: Date, end: Date) -> Option<Self> {
        if start.days() <= end.days() {
            Some(Self { start, end })
        } else {
            None
        }
    }

    #[must_use]
    pub const fn start(self) -> Date {
        self.start
    }

    #[must_use]
    pub const fn end(self) -> Date {
        self.end
    }
}

/// Civil quarter-end dates (`03-31`, `06-30`, `09-30`, `12-31`) within `[range.start(), range.end()]`.
///
/// Returns an empty vector without panicking if either endpoint is outside representable `NaiveDate` range.
#[must_use]
pub fn quarter_ends_in(range: DateRange) -> Vec<Date> {
    const QUARTER_ENDS: [(u8, u8); 4] = [(3, 31), (6, 30), (9, 30), (12, 31)];
    let (Ok(start), Ok(end)) = (
        NaiveDate::try_from(range.start()),
        NaiveDate::try_from(range.end()),
    ) else {
        return Vec::new();
    };
    if start > end {
        return Vec::new();
    }
    let mut quarters = Vec::new();
    for year in start.year()..=end.year() {
        for (month, day) in QUARTER_ENDS {
            if let Some(date) = Date::from_civil(year, month, day)
                && range.start() <= date
                && date <= range.end()
            {
                quarters.push(date);
            }
        }
    }
    quarters
}
