//! Explicit market timezone abstraction and local civil-date projection.

use chrono::{FixedOffset, TimeZone, Utc};
use serde::{Deserialize, Serialize};

use super::error::TemporalError;
use super::primitive::{Date, Timestamp, TradingDate};

const MIN_OFFSET_MINUTES_EXCLUSIVE: i32 = -1440;
const MAX_OFFSET_MINUTES_EXCLUSIVE: i32 = 1440;
const ASIA_SHANGHAI_OFFSET_SECONDS: i32 = 8 * 3600;

/// Explicit timezone used when projecting UTC `Timestamp` instants onto civil dates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MarketTz {
    Utc,
    AsiaShanghai,
    FixedOffsetMinutes(i32),
}

impl MarketTz {
    /// Fixed UTC offset in seconds.
    ///
    /// Returns `Err(TemporalError::InvalidTimezoneOffset)` if `FixedOffsetMinutes(m)`
    /// does not satisfy `-1440 < m < 1440`.
    pub const fn offset_seconds(self) -> Result<i32, TemporalError> {
        match self {
            Self::Utc => Ok(0),
            Self::AsiaShanghai => Ok(ASIA_SHANGHAI_OFFSET_SECONDS),
            Self::FixedOffsetMinutes(offset_minutes) => {
                if offset_minutes <= MIN_OFFSET_MINUTES_EXCLUSIVE
                    || offset_minutes >= MAX_OFFSET_MINUTES_EXCLUSIVE
                {
                    Err(TemporalError::InvalidTimezoneOffset { offset_minutes })
                } else {
                    Ok(offset_minutes * 60)
                }
            }
        }
    }
}

impl Timestamp {
    /// Project this UTC instant onto a civil `Date` in the specified `MarketTz`.
    pub fn date_in(self, tz: MarketTz) -> Result<Date, TemporalError> {
        let offset_secs = tz.offset_seconds()?;
        let micros = i64::try_from(self.micros())
            .map_err(|_| TemporalError::TimestampOutOfRange { at: self })?;
        let offset = FixedOffset::east_opt(offset_secs)
            .ok_or(TemporalError::TimestampOutOfRange { at: self })?;
        let local = Utc
            .timestamp_micros(micros)
            .single()
            .ok_or(TemporalError::TimestampOutOfRange { at: self })?
            .with_timezone(&offset);
        Date::try_from(local.date_naive())
            .map_err(|_| TemporalError::TimestampOutOfRange { at: self })
    }

    /// Project this UTC instant onto a `TradingDate` in the specified `MarketTz`.
    pub fn trading_date_in(self, tz: MarketTz) -> Result<TradingDate, TemporalError> {
        self.date_in(tz).map(TradingDate::from)
    }
}
