//! Canonical ontology for time, explicit market timezones, frequency guardrails,
//! three-lane PIT visibility, clocks, and pre-indexed read-only trading calendars.

pub mod calendar;
pub mod clock;
pub mod error;
pub mod frequency;
pub mod primitive;
pub mod tz;
pub mod visibility;

#[cfg(test)]
mod tests;

pub use calendar::{
    CalendarChange, CalendarDay, CalendarFacts, CalendarKind, CalendarSemantics, CalendarSet,
    CalendarVersion, DayKind, DayTag,
};
pub use clock::{Clock, FrozenClock, SystemClock};
pub use error::TemporalError;
pub use frequency::{Frequency, ResampleRule, check_frequency};
pub use primitive::{
    Date, DateRange, Duration, SessionWindow, Timestamp, TradingDate, quarter_ends_in,
};
pub use tz::MarketTz;
pub use visibility::{
    FieldArrival, ProdCtx, PseudoProdCtx, ResearchCtx, ResearchCutoff, VisibilityCtx,
};
