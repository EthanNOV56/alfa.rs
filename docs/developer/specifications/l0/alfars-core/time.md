# `alfars-core::time` Specification

> Layer: **L0a (`alfars-core`)** · Architecture: [time.md](../../../architecture/modules/l0/alfars-core/time.md) · Governing ADR: [ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md)

This specification defines the exact public types, method signatures, trait implementations, behavioral invariants, error semantics, pruning decisions, and deprecation boundaries for `alfars-core::time`. Internal data structures and lookup algorithms belong to `docs/developer/algorithms/`.

### Lint Compliance Baseline
All non-test code in `alfars-core::time` must compile cleanly under `#![forbid(unsafe_code)]` and `deny` for:
- `clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`
- `clippy::cast_possible_truncation`, `clippy::cast_sign_loss`, `clippy::cast_possible_wrap`
- `missing_debug_implementations`, `clippy::derive_partial_eq_without_eq`
- `clippy::trivially_copy_pass_by_ref`, `clippy::must_use_candidate`, `clippy::missing_const_for_fn`

---

## 1. Error Domain (`time/error.rs`)

All recoverable time, timezone, frequency, visibility, and calendar failures return `TemporalError` (eliminating bare `&'static str` errors). `fmt::Display` must emit human-readable error messages (never delegate to `Debug`).

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemporalError {
    QueryPointBeyondCtx { at: Timestamp },
    WatermarkRegression { water: Timestamp, attempted: Timestamp },
    FrequencyGuardrail { from: Frequency, to: Frequency },
    InvalidTimezoneOffset { offset_minutes: i32 },
    TimestampOutOfRange { at: Timestamp },
    DateOutOfRange { days: u64 },
    DateBeforeEpoch,
    CalendarMarketMismatch { expected: String, actual: String },
    DuplicateForecastCalendar { kind: CalendarKind, market: String },
    CalendarVersionRegression { kind: CalendarKind, market: String },
    MissingTradingCalendar,
    EmptyTradingCalendar,
    TimestampBeforeCalendar { at: Timestamp, first_day: TradingDate },
    StaleCalendar { have: CalendarVersion, current: CalendarVersion },
}

// Implements `fmt::Display` (human-readable) and `std::error::Error`.
```

| Variant | Trigger Condition |
|---|---|
| `QueryPointBeyondCtx` | Query instant lies outside the upper visibility bound of `VisibilityCtx` (fail-closed; never silently clamped). |
| `WatermarkRegression` | `PseudoProdCtx::advance` called with a timestamp strictly earlier than current `water`. |
| `FrequencyGuardrail` | Disallowed `(from, to, rule)` resampling combination. |
| `InvalidTimezoneOffset` | `MarketTz::FixedOffsetMinutes` outside `(-1440, 1440)`. |
| `TimestampOutOfRange` | Timestamp cannot be represented in the target civil date or chrono range. |
| `DateOutOfRange` | Day count exceeds `Date(u32)` or `NaiveDate` representable range. |
| `DateBeforeEpoch` | Civil `NaiveDate` precedes `1970-01-01` when converting via `TryFrom<NaiveDate> for Date`. |
| `CalendarMarketMismatch` | `CalendarSet::insert` receives a different `market` than already bound in the set. |
| `DuplicateForecastCalendar` | `CalendarSet::insert` receives a second `Forecast` for the same `(kind, market)`. |
| `CalendarVersionRegression` | `CalendarSet::insert` attempts to insert `Forecast` after `Official` has been published. |
| `MissingTradingCalendar` | `CalendarSemantics::new` called on a `CalendarSet` with no `Trading` slot. |
| `EmptyTradingCalendar` | `CalendarSemantics::trading_date_of` called when the trading calendar has zero trading days. |
| `TimestampBeforeCalendar` | `CalendarSemantics::trading_date_of` called with a timestamp preceding the calendar's first trading day (eliminates silent look-ahead fallback). |
| `StaleCalendar` | `CalendarSemantics::check_fresh` or a fallible calendar query observes that the backing `CalendarSet` was updated after construction. |

---

## 2. Primitives (`time/primitive.rs`)

Storage representations preserve wire/Serde compatibility with existing persisted artifacts (`Date(u32)` days since `1970-01-01`, `TradingDate(u64)` days since `1970-01-01`, `Timestamp(u64)` microseconds since `1970-01-01T00:00:00Z`, `Duration(u64)` microseconds). All small `Copy` types pass by value (`trivially_copy_pass_by_ref`).

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Date(pub u32);

impl Date {
    #[must_use]
    pub const fn from_days(days: u32) -> Self;
    #[must_use]
    pub const fn days(self) -> u32;
    #[must_use]
    pub fn from_civil(year: i32, month: u8, day: u8) -> Option<Self>;
    #[must_use]
    pub const fn add_days(self, n: i64) -> Option<Self>;

    #[deprecated(note = "use ts.date_in(MarketTz::Utc)")]
    #[must_use]
    pub fn from_timestamp(ts: &Timestamp) -> Self;
    #[deprecated(note = "use NaiveDate::try_from(date)")]
    #[must_use]
    pub fn as_naive(self) -> NaiveDate;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TradingDate(pub u64);

impl TradingDate {
    #[must_use]
    pub const fn from_days(days: u64) -> Self;
    #[must_use]
    pub const fn days(self) -> u64;

    #[deprecated(note = "use TradingDate::from_days")]
    #[must_use]
    pub const fn from_u64(v: u64) -> Self;
    #[deprecated(note = "use Date::try_from(trading_date)")]
    #[must_use]
    pub fn date(self) -> Date;
}

// Canonical conversion traits (always implement `From`/`TryFrom`, never manual `Into`/`TryInto`):
//   impl From<Date> for TradingDate       // lossless u32 -> u64
//   impl TryFrom<TradingDate> for Date    // Error = TemporalError (DateOutOfRange)
//   impl TryFrom<Date> for NaiveDate      // Error = TemporalError (DateOutOfRange)
//   impl TryFrom<NaiveDate> for Date      // Error = TemporalError (DateBeforeEpoch)
//
// Deliberately NOT implemented:
//   - `From<u32|u64>` for `Date`/`TradingDate`/`Timestamp`/`Duration`: bare integers carry no unit;
//     callers must use unit-explicit constructors (`from_days`, `from_micros`).
//   - `TryFrom<Timestamp>` for `Date`/`TradingDate`: civil-date projection requires explicit timezone
//     intent (`ts.date_in(MarketTz)` / `ts.trading_date_in(MarketTz)`).

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Timestamp(pub u64);

impl Timestamp {
    #[must_use]
    pub const fn from_micros(us: u64) -> Self;
    #[must_use]
    pub const fn micros(self) -> u64;
    #[must_use]
    pub fn from_civil_utc(
        year: i32,
        month: u8,
        day: u8,
        hour: u8,
        minute: u8,
        second: u8,
        micro: u32,
    ) -> Option<Self>;
    #[must_use]
    pub const fn checked_add(self, dur: Duration) -> Option<Self>;
    #[must_use]
    pub const fn duration_since(self, earlier: Timestamp) -> Duration;

    #[deprecated(note = "use Timestamp::from_micros")]
    #[must_use]
    pub const fn from_u64(v: u64) -> Self;
    #[deprecated(note = "use ts.date_in(MarketTz::Utc)")]
    #[must_use]
    pub fn date(self) -> Date;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Duration(pub u64);

impl Duration {
    #[must_use]
    pub const fn from_micros(us: u64) -> Self;
    #[must_use]
    pub const fn micros(self) -> u64;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionWindow {
    #[deprecated(note = "use SessionWindow::open() and SessionWindow::new()")]
    pub open: Timestamp,
    #[deprecated(note = "use SessionWindow::close() and SessionWindow::new()")]
    pub close: Timestamp,
}

impl SessionWindow {
    #[must_use]
    pub const fn new(open: Timestamp, close: Timestamp) -> Option<Self>;
    #[must_use]
    pub const fn open(self) -> Timestamp;
    #[must_use]
    pub const fn close(self) -> Timestamp;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DateRange {
    #[deprecated(note = "use DateRange::start() and DateRange::new()")]
    pub start: Date,
    #[deprecated(note = "use DateRange::end() and DateRange::new()")]
    pub end: Date,
}

impl DateRange {
    #[must_use]
    pub const fn new(start: Date, end: Date) -> Option<Self>;
    #[must_use]
    pub const fn start(self) -> Date;
    #[must_use]
    pub const fn end(self) -> Date;
}

#[must_use]
pub fn quarter_ends_in(range: DateRange) -> Vec<Date>;
```

### Invariants
- `Date::from_civil`: returns `None` for invalid Gregorian dates **and** any date prior to `1970-01-01` (no `u32` wraparound).
- `TryFrom<Date> for NaiveDate`: returns `Err(TemporalError::DateOutOfRange { days })` if `self.0` overflows `i32` or exceeds `NaiveDate` range (zero panic).
- `TryFrom<NaiveDate> for Date`: returns `Err(TemporalError::DateBeforeEpoch)` for dates prior to `1970-01-01`.
- `TryFrom<TradingDate> for Date`: returns `Err(TemporalError::DateOutOfRange { days })` if `self.0 > u32::MAX as u64`.
- `SessionWindow::new`: returns `Some` iff `open.micros() < close.micros()`.
- `DateRange::new`: returns `Some` iff `start.days() <= end.days()`.
- `quarter_ends_in`: returns all civil quarter-end dates (`03-31`, `06-30`, `09-30`, `12-31`) within `[start, end]` inclusive; returns empty without panicking if range endpoints are not representable as `NaiveDate`.
- `SessionWindow` resides in `primitive.rs` so `visibility` depends strictly on `{error, primitive}` with zero dependency on `calendar`.

---

## 3. Market Timezone (`time/tz.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MarketTz {
    Utc,
    AsiaShanghai,
    FixedOffsetMinutes(i32),
}

impl MarketTz {
    pub const fn offset_seconds(self) -> Result<i32, TemporalError>;
}

impl Timestamp {
    pub fn date_in(self, tz: MarketTz) -> Result<Date, TemporalError>;
    pub fn trading_date_in(self, tz: MarketTz) -> Result<TradingDate, TemporalError>;
}

#[deprecated(note = "use at.date_in(MarketTz::AsiaShanghai)")]
pub fn shanghai_date(at: Timestamp) -> Result<Date, TemporalError>;

#[deprecated(note = "use at.trading_date_in(MarketTz::AsiaShanghai)")]
pub fn shanghai_trading_date(at: Timestamp) -> Result<TradingDate, TemporalError>;
```

### Invariants
- `MarketTz::Utc` has offset `0` seconds; `MarketTz::AsiaShanghai` has fixed offset `+28_800` seconds (`UTC+8`).
- `MarketTz::FixedOffsetMinutes(m)` is valid iff `-1440 < m < 1440`; otherwise returns `Err(TemporalError::InvalidTimezoneOffset { offset_minutes: m })`.
- Projected local dates prior to `1970-01-01` or timestamps exceeding chrono range return `Err(TemporalError::TimestampOutOfRange { at })`.

---

## 4. Frequency & Resampling Guardrail (`time/frequency.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Frequency {
    M1,
    M5,
    M15,
    M30,
    H1,
    H8,
    D1,
    W1,
    MN1,
    Q1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResampleRule {
    DownFirst,
    DownLast,
    DownMean,
    DownSum,
    UpForwardFill,
    UpForbidden,
    AsofPrevQuarterV1,
}

pub const fn check_frequency(
    from: Frequency,
    to: Frequency,
    rule: ResampleRule,
) -> Result<(), TemporalError>;
```

### Admission Rules
1. `rule == ResampleRule::AsofPrevQuarterV1`: accepted **iff** `from == Q1 && to == D1`; otherwise `Err(FrequencyGuardrail)`.
2. `from == to` (and `rule != AsofPrevQuarterV1`): accepted.
3. Any other combination involving `Frequency::Q1`: rejected (`Err(FrequencyGuardrail)`).
4. Downsampling (`period(from) < period(to)`): accepted iff `rule` is one of `DownFirst | DownLast | DownMean | DownSum`.
5. Upsampling (`period(from) > period(to)`): accepted iff `rule == UpForwardFill`.

---

## 5. Three-Lane PIT Visibility (`time/visibility.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResearchCutoff {
    Date(TradingDate),
    Instant(Timestamp),
}

impl ResearchCutoff {
    #[must_use]
    pub const fn on(date: TradingDate) -> Self;
    #[must_use]
    pub const fn at(ts: Timestamp) -> Self;
    #[must_use]
    pub fn admits_research(self, at: Timestamp) -> bool;
    #[must_use]
    pub fn admits_research_date(self, td: TradingDate) -> bool;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldArrival {
    PreOpen,
    Intraday,
    PostClose,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResearchCtx { /* private: cutoff, generation */ }

impl ResearchCtx {
    #[must_use]
    pub const fn new(cutoff: ResearchCutoff, generation: u32) -> Self;
    #[must_use]
    pub const fn cutoff(self) -> ResearchCutoff;
    #[must_use]
    pub const fn generation(self) -> u32;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PseudoProdCtx { /* private: water */ }

impl PseudoProdCtx {
    #[must_use]
    pub const fn starting_at(water: Timestamp) -> Self;
    #[must_use]
    pub const fn water(self) -> Timestamp;
    pub fn advance(&mut self, t: Timestamp) -> Result<(), TemporalError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProdCtx;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisibilityCtx {
    Research(ResearchCtx),
    PseudoProd(PseudoProdCtx),
    Prod(ProdCtx),
}

impl VisibilityCtx {
    #[must_use]
    pub fn admits(self, at: Timestamp) -> bool;
    #[must_use]
    pub fn admits_day(self, td: TradingDate) -> bool;
    pub fn check_query_point(self, at: Timestamp) -> Result<(), TemporalError>;
    #[must_use]
    pub fn admits_field_in_session(
        self,
        field_day: TradingDate,
        arrival: FieldArrival,
        session: SessionWindow,
        event_at: Option<Timestamp>,
    ) -> bool;
}
```

### Admission Truth Table

| Operation | `Research(Date(d))` | `Research(Instant(b))` | `PseudoProd(water)` | `Prod` |
|---|---|---|---|---|
| `admits(at)` | `utc_day(at) <= d` | `at < b` | `at <= water` | `true` |
| `admits_day(td)` | `td <= d` | `last_instant(td) < b` | `td < utc_day(water)` (strict `<`) | `true` |
| `admits_field_in_session(td, arr, sess, ev)` | `td <= d` and (`ev` absent or `admits(ev)`) | `effective < b` where `PreOpen => ev.unwrap_or(open)`, `Intraday => ev.unwrap_or(close)`, `PostClose => max(ev, close)` | `effective <= water` (same `effective` rule) | `true` |
| `check_query_point(at)` | `Ok(())` iff `admits(at)`, else `Err(QueryPointBeyondCtx)` | Same | Same | `Ok(())` |
| `PseudoProdCtx::advance(t)` | N/A | N/A | Updates `water = t` iff `t >= water`; else `Err(WatermarkRegression)` leaving `water` unchanged | N/A |

---

## 6. Clock (`time/clock.rs`)

```rust
pub trait Clock: Send + Sync {
    #[must_use]
    fn now(&self) -> Timestamp;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl SystemClock {
    #[must_use]
    pub const fn new() -> Self;
}
// impl Clock for SystemClock

#[derive(Debug, Clone, Copy)]
pub struct FrozenClock { /* private: frozen */ }

impl FrozenClock {
    #[must_use]
    pub const fn new(frozen: Timestamp) -> Self;
}
// impl Clock for FrozenClock
```

---

## 7. Trading Calendar (`time/calendar.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CalendarKind {
    Trading,
    Publication,
    ConnectChannel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CalendarVersion {
    Forecast,
    Official,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DayKind {
    FullTrading,
    HalfTrading,
    Closed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DayTag {
    HalfDay,
    Holiday,
    ChannelClosed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalendarDay {
    pub date: Date,
    pub sessions: Vec<(Timestamp, Timestamp)>,
    pub tags: Vec<DayTag>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalendarFacts {
    pub kind: CalendarKind,
    pub version: CalendarVersion,
    pub market: String,
    pub days: Vec<CalendarDay>,
    pub published_at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalendarChange {
    pub kind: CalendarKind,
    pub market: String,
    pub affected: DateRange,
    pub summary: String,
    pub published_at: Timestamp,
}

#[derive(Debug, Clone, Default)]
pub struct CalendarSet { /* private */ }

impl CalendarSet {
    #[must_use]
    pub fn new() -> Self;
    pub fn insert(&mut self, facts: Arc<CalendarFacts>) -> Result<(), TemporalError>;
}

#[derive(Debug)]
pub struct CalendarSemantics { /* private */ }

impl CalendarSemantics {
    pub fn new(set: &CalendarSet) -> Result<Self, TemporalError>;
    pub fn check_fresh(&self) -> Result<(), TemporalError>;
    pub fn trading_date_of(&self, ts: Timestamp) -> Result<TradingDate, TemporalError>;
    #[must_use]
    pub fn market(&self) -> &str;
    #[must_use]
    pub fn version(&self) -> CalendarVersion;
    #[must_use]
    pub fn day_kind(&self, date: TradingDate) -> DayKind;
    #[must_use]
    pub fn sessions_of(&self, date: TradingDate) -> &[SessionWindow];
    #[must_use]
    pub fn trading_days_in(&self, window: DateRange) -> &[TradingDate];
    #[must_use]
    pub fn admitted_trading_day(&self, visibility: VisibilityCtx) -> Option<TradingDate>;
    #[must_use]
    pub fn periods_per_year(&self, freq: Frequency) -> f64;
}
```

### Behavioral Contracts
- **`CalendarSet::insert`**:
  - Enforces single-market assembly (`CalendarMarketMismatch`), rejects duplicate `Forecast` (`DuplicateForecastCalendar`), and rejects `Forecast` after `Official` (`CalendarVersionRegression`).
  - Insertion order across `CalendarKind` is unconstrained; the presence of a `Trading` slot is validated in `CalendarSemantics::new`.
- **`CalendarSemantics::trading_date_of(ts)`**:
  1. Fails with `StaleCalendar` if the backing `CalendarSet` has advanced since construction.
  2. Fails with `EmptyTradingCalendar` if no trading days exist.
  3. If `ts` falls in any trading day's half-open session `[open, close)`, returns that trading day.
  4. Otherwise, resolves to the latest trading day whose civil date is `<= utc_day(ts)`.
  5. If `utc_day(ts)` precedes the calendar's first trading day, fails with `TimestampBeforeCalendar` (never maps backward-in-time queries onto a future trading day).
- **Zero-allocation slice queries**:
  - `sessions_of(date)` returns `&[SessionWindow]` (empty slice `&[]` if absent or closed).
  - `trading_days_in(window)` returns `&[TradingDate]` sorted ascending within `[window.start, window.end]` inclusive.
- **Staleness invariant**:
  - `check_fresh()` and `trading_date_of()` return `Err(TemporalError::StaleCalendar { have, current })` for recoverable refresh.
  - Infallible read accessors (`market`, `version`, `day_kind`, `sessions_of`, `trading_days_in`, `admitted_trading_day`, `periods_per_year`) fail fast if the handle has been superseded by a newer `CalendarSet` generation.

---

## 8. Surface Pruning & Deprecation Summary

### Deleted (Zero External Callers)
- **Types & constants**: `AvailabilityDecl`, `SignalValidity`, `EffectivePoint`, `EffectiveCtx`, `TimeKind`, `NavAxis`, `CalendarBasis`, `DRIFT_BOUND_MICROS`, `drift_exceeds_bound`
- **Enum variants**: `TemporalError::ExpiredSignal`, `TemporalError::ResearchBoundaryBreach`, `DayTag::MaintenanceWindow`
- **Methods**: `ResearchCutoff::enforce_research`, `VisibilityCtx::admits_daily_field`, `CalendarSemantics::is_stale`, `CalendarSemantics::is_basis_day`, `CalendarSemantics::active_calendar_at`, `CalendarSemantics::shift_trading`, `CalendarSemantics::shift_release`, `CalendarSemantics::first_trading_day_after`

### Deprecated (Active External Callers — Retained for Coordinated Migration)

| Deprecated Item | Canonical Replacement |
|---|---|
| `alfars_core::temporal` (module alias) | `alfars_core::time` |
| `Date::as_naive` | `NaiveDate::try_from(date)` (`TryFrom<Date> for NaiveDate`) |
| `Date::from_timestamp` | `ts.date_in(MarketTz::Utc)` |
| `Timestamp::date` | `ts.date_in(MarketTz::Utc)` |
| `TradingDate::date` | `Date::try_from(trading_date)` (`TryFrom<TradingDate> for Date`) |
| `TradingDate::from_u64` | `TradingDate::from_days` |
| `Timestamp::from_u64` | `Timestamp::from_micros` |
| `shanghai_date` | `at.date_in(MarketTz::AsiaShanghai)` |
| `shanghai_trading_date` | `at.trading_date_in(MarketTz::AsiaShanghai)` |
| `DateRange.{start, end}` (public fields) | `DateRange::new` + `DateRange::{start, end}()` |
| `SessionWindow.{open, close}` (public fields) | `SessionWindow::new` + `SessionWindow::{open, close}()` |
