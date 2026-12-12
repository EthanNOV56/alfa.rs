//! Trading calendar facts, versioned assembly, and pre-indexed read-only semantics.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use chrono::{Datelike, NaiveDate};

use super::error::TemporalError;
use super::frequency::Frequency;
use super::primitive::{Date, DateRange, SessionWindow, Timestamp, TradingDate};
use super::visibility::VisibilityCtx;

const VERSION_NONE: u8 = 0;
const VERSION_FORECAST: u8 = 1;
const VERSION_OFFICIAL: u8 = 2;

/// Role of a calendar fact table within a `CalendarSet`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CalendarKind {
    Trading,
    Publication,
    ConnectChannel,
}

impl CalendarKind {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Trading => "Trading",
            Self::Publication => "Publication",
            Self::ConnectChannel => "ConnectChannel",
        }
    }
}

/// Publication authority level of a calendar fact table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CalendarVersion {
    Forecast,
    Official,
}

impl CalendarVersion {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Forecast => "Forecast",
            Self::Official => "Official",
        }
    }

    const fn to_u8(self) -> u8 {
        match self {
            Self::Forecast => VERSION_FORECAST,
            Self::Official => VERSION_OFFICIAL,
        }
    }

    const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            VERSION_FORECAST => Some(Self::Forecast),
            VERSION_OFFICIAL => Some(Self::Official),
            _ => None,
        }
    }
}

/// Trading status of a civil day.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DayKind {
    FullTrading,
    HalfTrading,
    Closed,
}

/// Exchange-supplied day classification tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DayTag {
    HalfDay,
    Holiday,
    ChannelClosed,
}

/// Raw calendar facts for a single civil day.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalendarDay {
    pub date: Date,
    pub sessions: Vec<(Timestamp, Timestamp)>,
    pub tags: Vec<DayTag>,
}

/// Raw versioned calendar table for a single `(kind, market)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalendarFacts {
    pub kind: CalendarKind,
    pub version: CalendarVersion,
    pub market: String,
    pub days: Vec<CalendarDay>,
    pub published_at: Timestamp,
}

/// Audit/event payload describing a calendar revision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalendarChange {
    pub kind: CalendarKind,
    pub market: String,
    pub affected: DateRange,
    pub summary: String,
    pub published_at: Timestamp,
}

#[derive(Debug, Clone)]
enum CalendarSlotFacts {
    Forecast(Arc<CalendarFacts>),
    Official(Arc<CalendarFacts>),
}

#[derive(Debug, Clone)]
struct CalendarSlot {
    market: String,
    facts: CalendarSlotFacts,
}

impl CalendarSlot {
    fn new(facts: Arc<CalendarFacts>) -> Self {
        let market = facts.market.clone();
        let slot_facts = match facts.version {
            CalendarVersion::Forecast => CalendarSlotFacts::Forecast(facts),
            CalendarVersion::Official => CalendarSlotFacts::Official(facts),
        };
        Self {
            market,
            facts: slot_facts,
        }
    }

    fn update(&mut self, facts: Arc<CalendarFacts>) -> Result<(), TemporalError> {
        match facts.version {
            CalendarVersion::Forecast => match &self.facts {
                CalendarSlotFacts::Forecast(_) => Err(TemporalError::DuplicateForecastCalendar {
                    kind: facts.kind,
                    market: facts.market.clone(),
                }),
                CalendarSlotFacts::Official(_) => Err(TemporalError::CalendarVersionRegression {
                    kind: facts.kind,
                    market: facts.market.clone(),
                }),
            },
            CalendarVersion::Official => {
                self.facts = CalendarSlotFacts::Official(facts);
                Ok(())
            }
        }
    }

    fn active(&self) -> Arc<CalendarFacts> {
        match &self.facts {
            CalendarSlotFacts::Forecast(facts) | CalendarSlotFacts::Official(facts) => {
                Arc::clone(facts)
            }
        }
    }

    const fn active_version(&self) -> CalendarVersion {
        match &self.facts {
            CalendarSlotFacts::Forecast(_) => CalendarVersion::Forecast,
            CalendarSlotFacts::Official(_) => CalendarVersion::Official,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct CalendarSetInner {
    market: Option<String>,
    trading: Option<CalendarSlot>,
    publication: Option<CalendarSlot>,
    connect_channel: Option<CalendarSlot>,
}

/// Single-market versioned calendar assembly.
#[derive(Debug)]
pub struct CalendarSet {
    inner: Arc<CalendarSetInner>,
    generation: Arc<AtomicU64>,
    latest_trading_version: Arc<AtomicU8>,
}

impl Clone for CalendarSet {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            generation: Arc::new(AtomicU64::new(self.generation.load(Ordering::Acquire))),
            latest_trading_version: Arc::new(AtomicU8::new(
                self.latest_trading_version.load(Ordering::Acquire),
            )),
        }
    }
}

impl Default for CalendarSet {
    fn default() -> Self {
        Self::new()
    }
}

impl CalendarSet {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CalendarSetInner::default()),
            generation: Arc::new(AtomicU64::new(0)),
            latest_trading_version: Arc::new(AtomicU8::new(VERSION_NONE)),
        }
    }

    /// Insert one calendar fact table under its `(kind, market)` slot.
    ///
    /// Enforces single-market assembly, rejects duplicate `Forecast` facts,
    /// and rejects `Forecast` regression after `Official` publication.
    /// Insertion order across `CalendarKind` is unconstrained.
    pub fn insert(&mut self, facts: Arc<CalendarFacts>) -> Result<(), TemporalError> {
        if let Some(expected) = self.inner.market.as_deref()
            && expected != facts.market
        {
            return Err(TemporalError::CalendarMarketMismatch {
                expected: expected.to_owned(),
                actual: facts.market.clone(),
            });
        }

        let is_trading = matches!(facts.kind, CalendarKind::Trading);
        let new_version = facts.version;

        let inner = Arc::make_mut(&mut self.inner);
        let slot = match facts.kind {
            CalendarKind::Trading => &mut inner.trading,
            CalendarKind::Publication => &mut inner.publication,
            CalendarKind::ConnectChannel => &mut inner.connect_channel,
        };

        match slot {
            Some(existing) => existing.update(facts)?,
            None => {
                if inner.market.is_none() {
                    inner.market = Some(facts.market.clone());
                }
                *slot = Some(CalendarSlot::new(facts));
            }
        }

        if is_trading {
            self.latest_trading_version
                .store(new_version.to_u8(), Ordering::Release);
        }
        self.generation.fetch_add(1, Ordering::Release);
        Ok(())
    }
}

#[derive(Debug)]
struct IndexedDay {
    date: Date,
    kind: DayKind,
    sessions_range: Range<usize>,
}

#[derive(Debug)]
struct SessionInterval {
    open: Timestamp,
    close: Timestamp,
    day: TradingDate,
    prefix_max_close: Timestamp,
}

/// Pre-indexed, zero-allocation read-only trading calendar semantics.
#[derive(Debug)]
pub struct CalendarSemantics {
    market: Box<str>,
    version: CalendarVersion,
    day_index: Box<[IndexedDay]>,
    session_pool: Box<[SessionWindow]>,
    trading_days: Box<[TradingDate]>,
    session_intervals: Box<[SessionInterval]>,
    generation: Arc<AtomicU64>,
    latest_trading_version: Arc<AtomicU8>,
    built_generation: u64,
}

impl CalendarSemantics {
    /// Build pre-indexed read-only semantics from a `CalendarSet`.
    ///
    /// Returns `Err(TemporalError::MissingTradingCalendar)` if no `Trading` slot is present.
    pub fn new(set: &CalendarSet) -> Result<Self, TemporalError> {
        let trading = set
            .inner
            .trading
            .as_ref()
            .ok_or(TemporalError::MissingTradingCalendar)?;
        let built_generation = set.generation.load(Ordering::Acquire);
        let version = trading.active_version();
        let market = trading.market.as_str().into();
        let facts = trading.active();

        let mut sorted_days: Vec<&CalendarDay> = facts.days.iter().collect();
        sorted_days.sort_by_key(|d| d.date);
        sorted_days.dedup_by_key(|d| d.date);

        let total_sessions: usize = sorted_days.iter().map(|d| d.sessions.len()).sum();
        let mut day_index = Vec::with_capacity(sorted_days.len());
        let mut session_pool = Vec::with_capacity(total_sessions);
        let mut trading_days = Vec::with_capacity(sorted_days.len());
        let mut session_intervals = Vec::with_capacity(total_sessions);

        for day in sorted_days {
            let td = TradingDate::from(day.date);
            let sessions_start = session_pool.len();
            for &(open, close) in &day.sessions {
                if let Some(window) = SessionWindow::new(open, close) {
                    session_pool.push(window);
                    session_intervals.push(SessionInterval {
                        open,
                        close,
                        day: td,
                        prefix_max_close: close,
                    });
                }
            }
            let sessions_end = session_pool.len();

            let has_valid_sessions = sessions_end > sessions_start;
            let kind = if !has_valid_sessions
                || day
                    .tags
                    .iter()
                    .any(|t| matches!(t, DayTag::Holiday | DayTag::ChannelClosed))
            {
                DayKind::Closed
            } else if day.tags.iter().any(|t| matches!(t, DayTag::HalfDay)) {
                DayKind::HalfTrading
            } else {
                DayKind::FullTrading
            };

            if has_valid_sessions {
                trading_days.push(td);
            }

            day_index.push(IndexedDay {
                date: day.date,
                kind,
                sessions_range: sessions_start..sessions_end,
            });
        }

        session_intervals.sort_by_key(|s| (s.open, s.close));
        let mut running_max = Timestamp::from_micros(0);
        for interval in &mut session_intervals {
            if interval.close > running_max {
                running_max = interval.close;
            }
            interval.prefix_max_close = running_max;
        }

        Ok(Self {
            market,
            version,
            day_index: day_index.into_boxed_slice(),
            session_pool: session_pool.into_boxed_slice(),
            trading_days: trading_days.into_boxed_slice(),
            session_intervals: session_intervals.into_boxed_slice(),
            generation: Arc::clone(&set.generation),
            latest_trading_version: Arc::clone(&set.latest_trading_version),
            built_generation,
        })
    }

    /// Recoverable staleness check against the backing `CalendarSet`.
    pub fn check_fresh(&self) -> Result<(), TemporalError> {
        if self.generation.load(Ordering::Acquire) == self.built_generation {
            Ok(())
        } else {
            let current =
                CalendarVersion::from_u8(self.latest_trading_version.load(Ordering::Acquire))
                    .unwrap_or(self.version);
            Err(TemporalError::StaleCalendar {
                have: self.version,
                current,
            })
        }
    }

    fn ensure_fresh(&self) {
        assert!(
            self.check_fresh().is_ok(),
            "stale calendar semantics: rebuild from the current CalendarSet"
        );
    }

    /// Resolve a UTC `Timestamp` to its owning `TradingDate`.
    ///
    /// Checks staleness first, then half-open session containment `[open, close)`
    /// via `prefix_max_close`-augmented binary search (supporting cross-midnight and
    /// overlapping sessions), then falls back to the latest trading day `<= utc_day(ts)`.
    /// Fails closed with `TimestampBeforeCalendar` if `ts` precedes the first trading day.
    pub fn trading_date_of(&self, ts: Timestamp) -> Result<TradingDate, TemporalError> {
        self.check_fresh()?;
        let Some(&first_day) = self.trading_days.first() else {
            return Err(TemporalError::EmptyTradingCalendar);
        };

        let hi = self.session_intervals.partition_point(|s| s.open <= ts);
        let mut idx = hi;
        while idx > 0 {
            idx -= 1;
            let Some(interval) = self.session_intervals.get(idx) else {
                break;
            };
            if interval.prefix_max_close <= ts {
                break;
            }
            if ts < interval.close {
                return Ok(interval.day);
            }
        }

        let ts_day = TradingDate::from_days(ts.utc_day_u64());
        let pos = self.trading_days.partition_point(|&d| d <= ts_day);
        pos.checked_sub(1)
            .and_then(|i| self.trading_days.get(i).copied())
            .ok_or(TemporalError::TimestampBeforeCalendar { at: ts, first_day })
    }

    #[must_use]
    pub fn market(&self) -> &str {
        self.ensure_fresh();
        &self.market
    }

    #[must_use]
    pub fn version(&self) -> CalendarVersion {
        self.ensure_fresh();
        self.version
    }

    #[must_use]
    pub fn day_kind(&self, date: TradingDate) -> DayKind {
        self.ensure_fresh();
        let Ok(civil_date) = Date::try_from(date) else {
            return DayKind::Closed;
        };
        match self.day_index.binary_search_by_key(&civil_date, |d| d.date) {
            Ok(idx) => self.day_index.get(idx).map_or(DayKind::Closed, |d| d.kind),
            Err(_) => DayKind::Closed,
        }
    }

    #[must_use]
    pub fn sessions_of(&self, date: TradingDate) -> &[SessionWindow] {
        self.ensure_fresh();
        let Ok(civil_date) = Date::try_from(date) else {
            return &[];
        };
        match self.day_index.binary_search_by_key(&civil_date, |d| d.date) {
            Ok(idx) => self
                .day_index
                .get(idx)
                .and_then(|d| self.session_pool.get(d.sessions_range.clone()))
                .unwrap_or(&[]),
            Err(_) => &[],
        }
    }

    #[must_use]
    pub fn trading_days_in(&self, window: DateRange) -> &[TradingDate] {
        self.ensure_fresh();
        let start = TradingDate::from(window.start());
        let end = TradingDate::from(window.end());
        if start > end {
            return &[];
        }
        let lo = self.trading_days.partition_point(|&d| d < start);
        let hi = self.trading_days.partition_point(|&d| d <= end);
        self.trading_days.get(lo..hi).unwrap_or(&[])
    }

    /// Last trading day fully admitted by `visibility`, using $O(\log N)$ monotone binary search.
    #[must_use]
    pub fn admitted_trading_day(&self, visibility: VisibilityCtx) -> Option<TradingDate> {
        self.ensure_fresh();
        if matches!(visibility, VisibilityCtx::Prod(_)) {
            return None;
        }
        let idx = self
            .trading_days
            .partition_point(|&td| visibility.admits_day(td));
        idx.checked_sub(1)
            .and_then(|i| self.trading_days.get(i).copied())
    }

    /// Calendar-derived annualization factor for `freq`.
    #[must_use]
    pub fn periods_per_year(&self, freq: Frequency) -> f64 {
        self.ensure_fresh();
        let (Some(&first), Some(&last)) = (self.trading_days.first(), self.trading_days.last())
        else {
            return 0.0;
        };
        let span_days = last.days().saturating_sub(first.days()).saturating_add(1);
        let span_years = (span_days as f64) / 365.25;
        match freq {
            Frequency::D1 => (self.trading_days.len() as f64) / span_years,
            Frequency::M1
            | Frequency::M5
            | Frequency::M15
            | Frequency::M30
            | Frequency::H1
            | Frequency::H8 => {
                let Some(period) = freq.period_micros() else {
                    return 0.0;
                };
                let total: u64 = self
                    .session_pool
                    .iter()
                    .map(|w| w.close().micros().saturating_sub(w.open().micros()) / period)
                    .sum();
                (total as f64) / span_years
            }
            Frequency::W1 => {
                let mut weeks = HashSet::new();
                for &td in &self.trading_days {
                    if let Ok(nd) = Date::try_from(td).and_then(NaiveDate::try_from) {
                        weeks.insert((nd.iso_week().year(), nd.iso_week().week()));
                    }
                }
                (weeks.len() as f64) / span_years
            }
            Frequency::MN1 => {
                let mut months = HashSet::new();
                for &td in &self.trading_days {
                    if let Ok(nd) = Date::try_from(td).and_then(NaiveDate::try_from) {
                        months.insert((nd.year(), nd.month()));
                    }
                }
                (months.len() as f64) / span_years
            }
            Frequency::Q1 => {
                let mut quarters = HashSet::new();
                for &td in &self.trading_days {
                    if let Ok(nd) = Date::try_from(td).and_then(NaiveDate::try_from) {
                        quarters.insert((nd.year(), (nd.month() - 1) / 3));
                    }
                }
                (quarters.len() as f64) / span_years
            }
        }
    }
}
